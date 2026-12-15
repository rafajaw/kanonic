import Lean.Data.Json
import K3Q.StateParse
import K3Q.KF19

/-!
# Conformance: a KF19 vector's bytes against `spec/state_vectors.json`

Not part of the library, and it proves nothing: it EVALUATES `serializeKF19`
(`K3Q/Serialize.lean`) and the vector parser `pKF19` (`K3Q/StateParse.lean`) on the
independent vectors (`reference/state_vectors.py`, written from the spec text) and
prints how many differ. Run from `lean/`: `lake env lean conformance/KF19Vectors.lean`.

- `kf19`: each list of canonical wide values `w = m·2^x` (`x = max(0, bitlen|w| − 15)`)
  serializes to exactly the `hex` bytes;
- `parse`: `n` values read from the `hex` bytes give exactly the `wide` values, or a
  refusal where `wide` is null (a nonzero pad bit, a non-canonical pair, a mantissa out
  of range, a short buffer). A parse that leaves bytes over counts as a difference.
-/

namespace K3Q.Conformance

open K3Q Lean

def hexDigit (c : Char) : Option Nat :=
  if '0' ≤ c ∧ c ≤ '9' then some (c.toNat - '0'.toNat)
  else if 'a' ≤ c ∧ c ≤ 'f' then some (c.toNat - 'a'.toNat + 10)
  else none

def hexBytes (s : String) : Option (List UInt8) :=
  if s.length % 2 ≠ 0 then none else
  let cs := s.toList
  (List.range (cs.length / 2)).mapM fun i => do
    let h ← hexDigit (cs.getD (2 * i) ' ')
    let l ← hexDigit (cs.getD (2 * i + 1) ' ')
    return (16 * h + l).toUInt8

def hexE (s : String) : Except String (List UInt8) :=
  match hexBytes s with
  | some b => .ok b
  | none => .error s!"bad hex: {s.take 20}"

/-- A canonical wide value's pair: `x = kf19Exp |w|`, `m = w / 2^x`. -/
def widePair (w : Int) : Int × Nat :=
  let x := kf19Exp w.natAbs
  (w / (2 : Int) ^ x, x)

def checkKf19 (j : Json) : Except String (Option String) := do
  let ws ← j.getObjValAs? (Array Int) "wide"
  let want ← hexE (← j.getObjValAs? String "hex")
  let ps := ws.toList.map widePair
  if serializeKF19 ps == want then return none
  return some s!"kf19 ({ws.size} values): serializeKF19 differs"

def checkParse (j : Json) : Except String (Option String) := do
  let n ← j.getObjValAs? Nat "n"
  let bs ← hexE (← j.getObjValAs? String "hex")
  let want ← j.getObjValAs? (Option (Array Int)) "wide"
  let got : Option (List Int) :=
    match pKF19 n bs with
    | some (v, []) => some (v.map fun p => p.1 * (2 : Int) ^ p.2)
    | _ => none
  let leftover := match pKF19 n bs with
    | some (_, r) => r.length
    | none => 0
  if leftover ≠ 0 then return some s!"parse (n {n}): {leftover} bytes left over"
  if got == want.map Array.toList then return none
  return some s!"parse (n {n}, {bs.length} bytes): got {got.map List.length}, want {want.map Array.size}"

/-- A family's verdict: printed, and counted as a FAILURE when any record differs or `n ≠ expected`, so the run
exits nonzero. -/
def verdict (fails : IO.Ref Nat) (line : String) (expected n bad : Nat) : IO Unit := do
  IO.println line
  if bad ≠ 0 ∨ n ≠ expected then fails.modify (· + 1)

def runAll (fails : IO.Ref Nat) (expected : Nat) (name : String) (xs : Array Json) (f : Json → Except String (Option String)) : IO Nat := do
  let mut bad := 0
  for x in xs do
    match f x with
    | .ok none => pure ()
    | .ok (some msg) => bad := bad + 1; if bad ≤ 5 then IO.println msg
    | .error e => bad := bad + 1; IO.println s!"{name}: unreadable: {e}"
  verdict fails s!"{name}: {xs.size} records, {bad} differ" expected (xs.size) (bad)
  return bad

#eval show IO Unit from do
  let fails ← IO.mkRef 0
  let d ← IO.ofExcept (Json.parse (← IO.FS.readFile "../spec/state_vectors.json"))
  let _ ← runAll fails 216 "KF19_SERIALIZE" (← IO.ofExcept (d.getObjValAs? (Array Json) "kf19")) checkKf19
  let ps ← IO.ofExcept (d.getObjValAs? (Array Json) "parse")
  let refusals := ps.filter fun p => (p.getObjValD "wide").isNull
  verdict fails s!"KF19_PARSE: {refusals.size} of {ps.size} cases are refusals" 210 (refusals.size) (0)
  let _ ← runAll fails 360 "KF19_PARSE" ps checkParse
  let f ← fails.get
  if f ≠ 0 then throw (IO.userError s!"{f} famil(ies) differ or read no record")

end K3Q.Conformance
