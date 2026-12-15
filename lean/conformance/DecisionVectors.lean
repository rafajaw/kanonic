import Lean.Data.Json
import K3Q.DecisionScore
import K3Q.Lut

/-!
# Conformance: the decision score against `spec/decision_vectors.json`

Not part of the library, and it proves nothing: it EVALUATES `decisionScore` and
`scoreMargin` (`K3Q/DecisionScore.lean`), with the table read from
`spec/luts/L_exp.bin` (65,536 uint16le entries indexed by the input's 16-bit pattern,
`luts/manifest.json`), on every case of the independent vectors
(`reference/decision_vectors.py`, written from the spec text), and prints how many
differ. Run from `lean/`: `lake env lean conformance/DecisionVectors.lean`.
-/

namespace K3Q.Conformance

open K3Q Lean

/-- The table: the entry at `x`'s 16-bit pattern. -/
def expTabOf (b : ByteArray) : Int → Int := fun x =>
  let i := u16 x
  ((b.get! (2 * i)).toNat + 256 * (b.get! (2 * i + 1)).toNat : Nat)

def checkCase (expTab : Int → Int) (j : Json) : Except String (Option String) := do
  let n ← j.getObjValAs? Nat "case"
  let logits ← j.getObjValAs? (Array Int) "logits"
  let options ← j.getObjValAs? (Array Nat) "options"
  let t ← j.getObjValAs? Int "temperature_q12"
  let probs ← j.getObjValAs? (Array Int) "probs"
  let margin ← j.getObjValAs? Int "margin"
  let p := decisionScore expTab logits.toList options.toList t
  let mg := scoreMargin p
  if p == probs.toList && mg == margin then return none
  return some s!"case {n}: got {p} margin {mg}, want {probs.toList} margin {margin}"

/-- A family's verdict: printed, and counted as a FAILURE when any record differs or `n ≠ expected`, so the run
exits nonzero. -/
def verdict (fails : IO.Ref Nat) (line : String) (expected n bad : Nat) : IO Unit := do
  IO.println line
  if bad ≠ 0 ∨ n ≠ expected then fails.modify (· + 1)

#eval show IO Unit from do
  let fails ← IO.mkRef 0
  let b ← IO.FS.readBinFile "../spec/luts/L_exp.bin"
  if b.size != 131072 then throw (IO.userError s!"L_exp.bin is {b.size} bytes")
  let expTab := expTabOf b
  IO.println s!"L_EXP: entry at 0 = {expTab 0}, at -32768 = {expTab (-32768)}"
  let d ← IO.ofExcept (Json.parse (← IO.FS.readFile "../spec/decision_vectors.json"))
  let cases ← IO.ofExcept (d.getObjValAs? (Array Json) "cases")
  let mut bad := 0
  for c in cases do
    match checkCase expTab c with
    | .ok none => pure ()
    | .ok (some msg) => bad := bad + 1; IO.println msg
    | .error e => bad := bad + 1; IO.println s!"unreadable: {e}"
  verdict fails s!"DECISION_VECTORS: {cases.size} cases, {bad} differ" 21 (cases.size) (bad)
  let f ← fails.get
  if f ≠ 0 then throw (IO.userError s!"{f} famil(ies) differ or read no record")

end K3Q.Conformance
