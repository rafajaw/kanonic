import Lean.Data.Json
import K3Q.Blake3Impl

/-!
# Conformance: the computable BLAKE3 against the BLAKE3 team's official test vectors

Not part of the library, and it proves nothing: it EVALUATES `Blake3Impl.hash`
(`K3Q/Blake3Impl.lean`) on every case of `reference/blake3_test_vectors.json` (the
official vectors, a pinned file: input byte `i` is `i mod 251`) and compares the first
32 bytes of each `hash`. Run from `lean/`: `lake env lean conformance/Blake3Vectors.lean`.
-/

namespace K3Q.Conformance

open K3Q Lean

def hexOf (bs : List UInt8) : String :=
  String.join (bs.map fun b =>
    let s := String.ofList (Nat.toDigits 16 b.toNat)
    if s.length = 1 then "0" ++ s else s)

/-- A family's verdict: printed, and counted as a FAILURE when any record differs or `n ≠ expected`, so the run
exits nonzero. -/
def verdict (fails : IO.Ref Nat) (line : String) (expected n bad : Nat) : IO Unit := do
  IO.println line
  if bad ≠ 0 ∨ n ≠ expected then fails.modify (· + 1)

#eval show IO Unit from do
  let fails ← IO.mkRef 0
  let d ← IO.ofExcept (Json.parse (← IO.FS.readFile "../reference/blake3_test_vectors.json"))
  let cases ← IO.ofExcept (d.getObjValAs? (Array Json) "cases")
  let mut bad := 0
  for c in cases do
    let n ← IO.ofExcept (c.getObjValAs? Nat "input_len")
    let want ← IO.ofExcept (c.getObjValAs? String "hash")
    let input : List UInt8 := (List.range n).map fun i => (i % 251).toUInt8
    let got := hexOf (Blake3Impl.hash input)
    if got != want.take 64 then
      bad := bad + 1
      if bad ≤ 3 then IO.println s!"len {n}: got {got.take 16}…, want {want.take 16}…"
  verdict fails s!"BLAKE3_OFFICIAL: {cases.size} cases, {bad} differ" 35 (cases.size) (bad)
  let f ← fails.get
  if f ≠ 0 then throw (IO.userError s!"{f} famil(ies) differ or read no record")

end K3Q.Conformance
