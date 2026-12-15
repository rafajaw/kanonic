import K3Q.FakeQuant
import K3Q.TextVectors

/-!
# Conformance: the dense fake quantization against `spec/decode_vectors.txt`

Not part of the library (`K3Q.lean` does not import it), and it proves nothing:
it EVALUATES the Lean definitions of §3.3 (`bf16Decode`, `fqBlock`) on every `X`
record of the independent vectors (`reference/decode_vectors.py`), the same
records the machine's `mxfp4_fake_quant` is tested against, and prints how many
differ. So the definitions the theorems are about are tied to the same anchor as
the machine. Run from `lean/`: `lake env lean conformance/FakeQuantVectors.lean`.

A record is `X rows cols <words, hex> <doubled codes> <scale exponents>`, 32-column
blocks along each row.
-/


namespace K3Q.Conformance

open K3Q

def hexDigit (c : Char) : Option Nat :=
  if '0' ≤ c ∧ c ≤ '9' then some (c.toNat - '0'.toNat)
  else if 'a' ≤ c ∧ c ≤ 'f' then some (c.toNat - 'a'.toNat + 10)
  else none

def parseHex (s : String) : Option Nat :=
  s.toList.foldlM (fun acc c => (hexDigit c).map (acc * 16 + ·)) 0

def parseInts (s : String) : Option (List Int) :=
  (s.splitOn ",").mapM String.toInt?

def dyadicVal (d : Dyadic) : ℚ := (d.man : ℚ) * (2 : ℚ) ^ d.exp

/-- The Lean side of one record: every 32-block of every row, its codes and its scale. -/
def evalRecord (rows cols : Nat) (words : List Nat) : Option (List Int × List Int) := do
  let vals ← words.mapM fun w => (bf16Decode w).map dyadicVal
  let blocks := (List.range rows).flatMap fun r =>
    (List.range (cols / 32)).map fun b => (vals.drop (r * cols + b * 32)).take 32
  let res := blocks.map fqBlock
  return (res.flatMap (·.2), res.map (·.1))

/-- `none` when the record holds; otherwise a description of the difference. -/
def checkRecord (line : String) : Option String :=
  match vectorFields line with
  | ["X", r, c, ws, ds, ss] =>
    match r.toNat?, c.toNat?, (ws.splitOn ",").mapM parseHex, parseInts ds, parseInts ss with
    | some rows, some cols, some words, some want, some wantS =>
      match evalRecord rows cols words with
      | some (got, gotS) =>
        if got == want && gotS == wantS then none
        else some s!"differs: {line.take 60}… got codes {got.take 8}… scales {gotS}, want {want.take 8}… {wantS}"
      | none => some s!"a word did not decode: {line.take 60}"
    | _, _, _, _, _ => some s!"unparsable: {line.take 60}"
  | _ => some s!"unparsable: {line.take 60}"

/-- A family's verdict: printed, and counted as a FAILURE when any record differs or `n ≠ expected`, so the run
exits nonzero. -/
def verdict (fails : IO.Ref Nat) (line : String) (expected n bad : Nat) : IO Unit := do
  IO.println line
  if bad ≠ 0 ∨ n ≠ expected then fails.modify (· + 1)

#eval show IO Unit from do
  let fails ← IO.mkRef 0
  let text ← IO.FS.readFile "../spec/decode_vectors.txt"
  let mut nx := 0
  let mut bad := 0
  let mut malformed := 0
  let mut ln := 0
  for line in text.splitOn "\n" do
    ln := ln + 1
    match vectorFields line with
    | ["X", _, _, _, _, _] =>
      nx := nx + 1
      match checkRecord line with
      | none => pure ()
      | some msg => bad := bad + 1; if bad ≤ 5 then IO.println (vectorDiag "decode_vectors.txt" ln "X" msg)
    | ts =>
      let tag := ts.headD ""
      if vectorBlankOrComment line || tag == "Q" || tag == "U" || tag == "F" then pure ()
      else
        malformed := malformed + 1
        if malformed ≤ 5 then IO.println (vectorDiag "decode_vectors.txt" ln tag s!"malformed: {line.take 80}")
  verdict fails s!"FQ_VECTORS: {nx} X records, {bad} differ" 380 (nx) (bad)
  if malformed ≠ 0 then fails.modify (· + 1)
  let f ← fails.get
  if f ≠ 0 then throw (IO.userError s!"{f} famil(ies) differ or read no record")

end K3Q.Conformance
