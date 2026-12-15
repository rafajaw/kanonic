import K3Q.Decode
import K3Q.MXFP4
import K3Q.TextVectors

/-!
# Conformance: the dense row quantization (§3.2) and the MXFP4 unpacking (§3.1)

Not part of the library, and it proves nothing: it EVALUATES `bf16Decode`, `eRow`,
`quantizeElem` (`K3Q/Decode.lean`) and `unpackByte`, `mxfp4Scale` (`K3Q/MXFP4.lean`) on
the `Q` and `U` records of `spec/decode_vectors.txt` (`reference/decode_vectors.py`,
exact Fractions, written from the text), and prints how many differ. Run from `lean/`:
`lake env lean conformance/DecodeVectors.lean`. Also the `F` records: `f32ToBf16`
(`K3Q/Decode.lean`, the machine's conversion; `f32ToBf16_rne`: off NaN, the sign and the
magnitude rounded half-even at 16 bits).

- `Q rows cols words e_rows ŵ` (or `… ERR`): each row's words decode (a non-finite word
  is `ERR`), `e_row = ⌈log2 amax⌉ − 14` and `ŵ = sat16(RNE(w / 2^e_row))`. Lean's
  `eRow` and `quantizeElem` take integers on grid 0; every bf16 value is an integer
  multiple of `2^−133`, so the row is scaled by `2^133` (exact) and
  `e_row = rowGrid(amax·2^133)` (`eRow(·) − 133`, and the spec's `−40` for a ZERO row),
  `ŵ = quantizeElem(amax·2^133, w·2^133)`.
- `U rows cols packed scales codes exponents`: each byte unpacks to two codes (the low
  nibble first) and each 32-block's scale byte to `s − 127`.
-/

namespace K3Q.Conformance

open K3Q

def hexNat (s : String) : Option Nat :=
  s.toList.foldlM (fun acc c =>
    if '0' ≤ c ∧ c ≤ '9' then some (16 * acc + (c.toNat - '0'.toNat))
    else if 'a' ≤ c ∧ c ≤ 'f' then some (16 * acc + (c.toNat - 'a'.toNat + 10))
    else none) 0

def hexByteList (s : String) : Option (List Nat) :=
  let cs := s.toList
  if cs.length % 2 ≠ 0 then none else
  (List.range (cs.length / 2)).mapM fun i => hexNat (String.ofList [cs.getD (2 * i) ' ', cs.getD (2 * i + 1) ' '])

def intList (s : String) : Option (List Int) := (s.splitOn ",").mapM String.toInt?

/-- A dyadic `man·2^exp` (`exp ≥ −133`) scaled by `2^133`, as an exact integer. -/
def scaled (d : Dyadic) : Int := d.man * (2 : Int) ^ (d.exp + 133).toNat

/-- One row: `some (e_row, ŵ)`, or `none` for a non-finite word; `zero` flags an all-zero row. -/
def quantRow (ws : List Nat) : Option (Int × List Int × Bool) := do
  let ds ← ws.mapM bf16Decode
  let W := ds.map scaled
  let amax := (W.map Int.natAbs).foldl max 0
  return (rowGrid amax, W.map (quantizeElem amax), amax == 0)

def checkQ (rows cols : Nat) (words rest : List String) : Option String × Nat := Id.run do
  let some ws := words.mapM hexNat | return (some "Q: bad words", 0)
  let rowsW := (List.range rows).map fun r => (ws.drop (r * cols)).take cols
  let got := rowsW.mapM quantRow
  match rest, got with
  | ["ERR"], none => return (none, 0)
  | ["ERR"], some _ => return (some s!"Q {rows}x{cols}: decoded, want ERR", 0)
  | [er, wh], some res =>
    let zeros := (res.filter fun r => r.2.2).length
    let (some er, some wh) := (intList er, intList wh) | return (some "Q: bad ints", 0)
    let gotE := res.map fun r => r.1
    let gotW := res.flatMap fun r => r.2.1
    if gotE == er && gotW == wh then return (none, zeros)
    return (some s!"Q {rows}x{cols}: e_row {gotE} want {er}; ŵ equal: {gotW == wh}", zeros)
  | _, _ => return (some s!"Q {rows}x{cols}: got {if got.isSome then "values" else "ERR"}, want {rest.take 1}", 0)

def checkU (rows cols : Nat) (packed scales codes exps : String) : Option String := Id.run do
  let (some bs, some ss, some cs, some es) := (hexByteList packed, hexByteList scales, intList codes, intList exps)
    | return some "U: unparsable"
  let gotC := bs.flatMap fun b => [(unpackByte b).1, (unpackByte b).2]
  let gotE := ss.map mxfp4Scale
  if gotC == cs && gotE == es && cs.length == rows * cols then return none
  return some s!"U {rows}x{cols}: codes equal {gotC == cs}, exponents equal {gotE == es}"

/-- A family's verdict: printed, and counted as a FAILURE when any record differs or `n ≠ expected`, so the run
exits nonzero. -/
def verdict (fails : IO.Ref Nat) (line : String) (expected n bad : Nat) : IO Unit := do
  IO.println line
  if bad ≠ 0 ∨ n ≠ expected then fails.modify (· + 1)

#eval show IO Unit from do
  let fails ← IO.mkRef 0
  let text ← IO.FS.readFile "../spec/decode_vectors.txt"
  let mut q := 0
  let mut qbad := 0
  let mut qzero := 0
  let mut u := 0
  let mut ubad := 0
  let mut fn := 0
  let mut fbad := 0
  let mut malformed := 0
  let mut ln := 0
  for line in text.splitOn "\n" do
    ln := ln + 1
    match vectorFields line with
    | ["Q", r, c, words, "ERR"] =>
      q := q + 1
      match r.toNat?, c.toNat? with
      | some r, some c =>
        let (res, z) := checkQ r c (words.splitOn ",") ["ERR"]
        qzero := qzero + z
        match res with
        | none => pure ()
        | some msg => qbad := qbad + 1; if qbad ≤ 5 then IO.println (vectorDiag "decode_vectors.txt" ln "Q" msg)
      | _, _ => qbad := qbad + 1; if qbad ≤ 5 then IO.println (vectorDiag "decode_vectors.txt" ln "Q" s!"unparsable record: {line.take 80}")
    | ["Q", r, c, words, er, wh] =>
      q := q + 1
      match r.toNat?, c.toNat? with
      | some r, some c =>
        let (res, z) := checkQ r c (words.splitOn ",") [er, wh]
        qzero := qzero + z
        match res with
        | none => pure ()
        | some msg => qbad := qbad + 1; if qbad ≤ 5 then IO.println (vectorDiag "decode_vectors.txt" ln "Q" msg)
      | _, _ => qbad := qbad + 1; if qbad ≤ 5 then IO.println (vectorDiag "decode_vectors.txt" ln "Q" s!"unparsable record: {line.take 80}")
    | ["F", a, b] =>
      fn := fn + 1
      match hexNat a, hexNat b with
      | some a, some b =>
        if f32ToBf16 a != b then
          fbad := fbad + 1
          if fbad ≤ 3 then IO.println s!"F {a} → {f32ToBf16 a}, want {b}"
      | _, _ => fbad := fbad + 1; if fbad ≤ 5 then IO.println (vectorDiag "decode_vectors.txt" ln "F" s!"unparsable record: {line.take 80}")
    | ["U", r, c, packed, scales, codes, exps] =>
      u := u + 1
      match r.toNat?, c.toNat? with
      | some r, some c =>
        match checkU r c packed scales codes exps with
        | none => pure ()
        | some msg => ubad := ubad + 1; if ubad ≤ 5 then IO.println (vectorDiag "decode_vectors.txt" ln "U" msg)
      | _, _ => ubad := ubad + 1; if ubad ≤ 5 then IO.println (vectorDiag "decode_vectors.txt" ln "U" s!"unparsable record: {line.take 80}")
    | ts =>
      let tag := ts.headD ""
      if vectorBlankOrComment line || tag == "X" then pure ()
      else
        malformed := malformed + 1
        if malformed ≤ 5 then IO.println (vectorDiag "decode_vectors.txt" ln tag s!"malformed: {line.take 80}")
  if malformed ≠ 0 then fails.modify (· + 1)
  verdict fails s!"DECODE_Q_VECTORS: {q} records, {qbad} differ ({qzero} zero rows, e_row by rowGrid)" 507 (q) (qbad)
  -- The zero-row partition has its own literal check and its own diagnostic.
  if qzero ≠ 10 then do
    fails.modify (· + 1)
    IO.println s!"DECODE_Q_ZERO_ROWS: expected 10, observed {qzero}"
  verdict fails s!"DECODE_U_VECTORS: {u} records, {ubad} differ" 113 (u) (ubad)
  verdict fails s!"DECODE_F_VECTORS: {fn} records, {fbad} differ (f32ToBf16; no NaN case in the vectors)" 600 (fn) (fbad)
  let f ← fails.get
  if f ≠ 0 then throw (IO.userError s!"{f} famil(ies) differ or read no record")

end K3Q.Conformance
