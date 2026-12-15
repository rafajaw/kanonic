import K3Q.DsaThreshold
import K3Q.DsaSorted
import K3Q.Blake3Impl
import K3Q.TextVectors

/-!
# Conformance: the DSA indexer against `spec/dsa_vectors.txt`

Not part of the library, and it proves nothing: it EVALUATES `dsaIn16`, `dsaScore` and
`dsaTopK` (`K3Q/MLA.lean`) on the independent vectors (`reference/dsa_vectors.py`, exact
integers, written from the text) and prints how many differ. Run from `lean/`:
`lake env lean conformance/DsaVectors.lean`. A run counts only with exit 0.

- `I v w`: `in16(v) = w`;
- `S H d q w k score`: the score of one position (`q` is `H` rows of `d`), or `NONE` when
  it leaves i64 (Lean's score is an unbounded integer: NONE is checked as `|score| ≥ 2^63`
  on the negative side `< −2^63`);
- `K k scores τ n sel`: the selection `dsaTopK` over the scores (literal `L:` or the
  reference's splitmix64 generator `G:seed:n:mode`), ascending, and its size. A
  selection written as a BLAKE3 hash (more than 64 positions) is checked by VALUE through
  `selectDsaTopKBySorting` (`K3Q/DsaSorted.lean`, proved equal to `dsaTopK` by `selectDsaTopKBySorting_eq`):
  its comma-joined list hashed by `Blake3Impl.hash` and compared; `τ` is `dsaTau`
  (`K3Q/DsaThreshold.lean`), checked on the others.

`dsaTopK` and `dsaTau` are quadratic in the positions and interpreted here, so on the
hashed cases (2048 to 4096 positions) the selection is evaluated by sorting instead, and
`τ` is not evaluated.
-/

namespace K3Q.Conformance

open K3Q

def M64 : Nat := 2 ^ 64

def splitmix64 (st : Nat) : Nat × Nat :=
  let st := (st + 0x9E3779B97F4A7C15) % M64
  let z := st
  let z := ((z ^^^ (z >>> 30)) * 0xBF58476D1CE4E5B9) % M64
  let z := ((z ^^^ (z >>> 27)) * 0x94D049BB133111EB) % M64
  (st, z ^^^ (z >>> 31))

def genScores (seed n mode : Nat) : List Int := Id.run do
  let mut st := seed % M64
  let mut out : Array Int := #[]
  for _ in [0:n] do
    let (st', z) := splitmix64 st
    st := st'
    let v : Nat := if mode == 0 then z >>> 40 else if mode == 1 then (if z % 4 ≠ 0 then 0 else z >>> 52) else z >>> 60
    out := out.push v
  return out.toList

def intList (s : String) : Option (List Int) := if s = "" then some [] else (s.splitOn ",").mapM String.toInt?

def scoresSpec (s : String) : Option (List Int) :=
  match s.splitOn ":" with
  | ["L", xs] => intList xs
  | ["G", seed, n, mode] =>
    match seed.toNat?, n.toNat?, mode.toNat? with
    | some a, some b, some c => some (genScores a b c)
    | _, _, _ => none
  | _ => none

/-- The scores as a function of the position, list-indexed. -/
def scoresFn (l : List Int) : Nat → Int := fun i => (l[i]?).getD 0

/-- The same scores, array-indexed (constant-time lookups for the long caches). -/
def makeArrayScoresFn (a : Array Int) : Nat → Int := fun i => a.getD i 0

def encodeHex (bs : List UInt8) : String :=
  String.join (bs.map fun b =>
    let s := String.ofList (Nat.toDigits 16 b.toNat)
    if s.length = 1 then "0" ++ s else s)

def rows (d : Nat) (q : List Int) (h : Nat) : List (List Int) :=
  (List.range h).map fun i => (q.drop (i * d)).take d

/-- A family's verdict: printed, and counted as a FAILURE when any record differs or `n ≠ expected`, so the run
exits nonzero. -/
def verdict (fails : IO.Ref Nat) (line : String) (expected n bad : Nat) : IO Unit := do
  IO.println line
  if bad ≠ 0 ∨ n ≠ expected then fails.modify (· + 1)

#eval show IO Unit from do
  let fails ← IO.mkRef 0
  let text ← IO.FS.readFile "../spec/dsa_vectors.txt"
  let mut ni := 0
  let mut bi := 0
  let mut ns := 0
  let mut bs := 0
  let mut nk := 0
  let mut bk := 0
  let mut hashed := 0
  let mut malformed := 0
  let mut ln := 0
  for line in text.splitOn "\n" do
    ln := ln + 1
    match vectorFields line with
    | ["I", v, w] =>
      ni := ni + 1
      match v.toInt?, w.toInt? with
      | some v, some w => if dsaIn16 v != w then bi := bi + 1
      | _, _ => bi := bi + 1; if bi ≤ 3 then IO.println (vectorDiag "dsa_vectors.txt" ln "I" s!"unparsable record: {line.take 80}")
    | ["S", h, d, q, w, k, sc] =>
      ns := ns + 1
      match h.toNat?, d.toNat?, intList q, intList w, intList k with
      | some h, some d, some q, some w, some k =>
        let got := dsaScore w (rows d q h) k
        let inI64 := decide (-(2 : Int) ^ 63 ≤ got) && decide (got < (2 : Int) ^ 63)
        let ok := match sc.toInt? with
          | some s => inI64 && got == s
          | none => sc == "NONE" && !inI64
        if !ok then
          bs := bs + 1
          if bs ≤ 3 then IO.println (vectorDiag "dsa_vectors.txt" ln "S" s!"H {h} d {d}: got {got}, want {sc}")
      | _, _, _, _, _ => bs := bs + 1; if bs ≤ 3 then IO.println (vectorDiag "dsa_vectors.txt" ln "S" s!"unparsable record: {line.take 80}")
    | ["K", k, scores, tau, nsel, sel] =>
      nk := nk + 1
      -- `tau` is an owned numeric field on EVERY K record, hashed or not (a hashed selection's
      -- threshold is not evaluated, but it must still parse as a signed integer).
      match k.toNat?, scoresSpec scores, tau.toInt?, nsel.toNat? with
      | some k, some sc, some tau, some nsel =>
        let n := sc.length
        let isHashed := sel.startsWith "blake3:"
        if isHashed then hashed := hashed + 1
        -- a hashed selection (n > 64): its values through `selectDsaTopKBySorting` (= `dsaTopK`) and its BLAKE3
        let ok := if isHashed then
            let got := selectDsaTopKBySorting (makeArrayScoresFn sc.toArray) n k
            let joined := String.intercalate "," (got.map toString)
            nsel == min n k && got.length == nsel && sel == "blake3:" ++ encodeHex (Blake3Impl.hash joined.toUTF8.toList)
          else
            let got := dsaTopK (scoresFn sc) n k
            match intList sel with
            | some want => got.map (fun i => (i : Int)) == want && got.length == nsel && dsaTau (scoresFn sc) n k == tau
            | none => false
        if !ok then
          bk := bk + 1
          if bk ≤ 3 then IO.println (vectorDiag "dsa_vectors.txt" ln "K" s!"k {k} n {n}: want {sel.take 60} ({nsel})")
      | _, _, _, _ => bk := bk + 1; if bk ≤ 3 then IO.println (vectorDiag "dsa_vectors.txt" ln "K" s!"unparsable record: {line.take 80}")
    | ts =>
      let tag := ts.headD ""
      if vectorBlankOrComment line then pure ()
      else
        malformed := malformed + 1
        if malformed ≤ 5 then IO.println (vectorDiag "dsa_vectors.txt" ln tag s!"malformed: {line.take 80}")
  if malformed ≠ 0 then fails.modify (· + 1)
  verdict fails s!"DSA_I_VECTORS: {ni} records, {bi} differ" 394 (ni) (bi)
  verdict fails s!"DSA_S_VECTORS: {ns} records, {bs} differ" 400 (ns) (bs)
  verdict fails s!"DSA_K_VECTORS: {nk} records, {bk} differ (the selection and τ by dsaTau; {hashed} hashed: their values by selectDsaTopKBySorting and BLAKE3, τ not evaluated)" 288 (nk) (bk)
  -- The hashed-selection partition has its own literal check and its own diagnostic.
  if hashed ≠ 8 then do
    fails.modify (· + 1)
    IO.println s!"DSA_K_HASHED_SELECTIONS: expected 8, observed {hashed}"
  let f ← fails.get
  if f ≠ 0 then throw (IO.userError s!"{f} famil(ies) differ or read no record")

end K3Q.Conformance
