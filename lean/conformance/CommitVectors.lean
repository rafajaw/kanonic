import Lean.Data.Json
import K3Q.ModelRoot

/-!
# Conformance: the checkpoint commitment (§3.5) and the spec root (§8.6)

Not part of the library, and it proves nothing: it EVALUATES the library's `blake3`
(the evaluation-only implementation), `fileEntry`, `specRoot`, `fileSet` and
`modelRoot` (`K3Q/SpecRoot.lean`, `K3Q/ModelRoot.lean`) on `spec/commit_vectors.json`
(`reference/commit_vectors.py`) and prints how many differ. Run from `lean/`:
`lake env lean conformance/CommitVectors.lean`. A run counts only with exit 0.

- `blake3`: the hash of `i mod 251` for `len` bytes;
- `files`: a file's bytes (`(31·i + seed) mod 251`), its BLAKE3 and its entry;
- `specs`: the spec root over the files' entries, in the given order;
- `dirs`: the directory's file set (`fileSet`: the selection and the byte-wise name
  order) equals the vector's `committed`, and `modelRoot` its root;
- `slices`: `Blake3Impl.openSlice` gives the covering chunks' range and the sibling chaining
  values, and `Blake3Impl.verifySlice` returns exactly the range's bytes; a changed chaining
  value, covered bytes one short, or an extra chaining value appended are refused
  (evaluation-only definitions).
-/

namespace K3Q.Conformance

open K3Q Lean

def hexOf (bs : List UInt8) : String :=
  String.join (bs.map fun b =>
    let s := String.ofList (Nat.toDigits 16 b.toNat)
    if s.length = 1 then "0" ++ s else s)

def content (seed n : Nat) : List UInt8 := (List.range n).map fun i => ((31 * i + seed) % 251).toUInt8

def ckptOf (j : Json) : Except String CkptFile := do
  let name ← j.getObjValAs? String "name"
  let len ← j.getObjValAs? Nat "len"
  let seed ← j.getObjValAs? Nat "seed"
  return ⟨name, len, (blake3 (content seed len)).val⟩

/-- A family's verdict: printed, and counted as a FAILURE when any record differs or `n ≠ expected`, so the run
exits nonzero. -/
def verdict (fails : IO.Ref Nat) (line : String) (expected n bad : Nat) : IO Unit := do
  IO.println line
  if bad ≠ 0 ∨ n ≠ expected then fails.modify (· + 1)

def runAll (fails : IO.Ref Nat) (expected : Nat) (name : String) (xs : Array Json) (f : Json → Except String Bool) : IO Unit := do
  let mut bad := 0
  for x in xs do
    match f x with
    | .ok true => pure ()
    | .ok false => bad := bad + 1
    | .error e => bad := bad + 1; IO.println s!"{name}: unreadable: {e}"
  verdict fails s!"{name}: {xs.size} records, {bad} differ" expected (xs.size) (bad)

#eval show IO Unit from do
  let fails ← IO.mkRef 0
  let d ← IO.ofExcept (Json.parse (← IO.FS.readFile "../spec/commit_vectors.json"))
  let arr (k : String) : IO (Array Json) := IO.ofExcept (d.getObjValAs? (Array Json) k)
  runAll fails 28 "COMMIT_BLAKE3" (← arr "blake3") fun j => do
    let n ← j.getObjValAs? Nat "len"
    return hexOf (blake3 ((List.range n).map fun i => (i % 251).toUInt8)).val == (← j.getObjValAs? String "hash")
  runAll fails 18 "COMMIT_FILES" (← arr "files") fun j => do
    let f ← ckptOf j
    return hexOf f.hash == (← j.getObjValAs? String "hash") &&
      hexOf (fileEntry f.spec).val == (← j.getObjValAs? String "entry")
  runAll fails 3 "COMMIT_SPECS" (← arr "specs") fun j => do
    let fs ← (← j.getObjValAs? (Array Json) "files").toList.mapM ckptOf
    return hexOf (specRoot (fs.map CkptFile.spec)).val == (← j.getObjValAs? String "root")
  runAll fails 4 "COMMIT_DIRS" (← arr "dirs") fun j => do
    let fs ← (← j.getObjValAs? (Array Json) "files").toList.mapM ckptOf
    let committed ← j.getObjValAs? (Array String) "committed"
    return (fileSet fs).map (·.name) == committed.toList && hexOf (modelRoot fs).val == (← j.getObjValAs? String "root")
  let mut sbad := 0
  let mut negs := 0
  let mut negsRefused := 0
  for j in ← arr "slices" do
    let n ← IO.ofExcept (j.getObjValAs? Nat "len")
    let seed ← IO.ofExcept (j.getObjValAs? Nat "seed")
    let start ← IO.ofExcept (j.getObjValAs? Nat "start")
    let sl ← IO.ofExcept (j.getObjValAs? Nat "slice_len")
    let wantFrom ← IO.ofExcept (j.getObjValAs? Nat "chunks_from")
    let wantTo ← IO.ofExcept (j.getObjValAs? Nat "chunks_to")
    let wantCvs ← IO.ofExcept (j.getObjValAs? (Array String) "cvs")
    let data := content seed n
    let (cf, ct, cvs) := Blake3Impl.openSlice ⟨data.toArray⟩ start sl
    let covered := (data.drop cf).take (ct - cf)
    let h := (blake3 data).val
    let ok := cf == wantFrom && ct == wantTo && cvs.map hexOf == wantCvs.toList &&
      Blake3Impl.verifySlice h n start sl covered cvs == some ((data.drop start).take sl)
    if !ok then sbad := sbad + 1
    -- the negatives: a chaining value with one byte changed, and the covered bytes one short, are refused
    match cvs with
    | c :: rest =>
      negs := negs + 1
      let c' := (c.headD 0 + 1) :: c.tail
      if (Blake3Impl.verifySlice h n start sl covered (c' :: rest)).isNone then negsRefused := negsRefused + 1
    | [] => pure ()
    negs := negs + 1
    if (Blake3Impl.verifySlice h n start sl covered.dropLast cvs).isNone then negsRefused := negsRefused + 1
    -- and an extra chaining value appended (a defender padding the opening)
    negs := negs + 1
    if (Blake3Impl.verifySlice h n start sl covered (cvs ++ [List.replicate 32 0])).isNone then negsRefused := negsRefused + 1
  verdict fails s!"COMMIT_SLICES: {(← arr "slices").size} records, {sbad} differ (openSlice, and verifySlice returning the range)" 111 ((← arr "slices").size) (sbad)
  verdict fails s!"COMMIT_SLICES_TAMPERED: {negs} tampered openings, {negs - negsRefused} accepted (should be refused)" 305 (negs) (negs - negsRefused)
  let f ← fails.get
  if f ≠ 0 then throw (IO.userError s!"{f} famil(ies) differ or read no record")

end K3Q.Conformance
