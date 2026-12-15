import Lean.Data.Json
import K3Q.OpsRoot
import K3Q.EvidenceWire
import K3Q.TextVectors

/-!
# Conformance: the trace, start, request and post roots (§8.3–§8.5)

Not part of the library, and it proves nothing: it EVALUATES the library's roots (with
the evaluation-only BLAKE3) on the independent vectors and prints how many differ. Run
from `lean/`: `lake env lean conformance/RootVectors.lean`. A run counts only with exit 0.

- `spec/trace_vectors.json`: a vector's leaf (`valueLeaf` of its values as i64 LE), a
  layer's record (`recordRoot LAYER_TRACE [mid, out]`) and whole trace roots
  (`traceRoot`) over the reference's generated stages;
- `spec/request_vectors.json`: each start's root (`startRoot`) and each request's root
  (`requestRoot`, the input as `u64_leaf`s);
- `spec/posts_vectors.json`: each trench's `opsRoot`, its `postRoot` and the root
  derived over the posts so far (`derivedRoot`).
-/

namespace K3Q.Conformance

open K3Q Lean

def hexOf (bs : List UInt8) : String :=
  String.join (bs.map fun b =>
    let s := String.ofList (Nat.toDigits 16 b.toNat)
    if s.length = 1 then "0" ++ s else s)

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

def digestE (s : String) : Except String Digest := do
  let some b := hexBytes s | throw s!"bad hex {s.take 16}"
  if h : b.length = 32 then return ⟨b, h⟩ else throw s!"not 32 bytes {s.take 16}"

def vecLeaf (vals : List Int) : Digest := valueLeaf (vals.flatMap i64LE)

def stageVals (width j seed : Nat) (extra : Nat) : List Int :=
  (List.range width).map fun i => (((i * 2654435761 + j * 40503 + seed * 97 + extra) % 2 ^ 40 : Nat) : Int) - 2 ^ 39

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
  -- the trace
  let tv ← IO.ofExcept (Json.parse (← IO.FS.readFile "../spec/trace_vectors.json"))
  let tarr (k : String) : IO (Array Json) := IO.ofExcept (tv.getObjValAs? (Array Json) k)
  runAll fails 5 "TRACE_LEAVES" (← tarr "leaves") fun j => do
    return hexOf (vecLeaf (← j.getObjValAs? (Array Int) "vals").toList).val == (← j.getObjValAs? String "leaf")
  runAll fails 3 "TRACE_LAYERS" (← tarr "layers") fun j => do
    let r := recordRoot LAYER_TRACE [← digestE (← j.getObjValAs? String "mid"), ← digestE (← j.getObjValAs? String "out")]
    return hexOf r.val == (← j.getObjValAs? String "record")
  runAll fails 5 "TRACE_ROOTS" (← tarr "traces") fun j => do
    let n ← j.getObjValAs? Nat "n"
    let w ← j.getObjValAs? Nat "width"
    let seed ← j.getObjValAs? Nat "seed"
    let layers := (List.range (n - 1)).map fun l =>
      recordRoot LAYER_TRACE [vecLeaf (stageVals w l seed 7919), vecLeaf (stageVals w (l + 1) seed 0)]
    return hexOf (traceRoot (vecLeaf (stageVals w 0 seed 0)) layers).val == (← j.getObjValAs? String "root")
  -- the start and the request
  let rq ← IO.ofExcept (Json.parse (← IO.FS.readFile "../spec/request_vectors.json"))
  let starts ← IO.ofExcept (rq.getObjValAs? (Array Json) "starts")
  let startOf (s : Json) : Except String Digest := do
    return startRoot (← digestE (← s.getObjValAs? String "spec_root")) (← digestE (← s.getObjValAs? String "model_root"))
      (← digestE (← s.getObjValAs? String "state_root"))
  runAll fails 3 "START_ROOTS" starts fun s => do
    return hexOf (← startOf s).val == (← s.getObjValAs? String "root")
  runAll fails 6 "REQUEST_ROOTS" (← IO.ofExcept (rq.getObjValAs? (Array Json) "requests")) fun j => do
    let some st := starts[(← j.getObjValAs? Nat "start")]? | throw "no start"
    let input ← j.getObjValAs? (Array Nat) "input_tokens"
    let some nb := hexBytes (← j.getObjValAs? String "client_nonce") | throw "nonce"
    if h : nb.length = 32 then
      let r := requestRoot (← startOf st) (input.toList.map u64Leaf) (← j.getObjValAs? Nat "max_output_tokens")
        (← j.getObjValAs? Nat "temperature_q12") (← j.getObjValAs? Nat "top_p_q16") ⟨nb, h⟩
        (← j.getObjValAs? Nat "state_commit_interval")
      return hexOf r.val == (← j.getObjValAs? String "root")
    else throw "nonce length"
  -- the posts
  let pv ← IO.ofExcept (Json.parse (← IO.FS.readFile "../spec/posts_vectors.json"))
  let mut nt := 0
  let mut bad := 0
  let mut groups := 0
  let mut groupSizes : List Nat := []
  for p in ← IO.ofExcept (pv.getObjValAs? (Array Json) "posts") do
    groups := groups + 1
    let req ← IO.ofExcept (digestE (← IO.ofExcept (p.getObjValAs? String "request")))
    let mut roots : List Digest := []
    let mut inGroup := 0
    for t in ← IO.ofExcept (p.getObjValAs? (Array Json) "trenches") do
      inGroup := inGroup + 1
      nt := nt + 1
      let ok : Except String Bool := do
        let traces ← (← t.getObjValAs? (Array String) "trace_roots").toList.mapM digestE
        let ops := opsRoot traces (← digestE (← t.getObjValAs? String "state_root"))
        let post := postRoot (← t.getObjValAs? Nat "index") ((← t.getObjValAs? (Array Nat) "ids").toList.map u64Leaf) ops
        let derived := derivedRoot req (roots ++ [post])
        return hexOf ops.val == (← t.getObjValAs? String "ops_root") && hexOf post.val == (← t.getObjValAs? String "post_root")
          && hexOf derived.val == (← t.getObjValAs? String "derived_root")
      match ok with
      | .ok true => pure ()
      | .ok false => bad := bad + 1
      | .error e => bad := bad + 1; IO.println s!"POSTS: unreadable: {e}"
      -- the next trench's derived root covers this post too
      match (do
        let traces ← (← t.getObjValAs? (Array String) "trace_roots").toList.mapM digestE
        return postRoot (← t.getObjValAs? Nat "index") ((← t.getObjValAs? (Array Nat) "ids").toList.map u64Leaf)
          (opsRoot traces (← digestE (← t.getObjValAs? String "state_root"))) : Except String Digest) with
      | .ok post => roots := roots ++ [post]
      | .error _ => pure ()
    groupSizes := groupSizes ++ [inGroup]
  verdict fails s!"POST_ROOTS: {nt} trenches (ops, post and derived roots), {bad} differ" 6 (nt) (bad)
  -- The post groups have their own literal checks, independent of the total.
  if groups ≠ 2 then do
    fails.modify (· + 1)
    IO.println s!"POST_GROUPS: expected 2, observed {groups}"
  if groupSizes.any (· ≠ 3) then do
    fails.modify (· + 1)
    IO.println s!"POST_GROUP_TRENCHES: expected 3 in each group, observed {groupSizes}"
  -- The control on those two partitions: an empty group is refused, and 2 + 4 (total 6) is refused per group.
  let groupShapeOk (sizes : List Nat) : Bool := sizes.length = 2 && sizes.all (· = 3)
  let shapeCases : List (List Nat) := [[3, 3], [0, 3, 3], [2, 4]]
  let shapeWant : List Bool := [true, false, false]
  let shapeBad := (shapeCases.zip shapeWant).filter (fun (sz, want) => groupShapeOk sz != want) |>.length
  verdict fails s!"ROOT_GROUP_SHAPE_CONTROLS: {shapeCases.length} cases, {shapeBad} differ" 3 (shapeCases.length) (shapeBad)
  let f ← fails.get
  if f ≠ 0 then throw (IO.userError s!"{f} famil(ies) differ or read no record")

end K3Q.Conformance
