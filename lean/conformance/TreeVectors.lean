import Lean.Data.Json
import K3Q.Opening

/-!
# Conformance: the tree rules (§8.3) against `spec/tree_vectors.json`

Not part of the library, and it proves nothing: it EVALUATES the library's tree rules
(`valueLeaf`, `innerNode`, `tree`, `recordRoot`, `listRoot` in `K3Q/Tree.lean`;
`openRoot` in `K3Q/Opening.lean`), with BLAKE3 the evaluation-only implementation
attached to the opaque `blake3` (`K3Q/Blake3Impl.lean`, checked first by
`conformance/Blake3Vectors.lean`), on every record of the independent vectors
(`reference/tree_vectors.py`) and prints how many differ. Run from `lean/`:
`lake env lean conformance/TreeVectors.lean`. A run counts only with exit 0.

- `leaves`: `valueLeaf(value)`; `nodes`: `innerNode(left, right)`; `merkles`:
  `tree(nodes)`; `records`: `recordRoot(tag, fields)`; `lists`: `listRoot(tag, items)`;
- `paths`: the opening of item `index` of `count` items (`valueLeaf(pattern(8, i))`,
  `pattern(n, s) = (31·i + s) mod 251`) through its `siblings` recomputes `root`.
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

def digestE (s : String) : Except String Digest := do
  let b ← hexE s
  if h : b.length = 32 then return ⟨b, h⟩ else throw s!"not 32 bytes: {s.take 20}"

def digests (j : Json) (k : String) : Except String (List Digest) := do
  (← j.getObjValAs? (Array String) k).toList.mapM digestE

def pattern (n s : Nat) : List UInt8 := (List.range n).map fun i => ((31 * i + s) % 251).toUInt8

def same (d : Digest) (want : String) : Except String Bool := do
  return d.val == (← hexE want)

/-- A family's verdict: printed, and counted as a FAILURE when any record differs or `n ≠ expected`, so the run
exits nonzero. -/
def verdict (fails : IO.Ref Nat) (line : String) (expected n bad : Nat) : IO Unit := do
  IO.println line
  if bad ≠ 0 ∨ n ≠ expected then fails.modify (· + 1)

def runAll (fails : IO.Ref Nat) (expected : Nat) (name : String) (xs : Array Json) (f : Json → Except String Bool) : IO Nat := do
  let mut bad := 0
  for x in xs do
    match f x with
    | .ok true => pure ()
    | .ok false => bad := bad + 1
    | .error e => bad := bad + 1; IO.println s!"{name}: unreadable: {e}"
  verdict fails s!"{name}: {xs.size} records, {bad} differ" expected (xs.size) (bad)
  return bad

#eval show IO Unit from do
  let fails ← IO.mkRef 0
  let d ← IO.ofExcept (Json.parse (← IO.FS.readFile "../spec/tree_vectors.json"))
  let arr (k : String) : IO (Array Json) := IO.ofExcept (d.getObjValAs? (Array Json) k)
  let _ ← runAll fails 10 "TREE_LEAVES" (← arr "leaves") fun j => do
    same (valueLeaf (← hexE (← j.getObjValAs? String "value"))) (← j.getObjValAs? String "leaf")
  let _ ← runAll fails 1 "TREE_NODES" (← arr "nodes") fun j => do
    same (innerNode (← digestE (← j.getObjValAs? String "left")) (← digestE (← j.getObjValAs? String "right")))
      (← j.getObjValAs? String "node")
  let _ ← runAll fails 17 "TREE_MERKLES" (← arr "merkles") fun j => do
    match tree (← digests j "nodes") with
    | some r => same r (← j.getObjValAs? String "root")
    | none => return false
  let _ ← runAll fails 6 "TREE_RECORDS" (← arr "records") fun j => do
    same (recordRoot (tag (← j.getObjValAs? String "tag")) (← digests j "fields")) (← j.getObjValAs? String "root")
  let _ ← runAll fails 8 "TREE_LISTS" (← arr "lists") fun j => do
    same (listRoot (tag (← j.getObjValAs? String "tag")) (← digests j "items")) (← j.getObjValAs? String "root")
  let _ ← runAll fails 68 "TREE_PATHS" (← arr "paths") fun j => do
    let count ← j.getObjValAs? Nat "count"
    let index ← j.getObjValAs? Nat "index"
    match openRoot 64 index count (valueLeaf (pattern 8 index)) (← digests j "siblings") with
    | some r => same r (← j.getObjValAs? String "root")
    | none => return false
  let f ← fails.get
  if f ≠ 0 then throw (IO.userError s!"{f} famil(ies) differ or read no record")

end K3Q.Conformance
