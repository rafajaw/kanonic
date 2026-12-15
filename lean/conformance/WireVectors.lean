import Lean.Data.Json
import K3Q.RequestWire
import K3Q.PostStream
import K3Q.PostOrder

/-!
# Conformance: the request's bytes and the post stream's checks against the vectors

Not part of the library, and it proves nothing: it EVALUATES Lean's definitions on the
independent vectors (`reference/request_vectors.py`, `reference/posts_vectors.py`,
written from the spec text) and prints how many differ. Run from `lean/`:
`lake env lean conformance/WireVectors.lean`.

- `spec/request_vectors.json`, `requests`: each request's fields (with its start's
  three roots) encode, by `encodeRequest`, to exactly the `encoded` bytes, and those
  bytes decode, by `decodeRequest`, to exactly the fields;
- `spec/posts_vectors.json`, `streams`: each case's posts, fed in order to
  `acceptPost` from the empty stream until the first refusal, give the case's
  accepted count, a refusal exactly where the case lists failing checks (`causes`) with
  the refusal's hint among them, whether the stream is complete, and `n` (`passes`: set
  exactly when the reply has ended);
- the same streams, `postRefusals` (`K3Q/PostOrder.lean`, every check judged on its own):
  every accepted post fails no check, and at the refused post the failing checks are
  exactly the case's `causes`, in the spec's listing (§8.5's checks are a conjunction:
  which one a refusal names is a hint).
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

/-! ## The requests -/

def checkRequest (starts : Array Json) (r : Json) : Except String (Option String) := do
  let si ← r.getObjValAs? Nat "start"
  let st ← match starts[si]? with
    | some st => pure st
    | none => throw s!"no start {si}"
  let spec ← hexE (← st.getObjValAs? String "spec_root")
  let model ← hexE (← st.getObjValAs? String "model_root")
  let state ← hexE (← st.getObjValAs? String "state_root")
  let input ← r.getObjValAs? (Array Nat) "input_tokens"
  let req : ReqBytes := {
    spec := spec, model := model, state := state, input := input.toList,
    maxOut := ← r.getObjValAs? Nat "max_output_tokens", temp := ← r.getObjValAs? Nat "temperature_q12",
    topP := ← r.getObjValAs? Nat "top_p_q16", nonce := ← hexE (← r.getObjValAs? String "client_nonce"),
    k := ← r.getObjValAs? Nat "state_commit_interval" }
  let enc ← hexE (← r.getObjValAs? String "encoded")
  if encodeRequest req != enc then return some s!"request (input {input.size}): encodeRequest differs"
  if decodeRequest enc != some req then return some s!"request (input {input.size}): decodeRequest differs"
  return none

/-! ## The post streams -/

def errName : PostError → String
  | .afterEnd => "AfterEnd" | .index => "Index" | .tokenOutOfVocab => "TokenOutOfVocab"
  | .count => "Count" | .tooLong => "TooLong" | .afterStop => "AfterStop"

/-- Feed the posts in order until the first refusal: the accepted count, the refusal, the state. -/
def runStream (c : StreamCfg) : List (Nat × List Nat) → StreamState → Nat → Nat × Option PostError × StreamState
  | [], s, n => (n, none, s)
  | (i, ids) :: ps, s, n =>
    match acceptPost c s i ids with
    | .ok s' => runStream c ps s' (n + 1)
    | .error e => (n, some e, s)

def checkStream (j : Json) : Except String (Option String) := do
  let c : StreamCfg := {
    k := ← j.getObjValAs? Nat "k", input := ← j.getObjValAs? Nat "input",
    maxOut := ← j.getObjValAs? Nat "max_output_tokens", vocab := ← j.getObjValAs? Nat "vocab",
    stop := some (← j.getObjValAs? Nat "stop") }
  let posts ← (← j.getObjValAs? (Array Json) "posts").toList.mapM fun p => do
    return ((← p.getObjValAs? Nat "index"), (← p.getObjValAs? (Array Nat) "ids").toList)
  let wantAcc ← j.getObjValAs? Nat "accepted"
  let causes := (← j.getObjValAs? (Array String) "causes").toList
  let wantComplete ← j.getObjValAs? Bool "complete"
  let wantN ← j.getObjValAs? (Option Nat) "passes"
  let (acc, err, s) := runStream c posts (streamStart c) 0
  let got := (acc, err.isSome, isComplete c s, s.n)
  let want := (wantAcc, !causes.isEmpty, wantComplete, wantN)
  let hintOk := match err with | some e => causes.contains (errName e) | none => true
  if got == want && hintOk then return none
  return some s!"stream (input {c.input}, k {c.k}, cap {c.maxOut}, {posts.length} posts): got {got} (hint {err.map errName}), want {want} (causes {causes})"

/-- Along the posts until the first refusal: every accepted post fails no check, and the refused one exactly the named one. -/
def checkRefusals (j : Json) : Except String (Option String) := do
  let c : StreamCfg := {
    k := ← j.getObjValAs? Nat "k", input := ← j.getObjValAs? Nat "input",
    maxOut := ← j.getObjValAs? Nat "max_output_tokens", vocab := ← j.getObjValAs? Nat "vocab",
    stop := some (← j.getObjValAs? Nat "stop") }
  let posts ← (← j.getObjValAs? (Array Json) "posts").toList.mapM fun p => do
    return ((← p.getObjValAs? Nat "index"), (← p.getObjValAs? (Array Nat) "ids").toList)
  let causes := (← j.getObjValAs? (Array String) "causes").toList
  let mut s := streamStart c
  for (i, ids) in posts do
    let rs := postRefusals c s i ids
    match acceptPost c s i ids with
    | .ok s' =>
      if !rs.isEmpty then return some s!"refusals: an accepted post {i} fails {rs.map errName}"
      s := s'
    | .error _ =>
      if rs.map errName != causes then
        return some s!"refusals: the refused post {i} fails {rs.map errName}, the vectors' causes {causes}"
      return none
  if !causes.isEmpty then return some "refusals: no post refused, the vectors owe one"
  return none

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
    | .ok (some msg) => bad := bad + 1; IO.println msg
    | .error e => bad := bad + 1; IO.println s!"{name}: unreadable: {e}"
  verdict fails s!"{name}: {xs.size} records, {bad} differ" expected (xs.size) (bad)
  return bad

#eval show IO Unit from do
  let fails ← IO.mkRef 0
  let rq ← IO.ofExcept (Json.parse (← IO.FS.readFile "../spec/request_vectors.json"))
  let starts ← IO.ofExcept (rq.getObjValAs? (Array Json) "starts")
  let reqs ← IO.ofExcept (rq.getObjValAs? (Array Json) "requests")
  let _ ← runAll fails 6 "REQUEST_VECTORS" reqs (checkRequest starts)
  let pv ← IO.ofExcept (Json.parse (← IO.FS.readFile "../spec/posts_vectors.json"))
  let streams ← IO.ofExcept (pv.getObjValAs? (Array Json) "streams")
  let _ ← runAll fails 21 "STREAM_VECTORS" streams checkStream
  let _ ← runAll fails 21 "STREAM_REFUSALS" streams checkRefusals
  let f ← fails.get
  if f ≠ 0 then throw (IO.userError s!"{f} famil(ies) differ or read no record")

end K3Q.Conformance
