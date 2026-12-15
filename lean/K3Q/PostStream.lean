module

public import Mathlib.Tactic
public import K3Q.TopP

/-!
# The posts' checks as a state machine (§8.5)

`PostStream::accept`, on public data alone, checking in the Rust's order (one the spec
allows: the checks are a conjunction, `K3Q/PostOrder.lean`): nothing after the
stream is complete (`AfterEnd`); the index is the next one (`Index`); every id is
below the vocabulary (`TokenOutOfVocab`); once the reply has ended, no id
(`Count`); before that, a trench draws one id per drawing pass, or fewer only by
ending the reply: the ids never exceed what `max_output_tokens` leaves (`TooLong`),
the stop token is a post's last id (`AfterStop`), and a post without it holds
exactly its drawing passes' ids, up to the cap (`Count`). A refused post changes
nothing. The reply ENDS at the stop token or at `max_output_tokens` ids; then
`n = |input| + |output|`.

What is proved:
- `accept_posts`: every accepted post is the next index, so the accepted indices are
  `1 … m` (a contiguous prefix);
- `reachable_len`: along ANY accepted sequence from the empty stream, the reply
  never exceeds `max_output_tokens`;
- `accept_after_end`: once the reply has ended (`n` set), a post with an id is refused;
- `accept_after_complete`: once the stream is complete, every post is refused.

- `reachable_inv`, `reachable_replyValid`: for `max_output_tokens > 0`, along every
  accepted sequence no id follows a stop token, `n` is set EXACTLY when the reply has
  ended, to `|input| + |output|`, and so the reply is `ReplyValid`.
-/

public section

namespace K3Q

/-- What a stream checks posts against: the cadence, the input's length, the cap,
the vocabulary and the stop token. -/
structure StreamCfg where
  k : Nat
  input : Nat
  maxOut : Nat
  vocab : Nat
  stop : Option Nat

/-- A stream's state: the posts accepted, the reply so far, and `n` once it has ended. -/
structure StreamState where
  posts : Nat
  output : List Nat
  n : Option Nat

/-- Why a post is refused. -/
inductive PostError
  | afterEnd | index | tokenOutOfVocab | count | tooLong | afterStop
  deriving DecidableEq

@[expose] def isComplete (c : StreamCfg) (s : StreamState) : Bool :=
  match s.n with
  | some n => s.posts == (n + c.k - 1) / c.k
  | none => false

/-- The reply has ended: its last id is the stop token, or it holds `max_output_tokens` ids. -/
@[expose] def endedB (c : StreamCfg) (out : List Nat) : Bool :=
  (match c.stop with | some e => out.getLast? == some e | none => false) || out.length == c.maxOut

/-- The stop token among the ids. -/
@[expose] def hasStop (c : StreamCfg) (ids : List Nat) : Bool :=
  match c.stop with | some e => decide (e ∈ ids) | none => false

/-- The stop token before a post's last id. -/
@[expose] def stopInside (c : StreamCfg) (ids : List Nat) : Bool :=
  match c.stop with | some e => decide (e ∈ ids.dropLast) | none => false

/-- The ids' checks of `PostStream::accept` (after the index and the vocabulary), in its order.
The Rust finds the stop token's FIRST position and refuses unless it is the last:
the same as refusing a stop token before the last id. -/
@[expose] def checkIds (c : StreamCfg) (s : StreamState) (ids : List Nat) : Except PostError Unit :=
  match s.n with
  | some _ => if ids.length ≠ 0 then .error .count else .ok ()
  | none =>
    let j := s.posts + 1
    let first := max ((j - 1) * c.k) (c.input - 1)
    let want := min (j * c.k - first) (c.maxOut - s.output.length)
    let left := c.maxOut - s.output.length
    if want < ids.length ∧ left < ids.length then .error .tooLong
    else if stopInside c ids then .error .afterStop
    else if !hasStop c ids ∧ ids.length ≠ want then .error .count
    else if want < ids.length then .error .count
    else .ok ()

/-- The state after an accepted post. -/
@[expose] def nextState (c : StreamCfg) (s : StreamState) (ids : List Nat) : StreamState :=
  ⟨s.posts + 1, s.output ++ ids,
    if s.n.isNone && endedB c (s.output ++ ids) then some (c.input + (s.output ++ ids).length) else s.n⟩

/-- `PostStream::accept`, in the Rust's order. -/
@[expose] def acceptPost (c : StreamCfg) (s : StreamState) (index : Nat) (ids : List Nat) :
    Except PostError StreamState :=
  if isComplete c s then .error .afterEnd
  else if index ≠ s.posts + 1 then .error .index
  else if ids.any (fun t => c.vocab ≤ t) then .error .tokenOutOfVocab
  else
    match checkIds c s ids with
    | .error e => .error e
    | .ok () => .ok (nextState c s ids)

/-- An accepted post: the early checks pass, the ids' checks pass, and the state is the next one. -/
theorem acceptPost_ok {c : StreamCfg} {s s' : StreamState} {index : Nat} {ids : List Nat}
    (h : acceptPost c s index ids = .ok s') :
    isComplete c s = false ∧ checkIds c s ids = .ok () ∧ s' = nextState c s ids := by
  unfold acceptPost at h
  split_ifs at h
  cases hc : checkIds c s ids <;> simp_all

theorem checkIds_some {c : StreamCfg} {s : StreamState} {ids : List Nat} {n : Nat} (hn : s.n = some n)
    (h : checkIds c s ids = .ok ()) : ids = [] := by
  unfold checkIds at h
  rw [hn] at h
  simp only at h
  split_ifs at h with hz
  simpa using hz

theorem checkIds_none {c : StreamCfg} {s : StreamState} {ids : List Nat} (hn : s.n = none)
    (h : checkIds c s ids = .ok ()) :
    ids.length ≤ c.maxOut - s.output.length ∧ stopInside c ids = false := by
  unfold checkIds at h
  rw [hn] at h
  simp only at h
  split_ifs at h with h1 h2 h3 h4
  exact ⟨by omega, by simpa using h2⟩

/-- The empty stream: no post, no id, the reply not ended. -/
@[expose] def emptyStream : StreamState := ⟨0, [], none⟩

/-- **A stream's start** (spec §8.5, as `PostStream::new`): no post and no id; at
`max_output_tokens = 0` the reply has ENDED before any post, at `n = |input|`.
For `max_output_tokens > 0` it is the empty stream (`streamStart_pos`). -/
@[expose] def streamStart (c : StreamCfg) : StreamState := ⟨0, [], if c.maxOut = 0 then some c.input else none⟩

theorem streamStart_pos {c : StreamCfg} (h0 : 0 < c.maxOut) : streamStart c = emptyStream := by
  simp [streamStart, emptyStream, Nat.pos_iff_ne_zero.mp h0]

/-- The states reachable by accepted posts, from the stream's start. -/
inductive Reachable (c : StreamCfg) : StreamState → Prop
  | empty : Reachable c (streamStart c)
  | step {s s' : StreamState} {index : Nat} {ids : List Nat} :
      Reachable c s → acceptPost c s index ids = .ok s' → Reachable c s'

/-- **Once the reply has ended, a post with an id is refused.** -/
theorem accept_after_end {c : StreamCfg} {s : StreamState} {index : Nat} {ids : List Nat} {n : Nat}
    (hn : s.n = some n) (hids : ids ≠ []) (s' : StreamState) : acceptPost c s index ids ≠ .ok s' := by
  intro h
  exact hids (checkIds_some hn (acceptPost_ok h).2.1)

/-- **Once the stream is complete, every post is refused** (with whichever failing
check's hint: §8.5's checks are a conjunction, `K3Q/PostOrder.lean`). -/
theorem accept_after_complete {c : StreamCfg} {s : StreamState} (hc : isComplete c s = true)
    (index : Nat) (ids : List Nat) (s' : StreamState) : acceptPost c s index ids ≠ .ok s' := by
  intro h
  rw [(acceptPost_ok h).1] at hc
  exact Bool.false_ne_true hc

/-- **Every accepted post advances the count by one**: the accepted indices are `1 … m`. -/
theorem accept_posts {c : StreamCfg} {s s' : StreamState} {index : Nat} {ids : List Nat}
    (h : acceptPost c s index ids = .ok s') : index = s.posts + 1 ∧ s'.posts = s.posts + 1 := by
  have hk := acceptPost_ok h
  unfold acceptPost at h
  refine ⟨?_, by rw [hk.2.2]; rfl⟩
  by_contra hi
  revert h
  split_ifs <;> simp_all

/-- **The reply never exceeds `max_output_tokens`**, along any accepted sequence. -/
theorem reachable_len {c : StreamCfg} {s : StreamState} (hr : Reachable c s) : s.output.length ≤ c.maxOut := by
  induction hr with
  | empty => simp [streamStart]
  | step _ h ih =>
    obtain ⟨_, hck, rfl⟩ := acceptPost_ok h
    simp only [nextState, List.length_append]
    rename_i s _ _ ids _
    cases hn : s.n with
    | some n => rw [checkIds_some hn hck]; simpa using ih
    | none =>
      have := (checkIds_none hn hck).1
      omega

/-! ## The stream's invariant -/

/-- The invariant: no stop token before the reply's last id, and `n` set exactly when
the reply has ended, to `|input| + |output|`. -/
@[expose] def StreamInv (c : StreamCfg) (s : StreamState) : Prop :=
  (∀ e, c.stop = some e → e ∉ s.output.dropLast) ∧
    (s.n = none ↔ endedB c s.output = false) ∧
    (∀ v, s.n = some v → v = c.input + s.output.length)

theorem not_mem_of_dropLast {l : List Nat} {e : Nat} (h1 : e ∉ l.dropLast) (h2 : l.getLast? ≠ some e) :
    e ∉ l := by
  intro hm
  rcases List.eq_nil_or_concat' l with rfl | ⟨l', b, rfl⟩
  · simp at hm
  · simp only [List.dropLast_concat] at h1
    simp only [List.getLast?_concat, ne_eq, Option.some.injEq] at h2
    rcases List.mem_append.mp hm with h | h
    · exact h1 h
    · simp at h; exact h2 h.symm

theorem emptyStream_inv (c : StreamCfg) (h0 : 0 < c.maxOut) : StreamInv c emptyStream := by
  refine ⟨by simp [emptyStream], ?_, by simp [emptyStream]⟩
  simp only [emptyStream, endedB, true_iff]
  cases c.stop <;> simp <;> omega

/-- **The invariant holds after every accepted post.** -/
theorem accept_inv {c : StreamCfg} {s s' : StreamState} {index : Nat} {ids : List Nat}
    (hinv : StreamInv c s) (h : acceptPost c s index ids = .ok s') : StreamInv c s' := by
  obtain ⟨_, hck, rfl⟩ := acceptPost_ok h
  obtain ⟨hstop, hn, hv⟩ := hinv
  cases hns : s.n with
  | some v =>
    have hids := checkIds_some hns hck
    subst hids
    simp only [nextState, List.append_nil, hns, Option.isNone_some, Bool.false_and, Bool.false_eq_true,
      ↓reduceIte]
    exact ⟨hstop, by rw [← hns]; exact hn, by rw [← hns]; exact hv⟩
  | none =>
    obtain ⟨_, hin⟩ := checkIds_none hns hck
    have hend : endedB c s.output = false := hn.mp hns
    refine ⟨?_, ?_, ?_⟩
    · intro e he
      simp only [nextState]
      rcases List.eq_nil_or_concat' ids with rfl | ⟨ids', b, rfl⟩
      · simpa using hstop e he
      · rw [← List.append_assoc, List.dropLast_concat]
        intro hm
        rcases List.mem_append.mp hm with hm | hm
        · have hlast : s.output.getLast? ≠ some e := by
            intro hl
            simp [endedB, he, hl] at hend
          exact not_mem_of_dropLast (hstop e he) hlast hm
        · unfold stopInside at hin
          rw [he] at hin
          simp only [decide_eq_false_iff_not] at hin
          rw [List.dropLast_concat] at hin
          exact hin hm
    · simp only [nextState, hns, Option.isNone_none, Bool.true_and]
      cases endedB c (s.output ++ ids) <;> simp
    · intro v hv'
      simp only [nextState, hns, Option.isNone_none, Bool.true_and] at hv'
      split_ifs at hv' with hb
      simp only [Option.some.injEq] at hv'
      exact hv'.symm

/-- **The invariant along every accepted sequence** (for `max_output_tokens > 0`). -/
theorem reachable_inv {c : StreamCfg} (h0 : 0 < c.maxOut) {s : StreamState} (hr : Reachable c s) :
    StreamInv c s := by
  induction hr with
  | empty => rw [streamStart_pos h0]; exact emptyStream_inv c h0
  | step _ h ih => exact accept_inv ih h

/-- **The reply is VALID along every accepted sequence** (`ReplyValid` of `TopP.lean`:
at most `max_output_tokens` ids, none after a stop token), for `max_output_tokens > 0`. -/
theorem reachable_replyValid {c : StreamCfg} (h0 : 0 < c.maxOut) {s : StreamState} (hr : Reachable c s) :
    ReplyValid s.output c.maxOut c.stop :=
  ⟨reachable_len hr, (reachable_inv h0 hr).1⟩

/-- **At `max_output_tokens = 0`**: the stream starts ENDED at `n = |input|`, so the
first accepted post carries no id and the reply stays EMPTY (the case `reachable_inv`
leaves out). -/
theorem accept_first_zero_cap {c : StreamCfg} (h0 : c.maxOut = 0) {index : Nat} {ids : List Nat}
    {s' : StreamState} (h : acceptPost c (streamStart c) index ids = .ok s') :
    ids = [] ∧ s'.output = [] ∧ s'.n = some c.input := by
  obtain ⟨_, hck, rfl⟩ := acceptPost_ok h
  simp only [checkIds, streamStart, h0, ↓reduceIte] at hck
  split_ifs at hck with hz
  have : ids = [] := List.eq_nil_of_length_eq_zero (by simpa using hz)
  subst this
  simp [nextState, streamStart, h0]

end K3Q

end
