module

public import Mathlib.Tactic
public import K3Q.PostStream
public import K3Q.DecisionStream

/-!
# The posting checks in any order (§8.5)

§8.5 lists the checks at posting time. A post is accepted exactly when every check holds, and
a refused post changes nothing. When several checks fail, an implementation names any one of
them: the order of the checks is not part of the protocol.
This file states what that asks of an implementation and proves that the order changes only
a refusal's name:
- `postRefusals`: every check that fails, each judged on its own (in the spec's listing, which
  is not a checking order);
- `checkIds_ok_iff`, `checkIds_error_mem`, `acceptPost_ok_iff`, `acceptPost_error_mem`:
  `acceptPost` (the Rust's order) accepts exactly when no check fails, and its refusal is
  one of the failing checks;
- `Conforms`: an implementation of the posting checks as the spec states them;
  `conforms_acceptPost`;
- `conforms_ok_iff`, `conforms_same`, `conforms_run`: any two conforming implementations
  accept the same posts, reach the same state, and so the same state along any sequence of
  offered posts. With `g := acceptPost`, every theorem of `PostStream.lean` about accepted
  posts holds of each of them;
- the decision posts (§8.8) the same: `decRefusals`, `decLastRefusals`;
  `decAccept_ok_iff`, `decAccept_error_mem`, `decAcceptLast_ok_iff`,
  `decAcceptLast_error_mem`.
-/

public section

namespace K3Q

/-- The checks on a post's ids (after the index and the vocabulary) that fail, each on its own:
`TooLong`, `AfterStop`, and `Count` once whichever of its two conditions holds. -/
@[expose] def idsRefusals (c : StreamCfg) (s : StreamState) (ids : List Nat) : List PostError :=
  match s.n with
  | some _ => if ids.length ≠ 0 then [.count] else []
  | none =>
    let j := s.posts + 1
    let first := max ((j - 1) * c.k) (c.input - 1)
    let want := min (j * c.k - first) (c.maxOut - s.output.length)
    let left := c.maxOut - s.output.length
    (if want < ids.length ∧ left < ids.length then [.tooLong] else []) ++
    (if stopInside c ids then [.afterStop] else []) ++
    (if (!hasStop c ids ∧ ids.length ≠ want) ∨ want < ids.length then [.count] else [])

/-- **Every check of §8.5 that fails on a post**, each judged on its own. -/
@[expose] def postRefusals (c : StreamCfg) (s : StreamState) (index : Nat) (ids : List Nat) : List PostError :=
  (if isComplete c s then [.afterEnd] else []) ++
  (if index ≠ s.posts + 1 then [.index] else []) ++
  (if ids.any (fun t => c.vocab ≤ t) then [.tokenOutOfVocab] else []) ++
  idsRefusals c s ids

theorem checkIds_ok_iff (c : StreamCfg) (s : StreamState) (ids : List Nat) :
    checkIds c s ids = .ok () ↔ idsRefusals c s ids = [] := by
  unfold checkIds idsRefusals
  cases s.n with
  | some n => by_cases h : ids.length ≠ 0 <;> simp [h]
  | none =>
    dsimp only
    split_ifs <;> simp <;> tauto

theorem checkIds_error_mem {c : StreamCfg} {s : StreamState} {ids : List Nat} {e : PostError}
    (h : checkIds c s ids = .error e) : e ∈ idsRefusals c s ids := by
  unfold checkIds at h
  unfold idsRefusals
  cases hn : s.n with
  | some n =>
    rw [hn] at h
    simp only at h
    split_ifs at h with h1
    · cases h; simp [h1]
  | none =>
    rw [hn] at h
    dsimp only at h ⊢
    split_ifs at h <;> cases h <;> simp_all

/-- **`acceptPost` accepts exactly when no check fails**, and then reaches `nextState`. -/
theorem acceptPost_ok_iff (c : StreamCfg) (s : StreamState) (index : Nat) (ids : List Nat) :
    (∃ s', acceptPost c s index ids = .ok s') ↔ postRefusals c s index ids = [] := by
  unfold acceptPost postRefusals
  cases hc : checkIds c s ids with
  | error e =>
    have hne : idsRefusals c s ids ≠ [] := fun h0 => by
      rw [(checkIds_ok_iff c s ids).2 h0] at hc
      cases hc
    split_ifs <;> simp_all
  | ok u =>
    cases u
    have h0 : idsRefusals c s ids = [] := (checkIds_ok_iff c s ids).1 hc
    split_ifs <;> simp_all

theorem acceptPost_ok_next {c : StreamCfg} {s s' : StreamState} {index : Nat} {ids : List Nat}
    (h : acceptPost c s index ids = .ok s') : s' = nextState c s ids :=
  (acceptPost_ok h).2.2

/-- **`acceptPost`'s refusal is one of the failing checks.** -/
theorem acceptPost_error_mem {c : StreamCfg} {s : StreamState} {index : Nat} {ids : List Nat} {e : PostError}
    (h : acceptPost c s index ids = .error e) : e ∈ postRefusals c s index ids := by
  unfold acceptPost at h
  unfold postRefusals
  cases hc : checkIds c s ids with
  | error e' =>
    have hm := checkIds_error_mem hc
    split_ifs at h <;> simp_all
  | ok u =>
    split_ifs at h <;> simp_all

/-- **An implementation of the posting checks as §8.5 states them:** it accepts, reaching the
next state, exactly when no check fails; otherwise it refuses by the name of a failing check. -/
@[expose] def Conforms (f : StreamCfg → StreamState → Nat → List Nat → Except PostError StreamState) : Prop :=
  ∀ c s index ids,
    (postRefusals c s index ids = [] → f c s index ids = .ok (nextState c s ids)) ∧
    (postRefusals c s index ids ≠ [] → ∃ e ∈ postRefusals c s index ids, f c s index ids = .error e)

theorem conforms_acceptPost : Conforms acceptPost := by
  intro c s index ids
  refine ⟨fun h => ?_, fun h => ?_⟩
  · obtain ⟨s', hs'⟩ := (acceptPost_ok_iff c s index ids).2 h
    rw [hs', acceptPost_ok_next hs']
  · cases ha : acceptPost c s index ids with
    | ok s' => exact absurd ((acceptPost_ok_iff c s index ids).1 ⟨s', ha⟩) h
    | error e => exact ⟨e, acceptPost_error_mem ha, rfl⟩

/-- A conforming implementation accepts exactly when no check fails. -/
theorem conforms_ok_iff {f} (hf : Conforms f) (c : StreamCfg) (s : StreamState) (index : Nat) (ids : List Nat) :
    (∃ s', f c s index ids = .ok s') ↔ postRefusals c s index ids = [] := by
  constructor
  · rintro ⟨s', hs'⟩
    by_contra h
    obtain ⟨e, -, he⟩ := (hf c s index ids).2 h
    rw [hs'] at he
    cases he
  · intro h
    exact ⟨_, (hf c s index ids).1 h⟩

/-- **The order changes only a refusal's name:** two conforming implementations accept the same
post and reach the same state. -/
theorem conforms_same {f g} (hf : Conforms f) (hg : Conforms g) (c : StreamCfg) (s s' : StreamState)
    (index : Nat) (ids : List Nat) : f c s index ids = .ok s' ↔ g c s index ids = .ok s' := by
  by_cases h : postRefusals c s index ids = []
  · rw [(hf c s index ids).1 h, (hg c s index ids).1 h]
  · obtain ⟨e, -, he⟩ := (hf c s index ids).2 h
    obtain ⟨e', -, he'⟩ := (hg c s index ids).2 h
    rw [he, he']
    simp

/-- Offer posts in turn from a state; a refused post changes nothing. -/
@[expose] def runPosts (f : StreamCfg → StreamState → Nat → List Nat → Except PostError StreamState)
    (c : StreamCfg) : StreamState → List (Nat × List Nat) → StreamState
  | s, [] => s
  | s, (index, ids) :: ps =>
    runPosts f c (match f c s index ids with | .ok s' => s' | .error _ => s) ps

/-- **Along any sequence of offered posts, two conforming implementations reach the same state.** -/
theorem conforms_run {f g} (hf : Conforms f) (hg : Conforms g) (c : StreamCfg) :
    ∀ (s : StreamState) (ps : List (Nat × List Nat)), runPosts f c s ps = runPosts g c s ps
  | s, [] => rfl
  | s, (index, ids) :: ps => by
    simp only [runPosts]
    have hstep : (match f c s index ids with | .ok s' => s' | .error _ => s) =
        (match g c s index ids with | .ok s' => s' | .error _ => s) := by
      by_cases h : postRefusals c s index ids = []
      · rw [(hf c s index ids).1 h, (hg c s index ids).1 h]
      · obtain ⟨e, -, he⟩ := (hf c s index ids).2 h
        obtain ⟨e', -, he'⟩ := (hg c s index ids).2 h
        rw [he, he']
    rw [hstep]
    exact conforms_run hf hg c _ ps

/-! ## The decision posts (§8.8) -/

/-- Every check of a decision claim's trench post that fails, each judged on its own. -/
@[expose] def decRefusals (c : DecCfg) (s : DecState) (index ids : Nat) : List DecPostError :=
  (if s.last = true ∨ c.trenches < s.posts + 1 then [.afterEnd] else []) ++
  (if index ≠ s.posts + 1 then [.index] else []) ++
  (if s.posts + 1 = c.trenches ∨ ids ≠ 0 then [.ids] else [])

/-- Every check of a decision post that fails, each judged on its own. -/
@[expose] def decLastRefusals (c : DecCfg) (s : DecState) (index : Nat) (score : List Nat) : List DecPostError :=
  (if s.last = true then [.afterEnd] else []) ++
  (if index ≠ s.posts + 1 ∨ s.posts + 1 ≠ c.trenches then [.index] else []) ++
  (if score.length ≠ c.options then [.scoreLen] else []) ++
  (if score.any (fun p => 65536 < p) then [.scoreRange] else []) ++
  (if ¬ ScoreSumOk c.options score then [.scoreSum] else [])

/-- **A trench post is accepted exactly when no check fails.** -/
theorem decAccept_ok_iff (c : DecCfg) (s : DecState) (index ids : Nat) :
    (∃ s', decAccept c s index ids = .ok s') ↔ decRefusals c s index ids = [] := by
  unfold decAccept decRefusals
  split_ifs <;> simp_all

theorem decAccept_error_mem {c : DecCfg} {s : DecState} {index ids : Nat} {e : DecPostError}
    (h : decAccept c s index ids = .error e) : e ∈ decRefusals c s index ids := by
  unfold decAccept at h
  unfold decRefusals
  split_ifs at h <;> cases h <;> simp_all

/-- **A decision post is accepted exactly when no check fails.** -/
theorem decAcceptLast_ok_iff (c : DecCfg) (s : DecState) (index : Nat) (score : List Nat) :
    (∃ s', decAcceptLast c s index score = .ok s') ↔ decLastRefusals c s index score = [] := by
  unfold decAcceptLast decLastRefusals
  split_ifs <;> simp_all

theorem decAcceptLast_error_mem {c : DecCfg} {s : DecState} {index : Nat} {score : List Nat} {e : DecPostError}
    (h : decAcceptLast c s index score = .error e) : e ∈ decLastRefusals c s index score := by
  unfold decAcceptLast at h
  unfold decLastRefusals
  split_ifs at h <;> cases h <;> simp_all

end K3Q

end
