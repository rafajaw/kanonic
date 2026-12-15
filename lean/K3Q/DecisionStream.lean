module

public import Mathlib.Tactic
public import K3Q.PostStream

/-!
# The decision claim's posts as a state machine (§8.8)

`DecisionStream::accept` and `accept_last`, on public data alone. A decision claim
has `T = ⌈|input| / K⌉` posts: the trenches `1 … T−1`, each drawing nothing, then
the decision post, index `T`, with one Q0.16 probability per option, each at most
65536, summing to 65536 within `m/2` for `m` options (the roundings). The checks, in
the Rust's order (one the spec allows: they are a conjunction, `K3Q/PostOrder.lean`):
- a trench: nothing after the last post or past `T` (`AfterEnd`); the index is the
  next one (`Index`); the next index is not `T` (`Ids`: the last post is the
  decision post); no ids (`Ids`);
- the last post: nothing after it (`AfterEnd`); the index is the next one AND `T`
  (`Index`); the score's length is `m` (`ScoreLen`); every value at most 65536
  (`ScoreRange`); the sum within `m/2` of 65536 (`ScoreSum`).

What is proved:
- `trenches_cover`: `T` is the ceiling (`|input| ≤ T·K < |input| + K`);
- `decAccept_ok`, `decAcceptLast_ok`: what an accepted post is (the next index; a
  trench draws nothing and is never the `T`-th; the last post is the `T`-th and its
  score has `m` values, each at most 65536, summing to within `m/2` of 65536);
- `decReachable_inv`: along ANY accepted sequence, fewer than `T` trenches are accepted
  (or none), and once the last post is, there are exactly `T − 1`;
- `decReachable_complete_iff`: so `is_complete` is exactly "the last post is accepted";
- `decAccept_after_last`, `decAcceptLast_after_last`: nothing is accepted after it;
- the edges: an empty input (`T = 0`) accepts no post (`decAccept_zero`,
  `decAcceptLast_zero`); with `T = 1` no trench is accepted, the first post must be the
  decision post (`decAccept_one`).
-/

public section

namespace K3Q

/-- What a decision stream checks posts against: `|input|`, the cadence `K`, the options' count. -/
structure DecCfg where
  passes : Nat
  k : Nat
  options : Nat

/-- `T = ⌈|input| / K⌉`. -/
@[expose] def DecCfg.trenches (c : DecCfg) : Nat := (c.passes + c.k - 1) / c.k

/-- The trenches accepted before the last, and whether the last is. -/
structure DecState where
  posts : Nat
  last : Bool

inductive DecPostError
  | afterEnd | index | ids | scoreLen | scoreRange | scoreSum
  deriving DecidableEq

/-- `accept`: a trench before the last, with `ids` ids. -/
@[expose] def decAccept (c : DecCfg) (s : DecState) (index ids : Nat) : Except DecPostError DecState :=
  if s.last = true ∨ c.trenches < s.posts + 1 then .error .afterEnd
  else if index ≠ s.posts + 1 then .error .index
  else if s.posts + 1 = c.trenches then .error .ids
  else if ids ≠ 0 then .error .ids
  else .ok ⟨s.posts + 1, s.last⟩

/-- The sum is within `m/2` of 65536 (`sum.abs_diff(65536) <= m / 2`). -/
@[expose] def ScoreSumOk (m : Nat) (score : List Nat) : Prop :=
  score.sum ≤ 65536 + m / 2 ∧ 65536 ≤ score.sum + m / 2

instance (m : Nat) (score : List Nat) : Decidable (ScoreSumOk m score) :=
  inferInstanceAs (Decidable (_ ∧ _))

/-- `accept_last`: the decision post. -/
@[expose] def decAcceptLast (c : DecCfg) (s : DecState) (index : Nat) (score : List Nat) :
    Except DecPostError DecState :=
  if s.last = true then .error .afterEnd
  else if index ≠ s.posts + 1 ∨ s.posts + 1 ≠ c.trenches then .error .index
  else if score.length ≠ c.options then .error .scoreLen
  else if score.any (fun p => 65536 < p) then .error .scoreRange
  else if ¬ ScoreSumOk c.options score then .error .scoreSum
  else .ok ⟨s.posts, true⟩

/-- `is_complete`. -/
@[expose] def decComplete (c : DecCfg) (s : DecState) : Prop := s.last = true ∧ s.posts + 1 = c.trenches

/-- **`T` is the ceiling**: for `K > 0` and a nonempty input, `|input| ≤ T·K < |input| + K`,
so every pass is in exactly one of the `T` trenches and the last trench is not empty. -/
theorem trenches_cover (c : DecCfg) (hk : 0 < c.k) (hp : 0 < c.passes) :
    c.passes ≤ c.trenches * c.k ∧ c.trenches * c.k < c.passes + c.k := by
  unfold DecCfg.trenches
  have h1 := Nat.div_mul_le_self (c.passes + c.k - 1) c.k
  have h2 := Nat.lt_mul_div_succ (c.passes + c.k - 1) hk
  generalize (c.passes + c.k - 1) / c.k = T at h1 h2 ⊢
  have h2' : c.passes + c.k - 1 < T * c.k + c.k := by rw [mul_add, mul_one, mul_comm] at h2; exact h2
  generalize T * c.k = X at h1 h2' ⊢
  omega

/-- The states reachable by accepted posts. -/
inductive DecReachable (c : DecCfg) : DecState → Prop
  | empty : DecReachable c ⟨0, false⟩
  | trench {s s' : DecState} {index ids : Nat} :
      DecReachable c s → decAccept c s index ids = .ok s' → DecReachable c s'
  | last {s s' : DecState} {index : Nat} {score : List Nat} :
      DecReachable c s → decAcceptLast c s index score = .ok s' → DecReachable c s'

/-- **An accepted trench**: the next index, never the `T`-th, drawing nothing. -/
theorem decAccept_ok {c : DecCfg} {s s' : DecState} {index ids : Nat} (h : decAccept c s index ids = .ok s') :
    s.last = false ∧ index = s.posts + 1 ∧ s.posts + 1 < c.trenches ∧ ids = 0 ∧ s' = ⟨s.posts + 1, false⟩ := by
  unfold decAccept at h
  split_ifs at h with h1 h2 h3 h4
  simp only [Except.ok.injEq] at h
  simp only [not_or, not_lt, ne_eq, not_not, Bool.not_eq_true] at h1 h2 h4
  refine ⟨h1.1, h2, by omega, h4, ?_⟩
  rw [← h, h1.1]

/-- **An accepted decision post**: the `T`-th, its score `m` values, each at most 65536,
summing to within `m/2` of 65536. -/
theorem decAcceptLast_ok {c : DecCfg} {s s' : DecState} {index : Nat} {score : List Nat}
    (h : decAcceptLast c s index score = .ok s') :
    s.last = false ∧ index = c.trenches ∧ s.posts + 1 = c.trenches ∧ score.length = c.options ∧
      (∀ p ∈ score, p ≤ 65536) ∧ (score.sum ≤ 65536 + c.options / 2 ∧ 65536 ≤ score.sum + c.options / 2) ∧
      s' = ⟨s.posts, true⟩ := by
  unfold decAcceptLast at h
  split_ifs at h with h1 h2 h3 h4 h5
  simp only [Except.ok.injEq] at h
  simp only [not_or, ne_eq, not_not] at h2
  have hr : ∀ p ∈ score, p ≤ 65536 := by simpa using h4
  refine ⟨by simpa using h1, by omega, h2.2, by simpa using h3, hr, h5, h.symm⟩

/-- The invariant: fewer than `T` trenches (or none), and with the last post exactly `T − 1`. -/
@[expose] def DecInv (c : DecCfg) (s : DecState) : Prop :=
  (s.posts = 0 ∨ s.posts < c.trenches) ∧ (s.last = true → s.posts + 1 = c.trenches)

/-- **Along any accepted sequence the invariant holds.** -/
theorem decReachable_inv {c : DecCfg} {s : DecState} (h : DecReachable c s) : DecInv c s := by
  induction h with
  | empty => exact ⟨Or.inl rfl, by simp⟩
  | trench _ ha _ =>
    obtain ⟨_, _, hlt, _, rfl⟩ := decAccept_ok ha
    exact ⟨Or.inr (by omega), by simp⟩
  | last _ ha ih =>
    obtain ⟨_, _, heq, _, _, _, rfl⟩ := decAcceptLast_ok ha
    exact ⟨ih.1, fun _ => heq⟩

/-- **`is_complete` is exactly "the last post is accepted"**, in every reachable state. -/
theorem decReachable_complete_iff {c : DecCfg} {s : DecState} (h : DecReachable c s) :
    decComplete c s ↔ s.last = true :=
  ⟨fun hc => hc.1, fun hl => ⟨hl, (decReachable_inv h).2 hl⟩⟩

/-- **Nothing is accepted after the last post.** -/
theorem decAccept_after_last {c : DecCfg} {s : DecState} (hl : s.last = true) (index ids : Nat) :
    decAccept c s index ids = .error .afterEnd := by
  unfold decAccept
  simp [hl]

theorem decAcceptLast_after_last {c : DecCfg} {s : DecState} (hl : s.last = true) (index : Nat)
    (score : List Nat) : decAcceptLast c s index score = .error .afterEnd := by
  unfold decAcceptLast
  simp [hl]

/-- **An empty input accepts no post**: no trench ... -/
theorem decAccept_zero {c : DecCfg} (h0 : c.trenches = 0) (s : DecState) (index ids : Nat) (s' : DecState) :
    decAccept c s index ids ≠ .ok s' := by
  intro h
  have := (decAccept_ok h).2.2.1
  omega

/-- ... and no decision post. -/
theorem decAcceptLast_zero {c : DecCfg} (h0 : c.trenches = 0) (s : DecState) (index : Nat) (score : List Nat)
    (s' : DecState) : decAcceptLast c s index score ≠ .ok s' := by
  intro h
  have := (decAcceptLast_ok h).2.2.1
  omega

/-- **With one trench, no trench post is accepted**: the first post must be the decision post. -/
theorem decAccept_one {c : DecCfg} (h1 : c.trenches = 1) (s : DecState) (index ids : Nat) (s' : DecState) :
    decAccept c s index ids ≠ .ok s' := by
  intro h
  have := (decAccept_ok h).2.2.1
  omega

/-- A complete stream accepted exactly `T − 1` trenches, `T ≥ 1`. (With
`decReachable_complete_iff`: so does every reachable stream whose last post is accepted.) -/
theorem decReachable_complete_posts {c : DecCfg} {s : DecState} (hc : decComplete c s) :
    s.posts = c.trenches - 1 ∧ 1 ≤ c.trenches := by
  have := hc.2
  omega

end K3Q

end
