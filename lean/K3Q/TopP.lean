module

public import Mathlib.Tactic
public import K3Q.Sampler

/-!
# The sampled draw and stopping (§7.1–§7.3)

On top of `Sampler.lean`'s integers (`tempInv`, `topPThreshold`, `drawIndex`):
- **the temperature's edge** (§7.1): a `temperature_q12` in `[1, 2^25)` has a
  positive inverse (`tempInv_pos`), and `2^25` itself rounds to the greedy
  sentinel 0 (`tempInv_at_refusal`), which is why the request refuses it;
- **the threshold** (§7.2, step 3): `θ ≤ D` for `top_p_q16 ≤ 2^16`, `θ = D` at
  `2^16`, and `θ ≥ 1` when `top_p_q16 ≥ 1` and `D ≥ 65535` (the softmax's top
  numerator is `L_exp(0) = 65535`);
- **the order** (step 4): numerator descending, index ascending, a strict total
  order on distinct indices (`orderLe_antisymm`); `drawOrder` is a permutation of
  the indices sorted by it, so it is canonical;
- **the kept prefix** (step 4): `keptLen` is the length of the SHORTEST non-empty
  prefix whose sum is at least `θ` (`keptLen_sum_ge`, `keptLen_minimal`);
- **the token** (step 6): `pick` is the FIRST position whose cumulative sum
  exceeds `r` (`pick_spec`), and with `r = ⌊u · D' / 2^64⌋` it lies inside the
  kept prefix (`draw_in_kept`);
- **stopping** (§7.3): a valid reply has at most `max_output_tokens` ids and none
  after a stop token; nothing VALID extends an ENDED reply
  (`ended_no_valid_extension`), validity is prefix-closed (`ReplyValid.of_append`),
  and an empty reply ends only when `max_output_tokens = 0`
  (`ended_nil_iff`).

The ChaCha20 block is evaluated, not proved, against RFC 8439 and the vectors
(`conformance/SamplerVectors.lean`).
-/

public section

namespace K3Q

/-! ## The temperature's edge -/

/-- A temperature in `[1, 2^25)` has a positive inverse: never the greedy sentinel. -/
theorem tempInv_pos {tq : Int} (h1 : 1 ≤ tq) (h2 : tq < 2 ^ 25) : 1 ≤ tempInv tq := by
  unfold tempInv
  simp only [show tq ≠ 0 by omega, ↓reduceIte]
  obtain ⟨hl, _, _⟩ := rneDiv_spec ((2 : Int) ^ 24) (by omega : (0 : Int) < tq)
  by_contra h
  rw [not_le] at h
  have h0 : rneDiv ((2 : Int) ^ 24) tq ≤ 0 := by omega
  have : rneDiv ((2 : Int) ^ 24) tq * tq ≤ 0 := Int.mul_nonpos_of_nonpos_of_nonneg h0 (by omega)
  norm_num at hl
  omega

/-- At `2^25` the inverse is the tie `1/2`, rounded to even: 0, the greedy
sentinel. So a request asking for it is refused. -/
theorem tempInv_at_refusal : tempInv (2 ^ 25) = 0 := by
  unfold tempInv rneDiv
  norm_num

/-! ## The threshold -/

theorem topPThreshold_le {topP D : Int} (hD : 0 ≤ D) (hp : topP ≤ 2 ^ 16) :
    topPThreshold topP D ≤ D := by
  unfold topPThreshold rshr
  apply rneDiv_le_of_le (by positivity)
  push_cast
  nlinarith

theorem topPThreshold_full (D : Int) : topPThreshold (2 ^ 16) D = D := by
  unfold topPThreshold
  rw [mul_comm]
  exact rshr_mul_pow D 16

theorem topPThreshold_pos {topP D : Int} (hp : 1 ≤ topP) (hD : 65535 ≤ D) :
    1 ≤ topPThreshold topP D := by
  unfold topPThreshold rshr
  obtain ⟨_, hu, _⟩ := rneDiv_spec (topP * D) (by positivity : (0 : Int) < 2 ^ 16)
  set q := rneDiv (topP * D) (2 ^ 16) with hq
  by_contra h
  rw [not_le] at h
  have h0 : q ≤ 0 := by omega
  have : q * 2 ^ 16 ≤ 0 := Int.mul_nonpos_of_nonpos_of_nonneg h0 (by positivity)
  have hx : 65535 ≤ topP * D := by nlinarith
  norm_num at hu this
  omega

/-! ## The draw order -/

/-- `i` comes no later than `j`: a larger numerator first, the lower index on a tie. -/
@[expose] def orderLe (e : List Nat) (i j : Nat) : Bool :=
  decide (e.getD j 0 < e.getD i 0) || (decide (e.getD i 0 = e.getD j 0) && decide (i ≤ j))

theorem orderLe_total (e : List Nat) (i j : Nat) : orderLe e i j || orderLe e j i := by
  unfold orderLe
  by_cases h1 : e.getD j 0 < e.getD i 0 <;> by_cases h2 : e.getD i 0 < e.getD j 0 <;>
    by_cases h3 : i ≤ j <;> simp_all <;> omega

theorem orderLe_trans (e : List Nat) (i j k : Nat) :
    orderLe e i j → orderLe e j k → orderLe e i k := by
  unfold orderLe
  simp only [Bool.or_eq_true, decide_eq_true_eq, Bool.and_eq_true]
  omega

/-- On distinct indices the order is STRICT: no two indices tie. -/
theorem orderLe_antisymm (e : List Nat) (i j : Nat) (h1 : orderLe e i j) (h2 : orderLe e j i) : i = j := by
  unfold orderLe at h1 h2
  simp only [Bool.or_eq_true, decide_eq_true_eq, Bool.and_eq_true] at h1 h2
  omega

/-- The draw order of the indices `0 … n − 1`. -/
@[expose] def drawOrder (e : List Nat) : List Nat := (List.range e.length).mergeSort (orderLe e)

theorem drawOrder_perm (e : List Nat) : (drawOrder e).Perm (List.range e.length) :=
  List.mergeSort_perm _ _

theorem drawOrder_sorted (e : List Nat) : (drawOrder e).Pairwise (fun i j => orderLe e i j = true) :=
  List.pairwise_mergeSort (orderLe_trans e) (orderLe_total e) _

/-- The same order, reading the numerators from an ARRAY: what an evaluation uses
(`List.getD` is linear). Proved equal to `orderLe` below. -/
@[expose] def orderLeA (a : Array Nat) (i j : Nat) : Bool :=
  decide (a.getD j 0 < a.getD i 0) || (decide (a.getD i 0 = a.getD j 0) && decide (i ≤ j))

theorem getD_toArray (e : List Nat) (i : Nat) : e.toArray.getD i 0 = e.getD i 0 := by
  simp [Array.getD, List.getD]
  split_ifs with h
  · simp [List.getElem?_eq_getElem h]
  · rw [List.getElem?_eq_none (by omega)]
    rfl

theorem orderLeA_eq (e : List Nat) : orderLeA e.toArray = orderLe e := by
  funext i j
  simp only [orderLeA, orderLe, getD_toArray]

/-- `drawOrder`, evaluated through the array: equal by `orderLeA_eq`. -/
theorem drawOrder_eq_array (e : List Nat) :
    drawOrder e = (List.range e.length).mergeSort (orderLeA e.toArray) := by
  rw [orderLeA_eq]
  rfl

/-! ## The kept prefix -/

/-- The kept length: the shortest NON-EMPTY prefix of `vals` (the numerators in
draw order) whose sum is at least `θ`; all of `vals` if no prefix reaches it. -/
@[expose] def keptLen : List Nat → Nat → Nat
  | [], _ => 0
  | v :: t, θ => if θ ≤ v then 1 else keptLen t (θ - v) + 1

theorem keptLen_pos {vals : List Nat} (h : vals ≠ []) (θ : Nat) : 1 ≤ keptLen vals θ := by
  cases vals with
  | nil => exact absurd rfl h
  | cons v t => unfold keptLen; split_ifs <;> omega

theorem keptLen_le (vals : List Nat) (θ : Nat) : keptLen vals θ ≤ vals.length := by
  induction vals generalizing θ with
  | nil => simp [keptLen]
  | cons v t ih =>
    unfold keptLen
    split_ifs
    · simp
    · simp only [List.length_cons]; have := ih (θ - v); omega

/-- The kept prefix reaches `θ` (when the whole list does). -/
theorem keptLen_sum_ge {vals : List Nat} {θ : Nat} (h : θ ≤ vals.sum) :
    θ ≤ (vals.take (keptLen vals θ)).sum := by
  induction vals generalizing θ with
  | nil => simpa using h
  | cons v t ih =>
    unfold keptLen
    split_ifs with hv
    · simpa using hv
    · simp only [List.take_succ_cons, List.sum_cons]
      simp only [List.sum_cons] at h
      have := ih (θ := θ - v) (by omega)
      omega

/-- No shorter non-empty prefix reaches `θ`. -/
theorem keptLen_minimal {vals : List Nat} {θ : Nat} {k : Nat} (hk1 : 1 ≤ k) (hk : k < keptLen vals θ) :
    (vals.take k).sum < θ := by
  induction vals generalizing θ k with
  | nil => simp [keptLen] at hk
  | cons v t ih =>
    unfold keptLen at hk
    split_ifs at hk with hv
    · omega
    · obtain ⟨k', rfl⟩ : ∃ k', k = k' + 1 := ⟨k - 1, by omega⟩
      simp only [List.take_succ_cons, List.sum_cons]
      rcases Nat.eq_zero_or_pos k' with rfl | hk'
      · simp; omega
      · have := ih (θ := θ - v) (k := k') hk' (by omega)
        omega

/-! ## The token -/

/-- The FIRST position whose cumulative sum exceeds `r`. -/
@[expose] def pick : List Nat → Nat → Nat
  | [], _ => 0
  | v :: t, r => if r < v then 0 else pick t (r - v) + 1

theorem pick_lt {vals : List Nat} {r : Nat} (h : r < vals.sum) : pick vals r < vals.length := by
  induction vals generalizing r with
  | nil => simp at h
  | cons v t ih =>
    unfold pick
    split_ifs with hv
    · simp
    · simp only [List.sum_cons] at h
      simp only [List.length_cons]
      have := ih (r := r - v) (by omega)
      omega

/-- `pick` is the first position whose cumulative sum exceeds `r`: the sum before it
is at most `r`, the sum through it exceeds `r` (and, the numerators being
nonnegative, every earlier cumulative sum is at most `r`). -/
theorem pick_spec {vals : List Nat} {r : Nat} (h : r < vals.sum) :
    (vals.take (pick vals r)).sum ≤ r ∧ r < (vals.take (pick vals r + 1)).sum := by
  induction vals generalizing r with
  | nil => simp at h
  | cons v t ih =>
    unfold pick
    split_ifs with hv
    · simp; omega
    · simp only [List.sum_cons] at h
      obtain ⟨h1, h2⟩ := ih (r := r - v) (by omega)
      simp only [List.take_succ_cons, List.sum_cons]
      omega

/-- **The drawn token lies inside the kept prefix.** -/
theorem draw_in_kept {vals : List Nat} {θ u : Nat} (hu : u < 2 ^ 64)
    (hD : 0 < (vals.take (keptLen vals θ)).sum) :
    pick (vals.take (keptLen vals θ)) (drawIndex u (vals.take (keptLen vals θ)).sum) < keptLen vals θ := by
  have hlt := drawIndex_lt hu hD
  have := pick_lt hlt
  rw [List.length_take] at this
  have hle := keptLen_le vals θ
  omega

/-! ## Stopping (§7.3) -/

/-- A reply's ids are VALID: at most `maxOut` of them, and no id after a stop token
(the stop token, when the config names one, may only be last). -/
@[expose] def ReplyValid (ids : List Nat) (maxOut : Nat) (eos : Option Nat) : Prop :=
  ids.length ≤ maxOut ∧ ∀ e, eos = some e → e ∉ ids.dropLast

/-- A reply has ENDED: exactly `maxOut` ids, or its last id is the stop token. -/
@[expose] def Ended (ids : List Nat) (maxOut : Nat) (eos : Option Nat) : Prop :=
  ids.length = maxOut ∨ ∃ e, eos = some e ∧ ids.getLast? = some e

/-- Validity is prefix-closed: every published prefix of a valid reply is valid. -/
theorem ReplyValid.of_append {ids more : List Nat} {maxOut : Nat} {eos : Option Nat}
    (h : ReplyValid (ids ++ more) maxOut eos) : ReplyValid ids maxOut eos := by
  obtain ⟨hl, he⟩ := h
  refine ⟨by simp at hl; omega, fun e hee hm => he e hee ?_⟩
  have hid : e ∈ ids := List.dropLast_subset ids hm
  cases more with
  | nil => simpa using hm
  | cons b l₂ =>
    rw [List.dropLast_append_cons]
    exact List.mem_append_left _ hid

/-- **Nothing valid extends an ended reply**: no id is accepted after the end. -/
theorem ended_no_valid_extension {ids more : List Nat} {maxOut : Nat} {eos : Option Nat}
    (hend : Ended ids maxOut eos) (hmore : more ≠ []) : ¬ ReplyValid (ids ++ more) maxOut eos := by
  rintro ⟨hl, he⟩
  rcases hend with hlen | ⟨e, hee, hlast⟩
  · simp only [List.length_append] at hl
    have : 0 < more.length := List.length_pos_of_ne_nil hmore
    omega
  · apply he e hee
    have hid : e ∈ ids := List.mem_of_getLast? hlast
    cases more with
    | nil => exact absurd rfl hmore
    | cons b l₂ =>
      rw [List.dropLast_append_cons]
      exact List.mem_append_left _ hid

/-- An EMPTY reply has ended only when `max_output_tokens = 0`. -/
theorem ended_nil_iff (maxOut : Nat) (eos : Option Nat) : Ended [] maxOut eos ↔ maxOut = 0 := by
  unfold Ended
  simp [eq_comm]

end K3Q

end
