module

public import Mathlib.Tactic
public import K3Q.Decision
public import K3Q.Attn
public import K3Q.Sampler

/-!
# The decision score, whole (§8.8), and its admissibility

`kanonic_machine::decision::score`, over the logits `l`, the options `o` and the
request's `temperature_q12`:
- `t_inv = tempInv(temperature_q12)`; `t_inv = 0` (the greedy sentinel) is the one-hot
  at the largest option logit, the tie to the LOWER option position;
- otherwise `s_i = mulh(l[o_i], t_inv, 8)`, `ê_i = L_exp(clamp(s_i − max, −32768, 0))`
  (§6.3's numerator on grid −10, `softmaxNum`), `p_i = divRNE(ê_i, Σ ê, 16)`;
- the margin is the largest `p` minus the second largest.

The table is a parameter (`expTab`); its data are the trust base. What is proved, from
two facts of the data only (`L_exp(0) > 0`, every entry `≥ 0`):
- `decisionScore_length`: one value per option;
- `decisionScore_admissible`: **an honest score is admissible**: every value in
  `[0, 65536]`, and `2·|Σ p − 65536| ≤ k`, which is §8.8's `|sum − 65536| ≤ k/2` and
  the decision post's checks (`DecisionStream.decAcceptLast`). So the admission rule
  never refuses an honest operator's score.
-/

public section

namespace K3Q

/-- The options' logits, in the request's order. -/
@[expose] def optionLogits (logits : List Int) (options : List Nat) : List Int :=
  options.map fun o => logits.getD o 0

/-- The one-hot at the first largest value. -/
@[expose] def oneHot (ls : List Int) : List Int :=
  match ls.max? with
  | none => []
  | some m => (List.range ls.length).map fun i => if i = ls.idxOf m then 65536 else 0

/-- The sampled score from the Q5.10 values `s`. -/
@[expose] def sampledScore (expTab : Int → Int) (s : List Int) : List Int :=
  match s.max? with
  | none => []
  | some m =>
    let e := s.map fun z => softmaxNum expTab (-10) m z
    scoreProb e (sum e)

/-- **§8.8's score.** -/
@[expose] def decisionScore (expTab : Int → Int) (logits : List Int) (options : List Nat) (tempQ12 : Int) :
    List Int :=
  let ls := optionLogits logits options
  let tInv := tempInv tempQ12
  if tInv = 0 then oneHot ls else sampledScore expTab (ls.map fun l => tempScale l tInv)

/-- The margin: the largest value minus the second largest. -/
@[expose] def scoreMargin (p : List Int) : Int :=
  match p.mergeSort (fun a b => decide (b ≤ a)) with
  | a :: b :: _ => a - b
  | _ => 0

theorem oneHot_length (ls : List Int) (h : ls ≠ []) : (oneHot ls).length = ls.length := by
  unfold oneHot
  cases hm : ls.max? with
  | none => simp [List.max?_eq_none_iff] at hm; exact absurd hm h
  | some m => simp

theorem sampledScore_length (expTab : Int → Int) (s : List Int) (h : s ≠ []) :
    (sampledScore expTab s).length = s.length := by
  unfold sampledScore
  cases hm : s.max? with
  | none => simp [List.max?_eq_none_iff] at hm; exact absurd hm h
  | some m => simp [scoreProb]

/-- **One value per option.** -/
theorem decisionScore_length (expTab : Int → Int) (logits : List Int) (options : List Nat) (tempQ12 : Int)
    (h : options ≠ []) : (decisionScore expTab logits options tempQ12).length = options.length := by
  have hl : optionLogits logits options ≠ [] := by simp [optionLogits, h]
  unfold decisionScore
  dsimp only
  split_ifs
  · rw [oneHot_length _ hl]; simp [optionLogits]
  · rw [sampledScore_length _ _ (by simpa using hl)]; simp [optionLogits]

/-- A `divRNE` share of a nonnegative part of a positive total is in `[0, 2^16]`. -/
theorem divRNE_share {x S : Int} (hx : 0 ≤ x) (hxS : x ≤ S) (hS : 0 < S) :
    0 ≤ divRNE x S 16 ∧ divRNE x S 16 ≤ 2 ^ 16 := by
  obtain ⟨h1, h2⟩ := divRNE_spec x hS 16
  set p := divRNE x S 16
  constructor
  · by_contra hn
    push Not at hn
    have : p * S ≤ -S := by nlinarith
    nlinarith
  · by_contra hn
    push Not at hn
    have hp : (2 ^ 16 + 1 : Int) ≤ p := by omega
    have : (2 ^ 16 + 1) * S ≤ p * S := by nlinarith
    nlinarith

theorem sum_nonneg_of {xs : List Int} (h : ∀ x ∈ xs, 0 ≤ x) : 0 ≤ sum xs := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp only [sum_cons]
    have := h x (by simp)
    have := ih (fun y hy => h y (by simp [hy]))
    omega

theorem le_sum_of_mem {xs : List Int} (h : ∀ x ∈ xs, 0 ≤ x) {y : Int} (hy : y ∈ xs) : y ≤ sum xs := by
  induction xs with
  | nil => simp at hy
  | cons x xs ih =>
    simp only [sum_cons]
    rcases List.mem_cons.mp hy with rfl | hy'
    · have := sum_nonneg_of (xs := xs) (fun z hz => h z (by simp [hz])); omega
    · have := ih (fun z hz => h z (by simp [hz])) hy'
      have := h x (by simp)
      omega

/-- The score's values for the admission: each in `[0, 2^16]`, the sum within `k/2`. -/
@[expose] def ScoreAdmissible (p : List Int) : Prop :=
  (∀ x ∈ p, 0 ≤ x ∧ x ≤ 65536) ∧ 2 * |sum p - 65536| ≤ (p.length : Int)

theorem oneHot_admissible (ls : List Int) (h : ls ≠ []) : ScoreAdmissible (oneHot ls) := by
  unfold oneHot
  cases hm : ls.max? with
  | none => simp [List.max?_eq_none_iff] at hm; exact absurd hm h
  | some m =>
    simp only
    have hi : ls.idxOf m < ls.length := List.idxOf_lt_length_iff.mpr (List.max?_mem hm)
    have hs : ∀ (n b : Nat), b < n → sum ((List.range n).map fun i => if i = b then (65536 : Int) else 0) = 65536 := by
      intro n b hb
      induction n with
      | zero => omega
      | succ n ih =>
        rw [List.range_succ, List.map_append]
        have hsa : ∀ (u v : List Int), sum (u ++ v) = sum u + sum v := by
          intro u v; induction u with
          | nil => simp
          | cons a u ihu => simp [ihu]; ring
        rw [hsa]
        by_cases hbn : b < n
        · rw [ih hbn]; simp; omega
        · have hb' : b = n := by omega
          subst hb'
          have hz : sum ((List.range b).map fun i => if i = b then (65536 : Int) else 0) = 0 := by
            have : ∀ x ∈ (List.range b).map (fun i => if i = b then (65536 : Int) else 0), x = 0 := by
              intro x hx
              obtain ⟨i, hi', rfl⟩ := List.mem_map.mp hx
              simp at hi'; simp; omega
            clear ih hbn hb
            generalize (List.range b).map (fun i => if i = b then (65536 : Int) else 0) = xs at this ⊢
            induction xs with
            | nil => simp
            | cons a xs ihx =>
              simp only [sum_cons]
              rw [this a (by simp), ihx (fun y hy => this y (by simp [hy]))]
              simp
          rw [hz]; simp
    refine ⟨?_, ?_⟩
    · intro x hx
      obtain ⟨i, _, rfl⟩ := List.mem_map.mp hx
      split_ifs <;> norm_num
    · rw [hs _ _ hi]
      simp only [List.length_map, List.length_range, sub_self, abs_zero, mul_zero]
      positivity

theorem sampledScore_admissible {expTab : Int → Int} (h0 : 0 < expTab 0) (hnn : ∀ x, 0 ≤ expTab x)
    (s : List Int) (h : s ≠ []) : ScoreAdmissible (sampledScore expTab s) := by
  unfold sampledScore
  cases hm : s.max? with
  | none => simp [List.max?_eq_none_iff] at hm; exact absurd hm h
  | some m =>
    simp only
    set e := s.map fun z => softmaxNum expTab (-10) m z
    have he : ∀ x ∈ e, 0 ≤ x := by
      intro x hx
      obtain ⟨z, _, rfl⟩ := List.mem_map.mp hx
      exact hnn _
    have hmax : expTab 0 ∈ e := by
      refine List.mem_map.mpr ⟨m, List.max?_mem hm, ?_⟩
      simp [softmaxNum, regrid_self, clamp]
    have hS : 0 < sum e := lt_of_lt_of_le h0 (le_sum_of_mem he hmax)
    refine ⟨?_, ?_⟩
    · intro p hp
      obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hp
      exact divRNE_share (he x hx) (le_sum_of_mem he hx) hS
    · have := scoreProb_admissible (e := e) rfl hS
      simpa [scoreProb] using this

/-- **An honest score is admissible**: whatever the logits and the temperature, for any
nonempty options, under `L_exp(0) > 0` and a nonnegative table. -/
theorem decisionScore_admissible {expTab : Int → Int} (h0 : 0 < expTab 0) (hnn : ∀ x, 0 ≤ expTab x)
    (logits : List Int) (options : List Nat) (tempQ12 : Int) (h : options ≠ []) :
    ScoreAdmissible (decisionScore expTab logits options tempQ12) := by
  have hl : optionLogits logits options ≠ [] := by simp [optionLogits, h]
  unfold decisionScore
  dsimp only
  split_ifs
  · exact oneHot_admissible _ hl
  · exact sampledScore_admissible h0 hnn _ (by simpa using hl)

end K3Q

end
