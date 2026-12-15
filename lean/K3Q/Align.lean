module

public import Mathlib.Tactic
public import K3Q.Primitives

/-!
# The expert matmul's alignment: MXFP4 × MXFP8 (§4.4)

For one row of an expert matrix and an MXFP8 vector, each 32-block `k` gives an
exact block sum `S_k` on grid `g_k = (s_w − 1) + (s_a − 9)` (`blockGrid`; its
bound `|S_k| ≤ 32 · 12 · 229376 < 2^27` is `Products.lean`'s). Then
(`kanonic_machine::ops::mxfp4_align`):
- `E` is the largest grid among the blocks with `S_k ≠ 0`; the accumulator grid
  is `e_acc = E − Δ` (`Δ = Δmax = 24`, normative);
- each nonzero block sum moves to `e_acc`: a left shift (exact) when
  `g_k ≥ e_acc`, otherwise `rshr` (a block more than `Δ` below `E` loses its low
  bits deterministically, a counted site);
- the row's result is the sum of the moved block sums on grid `e_acc`; a row
  whose block sums are all zero is `(0, 0)`.

What is proved (for any `Δ`):
- `alignRow_zero`: an all-zero row is `(0, 0)`;
- `alignRow_shift_le`: no nonzero block moves LEFT by more than `Δ`
  (`g_k − e_acc ≤ Δ`), the bound the 64-bit accumulator rests on;
- `alignRow_exact`: when every nonzero block lies within `Δ` of the top
  (`E − g_k ≤ Δ`), the result is EXACT: `acc · 2^e_acc = Σ S_k · 2^g_k`;
- `alignRow_error`: in general, the result is within half a quantum of `e_acc`
  per nonzero block of the exact sum: `|acc − Σ S_k · 2^(g_k − e_acc)| ≤ n / 2`,
  and a block within `Δ` of the top contributes no error at all.
-/

public section

namespace K3Q

/-- One 32-block's product grid: `(s_w − 1) + (s_a − 9)` (the codes are doubled;
the `Â` carry 9 fraction bits). -/
@[expose] def blockGrid (sw sa : ℤ) : ℤ := (sw - 1) + (sa - 9)

/-- The largest grid of a list of `(S, g)` pairs. -/
@[expose] def gridMax : List (ℤ × ℤ) → Option ℤ
  | [] => none
  | p :: t => some (match gridMax t with
    | none => p.2
    | some m => max p.2 m)

theorem gridMax_eq_none {l : List (ℤ × ℤ)} : gridMax l = none ↔ l = [] := by
  constructor
  · intro h
    cases l with
    | nil => rfl
    | cons _ _ => simp [gridMax] at h
  · rintro rfl; rfl

theorem le_gridMax {l : List (ℤ × ℤ)} {E : ℤ} (h : gridMax l = some E) :
    ∀ p ∈ l, p.2 ≤ E := by
  induction l generalizing E with
  | nil => simp [gridMax] at h
  | cons q t ih =>
    simp only [gridMax, Option.some.injEq] at h
    intro p hp
    rcases List.mem_cons.mp hp with rfl | hpt
    · cases ht : gridMax t with
      | none => rw [ht] at h; simp at h; omega
      | some m => rw [ht] at h; simp at h; omega
    · cases ht : gridMax t with
      | none => rw [gridMax_eq_none.mp ht] at hpt; simp at hpt
      | some m =>
        have := ih ht p hpt
        rw [ht] at h; simp at h; omega

/-- One block sum moved to `e_acc`: a left shift when `g ≥ e_acc`, else `rshr`. -/
@[expose] def moveTo (eacc : ℤ) (p : ℤ × ℤ) : ℤ :=
  if eacc ≤ p.2 then p.1 * 2 ^ (p.2 - eacc).toNat else rshr p.1 (eacc - p.2).toNat

/-- The alignment of one row's block sums `(S_k, g_k)` with span `Δ`: `(acc, e_acc)`. -/
@[expose] def alignRow (bs : List (ℤ × ℤ)) (dmax : ℕ) : ℤ × ℤ :=
  match gridMax (bs.filter fun p => p.1 ≠ 0) with
  | none => (0, 0)
  | some E => (((bs.filter fun p => p.1 ≠ 0).map (moveTo (E - dmax))).sum, E - dmax)

/-- **An all-zero row is `(0, 0)`.** -/
theorem alignRow_zero {bs : List (ℤ × ℤ)} (h : ∀ p ∈ bs, p.1 = 0) (dmax : ℕ) :
    alignRow bs dmax = (0, 0) := by
  have hf : bs.filter (fun p => p.1 ≠ 0) = [] := by
    rw [List.filter_eq_nil_iff]
    intro p hp
    simp [h p hp]
  unfold alignRow
  rw [hf]
  rfl

/-- **A block whose sum is zero changes nothing, whatever its grid** (spec §11: an all-zero block, `s = −127` and every
code 0, "has no magnitude and is admitted" outside the weight domain): it is neither in `E`'s maximum nor in the sum. -/
theorem alignRow_zero_block (l₁ l₂ : List (ℤ × ℤ)) (g : ℤ) (dmax : ℕ) :
    alignRow (l₁ ++ (0, g) :: l₂) dmax = alignRow (l₁ ++ l₂) dmax := by
  unfold alignRow
  simp [List.filter_append]

/-- **No nonzero block moves left by more than `Δ`.** -/
theorem alignRow_shift_le {bs : List (ℤ × ℤ)} {dmax : ℕ} {E : ℤ}
    (hE : gridMax (bs.filter fun p => p.1 ≠ 0) = some E) :
    ∀ p ∈ bs, p.1 ≠ 0 → p.2 - (E - dmax) ≤ dmax := by
  intro p hp hnz
  have := le_gridMax hE p (List.mem_filter.mpr ⟨hp, by simpa using hnz⟩)
  omega

/-- A moved block sum, exact when `g ≥ e_acc`. -/
theorem moveTo_exact {eacc : ℤ} {p : ℤ × ℤ} (h : eacc ≤ p.2) :
    (moveTo eacc p : ℚ) * 2 ^ eacc = p.1 * 2 ^ p.2 := by
  unfold moveTo
  simp only [h, ↓reduceIte]
  push_cast
  have hk : ((p.2 - eacc).toNat : ℤ) = p.2 - eacc := Int.toNat_of_nonneg (by omega)
  rw [mul_assoc, ← zpow_natCast, hk, ← zpow_add₀ (by norm_num)]
  ring_nf

/-- A moved block sum is within half a quantum of `e_acc` of its exact value,
and exact when `g ≥ e_acc`. -/
theorem moveTo_error (eacc : ℤ) (p : ℤ × ℤ) :
    |(moveTo eacc p : ℚ) - p.1 * 2 ^ (p.2 - eacc)| ≤ 1 / 2 := by
  by_cases h : eacc ≤ p.2
  · have e := moveTo_exact h
    have hp : (0 : ℚ) < 2 ^ eacc := zpow_pos (by norm_num) _
    have : (moveTo eacc p : ℚ) = p.1 * 2 ^ (p.2 - eacc) := by
      rw [zpow_sub₀ (by norm_num), ← mul_div_assoc, eq_div_iff hp.ne', e]
    rw [this, sub_self, abs_zero]
    norm_num
  · unfold moveTo
    simp only [h, ↓reduceIte]
    set n := (eacc - p.2).toNat with hn
    have hn' : (n : ℤ) = eacc - p.2 := Int.toNat_of_nonneg (by omega)
    have hd : (0 : ℤ) < 2 ^ n := by positivity
    obtain ⟨h1, h2, _⟩ := rneDiv_spec p.1 hd
    unfold rshr
    have hdq : (0 : ℚ) < 2 ^ n := by positivity
    have hz : (2 : ℚ) ^ (p.2 - eacc) = 1 / 2 ^ n := by
      rw [← zpow_natCast, hn', show p.2 - eacc = -(eacc - p.2) by ring, zpow_neg, one_div]
    rw [hz]
    set q := rneDiv p.1 (2 ^ n)
    have e1 : (-(2 : ℚ) ^ n) ≤ 2 * ((p.1 : ℚ) - q * 2 ^ n) := by exact_mod_cast h1
    have e2 : 2 * ((p.1 : ℚ) - q * 2 ^ n) ≤ 2 ^ n := by exact_mod_cast h2
    have key : (q : ℚ) - p.1 * (1 / 2 ^ n) = -(((p.1 : ℚ) - q * 2 ^ n) / 2 ^ n) := by
      field_simp
      ring
    rw [key, abs_neg, abs_div, abs_of_pos hdq, div_le_iff₀ hdq, abs_le]
    constructor <;> linarith

/-- The moved sums of a list, exact when every grid is at or above `e_acc`. -/
theorem sum_moveTo_exact (eacc : ℤ) : ∀ (l : List (ℤ × ℤ)), (∀ p ∈ l, eacc ≤ p.2) →
    (((l.map (moveTo eacc)).sum : ℤ) : ℚ) * 2 ^ eacc = (l.map fun p => (p.1 : ℚ) * 2 ^ p.2).sum
  | [], _ => by simp
  | q :: t, h => by
    rw [List.map_cons, List.sum_cons, Int.cast_add, add_mul, moveTo_exact (h q (List.mem_cons_self ..)),
      sum_moveTo_exact eacc t (fun p hp => h p (List.mem_cons_of_mem _ hp))]
    simp

/-- The moved sums of a list, within half a quantum each. -/
theorem sum_moveTo_error (eacc : ℤ) : ∀ (l : List (ℤ × ℤ)),
    |(((l.map (moveTo eacc)).sum : ℤ) : ℚ) - (l.map fun p => (p.1 : ℚ) * 2 ^ (p.2 - eacc)).sum| ≤
      (l.length : ℚ) / 2
  | [] => by simp
  | q :: t => by
    rw [List.map_cons, List.sum_cons, Int.cast_add, List.map_cons, List.sum_cons, List.length_cons]
    have hq := moveTo_error eacc q
    have ht := sum_moveTo_error eacc t
    calc _ = |((moveTo eacc q : ℚ) - q.1 * 2 ^ (q.2 - eacc)) +
            ((((t.map (moveTo eacc)).sum : ℤ) : ℚ) - (t.map fun p => (p.1 : ℚ) * 2 ^ (p.2 - eacc)).sum)| := by
          ring_nf
      _ ≤ |(moveTo eacc q : ℚ) - q.1 * 2 ^ (q.2 - eacc)| +
            |(((t.map (moveTo eacc)).sum : ℤ) : ℚ) - (t.map fun p => (p.1 : ℚ) * 2 ^ (p.2 - eacc)).sum| :=
          abs_add_le _ _
      _ ≤ 1 / 2 + (t.length : ℚ) / 2 := add_le_add hq ht
      _ = _ := by push_cast; ring

/-- **Exact within the span:** when every nonzero block lies within `Δ` of the top,
`acc · 2^e_acc` is the exact sum of the block sums' values. -/
theorem alignRow_exact {bs : List (ℤ × ℤ)} {dmax : ℕ} {E : ℤ}
    (hE : gridMax (bs.filter fun p => p.1 ≠ 0) = some E)
    (hspan : ∀ p ∈ bs, p.1 ≠ 0 → E - p.2 ≤ dmax) :
    ((alignRow bs dmax).1 : ℚ) * 2 ^ (alignRow bs dmax).2 =
      ((bs.filter fun p => p.1 ≠ 0).map fun p => (p.1 : ℚ) * 2 ^ p.2).sum := by
  unfold alignRow
  rw [hE]
  simp only
  have hall : ∀ p ∈ bs.filter (fun p => p.1 ≠ 0), E - (dmax : ℤ) ≤ p.2 := by
    intro p hp
    obtain ⟨hpb, hnz⟩ := List.mem_filter.mp hp
    have := hspan p hpb (by simpa using hnz)
    omega
  exact sum_moveTo_exact _ _ hall

/-- **The general error:** the result is within half a quantum of `e_acc` per
nonzero block of the exact sum (in units of `2^e_acc`). -/
theorem alignRow_error {bs : List (ℤ × ℤ)} {dmax : ℕ} {E : ℤ}
    (hE : gridMax (bs.filter fun p => p.1 ≠ 0) = some E) :
    |((alignRow bs dmax).1 : ℚ) -
        ((bs.filter fun p => p.1 ≠ 0).map fun p => (p.1 : ℚ) * 2 ^ (p.2 - (E - dmax))).sum| ≤
      ((bs.filter fun p => p.1 ≠ 0).length : ℚ) / 2 := by
  unfold alignRow
  rw [hE]
  simp only
  exact sum_moveTo_error _ _

/-! ## The aligned row sum's magnitude (spec §11) -/

/-- A right shift never grows a magnitude: `|RNE(x / 2^k)| ≤ |x|`. -/
theorem abs_rshr_le (x : ℤ) (k : ℕ) : |rshr x k| ≤ |x| := by
  unfold rshr
  rcases Nat.eq_zero_or_pos k with rfl | hk
  · simp [rneDiv_one]
  have hP : (2 : ℤ) ≤ 2 ^ k := by
    calc (2 : ℤ) = 2 ^ 1 := by norm_num
      _ ≤ 2 ^ k := pow_le_pow_right₀ (by norm_num) hk
  obtain ⟨hl, hu, _⟩ := rneDiv_spec x (show (0 : ℤ) < 2 ^ k by positivity)
  set r := rneDiv x (2 ^ k)
  set P : ℤ := 2 ^ k
  rw [abs_le]
  constructor
  · by_contra h
    rw [not_le] at h
    -- r < −|x| ≤ x: then 2·r·P < 2x − P, against the lower half of nearest rounding.
    have hx : -|x| ≤ x := neg_abs_le x
    have hr : r + 1 ≤ -|x| := by omega
    have : (r + 1) * P ≤ -|x| * P := by nlinarith
    nlinarith [abs_nonneg x]
  · by_contra h
    rw [not_le] at h
    have hx : x ≤ |x| := le_abs_self x
    have hr : |x| + 1 ≤ r := by omega
    have : (|x| + 1) * P ≤ r * P := by nlinarith
    nlinarith [abs_nonneg x]

/-- One moved block is at most `B · 2^Δ` in magnitude when its block sum is at most `B` and its grid is within `Δ`
above `e_acc`. -/
theorem abs_moveTo_le {eacc : ℤ} {p : ℤ × ℤ} {B : ℤ} {dmax : ℕ} (hB : |p.1| ≤ B) (hg : p.2 - eacc ≤ dmax) :
    |moveTo eacc p| ≤ B * 2 ^ dmax := by
  unfold moveTo
  have hB0 : 0 ≤ B := le_trans (abs_nonneg _) hB
  split
  · rename_i h
    rw [abs_mul, abs_of_pos (by positivity : (0 : ℤ) < 2 ^ (p.2 - eacc).toNat)]
    have hk : (p.2 - eacc).toNat ≤ dmax := by omega
    have hpow : (2 : ℤ) ^ (p.2 - eacc).toNat ≤ 2 ^ dmax := pow_le_pow_right₀ (by norm_num) hk
    calc |p.1| * 2 ^ (p.2 - eacc).toNat ≤ B * 2 ^ (p.2 - eacc).toNat :=
          mul_le_mul_of_nonneg_right hB (by positivity)
      _ ≤ B * 2 ^ dmax := mul_le_mul_of_nonneg_left hpow hB0
  · have h1 := abs_rshr_le p.1 (eacc - p.2).toNat
    have h2 : (1 : ℤ) ≤ 2 ^ dmax := one_le_pow₀ (by norm_num)
    nlinarith

/-- A sum of list terms each at most `c` in magnitude is at most `length · c`. -/
theorem abs_sum_le_length_mul : ∀ (l : List ℤ) (c : ℤ), (∀ x ∈ l, |x| ≤ c) → |l.sum| ≤ l.length * c
  | [], _, _ => by simp
  | x :: xs, c, h => by
      have hx := h x (by simp)
      have ih := abs_sum_le_length_mul xs c (fun y hy => h y (by simp [hy]))
      simp only [List.sum_cons, List.length_cons]
      push_cast
      calc |x + xs.sum| ≤ |x| + |xs.sum| := abs_add_le _ _
        _ ≤ c + xs.length * c := by linarith
        _ = (xs.length + 1) * c := by ring

/-- **The aligned row sum's magnitude** (spec §11): with every block sum at most `B` in magnitude, `alignRow`'s
accumulator over `n` blocks is at most `n · B · 2^Δ` (a block moves left by at most `Δ`, `alignRow_shift_le`; a block
moved right shrinks, `abs_rshr_le`). -/
theorem alignRow_abs_le {bs : List (ℤ × ℤ)} {dmax : ℕ} {B : ℤ} (hB0 : 0 ≤ B) (hB : ∀ p ∈ bs, |p.1| ≤ B) :
    |(alignRow bs dmax).1| ≤ bs.length * (B * 2 ^ dmax) := by
  unfold alignRow
  split
  · simp only [abs_zero]; positivity
  · rename_i E hE
    set fl := bs.filter fun p => p.1 ≠ 0
    have hterm : ∀ y ∈ fl.map (moveTo (E - dmax)), |y| ≤ B * 2 ^ dmax := by
      intro y hy
      obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hy
      have hpb : p ∈ bs := (List.mem_filter.mp hp).1
      have hnz : p.1 ≠ 0 := by simpa using (List.mem_filter.mp hp).2
      exact abs_moveTo_le (hB p hpb) (alignRow_shift_le hE p hpb hnz)
    have hs := abs_sum_le_length_mul _ _ hterm
    have hlen : (fl.map (moveTo (E - dmax))).length ≤ bs.length := by
      simp only [List.length_map]; exact List.length_filter_le _ _
    have hc : (0 : ℤ) ≤ B * 2 ^ dmax := by positivity
    calc |(fl.map (moveTo (E - dmax))).sum| ≤ (fl.map (moveTo (E - dmax))).length * (B * 2 ^ dmax) := hs
      _ ≤ bs.length * (B * 2 ^ dmax) := by
          have : ((fl.map (moveTo (E - dmax))).length : ℤ) ≤ bs.length := by exact_mod_cast hlen
          nlinarith

/-- At K3.1's shapes (an expert row of at most 512 blocks, `Δ = 24`, a block sum below `32 · 12 · 229376`) the aligned
sum is below `2^60`, inside 64 bits (spec §11). -/
theorem alignRow_fits_k31 {bs : List (ℤ × ℤ)} (hn : bs.length ≤ 512)
    (hB : ∀ p ∈ bs, |p.1| ≤ 32 * 12 * 229376) : |(alignRow bs 24).1| < 2 ^ 60 := by
  have h := alignRow_abs_le (dmax := 24) (by norm_num) hB
  have hn' : (bs.length : ℤ) ≤ 512 := by exact_mod_cast hn
  have hc : ((32 : ℤ) * 12 * 229376 * 2 ^ 24) = 1477743627730944 := by norm_num
  have h60 : (2 : ℤ) ^ 60 = 1152921504606846976 := by norm_num
  have : (bs.length : ℤ) * (32 * 12 * 229376 * 2 ^ 24) ≤ 512 * 1477743627730944 := by
    rw [hc]; nlinarith
  rw [hc] at h
  linarith

end K3Q

end
