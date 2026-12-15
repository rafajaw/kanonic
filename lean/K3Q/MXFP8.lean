module

public import Mathlib.Tactic
public import Mathlib.Data.Int.Log
public import K3Q.Primitives

/-!
# MXFP8 activations: the routed experts' input (§4.3)

An AF1 vector is re-encoded per 32-block as E4M3 values with one shared scale
exponent. An element is carried as the exact integer `Â = e4m3 · 2^9` on grid
`s − 9`, so `|Â| ≤ 448 · 2^9 = 229376`:
- `s = ⌈log2(amax / 448)⌉` for the block's largest magnitude `amax`; the block's
  largest normalized magnitude then lies in `(224, 448]` and never saturates;
- an all-zero block has `s = −127` and its elements are 0;
- each element's magnitude, in `Â` units (`|v| · 2^(9 − s)`), is rounded to the
  nearest E4M3 level, ties to an even mantissa; subnormals are kept; a magnitude
  above 448 (`Â` above 229376) clamps, a FORBIDDEN site.

**The E4M3 levels in `Â` units** are `m · 2^i` with `m < 16` and either `i = 0`
(the subnormals `0…7` and the first binade `8…15`) or `8 ≤ m` (a normal binade
`[8 · 2^i, 16 · 2^i)` with step `2^i`), up to 229376 = `14 · 2^14` (`IsE4M3`).
The machine (`kanonic_machine::ops::encode_e4m3_mag`) rounds a magnitude `y` to
a multiple of its binade's step `2^k`, `k = max(⌊log2 y⌋ − 3, 0)`, ties to even:
`e4m3Round` below.

What is proved:
- `rneQ_spec`, `rneQ_nearest`: the rational RNE is within one half and nearest
  among ALL integers, even at an exact half;
- `e4m3Round_isE4M3`: for `0 ≤ y ≤ 229376` the result IS an E4M3 level;
- `e4m3Round_nearest`: it is a NEAREST E4M3 level to `y`, among all of them (the
  binade argument: every level is a multiple of the step or below `8 · 2^k ≤ y`);
- `e4m3Round_tie_even`: at an exact midpoint of the step the mantissa is even;
- `e4m3Round_no_clamp`: no magnitude up to 229376 reaches the clamp;
- `mx8Scale_spec`, `mx8Scale_unique`: the block's largest magnitude lies in
  `(224 · 2^s, 448 · 2^s]`, and `s` is the only integer with that property;
- `mx8_no_saturation`: inside a block every element's magnitude in `Â` units is
  at most 229376, so the forbidden clamp never fires.
-/

public section

namespace K3Q

/-! ## The rational round-half-even -/

/-- RNE of a rational to an integer: `rneDiv` of its numerator by its denominator. -/
@[expose] def rneQ (q : ℚ) : ℤ := rneDiv q.num q.den

theorem rneQ_two_mul (q : ℚ) :
    2 * (q - rneQ q) = ((2 * (q.num - rneQ q * q.den) : ℤ) : ℚ) / (q.den : ℚ) := by
  have hd : (q.den : ℚ) ≠ 0 := by exact_mod_cast q.den_ne_zero
  generalize rneQ q = r
  rw [eq_div_iff hd]
  push_cast
  rw [← Rat.mul_den_eq_num q]
  ring

/-- Within one half, and even at an exact half. -/
theorem rneQ_spec (q : ℚ) :
    |q - rneQ q| ≤ 1 / 2 ∧ ((2 * (q - rneQ q) = 1 ∨ 2 * (q - rneQ q) = -1) → rneQ q % 2 = 0) := by
  have hd : (0 : ℤ) < q.den := by exact_mod_cast q.den_pos
  have hdq : (0 : ℚ) < q.den := by exact_mod_cast q.den_pos
  obtain ⟨h1, h2, h3⟩ := rneDiv_spec q.num hd
  have key := rneQ_two_mul q
  have e1 : (-(q.den : ℚ)) ≤ ((2 * (q.num - rneQ q * q.den) : ℤ) : ℚ) := by
    unfold rneQ; exact_mod_cast h1
  have e2 : ((2 * (q.num - rneQ q * q.den) : ℤ) : ℚ) ≤ (q.den : ℚ) := by
    unfold rneQ; exact_mod_cast h2
  have lo : -1 ≤ 2 * (q - rneQ q) := by
    rw [key, le_div_iff₀ hdq]; linarith
  have hi : 2 * (q - rneQ q) ≤ 1 := by
    rw [key, div_le_iff₀ hdq]; linarith
  refine ⟨abs_le.mpr ⟨by linarith, by linarith⟩, ?_⟩
  intro h
  unfold rneQ
  apply h3
  rcases h with h | h
  · left
    rw [key, div_eq_iff hdq.ne'] at h
    unfold rneQ at h
    exact_mod_cast (by linarith : ((2 * (q.num - rneDiv q.num q.den * q.den) : ℤ) : ℚ) = (q.den : ℚ))
  · right
    rw [key, div_eq_iff hdq.ne'] at h
    unfold rneQ at h
    exact_mod_cast (by linarith : ((2 * (q.num - rneDiv q.num q.den * q.den) : ℤ) : ℚ) = -(q.den : ℚ))

/-- The rational RNE is NEAREST among all integers. -/
theorem rneQ_nearest (q : ℚ) (z : ℤ) : |q - rneQ q| ≤ |q - z| := by
  have h := (rneQ_spec q).1
  rcases eq_or_ne z (rneQ q) with rfl | hne
  · exact le_refl _
  · have h1 : (1 : ℚ) ≤ |(rneQ q : ℚ) - z| := by
      have : (1 : ℤ) ≤ |rneQ q - z| := Int.one_le_abs (sub_ne_zero.mpr hne.symm)
      exact_mod_cast this
    have htri : |(rneQ q : ℚ) - z| ≤ |q - rneQ q| + |q - z| := by
      calc |(rneQ q : ℚ) - z| = |(q - z) - (q - rneQ q)| := by ring_nf
        _ ≤ |q - z| + |q - rneQ q| := abs_sub _ _
        _ = |q - rneQ q| + |q - z| := by ring
    linarith

theorem rneQ_le {q : ℚ} {z : ℤ} (h : q ≤ z) : rneQ q ≤ z := by
  have h1 := (rneQ_spec q).1
  rw [abs_le] at h1
  have : (rneQ q : ℚ) < z + 1 := by linarith
  exact_mod_cast (Int.lt_add_one_iff.mp (by exact_mod_cast this))

theorem le_rneQ {q : ℚ} {z : ℤ} (h : (z : ℚ) ≤ q) : z ≤ rneQ q := by
  have h1 := (rneQ_spec q).1
  rw [abs_le] at h1
  have : (z : ℚ) - 1 < rneQ q := by linarith
  have : z - 1 < rneQ q := by exact_mod_cast this
  omega

/-! ## The E4M3 levels and the rounding -/

/-- An E4M3 level in `Â` units: `m · 2^i`, `m < 16`, `i = 0` or `8 ≤ m`, at most 229376. -/
@[expose] def IsE4M3 (a : ℤ) : Prop :=
  0 ≤ a ∧ a ≤ 229376 ∧ ∃ m i : ℕ, a = (m : ℤ) * 2 ^ i ∧ m < 16 ∧ (i = 0 ∨ 8 ≤ m)

/-- Every E4M3 level is a multiple of `2^k`, or below `8 · 2^k`: a level of a
binade below the one of step `2^k`. -/
theorem IsE4M3.dvd_or_lt {a : ℤ} (h : IsE4M3 a) (k : ℕ) :
    (2 : ℤ) ^ k ∣ a ∨ a < 8 * 2 ^ k := by
  obtain ⟨_, _, m, i, rfl, hm, _⟩ := h
  rcases le_or_gt k i with hki | hki
  · left
    exact Dvd.dvd.mul_left (pow_dvd_pow 2 hki) _
  · right
    have h1 : (m : ℤ) * 2 ^ i < 16 * 2 ^ i := by
      have : (0 : ℤ) < 2 ^ i := by positivity
      nlinarith
    have h2 : (16 : ℤ) * 2 ^ i ≤ 8 * 2 ^ k := by
      have : (2 : ℤ) ^ (i + 1) ≤ 2 ^ k := pow_le_pow_right₀ (by norm_num) (by omega)
      rw [pow_succ] at this
      linarith
    linarith

/-- The binade step's exponent of `y > 0`: `max(⌊log2 y⌋ − 3, 0)`. -/
@[expose] def e4m3StepExp (y : ℚ) : ℕ := (Int.log 2 y - 3).toNat

/-- `encode_e4m3_mag`: round `y ≥ 0` (in `Â` units) to a multiple of its binade's
step, ties to even; above 229376, the clamp. -/
@[expose] def e4m3Round (y : ℚ) : ℤ :=
  if y ≤ 0 then 0
  else min (rneQ (y / 2 ^ e4m3StepExp y) * 2 ^ e4m3StepExp y) 229376

/-- `y < 16 · 2^k`, and `8 · 2^k ≤ y` when the step is above 1. -/
theorem e4m3Step_bounds {y : ℚ} (hy : 0 < y) :
    y < 16 * 2 ^ e4m3StepExp y ∧ (0 < e4m3StepExp y → 8 * 2 ^ e4m3StepExp y ≤ y) := by
  have hb : 1 < (2 : ℕ) := by norm_num
  have hlo := Int.zpow_log_le_self (R := ℚ) hb hy
  have hhi := Int.lt_zpow_succ_log_self (R := ℚ) hb y
  push_cast at hlo hhi
  unfold e4m3StepExp
  set j := Int.log 2 y with hj
  rcases le_or_gt 3 j with h3 | h3
  · have hk : ((j - 3).toNat : ℤ) = j - 3 := Int.toNat_of_nonneg (by omega)
    have e16 : (16 : ℚ) * 2 ^ (j - 3).toNat = 2 ^ (j + 1) := by
      rw [← zpow_natCast, hk, show j + 1 = (j - 3) + 4 by ring, zpow_add₀ (by norm_num)]
      norm_num; ring
    have e8 : (8 : ℚ) * 2 ^ (j - 3).toNat = 2 ^ j := by
      rw [← zpow_natCast, hk, show j = (j - 3) + 3 by ring, zpow_add₀ (by norm_num)]
      norm_num; ring
    exact ⟨by rw [e16]; exact hhi, fun _ => by rw [e8]; exact hlo⟩
  · have hk : (j - 3).toNat = 0 := Int.toNat_eq_zero.mpr (by omega)
    rw [hk]
    refine ⟨?_, fun h => absurd h (lt_irrefl 0)⟩
    have : (2 : ℚ) ^ (j + 1) ≤ 2 ^ (3 : ℤ) := zpow_le_zpow_right₀ (by norm_num) (by omega)
    norm_num at this ⊢
    linarith

/-- A magnitude up to 229376 has a step exponent of at most 14. -/
theorem e4m3StepExp_le {y : ℚ} (hy : 0 < y) (hmax : y ≤ 229376) : e4m3StepExp y ≤ 14 := by
  have hb : 1 < (2 : ℕ) := by norm_num
  have hlo := Int.zpow_log_le_self (R := ℚ) hb hy
  push_cast at hlo
  unfold e4m3StepExp
  have hj : Int.log 2 y < 18 := by
    by_contra h
    rw [not_lt] at h
    have : (2 : ℚ) ^ (18 : ℤ) ≤ 2 ^ Int.log 2 y := zpow_le_zpow_right₀ (by norm_num) h
    norm_num at this
    linarith
  omega

/-- **No magnitude up to 229376 reaches the clamp**: the rounded multiple of the
step is at most `14 · 2^14`, itself a multiple of every step up to `2^14`. -/
theorem e4m3Round_no_clamp {y : ℚ} (hy : 0 < y) (hmax : y ≤ 229376) :
    rneQ (y / 2 ^ e4m3StepExp y) * 2 ^ e4m3StepExp y ≤ 229376 := by
  set k := e4m3StepExp y with hk
  have hk14 : k ≤ 14 := e4m3StepExp_le hy hmax
  have hu : (0 : ℚ) < 2 ^ k := by positivity
  set z : ℤ := 14 * 2 ^ (14 - k) with hz
  have hzu : (z : ℚ) * 2 ^ k = 229376 := by
    rw [hz]; push_cast
    rw [mul_assoc, ← pow_add, Nat.sub_add_cancel hk14]; norm_num
  have hle : y / 2 ^ k ≤ z := by
    rw [div_le_iff₀ hu, hzu]; exact hmax
  have hr := rneQ_le hle
  have hzu' : z * 2 ^ k = 229376 := by exact_mod_cast hzu
  have h2k : (0 : ℤ) < 2 ^ k := by positivity
  nlinarith

theorem e4m3Round_eq {y : ℚ} (hy : 0 < y) (hmax : y ≤ 229376) :
    e4m3Round y = rneQ (y / 2 ^ e4m3StepExp y) * 2 ^ e4m3StepExp y := by
  unfold e4m3Round
  split_ifs with h
  · exact absurd h (not_le.mpr hy)
  · exact min_eq_left (e4m3Round_no_clamp hy hmax)

/-- **For `0 ≤ y ≤ 229376` the result is an E4M3 level.** -/
theorem e4m3Round_isE4M3 {y : ℚ} (h0 : 0 ≤ y) (hmax : y ≤ 229376) : IsE4M3 (e4m3Round y) := by
  rcases h0.lt_or_eq with hy | rfl
  · rw [e4m3Round_eq hy hmax]
    set k := e4m3StepExp y with hk
    have hu : (0 : ℚ) < 2 ^ k := by positivity
    obtain ⟨hup, hdn⟩ := e4m3Step_bounds hy
    rw [← hk] at hup hdn
    set r := rneQ (y / 2 ^ k) with hr
    have hr16 : r ≤ 16 := rneQ_le (by rw [div_le_iff₀ hu]; push_cast; linarith)
    have hr0 : 0 ≤ r := le_rneQ (by push_cast; positivity)
    have hclamp := e4m3Round_no_clamp hy hmax
    rw [← hk, ← hr] at hclamp
    refine ⟨by positivity, hclamp, ?_⟩
    rcases eq_or_lt_of_le hr16 with h16 | hlt
    · refine ⟨8, k + 1, ?_, by norm_num, Or.inr le_rfl⟩
      rw [h16, pow_succ]; push_cast; ring
    · refine ⟨r.toNat, k, by rw [Int.toNat_of_nonneg hr0], by omega, ?_⟩
      rcases Nat.eq_zero_or_pos k with hk0 | hkpos
      · exact Or.inl hk0
      · right
        have h8 := hdn hkpos
        have : (8 : ℤ) ≤ r := le_rneQ (by rw [le_div_iff₀ hu]; push_cast; linarith)
        omega
  · refine ⟨by simp [e4m3Round], by simp [e4m3Round], 0, 0, by simp [e4m3Round], by norm_num, Or.inl rfl⟩

/-- **The result is a NEAREST E4M3 level to `y`, among all of them.** -/
theorem e4m3Round_nearest {y : ℚ} (h0 : 0 ≤ y) (hmax : y ≤ 229376) {a : ℤ} (ha : IsE4M3 a) :
    |y - e4m3Round y| ≤ |y - a| := by
  rcases h0.lt_or_eq with hy | rfl
  · rw [e4m3Round_eq hy hmax]
    set k := e4m3StepExp y with hk
    have hu : (0 : ℚ) < 2 ^ k := by positivity
    obtain ⟨_, hdn⟩ := e4m3Step_bounds hy
    rw [← hk] at hdn
    -- a multiple of the step: the nearest multiple wins
    have mult : ∀ z : ℤ, |y - (rneQ (y / 2 ^ k) * 2 ^ k : ℤ)| ≤ |y - (z * 2 ^ k : ℤ)| := by
      intro z
      have e : ∀ c : ℤ, |y - ((c * 2 ^ k : ℤ) : ℚ)| = |y / 2 ^ k - c| * 2 ^ k := by
        intro c
        push_cast
        rw [← abs_of_pos hu, ← abs_mul, abs_of_pos hu]
        congr 1
        field_simp
      rw [e, e]
      exact mul_le_mul_of_nonneg_right (rneQ_nearest _ _) hu.le
    rcases ha.dvd_or_lt k with ⟨z, hz⟩ | hlt
    · rw [hz, mul_comm ((2 : ℤ) ^ k) z]
      exact mult z
    · -- a level below `8 · 2^k`: then the step is above 1 (else every integer is a multiple), and 8 · 2^k ≤ y
      rcases Nat.eq_zero_or_pos k with hk0 | hkpos
      · have := mult a
        rw [hk0] at this ⊢
        simpa using this
      · have h8 := hdn hkpos
        have hm := mult 8
        have hla : (a : ℚ) < 8 * 2 ^ k := by exact_mod_cast hlt
        have e8 : |y - ((8 * 2 ^ k : ℤ) : ℚ)| = y - 8 * 2 ^ k := by
          push_cast; exact abs_of_nonneg (by linarith)
        rw [e8] at hm
        have : y - 8 * 2 ^ k < |y - a| := by
          rw [abs_of_pos (by linarith : (0 : ℚ) < y - a)]; linarith
        linarith
  · simp [e4m3Round]

/-- **Ties to an even mantissa**: at an exact midpoint of the step, the multiple chosen is even. -/
theorem e4m3Round_tie_even {y : ℚ}
    (htie : 2 * (y / 2 ^ e4m3StepExp y - rneQ (y / 2 ^ e4m3StepExp y)) = 1 ∨
      2 * (y / 2 ^ e4m3StepExp y - rneQ (y / 2 ^ e4m3StepExp y)) = -1) :
    rneQ (y / 2 ^ e4m3StepExp y) % 2 = 0 :=
  (rneQ_spec _).2 htie

/-! ## The block scale -/

/-- The block scale `s = ⌈log2(amax / 448)⌉`. -/
@[expose] def mx8Scale (amax : ℚ) : ℤ := Int.clog 2 (amax / 448)

/-- The block's largest magnitude lies in `(224 · 2^s, 448 · 2^s]`. -/
theorem mx8Scale_spec {amax : ℚ} (h : 0 < amax) :
    224 * (2 : ℚ) ^ mx8Scale amax < amax ∧ amax ≤ 448 * (2 : ℚ) ^ mx8Scale amax := by
  have h6 : 0 < amax / 448 := by positivity
  have hb : 1 < (2 : ℕ) := by norm_num
  have hu := Int.self_le_zpow_clog (R := ℚ) hb (amax / 448)
  have hl := Int.zpow_pred_clog_lt_self (R := ℚ) hb h6
  push_cast at hu hl
  unfold mx8Scale
  have hsplit : (2 : ℚ) ^ (Int.clog 2 (amax / 448) - 1) = (2 : ℚ) ^ Int.clog 2 (amax / 448) / 2 := by
    rw [zpow_sub₀ (by norm_num), zpow_one]
  rw [hsplit] at hl
  constructor <;> linarith

/-- `s` is the ONLY integer with `224 · 2^s < amax ≤ 448 · 2^s`. -/
theorem mx8Scale_unique {amax : ℚ} {t : ℤ} (h3 : 224 * (2 : ℚ) ^ t < amax)
    (h6 : amax ≤ 448 * (2 : ℚ) ^ t) : mx8Scale amax = t := by
  have hpos : 0 < amax := by
    have := zpow_pos (by norm_num : (0 : ℚ) < 2) t
    linarith
  obtain ⟨a, b⟩ := mx8Scale_spec hpos
  by_contra hne
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · have hle : (2 : ℚ) ^ (mx8Scale amax + 1) ≤ 2 ^ t := zpow_le_zpow_right₀ (by norm_num) (by omega)
    rw [zpow_add_one₀ (by norm_num)] at hle
    linarith
  · have hle : (2 : ℚ) ^ (t + 1) ≤ 2 ^ mx8Scale amax := zpow_le_zpow_right₀ (by norm_num) (by omega)
    rw [zpow_add_one₀ (by norm_num)] at hle
    linarith

/-- **Inside a block nothing reaches the forbidden clamp**: every magnitude at most
the block's largest is at most 229376 in `Â` units. -/
theorem mx8_no_saturation {amax v : ℚ} (h : 0 < amax) (hv : |v| ≤ amax) :
    |v| * 2 ^ (9 - mx8Scale amax) ≤ 229376 := by
  obtain ⟨_, h6⟩ := mx8Scale_spec h
  have hp : (0 : ℚ) < 2 ^ (9 - mx8Scale amax) := zpow_pos (by norm_num) _
  have hc : (2 : ℚ) ^ mx8Scale amax * 2 ^ (9 - mx8Scale amax) = 512 := by
    rw [← zpow_add₀ (by norm_num)]
    norm_num
  have : |v| * 2 ^ (9 - mx8Scale amax) ≤ 448 * 2 ^ mx8Scale amax * 2 ^ (9 - mx8Scale amax) :=
    mul_le_mul_of_nonneg_right (by linarith) hp.le
  nlinarith

/-- One element at block scale `s`: the sign, then the magnitude in `Â` units, rounded. -/
@[expose] def mx8Elem (s : ℤ) (v : ℚ) : ℤ :=
  if v < 0 then -e4m3Round (-v * 2 ^ (9 - s)) else e4m3Round (v * 2 ^ (9 - s))

/-- Inside a block, every element is `±` an E4M3 level. -/
theorem mx8Elem_isE4M3 {amax v : ℚ} (h : 0 < amax) (hv : |v| ≤ amax) :
    IsE4M3 |mx8Elem (mx8Scale amax) v| := by
  have hs := mx8_no_saturation h hv
  unfold mx8Elem
  split_ifs with hneg
  · rw [abs_neg]
    have hy : 0 ≤ -v * 2 ^ (9 - mx8Scale amax) := by
      have : (0 : ℚ) < 2 ^ (9 - mx8Scale amax) := zpow_pos (by norm_num) _
      nlinarith
    have hy' : -v * 2 ^ (9 - mx8Scale amax) ≤ 229376 := by rwa [abs_of_neg hneg] at hs
    have := e4m3Round_isE4M3 hy hy'
    rwa [abs_of_nonneg this.1]
  · rw [not_lt] at hneg
    have hy : 0 ≤ v * 2 ^ (9 - mx8Scale amax) := by positivity
    have hy' : v * 2 ^ (9 - mx8Scale amax) ≤ 229376 := by rwa [abs_of_nonneg hneg] at hs
    have := e4m3Round_isE4M3 hy hy'
    rwa [abs_of_nonneg this.1]

end K3Q

end
