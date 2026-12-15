module

public import Mathlib.Tactic
public import Mathlib.Data.Int.Log
public import K3Q.MXFP4

/-!
# MXFP4 from dense weights: the fake quantization (§3.3)

A routed expert stored DENSE (bf16, or f32 rounded to bf16 first) is mapped per
32-column block along the input dimension:
- the block's scale is `s = ⌈log2(amax / 6)⌉`, `amax` the largest magnitude of
  the block, by exact dyadic comparison; an all-zero block has `s = −127`;
- each element's doubled normalized magnitude `|w| · 2^(1 − s)` is rounded to
  the nearest doubled level of `{0, 1, 2, 3, 4, 6, 8, 12}`, a tie at a midpoint
  going to the LARGER magnitude, and the sign is reapplied.

An element's value is then `code · 2^(s − 1)` (`mxfp4Elem`, `MXFP4.lean`).
The definitions here are on exact rational values; the machine computes the
same comparisons on the dyadics exactly (`kanonic_load::weights::mxfp4_fake_quant`).

What is proved:
- `mxScale_spec`, `mxScale_unique`: the block's largest magnitude lies in
  `(3 · 2^s, 6 · 2^s]`, and `s` is the ONLY integer with that property. So it is
  the least `t` with `amax ≤ 6 · 2^t` (`mxScale_least`), and the block's largest
  normalized magnitude lies in `(3, 6]`;
- `roundDoubled_mem`, `roundDoubled_nearest`, `roundDoubled_tie`,
  `roundDoubled_mono`, `roundDoubled_clamp`: the rounding gives a doubled level,
  a nearest one (for every `x`), the larger one at each of the seven midpoints,
  and is monotone;
- `fqElem_mem`: every code is one of the PACKED format's codes (`mxfp4Codes`),
  so the dense and the packed storage give operands of one set;
- `fq_no_saturation`, `fq_amax_range`: no element of a block exceeds the largest
  level before rounding (the clamp is never reached), and the block's largest
  element's doubled magnitude lies in `(6, 12]`;
- `fqElem_nearest`, `fqBlock_nearest`: each element's value is a NEAREST point
  of its block's grid `{c · 2^(s − 1) : c a code}`; `fqBlock_no_saturation`: no
  element of a block reaches the clamp;
- `fqBlock_length`, `fqBlock_zero`: the block keeps its length; an all-zero
  block has scale `−127` and every code `0`.

Not here: the bf16 words' decode (`Decode.lean`) and the bit-order shortcut the
machine uses for `amax` (the largest low-15-bit pattern), which is an
implementation of the same maximum.
-/

public section

namespace K3Q

/-! ## The block scale -/

/-- The block scale `s = ⌈log2(amax / 6)⌉` (`Int.clog 2` is `⌈log2⌉`). -/
@[expose] def mxScale (amax : ℚ) : ℤ := Int.clog 2 (amax / 6)

/-- The block's largest magnitude lies in `(3 · 2^s, 6 · 2^s]`. -/
theorem mxScale_spec {amax : ℚ} (h : 0 < amax) :
    3 * (2 : ℚ) ^ mxScale amax < amax ∧ amax ≤ 6 * (2 : ℚ) ^ mxScale amax := by
  have h6 : 0 < amax / 6 := by positivity
  have hb : 1 < (2 : ℕ) := by norm_num
  have hu := Int.self_le_zpow_clog (R := ℚ) hb (amax / 6)
  have hl := Int.zpow_pred_clog_lt_self (R := ℚ) hb h6
  push_cast at hu hl
  unfold mxScale
  have hsplit : (2 : ℚ) ^ (Int.clog 2 (amax / 6) - 1) = (2 : ℚ) ^ Int.clog 2 (amax / 6) / 2 := by
    rw [zpow_sub₀ (by norm_num), zpow_one]
  rw [hsplit] at hl
  constructor <;> linarith

/-- `s` is the ONLY integer `t` with `3 · 2^t < amax ≤ 6 · 2^t`. -/
theorem mxScale_unique {amax : ℚ} {t : ℤ} (h3 : 3 * (2 : ℚ) ^ t < amax)
    (h6 : amax ≤ 6 * (2 : ℚ) ^ t) : mxScale amax = t := by
  have hpos : 0 < amax := by
    have := zpow_pos (by norm_num : (0 : ℚ) < 2) t
    linarith
  obtain ⟨a, b⟩ := mxScale_spec hpos
  by_contra hne
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · have hle : (2 : ℚ) ^ (mxScale amax + 1) ≤ 2 ^ t :=
      zpow_le_zpow_right₀ (by norm_num) (by omega)
    rw [zpow_add_one₀ (by norm_num)] at hle
    linarith
  · have hle : (2 : ℚ) ^ (t + 1) ≤ 2 ^ mxScale amax :=
      zpow_le_zpow_right₀ (by norm_num) (by omega)
    rw [zpow_add_one₀ (by norm_num)] at hle
    linarith

/-- `s` is the least `t` with `amax ≤ 6 · 2^t`: the `⌈log2(amax / 6)⌉` the spec
names, by exact comparison. -/
theorem mxScale_least {amax : ℚ} (h : 0 < amax) {t : ℤ} (ht : amax ≤ 6 * (2 : ℚ) ^ t) :
    mxScale amax ≤ t := by
  obtain ⟨a, _⟩ := mxScale_spec h
  by_contra hlt
  rw [not_le] at hlt
  have hle : (2 : ℚ) ^ (t + 1) ≤ 2 ^ mxScale amax :=
    zpow_le_zpow_right₀ (by norm_num) (by omega)
  rw [zpow_add_one₀ (by norm_num)] at hle
  linarith

/-! ## The doubled levels and their rounding -/

/-- The doubled levels `{0, 1, 2, 3, 4, 6, 8, 12}`: twice E2M1's magnitudes
`{0, ½, 1, 1½, 2, 3, 4, 6}`. -/
@[expose] def doubledLevels : List ℤ := [0, 1, 2, 3, 4, 6, 8, 12]

/-- Round a doubled normalized magnitude to the nearest doubled level. At a
midpoint (`½, 1½, 2½, 3½, 5, 7, 10`) the LARGER level; from 12 up, 12. -/
@[expose] def roundDoubled (x : ℚ) : ℤ :=
  if x < 1 / 2 then 0
  else if x < 3 / 2 then 1
  else if x < 5 / 2 then 2
  else if x < 7 / 2 then 3
  else if x < 5 then 4
  else if x < 7 then 6
  else if x < 10 then 8
  else 12

theorem roundDoubled_mem (x : ℚ) : roundDoubled x ∈ doubledLevels := by
  unfold roundDoubled doubledLevels
  split_ifs <;> simp

/-- The rounding is to a NEAREST doubled level, for every `x` (below 0 the level 0, from 12 up the level 12). -/
theorem roundDoubled_nearest (x : ℚ) {L : ℤ}
    (hL : L ∈ doubledLevels) : |x - roundDoubled x| ≤ |x - L| := by
  rw [← sq_le_sq]
  simp only [doubledLevels, List.mem_cons, List.not_mem_nil, or_false] at hL
  unfold roundDoubled
  rcases hL with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    split_ifs <;> push_cast <;> nlinarith

/-- A tie at each of the seven midpoints goes to the LARGER level. -/
theorem roundDoubled_tie :
    roundDoubled (1 / 2) = 1 ∧ roundDoubled (3 / 2) = 2 ∧ roundDoubled (5 / 2) = 3 ∧
      roundDoubled (7 / 2) = 4 ∧ roundDoubled 5 = 6 ∧ roundDoubled 7 = 8 ∧
      roundDoubled 10 = 12 := by
  unfold roundDoubled
  norm_num

theorem roundDoubled_mono {x y : ℚ} (h : x ≤ y) : roundDoubled x ≤ roundDoubled y := by
  unfold roundDoubled
  split_ifs <;> norm_num <;> linarith

/-- From 12 up the rounding is 12 (the `[−6, 6]` clamp before rounding). -/
theorem roundDoubled_clamp {x : ℚ} (h : 12 ≤ x) : roundDoubled x = 12 := by
  unfold roundDoubled
  split_ifs <;> first | rfl | linarith

theorem roundDoubled_zero : roundDoubled 0 = 0 := by
  unfold roundDoubled
  norm_num

/-! ## One element -/

/-- One element at block scale `s`: the sign, then the rounded doubled
magnitude `|w| · 2^(1 − s)`. -/
@[expose] def fqElem (s : ℤ) (w : ℚ) : ℤ :=
  if w < 0 then -roundDoubled (-w * 2 ^ (1 - s)) else roundDoubled (w * 2 ^ (1 - s))

theorem doubledLevels_codes {r : ℤ} (h : r ∈ doubledLevels) :
    r ∈ mxfp4Codes ∧ -r ∈ mxfp4Codes := by
  simp only [doubledLevels, List.mem_cons, List.not_mem_nil, or_false] at h
  rcases h with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> simp [mxfp4Codes]

/-- Every code of the dense mapping is one of the packed format's codes. -/
theorem fqElem_mem (s : ℤ) (w : ℚ) : fqElem s w ∈ mxfp4Codes := by
  unfold fqElem
  split_ifs
  · exact (doubledLevels_codes (roundDoubled_mem _)).2
  · exact (doubledLevels_codes (roundDoubled_mem _)).1

theorem mxfp4Codes_neg {c : ℤ} (h : c ∈ mxfp4Codes) : -c ∈ mxfp4Codes := by
  simp only [mxfp4Codes, List.mem_cons, List.not_mem_nil, or_false] at h
  rcases h with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    simp [mxfp4Codes]

/-- The rounding is nearest among ALL the signed codes, for `x ≥ 0`: a negative
code is never nearer to a nonnegative `x` than the level `0` is. -/
theorem roundDoubled_nearest_codes {x : ℚ} (h0 : 0 ≤ x) {c : ℤ}
    (hc : c ∈ mxfp4Codes) : |x - roundDoubled x| ≤ |x - c| := by
  rcases le_or_gt 0 c with hcn | hcn
  · have hL : c ∈ doubledLevels := by
      simp only [mxfp4Codes, List.mem_cons, List.not_mem_nil, or_false] at hc
      rcases hc with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
        first | (exfalso; omega) | simp [doubledLevels]
    exact roundDoubled_nearest x hL
  · have hz := roundDoubled_nearest x (L := 0) (by simp [doubledLevels])
    have hc' : (c : ℚ) < 0 := by exact_mod_cast hcn
    have e1 : |x - (c : ℚ)| = x - c := abs_of_pos (by linarith)
    have e2 : |x - ((0 : ℤ) : ℚ)| = x := by simp [abs_of_nonneg h0]
    rw [e1]
    rw [e2] at hz
    linarith

theorem two_zpow_cancel (s : ℤ) : (2 : ℚ) ^ (1 - s) * 2 ^ (s - 1) = 1 := by
  rw [← zpow_add₀ (by norm_num)]
  simp

/-- The nonnegative case of `fqElem_nearest`, at the grid unit `u = 2^(s − 1)`. -/
theorem fq_nearest_nonneg {s : ℤ} {w : ℚ} (hw0 : 0 ≤ w) {c : ℤ}
    (hc : c ∈ mxfp4Codes) :
    |w - roundDoubled (w * 2 ^ (1 - s)) * 2 ^ (s - 1)| ≤ |w - c * 2 ^ (s - 1)| := by
  set u : ℚ := 2 ^ (s - 1) with hu
  have hupos : 0 < u := zpow_pos (by norm_num) _
  set x : ℚ := w * 2 ^ (1 - s) with hx
  have hwx : w = x * u := by
    rw [hx, hu, mul_assoc, two_zpow_cancel, mul_one]
  have hx0 : 0 ≤ x := by rw [hx]; positivity
  have key := roundDoubled_nearest_codes hx0 hc
  have e : ∀ r : ℚ, |w - r * u| = |x - r| * u := by
    intro r
    rw [hwx, ← sub_mul, abs_mul, abs_of_pos hupos]
  rw [e, e]
  exact mul_le_mul_of_nonneg_right key hupos.le

/-- **Each element's value `code · 2^(s − 1)` is a NEAREST point of the grid**
`{c · 2^(s − 1) : c a code}`, at any scale `s`. (Inside a block nothing reaches
the clamp, `fqBlock_no_saturation`; at the clamp, 12 is the nearest level
anyway, so this needs no bound.) -/
theorem fqElem_nearest {s : ℤ} {w : ℚ} {c : ℤ}
    (hc : c ∈ mxfp4Codes) : |w - fqElem s w * 2 ^ (s - 1)| ≤ |w - c * 2 ^ (s - 1)| := by
  unfold fqElem
  split_ifs with hneg
  · have h := fq_nearest_nonneg (s := s) (w := -w) (by linarith) (mxfp4Codes_neg hc)
    have e1 : |w - ((-roundDoubled (-w * 2 ^ (1 - s)) : ℤ) : ℚ) * 2 ^ (s - 1)| =
        |-w - (roundDoubled (-w * 2 ^ (1 - s)) : ℚ) * 2 ^ (s - 1)| := by
      rw [← abs_neg]; push_cast; ring_nf
    have e2 : |w - (c : ℚ) * 2 ^ (s - 1)| = |-w - ((-c : ℤ) : ℚ) * 2 ^ (s - 1)| := by
      rw [← abs_neg]; push_cast; ring_nf
    rw [e1, e2]
    exact h
  · rw [not_lt] at hneg
    exact fq_nearest_nonneg hneg hc

/-! ## The block -/

/-- No element of a block saturates: a magnitude at most the block's largest has
doubled normalized magnitude at most 12. -/
theorem fq_no_saturation {amax w : ℚ} (h : 0 < amax) (hw : |w| ≤ amax) :
    |w| * 2 ^ (1 - mxScale amax) ≤ 12 := by
  obtain ⟨_, h6⟩ := mxScale_spec h
  have hp : (0 : ℚ) < 2 ^ (1 - mxScale amax) := zpow_pos (by norm_num) _
  have hc : (2 : ℚ) ^ mxScale amax * 2 ^ (1 - mxScale amax) = 2 := by
    rw [← zpow_add₀ (by norm_num)]
    simp
  have : |w| * 2 ^ (1 - mxScale amax) ≤ 6 * 2 ^ mxScale amax * 2 ^ (1 - mxScale amax) :=
    mul_le_mul_of_nonneg_right (by linarith) hp.le
  nlinarith

/-- The block's largest element has doubled normalized magnitude in `(6, 12]`:
its normalized magnitude lies in `(3, 6]`. -/
theorem fq_amax_range {amax : ℚ} (h : 0 < amax) :
    6 < amax * 2 ^ (1 - mxScale amax) ∧ amax * 2 ^ (1 - mxScale amax) ≤ 12 := by
  obtain ⟨h3, h6⟩ := mxScale_spec h
  have hp : (0 : ℚ) < 2 ^ (1 - mxScale amax) := zpow_pos (by norm_num) _
  have hc : (2 : ℚ) ^ mxScale amax * 2 ^ (1 - mxScale amax) = 2 := by
    rw [← zpow_add₀ (by norm_num)]
    simp
  constructor <;> nlinarith

/-- A block's scale: `−127` for an all-zero block, `mxScale amax` otherwise. -/
@[expose] def blockScale (amax : ℚ) : ℤ := if amax = 0 then -127 else mxScale amax

/-- The block's largest magnitude. -/
@[expose] def blockAmax (ws : List ℚ) : ℚ := (ws.map fun w => |w|).foldr max 0

theorem blockAmax_nonneg (ws : List ℚ) : 0 ≤ blockAmax ws := by
  unfold blockAmax
  induction ws with
  | nil => simp
  | cons a t ih => simp only [List.map_cons, List.foldr_cons]; exact le_max_of_le_right ih

theorem le_blockAmax {ws : List ℚ} {w : ℚ} (h : w ∈ ws) : |w| ≤ blockAmax ws := by
  unfold blockAmax
  induction ws with
  | nil => simp at h
  | cons a t ih =>
    simp only [List.map_cons, List.foldr_cons]
    rcases List.mem_cons.mp h with rfl | ht
    · exact le_max_left _ _
    · exact le_max_of_le_right (ih ht)

/-- The block: its scale and each element's code. -/
@[expose] def fqBlock (ws : List ℚ) : ℤ × List ℤ :=
  (blockScale (blockAmax ws), ws.map (fqElem (blockScale (blockAmax ws))))

theorem fqBlock_length (ws : List ℚ) : (fqBlock ws).2.length = ws.length := by
  simp [fqBlock]

theorem fqBlock_codes_mem (ws : List ℚ) : ∀ c ∈ (fqBlock ws).2, c ∈ mxfp4Codes := by
  intro c hc
  simp only [fqBlock, List.mem_map] at hc
  obtain ⟨w, _, rfl⟩ := hc
  exact fqElem_mem _ _

theorem fqElem_zero (s : ℤ) : fqElem s 0 = 0 := by
  simp [fqElem, roundDoubled_zero]

/-- An all-zero block has scale `−127` and every code `0`. -/
theorem fqBlock_zero {ws : List ℚ} (h : ∀ w ∈ ws, w = 0) :
    fqBlock ws = (-127, ws.map fun _ => 0) := by
  have ha : blockAmax ws = 0 := by
    apply le_antisymm _ (blockAmax_nonneg ws)
    unfold blockAmax
    induction ws with
    | nil => simp
    | cons a t ih =>
      simp only [List.map_cons, List.foldr_cons]
      have ha0 : a = 0 := h a (List.mem_cons_self ..)
      have ht : ∀ w ∈ t, w = 0 := fun w hw => h w (List.mem_cons_of_mem _ hw)
      exact max_le (by simp [ha0]) (by
        have := ih ht
        exact this)
  simp only [fqBlock, ha, blockScale, ↓reduceIte]
  congr 1
  apply List.map_congr_left
  intro w hw
  rw [h w hw, fqElem_zero]

/-- **Every element's value is a nearest point of its block's grid.** -/
theorem fqBlock_nearest {ws : List ℚ} (w : ℚ) {c : ℤ} (hc : c ∈ mxfp4Codes) :
    |w - fqElem (fqBlock ws).1 w * 2 ^ ((fqBlock ws).1 - 1)| ≤
      |w - c * 2 ^ ((fqBlock ws).1 - 1)| :=
  fqElem_nearest hc

/-- **No element of a block saturates:** every element's doubled normalized
magnitude at the block's scale is at most 12, the largest level. -/
theorem fqBlock_no_saturation {ws : List ℚ} {w : ℚ} (hw : w ∈ ws) :
    |w| * 2 ^ (1 - (fqBlock ws).1) ≤ 12 := by
  have hle := le_blockAmax hw
  simp only [fqBlock, blockScale]
  split_ifs with h0
  · rw [h0] at hle
    have : |w| = 0 := le_antisymm hle (abs_nonneg w)
    rw [this, zero_mul]
    norm_num
  · have hpos : 0 < blockAmax ws := lt_of_le_of_ne (blockAmax_nonneg ws) (Ne.symm h0)
    exact fq_no_saturation hpos hle

end K3Q

end
