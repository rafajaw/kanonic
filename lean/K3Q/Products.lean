module

public import Mathlib.Tactic
public import K3Q.Primitives

public section

/-!
# Products (§4)

The machine's dots are exact in 64 bits. This file states the spec's bounds and
proves them: the dense dot, the MXFP4 × MXFP8 block sum, and the E4M3 element
range. Nothing here is a tolerance; every bound is an integer inequality.
-/

namespace K3Q

/-- The exact dot `Σ_j w_j · x_j`, truncating at the shorter list. -/
@[expose] def dot : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | w :: ws, x :: xs => w * x + dot ws xs

/-- A row of zero codes has a zero dot with anything: an all-zero MXFP4 block's sum is `0` whatever its scale. -/
theorem dot_zero_left : ∀ (ws xs : List Int), (∀ w ∈ ws, w = 0) → dot ws xs = 0
  | [], _, _ => by simp [dot]
  | _ :: _, [], _ => by simp [dot]
  | w :: ws, x :: xs, h => by
      simp only [dot]
      rw [h w (by simp), dot_zero_left ws xs (fun v hv => h v (by simp [hv]))]
      ring

/-- A dot against a zero vector is zero. -/
theorem dot_zero_right : ∀ (ws xs : List Int), (∀ x ∈ xs, x = 0) → dot ws xs = 0
  | [], _, _ => by simp [dot]
  | _ :: _, [], _ => by simp [dot]
  | w :: ws, x :: xs, h => by
      simp only [dot]
      rw [h x (by simp), dot_zero_right ws xs (fun v hv => h v (by simp [hv]))]
      ring

/-- A dense dot of two equal-length rows: `|ŵ| < 2^15` and `|x̂| < 2^22` give `|d| ≤ N · 2^37` (spec §11: an AF1
value is below `2^22` at its base, and a norm output, a fixed-base KF19 vector, reaches the rail `(2^15 − 1) · 2^7`, so
`2^22` is the activation's bound). This is the bound `matmul_bf16` relies on. -/
theorem dot_bound : ∀ {ws xs : List Int}, ws.length = xs.length →
    (∀ w ∈ ws, |w| < 2 ^ 15) → (∀ x ∈ xs, |x| < 2 ^ 22) →
    |dot ws xs| ≤ ws.length * 2 ^ 37
  | [], [], _, _, _ => by simp [dot]
  | [], _ :: _, hlen, _, _ => by simp at hlen
  | _ :: _, [], hlen, _, _ => by simp at hlen
  | w :: ws, x :: xs, hlen, hw, hx => by
      have hlen' : ws.length = xs.length := by simpa using hlen
      have hw' : ∀ w' ∈ ws, |w'| < 2 ^ 15 := by
        intro w' hw'; exact hw w' (by simp [hw'])
      have hx' : ∀ x' ∈ xs, |x'| < 2 ^ 22 := by
        intro x' hx'; exact hx x' (by simp [hx'])
      have ih := dot_bound hlen' hw' hx'
      have hw0 : |w| < 2 ^ 15 := hw w (by simp)
      have hx0 : |x| < 2 ^ 22 := hx x (by simp)
      have hwx : |w * x| < 2 ^ 37 := by
        rw [abs_mul]
        have hwn : (0 : Int) ≤ |w| := abs_nonneg w
        have hxn : (0 : Int) ≤ |x| := abs_nonneg x
        nlinarith
      show |w * x + dot ws xs| ≤ (ws.length + 1) * 2 ^ 37
      calc |w * x + dot ws xs| ≤ |w * x| + |dot ws xs| := abs_add_le _ _
        _ ≤ 2 ^ 37 + ws.length * 2 ^ 37 := by nlinarith
        _ = (ws.length + 1) * 2 ^ 37 := by ring

/-- The dense bound at the widest K3.1 activation (the dense FFN's 33792 terms): `33792 < 2^15.05`, so
`|d| < 2^52.1`, inside 64 bits (spec §11). -/
theorem dense_bound_fits (n : Nat) (hn : n ≤ 33792) : n * 2 ^ 37 < 2 ^ 63 := by
  have h63 : (33792 : Nat) * 2 ^ 37 < 2 ^ 63 := by norm_num
  nlinarith

/-! ## MXFP8's element range and the MXFP4 block sum -/

/-- An E4M3 element is carried as `e4m3 · 2^9`, so its magnitude is at most
`448 · 2^9 = 229376`. -/
@[expose] def e4m3MaxAHat : Nat := 448 * 2 ^ 9

theorem e4m3MaxAHat_eq : e4m3MaxAHat = 229376 := by norm_num [e4m3MaxAHat]

/-- A 32-block of MXFP4 × MXFP8: `|Ŵ| ≤ 12`, `|Â| ≤ 229376`, so the exact block
sum is at most `32 · 12 · 229376`, which is below `2^27`. -/
@[expose] def mxfp4BlockBound : Nat := 32 * 12 * e4m3MaxAHat

theorem mxfp4BlockBound_lt : mxfp4BlockBound < 2 ^ 27 := by
  norm_num [mxfp4BlockBound, e4m3MaxAHat]

/-- The block sum `Σ_j Ŵ_j · Â_j` over at most 32 terms is bounded by
`32 · 12 · 229376`. -/
theorem block_sum_bound {ws xs : List Int} (hlen : ws.length = xs.length)
    (hlen32 : ws.length ≤ 32)
    (hw : ∀ w ∈ ws, |w| ≤ 12) (hx : ∀ x ∈ xs, |x| ≤ 229376) :
    |dot ws xs| ≤ (32 : Int) * 12 * 229376 := by
  have hmain : ∀ (ws xs : List Int), ws.length = xs.length →
      (∀ w ∈ ws, |w| ≤ 12) → (∀ x ∈ xs, |x| ≤ 229376) →
      |dot ws xs| ≤ (ws.length : Int) * (12 * 229376) := by
    intro ws xs hlen hw hx
    induction ws generalizing xs with
    | nil => simp [dot]
    | cons w ws ih =>
        cases xs with
        | nil => simp at hlen
        | cons x xs =>
            have hlen' : ws.length = xs.length := by simpa using hlen
            have ih' := ih xs hlen' (by intro w' hw'; exact hw w' (by simp [hw']))
              (by intro x' hx'; exact hx x' (by simp [hx']))
            have hw0 : |w| ≤ 12 := hw w (by simp)
            have hx0 : |x| ≤ 229376 := hx x (by simp)
            have hwx : |w * x| ≤ 12 * 229376 := by
              rw [abs_mul]
              exact mul_le_mul hw0 hx0 (abs_nonneg x) (by norm_num)
            show |w * x + dot ws xs| ≤ ((ws.length + 1 : Nat) : Int) * (12 * 229376)
            push_cast
            calc |w * x + dot ws xs| ≤ |w * x| + |dot ws xs| := abs_add_le _ _
              _ ≤ 12 * 229376 + (ws.length : Int) * (12 * 229376) := by linarith
              _ = ((ws.length : Int) + 1) * (12 * 229376) := by ring
  have h := hmain ws xs hlen hw hx
  have hlen32' : (ws.length : Int) ≤ 32 := by exact_mod_cast hlen32
  calc |dot ws xs| ≤ (ws.length : Int) * (12 * 229376) := h
    _ ≤ 32 * (12 * 229376) := by
        apply mul_le_mul_of_nonneg_right hlen32'
        norm_num
    _ = 32 * 12 * 229376 := by ring

end K3Q

end
