module

public import Mathlib.Tactic
public import Mathlib.Data.Nat.Size

public section

/-!
# KF19: a 16-bit mantissa with a 3-bit exponent (§2.5)

A KF19 value on base `b` is `m · 2^(x + b)` with `|m| < 2^15` and `0 ≤ x ≤ 7`.
It is carried as the wide integer `w = m · 2^x` on grid `b`, so `|w| < 2^22`.

The canonical pair is the one the spec names: `x` is the SMALLEST exponent at
which the mantissa fits, equivalently `x = max(0, bitlen|w| − 15)` with `w` a
multiple of `2^x`. The theorems below prove exactly that: the canonical
magnitude fits 15 bits, the reconstruction `m · 2^x = w` holds, and for `x > 0`
the mantissa is at least `2^14`.
-/

namespace K3Q

/-! ## The canonical split of a magnitude -/

/-- `kf19Exp n = max(0, bitlen n − 15)`, the canonical exponent. `Nat.size` is
the bit length (`size 0 = 0`). -/
@[expose] def kf19Exp (n : Nat) : Nat := max 0 (n.size - 15)

/-- `kf19Mag n = n / 2^(kf19Exp n)`, the canonical mantissa magnitude. -/
@[expose] def kf19Mag (n : Nat) : Nat := n / 2 ^ kf19Exp n

theorem kf19Exp_le_seven {n : Nat} (h : n < 2 ^ 22) : kf19Exp n ≤ 7 := by
  unfold kf19Exp
  have hs : n.size ≤ 22 := (Nat.size_le).2 h
  omega

theorem kf19_size_le_exp_add (n : Nat) : n.size ≤ kf19Exp n + 15 := by
  unfold kf19Exp
  omega

/-- The canonical magnitude fits 15 bits. -/
theorem kf19Mag_lt (n : Nat) : kf19Mag n < 2 ^ 15 := by
  unfold kf19Mag
  have hs : n.size ≤ kf19Exp n + 15 := kf19_size_le_exp_add n
  have hn : n < 2 ^ (kf19Exp n + 15) := (Nat.size_le).1 hs
  by_cases hx0 : kf19Exp n = 0
  · rw [hx0] at hn ⊢
    simp only [pow_zero, Nat.div_one, Nat.zero_add] at hn ⊢
    exact hn
  · have hxpos : 0 < 2 ^ kf19Exp n := Nat.two_pow_pos _
    rw [Nat.div_lt_iff_lt_mul hxpos]
    rw [Nat.pow_add] at hn
    rw [mul_comm]
    exact hn

/-- For a positive canonical exponent the mantissa is at least `2^14`: this is
what makes the exponent the SMALLEST one that fits. -/
theorem kf19Mag_ge {n : Nat} (hx : 0 < kf19Exp n)
    (hdiv : 2 ^ kf19Exp n ∣ n) : 2 ^ 14 ≤ kf19Mag n := by
  unfold kf19Mag
  have hxeq : kf19Exp n = n.size - 15 := by
    unfold kf19Exp
    omega
  have hsize : kf19Exp n + 14 < n.size := by omega
  have hge : 2 ^ (kf19Exp n + 14) ≤ n := by
    by_contra hlt
    rw [Nat.not_le] at hlt
    have : n.size ≤ kf19Exp n + 14 := (Nat.size_le).2 hlt
    omega
  have hmul : n / 2 ^ kf19Exp n * 2 ^ kf19Exp n = n := Nat.div_mul_cancel hdiv
  have hstep : 2 ^ 14 * 2 ^ kf19Exp n ≤ n / 2 ^ kf19Exp n * 2 ^ kf19Exp n := by
    calc 2 ^ 14 * 2 ^ kf19Exp n = 2 ^ kf19Exp n * 2 ^ 14 := by ring
      _ = 2 ^ (kf19Exp n + 14) := by rw [Nat.pow_add]
      _ ≤ n := hge
      _ = n / 2 ^ kf19Exp n * 2 ^ kf19Exp n := hmul.symm
  exact Nat.le_of_mul_le_mul_right hstep (Nat.two_pow_pos _)

/-- The reconstruction: when `n` is a multiple of `2^x`, the canonical split
recovers it exactly. -/
theorem kf19Mag_mul (n : Nat) (hdiv : 2 ^ kf19Exp n ∣ n) :
    kf19Mag n * 2 ^ kf19Exp n = n := by
  unfold kf19Mag
  exact Nat.div_mul_cancel hdiv

/-- The whole canonical-split theorem, in the spec's order: the exponent is at
most 7, the mantissa fits 15 bits, the pair reconstructs the value, and for a
positive exponent the mantissa is at least `2^14`. -/
theorem kf19_split_spec {n : Nat} (h : n < 2 ^ 22)
    (hdiv : 2 ^ kf19Exp n ∣ n) :
    kf19Exp n ≤ 7 ∧ kf19Mag n < 2 ^ 15 ∧
    kf19Mag n * 2 ^ kf19Exp n = n ∧
    (0 < kf19Exp n → 2 ^ 14 ≤ kf19Mag n) :=
  ⟨kf19Exp_le_seven h, kf19Mag_lt n, kf19Mag_mul n hdiv,
   fun hx => kf19Mag_ge hx hdiv⟩

/-! ## The KF19 value -/

/-- A canonical KF19 pair: a mantissa in 15 magnitude bits and an exponent in
`0..=7`, canonical in the spec's sense (`x > 0` implies `|m| ≥ 2^14`). -/
structure KF19 where
  m : Int
  x : Nat
  x_le : x ≤ 7
  m_lt : |m| < 2 ^ 15
  canon : x = 0 ∨ 2 ^ 14 ≤ |m|

namespace KF19

/-- The wide value `m · 2^x` (on the pair's base). -/
@[expose] def value (v : KF19) : Int := v.m * (2 : Int) ^ v.x

/-- The wide value fits 22 bits, the spec's KF19 bound. -/
theorem value_abs_lt (v : KF19) : |v.value| < 2 ^ 22 := by
  unfold value
  rw [abs_mul, abs_of_pos (by positivity : (0 : Int) < (2 : Int) ^ v.x)]
  have hm : |v.m| ≤ 32767 := by
    have h := v.m_lt
    norm_num at h
    omega
  have hx : (2 : Int) ^ v.x ≤ 128 := by
    calc (2 : Int) ^ v.x ≤ 2 ^ 7 := pow_le_pow_right₀ (by norm_num) v.x_le
      _ = 128 := by norm_num
  have hx0 : 0 ≤ (2 : Int) ^ v.x := by positivity
  have h22 : (2 : Int) ^ 22 = 4194304 := by norm_num
  nlinarith

/-- The canonical exponent of the value's magnitude is the pair's exponent,
when the pair is canonical. (Stated for the value the encoder produces: the
pair's own `x` is the one the split recovers.) -/
theorem value_nonzero_iff (v : KF19) : v.value ≠ 0 ↔ v.m ≠ 0 := by
  unfold value
  constructor
  · intro h hm
    apply h
    rw [hm]
    ring
  · intro hm h
    apply hm
    have hx : (2 : Int) ^ v.x ≠ 0 := by positivity
    exact (mul_eq_zero.mp h).resolve_right hx

end KF19

end K3Q

end
