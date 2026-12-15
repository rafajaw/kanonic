module

public import Mathlib.Tactic

public section

/-!
# K3-Q: the integer primitives (§2 of the spec)

Every definition here is the spec's own, and every theorem is one of its laws.
The names are the spec's names (`rshr`, `regrid`, `sat_w`, `divRNE`, `isqrt`,
`mulh`). The rounding is round-to-nearest, ties-to-even, on integers.

The characterization proved for `rneDiv` is the spec's: the result is the
nearest integer to `n / d`, and at an exact half it is the even one. All the
other primitives are defined in terms of it, so their laws are corollaries.
-/

namespace K3Q

/-! ## Round to nearest, ties to even -/

/-- `rneDiv n d` is `RNE(n / d)` for `d > 0`: round to the nearest integer,
ties to even. It is the spec's only rounding mode.

The floor quotient `q = n / d` and the canonical remainder `r = n % d`
(`0 ≤ r < d`) split `n = q·d + r`; the decision compares `2r` against `d`.
At an exact half (`2r = d`) the even of `q` and `q+1` is taken. -/
@[expose] def rneDiv (n d : Int) : Int :=
  if 2 * (n % d) < d then n / d
  else if 2 * (n % d) > d then n / d + 1
  else if (n / d) % 2 = 0 then n / d else n / d + 1

/-- The complete characterization of `rneDiv`: it is nearest, and at an exact
half it is even. `error = n − r·d`. -/
theorem rneDiv_spec (n : Int) {d : Int} (hd : 0 < d) :
    -d ≤ 2 * (n - rneDiv n d * d) ∧
    2 * (n - rneDiv n d * d) ≤ d ∧
    ((2 * (n - rneDiv n d * d) = d ∨ 2 * (n - rneDiv n d * d) = -d) →
      rneDiv n d % 2 = 0) := by
  unfold rneDiv
  set q := n / d with hq
  set r := n % d with hr
  have hr0 : 0 ≤ r := Int.emod_nonneg n (by omega)
  have hrd : r < d := Int.emod_lt_of_pos n hd
  have hx : r + d * q = n := Int.emod_add_mul_ediv n d
  split
  · rename_i h1
    have hn : n - q * d = r := by rw [← hx]; ring
    rw [hn]
    omega
  · split
    · rename_i h1 h2
      have hn : n - (q + 1) * d = r - d := by rw [← hx]; ring
      rw [hn]
      omega
    · rename_i h1 h2
      have htie : 2 * r = d := by omega
      split
      · rename_i h3
        have hn : n - q * d = r := by rw [← hx]; ring
        rw [hn]
        omega
      · rename_i h3
        have hn : n - (q + 1) * d = r - d := by rw [← hx]; ring
        rw [hn]
        have hqodd : q % 2 = 1 := by
          have := Int.emod_two_eq q
          omega
        omega

theorem rneDiv_one (n : Int) : rneDiv n 1 = n := by
  unfold rneDiv
  have hq : n / 1 = n := by simp
  have hr : n % 1 = 0 := by simp
  rw [hq, hr]
  simp

/-- An upper bound on `rneDiv` from one on the quotient: `n ≤ z·d` gives `RNE(n/d) ≤ z` (moved here from `TopP`, where
it was first used; the norms' bounds use it too). -/
theorem rneDiv_le_of_le {n d z : Int} (hd : 0 < d) (h : n ≤ z * d) : rneDiv n d ≤ z := by
  obtain ⟨hl, _, _⟩ := rneDiv_spec n hd
  by_contra hc
  rw [not_le] at hc
  have : (z + 1) * d ≤ rneDiv n d * d := Int.mul_le_mul_of_nonneg_right (by omega) hd.le
  nlinarith

theorem rneDiv_nonneg {n d : Int} (hn : 0 ≤ n) (hd : 0 < d) : 0 ≤ rneDiv n d := by
  unfold rneDiv
  set q := n / d
  have hq : 0 ≤ q := Int.ediv_nonneg hn (le_of_lt hd)
  split <;> omega

theorem rneDiv_mul_cancel (c : Int) {d : Int} (hd : 0 < d) : rneDiv (c * d) d = c := by
  unfold rneDiv
  have hq : c * d / d = c := Int.mul_ediv_cancel c (ne_of_gt hd)
  have hr : c * d % d = 0 := Int.mul_emod_left c d
  rw [hq, hr]
  simp [hd]

/-- `rshr x s = RNE(x / 2^s)`, the spec's right shift with round-half-even. -/
@[expose] def rshr (x : Int) (s : Nat) : Int := rneDiv x ((2 : Int) ^ s)

@[simp] theorem rshr_zero (x : Int) : rshr x 0 = x := by
  unfold rshr
  simpa using rneDiv_one x

/-- An exact multiple of the quantum survives the shift unchanged. -/
theorem rshr_mul_pow (x : Int) (s : Nat) : rshr (x * (2 : Int) ^ s) s = x := by
  unfold rshr rneDiv
  have hd : (2 : Int) ^ s ≠ 0 := by positivity
  have hq : x * 2 ^ s / 2 ^ s = x := Int.mul_ediv_cancel x hd
  have hr : x * 2 ^ s % 2 ^ s = 0 := Int.mul_emod_left x _
  rw [hq, hr]
  have hpos : (0 : Int) < 2 ^ s := by positivity
  simp [hpos]

/-! ## Grid moves -/

/-- `regrid x gf gt` moves an exact value from grid `gf` to grid `gt`:
an exact left shift when `gf ≥ gt`, else one `rshr`. -/
@[expose] def regrid (x : Int) (gf gt : Int) : Int :=
  if gf ≥ gt then x * (2 : Int) ^ (gf - gt).toNat
  else rshr x (gt - gf).toNat

@[simp] theorem regrid_self (x : Int) (t : Int) : regrid x t t = x := by
  unfold regrid
  rw [ite_eq_left (le_refl t)]
  simp

theorem regrid_of_ge {x gf gt : Int} (h : gf ≥ gt) :
    regrid x gf gt = x * (2 : Int) ^ (gf - gt).toNat := by
  unfold regrid; rw [ite_eq_left h]

theorem regrid_of_lt {x gf gt : Int} (h : ¬ gf ≥ gt) :
    regrid x gf gt = rshr x (gt - gf).toNat := by
  unfold regrid; rw [ite_eq_right h]

/-! ## Saturation -/

/-- `satW w x` clamps to `[−2^(w−1), 2^(w−1) − 1]`, the range of a `w`-bit
two's-complement integer. -/
@[expose] def satW (w : Nat) (x : Int) : Int :=
  max (-((2 : Int) ^ (w - 1))) (min ((2 : Int) ^ (w - 1) - 1) x)

theorem satW_lower (w : Nat) (x : Int) : -((2 : Int) ^ (w - 1)) ≤ satW w x := by
  unfold satW
  exact le_max_left _ _

theorem satW_upper (w : Nat) (x : Int) :
    satW w x ≤ (2 : Int) ^ (w - 1) - 1 := by
  unfold satW
  apply max_le
  · have hp : (1 : Int) ≤ (2 : Int) ^ (w - 1) := by
      have : (0 : Int) < (2 : Int) ^ (w - 1) := by positivity
      omega
    omega
  · exact min_le_left _ _

theorem satW_eq_of_mem {w : Nat} {x : Int}
    (hlo : -((2 : Int) ^ (w - 1)) ≤ x) (hhi : x ≤ (2 : Int) ^ (w - 1) - 1) :
    satW w x = x := by
  unfold satW
  rw [min_eq_right hhi, max_eq_right hlo]

theorem satW_idem (w : Nat) (x : Int) : satW w (satW w x) = satW w x := by
  apply satW_eq_of_mem
  · exact satW_lower w x
  · exact satW_upper w x

/-! ## The saturating regrid (spec §11) -/

/-- `regridSat x gf gt` (spec §11, `regrid_i128_sat`): the regrid of a caller that SATURATES or CLAMPS its result. It is
the exact `regrid` wherever that fits 127 bits (`|y| ≤ 2^127 − 1`), at any shift, and `±(2^127 − 1)` by the sign past
it. The spec fixes only that the caller's rail or clamp results; the sentinel is the machine's (`i128::MAX`). -/
@[expose] def regridSat (x gf gt : Int) : Int :=
  if |regrid x gf gt| ≤ 2 ^ 127 - 1 then regrid x gf gt
  else if 0 < regrid x gf gt then 2 ^ 127 - 1 else -(2 ^ 127 - 1)

/-- Exact where the regridded value fits 127 bits. -/
theorem regridSat_of_fits {x gf gt : Int} (h : |regrid x gf gt| ≤ 2 ^ 127 - 1) :
    regridSat x gf gt = regrid x gf gt := by
  unfold regridSat; rw [ite_eq_left h]

theorem abs_regridSat_of_not_fits {x gf gt : Int} (h : ¬ |regrid x gf gt| ≤ 2 ^ 127 - 1) :
    |regridSat x gf gt| = 2 ^ 127 - 1 := by
  unfold regridSat; rw [ite_eq_right h]
  split <;> norm_num

theorem abs_regridSat_le (x gf gt : Int) : |regridSat x gf gt| ≤ 2 ^ 127 - 1 := by
  by_cases h : |regrid x gf gt| ≤ 2 ^ 127 - 1
  · rw [regridSat_of_fits h]; exact h
  · rw [abs_regridSat_of_not_fits h]

/-- **A saturating store of at most 127 bits gives the same value through `regridSat` as through the exact `regrid`**
(spec §11: "so it gives the rail … its section defines"). Not at 128 bits: there `−2^127` is a value of the store and
the sentinel is `−(2^127 − 1)`. -/
theorem satW_regridSat {w : Nat} (hw : w ≤ 127) (x gf gt : Int) :
    satW w (regridSat x gf gt) = satW w (regrid x gf gt) := by
  have hp : (2 : Int) ^ (w - 1) ≤ 2 ^ 126 := pow_le_pow_right₀ (by norm_num) (by omega)
  have hp0 : (0 : Int) < 2 ^ (w - 1) := by positivity
  unfold regridSat
  split
  · rfl
  · rename_i hfit
    rw [abs_le, not_and_or, not_le, not_le] at hfit
    unfold satW
    split
    · rename_i hy
      have hy' : 2 ^ 127 - 1 < regrid x gf gt := by
        rcases hfit with h | h <;> linarith
      rw [min_eq_left (by linarith), min_eq_left (by linarith)]
    · rename_i hy
      have hy' : regrid x gf gt < -(2 ^ 127 - 1) := by
        rcases hfit with h | h <;> linarith
      rw [min_eq_right (by linarith), min_eq_right (by linarith), max_eq_left (by linarith),
        max_eq_left (by linarith)]

/-! ## Exact division and multiply-high -/

/-- `divRNE n d k = RNE(n · 2^k / d)` for `d > 0`, computed exactly. -/
@[expose] def divRNE (n d : Int) (k : Nat) : Int := rneDiv (n * (2 : Int) ^ k) d

theorem divRNE_spec (n : Int) {d : Int} (hd : 0 < d) (k : Nat) :
    -d ≤ 2 * (n * 2 ^ k - divRNE n d k * d) ∧
    2 * (n * 2 ^ k - divRNE n d k * d) ≤ d := by
  unfold divRNE
  exact ⟨(rneDiv_spec (n * (2 : Int) ^ k) hd).1,
         (rneDiv_spec (n * (2 : Int) ^ k) hd).2.1⟩

/-- `mulh x m s = RNE(x · m / 2^s)`: the exact product, then `rshr`. -/
@[expose] def mulh (x m : Int) (s : Nat) : Int := rshr (x * m) s

/-- `isqrt v = ⌊√v⌋`, with the witness property the spec states. -/
@[expose] def isqrt (v : Nat) : Nat := v.sqrt

theorem isqrt_witness (v : Nat) :
    isqrt v * isqrt v ≤ v ∧ v < (isqrt v).succ * (isqrt v).succ := by
  unfold isqrt
  exact ⟨Nat.sqrt_le v, Nat.lt_succ_sqrt v⟩

/-! ## The spec's own examples (§2) -/

example : rshr (-3) 1 = -2 := by decide
example : rshr (-1) 1 = 0 := by decide
example : rshr 3 1 = 2 := by decide
example : rshr 1 1 = 0 := by decide

/-- The signed-shift `mulh`: `RNE(x·m / 2^s)` for an integer shift `s`; a
negative `s` is the exact left shift (the spec's "a negative shift moves to the
denominator, exactly" / the MLA logit's exact left shift). -/
@[expose] def mulhSigned (x m : Int) (s : Int) : Int :=
  if 0 ≤ s then rshr (x * m) s.toNat else x * m * 2 ^ (-s).toNat

theorem rshr_zero_value (s : Nat) : rshr 0 s = 0 := by
  unfold rshr rneDiv
  have h : (0 : Int) < (2 : Int) ^ s := by positivity
  simp [h]

theorem mulh_zero (x : Int) (s : Nat) : mulh x 0 s = 0 := by
  unfold mulh
  simp [rshr_zero_value]

theorem mulh_zero_left (m : Int) (s : Nat) : mulh 0 m s = 0 := by
  unfold mulh
  simp [rshr_zero_value]

end K3Q

end
