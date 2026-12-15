module

public import Mathlib.Tactic
public import K3Q.Primitives
public import K3Q.Decode
public import Mathlib.Data.Nat.Size

/-!
# The norms (§6.2)

The RMSNorm core, the L2 norm's pre-scaling, and the scale constant. These are
the integer definitions the spec gives; the theorems are the ones that hold for
the arithmetic alone (nonnegativity, the isqrt witness, the exact bounds).

The sum of squares is data (asserted `< 2^100` by the machine); where a theorem
needs it, it is a hypothesis of that theorem.
-/

public section

namespace K3Q

/-- `ε̂ = RNE(2^(20 − 2·g_in) / 10^5)`, the RMSNorm ε at the input's own grid.
The shift is `20 − 2·g_in`, a Nat; `g_in ≤ 10` makes it nonnegative. -/
@[expose] def epsHat (g_in : Int) : Int :=
  divRNE 1 100000 (20 - 2 * g_in).toNat

/-- The RMSNorm scale argument `v = RNE(ss · 2^20 / D) + ε̂`. -/
@[expose] def rmsScaleArg (ss : Int) (D : Nat) (g_in : Int) : Int :=
  rneDiv (ss * (2 : Int) ^ 20) (D : Int) + epsHat g_in

/-- The RMSNorm scale `s = isqrt(v)`. -/
@[expose] def rmsScale (v : Int) : Nat := isqrt v.toNat

/-- `s²` is at most `v` (the isqrt witness, read in Int). -/
theorem rmsScale_sq_le {v : Int} (hv : 0 ≤ v) :
    (rmsScale v : Int) * (rmsScale v : Int) ≤ v := by
  unfold rmsScale
  have h := (isqrt_witness v.toNat).1
  have hv' : ((v.toNat : Nat) : Int) = v := Int.toNat_of_nonneg hv
  calc ((isqrt v.toNat : Nat) : Int) * ((isqrt v.toNat : Nat) : Int)
      = ((isqrt v.toNat * isqrt v.toNat : Nat) : Int) := by push_cast; ring
    _ ≤ (v.toNat : Int) := by exact_mod_cast h
    _ = v := hv'

/-- The L2 pre-scaling: `sh = max(0, bitlen(max|x|) − 46)` and `g₂ = g + sh`.
This is the shift that keeps each value in 64 bits (`l2norm_q015_exact`). -/
@[expose] def l2Shift (maxAbs : Nat) : Nat := max 0 (Nat.size maxAbs - 46)

/-- The L2 ε (spec §6.2, step 3): `RNE(2^(−2·g₂) / 10^6)` when `20 ≤ −2·g₂ ≤ 126`; `2^127 − 1` when
`−2·g₂ ≥ 127` (out of honest reach; there the exact ε̂ passes `2^107` and every output is 0); else 0. -/
@[expose] def l2EpsHat (g2 : Int) : Int :=
  if 20 ≤ -2 * g2 ∧ -2 * g2 ≤ 126 then divRNE 1 1000000 (-2 * g2).toNat
  else if 127 ≤ -2 * g2 then 2 ^ 127 - 1 else 0

/-- The scale constant `inv_sqrt_q15(n) = divRNE(isqrt(n·2^80), n·2^40, 15)`. -/
@[expose] def invSqrtQ15 (n : Nat) : Int :=
  divRNE (isqrt (n * 2 ^ 80) : Int) ((n : Int) * 2 ^ 40) 15

/-- The RMSNorm ε is nonnegative. -/
theorem epsHat_nonneg (g_in : Int) : 0 ≤ epsHat g_in := by
  unfold epsHat divRNE
  exact rneDiv_nonneg (by positivity) (by norm_num)

/-! ## The RMSNorm bounds (spec §11)

The norm-input rule (§6.2 step 1) keeps every norm's grid at `g_in ≥ −28`, so `ε̂` is at most its value at the
floor; the scale argument then fits 121 bits for any sum of squares the machine admits (`< 2^100`, asserted), and 60
bits for a norm that reads an AF1 vector at its exponent (`|x̂| ≤ 2^14`), the `isqrt` contract's limit. NOT for the
DSA indexer's key LayerNorm (its centered input reaches `2 · n · 2^14`) nor a fixed-grid
input: those are §11's own exceptions, and no theorem here covers them. -/

/-- `RNE(n / d) · d` is at most `n + d/2` (the nearest-rounding half of `rneDiv_spec`, doubled to stay in Int). -/
theorem rneDiv_mul_le (n : Int) {d : Int} (hd : 0 < d) : 2 * (rneDiv n d * d) ≤ 2 * n + d := by
  have := (rneDiv_spec n hd).1
  linarith

/-- At every input grid the norm-input rule admits (`g_in ≥ −28`), `ε̂ ≤ 755578637259143234`, its value at the floor
(`RNE(2^76 / 10^5)`, below `2^59.4`: spec §11). -/
theorem epsHat_le_floor {g_in : Int} (hg : -28 ≤ g_in) : epsHat g_in ≤ 755578637259143234 := by
  unfold epsHat divRNE
  set k := (20 - 2 * g_in).toNat with hk
  have hk76 : k ≤ 76 := by omega
  have hpow : (2 : Int) ^ k ≤ 2 ^ 76 := pow_le_pow_right₀ (by norm_num) hk76
  have h := rneDiv_mul_le (1 * (2 : Int) ^ k) (d := 100000) (by norm_num)
  have h76 : (2 : Int) ^ 76 = 75557863725914323419136 := by norm_num
  omega

/-- `ε̂ < 2^60` at every admitted grid. -/
theorem epsHat_lt_two_pow_60 {g_in : Int} (hg : -28 ≤ g_in) : epsHat g_in < 2 ^ 60 := by
  have := epsHat_le_floor hg
  have h60 : (2 : Int) ^ 60 = 1152921504606846976 := by norm_num
  omega

/-- The RMSNorm scale argument fits 121 bits (spec §11): `Σx̂² < 2^100` (asserted by the machine), `D ≥ 1` and the
norm-input rule's floor give `v = RNE(ss · 2^20 / D) + ε̂ < 2^121`, so a 128-bit `isqrt` takes it. -/
theorem rmsScaleArg_lt_two_pow_121 {ss : Int} {D : Nat} {g_in : Int} (hss0 : 0 ≤ ss) (hss : ss < 2 ^ 100)
    (hD : 1 ≤ D) (hg : -28 ≤ g_in) : rmsScaleArg ss D g_in < 2 ^ 121 := by
  unfold rmsScaleArg
  have hDpos : (0 : Int) < (D : Int) := by exact_mod_cast hD
  have hq : rneDiv (ss * 2 ^ 20) (D : Int) ≤ ss * 2 ^ 20 := by
    apply rneDiv_le_of_le hDpos
    have : (1 : Int) ≤ (D : Int) := by exact_mod_cast hD
    nlinarith
  have he := epsHat_lt_two_pow_60 hg
  have h1 : ss * 2 ^ 20 < 2 ^ 120 := by
    have : (2 : Int) ^ 120 = 2 ^ 100 * 2 ^ 20 := by norm_num
    nlinarith
  have h2 : (2 : Int) ^ 120 + 2 ^ 60 < 2 ^ 121 := by norm_num
  linarith

/-- A vector of values each at most `c` in magnitude has `Σ x² ≤ length · c²`. -/
theorem sum_sq_le_length_mul_sq (c : Int) : ∀ (xs : List Int), (∀ x ∈ xs, |x| ≤ c) →
    (xs.map (fun x => x * x)).sum ≤ xs.length * (c * c)
  | [], _ => by simp
  | x :: xs, h => by
      have hx : |x| ≤ c := h x (by simp)
      have ih := sum_sq_le_length_mul_sq c xs (fun y hy => h y (by simp [hy]))
      have hxx : x * x ≤ c * c := by
        have h0 : (0 : Int) ≤ |x| := abs_nonneg x
        have : x * x = |x| * |x| := by rw [← abs_mul, abs_mul_self]
        rw [this]
        nlinarith
      simp only [List.map_cons, List.sum_cons, List.length_cons]
      push_cast
      linarith

/-- **A norm that reads an AF1 vector at its exponent** (`|x̂| ≤ 2^14`, the three AF1-input norms of §6.2 step 1)
has its scale argument below `2^60` (spec §11: `< 2^59.42`), the 60-bit `isqrt` contract. -/
theorem rmsScaleArg_af1_lt_two_pow_60 {xs : List Int} {g_in : Int} (hx : ∀ x ∈ xs, |x| ≤ 2 ^ 14)
    (hD : 1 ≤ xs.length) (hg : -28 ≤ g_in) :
    rmsScaleArg (xs.map (fun x => x * x)).sum xs.length g_in < 2 ^ 60 := by
  unfold rmsScaleArg
  have hss := sum_sq_le_length_mul_sq (2 ^ 14) xs hx
  have h28 : ((2 : Int) ^ 14 * 2 ^ 14) = 2 ^ 28 := by norm_num
  rw [h28] at hss
  have hDpos : (0 : Int) < (xs.length : Int) := by exact_mod_cast hD
  have hq : rneDiv ((xs.map (fun x => x * x)).sum * 2 ^ 20) (xs.length : Int) ≤ 2 ^ 48 := by
    apply rneDiv_le_of_le hDpos
    have : (2 : Int) ^ 48 = 2 ^ 28 * 2 ^ 20 := by norm_num
    nlinarith
  have he := epsHat_le_floor hg
  have h60 : (2 : Int) ^ 60 = 1152921504606846976 := by norm_num
  have h48 : (2 : Int) ^ 48 = 281474976710656 := by norm_num
  omega

end K3Q

end
