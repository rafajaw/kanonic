module

public import Mathlib.Tactic
public import K3Q.Primitives
public import K3Q.KF19

/-!
# The KF19 encoder (§2.5)

Encoding an exact value onto base `b`: for `x = 0 … 7` in order, round the exact
value to grid `b + x` and take the FIRST `x` whose result fits 15 magnitude
bits; the result is `round · 2^x`. If none fits, the value saturates to the
rail. Each candidate rounds the exact value, never a previous rounding.

`encodeFrom` is that search, and `encodeFrom_spec` proves it: the returned
exponent is in range, the mantissa is the candidate at that exponent and fits,
and every earlier exponent failed (the first-fit property).

The remaining half of canonicality — `x > 0` implies `|m| ≥ 2^14` — reduces to
the doubling relation between adjacent candidates; it is stated here with that
relation as an explicit hypothesis, and the relation itself is the next
primitive lemma.
-/

public section

namespace K3Q

/-- The search: try exponents `x, x+1, …` for `n` more tries. -/
@[expose] def encodeFrom (v g b : Int) (x : Nat) : Nat → Option (Int × Nat)
  | 0 => none
  | n + 1 =>
      if |regrid v g (b + (x : Int))| < 2 ^ 15 then
        some (regrid v g (b + (x : Int)), x)
      else encodeFrom v g b (x + 1) n

/-- The encoder onto base `b` from `x = 0` to `7`. -/
@[expose] def encodeKF19 (v g b : Int) : Option (Int × Nat) := encodeFrom v g b 0 8

/-- The search's specification: the exponent is in range, the mantissa is that
exponent's candidate and fits, and every earlier exponent failed. -/
theorem encodeFrom_spec {v g b : Int} {x n : Nat} {m : Int} {k : Nat}
    (h : encodeFrom v g b x n = some (m, k)) :
    x ≤ k ∧ k < x + n ∧ m = regrid v g (b + (k : Int)) ∧ |m| < 2 ^ 15 ∧
    ∀ j : Nat, x ≤ j → j < k → ¬ |regrid v g (b + (j : Int))| < 2 ^ 15 := by
  induction n generalizing x with
  | zero => simp [encodeFrom] at h
  | succ n ih =>
      unfold encodeFrom at h
      split at h
      · rename_i hfit
        simp only [Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨hm, hk⟩ := h
        subst hm; subst hk
        refine ⟨le_refl _, by omega, rfl, hfit, ?_⟩
        intro j _ hj
        omega
      · rename_i hfit
        have ih' := ih (x := x + 1) h
        refine ⟨by omega, by omega, ih'.2.2.1, ih'.2.2.2.1, ?_⟩
        intro j hjx hjk
        by_cases hje : j = x
        · subst hje; exact hfit
        · exact ih'.2.2.2.2 j (by omega) hjk

/-- The encoder's specification at the base case: `x ≤ 7`, the mantissa fits,
and every earlier exponent failed. -/
theorem encodeKF19_spec {v g b : Int} {m : Int} {k : Nat}
    (h : encodeKF19 v g b = some (m, k)) :
    k ≤ 7 ∧ m = regrid v g (b + (k : Int)) ∧ |m| < 2 ^ 15 ∧
    ∀ j : Nat, j < k → ¬ |regrid v g (b + (j : Int))| < 2 ^ 15 := by
  have hs := encodeFrom_spec (x := 0) (n := 8) h
  obtain ⟨_, hlt, hm, hfit, hprev⟩ := hs
  exact ⟨by omega, hm, hfit, fun j hj => hprev j (by omega) hj⟩

/-- The canonical lower bound, given the doubling relation between adjacent
candidates: if a positive exponent was chosen, the mantissa is at least
`2^14`. -/
theorem encodeFrom_canonical {v g b : Int} {x n : Nat} {m : Int} {k : Nat}
    (h : encodeFrom v g b x n = some (m, k)) (hk : x < k)
    (hdouble : |regrid v g (b + ((k - 1 : Nat) : Int))| ≤ 2 * |m| + 1) :
    2 ^ 14 ≤ |m| := by
  have hs := encodeFrom_spec h
  have hprev := hs.2.2.2.2 (k - 1) (by omega) (by omega)
  -- the previous candidate did not fit, and is at most `2|m| + 1`
  have hge : 2 ^ 15 ≤ |regrid v g (b + ((k - 1 : Nat) : Int))| := by omega
  omega

/-! ## The quotient encoder (`kf19_encode_div`)

The exact value `n·2^k / d` on the base grid (`d > 0`), encoded by the same first-fit
search: the candidate at `x` is `RNE(n·2^k / (d·2^x))`, written as the machine writes
it (`kk = k − x`; `divRNE(n, d, kk)` when `kk ≥ 0`, else `divRNE(n, d·2^−kk, 0)`). -/

/-- The candidate at exponent `x`. -/
@[expose] def divCand (n d k : Int) (x : Nat) : Int :=
  if (x : Int) ≤ k then rneDiv (n * 2 ^ (k - x).toNat) d else rneDiv n (d * 2 ^ ((x : Int) - k).toNat)

/-- The search over `x, x+1, …`. -/
@[expose] def encodeDivFrom (n d k : Int) (x : Nat) : Nat → Option (Int × Nat)
  | 0 => none
  | m + 1 =>
      if |divCand n d k x| < 2 ^ 15 then some (divCand n d k x, x)
      else encodeDivFrom n d k (x + 1) m

/-- `kf19_encode_div`: the quotient encoder from `x = 0` to `7` (`none` is the rail). -/
@[expose] def encodeKF19Div (n d k : Int) : Option (Int × Nat) := encodeDivFrom n d k 0 8

/-- The search's specification, as `encodeFrom_spec`: in range, the candidate there, it
fits, and every earlier exponent failed. -/
theorem encodeDivFrom_spec {n d k : Int} {x c : Nat} {m : Int} {j : Nat}
    (h : encodeDivFrom n d k x c = some (m, j)) :
    x ≤ j ∧ j < x + c ∧ m = divCand n d k j ∧ |m| < 2 ^ 15 ∧
    ∀ i : Nat, x ≤ i → i < j → ¬ |divCand n d k i| < 2 ^ 15 := by
  induction c generalizing x with
  | zero => simp [encodeDivFrom] at h
  | succ c ih =>
      unfold encodeDivFrom at h
      split at h
      · rename_i hfit
        simp only [Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨hm, hj⟩ := h
        subst hm; subst hj
        refine ⟨le_refl _, by omega, rfl, hfit, ?_⟩
        intro i _ hi
        omega
      · rename_i hfit
        have ih' := ih (x := x + 1) h
        refine ⟨by omega, by omega, ih'.2.2.1, ih'.2.2.2.1, ?_⟩
        intro i hxi hij
        rcases Nat.eq_or_lt_of_le hxi with rfl | hlt
        · exact hfit
        · exact ih'.2.2.2.2 i (by omega) hij

/-- **With `d = 1` the quotient candidate IS the `I` encoder's**: `RNE(v·2^(g−b)/2^x)`
is `regrid v g (b + x)`. -/
theorem divCand_one (v g b : Int) (x : Nat) : divCand v 1 (g - b) x = regrid v g (b + x) := by
  unfold divCand regrid
  by_cases h : (x : Int) ≤ g - b
  · rw [ite_eq_left h, ite_eq_left (show g ≥ b + (x : Int) by omega), rneDiv_one]
    congr 2
    omega
  · rw [ite_eq_right h, ite_eq_right (show ¬ g ≥ b + (x : Int) by omega), one_mul]
    unfold rshr
    congr 3
    omega

theorem encodeDivFrom_one (v g b : Int) : ∀ (c x : Nat),
    encodeDivFrom v 1 (g - b) x c = encodeFrom v g b x c
  | 0, x => by simp [encodeDivFrom, encodeFrom]
  | c + 1, x => by
    simp only [encodeDivFrom, encodeFrom, divCand_one, encodeDivFrom_one v g b c (x + 1)]

/-- **The two encoders agree**: the quotient encoder at `d = 1` is the `I` encoder. -/
theorem encodeKF19Div_one (v g b : Int) : encodeKF19Div v 1 (g - b) = encodeKF19 v g b :=
  encodeDivFrom_one v g b 8 0


/-! ## The stored value, the rail included (§2.5) -/

/-- The KF19 rail `(2^15 − 1) · 2^7`: the wide value a store no exponent fits saturates to (§2.5). -/
@[expose] def kf19Rail : Int := (2 ^ 15 - 1) * 2 ^ 7

theorem kf19Rail_eq : kf19Rail = 4194176 := by unfold kf19Rail; norm_num

/-- **The value a KF19 store holds** (§2.5): the encoding's wide value `m · 2^x`, or, where no exponent fits
(`encodeKF19`'s `none`), the rail with the value's sign. (`encodeKF19` alone says only that none fits.) -/
@[expose] def storeKF19 (v g b : Int) : Int :=
  match encodeKF19 v g b with
  | some (m, x) => m * 2 ^ x
  | none => if 0 < v then kf19Rail else -kf19Rail

theorem storeKF19_rail {v g b : Int} (h : encodeKF19 v g b = none) :
    storeKF19 v g b = if 0 < v then kf19Rail else -kf19Rail := by
  unfold storeKF19; rw [h]

/-- The search through the saturating regrid, as the machine's `kf19_encode_i128` makes it (spec §11: the KF19 store is
one of `regrid_i128_sat`'s call sites). -/
@[expose] def encodeSatFrom (v g b : Int) (x : Nat) : Nat → Option (Int × Nat)
  | 0 => none
  | n + 1 =>
      if |regridSat v g (b + (x : Int))| < 2 ^ 15 then
        some (regridSat v g (b + (x : Int)), x)
      else encodeSatFrom v g b (x + 1) n

/-- The saturating search is the spec's search: a candidate past 127 bits fails the fit either way. -/
theorem encodeSatFrom_eq (v g b : Int) (x n : Nat) : encodeSatFrom v g b x n = encodeFrom v g b x n := by
  induction n generalizing x with
  | zero => rfl
  | succ n ih =>
      simp only [encodeSatFrom, encodeFrom, ih]
      by_cases h : |regrid v g (b + (x : Int))| ≤ 2 ^ 127 - 1
      · rw [regridSat_of_fits h]
      · have hs : ¬ |regridSat v g (b + (x : Int))| < 2 ^ 15 := by
          rw [abs_regridSat_of_not_fits h]; norm_num
        have hr : ¬ |regrid v g (b + (x : Int))| < 2 ^ 15 := by
          intro hlt; apply h; linarith
        rw [ite_eq_right hs, ite_eq_right hr]

/-- The KF19 store through the saturating regrid. -/
@[expose] def storeKF19Sat (v g b : Int) : Int :=
  match encodeSatFrom v g b 0 8 with
  | some (m, x) => m * 2 ^ x
  | none => if 0 < v then kf19Rail else -kf19Rail

/-- **The KF19 store through `regridSat` is the spec's KF19 store**, the rail included, for every input. -/
theorem storeKF19Sat_eq (v g b : Int) : storeKF19Sat v g b = storeKF19 v g b := by
  unfold storeKF19Sat storeKF19 encodeKF19
  rw [encodeSatFrom_eq]

/-- The quotient store `kf19_encode_div` (§2.5), the rail included, as `storeKF19`. -/
@[expose] def storeKF19Div (n d k : Int) : Int :=
  match encodeKF19Div n d k with
  | some (m, x) => m * 2 ^ x
  | none => if 0 < n then kf19Rail else -kf19Rail

/-- **Every stored KF19 value is below `2^22` at its base** (spec §2.5, §11), the rail included: an encoding's
`m · 2^x` has `|m| < 2^15` and `x ≤ 7`; the rail is `(2^15 − 1) · 2^7`. An AF1 value is this store onto the vector's
base, so every AF1 value is below `2^22` at its base whether or not the exponent clamp binds. -/
theorem abs_storeKF19_lt (v g b : Int) : |storeKF19 v g b| < 2 ^ 22 := by
  unfold storeKF19
  split
  · rename_i m x h
    obtain ⟨hx, _, hm, _⟩ := encodeKF19_spec h
    rw [abs_mul, abs_of_pos (by positivity : (0 : Int) < 2 ^ x)]
    have hp : (2 : Int) ^ x ≤ 2 ^ 7 := pow_le_pow_right₀ (by norm_num) hx
    have h0 : (0 : Int) ≤ |m| := abs_nonneg m
    calc |m| * 2 ^ x ≤ |m| * 2 ^ 7 := mul_le_mul_of_nonneg_left hp h0
      _ < 2 ^ 15 * 2 ^ 7 := by nlinarith
      _ = 2 ^ 22 := by norm_num
  · have hr := kf19Rail_eq
    split <;> simp [hr]

/-- The quotient store's value is below `2^22` as well (`kf19_encode_div`, the rail included). -/
theorem abs_storeKF19Div_lt (n d k : Int) : |storeKF19Div n d k| < 2 ^ 22 := by
  unfold storeKF19Div
  split
  · rename_i m x h
    obtain ⟨_, hxlt, _, hm, _⟩ := encodeDivFrom_spec h
    have hx : x ≤ 7 := by omega
    rw [abs_mul, abs_of_pos (by positivity : (0 : Int) < 2 ^ x)]
    have hp : (2 : Int) ^ x ≤ 2 ^ 7 := pow_le_pow_right₀ (by norm_num) hx
    have h0 : (0 : Int) ≤ |m| := abs_nonneg m
    calc |m| * 2 ^ x ≤ |m| * 2 ^ 7 := mul_le_mul_of_nonneg_left hp h0
      _ < 2 ^ 15 * 2 ^ 7 := by nlinarith
      _ = 2 ^ 22 := by norm_num
  · have hr := kf19Rail_eq
    split <;> simp [hr]

end K3Q

end
