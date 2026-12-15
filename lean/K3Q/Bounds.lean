module

public import Mathlib.Tactic
public import K3Q.Attn
public import K3Q.Forward

/-!
# The ops' range laws (§11)

The bounds the ops' formats rest on:

* the softmax aggregate is a convex combination: if every row value is in
  `[lo, hi]` and every numerator is nonnegative, the aggregate is in `[lo, hi]`;
* a `sat_32` store is in int32, and a `sat_16` store is in int16;
* the KDA state update and the fixed-grid stores therefore stay in their
  formats.
-/

public section

namespace K3Q

/-- The weighted sum of a nonnegative weight vector with rows in `[lo, hi]` is
in `[lo·Σ, hi·Σ]`. -/
theorem dot_nonneg_le : ∀ {num v : List Int} {lo hi : Int},
    num.length = v.length → (∀ x ∈ num, 0 ≤ x) →
    (∀ x ∈ v, lo ≤ x ∧ x ≤ hi) →
    lo * sum num ≤ dot num v ∧ dot num v ≤ hi * sum num
  | [], [], lo, hi, _, _, _ => by simp [dot, sum]
  | [], _ :: _, _, _, hlen, _, _ => by simp at hlen
  | _ :: _, [], _, _, hlen, _, _ => by simp at hlen
  | n :: ns, x :: xs, lo, hi, hlen, hn, hv => by
      have hlen' : ns.length = xs.length := by simpa using hlen
      have hn' : ∀ y ∈ ns, 0 ≤ y := by intro y hy; exact hn y (by simp [hy])
      have hv' : ∀ y ∈ xs, lo ≤ y ∧ y ≤ hi := by intro y hy; exact hv y (by simp [hy])
      have ih := dot_nonneg_le hlen' hn' hv'
      have hn0 : 0 ≤ n := hn n (by simp)
      have hx := hv x (by simp)
      constructor
      · have h1 : lo * n ≤ n * x := by
          rw [mul_comm lo n]; exact mul_le_mul_of_nonneg_left hx.1 hn0
        have h2 : lo * sum ns ≤ dot ns xs := ih.1
        calc lo * sum (n :: ns) = lo * n + lo * sum ns := by rw [sum_cons]; ring
          _ ≤ n * x + dot ns xs := add_le_add h1 h2
          _ = dot (n :: ns) (x :: xs) := by rw [dot]
      · have h1 : n * x ≤ n * hi := mul_le_mul_of_nonneg_left hx.2 hn0
        have h2 : dot ns xs ≤ hi * sum ns := ih.2
        calc dot (n :: ns) (x :: xs) = n * x + dot ns xs := by rw [dot]
          _ ≤ n * hi + hi * sum ns := add_le_add h1 h2
          _ = hi * sum (n :: ns) := by rw [sum_cons]; ring

/-- The softmax aggregate is a convex combination: it lies between the rows'
least and greatest values. -/
theorem softmaxAgg_mem {num v : List Int} {lo hi S : Int}
    (hS : S = sum num) (hpos : 0 < S) (hlen : num.length = v.length)
    (hnum : ∀ x ∈ num, 0 ≤ x) (hv : ∀ x ∈ v, lo ≤ x ∧ x ≤ hi) :
    lo ≤ softmaxAgg num v S ∧ softmaxAgg num v S ≤ hi := by
  have hb := dot_nonneg_le hlen hnum hv
  rw [hS] at hpos ⊢
  unfold softmaxAgg divRNE
  simp only [pow_zero, mul_one]
  have hs := rneDiv_spec (dot num v) hpos
  constructor
  · have hfac : sum num * (2 * rneDiv (dot num v) (sum num) - 2 * lo + 1) ≥ 0 := by
      nlinarith [hb.1, hs.2.1]
    have hz : sum num * 0 ≤ sum num * (2 * rneDiv (dot num v) (sum num) - 2 * lo + 1) := by
      nlinarith [hfac]
    have := Int.le_of_mul_le_mul_left hz hpos
    omega
  · have hfac : sum num * (2 * hi - 2 * rneDiv (dot num v) (sum num) + 1) ≥ 0 := by
      nlinarith [hb.2, hs.1]
    have hz : sum num * 0 ≤ sum num * (2 * hi - 2 * rneDiv (dot num v) (sum num) + 1) := by
      nlinarith [hfac]
    have := Int.le_of_mul_le_mul_left hz hpos
    omega

/-- A `sat_32` store is in int32. -/
theorem satW32_mem (x : Int) : -2 ^ 31 ≤ satW 32 x ∧ satW 32 x ≤ 2 ^ 31 - 1 := by
  constructor
  · simpa using satW_lower 32 x
  · simpa using satW_upper 32 x

/-- The KDA state update stays in int32. -/
theorem kdaUpdateEntry_mem (S k δ : Int) :
    -2 ^ 31 ≤ kdaUpdateEntry S k δ ∧ kdaUpdateEntry S k δ ≤ 2 ^ 31 - 1 := by
  unfold kdaUpdateEntry
  exact satW32_mem _

/-- A fixed-grid int16 store is in int16. -/
theorem toFixedI16_mem (v : Int) (gf gto : Int) :
    -2 ^ 15 ≤ toFixedI16 v gf gto ∧ toFixedI16 v gf gto ≤ 2 ^ 15 - 1 := by
  unfold toFixedI16
  constructor
  · simpa using satW_lower 16 (regrid v gf gto)
  · simpa using satW_upper 16 (regrid v gf gto)

/-! ## The MoE selection -/

/-- The selected experts: the first `k` of the ranked order (the spec's
"first `num_experts_per_token` in the order"). -/
@[expose] def moeSelect (k : Nat) (ranked : List Nat) : List Nat := ranked.take k

/-- The selection has `min k |ranked|` experts. -/
theorem moeSelect_length (k : Nat) (ranked : List Nat) :
    (moeSelect k ranked).length = min k ranked.length := by
  unfold moeSelect
  rw [List.length_take]

/-- Every selected expert is one of the ranked experts (no phantom selection). -/
theorem moeSelect_subset (k : Nat) (ranked : List Nat) :
    ∀ x ∈ moeSelect k ranked, x ∈ ranked := by
  intro x hx
  exact List.mem_of_mem_take hx

/-! ## The residual's sum of squares, and two load rules (spec §11) -/

/-- **The residual's sum of squares** (spec §11): every value the machine writes to the residual stream is a 32-bit
saturated one, so over K3.1's width (7,168) `Σ x̂² < 2^75`. -/
theorem residual_sum_sq_lt_two_pow_75 {xs : List Int} (hlen : xs.length ≤ 7168)
    (hx : ∀ x ∈ xs, -2 ^ 31 ≤ x ∧ x ≤ 2 ^ 31 - 1) : (xs.map (fun x => x * x)).sum < 2 ^ 75 := by
  have habs : ∀ x ∈ xs, |x| ≤ 2 ^ 31 := by
    intro x hm
    obtain ⟨h1, h2⟩ := hx x hm
    rw [abs_le]; constructor <;> linarith
  have h := sum_sq_le_length_mul_sq (2 ^ 31) xs habs
  have hl : (xs.length : Int) ≤ 7168 := by exact_mod_cast hlen
  have hc : ((2 : Int) ^ 31 * 2 ^ 31) = 4611686018427387904 := by norm_num
  have h75 : (2 : Int) ^ 75 = 37778931862957161709568 := by norm_num
  rw [hc] at h
  nlinarith

/-- **The KDA decay input's load rule** (spec §11, `kda_z9`): the `f_b` row's dot (`|d| < 2^(37 + bitlen(cols))`, on
grid `e_r + b_x` with the AF1 base `b_x ∈ [−47, 17]`) and `dt_bias` (`|dt| < 2^15`, on grid `e_dt`) meet at the finer of
their grids by an exact left shift. The checkpoint rule `e_r + 17 − e_dt ≤ 127 − (37 + bitlen(cols))` and
`e_dt − (e_r − 47) ≤ 111` makes whichever is shifted fit 127 bits. Here `L = 37 + bitlen(cols)`. -/
theorem kdaDecayInput_shift_fits {d dt : Int} {er edt bx L : Int} (hL : 0 ≤ L)
    (hd : |d| < 2 ^ L.toNat) (hdt : |dt| < 2 ^ 15) (hbx : -47 ≤ bx ∧ bx ≤ 17)
    (hr1 : er + 17 - edt ≤ 127 - L) (hr2 : edt - (er - 47) ≤ 111) :
    (edt ≤ er + bx → |d * 2 ^ (er + bx - edt).toNat| < 2 ^ 127) ∧
    (er + bx < edt → |dt * 2 ^ (edt - (er + bx)).toNat| < 2 ^ 127) := by
  constructor
  · intro hle
    have hsh : (er + bx - edt).toNat + L.toNat ≤ 127 := by omega
    rw [abs_mul, abs_of_pos (by positivity : (0 : Int) < 2 ^ (er + bx - edt).toNat)]
    calc |d| * 2 ^ (er + bx - edt).toNat < 2 ^ L.toNat * 2 ^ (er + bx - edt).toNat :=
          mul_lt_mul_of_pos_right hd (by positivity)
      _ = 2 ^ (L.toNat + (er + bx - edt).toNat) := by rw [pow_add]
      _ ≤ 2 ^ 127 := pow_le_pow_right₀ (by norm_num) (by omega)
  · intro hlt
    have hsh : (edt - (er + bx)).toNat ≤ 111 := by omega
    rw [abs_mul, abs_of_pos (by positivity : (0 : Int) < 2 ^ (edt - (er + bx)).toNat)]
    calc |dt| * 2 ^ (edt - (er + bx)).toNat < 2 ^ 15 * 2 ^ (edt - (er + bx)).toNat :=
          mul_lt_mul_of_pos_right hdt (by positivity)
      _ = 2 ^ (15 + (edt - (er + bx)).toNat) := by rw [pow_add]
      _ ≤ 2 ^ 127 := pow_le_pow_right₀ (by norm_num) (by omega)

/-- **The KDA q and k convolution taps' load rule** (spec §11, `check_conv_tap_exponents`): with every window base and
the current AF1 base in `[−47, 17]`, a tap exponent `e_w ∈ [−58, −2]` keeps the L2 input grid `e_min + e_w − 15` in
the L2 guard's `[−120, 0]`. -/
theorem convTap_grid_in_guard {emin ew : Int} (hb : -47 ≤ emin ∧ emin ≤ 17) (hw : -58 ≤ ew ∧ ew ≤ -2) :
    -120 ≤ emin + ew - 15 ∧ emin + ew - 15 ≤ 0 := by
  omega

/-- The tap rule is the WIDEST that keeps every base inside the guard: one binade past either end reaches a base whose
grid leaves `[−120, 0]`. -/
theorem convTap_rule_tight :
    (-47 : Int) + (-59) - 15 < -120 ∧ (0 : Int) < 17 + (-1) - 15 := by
  norm_num

end K3Q

end
