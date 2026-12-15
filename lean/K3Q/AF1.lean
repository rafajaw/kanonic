module

public import Mathlib.Tactic
public import K3Q.Primitives
public import K3Q.Lut
public import K3Q.Decode
public import K3Q.Encoder

/-!
# AF1: a KF19 vector with a floating base (§2.5)

`amax` is the vector's largest magnitude. The exponent is
`e = clamp(⌈log2 amax⌉ + g − 14, −40, 24)`, so `|v / 2^e| ≤ 2^14` whenever the
clamp does not bind; the base is `b = e − 7`, and `|v / 2^b| ≤ 2^21`, which is
why the KF19 exponent `x = 7` always fits.

The law proved here is that bound: `v ≤ 2^clog`, and with the grid removed,
`v ≤ 2^(e − g + 14)` when the clamp does not bind. The clamp at `24` is the
counted saturation site of §10.
-/

public section

namespace K3Q

/-- The unclamped AF1 exponent: `⌈log2 amax⌉ + g − 14`. `Nat.clog` is `⌈log2⌉`. -/
@[expose] def af1RawExp (amax : Nat) (g : Int) : Int := (Nat.clog 2 amax : Int) + g - 14

/-- The AF1 exponent: the all-zero vector is `−40`; otherwise the raw exponent
clamped to `[−40, 24]`. -/
@[expose] def af1Exp (amax : Nat) (g : Int) : Int :=
  if amax = 0 then -40 else clamp (af1RawExp amax g) (-40) 24

/-- The AF1 base: `e − 7`. -/
@[expose] def af1Base (amax : Nat) (g : Int) : Int := af1Exp amax g - 7

/-- The all-zero vector's exponent is `−40` and its base `−47`. -/
theorem af1_zero (g : Int) : af1Exp 0 g = -40 ∧ af1Base 0 g = -47 := by
  have h1 : af1Exp 0 g = -40 := by unfold af1Exp; simp
  refine ⟨h1, ?_⟩
  unfold af1Base
  rw [h1]
  norm_num

theorem af1RawExp_sub (amax : Nat) (g : Int) :
    af1RawExp amax g - g + 14 = (Nat.clog 2 amax : Int) := by
  unfold af1RawExp; ring

/-- `v ≤ 2^⌈log2 amax⌉` for every value of the vector. This is the bound the
AF1 exponent is built from. -/
theorem af1_v_le_pow_clog {v amax : Nat} (hv : v ≤ amax) :
    v ≤ 2 ^ Nat.clog 2 amax :=
  le_trans hv (Nat.le_pow_clog (b := 2) (by norm_num) amax)

/-- When the clamp does not bind, the AF1 value scaled to its exponent is at
most `2^14`: `v ≤ 2^(e − g + 14)`. -/
theorem af1_bound_of_no_clamp {v amax : Nat} (hv : v ≤ amax) (ha : 0 < amax) {g : Int}
    (hlo : -40 ≤ af1RawExp amax g) (hhi : af1RawExp amax g ≤ 24) :
    (v : Int) ≤ (2 : Int) ^ (af1Exp amax g - g + 14).toNat := by
  have hv' : (v : Int) ≤ (2 : Int) ^ Nat.clog 2 amax := by
    exact_mod_cast af1_v_le_pow_clog hv
  have he : af1Exp amax g = af1RawExp amax g := by
    unfold af1Exp
    rw [ite_eq_right (by omega : ¬ amax = 0)]
    exact clamp_eq_of_mem hlo hhi
  rw [he, af1RawExp_sub]
  exact hv'

/-- The same bound at the base `b = e − 7`, where the extra `7` is why the KF19
exponent `x = 7` always fits: `v ≤ 2^(b − g + 21)`. -/
theorem af1_base_bound {v amax : Nat} (hv : v ≤ amax) (ha : 0 < amax) {g : Int}
    (hlo : -40 ≤ af1RawExp amax g) (hhi : af1RawExp amax g ≤ 24) :
    (v : Int) ≤ (2 : Int) ^ (af1Base amax g - g + 21).toNat := by
  have h := af1_bound_of_no_clamp hv ha hlo hhi
  have heq : af1Base amax g - g + 21 = af1Exp amax g - g + 14 := by
    unfold af1Base; ring
  rw [heq]
  exact h

/-- **Every AF1 base lies in `[−47, 17]`** (spec §2.5: the exponent is clamped to `[−40, 24]`, the all-zero vector's is
`−40`, and the base is `e − 7`). -/
theorem af1Base_mem (amax : Nat) (g : Int) : -47 ≤ af1Base amax g ∧ af1Base amax g ≤ 17 := by
  unfold af1Base af1Exp
  split
  · norm_num
  · have h := clamp_mem (af1RawExp amax g) (-40) 24 (by norm_num)
    constructor <;> linarith [h.1, h.2]

/-- **A convolution window's bases are within 64 of each other** (spec §8.1, §11): every stored base is an AF1 base, so
two of them differ by at most `17 − (−47) = 64`, inside the machine's asserted spread of 80. The assertion is an
internal invariant an honest run never reaches; a pre-state a party supplies outside it is the parser's to refuse. -/
theorem af1Base_spread_le (a1 a2 : Nat) (g1 g2 : Int) : |af1Base a1 g1 - af1Base a2 g2| ≤ 64 := by
  have h1 := af1Base_mem a1 g1
  have h2 := af1Base_mem a2 g2
  rw [abs_le]; constructor <;> linarith [h1.1, h1.2, h2.1, h2.2]

/-- **Every exact regrid's left shift is at most 33** (spec §11: "below 100", asserted), at each spec step that shifts
left: an AF1 vector's base onto the residual's grid `−16` (§6.1) and onto Q6.9 `−9` (§4.2); a bias row's `e_row` onto
`−15`; a head dot's grid `e_row − 13` onto the logits' `−6` (§4.1, §6.8). With the base in `[−47, 17]` (a norm output's
fixed `−13` inside it) and `e_row` in the load bound `[−56, 16]` (§3.2), the largest is the residual add's `17 + 16`.
The other exact regrids (the norm input, the ε floor, the l2norm renorm, the indexer's op input) move to a coarser
grid only. -/
theorem regrid_left_shift_le_33 (amax : Nat) (g eRow : Int) (he : -56 ≤ eRow ∧ eRow ≤ 16) :
    af1Base amax g - (-16) ≤ 33 ∧ af1Base amax g - (-9) ≤ 33 ∧ eRow - (-15) ≤ 33 ∧ (eRow - 13) - (-6) ≤ 33 := by
  have h := af1Base_mem amax g
  exact ⟨by linarith [h.2], by linarith [h.2], by linarith [he.2], by linarith [he.2]⟩

/-! ## The AF1 store of rows on their own grids (§2.5, §4.1) -/

/-- `⌈log2 (m · 2^k)⌉ = ⌈log2 m⌉ + k` for `m ≥ 1`. -/
theorem clog_mul_pow {m : Nat} (hm : 1 ≤ m) (k : Nat) : Nat.clog 2 (m * 2 ^ k) = Nat.clog 2 m + k := by
  apply le_antisymm
  · apply (Nat.clog_le_iff_le_pow (by norm_num)).mpr
    rw [pow_add]
    exact Nat.mul_le_mul_right _ (Nat.le_pow_clog (by norm_num) m)
  · rcases Nat.lt_or_ge 1 m with h2 | h1
    · have hp := Nat.pow_pred_clog_lt_self 2 h2
      have hc := Nat.clog_pos (b := 2) (by norm_num) h2
      have hlt : 2 ^ ((Nat.clog 2 m).pred + k) < m * 2 ^ k := by
        rw [pow_add]; gcongr
      have := (Nat.lt_clog_iff_pow_lt (by norm_num)).mpr hlt
      have hg : (Nat.clog 2 m).pred = Nat.clog 2 m - 1 := Nat.pred_eq_sub_one
      omega
    · have : m = 1 := by omega
      subst this
      simp [Nat.clog_one_right, Nat.clog_pow 2 k (by norm_num)]

/-- A nonzero row's exponent key `⌈log2 |d|⌉ + g` (`ceil_log2_u128(m) + g`): `⌈log2⌉` of its exact magnitude. -/
@[expose] def rowKey (p : Int × Int) : Int := (Nat.clog 2 p.1.natAbs : Int) + p.2

/-- **The key order follows the exact order** (spec §2.5: `amax` is "compared exactly" across the rows' grids): two
nonzero rows compared on a common grid `g0` below both have keys in the same order. So the largest key is the key of
the largest exact magnitude, and the store's exponent needs no exact comparison. -/
theorem rowKey_mono {a b : Nat} {ga gb g0 : Int} (ha : 1 ≤ a) (hb : 1 ≤ b) (h0a : g0 ≤ ga) (h0b : g0 ≤ gb)
    (h : a * 2 ^ (ga - g0).toNat ≤ b * 2 ^ (gb - g0).toNat) :
    (Nat.clog 2 a : Int) + ga ≤ (Nat.clog 2 b : Int) + gb := by
  have hc := Nat.clog_mono_right 2 h
  rw [clog_mul_pow ha, clog_mul_pow hb] at hc
  have : ((Nat.clog 2 a + (ga - g0).toNat : Nat) : Int) ≤ ((Nat.clog 2 b + (gb - g0).toNat : Nat) : Int) := by
    exact_mod_cast hc
  push_cast at this
  omega

/-- The largest key over the nonzero rows (`none` for an all-zero result). -/
@[expose] def topKey (rows : List (Int × Int)) : Option Int := ((rows.filter fun p => p.1 ≠ 0).map rowKey).max?

/-- **The AF1 store of rows on their own grids** (spec §2.5, §4.1, `RawRows::to_af1`): the exponent
`e = clamp(⌈log2 amax⌉ + g − 14, −40, 24)` from the largest exact magnitude, the base `e − 7`; `−47` when every
row is zero. -/
@[expose] def af1RowsBase (rows : List (Int × Int)) : Int :=
  match topKey rows with
  | none => -47
  | some k => clamp (k - 14) (-40) 24 - 7

/-- Each row's value: `0` for a zero row, otherwise the KF19 store of its exact value onto the base. -/
@[expose] def af1StoreRows (rows : List (Int × Int)) : List Int :=
  rows.map fun p => if p.1 = 0 then 0 else storeKF19 p.1 p.2 (af1RowsBase rows)

theorem af1StoreRows_length (rows : List (Int × Int)) : (af1StoreRows rows).length = rows.length := by
  simp [af1StoreRows]

theorem af1StoreRows_abs_lt (rows : List (Int × Int)) : ∀ v ∈ af1StoreRows rows, |v| < 2 ^ 22 := by
  intro v hv
  simp only [af1StoreRows, List.mem_map] at hv
  obtain ⟨p, _, rfl⟩ := hv
  split
  · norm_num
  · exact abs_storeKF19_lt _ _ _

theorem af1RowsBase_mem (rows : List (Int × Int)) : -47 ≤ af1RowsBase rows ∧ af1RowsBase rows ≤ 17 := by
  unfold af1RowsBase
  split
  · norm_num
  · rename_i k _
    have := clamp_mem (k - 14) (-40) 24 (by norm_num)
    constructor <;> omega

/-- An all-zero result is the all-zero AF1 vector (base `−47`). -/
theorem af1StoreRows_zero {rows : List (Int × Int)} (h : ∀ p ∈ rows, p.1 = 0) :
    af1RowsBase rows = -47 ∧ ∀ v ∈ af1StoreRows rows, v = 0 := by
  have hf : rows.filter (fun p => p.1 ≠ 0) = [] := by
    rw [List.filter_eq_nil_iff]; intro p hp; simp [h p hp]
  constructor
  · unfold af1RowsBase topKey; rw [hf]; rfl
  · intro v hv
    simp only [af1StoreRows, List.mem_map] at hv
    obtain ⟨p, hp, rfl⟩ := hv
    simp [h p hp]

end K3Q

end
