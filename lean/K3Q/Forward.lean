module

public import Mathlib.Tactic
public import K3Q.Primitives
public import K3Q.Products
public import K3Q.Lut
public import K3Q.Norm

/-!
# The forward pass's per-op formulas (§6.4–§6.8)

The arithmetic of each op, as the spec writes it, over exact integer vectors
(`List Int`). The theorems are the laws that hold for the arithmetic alone:
zero propagation, the fixed-grid conversion's idempotence, and the
nonnegativity of a MoE weight. The tables are data (`tanh4`, `sig`, `tanh25`,
`expg`, `sp`), passed in as functions; their values are the trust base.
-/

public section

namespace K3Q

/-! ## §6.7 SiTU-GLU -/

/-- `t = mulh(tanh4(g) · sig(g), 1, 16)` (Q4.11), and the output is
`t · tanh25(u)` on `2^−21`. -/
@[expose] def situGluT (tanh4 sig : Int → Int) (g : Int) : Int :=
  mulh (tanh4 g * sig g) 1 16

@[expose] def situGlu (tanh4 sig tanh25 : Int → Int) (g u : Int) : Int :=
  situGluT tanh4 sig g * tanh25 u

/-- SiTU-GLU of a zero gate is zero: `tanh4 0 = 0` makes the gate's product zero whatever `sig 0` is (the spec's
`L_sig` holds 16384 there, so no hypothesis on `sig` or `tanh25` is assumed). -/
theorem situGlu_zero (tanh4 sig tanh25 : Int → Int) (h4 : tanh4 0 = 0) :
    situGlu tanh4 sig tanh25 0 0 = 0 := by
  unfold situGlu situGluT
  rw [h4]
  simp [mulh_zero_left]

/-! ## §6.4 KDA -/

/-- The short convolution: `Σ_t taps_j,t · x_t[j]`, an exact dot. -/
@[expose] def kdaConv (taps x : List Int) : Int := dot taps x

/-- The decay of one state entry: `mulh(S, α, 16)`. -/
@[expose] def kdaDecayEntry (S α : Int) : Int := mulh S α 16

/-- The decay gate with `gate_lower_bound = −5`: `σ = sig(clamp(mulh(z9, E, 11)))`,
`g = rshr(−5·σ, 3)`, `α = expg(g)`. -/
@[expose] def kdaAlphaBounded (sig expg : Int → Int) (z9 E : Int) : Int :=
  expg (rshr (-5 * sig (clamp (mulh z9 E 11) (-32768) 32767)) 3)

/-- The softplus decay gate: `g = −rshr(E · sp(z9), 10)`, `α = exp(g)`. -/
@[expose] def kdaAlphaSoftplus (sp exp : Int → Int) (z9 E : Int) : Int :=
  exp (clamp (-rshr (E * sp z9) 10) (-32768) 0)

/-- The KDA key-fold: `sk_j = rshr(Σ_i S_ij · k̂_i, 14)`. -/
@[expose] def kdaSk (scol k : List Int) : Int := rshr (dot scol k) 14

/-- The KDA delta: `δ_j = mulh(β, (v_j · 2^4) − sk_j, 15)`. -/
@[expose] def kdaDelta (β v sk : Int) : Int := mulh β (v * 2 ^ 4 - sk) 15

/-- The KDA state update: `S_ij ← sat_32(S_ij + rshr(k̂_i · δ_j, 16))`. -/
@[expose] def kdaUpdateEntry (S k δ : Int) : Int := satW 32 (S + rshr (k * δ) 16)

/-- The KDA output: `o_j = rshr(Σ_i S_ij · q̂_i, 7)`. -/
@[expose] def kdaOut (scol q : List Int) : Int := rshr (dot scol q) 7

theorem kdaSk_zero (k : List Int) : kdaSk (List.replicate k.length 0) k = 0 := by
  unfold kdaSk
  rw [show dot (List.replicate k.length 0) k = 0 by
        induction k with
        | nil => simp [dot]
        | cons x xs ih => simp [List.replicate_succ, dot, ih]]
  exact rshr_zero_value 14

theorem kdaOut_zero (q : List Int) : kdaOut (List.replicate q.length 0) q = 0 := by
  unfold kdaOut
  rw [show dot (List.replicate q.length 0) q = 0 by
        induction q with
        | nil => simp [dot]
        | cons x xs ih => simp [List.replicate_succ, dot, ih]]
  exact rshr_zero_value 7

/-! ## §6.5 MLA: the logit -/

/-- The MLA logit before the scale: the exact dot of `q` with the derived key
and the shared `k_rot`. -/
@[expose] def mlaAcc (q kpass qR krot : List Int) : Int := dot q kpass + dot qR krot

/-- The logit on Q5.10: `mulh(acc, inv_sqrt_q15(d), 18 − base(q))` with the
signed shift; a negative shift is the exact left shift (`mulhSigned`). -/
@[expose] def mlaLogit (acc invSqrt : Int) (shift : Int) : Int := mulhSigned acc invSqrt shift

theorem mlaAcc_zero (kpass qR krot : List Int) :
    mlaAcc [] kpass qR krot = dot qR krot := by
  unfold mlaAcc
  simp [dot]

/-! ## §6.6 MoE -/

/-- A MoE weight: `divRNE(r_i, (Σ_sel r) + 1, 15)` (Q1.15; the `+1` guards a
zero sum), or the raw score when not renormalizing. -/
@[expose] def moeWeight (r sumSel : Int) (renorm : Bool) : Int :=
  if renorm then divRNE r (sumSel + 1) 15 else r

/-- A renormalized MoE weight of a nonnegative score is nonnegative (the
denominator is at least one). -/
theorem moeWeight_nonneg {r sumSel : Int} (hr : 0 ≤ r) (hs : 0 ≤ sumSel) :
    0 ≤ moeWeight r sumSel true := by
  unfold moeWeight
  simp only [ite_true]
  exact rneDiv_nonneg (by
    have : (0 : Int) ≤ r * 2 ^ 15 := by positivity
    simpa [divRNE] using this) (by omega)

/-! ## §6.8 The head -/

/-- The head's logit: a row's exact dot moved to the Q9.6 grid by one `rshr`
from its grid. -/
@[expose] def headLogit (d : Int) (gf : Int) : Int := regrid d gf (-6)

/-- The fixed-grid store `to_fixed_i16`: regrid to `to`, then `sat_16`. -/
@[expose] def toFixedI16 (v : Int) (gf gto : Int) : Int := satW 16 (regrid v gf gto)

theorem toFixedI16_idem (v : Int) (gf gto : Int) :
    toFixedI16 (toFixedI16 v gf gto) gto gto = toFixedI16 v gf gto := by
  unfold toFixedI16
  rw [regrid_self]
  exact satW_idem 16 _

end K3Q

end
