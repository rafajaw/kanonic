module

public import Mathlib.Tactic
public import K3Q.Primitives
public import K3Q.Products
public import K3Q.Decision
public import K3Q.Lut

/-!
# Softmax and the AttnRes aggregate (§6.3)

The softmax never materializes probabilities: for scores `z_i` on grid `2^e`
and a table `expTab` (the `L_exp` lookup), the numerators are
`ê_i = expTab (clamp (regrid (z_i − m) e (−10)) −32768 0)` and a weighted row is
`out = divRNE (Σ ê_i v_ij, Σ ê_i, 0)`.

The law proved here is the one that says the aggregate is an average: a
constant row comes back unchanged. `out = c` when every `v_ij = c` and the
denominator is the exact numerator sum. It rests on `rneDiv` returning an exact
multiple unchanged (`rneDiv_mul_cancel`).
-/

public section

namespace K3Q

/-- One softmax numerator: the table entry of the clamped relative score. -/
@[expose] def softmaxNum (expTab : Int → Int) (e m z : Int) : Int :=
  expTab (clamp (regrid (z - m) e (-10)) (-32768) 0)

/-- The weighted aggregate: `divRNE(Σ ê_i v_i, Σ ê_i, 0)`. -/
@[expose] def softmaxAgg (num v : List Int) (S : Int) : Int :=
  divRNE (dot num v) S 0

/-- A constant row's exact weighted sum is `(Σ num) · c`. -/
theorem dot_replicate (num : List Int) (c : Int) :
    dot num (List.replicate num.length c) = sum num * c := by
  induction num with
  | nil => simp [dot, sum]
  | cons x xs ih =>
      simp only [List.length_cons, List.replicate_succ, dot, sum, ih]
      ring

/-- The weighted average of a constant row is that constant. -/
theorem softmaxAgg_const {num : List Int} {c S : Int}
    (hS : S = sum num) (hpos : 0 < S) :
    softmaxAgg num (List.replicate num.length c) S = c := by
  unfold softmaxAgg
  rw [dot_replicate, ← hS]
  unfold divRNE
  simp only [pow_zero, mul_one]
  rw [mul_comm]
  exact rneDiv_mul_cancel c hpos

/-- Every numerator lies in the table's declared output range. (This is a
property of the table's data, carried as a hypothesis; the `L_exp` entries are
`u16`.) -/
theorem softmaxNum_nonneg {expTab : Int → Int} (hTab : ∀ x, 0 ≤ expTab x)
    (e m z : Int) : 0 ≤ softmaxNum expTab e m z :=
  hTab _

/-- The AttnRes mix of one entry (empty `B`): the sole entry's softmax weight
is the whole numerator, so the weighted sum returns it unchanged. This is the
`mix(p, [], pair) = p` case of §6.3. -/
theorem attnres_single (p : Int) : divRNE (65535 * p) 65535 0 = p := by
  unfold divRNE
  simp only [pow_zero, mul_one]
  rw [mul_comm]
  exact rneDiv_mul_cancel p (by norm_num)

end K3Q

end
