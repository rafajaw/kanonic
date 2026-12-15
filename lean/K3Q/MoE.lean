module

public import Mathlib.Tactic
public import K3Q.Primitives
public import K3Q.Products
public import K3Q.Norm
public import K3Q.Lut
public import K3Q.Forward
public import K3Q.Bounds
public import K3Q.MLA

/-!
# §6.6 The MoE: the full step

The step is composed from the spec's named functions. The router's projections
(§4.1), the MXFP8 stores (§4.3) and the RMSNorm (§6.2) are the inputs the spec's
text gives them (their own modules prove their arithmetic); this module defines
the router score, the biased selection (the MLA indexer's order, reused), the
weights, the experts' aggregation with its base floor, the tail's output, and
proves the step's laws: the selection is exactly `min k n` experts and the best
ones, the renormalized weights are nonnegative and at most `2^15`, the
aggregation is invariant under the experts' order and is zero when every
expert's output is zero, and the output's shape.
-/

public section

namespace K3Q

/-! ## The router (spec §6.6 steps 1–3) -/

/-- `r_i = L_sig(clamp(regrid(dot_i, grid_i, −9)))`, the Q1.15 router score;
the clamp is the counted table site. -/
@[expose] def routerScore (sigTab : Table) (row x : List Int) (gf : Int) : Int :=
  lookupClamped sigTab (-32768) 32767 (regrid (dot row x) gf (-9))

/-- The correction bias `b̂ = regrid(ŵ, e_row, −15)`: the `e_score_correction_bias`
row's quantized value (§3.2) on Q1.15 (§6.6 step 2, `bias_q115_from_row`). -/
@[expose] def routerBias (w eRow : Int) : Int := regrid w eRow (-15)

/-- The correction-biased score: the bias moves the CHOICE only, never a weight. -/
@[expose] def moeBiased (r b : List Int) : Nat → Int := fun i => (r[i]?).getD 0 + (b[i]?).getD 0

/-- The selected experts: the first `k` in (biased score desc, index asc) — the
MLA indexer's order (`outranks`/`dsaSel`), with its tie to the LOWER index. -/
@[expose] def moeSel (r b : List Int) (k : Nat) : Finset Nat :=
  dsaSel (moeBiased r b) r.length k

/-- A selection is at most `k` experts. -/
theorem moeSel_card_le (r b : List Int) (k : Nat) : (moeSel r b k).card ≤ k :=
  dsaSel_card_le _ _ _

/-- The selection is exactly `min n k` experts: the best `k`, ties to the lower
index. -/
theorem moeSel_card_eq (r b : List Int) (k : Nat) :
    (moeSel r b k).card = min r.length k :=
  dsaSel_card_eq _ _ _

/-- A selected expert is an expert. -/
theorem moeSel_lt {r b : List Int} {k i : Nat} (h : i ∈ moeSel r b k) : i < r.length :=
  (dsaSel_mem_iff.mp h).1

/-- A selected expert has rank below `k`. -/
theorem moeSel_rank {r b : List Int} {k i : Nat} (h : i ∈ moeSel r b k) :
    dsaRank (moeBiased r b) r.length i < k :=
  (dsaSel_mem_iff.mp h).2

/-- No unselected expert outranks a selected one: the selection is the top-k,
not merely a set of `k`. -/
theorem moeSel_top {r b : List Int} {k j i : Nat}
    (hi : i ∈ moeSel r b k)
    (hj : j < r.length) (hr : dsaRank (moeBiased r b) r.length j < dsaRank (moeBiased r b) r.length i) :
    j ∈ moeSel r b k := by
  unfold moeSel
  rw [dsaSel_mem_iff]
  exact ⟨hj, lt_trans hr (dsaSel_mem_iff.mp hi).2⟩

/-! ## The weights (spec §6.6 step 4) -/

/-- The selected scores' weights, in the selection's order: with `renorm`,
`divRNE(r_i, (Σ_sel r) + 1, 15)`; otherwise the raw scores. `renorm` is the caller's:
§6.6 step 4 renormalizes with `moe_renormalize` AND more than one expert per token
(`model.rs` passes `num_experts_per_token > 1 && moe_renormalize`); this function, like
`ops::router_weights`, takes the flag as given. -/
@[expose] def moeWeights (sel : List Int) (renorm : Bool) : List Int :=
  let s := sum sel
  sel.map (fun r => moeWeight r s renorm)

/-- The weights preserve the number of selected experts. -/
theorem moeWeights_length (sel : List Int) (renorm : Bool) :
    (moeWeights sel renorm).length = sel.length := by
  unfold moeWeights
  simp

/-- Every renormalized weight of a nonnegative score list is nonnegative. -/
theorem moeWeights_nonneg {sel : List Int} (hsel : ∀ r ∈ sel, 0 ≤ r) (hs : 0 ≤ sum sel) :
    ∀ w ∈ moeWeights sel true, 0 ≤ w := by
  intro w hw
  unfold moeWeights at hw
  simp only [List.mem_map] at hw
  obtain ⟨r, hr, rfl⟩ := hw
  exact moeWeight_nonneg (hsel r hr) hs

/-- A renormalized weight whose score is at most the selected sum is at most
`2^15` (a Q1.15 value; `+1` in the denominator is the zero-sum guard). -/
theorem moeWeight_le_q115 {r s : Int} (hr : r ≤ s) (hs : 0 ≤ s) :
    moeWeight r s true ≤ 2 ^ 15 := by
  unfold moeWeight
  simp only [ite_true]
  unfold divRNE
  have hd : (0 : Int) < s + 1 := by omega
  have hn : r * 2 ^ 15 < (s + 1) * 2 ^ 15 := by
    have : r * 2 ^ 15 ≤ s * 2 ^ 15 := by nlinarith
    have : s * 2 ^ 15 < (s + 1) * 2 ^ 15 := by nlinarith
    omega
  have hspec := rneDiv_spec (r * 2 ^ 15) hd
  -- 2·(n − w·d) ≥ −d gives w ≤ (2n+d)/(2d) = n/d + 1/2 < 2^15 + 1/2.
  have h1 : 2 * (r * 2 ^ 15 - rneDiv (r * 2 ^ 15) (s + 1) * (s + 1)) ≥ -(s + 1) := hspec.1
  by_contra hgt
  have hgt' : (2 : Int) ^ 15 + 1 ≤ rneDiv (r * 2 ^ 15) (s + 1) := by omega
  have hwd : ((2 : Int) ^ 15 + 1) * (s + 1) ≤ rneDiv (r * 2 ^ 15) (s + 1) * (s + 1) := by nlinarith
  have hlt : r * 2 ^ 15 - rneDiv (r * 2 ^ 15) (s + 1) * (s + 1) < -(s + 1) := by nlinarith
  have h2 : 2 * (r * 2 ^ 15 - rneDiv (r * 2 ^ 15) (s + 1) * (s + 1)) < -2 * (s + 1) := by nlinarith
  nlinarith

/-! ## The aggregation (spec §6.6 step 7) -/

/-- An expert's output: its weight, its base, and its values on that base. -/
abbrev MoeExpertOut := Int × Int × List Int

/-- The aggregation floor: `g_f = max(g_min, g_top − 24)` over the nonzero
experts. -/
@[expose] def moeFloor (gmin gtop : Int) : Int := max gmin (gtop - 24)

/-- One output entry's aggregate: `Σ_e w_e · align(h_e[j] → g_f)`, exact (the
alignment is an exact left shift or a counted `rshr`). -/
@[expose] def moeAggEntry (gf : Int) (outs : List MoeExpertOut) (j : Nat) : Int :=
  sum (outs.map (fun e => e.1 * regrid ((e.2.2[j]?).getD 0) e.2.1 gf))

/-- The aggregate vector, one entry per output width. -/
@[expose] def moeAgg (gf : Int) (outs : List MoeExpertOut) (w : Nat) : List Int :=
  (List.range w).map (fun j => moeAggEntry gf outs j)

/-- The aggregate has one entry per output dimension. -/
theorem moeAgg_length (gf : Int) (outs : List MoeExpertOut) (w : Nat) :
    (moeAgg gf outs w).length = w := by
  unfold moeAgg
  simp

/-- A sum of zeros is zero. -/
theorem sum_map_zero {α : Type} (l : List α) (f : α → Int) (h : ∀ x ∈ l, f x = 0) :
    sum (l.map f) = 0 := by
  induction l with
  | nil => simp
  | cons x xs ih =>
      simp only [List.map_cons, sum_cons, h x (by simp), zero_add]
      exact ih (fun y hy => h y (by simp [hy]))

/-- If every expert's output is zero, its aggregate is zero (the spec's
all-zero case). -/
theorem moeAggEntry_zero (gf : Int) (outs : List MoeExpertOut) (j : Nat)
    (h : ∀ e ∈ outs, ∀ x ∈ e.2.2, x = 0) : moeAggEntry gf outs j = 0 := by
  unfold moeAggEntry
  apply sum_map_zero
  intro e he
  have h0 : ((e.2.2[j]?).getD 0) = 0 := by
    cases hg : e.2.2[j]? with
    | none => rfl
    | some x =>
        have hx : x ∈ e.2.2 := List.mem_of_getElem? hg
        simp only [Option.getD_some]
        exact h e he x hx
  rw [h0, regrid_zero, mul_zero]

/-- The aggregation is invariant under the experts' order: the sum is of exact
integers, so the rank order is immaterial to the output. -/
theorem moeAggEntry_swap (gf : Int) (a b : MoeExpertOut) (rest : List MoeExpertOut) (j : Nat) :
    moeAggEntry gf (a :: b :: rest) j = moeAggEntry gf (b :: a :: rest) j := by
  unfold moeAggEntry
  simp only [List.map_cons, sum_cons]
  ring

/-! ## The output (spec §6.6 step 10) -/

/-- `m = align(routed) + align(shared)`, both on the floor
`max(min base, max base − 24)` over the two nonzero outputs. -/
@[expose] def moeOut (gf : Int) (routed shared : Int × List Int) (w : Nat) : List Int :=
  (List.range w).map (fun j =>
    regrid ((routed.2[j]?).getD (0 : Int)) routed.1 gf + regrid ((shared.2[j]?).getD (0 : Int)) shared.1 gf)

/-- The step's output has one entry per output dimension. -/
theorem moeOut_length (gf : Int) (routed shared : Int × List Int) (w : Nat) :
    (moeOut gf routed shared w).length = w := by
  unfold moeOut
  simp

end K3Q

end
