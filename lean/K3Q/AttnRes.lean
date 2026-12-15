module

public import Mathlib.Tactic
public import K3Q.Attn
public import K3Q.Norm
public import K3Q.Decision

/-!
# The AttnRes mix (§6.3)

`mix(p, B, pair)` mixes the block snapshots `B` and the residual `p` by a
softmax over their scaled RMS scores, then takes the weighted sum of the RAW
entries on the P grid, saturating to int32.

The law here is the base case the residual recursion needs: with no snapshots,
the mix is `p` unchanged (the sole entry's weight is the whole numerator).
-/

public section

namespace K3Q

/-- The sum of squares `Σ v_j²`. -/
@[expose] def sumSq (v : List Int) : Int := (v.map (fun x => x * x)).sum

/-- The mix's scale: the RMSNorm core at grid `−16`, `s = isqrt(RNE(Σv̂²·2^20/D)+ε̂)`. -/
@[expose] def attnScale (v : List Int) : Nat :=
  rmsScale (rmsScaleArg (sumSq v) v.length (-16))

/-- `RNE(n · 2^k / d)` for an integer shift `k`; a negative `k` moves the
power to the denominator, exactly. -/
@[expose] def divRNEShift (n d : Int) (k : Int) : Int :=
  if 0 ≤ k then divRNE n d k.toNat else rneDiv n (d * 2 ^ (-k).toNat)

/-- The AttnRes score: `divRNE(Σ_d v̂_d·ŵ_d, s, 20 + e_w)` on Q5.10. -/
@[expose] def attnScore (v w : List Int) (e_w : Int) : Int :=
  divRNEShift (dot v w) (attnScale v : Int) (20 + e_w)

/-- The softmax numerators of the scores, against their maximum. -/
@[expose] def attnWeights (expTab : Int → Int) (scores : List Int) : List Int :=
  let m := scores.max?.getD 0
  scores.map (fun z => expTab (clamp (z - m) (-32768) 0))

/-- The weighted sum of one coordinate of the raw rows. -/
@[expose] def mixRow (num : List Int) (rows : List (List Int)) (j : Nat) : Int :=
  divRNE (dot num (rows.map (fun r => (r[j]?).getD 0))) (sum num) 0

/-- The AttnRes mix. -/
@[expose] def mix (expTab : Int → Int) (p : List Int) (B : List (List Int))
    (w : List Int) (e_w : Int) : List Int :=
  let entries := B ++ [p]
  let scores := entries.map (fun v => attnScore v w e_w)
  let num := attnWeights expTab scores
  (List.range p.length).map (fun j => satW 32 (mixRow num entries j))

/-- `sat_32` leaves an int32 value unchanged. -/
theorem satW32_eq (x : Int) (hlo : -2 ^ 31 ≤ x) (hhi : x < 2 ^ 31) : satW 32 x = x := by
  apply satW_eq_of_mem
  · simpa using hlo
  · omega

theorem attnWeights_singleton (expTab : Int → Int) (s : Int) :
    attnWeights expTab [s] = [expTab 0] := by
  unfold attnWeights
  simp [List.max?_cons, List.max?_nil]
  rw [clamp_eq_of_mem (by norm_num) (by norm_num)]

/-- The mix with no snapshots returns the residual: `mix(p, [], pair) = p`. -/
theorem mix_single (expTab : Int → Int) (h0 : expTab 0 = 65535)
    (p : List Int) (w : List Int) (e_w : Int)
    (hrange : ∀ x ∈ p, -2 ^ 31 ≤ x ∧ x < 2 ^ 31) :
    mix expTab p [] w e_w = p := by
  unfold mix
  simp only [List.nil_append, List.map_cons, List.map_nil]
  rw [attnWeights_singleton, h0]
  apply List.ext_getElem
  · simp
  · intro i h1 h2
    rw [List.getElem_map, List.getElem_range]
    simp [mixRow, dot]
    rw [attnres_single, List.getElem?_eq_getElem h2]
    simp only [Option.getD_some]
    exact satW32_eq _ (hrange p[i] (List.getElem_mem h2)).1
      (hrange p[i] (List.getElem_mem h2)).2

end K3Q

end
