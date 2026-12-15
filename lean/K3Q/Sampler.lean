module

public import Mathlib.Tactic
public import K3Q.Primitives

/-!
# Sampling (§7)

The greedy rule is proved: the highest logit, the lower index on a tie. The
sampled path's integer pieces are defined: the inverse temperature, the logit
scaling, the top-p threshold, and the ChaCha20 draw's integer part. The
ChaCha20 block itself is a primitive (the RFC 8439 vectors are its anchor); the
theorem here is that the draw's index lies inside the kept prefix.
-/

public section

namespace K3Q

/-! ## Greedy -/

/-- `idxOf` finds no later than any occurrence: the first-occurrence property
the tie-break needs. -/
theorem idxOf_le_of_get (l : List Int) {x : Int} {j : Nat}
    (hj : j < l.length) (h : l[j] = x) : l.idxOf x ≤ j := by
  induction l generalizing j with
  | nil => simp at hj
  | cons a as ih =>
      cases j with
      | zero =>
          have hax : a = x := (List.getElem_cons_zero a as hj).symm.trans h
          subst hax
          rw [List.idxOf_cons]
          simp
      | succ k =>
          have hk : k < as.length := by simpa using hj
          have hget : as[k] = x := by
            have h1 : (a :: as)[k + 1] = as[k] := List.getElem_cons_succ a as k hj
            exact h1.symm.trans h
          by_cases hac : a = x
          · subst hac
            rw [List.idxOf_cons]
            simp
          · rw [List.idxOf_cons]
            simp only [hac, beq_iff_eq, ite_false]
            have := ih hk hget
            omega

theorem idxOf_le_of_get? (l : List Int) {x : Int} {j : Nat}
    (h : l[j]? = some x) : l.idxOf x ≤ j := by
  obtain ⟨hj, hget⟩ := (List.getElem?_eq_some_iff).mp h
  exact idxOf_le_of_get l hj hget

/-- The greedy draw: the highest logit, the lower index on a tie. -/
@[expose] def greedy (l : List Int) : Option Nat :=
  match l.max? with
  | none => none
  | some m => some (l.idxOf m)

/-- Greedy correctness: the chosen index is inside the list, holds the maximum,
and is no later than any other maximum (the tie goes to the lower index). -/
theorem greedy_spec {l : List Int} {m : Int} (hm : l.max? = some m) :
    ∃ i, greedy l = some i ∧ i < l.length ∧ l[i]? = some m ∧
      ∀ j, l[j]? = some m → i ≤ j := by
  obtain ⟨hmem, _hmax⟩ := (List.max?_eq_some_iff).mp hm
  have hi : l.idxOf m < l.length := (List.idxOf_lt_length_iff).mpr hmem
  refine ⟨l.idxOf m, ?_, hi, ?_, ?_⟩
  · unfold greedy; rw [hm]
  · rw [List.getElem?_eq_getElem hi, List.getElem_idxOf hi]
  · intro j hj
    exact idxOf_le_of_get? l hj

/-! ## The sampled path's integers -/

/-- `t_inv = RNE(2^24 / temperature_q12)` for a positive temperature; `0` is
the greedy sentinel. -/
@[expose] def tempInv (temperature_q12 : Int) : Int :=
  if temperature_q12 = 0 then 0 else rneDiv ((2 : Int) ^ 24) temperature_q12

theorem tempInv_nonneg (temperature_q12 : Int) (h : 0 ≤ temperature_q12) :
    0 ≤ tempInv temperature_q12 := by
  unfold tempInv
  by_cases h0 : temperature_q12 = 0
  · simp [h0]
  · rw [ite_eq_right h0]
    exact rneDiv_nonneg (by positivity) (by omega)

/-- The logits on Q5.10: `s_i = mulh(ℓ_i, t_inv, 8)`. -/
@[expose] def tempScale (l tInv : Int) : Int := mulh l tInv 8

/-- The top-p threshold `θ = rshr(top_p_q16 · D, 16)`. -/
@[expose] def topPThreshold (topP D : Int) : Int := rshr (topP * D) 16

/-- The draw's integer part `r = ⌊u · D' / 2^64⌋`. -/
@[expose] def drawIndex (u D' : Nat) : Nat := u * D' / 2 ^ 64

/-- Under a 64-bit `u` and a positive kept-sum `D'`, the drawn index is below
`D'` — the token is inside the kept prefix. -/
theorem drawIndex_lt {u D' : Nat} (hu : u < 2 ^ 64) (hD : 0 < D') :
    drawIndex u D' < D' := by
  unfold drawIndex
  rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos 64)]
  calc u * D' < 2 ^ 64 * D' := Nat.mul_lt_mul_of_pos_right hu hD
    _ = D' * 2 ^ 64 := by ring

end K3Q

end
