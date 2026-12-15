module

public import Mathlib.Tactic
public import K3Q.Primitives
public import K3Q.Sampler

/-!
# The decision score (§8.8)

`p_i = divRNE(ê_i, Σ ê, 16) = RNE(ê_i · 2^16 / Σ ê)` is Q0.16. The score's
admission rule is that the `p_i` sum to 65536 within the roundings:
`|Σ p_i − 2^16| ≤ k/2`. That is a consequence of `divRNE`'s half-unit bound, and
it is proved here: each `p_i` is within half a unit of `ê_i · 2^16 / Σ ê`, and
the `ê_i · 2^16 / Σ ê` sum to exactly `2^16`.
-/

public section

namespace K3Q

/-- The exact list sum. -/
@[expose] def sum : List Int → Int
  | [] => 0
  | x :: xs => x + sum xs

@[simp] theorem sum_nil : sum [] = 0 := rfl
@[simp] theorem sum_cons (x : Int) (xs : List Int) : sum (x :: xs) = x + sum xs := rfl

/-- `2·|Σ x_i| ≤ n·b` when every `2·|x_i| ≤ b` — the summed half-unit bound. -/
theorem sum_abs_le : ∀ {xs : List Int} {b : Int},
    (∀ x ∈ xs, 2 * |x| ≤ b) → 2 * |sum xs| ≤ (xs.length : Int) * b
  | [], b, _ => by simp [sum]
  | x :: xs, b, h => by
      have hx : 2 * |x| ≤ b := h x (by simp)
      have ih := sum_abs_le (xs := xs) (b := b)
        (by intro y hy; exact h y (by simp [hy]))
      show 2 * |x + sum xs| ≤ ((xs.length : Nat) + 1 : Int) * b
      calc 2 * |x + sum xs| ≤ 2 * (|x| + |sum xs|) := by
              exact mul_le_mul_of_nonneg_left (abs_add_le x (sum xs)) (by norm_num)
        _ = 2 * |x| + 2 * |sum xs| := by ring
        _ ≤ b + (xs.length : Int) * b := by linarith
        _ = ((xs.length : Int) + 1) * b := by ring

theorem sum_map_mul (xs : List Int) (S : Int) :
    sum (xs.map (fun x => x * S)) = sum xs * S := by
  induction xs with
  | nil => simp
  | cons x xs ih => simp [ih]; ring

theorem sum_map_mul' (xs : List Int) (f : Int → Int) (S : Int) :
    sum (xs.map (fun x => f x * S)) = sum (xs.map f) * S := by
  induction xs with
  | nil => simp
  | cons x xs ih => simp [ih]; ring

theorem sum_map_sub (xs : List Int) (f g : Int → Int) :
    sum (xs.map (fun x => f x - g x)) = sum (xs.map f) - sum (xs.map g) := by
  induction xs with
  | nil => simp
  | cons x xs ih => simp [ih]; ring

/-- The score's Q0.16 probabilities, in the request's order. -/
@[expose] def scoreProb (e : List Int) (S : Int) : List Int :=
  e.map (fun x => divRNE x S 16)

/-- The admission bound: the `p_i` sum to `2^16` within `k/2`, i.e.
`2·|Σ p_i − 2^16| ≤ k`. -/
theorem scoreProb_admissible {e : List Int} {S : Int} (hS : S = sum e) (hpos : 0 < S) :
    2 * |sum (scoreProb e S) - 2 ^ 16| ≤ (e.length : Int) := by
  -- each element's rounding error satisfies `2·|ê·2^16 − p·S| ≤ S`
  have hper : ∀ x ∈ e, 2 * |x * 2 ^ 16 - divRNE x S 16 * S| ≤ S := by
    intro x _hx
    obtain ⟨h1, h2⟩ := divRNE_spec x hpos 16
    have h2y : |2 * (x * 2 ^ 16 - divRNE x S 16 * S)| ≤ S := by
      rw [abs_le]
      constructor <;> linarith
    simpa [abs_mul] using h2y
  -- sum the per-element bounds
  have hsum := sum_abs_le (xs := e.map (fun x => x * 2 ^ 16 - divRNE x S 16 * S))
    (b := S) (by
      intro y hy
      obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hy
      exact hper x hx)
  -- rewrite the summed difference as `S · (2^16 − Σ p)`
  have hrw : sum (e.map (fun x => x * 2 ^ 16 - divRNE x S 16 * S))
      = S * (2 ^ 16 - sum (scoreProb e S)) := by
    rw [sum_map_sub]
    rw [sum_map_mul]
    unfold scoreProb
    rw [sum_map_mul' e (fun x => divRNE x S 16) S]
    rw [← hS]
    ring
  rw [hrw, abs_mul, abs_of_nonneg hpos.le] at hsum
  simp only [List.length_map] at hsum
  -- `2·(S·|2^16 − Σp|) ≤ k·S`, so `2·|2^16 − Σp| ≤ k`
  have hcancel : S * (2 * |2 ^ 16 - sum (scoreProb e S)|)
      ≤ S * (e.length : Int) := by
    calc S * (2 * |2 ^ 16 - sum (scoreProb e S)|)
        = 2 * (S * |2 ^ 16 - sum (scoreProb e S)|) := by ring
      _ ≤ (e.length : Int) * S := hsum
      _ = S * (e.length : Int) := by ring
  rw [abs_sub_comm]
  exact Int.le_of_mul_le_mul_left hcancel hpos

end K3Q

end
