module

public import Mathlib.Tactic
public import K3Q.KF19

/-!
# KF19's exponent bytes (§2.5)

The `n` exponents are packed 3 bits each, least-significant bit first in value
order. Read as an integer, that is the little-endian base-8 number
`Σ x_i · 8^i`, so the packing round-trip is the base-8 digit round-trip:

  `unpack (pack xs) xs.length = xs`  when every exponent is `< 8`.

The byte view of `pack xs` is the standard little-endian byte expansion, with
`⌈3n/8⌉` bytes; `packDigits_lt` is the bound that makes that expansion fit.
-/

public section

namespace K3Q

/-- The packed exponents as one integer: `Σ x_i · 8^i`. -/
@[expose] def packDigits (xs : List Nat) : Nat :=
  xs.foldr (fun x acc => x + 8 * acc) 0

/-- The `i`-th base-8 digit of `n`. -/
@[expose] def unpackDigits (n len : Nat) : List Nat :=
  (List.range len).map (fun i => (n / 8 ^ i) % 8)

@[simp] theorem packDigits_nil : packDigits [] = 0 := rfl
@[simp] theorem packDigits_cons (x : Nat) (xs : List Nat) :
    packDigits (x :: xs) = x + 8 * packDigits xs := rfl

/-- Each digit of the packed number is the corresponding exponent. -/
theorem packDigits_digit (xs : List Nat) (h : ∀ x ∈ xs, x < 8) :
    ∀ (i : Nat) (hi : i < xs.length), (packDigits xs / 8 ^ i) % 8 = xs[i] := by
  induction xs with
  | nil => intro i hi; simp at hi
  | cons x xs ih =>
      intro i hi
      have hxlt : x < 8 := h x (by simp)
      cases i with
      | zero =>
          simp [packDigits_cons, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hxlt]
      | succ k =>
          have hk : k < xs.length := by simpa using hi
          have hdiv : (x + 8 * packDigits xs) / 8 = packDigits xs := by
            rw [Nat.add_mul_div_left x (packDigits xs) (by norm_num)]
            rw [Nat.div_eq_of_lt hxlt]
            omega
          rw [packDigits_cons, List.getElem_cons_succ]
          have hstep : (x + 8 * packDigits xs) / 8 ^ (k + 1) =
              packDigits xs / 8 ^ k := by
            rw [pow_succ']
            rw [← Nat.div_div_eq_div_mul]
            rw [hdiv]
          rw [hstep]
          exact ih (by intro y hy; exact h y (by simp [hy])) k hk

/-- The packing round-trip: the exponents are recovered from the packed number. -/
theorem unpackDigits_pack (xs : List Nat) (h : ∀ x ∈ xs, x < 8) :
    unpackDigits (packDigits xs) xs.length = xs := by
  apply List.ext_getElem
  · simp [unpackDigits]
  · intro i h1 h2
    simp only [unpackDigits, List.getElem_map, List.getElem_range]
    exact packDigits_digit xs h i h2

/-- The packed number fits `3n` bits: `pack xs < 8^n`. -/
theorem packDigits_lt (xs : List Nat) (h : ∀ x ∈ xs, x < 8) :
    packDigits xs < 8 ^ xs.length := by
  induction xs with
  | nil => simp [packDigits]
  | cons x xs ih =>
      rw [packDigits_cons, List.length_cons, pow_succ']
      have hx : x < 8 := h x (by simp)
      have hq : packDigits xs < 8 ^ xs.length :=
        ih (by intro y hy; exact h y (by simp [hy]))
      nlinarith

/-- The byte length of `n` packed exponents: `⌈3n/8⌉`. -/
@[expose] def packedByteLen (n : Nat) : Nat := (3 * n + 7) / 8

end K3Q

end
