module

public import Mathlib.Tactic
public import K3Q.Primitives

/-!
# The nonlinearity tables: indexing and domain (§5)

A table is 65,536 entries indexed by the 16-bit pattern of its (clamped)
int16 input: the entry for `x` is at index `x as u16`. This file defines that
index, the lookup, and the input clamp, and proves the clamp laws the tables
use. The entries themselves are data (the trust base), anchored by
`reference/lut_vectors.py`; nothing here asserts a value.
-/

public section

namespace K3Q

/-- `u16 x`: the index the spec names, `x as u16` (two's complement, the
canonical remainder mod `2^16`). -/
@[expose] def u16 (x : Int) : Nat := (x % 65536).toNat

theorem u16_lt (x : Int) : u16 x < 65536 := by
  unfold u16
  have h0 : 0 ≤ x % 65536 := Int.emod_nonneg x (by norm_num)
  have h1 : x % 65536 < (65536 : Int) := Int.emod_lt_of_pos x (by norm_num)
  omega

/-- A table: a total integer function on the 65,536 indices. The eight blobs
are values of this type; their contents are data, not computation. -/
@[expose] def Table : Type := Nat → Int

/-- The lookup: the entry at `x`'s 16-bit pattern. -/
@[expose] def lookup (t : Table) (x : Int) : Int := t (u16 x)

/-- An input clamp `[lo, hi]` (the table sites of §5 and the counted fixed-grid
sites of §4.2 / §10). -/
@[expose] def clamp (x lo hi : Int) : Int := max lo (min hi x)

theorem clamp_mem (x lo hi : Int) (h : lo ≤ hi) :
    lo ≤ clamp x lo hi ∧ clamp x lo hi ≤ hi := by
  unfold clamp
  constructor
  · exact le_max_left _ _
  · exact max_le h (min_le_left _ _)

/-- **A clamp inside 127 bits gives the same value through `regridSat` as through the exact `regrid`** (spec §11: the
Q6.9 table inputs, the softmax numerator's Q5.10, the router's score). -/
theorem clamp_regridSat {lo hi : Int} (hlo : -(2 ^ 127 - 1) ≤ lo) (hhi : hi ≤ 2 ^ 127 - 1) (x gf gt : Int) :
    clamp (regridSat x gf gt) lo hi = clamp (regrid x gf gt) lo hi := by
  unfold regridSat
  split
  · rfl
  · rename_i hfit
    rw [abs_le, not_and_or, not_le, not_le] at hfit
    unfold clamp
    split
    · rename_i hy
      have hy' : 2 ^ 127 - 1 < regrid x gf gt := by
        rcases hfit with h | h <;> linarith
      rw [min_eq_left (by linarith), min_eq_left (by linarith)]
    · rename_i hy
      have hy' : regrid x gf gt < -(2 ^ 127 - 1) := by
        rcases hfit with h | h <;> linarith
      rw [max_eq_left (le_trans (min_le_right _ _) hlo), max_eq_left (le_trans (min_le_right _ _) (by linarith))]

theorem clamp_eq_of_mem {x lo hi : Int} (hlo : lo ≤ x) (hhi : x ≤ hi) :
    clamp x lo hi = x := by
  unfold clamp
  rw [min_eq_right hhi, max_eq_right hlo]

theorem clamp_idem (x lo hi : Int) (h : lo ≤ hi) :
    clamp (clamp x lo hi) lo hi = clamp x lo hi := by
  unfold clamp
  have h1 : min hi (max lo (min hi x)) = max lo (min hi x) := by
    exact min_eq_right (max_le h (min_le_left _ _))
  rw [h1]
  exact max_eq_right (le_max_left _ _)

/-- The clamped lookup: what an implementation that clamps first computes. -/
@[expose] def lookupClamped (t : Table) (lo hi : Int) (x : Int) : Int :=
  lookup t (clamp x lo hi)

theorem lookupClamped_idem (t : Table) (lo hi : Int) (x : Int) (h : lo ≤ hi) :
    lookupClamped t lo hi (clamp x lo hi) = lookupClamped t lo hi x := by
  unfold lookupClamped
  rw [clamp_idem x lo hi h]

/-- The tables' outputs lie in their declared ranges. This is a predicate on a
table's data, used where a bound is needed; it is not asserted for the eight
blobs here (their values are the trust base). -/
@[expose] def InRange (t : Table) (lo hi : Int) : Prop :=
  ∀ i, i < 65536 → lo ≤ t i ∧ t i ≤ hi

end K3Q

end
