module

public import Mathlib.Tactic
public import K3Q.MLA

/-!
# The DSA selection by sorting (§6.5), equal to `dsaTopK`

`dsaTopK` (`K3Q/MLA.lean`) is the selection as §6.5 defines it: every position whose RANK (how many positions
outrank it, `dsaRank`) is below `index_topk`, ascending. Evaluated, it is quadratic in the positions, so a conformance
run checked only the SIZE of the vectors' long selections (2,048 to 4,096 positions). `selectDsaTopKBySorting` computes
the same list by sorting: the positions in the (score descending, position ascending) order, the first `index_topk` of
them, ascending. `selectDsaTopKBySorting_eq` proves the two EQUAL, so the long selections' values are checked through
it. -/

@[expose] public section

namespace K3Q

/-- `outranks` as the sort's comparator: `z` may come before `i` unless `i` outranks `z`. -/
def outranksLe (f : Nat → Int) (z i : Nat) : Bool := !decide (outranks f i z)

/-- The positions `0 … n − 1` in the (score descending, position ascending) order. -/
def sortByDsaOrder (f : Nat → Int) (n : Nat) : List Nat := (List.range n).mergeSort (outranksLe f)

/-- **The selection by sorting**: the first `k` positions of the order, ascending. -/
def selectDsaTopKBySorting (f : Nat → Int) (n k : Nat) : List Nat :=
  ((sortByDsaOrder f n).take k).mergeSort (fun a b => decide (a ≤ b))

theorem sortByDsaOrder_perm (f : Nat → Int) (n : Nat) : (sortByDsaOrder f n).Perm (List.range n) :=
  List.mergeSort_perm _ _

theorem sortByDsaOrder_nodup (f : Nat → Int) (n : Nat) : (sortByDsaOrder f n).Nodup :=
  (sortByDsaOrder_perm f n).nodup_iff.mpr List.nodup_range

theorem outranksLe_trans (f : Nat → Int) (a b c : Nat) :
    outranksLe f a b = true → outranksLe f b c = true → outranksLe f a c = true := by
  simp only [outranksLe, Bool.not_eq_true', decide_eq_false_iff_not]
  intro hab hbc hca
  by_cases hab' : a = b
  · subst hab'; exact hbc hca
  · rcases outranks_total (f := f) hab' with h | h
    · exact hbc (outranks_trans hca h)
    · exact hab h

theorem outranksLe_total (f : Nat → Int) (a b : Nat) : (outranksLe f a b || outranksLe f b a) = true := by
  simp only [outranksLe, Bool.or_eq_true, Bool.not_eq_true', decide_eq_false_iff_not]
  by_contra h
  simp only [not_or, not_not] at h
  exact outranks_irrefl f a (outranks_trans h.2 h.1)

/-- The order is strict: each position outranks every one after it. -/
theorem sortByDsaOrder_pairwise (f : Nat → Int) (n : Nat) : (sortByDsaOrder f n).Pairwise (outranks f) := by
  have hs : (sortByDsaOrder f n).Pairwise (fun a b => outranksLe f a b = true) :=
    List.pairwise_mergeSort (outranksLe_trans f) (outranksLe_total f) _
  refine (hs.and (sortByDsaOrder_nodup f n)).imp ?_
  rintro a b ⟨hle, hne⟩
  rcases outranks_total (f := f) hne with h | h
  · exact h
  · simp [outranksLe, h] at hle

/-- In a list each element outranks every later one, an element's index is how many outrank it. -/
theorem idxOf_eq_outranking {f : Nat → Int} : ∀ {l : List Nat}, l.Pairwise (outranks f) → ∀ {x : Nat}, x ∈ l →
    l.idxOf x = (l.filter (fun z => decide (outranks f z x))).length
  | [], _, _, hx => by simp at hx
  | a :: t, hp, x, hx => by
    rw [List.pairwise_cons] at hp
    by_cases hxa : x = a
    · subst hxa
      rw [List.idxOf_cons_self, List.filter_cons]
      simp only [show decide (outranks f x x) = false from by simpa using outranks_irrefl f x, Bool.false_eq_true,
        ↓reduceIte]
      symm
      rw [List.length_eq_zero_iff, List.filter_eq_nil_iff]
      intro y hy h
      exact outranks_irrefl f x (outranks_trans (hp.1 y hy) (by simpa using h))
    · have hxt : x ∈ t := by
        rcases List.mem_cons.mp hx with h | h
        · exact absurd h hxa
        · exact h
      rw [List.idxOf_cons_ne _ (Ne.symm hxa), List.filter_cons]
      simp only [show decide (outranks f a x) = true from by simpa using hp.1 x hxt, ↓reduceIte, List.length_cons]
      rw [idxOf_eq_outranking hp.2 hxt]

/-- `dsaRank` counts the outranking positions in the order. -/
theorem dsaRank_eq (f : Nat → Int) (n x : Nat) :
    dsaRank f n x = ((sortByDsaOrder f n).filter (fun z => decide (outranks f z x))).length := by
  rw [((sortByDsaOrder_perm f n).filter _).length_eq]
  unfold dsaRank
  rw [Finset.card_def, Finset.filter_val, Finset.range_val, Multiset.range, Multiset.filter_coe, Multiset.coe_card]

/-- A position is among the first `k` of the order exactly when it is a position whose rank is below `k`. -/
theorem mem_take_sortByDsaOrder (f : Nat → Int) (n k x : Nat) :
    x ∈ (sortByDsaOrder f n).take k ↔ x < n ∧ dsaRank f n x < k := by
  have hrank : ∀ hx : x ∈ sortByDsaOrder f n, dsaRank f n x = (sortByDsaOrder f n).idxOf x := fun hx => by
    rw [dsaRank_eq, idxOf_eq_outranking (sortByDsaOrder_pairwise f n) hx]
  constructor
  · intro h
    have hx : x ∈ sortByDsaOrder f n := List.mem_of_mem_take h
    refine ⟨List.mem_range.mp ((sortByDsaOrder_perm f n).mem_iff.mp hx), ?_⟩
    rw [hrank hx]
    have hsplit := List.take_append_drop k (sortByDsaOrder f n)
    have h1 : (sortByDsaOrder f n).idxOf x = ((sortByDsaOrder f n).take k).idxOf x := by
      conv_lhs => rw [← hsplit]
      exact List.idxOf_append_of_mem h
    rw [h1]
    exact lt_of_lt_of_le (List.idxOf_lt_length_of_mem h) (List.length_take_le _ _)
  · rintro ⟨hn, hk⟩
    have hx : x ∈ sortByDsaOrder f n := (sortByDsaOrder_perm f n).mem_iff.mpr (List.mem_range.mpr hn)
    rw [hrank hx] at hk
    have hlt : (sortByDsaOrder f n).idxOf x < (sortByDsaOrder f n).length := List.idxOf_lt_length_of_mem hx
    rw [List.mem_iff_getElem]
    refine ⟨(sortByDsaOrder f n).idxOf x, by rw [List.length_take]; omega, ?_⟩
    rw [List.getElem_take]
    exact List.getElem_idxOf hlt

/-- **The selection by sorting IS the selection** (§6.5). -/
theorem selectDsaTopKBySorting_eq (f : Nat → Int) (n k : Nat) : selectDsaTopKBySorting f n k = dsaTopK f n k := by
  unfold selectDsaTopKBySorting dsaTopK
  apply List.Perm.eq_of_pairwise' (r := (· ≤ ·))
  · exact List.pairwise_mergeSort (fun a b c (h1 : decide (a ≤ b) = true) (h2 : decide (b ≤ c) = true) => by
      simp only [decide_eq_true_eq] at *; exact le_trans h1 h2)
      (fun a b => by simp only [Bool.or_eq_true, decide_eq_true_eq]; omega) _ |>.imp (fun h => by simpa using h)
  · exact Finset.pairwise_sort _ _
  · apply List.perm_of_nodup_nodup_toFinset_eq
    · exact (List.mergeSort_perm _ _).nodup_iff.mpr ((sortByDsaOrder_nodup f n).sublist (List.take_sublist _ _))
    · exact Finset.sort_nodup _ _
    · rw [Finset.sort_toFinset]
      ext x
      rw [List.mem_toFinset, (List.mergeSort_perm _ _).mem_iff, mem_take_sortByDsaOrder, dsaSel_mem_iff]

end K3Q

end
