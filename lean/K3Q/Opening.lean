module

public import Mathlib.Tactic
public import K3Q.Tree

/-!
# Openings (§8.3)

An opening of item `i` of a list of `n` nodes carries the sibling digests from the
leaf up; each step's DIRECTION is derived from the index and the count, never
carried: at a level of `m` nodes the node at `i` is a right child when `i` is odd
(its sibling on the left), a left child when `i + 1 < m` (its sibling on the
right), and otherwise the promoted odd last node (no sibling, the step is
skipped). The next level is `(i / 2, ⌈m / 2⌉)`. A verifier requires the path's
SHAPE to be the derived one.

What is proved, with `tree` the pairing tree of `Tree.lean`:
- `pairUp_getElem`: the parent of `xs[i]` at position `i / 2` is `xs[i]` paired
  with its derived sibling, or `xs[i]` itself when promoted;
- `openRoot_complete`: the HONEST opening (`openingPath`) recomputes the tree's
  root, for every index of every non-empty list;
- `openRoot_binding`: under the one assumption of the development
  (`Function.Injective blake3`), an opening that recomputes the root opens the
  COMMITTED leaf: no other leaf at that index has an opening to the same root;
- `openRoot_length`: an accepted opening carries exactly as many siblings as the
  derived shape has non-skipped steps (`shapeSiblings`): a path of another length
  is refused.
-/

public section

namespace K3Q

noncomputable section

instance : Inhabited Digest := ⟨⟨List.replicate 32 0, by simp⟩⟩

/-- The step at index `i` of a level of `m` nodes: `some true` a right child (its
sibling on the left), `some false` a left child (its sibling on the right),
`none` the promoted odd last node. -/
@[expose] def stepDir (i m : Nat) : Option Bool :=
  if i % 2 = 1 then some true else if i + 1 < m then some false else none

/-- The number of siblings the derived shape of `(i, m)` carries. `fuel` bounds
the levels (a list of `m` nodes has fewer than `m` of them). -/
@[expose] def shapeSiblings : (fuel i m : Nat) → Nat
  | 0, _, _ => 0
  | f + 1, i, m =>
    if m ≤ 1 then 0
    else (if (stepDir i m).isSome then 1 else 0) + shapeSiblings f (i / 2) ((m + 1) / 2)

/-- Recompute the root from a leaf `cur` at `(i, m)` and its siblings, following
the DERIVED shape; `none` unless the index is inside the list (`i < m`, as the
Rust `root_from_path` refuses `index >= count`) and the siblings are exactly the
shape's. The index check holds at every level once it holds at the top. -/
@[expose] def openRoot : (fuel i m : Nat) → Digest → List Digest → Option Digest
  | 0, _, _, _, _ => none
  | f + 1, i, m, cur, sibs =>
    if m ≤ i then none
    else if m ≤ 1 then (if sibs = [] then some cur else none)
    else
      match stepDir i m, sibs with
      | some true, s :: rest => openRoot f (i / 2) ((m + 1) / 2) (innerNode s cur) rest
      | some false, s :: rest => openRoot f (i / 2) ((m + 1) / 2) (innerNode cur s) rest
      | some _, [] => none
      | none, _ => openRoot f (i / 2) ((m + 1) / 2) cur sibs

/-- **An index outside the list opens nothing** (the Rust `root_from_path` refuses `index >= count`; otherwise
item 1 of 3 would also open "as index 3"). -/
theorem openRoot_out_of_range (f i m : Nat) (cur : Digest) (sibs : List Digest) (h : m ≤ i) :
    openRoot (f + 1) i m cur sibs = none := by
  simp [openRoot, h]

/-- The honest siblings of `xs[i]`, leaf first. -/
@[expose] def openingPath : (fuel : Nat) → List Digest → Nat → List Digest
  | 0, _, _ => []
  | f + 1, xs, i =>
    if xs.length ≤ 1 then []
    else
      (if i % 2 = 1 then [xs[i - 1]!] else if i + 1 < xs.length then [xs[i + 1]!] else []) ++
        openingPath f (pairUp xs) (i / 2)

theorem tree_of_two_le {xs : List Digest} (h : 2 ≤ xs.length) : tree xs = tree (pairUp xs) := by
  match xs, h with
  | x :: y :: rest, _ => rw [tree]

/-- **The parent of `xs[i]`**: at position `i / 2` of `pairUp xs`, `xs[i]` paired
with its derived sibling, or `xs[i]` itself when it is the promoted last node. -/
theorem pairUp_getElem : ∀ (xs : List Digest) (i : Nat) (_ : i < xs.length),
    (pairUp xs)[i / 2]! =
      if i % 2 = 1 then innerNode xs[i - 1]! xs[i]!
      else if i + 1 < xs.length then innerNode xs[i]! xs[i + 1]!
      else xs[i]!
  | [], i, hi => by simp at hi
  | [x], i, hi => by
    have : i = 0 := by simp at hi; omega
    subst this
    simp [pairUp]
  | x :: y :: rest, i, hi => by
    rcases i with _ | _ | i
    · simp [pairUp]
    · simp [pairUp]
    · have hi' : i < rest.length := by simp at hi; omega
      have ih := pairUp_getElem rest i hi'
      have e1 : (i + 2) / 2 = i / 2 + 1 := by omega
      simp only [pairUp, e1, List.getElem!_cons_succ]
      have e2 : (i + 2) % 2 = i % 2 := by omega
      rw [e2, ih]
      by_cases ho : i % 2 = 1
      · have e3 : i + 2 - 1 = (i - 1) + 2 := by omega
        simp only [ho, ↓reduceIte, e3, List.getElem!_cons_succ]
      · simp only [ho, ↓reduceIte, List.length_cons]
        by_cases hn : i + 1 < rest.length
        · simp only [hn, ↓reduceIte, show i + 2 + 1 < rest.length + 1 + 1 by omega]
        · simp only [hn, ↓reduceIte, show ¬ (i + 2 + 1 < rest.length + 1 + 1) by omega]

/-- **Completeness**: the honest opening recomputes the root of every non-empty list. -/
theorem openRoot_complete : ∀ (fuel : Nat) (xs : List Digest) (i : Nat), xs.length ≤ fuel → i < xs.length →
    openRoot fuel i xs.length xs[i]! (openingPath fuel xs i) = tree xs
  | 0, xs, i, hf, hi => by omega
  | f + 1, xs, i, hf, hi => by
    by_cases hm : xs.length ≤ 1
    · have hl : xs.length = 1 := by omega
      obtain ⟨x, rfl⟩ : ∃ x, xs = [x] := List.length_eq_one_iff.mp hl
      have : i = 0 := by simp at hi; omega
      subst this
      simp [openRoot, openingPath]
    · have h2 : 2 ≤ xs.length := by omega
      have hlen := pairUp_length xs
      have ih := openRoot_complete f (pairUp xs) (i / 2) (by omega) (by omega)
      rw [hlen] at ih
      rw [tree_of_two_le h2, ← ih, pairUp_getElem xs i hi]
      have hni : ¬ xs.length ≤ i := by omega
      simp only [openRoot, openingPath, hni, hm, ↓reduceIte, stepDir]
      by_cases ho : i % 2 = 1
      · simp only [ho, ↓reduceIte, List.singleton_append]
      · simp only [ho, ↓reduceIte]
        by_cases hn : i + 1 < xs.length
        · simp only [hn, ↓reduceIte, List.singleton_append]
        · simp only [hn, ↓reduceIte, List.nil_append]

/-- **Binding**: under an injective `blake3`, an opening of index `i` that
recomputes the root of `xs` opens `xs[i]` itself. -/
theorem openRoot_binding (hb : Function.Injective blake3) :
    ∀ (fuel : Nat) (xs : List Digest) (i : Nat) (x : Digest) (sibs : List Digest),
      xs.length ≤ fuel → i < xs.length →
      openRoot fuel i xs.length x sibs = tree xs → x = xs[i]!
  | 0, xs, i, x, sibs, hf, hi, _ => by omega
  | f + 1, xs, i, x, sibs, hf, hi, h => by
    by_cases hm : xs.length ≤ 1
    · have hl : xs.length = 1 := by omega
      obtain ⟨y, rfl⟩ : ∃ y, xs = [y] := List.length_eq_one_iff.mp hl
      have : i = 0 := by simp at hi; omega
      subst this
      simp only [openRoot, List.length_singleton, le_refl, ↓reduceIte, tree_singleton,
        show ¬ (1 ≤ 0) by omega] at h
      split_ifs at h
      simpa using h
    · have h2 : 2 ≤ xs.length := by omega
      have hlen := pairUp_length xs
      have hpar := pairUp_getElem xs i hi
      rw [tree_of_two_le h2] at h
      have hni : ¬ xs.length ≤ i := by omega
      simp only [openRoot, hni, hm, ↓reduceIte] at h
      have ih := openRoot_binding hb f (pairUp xs) (i / 2)
      rw [hlen] at ih
      unfold stepDir at h
      by_cases ho : i % 2 = 1
      · simp only [ho, ↓reduceIte] at h hpar
        rcases sibs with _ | ⟨s, rest⟩
        · simp only at h
          exact absurd h.symm (tree_ne_none _ (List.ne_nil_of_length_pos (by rw [hlen]; omega)))
        · have := ih _ rest (by omega) (by omega) h
          rw [hpar] at this
          exact (innerNode_inj hb this).2
      · simp only [ho, ↓reduceIte] at h hpar
        by_cases hn : i + 1 < xs.length
        · simp only [hn, ↓reduceIte] at h hpar
          rcases sibs with _ | ⟨s, rest⟩
          · simp only at h
            exact absurd h.symm (tree_ne_none _ (List.ne_nil_of_length_pos (by rw [hlen]; omega)))
          · have := ih _ rest (by omega) (by omega) h
            rw [hpar] at this
            exact (innerNode_inj hb this).1
        · simp only [hn, ↓reduceIte] at h hpar
          have := ih _ sibs (by omega) (by omega) h
          rw [hpar] at this
          exact this

/-- **The shape**: an accepted opening carries exactly the derived number of
siblings; a path of any other length is refused. -/
theorem openRoot_length : ∀ (fuel i m : Nat) (cur : Digest) (sibs : List Digest) (r : Digest),
    openRoot fuel i m cur sibs = some r → sibs.length = shapeSiblings fuel i m
  | 0, _, _, _, _, _, h => by simp [openRoot] at h
  | f + 1, i, m, cur, sibs, r, h => by
    simp only [openRoot] at h
    simp only [shapeSiblings]
    by_cases hmi : m ≤ i
    · simp [hmi] at h
    simp only [hmi, ↓reduceIte] at h
    by_cases hm : m ≤ 1
    · simp only [hm, ↓reduceIte] at h ⊢
      split_ifs at h with hs
      simp [hs]
    · simp only [hm, ↓reduceIte] at h ⊢
      unfold stepDir at h ⊢
      by_cases ho : i % 2 = 1
      · simp only [ho, ↓reduceIte, Option.isSome_some] at h ⊢
        rcases sibs with _ | ⟨s, rest⟩
        · simp at h
        · have := openRoot_length f _ _ _ rest r h
          simp [this]; omega
      · simp only [ho, ↓reduceIte] at h ⊢
        by_cases hn : i + 1 < m
        · simp only [hn, ↓reduceIte, Option.isSome_some] at h ⊢
          rcases sibs with _ | ⟨s, rest⟩
          · simp at h
          · have := openRoot_length f _ _ _ rest r h
            simp [this]; omega
        · simp only [hn, ↓reduceIte, Option.isSome_none] at h ⊢
          have := openRoot_length f _ _ _ sibs r h
          simp [this]

end

end K3Q

end
