module

public import Mathlib.Tactic
public import K3Q.Tree
public import K3Q.Collision

/-!
# Extracting a collision from a tree disagreement

The pairing tree is built as an explicit binary tree, so a disagreement has a
path: two subtrees whose roots differ but whose parent roots agree. At the first
such node the two `innerNode` calls hash distinct child pairs to the same
digest — a collision on the two encodings compared.

`root_eq_or_TCol` is that path argument; `TCol` names the node. (A "digest-only"
form, `∃ l r l' r', CollisionOn (TREE_NODE ‖ l ‖ r) (TREE_NODE ‖ l' ‖ r')`, with
the four digests tied to nothing, holds of EVERY function from 64 bytes to 32 by
pigeonhole, so it states nothing: it was removed. The located
`TCol` is the statement.)
-/

public section

noncomputable section

namespace K3Q

/-- The pairing tree of a list: a leaf is a digest, a node an inner node. -/
inductive PTree where
  | leaf : Digest → PTree
  | node : PTree → PTree → PTree

namespace PTree

/-- The root digest. -/
noncomputable def root : PTree → Digest
  | leaf d => d
  | node l r => innerNode (root l) (root r)

/-- Two trees have the same shape (equal-length lists build the same shape). -/
inductive SameShape : PTree → PTree → Prop
  | leaf (a b : Digest) : SameShape (leaf a) (leaf b)
  | node {l r l' r'} : SameShape l l' → SameShape r r' →
      SameShape (node l r) (node l' r')

/-- A collision located by the descent: a node whose two children's roots are
different pairs with equal `innerNode` digests, or such a node deeper. -/
inductive TCol : PTree → PTree → Prop
  | node {l r l' r'} :
      root (node l r) = root (node l' r') →
      (root l, root r) ≠ (root l', root r') →
      TCol (node l r) (node l' r')
  | left {l r l' r'} : TCol l l' → TCol (node l r) (node l' r')
  | right {l r l' r'} : TCol r r' → TCol (node l r) (node l' r')

/-- The path argument: same shape and equal roots, but different trees, expose a
node whose children are distinct pairs with equal inner-node digests. -/
theorem root_eq_or_TCol {t u : PTree} (hs : SameShape t u) (h : root t = root u)
    (hne : t ≠ u) : TCol t u := by
  revert h hne
  induction hs with
  | leaf a b =>
      intro h hne
      simp only [root] at h
      subst h
      exact absurd rfl hne
  | @node l r l' r' hsL hsR ihL ihR =>
      intro h hne
      by_cases hpair : (root l, root r) = (root l', root r')
      · have hl : root l = root l' := congrArg Prod.fst hpair
        have hr : root r = root r' := congrArg Prod.snd hpair
        by_cases hll : l = l'
        · subst hll
          have hrr : r ≠ r' := by
            intro hrr; exact hne (by rw [hrr])
          exact TCol.right (ihR hr hrr)
        · exact TCol.left (ihL hl hll)
      · exact TCol.node h hpair

/-- The pairing step on trees. -/
def pairUpT : List PTree → List PTree
  | [] => []
  | [x] => [x]
  | x :: y :: rest => node x y :: pairUpT rest

theorem pairUpT_length : ∀ (ts : List PTree), (pairUpT ts).length = (ts.length + 1) / 2
  | [] => rfl
  | [_] => by simp [pairUpT]
  | x :: y :: rest => by
      simp only [pairUpT, List.length_cons]
      rw [pairUpT_length rest]
      omega

theorem pairUpT_length_lt {ts : List PTree} (h : 2 ≤ ts.length) :
    (pairUpT ts).length < ts.length := by
  rw [pairUpT_length]
  omega

/-- Fuel version of the tree builder. -/
def mkTreeF : Nat → List PTree → Option PTree
  | 0, _ => none
  | _ + 1, [] => none
  | _ + 1, [x] => some x
  | n + 1, xs => mkTreeF n (pairUpT xs)

/-- The tree of a list of digests, by the same pairing as `tree`. -/
def toTree (xs : List Digest) : Option PTree := mkTreeF xs.length (xs.map leaf)

/-- Fuel version of the digest tree, for the correspondence proof. -/
def treeF : Nat → List Digest → Option Digest
  | 0, _ => none
  | _ + 1, [] => none
  | _ + 1, [x] => some x
  | n + 1, xs => treeF n (pairUp xs)

theorem pairUpT_map_root : ∀ (ts : List PTree),
    (pairUpT ts).map root = pairUp (ts.map root)
  | [] => rfl
  | [x] => rfl
  | x :: y :: rest => by
      show root (node x y) :: List.map root (pairUpT rest) =
        innerNode (root x) (root y) :: pairUp (List.map root rest)
      rw [pairUpT_map_root rest]
      rfl

theorem mkTreeF_map_root (n : Nat) (ts : List PTree) :
    (mkTreeF n ts).map root = treeF n (ts.map root) := by
  induction n generalizing ts with
  | zero => rfl
  | succ n ih =>
      cases ts with
      | nil => rfl
      | cons x ts =>
          cases ts with
          | nil => rfl
          | cons y rest =>
              show (mkTreeF n (pairUpT (x :: y :: rest))).map root =
                treeF (n + 1) (List.map root (x :: y :: rest))
              rw [ih (pairUpT (x :: y :: rest)), pairUpT_map_root]
              simp only [List.map_cons]
              rfl

theorem treeF_eq_tree {n : Nat} {xs : List Digest} (h : xs.length ≤ n) :
    treeF n xs = tree xs := by
  induction n generalizing xs with
  | zero =>
      have : xs = [] := List.length_eq_zero_iff.mp (by omega)
      subst this; simp [treeF]
  | succ n ih =>
      cases xs with
      | nil => simp [treeF]
      | cons x xs =>
          cases xs with
          | nil => simp [treeF]
          | cons y rest =>
              have hpair : (pairUp (x :: y :: rest)).length ≤ n := by
                have := pairUp_length_lt (xs := x :: y :: rest) (by simp)
                omega
              simp only [treeF]
              rw [ih hpair, tree.eq_3]

/-- The tree of a list has the list's root. -/
theorem toTree_root (xs : List Digest) :
    (toTree xs).map root = tree xs := by
  unfold toTree
  rw [mkTreeF_map_root]
  have hmap : List.map root (List.map leaf xs) = xs := by
    induction xs with
    | nil => rfl
    | cons x xs ih => simp [root, ih]
  rw [hmap]
  exact treeF_eq_tree (le_refl _)

/-- Pairwise same shape of two lists of trees. Mismatched lengths are `True`
(they are excluded where used by a length equality). -/
def PairwiseSame : List PTree → List PTree → Prop
  | [], [] => True
  | [], _ :: _ => True
  | _ :: _, [] => True
  | x :: ts, y :: us => SameShape x y ∧ PairwiseSame ts us

theorem pairwiseSame_pairUpT : ∀ {ts us : List PTree}, ts.length = us.length →
    PairwiseSame ts us → PairwiseSame (pairUpT ts) (pairUpT us)
  | [], [], _, _ => trivial
  | [], _ :: _, hlen, _ => by simp at hlen
  | _ :: _, [], hlen, _ => by simp at hlen
  | [_], [_], _, h => by simpa [pairUpT] using h
  | [_], _ :: _ :: _, hlen, _ => by simp at hlen
  | _ :: _ :: _, [_], hlen, _ => by simp at hlen
  | x :: y :: ts, a :: b :: us, hlen, h => by
      have hlen' : ts.length = us.length := by simpa using hlen
      obtain ⟨hxa, hrest⟩ := h
      obtain ⟨hyb, hts⟩ := hrest
      simpa [pairUpT] using
        (show PairwiseSame (node x y :: pairUpT ts) (node a b :: pairUpT us) from
          ⟨SameShape.node hxa hyb, pairwiseSame_pairUpT hlen' hts⟩)

theorem mkTreeF_sameShape_gen : ∀ (n : Nat) (ts us : List PTree),
    ts.length = us.length → ts.length ≤ n → PairwiseSame ts us →
    ∀ {t u}, mkTreeF n ts = some t → mkTreeF n us = some u → SameShape t u := by
  intro n
  induction n with
  | zero =>
      intro ts us hlen hle hpair t u ht hu
      have : ts = [] := List.length_eq_zero_iff.mp (Nat.eq_zero_of_le_zero hle)
      subst this; simp [mkTreeF] at ht
  | succ n ih =>
      intro ts us hlen hle hpair t u ht hu
      cases ts with
      | nil =>
          have : us = [] := List.length_eq_zero_iff.mp (by simpa using hlen.symm)
          subst this; simp [mkTreeF] at ht
      | cons x ts =>
          cases ts with
          | nil =>
              have hus : us.length = 1 := by simpa using hlen.symm
              cases us with
              | nil => simp at hus
              | cons y us =>
                  cases us with
                  | nil =>
                      simp only [mkTreeF, Option.some.injEq] at ht hu
                      subst ht; subst hu
                      exact hpair.1
                  | cons z zs => simp at hus
          | cons y rest =>
              cases us with
              | nil => simp at hlen
              | cons a us =>
                  cases us with
                  | nil => simp at hlen
                  | cons b rest' =>
                      have hlen' : (pairUpT (x :: y :: rest)).length =
                          (pairUpT (a :: b :: rest')).length := by
                        rw [pairUpT_length, pairUpT_length]
                        omega
                      have hle' : (pairUpT (x :: y :: rest)).length ≤ n := by
                        have hlt := pairUpT_length_lt (ts := x :: y :: rest) (by simp)
                        omega
                      have htail : rest.length = rest'.length := by simpa using hlen
                      have hpair' : PairwiseSame (pairUpT (x :: y :: rest))
                          (pairUpT (a :: b :: rest')) := pairwiseSame_pairUpT hlen hpair
                      simp only [mkTreeF] at ht hu
                      exact ih _ _ hlen' hle' hpair' ht hu

theorem pairwiseSame_map_leaf : ∀ (xs ys : List Digest), xs.length = ys.length →
    PairwiseSame (xs.map leaf) (ys.map leaf)
  | [], [], _ => trivial
  | [], _ :: _, h => by simp at h
  | _ :: _, [], h => by simp at h
  | x :: xs, y :: ys, h => by
      have hlen : xs.length = ys.length := by simpa using h
      exact ⟨SameShape.leaf x y, pairwiseSame_map_leaf xs ys hlen⟩

theorem toTree_sameShape {xs ys : List Digest} (hlen : xs.length = ys.length)
    {t u : PTree} (ht : toTree xs = some t) (hu : toTree ys = some u) : SameShape t u := by
  unfold toTree at ht hu
  rw [← hlen] at hu
  exact mkTreeF_sameShape_gen _ _ _ (by simpa using hlen) (by simp)
    (pairwiseSame_map_leaf xs ys hlen) ht hu

/-- The leaf sequence of a tree. -/
def leaves : PTree → List Digest
  | leaf d => [d]
  | node l r => leaves l ++ leaves r

def leavesList (ts : List PTree) : List Digest := ts.flatMap leaves

theorem leavesList_pairUpT : ∀ (ts : List PTree),
    leavesList (pairUpT ts) = leavesList ts
  | [] => rfl
  | [x] => rfl
  | x :: y :: rest => by
      show (leaves x ++ leaves y) ++ leavesList (pairUpT rest) =
        leaves x ++ (leaves y ++ leavesList rest)
      rw [leavesList_pairUpT rest, List.append_assoc]

theorem leaves_mkTreeF : ∀ (n : Nat) (ts : List PTree), ts.length ≤ n →
    (mkTreeF n ts).elim [] leaves = leavesList ts := by
  intro n
  induction n with
  | zero =>
      intro ts h
      have : ts = [] := List.length_eq_zero_iff.mp (Nat.eq_zero_of_le_zero h)
      subst this; simp [mkTreeF, leavesList]
  | succ n ih =>
      intro ts h
      cases ts with
      | nil => simp [mkTreeF, leavesList]
      | cons x ts =>
          cases ts with
          | nil => simp [mkTreeF, leavesList]
          | cons y rest =>
              have hpair : (pairUpT (x :: y :: rest)).length ≤ n := by
                have hlt := pairUpT_length_lt (ts := x :: y :: rest) (by simp)
                have := lt_of_lt_of_le hlt h
                omega
              simp only [mkTreeF]
              rw [ih _ hpair, leavesList_pairUpT]

theorem leavesList_map_leaf (xs : List Digest) : leavesList (xs.map leaf) = xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
      show leaves (leaf x) ++ leavesList (xs.map leaf) = x :: xs
      simp only [leaves, List.singleton_append]
      rw [ih]

theorem leaves_toTree (xs : List Digest) : (toTree xs).elim [] leaves = xs := by
  unfold toTree
  exact (leaves_mkTreeF xs.length (List.map leaf xs) (by simp)).trans (leavesList_map_leaf xs)

theorem toTree_inj {xs ys : List Digest} (h : toTree xs = toTree ys) : xs = ys := by
  have hh := congrArg (fun o => o.elim [] leaves) h
  simpa [leaves_toTree] using hh

theorem mkTreeF_some_of_ne_nil : ∀ (n : Nat) (ts : List PTree), ts ≠ [] → ts.length ≤ n →
    ∃ t, mkTreeF n ts = some t := by
  intro n
  induction n with
  | zero =>
      intro ts hne hle
      have : ts = [] := List.length_eq_zero_iff.mp (Nat.eq_zero_of_le_zero hle)
      exact absurd this hne
  | succ n ih =>
      intro ts hne hle
      cases ts with
      | nil => exact absurd rfl hne
      | cons x ts =>
          cases ts with
          | nil => exact ⟨x, rfl⟩
          | cons y rest =>
              have hlt := pairUpT_length_lt (ts := x :: y :: rest) (by simp)
              have hpair : (pairUpT (x :: y :: rest)).length ≤ n := by
                have := lt_of_lt_of_le hlt hle
                omega
              have hne' : pairUpT (x :: y :: rest) ≠ [] := by
                intro hp
                have h0 : (pairUpT (x :: y :: rest)).length = 0 := by rw [hp]; rfl
                have hpos : 0 < (pairUpT (x :: y :: rest)).length := by
                  rw [pairUpT_length]
                  exact Nat.div_pos (by simp) (by norm_num)
                omega
              obtain ⟨t, ht⟩ := ih (pairUpT (x :: y :: rest)) hne' hpair
              exact ⟨t, by simp only [mkTreeF]; exact ht⟩

theorem toTree_some {xs : List Digest} (h : xs ≠ []) : ∃ t, toTree xs = some t := by
  unfold toTree
  have hne : xs.map leaf ≠ [] := by simpa using h
  exact mkTreeF_some_of_ne_nil _ _ hne (by simp)

/-- The comparison-derived tree theorem, **located**: equal roots on equal-length
lists, with different lists, give the two pairing trees the lists build, the
shape they share, and a `TCol` on them — an explicit node whose two children's
roots are distinct pairs with equal `TREE_NODE` digests, or such a node deeper.
This is the statement: the node that carries the collision is part of it. -/
theorem tree_eq_or_TCol {xs ys : List Digest} (hlen : xs.length = ys.length)
    (h : tree xs = tree ys) (hne : xs ≠ ys) :
    ∃ (t u : PTree), toTree xs = some t ∧ toTree ys = some u ∧ SameShape t u ∧
      root t = root u ∧ t ≠ u ∧ TCol t u := by
  have hys : ys ≠ [] := by
    intro h0
    have : xs = [] := List.length_eq_zero_iff.mp (by simpa [h0] using hlen)
    exact hne (by rw [this, h0])
  have hxs : xs ≠ [] := by
    intro h0
    have : ys = [] := List.length_eq_zero_iff.mp (by simpa [h0] using hlen.symm)
    exact hys this
  obtain ⟨t, ht⟩ := toTree_some hxs
  obtain ⟨u, hu⟩ := toTree_some hys
  have hshape := toTree_sameShape hlen ht hu
  have htne : t ≠ u := by
    intro htu
    exact hne (toTree_inj (by rw [ht, hu, htu]))
  have hroot : root t = root u := by
    have h1 : some (root t) = tree xs := by
      have := toTree_root xs
      rw [ht] at this
      simpa using this
    have h2 : some (root u) = tree ys := by
      have := toTree_root ys
      rw [hu] at this
      simpa using this
    rw [← h1, ← h2] at h
    exact Option.some.inj h
  exact ⟨t, u, ht, hu, hshape, hroot, htne, root_eq_or_TCol hshape hroot htne⟩

end PTree

end K3Q

end

end
