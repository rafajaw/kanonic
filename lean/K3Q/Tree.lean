module

public import Mathlib.Tactic
public import K3Q.Blake3Impl

public section

/-!
# The tree rules and the commitment (§8.3)

The hash is modelled as an opaque `blake3 : List UInt8 → Digest` that returns a
32-byte digest. **That it is collision resistant is the one assumption of the
whole development** (its trust base). It is not an axiom here: the
theorems that need it take `Function.Injective blake3` as an explicit
hypothesis, so the assumption is visible at every use and nothing is proved
from a hidden axiom.

A `Digest` is a byte list of length 32 (a subtype, so equality is byte
equality). The four rules of §8.3 are defined literally: a value leaf, an inner
node, the left-to-right pairing tree with an odd last node promoted unchanged,
a record root and a list root whose count is hashed.
-/

namespace K3Q

noncomputable section

/-- A digest: 32 bytes. The subtype makes two digests equal exactly when their
bytes are equal. -/
@[expose] def Digest : Type := { b : List UInt8 // b.length = 32 }

instance : Nonempty Digest := ⟨⟨List.replicate 32 0, by simp⟩⟩

/-- An implementation of BLAKE3's hash mode (`K3Q/Blake3Impl.lean`, checked against the
official vectors by `conformance/Blake3Vectors.lean`), for EVALUATION only: it is
attached below by `@[implemented_by]`, which the kernel never unfolds, so no proof can
use it and nothing proved depends on it. -/
def blake3Impl (bs : List UInt8) : Digest :=
  let h := Blake3Impl.hash bs
  if hh : h.length = 32 then ⟨h, hh⟩ else ⟨List.replicate 32 0, by simp⟩

/-- The hash. Opaque: its only assumed property is injectivity (collision
resistance), named at each theorem that uses it. (`implemented_by` gives the
conformance files a real BLAKE3 to evaluate the commitment definitions with; proofs
see only the opaque.) -/
@[implemented_by blake3Impl] opaque blake3 : List UInt8 → Digest

/-- A domain tag as its ASCII bytes. -/
@[expose] def tag (s : String) : List UInt8 := s.toUTF8.toList

@[expose] def TREE_LEAF : List UInt8 := tag "kanonic:k3q:tree-leaf:v1"
@[expose] def TREE_NODE : List UInt8 := tag "kanonic:k3q:tree-node:v1"

/-- A value leaf: `blake3(TREE_LEAF ‖ value bytes)`. -/
@[expose] def valueLeaf (v : List UInt8) : Digest := blake3 (TREE_LEAF ++ v)

/-- An inner node: `blake3(TREE_NODE ‖ left ‖ right)`. -/
@[expose] def innerNode (l r : Digest) : Digest := blake3 (TREE_NODE ++ l.val ++ r.val)

/-- The pairing step: consecutive nodes are paired left to right, and an odd
last node is promoted unchanged. -/
@[expose] def pairUp : List Digest → List Digest
  | [] => []
  | [x] => [x]
  | x :: y :: rest => innerNode x y :: pairUp rest

/-- The pairing step doubles as a length measure: it halves the list (rounding
up). -/
theorem pairUp_length : ∀ (xs : List Digest), (pairUp xs).length = (xs.length + 1) / 2
  | [] => by simp [pairUp]
  | [_] => by simp [pairUp]
  | x :: y :: rest => by
      simp only [pairUp, List.length_cons]
      rw [pairUp_length rest]
      omega

theorem pairUp_length_lt {xs : List Digest} (h : 2 ≤ xs.length) :
    (pairUp xs).length < xs.length := by
  rw [pairUp_length]
  omega

/-- The tree of a list of nodes, by repeated pairing. `none` is the empty
list's (the spec defines no tree for it; `listRoot` handles it separately).

Defined by well-founded recursion on the length so that the equation
`tree (x :: y :: rest) = tree (pairUp (x :: y :: rest))` is a rewriting rule:
that is what the injectivity proof inducts on. -/
@[expose] def tree : List Digest → Option Digest
  | [] => none
  | [x] => some x
  | x :: y :: rest => tree (pairUp (x :: y :: rest))
termination_by xs => xs.length
decreasing_by
  exact pairUp_length_lt (by simp)

@[expose] def recordRoot (t : List UInt8) (fields : List Digest) : Digest :=
  blake3 (t ++ (tree fields).elim [] (·.val))

/-- `u64LE n`: `n` as the 8 little-endian bytes the spec hashes. -/
@[expose] def u64LE (n : Nat) : List UInt8 :=
  (List.range 8).map (fun i => UInt8.ofNat (n / 256 ^ i))

/-- A list root: `blake3(tag ‖ count as u64 ‖ tree(items))`, and
`blake3(tag ‖ 0)` for the empty list. The two agree because the empty tree is
no bytes. -/
@[expose] def listRoot (t : List UInt8) (items : List Digest) : Digest :=
  blake3 (t ++ u64LE items.length ++ (tree items).elim [] (·.val))

theorem u64LE_length (n : Nat) : (u64LE n).length = 8 := by
  simp [u64LE]

@[simp] theorem tree_nil : tree [] = none := by simp [tree]
@[simp] theorem tree_singleton (x : Digest) : tree [x] = some x := by simp [tree]
@[simp] theorem tree_pair (x y : Digest) : tree [x, y] = some (innerNode x y) := by
  simp [tree, pairUp]
@[simp] theorem tree_three (x y z : Digest) :
    tree [x, y, z] = some (innerNode (innerNode x y) z) := by
  simp [tree, pairUp]

/-- The empty list's root hashes the count, not a tree. -/
@[simp] theorem listRoot_nil (t : List UInt8) :
    listRoot t [] = blake3 (t ++ u64LE 0) := by
  simp [listRoot]

/-- A value leaf is injective under collision resistance. -/
theorem valueLeaf_injective (hb : Function.Injective blake3) :
    Function.Injective valueLeaf := by
  intro a b h
  unfold valueLeaf at h
  exact List.append_cancel_left (hb h)

/-- An inner node determines its two children under collision resistance: the
left child's fixed 32-byte width is what lets the concatenation be split. -/
theorem innerNode_inj (hb : Function.Injective blake3) {l₁ r₁ l₂ r₂ : Digest}
    (h : innerNode l₁ r₁ = innerNode l₂ r₂) : l₁ = l₂ ∧ r₁ = r₂ := by
  unfold innerNode at h
  have hh : TREE_NODE ++ l₁.val ++ r₁.val = TREE_NODE ++ l₂.val ++ r₂.val := hb h
  rw [List.append_assoc, List.append_assoc] at hh
  have hc : l₁.val ++ r₁.val = l₂.val ++ r₂.val := List.append_cancel_left hh
  have hlen : l₁.val.length = l₂.val.length := by rw [l₁.property, l₂.property]
  have ⟨hleft, hright⟩ := List.append_inj hc hlen
  exact ⟨Subtype.ext hleft, Subtype.ext hright⟩

end

/-- The pairing step is injective on equal-length lists: from the pair list's
equality the individual pairs are recovered by `innerNode_inj`. -/
theorem pairUp_inj (hb : Function.Injective blake3) :
    ∀ {xs ys : List Digest}, pairUp xs = pairUp ys → xs.length = ys.length → xs = ys
  | [], [], _, _ => rfl
  | [], _ :: _, _, hlen => by simp at hlen
  | _ :: _, [], _, hlen => by simp at hlen
  | [x], [y], h, _ => by
      have hxy : x = y := by simpa [pairUp] using h
      subst hxy; rfl
  | [x], _ :: _ :: _, _, hlen => by simp at hlen
  | _ :: _ :: _, [z], _, hlen => by simp at hlen
  | x :: y :: rest, a :: b :: rest', h, hlen => by
      have h' := h
      simp only [pairUp, List.cons.injEq] at h'
      obtain ⟨hxy, hpr⟩ := h'
      have hlen' : rest.length = rest'.length := by simpa using hlen
      obtain ⟨hx, hy⟩ := innerNode_inj hb hxy
      have hrest : rest = rest' := pairUp_inj hb hpr hlen'
      subst hx; subst hy; subst hrest; rfl

/-- The tree root is injective on equal-length lists under collision resistance:
a digest changes when anything under it changes. -/
theorem tree_inj (hb : Function.Injective blake3) :
    ∀ (n : Nat) (xs ys : List Digest), xs.length = n → ys.length = n →
      tree xs = tree ys → xs = ys := by
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro xs ys hx hy h
    cases n with
    | zero =>
        have hx0 : xs = [] := List.length_eq_zero_iff.mp (by omega)
        have hy0 : ys = [] := List.length_eq_zero_iff.mp (by omega)
        subst hx0; subst hy0; rfl
    | succ k =>
        cases xs with
        | nil => simp at hx
        | cons x xs =>
            cases xs with
            | nil =>
                have hk : k = 0 := by simpa using hx
                subst hk
                cases ys with
                | nil => simp at hy
                | cons y ys =>
                    cases ys with
                    | nil =>
                        have hxy : x = y := by
                          have hh := h
                          simp at hh
                          simpa using hh
                        subst hxy; rfl
                    | cons z zs =>
                        simp at hx hy
            | cons y rest =>
                cases ys with
                | nil => simp at hy
                | cons a ys =>
                    cases ys with
                    | nil =>
                        simp at hx hy
                        omega
                    | cons b rest' =>
                        have h' := h
                        simp only [tree] at h'
                        have hlen' : (pairUp (x :: y :: rest)).length =
                                     (pairUp (a :: b :: rest')).length := by
                          rw [pairUp_length, pairUp_length, hx, hy]
                        have hl : (pairUp (x :: y :: rest)).length <
                                  (x :: y :: rest).length :=
                          pairUp_length_lt (by simp)
                        have hlt : (pairUp (x :: y :: rest)).length < k + 1 := by omega
                        have hp := ih _ hlt (pairUp (x :: y :: rest))
                            (pairUp (a :: b :: rest')) rfl hlen'.symm h'
                        have hlen0 : (x :: y :: rest).length = (a :: b :: rest').length := by
                          rw [hx, hy]
                        exact pairUp_inj hb hp hlen0

/-- The corollary used at a call site: equal-length lists with equal tree roots
are the same list. (The length is what `listRoot` hashes, so a list root binds
both the items and their count; this theorem is the items half.) -/
theorem tree_inj_len (hb : Function.Injective blake3) {xs ys : List Digest}
    (hlen : xs.length = ys.length) (h : tree xs = tree ys) : xs = ys :=
  tree_inj hb xs.length xs ys rfl hlen.symm h

/-- A nonempty list has a tree (the recursion reaches a singleton). -/
theorem tree_ne_none_aux : ∀ (n : Nat) (xs : List Digest), xs.length = n → xs ≠ [] →
    tree xs ≠ none := by
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro xs hlen hne
    match xs with
    | [] => exact absurd rfl hne
    | [x] => simp
    | x :: y :: rest =>
        rw [show tree (x :: y :: rest) = tree (pairUp (x :: y :: rest)) by rw [tree.eq_3]]
        have hlt : (pairUp (x :: y :: rest)).length < n := by
          rw [← hlen]
          exact pairUp_length_lt (xs := x :: y :: rest) (by simp)
        apply ih (pairUp (x :: y :: rest)).length hlt (pairUp (x :: y :: rest)) rfl
        intro hp
        have h0 : (pairUp (x :: y :: rest)).length = 0 := by rw [hp]; rfl
        have hpos : 0 < (pairUp (x :: y :: rest)).length := by
          rw [pairUp_length]
          exact Nat.div_pos (by simp) (by norm_num)
        omega

theorem tree_ne_none (xs : List Digest) (h : xs ≠ []) : tree xs ≠ none :=
  tree_ne_none_aux xs.length xs rfl h

end K3Q

end
