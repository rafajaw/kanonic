module

public import Mathlib.Tactic
public import K3Q.Tree

/-!
# Comparison-derived hash statements

`blake3 : List UInt8 → Digest` cannot be injective on all byte lists (a 32-byte
codomain), and "there exists a collision somewhere" is already true by
cardinality. The useful statement is a collision **between the two encodings
that were compared**. This file proves exactly that for the two leaf/node
encodings. The tree disagreement is extracted in `TreeExtract.lean`, LOCATED
(`PTree.tree_eq_or_TCol`), the list root in `ListRoot.lean`
(`listRoot_eq_inputs_or_collision`), and the state root in `Commit.lean`, located
(`stateRoot_eq_or_TCol`). A form whose colliding digests are tied to nothing
(`∃ l r l' r', …`) is true of every function and is not stated anywhere. The injectivity IDEALIZATION remains only where
it is named as a hypothesis (`tree_inj`, `listRoot_inj`, `stateRoot_binds_pos`).
-/

public section

namespace K3Q

/-- A collision between two compared encodings: they differ and hash equal. -/
@[expose] def CollisionOn (a b : List UInt8) : Prop := a ≠ b ∧ blake3 a = blake3 b

/-- Equal value leaves are equal values or a collision on the two tagged leaf
encodings. -/
theorem valueLeaf_eq_or_collision {v w : List UInt8} (h : valueLeaf v = valueLeaf w) :
    v = w ∨ CollisionOn (TREE_LEAF ++ v) (TREE_LEAF ++ w) := by
  by_cases hv : v = w
  · exact Or.inl hv
  · refine Or.inr ⟨?_, ?_⟩
    · intro hc; exact hv (List.append_cancel_left hc)
    · unfold valueLeaf at h; exact h

/-- Equal inner nodes determine their children or a collision on the two
tagged node encodings. -/
theorem innerNode_eq_or_collision {l₁ r₁ l₂ r₂ : Digest}
    (h : innerNode l₁ r₁ = innerNode l₂ r₂) :
    (l₁ = l₂ ∧ r₁ = r₂) ∨
      CollisionOn (TREE_NODE ++ l₁.val ++ r₁.val) (TREE_NODE ++ l₂.val ++ r₂.val) := by
  by_cases hlr : l₁ = l₂ ∧ r₁ = r₂
  · exact Or.inl hlr
  · refine Or.inr ⟨?_, ?_⟩
    · intro heq
      rw [List.append_assoc, List.append_assoc] at heq
      have hc := List.append_cancel_left heq
      have hlen : l₁.val.length = l₂.val.length := by rw [l₁.property, l₂.property]
      obtain ⟨hl, hr⟩ := List.append_inj hc hlen
      exact hlr ⟨Subtype.ext hl, Subtype.ext hr⟩
    · unfold innerNode at h; exact h

end K3Q

end
