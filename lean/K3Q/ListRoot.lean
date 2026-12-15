module

public import Mathlib.Tactic
public import K3Q.Tree
public import K3Q.Bytes
public import K3Q.Packing
public import K3Q.Collision

/-!
# The list root binds the count (§8.3)

A list root is `blake3(tag ‖ count as u64 ‖ tree(items))`. The count is hashed
because a tree alone does not fix it. This file proves that: two lists with the
same root have the same length (`listRoot_binds_count`), and with the count
equal, `tree_inj` makes the items equal too (`listRoot_inj`).
-/

public section

namespace K3Q

/-- Tree's `u64LE` is the byte encoder's `bytesLE` at width 8. -/
theorem u64LE_eq_bytesLE (n : Nat) : u64LE n = bytesLE n 8 := by
  unfold u64LE bytesLE
  apply List.map_congr_left
  intro i _
  apply UInt8.toNat_inj.mp
  simp

/-- `u64LE` is injective below `2^64`. -/
theorem u64LE_inj {m n : Nat} (hm : m < 2 ^ 64) (hn : n < 2 ^ 64)
    (h : u64LE m = u64LE n) : m = n := by
  rw [u64LE_eq_bytesLE, u64LE_eq_bytesLE] at h
  have hh := congrArg bytesToNat h
  rw [bytesToNat_bytesLE, bytesToNat_bytesLE] at hh
  have h256 : (256 : Nat) ^ 8 = 2 ^ 64 := by norm_num
  rw [h256, Nat.mod_eq_of_lt hm, Nat.mod_eq_of_lt hn] at hh
  exact hh

/-- The tree bytes determine the tree (a digest is 32 bytes; the empty tree is
no bytes). -/
theorem treeBytes_inj {xs ys : List Digest}
    (h : (tree xs).elim [] (·.val) = (tree ys).elim [] (·.val)) :
    tree xs = tree ys := by
  generalize hx : tree xs = tx at h ⊢
  generalize hy : tree ys = ty at h ⊢
  cases tx with
  | none =>
      cases ty with
      | none => rfl
      | some d =>
          simp only [Option.elim] at h
          have h0 : d.val.length = 0 := by rw [← h]; rfl
          rw [d.property] at h0
          omega
  | some d =>
      cases ty with
      | none =>
          simp only [Option.elim] at h
          have h0 : d.val.length = 0 := by rw [h]; rfl
          rw [d.property] at h0
          omega
      | some d' =>
          simp only [Option.elim] at h
          exact congrArg some (Subtype.ext h)

/-- Two lists with the same root have the same length. -/
theorem listRoot_binds_count (hb : Function.Injective blake3) {t : List UInt8}
    {items items' : List Digest} (hm : items.length < 2 ^ 64)
    (hn : items'.length < 2 ^ 64) (h : listRoot t items = listRoot t items') :
    items.length = items'.length := by
  unfold listRoot at h
  have hh := hb h
  rw [List.append_assoc, List.append_assoc] at hh
  have hc := List.append_cancel_left hh
  have hlen8 : (u64LE items.length).length = (u64LE items'.length).length := by
    rw [u64LE_length, u64LE_length]
  obtain ⟨hc1, _⟩ := List.append_inj hc hlen8
  exact u64LE_inj hm hn hc1

/-- The list root is injective: the bytes of a list root fix the list exactly. -/
theorem listRoot_inj (hb : Function.Injective blake3) {t : List UInt8}
    {items items' : List Digest} (hm : items.length < 2 ^ 64)
    (hn : items'.length < 2 ^ 64) (h : listRoot t items = listRoot t items') :
    items = items' := by
  have hlen : items.length = items'.length := listRoot_binds_count hb hm hn h
  have htree : tree items = tree items' := by
    unfold listRoot at h
    have hh := hb h
    rw [List.append_assoc, List.append_assoc] at hh
    have hc := List.append_cancel_left hh
    have hlen8 : (u64LE items.length).length = (u64LE items'.length).length := by
      rw [u64LE_length, u64LE_length]
    obtain ⟨_, hc2⟩ := List.append_inj hc hlen8
    exact treeBytes_inj hc2
  exact tree_inj_len hb hlen htree

/-- The exact byte input a list root hashes. -/
@[expose] noncomputable def listRootInput (t : List UInt8) (items : List Digest) : List UInt8 :=
  t ++ u64LE items.length ++ (tree items).elim [] (·.val)

theorem listRoot_eq_blake3 (t : List UInt8) (items : List Digest) :
    listRoot t items = blake3 (listRootInput t items) := rfl

/-- Equal list roots are equal inputs or a collision on the two compared
inputs. This narrows the list-root gap to the tree case: if the inputs are
equal, the remaining question is a tree disagreement, which `TreeExtract.lean`
extracts unconditionally and located (`PTree.tree_eq_or_TCol`), and
`listRootInput_eq_parts` below connects. -/
theorem listRoot_eq_inputs_or_collision {t : List UInt8} {items items' : List Digest}
    (h : listRoot t items = listRoot t items') :
    listRootInput t items = listRootInput t items' ∨
      CollisionOn (listRootInput t items) (listRootInput t items') := by
  by_cases heq : listRootInput t items = listRootInput t items'
  · exact Or.inl heq
  · refine Or.inr ⟨heq, ?_⟩
    rw [listRoot_eq_blake3, listRoot_eq_blake3] at h
    exact h

/-- The two parts of a list-root input equality: the count (below `2^64`) and
the tree. -/
theorem listRootInput_eq_parts {t : List UInt8} {items items' : List Digest}
    (hm : items.length < 2 ^ 64) (hn : items'.length < 2 ^ 64)
    (h : listRootInput t items = listRootInput t items') :
    items.length = items'.length ∧ tree items = tree items' := by
  unfold listRootInput at h
  rw [List.append_assoc, List.append_assoc] at h
  have hc := List.append_cancel_left h
  have hlen8 : (u64LE items.length).length = (u64LE items'.length).length := by
    rw [u64LE_length, u64LE_length]
  obtain ⟨hc1, hc2⟩ := List.append_inj hc hlen8
  exact ⟨u64LE_inj hm hn hc1, treeBytes_inj hc2⟩

end K3Q

end
