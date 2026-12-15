module

public import Mathlib.Tactic
public import K3Q.Tree
public import K3Q.ListRoot
public import K3Q.TreeExtract

/-!
# The commitment roots (§8.3–§8.5)

The state, start, request, post and derived roots, built from the tree rules.
The theorem here is the one the claim relies on for its schedule: the state
root binds the position counter — two states of different positions in
`[0, 2^64)` have different roots, under the collision-resistance idealization
(`Function.Injective blake3`) and the bounded `u64LE_inj`.

The comparison-derived collision statements cover the leaf and inner-node
levels (`Collision.lean`), the list-root **input** (`listRoot_eq_inputs_or_
collision`), the whole tree, located (`TreeExtract.tree_eq_or_TCol`), and the
state, located (`stateRoot_eq_or_TCol`, via `StateCmpLocated`). The tree/list/
state injectivity theorems remain conditional on the idealization.
-/

public section

noncomputable section

namespace K3Q

/-! ## The domain tags (§12) -/

def STATE : List UInt8 := tag "kanonic:k3q:state:v1"
def LAYER_STATES : List UInt8 := tag "kanonic:k3q:layer-states:v1"
def KDA_LAYER_STATE : List UInt8 := tag "kanonic:k3q:kda-layer-state:v1"
def KDA_HEADS : List UInt8 := tag "kanonic:k3q:kda-heads:v1"
def CONV_WINDOWS : List UInt8 := tag "kanonic:k3q:conv-windows:v1"
def MLA_LAYER_STATE : List UInt8 := tag "kanonic:k3q:mla-layer-state:v1"
def MLA_CACHE : List UInt8 := tag "kanonic:k3q:mla-cache:v1"
def TRACE : List UInt8 := tag "kanonic:k3q:trace:v1"
def LAYER_TRACES : List UInt8 := tag "kanonic:k3q:layer-traces:v1"
def LAYER_TRACE : List UInt8 := tag "kanonic:k3q:layer-trace:v1"
def START : List UInt8 := tag "kanonic:k3q:start:v1"
def TOKENS : List UInt8 := tag "kanonic:k3q:tokens:v1"
def INFERENCE_REQUEST : List UInt8 := tag "kanonic:k3q:inference-request:v1"
def TRENCH_POST : List UInt8 := tag "kanonic:k3q:trench-post:v1"
def TRENCH_POSTS : List UInt8 := tag "kanonic:k3q:trench-posts:v1"

/-! ## The layer and state roots (§8.3) -/

/-- A KDA layer's state record: its per-head matrices and its convolution
windows, each a list of value leaves. -/
@[expose] def kdaLayerRoot (heads windows : List Digest) : Digest :=
  recordRoot KDA_LAYER_STATE [listRoot KDA_HEADS heads, listRoot CONV_WINDOWS windows]

/-- An MLA layer's state record: its cache, one value leaf per cached position. -/
@[expose] def mlaLayerRoot (cache : List Digest) : Digest :=
  recordRoot MLA_LAYER_STATE [listRoot MLA_CACHE cache]

/-- The state record: `pos` and the layers in model order. -/
@[expose] def stateRoot (pos : Nat) (layers : List Digest) : Digest :=
  recordRoot STATE [valueLeaf (u64LE pos), listRoot LAYER_STATES layers]

/-- The state root binds the position counter: a different `pos` gives a
different root (with the same layers). -/
theorem stateRoot_binds_pos (hb : Function.Injective blake3) {p p' : Nat} {ls : List Digest}
    (hp : p < 2 ^ 64) (hp' : p' < 2 ^ 64)
    (h : stateRoot p ls = stateRoot p' ls) : p = p' := by
  unfold stateRoot at h
  simp only [recordRoot, tree_pair] at h
  have hh : STATE ++ (innerNode (valueLeaf (u64LE p)) (listRoot LAYER_STATES ls)).val
          = STATE ++ (innerNode (valueLeaf (u64LE p')) (listRoot LAYER_STATES ls)).val :=
    hb h
  have hc := List.append_cancel_left hh
  obtain ⟨hleft, _hr⟩ := innerNode_inj hb (Subtype.ext hc)
  exact u64LE_inj hp hp' (valueLeaf_injective hb hleft)

/-! ## The trace, start and request roots -/

/-- A trace root: `v_0` and the layer records `(m_l, v_{l+1})`. -/
@[expose] def traceRoot (v0 : Digest) (layerTraces : List Digest) : Digest :=
  recordRoot TRACE [v0, listRoot LAYER_TRACES layerTraces]

/-- A start: the spec root, the model root and the start state's root. -/
@[expose] def startRoot (spec model state : Digest) : Digest :=
  recordRoot START [spec, model, state]

/-- A 32-byte client nonce (the request's `client_nonce`, §7.1). -/
@[expose] def Nonce32 : Type := { b : List UInt8 // b.length = 32 }

/-- An inference request (§8.4). The fields are in the spec's order; the token
list is a list root (so its count is bound), and the nonce is a 32-byte value
leaf. -/
@[expose] def requestRoot (start : Digest) (input : List Digest) (maxOut temperature topP : Nat)
    (nonce : Nonce32) (K : Nat) : Digest :=
  recordRoot INFERENCE_REQUEST
    [start, listRoot TOKENS input, valueLeaf (u64LE maxOut),
     valueLeaf (u64LE temperature), valueLeaf (u64LE topP), valueLeaf nonce.val, valueLeaf (u64LE K)]

/-! ## The posts (§8.5) -/

/-- A post's root: `(j, ids_j, ops_root_j)`. -/
@[expose] def postRoot (j : Nat) (ids : List Digest) (ops : Digest) : Digest :=
  recordRoot TRENCH_POST [valueLeaf (u64LE j), listRoot TOKENS ids, ops]

/-- The root derived over a prefix of the posts (never posted): the request
root and post roots `1 … j`, as one list. -/
@[expose] def derivedRoot (request : Digest) (posts : List Digest) : Digest :=
  listRoot TRENCH_POSTS (request :: posts)

/-- The compared encodings of a state-root comparison, LOCATED: the two record
inputs, the two inner-node inputs, the two position leaves, the two layer-list
inputs, or, where the layer trees disagree, the `TCol` relation on the trees the
two layer lists build, so the node that carries the collision is part of the
statement. (A digest-only fifth disjunct, `∃ l r l' r', CollisionOn (TREE_NODE ‖ l
‖ r) …`, holds of every function by pigeonhole, so it is not stated.) -/
@[expose] def StateCmpLocated (p p' : Nat) (ls ls' : List Digest) : Prop :=
  CollisionOn (STATE ++ (innerNode (valueLeaf (u64LE p)) (listRoot LAYER_STATES ls)).val)
              (STATE ++ (innerNode (valueLeaf (u64LE p')) (listRoot LAYER_STATES ls')).val)
  ∨ CollisionOn (TREE_NODE ++ (valueLeaf (u64LE p)).val ++ (listRoot LAYER_STATES ls).val)
                (TREE_NODE ++ (valueLeaf (u64LE p')).val ++ (listRoot LAYER_STATES ls').val)
  ∨ CollisionOn (TREE_LEAF ++ u64LE p) (TREE_LEAF ++ u64LE p')
  ∨ CollisionOn (listRootInput LAYER_STATES ls) (listRootInput LAYER_STATES ls')
  ∨ (∃ (t u : PTree), PTree.toTree ls = some t ∧ PTree.toTree ls' = some u ∧
      PTree.SameShape t u ∧ PTree.root t = PTree.root u ∧ t ≠ u ∧ PTree.TCol t u)

/-- The state root's comparison-derived statement, LOCATED: equal roots on
different states of positions in `[0, 2^64)` and layer counts below `2^64`
expose a collision on two compared encodings — and, where the layer trees
disagree, the `TCol` node itself — with the witnesses derived from the
equality. -/
theorem stateRoot_eq_or_TCol {p p' : Nat} {ls ls' : List Digest}
    (hp : p < 2 ^ 64) (hp' : p' < 2 ^ 64)
    (hls : ls.length < 2 ^ 64) (hls' : ls'.length < 2 ^ 64)
    (h : stateRoot p ls = stateRoot p' ls')
    (hne : (p, ls) ≠ (p', ls')) : StateCmpLocated p p' ls ls' := by
  unfold stateRoot at h
  simp only [recordRoot, tree_pair] at h
  set i1 := innerNode (valueLeaf (u64LE p)) (listRoot LAYER_STATES ls) with hi1
  set i2 := innerNode (valueLeaf (u64LE p')) (listRoot LAYER_STATES ls') with hi2
  by_cases hii : i1 = i2
  · rcases innerNode_eq_or_collision hii with ⟨hvl, hlr⟩ | hcol
    · rcases valueLeaf_eq_or_collision hvl with huu | hcolL
      · have hpp : p = p' := u64LE_inj hp hp' huu
        subst hpp
        have hll : ls ≠ ls' := by
          intro hlsame
          exact hne (by simp [hlsame])
        rcases listRoot_eq_inputs_or_collision hlr with hin | hcolLL
        · obtain ⟨hlen, htree⟩ := listRootInput_eq_parts hls hls' hin
          have hcolT := PTree.tree_eq_or_TCol hlen htree hll
          exact Or.inr (Or.inr (Or.inr (Or.inr hcolT)))
        · exact Or.inr (Or.inr (Or.inr (Or.inl hcolLL)))
      · exact Or.inr (Or.inr (Or.inl hcolL))
    · exact Or.inr (Or.inl hcol)
  · left
    refine ⟨?_, ?_⟩
    · intro hc
      apply hii
      exact Subtype.ext (List.append_cancel_left hc)
    · exact h

end K3Q

end

end
