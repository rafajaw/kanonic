module

public import Mathlib.Tactic
public import K3Q.Commit
public import K3Q.StateBytes

/-!
# The state root from the state's bytes (§8.3, "the state BY LAYER")

```
state        = record(STATE, [u64_leaf(pos), list(LAYER_STATES, one record per layer, in model order)])
a KDA layer  = record(KDA_LAYER_STATE, [list(KDA_HEADS, value_leaf(S[h] as i32, [dk][dv]) per head),
                                        list(CONV_WINDOWS, value_leaf(the window as a KF19 vector ‖ its base as i32)
                                             per window)])
an MLA layer = record(MLA_LAYER_STATE, [list(MLA_CACHE, value_leaf(c_kv ‖ k_rot ‖ idx_k, each a KF19 vector)
                                        per cached position)])
```

`Commit.lean` defines the records over given leaves (`stateRoot`, `kdaLayerRoot`,
`mlaLayerRoot`); this file builds the leaves from `StateBytes` (`StateBytes.lean`) so
that a state's bytes and its root are one object: `S` cut into its heads' `[dk][dv]`
blocks; each window's leaf its KF19 vector then its base (the per-layer leaf-value
layout, where the base travels with its window, unlike §8.2's order); each MLA cached
position its parts (`c_kv`, `k_rot`, and `idx_k` on a DSA layer); the layers
interleaved back into model order by the layer kinds.
-/

public section

namespace K3Q

noncomputable section

/-- A KDA layer's record: `S` cut into `heads` blocks, then its windows' leaves. -/
@[expose] def kdaRootOf (heads : Nat) (l : KdaLayerBytes) : Digest :=
  let n := l.s.length / heads
  kdaLayerRoot ((List.range heads).map fun h => valueLeaf (((l.s.drop (h * n)).take n).flatMap i32LE))
    (l.windows.map fun w => valueLeaf (serializeKF19 w.1 ++ i32LE w.2))

/-- An MLA layer's record: one leaf per cached position, its `parts` vectors. -/
@[expose] def mlaRootOf (parts : Nat) (l : MlaLayerBytes) : Digest :=
  mlaLayerRoot ((List.range (l.cache.length / parts)).map fun p =>
    valueLeaf (((l.cache.drop (p * parts)).take parts).flatMap serializeKF19))

/-- The layers back in model order: `true` takes the next KDA record, `false` the next MLA one. -/
@[expose] def interleave : List Bool → List Digest → List Digest → List Digest
  | [], _, _ => []
  | true :: ks, k :: kr, ms => k :: interleave ks kr ms
  | false :: ks, kr, m :: ms => m :: interleave ks kr ms
  | _ :: ks, kr, ms => interleave ks kr ms

/-- **The state root of a state's bytes**: the layer kinds in model order, the KDA heads,
and each MLA layer's parts per position. -/
@[expose] def stateRootOf (kinds : List Bool) (heads : Nat) (parts : List Nat) (st : StateBytes) : Digest :=
  stateRoot st.pos (interleave kinds (st.kda.map (kdaRootOf heads)) ((st.mla.zip parts).map fun q => mlaRootOf q.2 q.1))

/-- The interleaving keeps every layer, when the kinds count them. -/
theorem interleave_length : ∀ (ks : List Bool) (kr ms : List Digest),
    kr.length = (ks.filter id).length → ms.length = (ks.filter (!·)).length →
    (interleave ks kr ms).length = ks.length
  | [], _, _, _, _ => by simp [interleave]
  | true :: ks, k :: kr, ms, h1, h2 => by
    simp only [interleave, List.length_cons]
    rw [interleave_length ks kr ms (by simpa using h1) (by simpa using h2)]
  | true :: ks, [], ms, h1, _ => by simp at h1
  | false :: ks, kr, m :: ms, h1, h2 => by
    simp only [interleave, List.length_cons]
    rw [interleave_length ks kr ms (by simpa using h1) (by simpa using h2)]
  | false :: ks, kr, [], _, h2 => by simp at h2

end

end K3Q

end
