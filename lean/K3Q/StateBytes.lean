module

public import Mathlib.Tactic
public import K3Q.Bytes
public import K3Q.Serialize

/-!
# The state's bytes (§8.2)

The state serializes, in this order (§8.2):

1. every KDA layer's `S`, ascending layer index, as i32;
2. every KDA layer's windows, ascending layer index: the nine windows (oldest
   first, then proj q, k, v), each a KF19 vector, THEN the nine bases in the
   same order, as i32;
3. every MLA layer's cache, ascending layer index, per position `c_kv`,
   `k_rot` and (on a DSA layer) `idx_k`;
4. `pos` as u64, then 8 zero bytes.

(This is not the per-layer LEAF-VALUE layout of §8.3/§8.7, `serializeKda` below,
which the evidence uses: that one writes each KDA layer whole, its `S` and then
each window followed by its base, and differs from §8.2's order whenever a KDA
layer exists. `conformance/StateVectors.lean` checks the order.)

This file defines that order and proves its exact byte length. The layers are
held in two lists (KDA and MLA) because a layer is one or the other; the model's
layer order is the partition the config fixes.
-/

public section

namespace K3Q

/-- A KDA layer's serialized pieces: the recurrent matrices (flattened, i32)
and the nine windows, each a KF19 vector with its i32 base. -/
structure KdaLayerBytes where
  s : List Int
  windows : List (List (Int × Nat) × Int)

/-- An MLA layer's cache: its KF19 vectors in §8.2's order, per cached position
`c_kv`, then `k_rot`, then (on a DSA layer) `idx_k`, each its OWN vector (each
with its own exponent block). -/
structure MlaLayerBytes where
  cache : List (List (Int × Nat))

/-- The state as the bytes see it. -/
structure StateBytes where
  pos : Nat
  kda : List KdaLayerBytes
  mla : List MlaLayerBytes

/-- A signed 32-bit value as four little-endian bytes. -/
@[expose] def i32Nat (m : Int) : Nat := (m % 4294967296).toNat

@[expose] def i32LE (m : Int) : List UInt8 := bytesLE (i32Nat m) 4

theorem i32LE_length (m : Int) : (i32LE m).length = 4 := bytesLE_length _ _

/-- A KDA layer's LEAF-VALUE bytes (§8.3, the evidence's pre-state, §8.7): its
matrices, then each window followed by its base. NOT §8.2's state order
(`serializeState`). -/
@[expose] def serializeKda (l : KdaLayerBytes) : List UInt8 :=
  l.s.flatMap i32LE ++ l.windows.flatMap (fun w => serializeKF19 w.1 ++ i32LE w.2)

/-- An MLA layer's bytes: its cache. -/
@[expose] def serializeMla (l : MlaLayerBytes) : List UInt8 :=
  l.cache.flatMap serializeKF19

/-- A KDA layer's windows in §8.2's order: the nine vectors, then the nine bases. -/
@[expose] def serializeWins (l : KdaLayerBytes) : List UInt8 :=
  l.windows.flatMap (fun w => serializeKF19 w.1) ++ l.windows.flatMap (fun w => i32LE w.2)

/-- The state's bytes (§8.2): every KDA layer's `S`, then every KDA layer's windows,
then every MLA layer's cache, then `pos` and 8 zero bytes. -/
@[expose] def serializeState (st : StateBytes) : List UInt8 :=
  st.kda.flatMap (fun l => l.s.flatMap i32LE) ++ st.kda.flatMap serializeWins ++ st.mla.flatMap serializeMla ++
    bytesLE st.pos 8 ++ List.replicate 8 (0 : UInt8)

theorem serializeKda_length (l : KdaLayerBytes) :
    (serializeKda l).length = 4 * l.s.length +
      (l.windows.map (fun w => (serializeKF19 w.1).length + 4)).sum := by
  unfold serializeKda
  rw [List.length_append, List.length_flatMap, List.length_flatMap]
  have hs : (l.s.map (fun a => (i32LE a).length)).sum = 4 * l.s.length := by
    rw [show l.s.map (fun a => (i32LE a).length) = l.s.map (fun _ => 4) by
          exact List.map_congr_left (fun a _ => i32LE_length a)]
    simp
    omega
  have hw : (l.windows.map (fun w => (serializeKF19 w.1 ++ i32LE w.2).length)).sum =
      (l.windows.map (fun w => (serializeKF19 w.1).length + 4)).sum := by
    apply congrArg List.sum
    apply List.map_congr_left
    intro w _
    rw [List.length_append, i32LE_length]
  rw [hs, hw]

theorem serializeMla_length (l : MlaLayerBytes) :
    (serializeMla l).length =
      (l.cache.map (fun c => (serializeKF19 c).length)).sum := by
  unfold serializeMla
  rw [List.length_flatMap]

/-- The state's exact byte length: `4|S|` per KDA layer, `|KF19| + 4` per window,
`|KF19|` per cache vector, and 16 trailing bytes. -/
theorem serializeState_length (st : StateBytes) :
    (serializeState st).length =
      (st.kda.map (fun l => 4 * l.s.length)).sum +
      (st.kda.map (fun l => (l.windows.map (fun w => (serializeKF19 w.1).length + 4)).sum)).sum +
      (st.mla.map (fun l => (l.cache.map (fun c => (serializeKF19 c).length)).sum)).sum +
      16 := by
  unfold serializeState
  simp only [List.length_append, List.length_flatMap, bytesLE_length, List.length_replicate]
  have hs : ∀ l : KdaLayerBytes, (l.s.map (fun a => (i32LE a).length)).sum = 4 * l.s.length := by
    intro l
    rw [show l.s.map (fun a => (i32LE a).length) = l.s.map (fun _ => 4) by
          exact List.map_congr_left (fun a _ => i32LE_length a)]
    simp
    omega
  have hw : ∀ l : KdaLayerBytes, (serializeWins l).length = (l.windows.map (fun w => (serializeKF19 w.1).length + 4)).sum := by
    intro l
    unfold serializeWins
    rw [List.length_append, List.length_flatMap, List.length_flatMap, ← List.sum_map_add]
    apply congrArg List.sum
    apply List.map_congr_left
    intro w _
    rw [i32LE_length]
  simp only [hs, hw, serializeMla_length]

/-- The trailing 16 bytes are `pos` (u64) then eight zero bytes: the position
is the last thing the state's bytes carry. -/
theorem serializeState_tail (st : StateBytes) :
    serializeState st =
      (st.kda.flatMap (fun l => l.s.flatMap i32LE) ++ st.kda.flatMap serializeWins ++ st.mla.flatMap serializeMla) ++
        (bytesLE st.pos 8 ++ List.replicate 8 (0 : UInt8)) := by
  unfold serializeState
  simp only [List.append_assoc]

end K3Q

end
