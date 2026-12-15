module

public import Mathlib.Tactic
public import K3Q.StateConverse

/-!
# The game's moves: a reveal's and the evidence's bytes (§8.7)

`kanonic_dispute::moves`. No move states a length: every size is the referee's own
derivation from public data.

- **A reveal** is `count` digests of 32 bytes; any other length is refused
  (`decode_reveal`).
- **The evidence** (`encode_evidence` / `decode_evidence`): for each input the rule
  reads, its `width` values as i64 little-endian, then its path's siblings; then, for
  a rule that reads state, the layer's leaves' value bytes (a KDA layer: its heads'
  `[dk][dv]` i32, then nine windows, each a KF19 vector and its base as i32; an MLA
  layer: one row per position, each `c_kv`, `k_rot`, `idx_k` as KF19 vectors), then
  the layer root's siblings. The referee checks the length (`EvidenceLayout::len`)
  BEFORE it parses; the parsers are the state's own (`pKda`, `pMla`).

What is proved:
- `decodeReveal_encode`, `encodeReveal_decode`, `decodeReveal_isSome_iff`: a reveal
  round-trips, an accepted one is the encoding of what it decodes to, and a string is
  accepted exactly when its length is `32 · count` (no digest is malformed);
- `encodeEvidence_length`: **an honest party's evidence has exactly the referee's
  derived length**, so the length check never refuses it;
- `decodeEvidence_encode`: the round trip (nothing left over);
- `decodeEvidence_converse`: **an accepted string is the encoding of the evidence it
  decodes to, that evidence fits the layout, and the parse consumed every byte** (the
  Rust's `debug_assert_eq!(r.at, bytes.len())`, as a theorem);
- `preLen_kda`, `preLen_mla`: the layer's length is `moves::pre_leaves`' sum:
  `heads · 4·hd² + 9 · (kf19(heads·hd) + 4)` and `position · (kf19(c_kv) + kf19(k_rot)
  + kf19(idx_k))`.
-/

public section

namespace K3Q

/-! ## Signed 64-bit -/

@[expose] def i64Nat (m : Int) : Nat := (m % 18446744073709551616).toNat

@[expose] def i64LE (m : Int) : List UInt8 := bytesLE (i64Nat m) 8

@[expose] def i64Decode (bs : List UInt8) : Int :=
  if bytesToNat bs < 2 ^ 63 then (bytesToNat bs : Int) else (bytesToNat bs : Int) - 2 ^ 64

theorem i64LE_length (m : Int) : (i64LE m).length = 8 := bytesLE_length _ _

theorem i64Decode_i64LE {m : Int} (hlo : -2 ^ 63 ≤ m) (hhi : m < 2 ^ 63) : i64Decode (i64LE m) = m := by
  unfold i64Decode i64LE i64Nat
  rw [bytesToNat_bytesLE]
  have h0 : 0 ≤ m % 18446744073709551616 := Int.emod_nonneg m (by norm_num)
  have h1 : m % 18446744073709551616 < 18446744073709551616 := Int.emod_lt_of_pos m (by norm_num)
  have hc : (((m % 18446744073709551616).toNat : Nat) : Int) = m % 18446744073709551616 := Int.toNat_of_nonneg h0
  have hlt : (m % 18446744073709551616).toNat < 256 ^ 8 := by omega
  rw [Nat.mod_eq_of_lt hlt]
  split_ifs with h
  · rw [hc]; omega
  · rw [hc]; omega

theorem i64LE_i64Decode {bs : List UInt8} (h : bs.length = 8) :
    i64LE (i64Decode bs) = bs ∧ -2 ^ 63 ≤ i64Decode bs ∧ i64Decode bs < 2 ^ 63 := by
  have hlt := bytesToNat_lt bs
  rw [h] at hlt
  have hn : i64Nat (i64Decode bs) = bytesToNat bs := by
    unfold i64Nat i64Decode
    split_ifs with h' <;> omega
  refine ⟨?_, ?_, ?_⟩
  · unfold i64LE
    rw [hn]
    have := bytesLE_bytesToNat bs
    rw [h] at this
    exact this
  · unfold i64Decode; split_ifs <;> omega
  · unfold i64Decode; split_ifs <;> omega

@[expose] def pI64 : Parser Int :=
  fun bs => (pTake 8 bs).map fun p => (i64Decode p.1, p.2)

theorem pI64_append {m : Int} (hlo : -2 ^ 63 ≤ m) (hhi : m < 2 ^ 63) (rest : List UInt8) :
    pI64 (i64LE m ++ rest) = some (m, rest) := by
  unfold pI64
  rw [show (8 : Nat) = (i64LE m).length from (i64LE_length m).symm, pTake_append]
  simp [i64Decode_i64LE hlo hhi]

theorem pI64_out {bs r : List UInt8} {m : Int} (h : pI64 bs = some (m, r)) :
    bs = i64LE m ++ r ∧ -2 ^ 63 ≤ m ∧ m < 2 ^ 63 := by
  unfold pI64 at h
  cases ht : pTake 8 bs with
  | none => rw [ht] at h; simp at h
  | some q =>
    rw [ht] at h
    obtain ⟨b, r'⟩ := q
    simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    obtain ⟨e, l⟩ := pTake_out ht
    obtain ⟨h1, h2, h3⟩ := i64LE_i64Decode l
    exact ⟨by rw [h1]; exact e, h2, h3⟩

/-! ## Lengths -/

theorem flatMap_length_const {α β : Type} (f : α → List β) (c : Nat) :
    ∀ (xs : List α), (∀ x ∈ xs, (f x).length = c) → (xs.flatMap f).length = c * xs.length
  | [], _ => by simp
  | x :: xs, h => by
    simp only [List.flatMap_cons, List.length_append, List.length_cons]
    rw [h x (by simp), flatMap_length_const f c xs (fun y hy => h y (by simp [hy]))]
    ring

/-- A sequence's encoded length, from each value's fit to its own shape. -/
theorem flatMap_length_of_fits {α σ : Type} {enc : α → List UInt8} (g : σ → Nat) :
    ∀ (xs : List α) (ss : List σ), xs.length = ss.length →
      (∀ i (h1 : i < xs.length) (h2 : i < ss.length), (enc xs[i]).length = g ss[i]) →
      (xs.flatMap enc).length = (ss.map g).sum
  | [], [], _, _ => by simp
  | x :: xs, s :: ss, hl, h => by
    simp only [List.flatMap_cons, List.length_append, List.map_cons, List.sum_cons]
    have h0 := h 0 (by simp) (by simp)
    simp only [List.getElem_cons_zero] at h0
    rw [h0, flatMap_length_of_fits g xs ss (by simpa using hl)
      (fun i h1 h2 => by
        have := h (i + 1) (by simp; omega) (by simp; omega)
        simpa only [List.getElem_cons_succ] using this)]
  | [], _ :: _, hl, _ => by simp at hl
  | _ :: _, [], hl, _ => by simp at hl

/-! ## A reveal -/

@[expose] def encodeReveal (ds : List (List UInt8)) : List UInt8 := ds.flatMap (fun d => d)

@[expose] def decodeReveal (count : Nat) (bs : List UInt8) : Option (List (List UInt8)) :=
  if bs.length = 32 * count then (pMany (pTake 32) count bs).map Prod.fst else none

theorem pDigests_append {ds : List (List UInt8)} (h : ∀ d ∈ ds, d.length = 32) (rest : List UInt8) :
    pMany (pTake 32) ds.length (ds.flatMap (fun d => d) ++ rest) = some (ds, rest) :=
  pMany_append (enc := fun d => d) ds (fun d hd r => pTake32_append (h d hd) r) rest

theorem pDigests_out {n : Nat} {bs r : List UInt8} {ds : List (List UInt8)}
    (h : pMany (pTake 32) n bs = some (ds, r)) :
    bs = ds.flatMap (fun d => d) ++ r ∧ ds.length = n ∧ ∀ d ∈ ds, d.length = 32 :=
  pMany_out (enc := fun d => d) (P := fun d => d.length = 32) (fun _ _ _ h => pTake_out h) n h

theorem digests_length {ds : List (List UInt8)} (h : ∀ d ∈ ds, d.length = 32) :
    (ds.flatMap (fun d => d)).length = 32 * ds.length :=
  flatMap_length_const _ 32 ds h

theorem decodeReveal_encode {ds : List (List UInt8)} (h : ∀ d ∈ ds, d.length = 32) :
    decodeReveal ds.length (encodeReveal ds) = some ds := by
  unfold decodeReveal encodeReveal
  split_ifs with hc
  swap
  · exact absurd (digests_length h) hc
  have := pDigests_append h []
  rw [List.append_nil] at this
  rw [this]
  rfl

/-- **An accepted reveal is the encoding of what it decodes to.** -/
theorem encodeReveal_decode {count : Nat} {bs : List UInt8} {ds : List (List UInt8)}
    (h : decodeReveal count bs = some ds) :
    encodeReveal ds = bs ∧ ds.length = count ∧ ∀ d ∈ ds, d.length = 32 := by
  unfold decodeReveal at h
  split_ifs at h with hl
  cases hp : pMany (pTake 32) count bs with
  | none => rw [hp] at h; simp at h
  | some q =>
    rw [hp] at h
    obtain ⟨ds', r⟩ := q
    simp only [Option.map_some, Option.some.injEq] at h
    subst h
    obtain ⟨e, l, t⟩ := pDigests_out hp
    have hr : r = [] := by
      have := congrArg List.length e
      rw [List.length_append, digests_length t, l, hl] at this
      exact List.eq_nil_of_length_eq_zero (by omega)
    subst hr
    exact ⟨by rw [List.append_nil] at e; exact e.symm, l, t⟩

theorem pDigests_total : ∀ (n : Nat) (bs : List UInt8), 32 * n ≤ bs.length →
    ∃ ds r, pMany (pTake 32) n bs = some (ds, r)
  | 0, bs, _ => ⟨[], bs, rfl⟩
  | n + 1, bs, h => by
    have h32 : 32 ≤ bs.length := by omega
    obtain ⟨ds, r, hr⟩ := pDigests_total n (bs.drop 32) (by simp; omega)
    refine ⟨bs.take 32 :: ds, r, ?_⟩
    simp only [pMany, pTake, h32, ↓reduceIte, hr]

/-- **A string is a reveal exactly when its length is `32 · count`**: a digest has no
malformed form. -/
theorem decodeReveal_isSome_iff (count : Nat) (bs : List UInt8) :
    (decodeReveal count bs).isSome ↔ bs.length = 32 * count := by
  unfold decodeReveal
  split_ifs with hl
  · obtain ⟨ds, r, hr⟩ := pDigests_total count bs (by omega)
    simp [hr, hl]
  · simp [hl]

/-! ## The evidence -/

/-- An input the rule reads: its values, then its path's siblings. -/
structure InputLeafB where
  values : List Int
  siblings : List (List UInt8)

@[expose] def encInput (x : InputLeafB) : List UInt8 :=
  x.values.flatMap i64LE ++ x.siblings.flatMap (fun d => d)

@[expose] def pInput (width : Nat) (sib : Nat) : Parser InputLeafB := fun bs =>
  match pMany pI64 width bs with
  | none => none
  | some (vs, r) => (pMany (pTake 32) sib r).map fun q => (⟨vs, q.1⟩, q.2)

@[expose] def InputFits (width sib : Nat) (x : InputLeafB) : Prop :=
  x.values.length = width ∧ (∀ v ∈ x.values, -2 ^ 63 ≤ v ∧ v < 2 ^ 63) ∧
    x.siblings.length = sib ∧ ∀ d ∈ x.siblings, d.length = 32

/-- The layer's shape, the referee's: a KDA layer's `|S|` and window widths, or an MLA
layer's vector widths. -/
inductive PreShape
  | kda (sLen : Nat) (ws : List Nat)
  | mla (ws : List Nat)

inductive PreLayer
  | kda (l : KdaLayerBytes)
  | mla (l : MlaLayerBytes)

@[expose] def pPre : PreShape → Parser PreLayer
  | .kda sLen ws => fun bs => (pKda sLen ws bs).map fun q => (.kda q.1, q.2)
  | .mla ws => fun bs => (pMla ws bs).map fun q => (.mla q.1, q.2)

@[expose] def encPre : PreLayer → List UInt8
  | .kda l => serializeKda l
  | .mla l => serializeMla l

@[expose] def PreFits : PreLayer → PreShape → Prop
  | .kda l, .kda sLen ws => KdaFits l (sLen, ws)
  | .mla l, .mla ws => MlaFits l ws
  | _, _ => False

/-- The referee's derivation: each input's sibling count, the vectors' width, and for a
rule that reads state, the layer's shape and the root path's sibling count. -/
structure EvLayout where
  inputs : List Nat
  width : Nat
  pre : Option (PreShape × Nat)

structure EvidenceB where
  inputs : List InputLeafB
  pre : Option (PreLayer × List (List UInt8))

@[expose] def encodeEvidence (e : EvidenceB) : List UInt8 :=
  e.inputs.flatMap encInput ++
    match e.pre with
    | none => []
    | some (l, ds) => encPre l ++ ds.flatMap (fun d => d)

@[expose] def kf19Bytes (w : Nat) : Nat := 2 * w + packedByteLen w

@[expose] def preLen : PreShape → Nat
  | .kda sLen ws => 4 * sLen + (ws.map fun w => kf19Bytes w + 4).sum
  | .mla ws => (ws.map kf19Bytes).sum

/-- `EvidenceLayout::len`. -/
@[expose] def evLen (L : EvLayout) : Nat :=
  (L.inputs.map fun s => 8 * L.width + 32 * s).sum +
    match L.pre with
    | none => 0
    | some (ps, s) => preLen ps + 32 * s

/-- `decode_evidence`: the length first, then the parse; the bytes left are returned
(the Rust asserts they are none). -/
@[expose] def decodeEvidence (L : EvLayout) (bs : List UInt8) : Option (EvidenceB × List UInt8) :=
  if bs.length ≠ evLen L then none else
  match pSeq (L.inputs.map (pInput L.width)) bs with
  | none => none
  | some (ins, r1) =>
    match L.pre with
    | none => some (⟨ins, none⟩, r1)
    | some (ps, sib) =>
      match pPre ps r1 with
      | none => none
      | some (layer, r2) =>
        match pMany (pTake 32) sib r2 with
        | none => none
        | some (ds, r3) => some (⟨ins, some (layer, ds)⟩, r3)

@[expose] def EvFits (e : EvidenceB) (L : EvLayout) : Prop :=
  e.inputs.length = L.inputs.length ∧
    (∀ i (h1 : i < e.inputs.length) (h2 : i < L.inputs.length), InputFits L.width L.inputs[i] e.inputs[i]) ∧
    match e.pre, L.pre with
    | none, none => True
    | some (l, ds), some (ps, sib) => PreFits l ps ∧ ds.length = sib ∧ ∀ d ∈ ds, d.length = 32
    | _, _ => False

theorem encInput_length {w s : Nat} {x : InputLeafB} (h : InputFits w s x) :
    (encInput x).length = 8 * w + 32 * s := by
  obtain ⟨hl, _, hs, hd⟩ := h
  unfold encInput
  rw [List.length_append, flatMap_length_const i64LE 8 x.values (fun v _ => i64LE_length v), digests_length hd,
    hl, hs]

theorem pInput_append {w s : Nat} {x : InputLeafB} (h : InputFits w s x) (rest : List UInt8) :
    pInput w s (encInput x ++ rest) = some (x, rest) := by
  obtain ⟨hl, hr, hs, hd⟩ := h
  unfold pInput encInput
  rw [List.append_assoc, ← hl, pMany_append (enc := i64LE) x.values (fun v hv r => pI64_append (hr v hv).1 (hr v hv).2 r)]
  simp only
  rw [← hs, pDigests_append hd]
  rfl

theorem pInput_out {w s : Nat} {bs r : List UInt8} {x : InputLeafB} (h : pInput w s bs = some (x, r)) :
    bs = encInput x ++ r ∧ InputFits w s x := by
  unfold pInput at h
  split at h
  · simp at h
  · rename_i vs r1 hv
    cases hd : pMany (pTake 32) s r1 with
    | none => rw [hd] at h; simp at h
    | some q =>
      rw [hd] at h
      obtain ⟨ds, r2⟩ := q
      simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      obtain ⟨e1, l1, t1⟩ := pMany_out (enc := i64LE) (P := fun m => -2 ^ 63 ≤ m ∧ m < 2 ^ 63)
        (fun _ _ _ h => pI64_out h) w hv
      obtain ⟨e2, l2, t2⟩ := pDigests_out hd
      refine ⟨?_, l1, t1, l2, t2⟩
      unfold encInput
      rw [e1, e2]
      simp

theorem encPre_length {l : PreLayer} {ps : PreShape} (h : PreFits l ps) : (encPre l).length = preLen ps := by
  cases l with
  | kda l =>
    cases ps with
    | mla _ => exact h.elim
    | kda sLen ws =>
      obtain ⟨hs, _, hw, _⟩ := h
      dsimp only at hs hw
      simp only [encPre, preLen]
      rw [serializeKda_length, hs]
      congr 1
      rw [← hw, List.map_map]
      congr 1
      apply List.map_congr_left
      intro w _
      simp [serializeKF19_length, kf19Bytes]
  | mla l =>
    cases ps with
    | kda _ _ => exact h.elim
    | mla ws =>
      obtain ⟨hw, _⟩ := h
      simp only [encPre, preLen, serializeMla]
      rw [List.length_flatMap, ← hw, List.map_map]
      congr 1
      apply List.map_congr_left
      intro v _
      simp [serializeKF19_length, kf19Bytes]

theorem pPre_append {l : PreLayer} {ps : PreShape} (h : PreFits l ps) (rest : List UInt8) :
    pPre ps (encPre l ++ rest) = some (l, rest) := by
  cases l with
  | kda l =>
    cases ps with
    | mla _ => exact h.elim
    | kda sLen ws =>
      simp only [pPre, encPre]
      rw [pKda_append (shape := (sLen, ws)) h]
      rfl
  | mla l =>
    cases ps with
    | kda _ _ => exact h.elim
    | mla ws =>
      simp only [pPre, encPre]
      rw [pMla_append h]
      rfl

theorem pPre_out {ps : PreShape} {bs r : List UInt8} {x : PreLayer} (h : pPre ps bs = some (x, r)) :
    bs = encPre x ++ r ∧ PreFits x ps := by
  cases ps with
  | kda sLen ws =>
    simp only [pPre] at h
    cases hk : pKda sLen ws bs with
    | none => rw [hk] at h; simp at h
    | some q =>
      rw [hk] at h
      obtain ⟨l, r'⟩ := q
      simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      exact pKda_out hk
  | mla ws =>
    simp only [pPre] at h
    cases hm : pMla ws bs with
    | none => rw [hm] at h; simp at h
    | some q =>
      rw [hm] at h
      obtain ⟨l, r'⟩ := q
      simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      exact pMla_out hm

theorem inputs_length {L : EvLayout} {ins : List InputLeafB} (hl : ins.length = L.inputs.length)
    (hi : ∀ i (h1 : i < ins.length) (h2 : i < L.inputs.length), InputFits L.width L.inputs[i] ins[i]) :
    (ins.flatMap encInput).length = (L.inputs.map fun s => 8 * L.width + 32 * s).sum :=
  flatMap_length_of_fits (fun s => 8 * L.width + 32 * s) ins L.inputs hl
    (fun i h1 h2 => encInput_length (hi i h1 h2))

/-- **An honest party's evidence has exactly the referee's derived length.** -/
theorem encodeEvidence_length {e : EvidenceB} {L : EvLayout} (h : EvFits e L) :
    (encodeEvidence e).length = evLen L := by
  obtain ⟨hl, hi, hp⟩ := h
  unfold encodeEvidence evLen
  rw [List.length_append, inputs_length hl hi]
  congr 1
  cases he : e.pre with
  | none =>
    cases hL : L.pre with
    | none => simp
    | some _ => rw [he, hL] at hp; exact hp.elim
  | some q =>
    obtain ⟨l, ds⟩ := q
    cases hL : L.pre with
    | none => rw [he, hL] at hp; exact hp.elim
    | some q' =>
      obtain ⟨ps, sib⟩ := q'
      rw [he, hL] at hp
      obtain ⟨hf, hn, hd⟩ := hp
      simp only
      rw [List.length_append, encPre_length hf, digests_length hd, hn]

/-- **The round trip**, nothing left over. -/
theorem decodeEvidence_encode {e : EvidenceB} {L : EvLayout} (h : EvFits e L) :
    decodeEvidence L (encodeEvidence e) = some (e, []) := by
  have hlen := encodeEvidence_length h
  obtain ⟨hl, hi, hp⟩ := h
  unfold decodeEvidence
  split_ifs with hc
  · exact absurd hlen hc
  have hins : pSeq (L.inputs.map (pInput L.width)) (e.inputs.flatMap encInput ++
      match e.pre with
      | none => []
      | some (l, ds) => encPre l ++ ds.flatMap (fun d => d)) =
      some (e.inputs, match e.pre with
        | none => []
        | some (l, ds) => encPre l ++ ds.flatMap (fun d => d)) :=
    pSeq_append (enc := encInput) _ e.inputs (by simp [hl])
      (fun i hi' hx rest => by
        simp only [List.getElem_map]
        exact pInput_append (hi i hx (by simpa using hi')) rest) _
  unfold encodeEvidence
  rw [hins]
  simp only
  cases he : e.pre with
  | none =>
    cases hL : L.pre with
    | none =>
      simp only
      cases e
      simp_all
    | some _ => rw [he, hL] at hp; exact hp.elim
  | some q =>
    obtain ⟨l, ds⟩ := q
    cases hL : L.pre with
    | none => rw [he, hL] at hp; exact hp.elim
    | some q' =>
      obtain ⟨ps, sib⟩ := q'
      rw [he, hL] at hp
      obtain ⟨hf, hn, hd⟩ := hp
      simp only
      rw [pPre_append hf]
      simp only
      rw [← hn]
      have := pDigests_append hd []
      rw [List.append_nil] at this
      rw [this]
      cases e
      simp_all

/-- **The converse**: an accepted string is the encoding of the evidence it decodes to,
that evidence fits the layout, and the parse consumed every byte. -/
theorem decodeEvidence_converse {L : EvLayout} {bs r : List UInt8} {e : EvidenceB}
    (h : decodeEvidence L bs = some (e, r)) : r = [] ∧ encodeEvidence e = bs ∧ EvFits e L := by
  unfold decodeEvidence at h
  split_ifs at h with hlen
  rw [not_not] at hlen
  split at h
  · simp at h
  · rename_i ins r1 hins
    obtain ⟨e1, l1, t1⟩ := pSeq_map_out (f := pInput L.width) (enc := encInput)
      (Q := fun s x => InputFits L.width s x) (fun _ _ _ _ h => pInput_out h) L.inputs hins
    have hil := inputs_length l1 t1
    split at h
    · rename_i hL
      simp only [Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      have hr : r1 = [] := by
        have := congrArg List.length e1
        rw [List.length_append, hil, hlen] at this
        unfold evLen at this
        rw [hL] at this
        dsimp only at this
        exact List.eq_nil_of_length_eq_zero (by omega)
      subst hr
      refine ⟨rfl, ?_, l1, t1, ?_⟩
      · unfold encodeEvidence
        simp only
        rw [e1]
      · simp only [hL]
    · rename_i ps sib hL
      split at h
      · simp at h
      · rename_i layer r2 hpre
        split at h
        · simp at h
        · rename_i ds r3 hds
          simp only [Option.some.injEq, Prod.mk.injEq] at h
          obtain ⟨rfl, rfl⟩ := h
          obtain ⟨e2, f2⟩ := pPre_out hpre
          obtain ⟨e3, l3, t3⟩ := pDigests_out hds
          have hr : r3 = [] := by
            have := congrArg List.length e1
            rw [e2, e3] at this
            simp only [List.length_append] at this
            rw [hil, hlen, encPre_length f2, digests_length t3, l3] at this
            unfold evLen at this
            rw [hL] at this
            dsimp only at this
            exact List.eq_nil_of_length_eq_zero (by omega)
          subst hr
          refine ⟨rfl, ?_, l1, t1, ?_⟩
          · unfold encodeEvidence
            simp only
            rw [e1, e2, e3]
            simp
          · simp only [hL]
            exact ⟨f2, l3, t3⟩

/-! ## The layer lengths are `moves::pre_leaves`' -/

/-- A KDA layer of `heads` heads of `hd`: `|S| = heads · hd²`, nine windows of `heads · hd`. -/
@[expose] def kdaShape (heads hd : Nat) : PreShape := .kda (heads * (hd * hd)) (List.replicate 9 (heads * hd))

/-- An MLA layer at `position`: per position, `c_kv`, `k_rot`, `idx_k`. -/
@[expose] def mlaShape (position ckv krot idxk : Nat) : PreShape :=
  .mla (List.replicate position [ckv, krot, idxk]).flatten

theorem preLen_kda (heads hd : Nat) :
    preLen (kdaShape heads hd) = heads * (4 * hd * hd) + 9 * (kf19Bytes (heads * hd) + 4) := by
  simp only [kdaShape, preLen, List.map_replicate, List.sum_replicate, smul_eq_mul]
  ring

theorem preLen_mla (position ckv krot idxk : Nat) :
    preLen (mlaShape position ckv krot idxk) = position * (kf19Bytes ckv + kf19Bytes krot + kf19Bytes idxk) := by
  simp only [mlaShape, preLen]
  induction position with
  | zero => simp
  | succ n ih =>
    rw [List.replicate_succ, List.flatten_cons, List.map_append, List.sum_append, ih]
    simp
    ring

end K3Q

end
