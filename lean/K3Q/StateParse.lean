module

public import Mathlib.Tactic
public import K3Q.StateBytes

/-!
# The state parser (§8.2)

The inverse of `serializeState` (`StateBytes.lean`), under a SHAPE the verifier
derives from its own config: per KDA layer the number of `S` entries and the
nine windows' widths, per MLA layer the widths of its cache's vectors (per cached
position `c_kv`, `k_rot` and, on a DSA layer, `idx_k`, each its own KF19
vector). The bytes are read in §8.2's order; the trailer is `pos` as u64 and 8
zero bytes, and nothing may be left over.

What is proved:
- `i32Decode_i32LE`: an i32 in range round-trips through its four bytes;
- `pKF19_append`, `pI32_append`, `pMany_append`, `pSeq_append`: each piece's
  parser reads exactly its serializer's bytes and leaves the rest;
- `parseState_serialize`: **the round trip**: a state that fits the shape, with
  canonical KF19 vectors, i32 bases and `pos < 2^64`, parses back to itself;
- `parseState_append_ne_nil`: **trailing bytes are refused**;
- `parseState_mla_canonical`: every KF19 pair of a parsed MLA cache is canonical.

The converse (an accepted string is the serialization of a state that fits the
shape: its trailer exactly `pos` and 8 zero bytes, every KF19 pair canonical) is
`StateConverse.lean`'s `parseState_converse`.
-/

public section

namespace K3Q

/-! ## Parsers -/

/-- A parser over bytes: the value and the bytes left, or a refusal. -/
abbrev Parser (α : Type) := List UInt8 → Option (α × List UInt8)

/-- Take `n` bytes. -/
@[expose] def pTake (n : Nat) : Parser (List UInt8) :=
  fun bs => if n ≤ bs.length then some (bs.take n, bs.drop n) else none

theorem pTake_append (xs rest : List UInt8) : pTake xs.length (xs ++ rest) = some (xs, rest) := by
  unfold pTake
  simp

/-- A two's-complement i32 from its four little-endian bytes. -/
@[expose] def i32Decode (bs : List UInt8) : Int :=
  if bytesToNat bs < 2 ^ 31 then (bytesToNat bs : Int) else (bytesToNat bs : Int) - 2 ^ 32

theorem i32Decode_i32LE {m : Int} (hlo : -2 ^ 31 ≤ m) (hhi : m < 2 ^ 31) : i32Decode (i32LE m) = m := by
  unfold i32Decode i32LE i32Nat
  rw [bytesToNat_bytesLE]
  have h0 : 0 ≤ m % 4294967296 := Int.emod_nonneg m (by norm_num)
  have h1 : m % 4294967296 < 4294967296 := Int.emod_lt_of_pos m (by norm_num)
  have hc : (((m % 4294967296).toNat : Nat) : Int) = m % 4294967296 := Int.toNat_of_nonneg h0
  have hlt : (m % 4294967296).toNat < 256 ^ 4 := by omega
  rw [Nat.mod_eq_of_lt hlt]
  split_ifs with h
  · rw [hc]; omega
  · rw [hc]; omega

/-- One i32. -/
@[expose] def pI32 : Parser Int :=
  fun bs => (pTake 4 bs).map fun p => (i32Decode p.1, p.2)

theorem pI32_append {m : Int} (hlo : -2 ^ 31 ≤ m) (hhi : m < 2 ^ 31) (rest : List UInt8) :
    pI32 (i32LE m ++ rest) = some (m, rest) := by
  unfold pI32
  rw [show (4 : Nat) = (i32LE m).length from (i32LE_length m).symm, pTake_append]
  simp [i32Decode_i32LE hlo hhi]

/-- One KF19 vector of `n` values. -/
@[expose] def pKF19 (n : Nat) : Parser (List (Int × Nat)) :=
  fun bs =>
    match pTake (2 * n + packedByteLen n) bs with
    | none => none
    | some (b, r) => (parseKF19 n b).map fun ps => (ps, r)

theorem pKF19_append {ps : List (Int × Nat)} (h : ∀ p ∈ ps, canonicalPair p) (rest : List UInt8) :
    pKF19 ps.length (serializeKF19 ps ++ rest) = some (ps, rest) := by
  unfold pKF19
  rw [← serializeKF19_length, pTake_append]
  simp [parseKF19_serialize ps h]

/-- `n` values of one parser. -/
@[expose] def pMany {α : Type} (p : Parser α) : Nat → Parser (List α)
  | 0 => fun bs => some ([], bs)
  | n + 1 => fun bs =>
    match p bs with
    | none => none
    | some (x, r) =>
      match pMany p n r with
      | none => none
      | some (xs, r') => some (x :: xs, r')

theorem pMany_append {α : Type} {p : Parser α} {enc : α → List UInt8} :
    ∀ (xs : List α), (∀ x ∈ xs, ∀ rest, p (enc x ++ rest) = some (x, rest)) →
      ∀ (rest : List UInt8), pMany p xs.length (xs.flatMap enc ++ rest) = some (xs, rest)
  | [], _, rest => by simp [pMany]
  | x :: xs, h, rest => by
    have h0 := h x (List.mem_cons_self ..) (xs.flatMap enc ++ rest)
    have ih := pMany_append xs (fun y hy => h y (List.mem_cons_of_mem _ hy)) rest
    simp only [List.length_cons, List.flatMap_cons, List.append_assoc, pMany, h0, ih]

/-- Parsers run in order, one value each. -/
@[expose] def pSeq {α : Type} : List (Parser α) → Parser (List α)
  | [] => fun bs => some ([], bs)
  | p :: ps => fun bs =>
    match p bs with
    | none => none
    | some (x, r) =>
      match pSeq ps r with
      | none => none
      | some (xs, r') => some (x :: xs, r')

theorem pSeq_append {α : Type} {enc : α → List UInt8} :
    ∀ (ps : List (Parser α)) (xs : List α), ps.length = xs.length →
      (∀ i (hi : i < ps.length) (hx : i < xs.length) rest, ps[i] (enc xs[i] ++ rest) = some (xs[i], rest)) →
      ∀ rest, pSeq ps (xs.flatMap enc ++ rest) = some (xs, rest)
  | [], [], _, _, rest => by simp [pSeq]
  | p :: ps, x :: xs, hl, h, rest => by
    have h0 := h 0 (by simp) (by simp) (xs.flatMap enc ++ rest)
    simp only [List.getElem_cons_zero] at h0
    have ih := pSeq_append ps xs (by simpa using hl)
      (fun i hi hx rest => by
        have := h (i + 1) (by simp; omega) (by simp; omega) rest
        simpa only [List.getElem_cons_succ] using this) rest
    simp only [List.flatMap_cons, List.append_assoc, pSeq, h0, ih]
  | [], _ :: _, hl, _, _ => by simp at hl
  | _ :: _, [], hl, _, _ => by simp at hl

/-! ## The state -/

/-- A window: its KF19 vector of width `w`, then its base. -/
@[expose] def pWindow (w : Nat) : Parser (List (Int × Nat) × Int) :=
  fun bs =>
    match pKF19 w bs with
    | none => none
    | some (v, r) => (pI32 r).map fun q => ((v, q.1), q.2)

/-- A KDA layer: `sLen` i32 entries of `S`, then its windows. -/
@[expose] def pKda (sLen : Nat) (ws : List Nat) : Parser KdaLayerBytes :=
  fun bs =>
    match pMany pI32 sLen bs with
    | none => none
    | some (s, r) => (pSeq (ws.map pWindow) r).map fun q => (⟨s, q.1⟩, q.2)

/-- An MLA layer: its cache's vectors, of the given widths. -/
@[expose] def pMla (ws : List Nat) : Parser MlaLayerBytes :=
  fun bs => (pSeq (ws.map pKF19) bs).map fun q => (⟨q.1⟩, q.2)

/-- The shape the verifier derives from its config. -/
structure StateShape where
  kda : List (Nat × List Nat)
  mla : List (List Nat)

/-- **One MLA layer's named layout**: the widths of its `c_kv` and `k_rot`, its number of cached positions, and
its indexer when the layer is a DSA layer (`heads`, key width). The indexer's width IS the key vector's width; a
separate `d` cannot describe another geometry. -/
structure MlaLayerLayout where
  cKv : Nat
  kRot : Nat
  rows : Nat
  indexer : Option (Nat × Nat)

/-- The verifier's whole state layout: the KDA layers' `S`/window widths (as `StateShape`) and the named MLA layers. -/
structure StateLayout where
  kda : List (Nat × List Nat)
  mla : List MlaLayerLayout

/-- One MLA layer's row widths in §8.2's order: two parts without an indexer, three with. -/
@[expose] def MlaLayerLayout.widths (l : MlaLayerLayout) : List Nat :=
  match l.indexer with
  | none => [l.cKv, l.kRot]
  | some (_, d) => [l.cKv, l.kRot, d]

/-- The structural parser's flat shape, DERIVED from the named layout (never supplied beside it). -/
@[expose] def StateLayout.toShape (L : StateLayout) : StateShape :=
  { kda := L.kda, mla := L.mla.map fun (l : MlaLayerLayout) => (List.replicate l.rows (MlaLayerLayout.widths l)).flatten }

/-- The layout constructor refuses an active indexer with a zero head count or key width. -/
@[expose] def MlaLayerLayout.make (cKv kRot rows : Nat) (indexer : Option (Nat × Nat)) : Option MlaLayerLayout :=
  match indexer with
  | some (H, d) => if 0 < H ∧ 0 < d then some ⟨cKv, kRot, rows, some (H, d)⟩ else none
  | none => some ⟨cKv, kRot, rows, none⟩

/-- A KDA layer's windows in §8.2's order: the vectors of the given widths, then as
many bases. -/
@[expose] def pWins (ws : List Nat) : Parser (List (List (Int × Nat) × Int)) := fun bs =>
  match pSeq (ws.map pKF19) bs with
  | none => none
  | some (vs, r) => (pMany pI32 ws.length r).map fun q => (vs.zip q.1, q.2)

/-- The state's bytes in §8.2's order, read under the shape: every KDA layer's `S`, then
every KDA layer's windows, then every MLA layer's cache, then `pos` and 8 zero bytes,
and nothing left over. -/
@[expose] def parseState (sh : StateShape) (bs : List UInt8) : Option StateBytes :=
  match pSeq (sh.kda.map fun l => pMany pI32 l.1) bs with
  | none => none
  | some (ss, r0) =>
  match pSeq (sh.kda.map fun l => pWins l.2) r0 with
  | none => none
  | some (wins, r) =>
    match pSeq (sh.mla.map pMla) r with
    | none => none
    | some (mla, r') =>
      if r'.length = 16 ∧ r'.drop 8 = List.replicate 8 0 then
        some ⟨bytesToNat (r'.take 8), List.zipWith KdaLayerBytes.mk ss wins, mla⟩
      else none

/-- A KDA layer fits `(sLen, widths)`: its `S` has `sLen` i32 entries, its windows
the widths, canonical vectors and i32 bases. -/
@[expose] def KdaFits (l : KdaLayerBytes) (shape : Nat × List Nat) : Prop :=
  l.s.length = shape.1 ∧ (∀ m ∈ l.s, -2 ^ 31 ≤ m ∧ m < 2 ^ 31) ∧
    l.windows.map (fun w => w.1.length) = shape.2 ∧
    (∀ w ∈ l.windows, (∀ p ∈ w.1, canonicalPair p) ∧ -2 ^ 31 ≤ w.2 ∧ w.2 < 2 ^ 31)

/-- An MLA layer fits its widths: canonical vectors of those widths. -/
@[expose] def MlaFits (l : MlaLayerBytes) (ws : List Nat) : Prop :=
  l.cache.map List.length = ws ∧ ∀ v ∈ l.cache, ∀ p ∈ v, canonicalPair p

/-- A state fits the shape. -/
@[expose] def StateFits (st : StateBytes) (sh : StateShape) : Prop :=
  st.pos < 2 ^ 64 ∧
    st.kda.length = sh.kda.length ∧ (∀ i (h1 : i < st.kda.length) (h2 : i < sh.kda.length), KdaFits st.kda[i] sh.kda[i]) ∧
    st.mla.length = sh.mla.length ∧ (∀ i (h1 : i < st.mla.length) (h2 : i < sh.mla.length), MlaFits st.mla[i] sh.mla[i])

theorem pWindow_append {w : List (Int × Nat) × Int} (hc : ∀ p ∈ w.1, canonicalPair p)
    (hlo : -2 ^ 31 ≤ w.2) (hhi : w.2 < 2 ^ 31) (rest : List UInt8) :
    pWindow w.1.length ((serializeKF19 w.1 ++ i32LE w.2) ++ rest) = some (w, rest) := by
  unfold pWindow
  rw [List.append_assoc, pKF19_append hc]
  simp [pI32_append hlo hhi]

/-- A list's `i`-th width, read through a `map` equation. -/
theorem getElem_of_map_eq {β : Type} {f : β → Nat} {l : List β} {ws : List Nat} (h : l.map f = ws)
    (i : Nat) (hi : i < ws.length) (hl : i < l.length) : ws[i] = f l[i] := by
  subst h
  simp

theorem pKda_append {l : KdaLayerBytes} {shape : Nat × List Nat} (hf : KdaFits l shape) (rest : List UInt8) :
    pKda shape.1 shape.2 (serializeKda l ++ rest) = some (l, rest) := by
  obtain ⟨hs, hsr, hw, hwc⟩ := hf
  unfold pKda serializeKda
  rw [List.append_assoc, ← hs, pMany_append l.s (fun m hm r => pI32_append (hsr m hm).1 (hsr m hm).2 r)]
  have hlen : (shape.2.map pWindow).length = l.windows.length := by rw [← hw]; simp
  have hseq := pSeq_append (enc := fun w : List (Int × Nat) × Int => serializeKF19 w.1 ++ i32LE w.2)
    (shape.2.map pWindow) l.windows hlen (fun i hi hx rest => by
      simp only [List.getElem_map]
      rw [getElem_of_map_eq hw i (by simpa using hi) hx]
      obtain ⟨hc, hlo, hhi⟩ := hwc l.windows[i] (List.getElem_mem hx)
      exact pWindow_append hc hlo hhi rest) rest
  simp [hseq]

theorem pMla_append {l : MlaLayerBytes} {ws : List Nat} (hf : MlaFits l ws) (rest : List UInt8) :
    pMla ws (serializeMla l ++ rest) = some (l, rest) := by
  obtain ⟨hw, hc⟩ := hf
  unfold pMla serializeMla
  have hlen : (ws.map pKF19).length = l.cache.length := by rw [← hw]; simp
  have hseq := pSeq_append (enc := serializeKF19) (ws.map pKF19) l.cache hlen (fun i hi hx rest => by
      simp only [List.getElem_map]
      rw [getElem_of_map_eq hw i (by simpa using hi) hx]
      exact pKF19_append (hc _ (List.getElem_mem hx)) rest) rest
  simp [hseq]

theorem zip_map_fst_snd {α β : Type} : ∀ (l : List (α × β)), (l.map Prod.fst).zip (l.map Prod.snd) = l
  | [] => rfl
  | (a, b) :: t => by simp [zip_map_fst_snd t]

theorem zipWith_mk_s_windows : ∀ (l : List KdaLayerBytes),
    List.zipWith KdaLayerBytes.mk (l.map (·.s)) (l.map (·.windows)) = l
  | [] => rfl
  | x :: t => by cases x; simp [zipWith_mk_s_windows t]

/-- A fitting layer's windows, in §8.2's order, parse back to themselves. -/
theorem pWins_append {l : KdaLayerBytes} {shape : Nat × List Nat} (hf : KdaFits l shape) (rest : List UInt8) :
    pWins shape.2 (serializeWins l ++ rest) = some (l.windows, rest) := by
  obtain ⟨_, _, hw, hwc⟩ := hf
  unfold pWins serializeWins
  have e1 : l.windows.flatMap (fun w => serializeKF19 w.1) = (l.windows.map Prod.fst).flatMap serializeKF19 := by
    simp [List.flatMap_map]
  have e2 : l.windows.flatMap (fun w => i32LE w.2) = (l.windows.map Prod.snd).flatMap i32LE := by
    simp [List.flatMap_map]
  rw [e1, e2, List.append_assoc]
  have hlen : (shape.2.map pKF19).length = (l.windows.map Prod.fst).length := by rw [← hw]; simp
  have hseq := pSeq_append (enc := serializeKF19) (shape.2.map pKF19) (l.windows.map Prod.fst) hlen
    (fun i hi hx r => by
      simp only [List.getElem_map]
      have hx' : i < l.windows.length := by simpa using hx
      rw [getElem_of_map_eq hw i (by simpa using hi) hx']
      exact pKF19_append ((hwc (l.windows[i]'hx') (List.getElem_mem hx')).1) r)
    ((l.windows.map Prod.snd).flatMap i32LE ++ rest)
  rw [hseq]
  simp only
  have hl2 : shape.2.length = (l.windows.map Prod.snd).length := by rw [← hw]; simp
  rw [hl2, pMany_append (enc := i32LE) (l.windows.map Prod.snd) (fun m hm r => by
      obtain ⟨w, hwm, rfl⟩ := List.mem_map.mp hm
      exact pI32_append (hwc w hwm).2.1 (hwc w hwm).2.2 r) rest]
  simp [zip_map_fst_snd]

/-- The layers' parses on a fitting state, leaving the trailer and anything after it. -/
theorem parseLayers {st : StateBytes} {sh : StateShape} (hf : StateFits st sh) (rest : List UInt8) :
    pSeq (sh.kda.map fun l => pMany pI32 l.1)
        (st.kda.flatMap (fun l => l.s.flatMap i32LE) ++ (st.kda.flatMap serializeWins ++ (st.mla.flatMap serializeMla ++ rest))) =
        some (st.kda.map (·.s), st.kda.flatMap serializeWins ++ (st.mla.flatMap serializeMla ++ rest)) ∧
      pSeq (sh.kda.map fun l => pWins l.2) (st.kda.flatMap serializeWins ++ (st.mla.flatMap serializeMla ++ rest)) =
        some (st.kda.map (·.windows), st.mla.flatMap serializeMla ++ rest) ∧
      pSeq (sh.mla.map pMla) (st.mla.flatMap serializeMla ++ rest) = some (st.mla, rest) := by
  obtain ⟨_, hkl, hk, hml, hm⟩ := hf
  refine ⟨?_, ?_, ?_⟩
  · have e : st.kda.flatMap (fun l => l.s.flatMap i32LE) = (st.kda.map (·.s)).flatMap (fun s => s.flatMap i32LE) := by
      simp [List.flatMap_map]
    rw [e]
    exact pSeq_append (enc := fun s => s.flatMap i32LE) (sh.kda.map fun l => pMany pI32 l.1) (st.kda.map (·.s))
      (by simp [hkl]) (fun i hi hx r => by
        simp only [List.getElem_map]
        obtain ⟨hs, hsr, _, _⟩ := hk i (by simpa using hx) (by simpa using hi)
        rw [← hs]
        exact pMany_append _ (fun m hm r' => pI32_append (hsr m hm).1 (hsr m hm).2 r') r)
      (st.kda.flatMap serializeWins ++ (st.mla.flatMap serializeMla ++ rest))
  · have e : st.kda.flatMap serializeWins = (st.kda.map (·.windows)).flatMap
        (fun w => w.flatMap (fun x => serializeKF19 x.1) ++ w.flatMap (fun x => i32LE x.2)) := by
      rw [List.flatMap_map]
      rfl
    rw [e]
    exact pSeq_append (enc := fun w => w.flatMap (fun x => serializeKF19 x.1) ++ w.flatMap (fun x => i32LE x.2))
      (sh.kda.map fun l => pWins l.2) (st.kda.map (·.windows)) (by simp [hkl]) (fun i hi hx r => by
        simp only [List.getElem_map]
        have := pWins_append (hk i (by simpa using hx) (by simpa using hi)) r
        simpa [serializeWins] using this)
      (st.mla.flatMap serializeMla ++ rest)
  · exact pSeq_append (enc := serializeMla) _ st.mla (by simp [hml]) (fun i hi hx r => by
      simp only [List.getElem_map]
      exact pMla_append (hm i hx (by simpa using hi)) r) _

/-- **The round trip**: a state that fits the shape parses back to itself. -/
theorem parseState_serialize {st : StateBytes} {sh : StateShape} (hf : StateFits st sh) :
    parseState sh (serializeState st) = some st := by
  have hpos := hf.1
  obtain ⟨h0, h1, h2⟩ := parseLayers hf (bytesLE st.pos 8 ++ List.replicate 8 0)
  unfold parseState serializeState
  simp only [List.append_assoc] at h0 h1 h2 ⊢
  rw [h0]
  simp only
  rw [h1]
  simp only
  rw [h2]
  simp only
  have hlen : (bytesLE st.pos 8 ++ List.replicate 8 (0 : UInt8)).length = 16 := by
    simp [bytesLE_length]
  have hdrop : (bytesLE st.pos 8 ++ List.replicate 8 (0 : UInt8)).drop 8 = List.replicate 8 0 := by
    rw [List.drop_left' (bytesLE_length _ _)]
  have htake : (bytesLE st.pos 8 ++ List.replicate 8 (0 : UInt8)).take 8 = bytesLE st.pos 8 := by
    rw [List.take_left' (bytesLE_length _ _)]
  simp only [hlen, hdrop, and_self, ↓reduceIte]
  rw [htake, bytesToNat_bytesLE, Nat.mod_eq_of_lt (by norm_num; omega), zipWith_mk_s_windows]

/-- **Trailing bytes are refused**: nothing may follow a state's 16-byte trailer. -/
theorem parseState_append_ne_nil {st : StateBytes} {sh : StateShape} (hf : StateFits st sh)
    {extra : List UInt8} (he : extra ≠ []) : parseState sh (serializeState st ++ extra) = none := by
  obtain ⟨h0, h1, h2⟩ := parseLayers hf (bytesLE st.pos 8 ++ List.replicate 8 0 ++ extra)
  unfold parseState serializeState
  simp only [List.append_assoc] at h0 h1 h2 ⊢
  rw [h0]
  simp only
  rw [h1]
  simp only
  rw [h2]
  simp only
  split_ifs with hc
  · obtain ⟨hl, _⟩ := hc
    simp only [List.length_append, bytesLE_length, List.length_replicate] at hl
    exact absurd (List.eq_nil_of_length_eq_zero (by omega)) he
  · rfl

/-- What `pSeq` returns satisfies whatever each of its parsers' outputs does. -/
theorem pSeq_out {α : Type} {P : α → Prop} :
    ∀ (ps : List (Parser α)), (∀ p ∈ ps, ∀ bs x r, p bs = some (x, r) → P x) →
      ∀ bs xs r, pSeq ps bs = some (xs, r) → ∀ x ∈ xs, P x
  | [], _, bs, xs, r, h => by
    simp only [pSeq, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, _⟩ := h
    simp
  | p :: ps, hp, bs, xs, r, h => by
    simp only [pSeq] at h
    split at h
    · simp at h
    · rename_i x r1 hx
      split at h
      · simp at h
      · rename_i xs' r2 hxs
        simp only [Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl⟩ := h
        intro y hy
        rcases List.mem_cons.mp hy with rfl | hy'
        · exact hp p (List.mem_cons_self ..) _ _ _ hx
        · exact pSeq_out ps (fun q hq => hp q (List.mem_cons_of_mem _ hq)) _ _ _ hxs y hy'

theorem pKF19_canonical {n : Nat} {bs : List UInt8} {v : List (Int × Nat)} {r : List UInt8}
    (h : pKF19 n bs = some (v, r)) : ∀ p ∈ v, canonicalPair p := by
  unfold pKF19 at h
  split at h
  · simp at h
  · rename_i b r' _
    cases hpk : parseKF19 n b with
    | none => rw [hpk] at h; simp at h
    | some ps =>
      rw [hpk] at h
      simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, _⟩ := h
      exact parseKF19_some_canonical hpk

/-- **Every KF19 pair of a parsed MLA cache is canonical.** -/
theorem parseState_mla_canonical {sh : StateShape} {bs : List UInt8} {st : StateBytes}
    (h : parseState sh bs = some st) : ∀ l ∈ st.mla, ∀ v ∈ l.cache, ∀ p ∈ v, canonicalPair p := by
  unfold parseState at h
  split at h
  · simp at h
  · rename_i ss r0 _
    split at h
    · simp at h
    · rename_i wins r _
      split at h
      · simp at h
      · rename_i mla r' hmla
        split_ifs at h
        simp only [Option.some.injEq] at h
        subst h
        apply pSeq_out (P := fun l : MlaLayerBytes => ∀ v ∈ l.cache, ∀ p ∈ v, canonicalPair p) _ _ _ _ _ hmla
        intro q hq bs' l r'' hl
        obtain ⟨ws, _, rfl⟩ := List.mem_map.mp hq
        unfold pMla at hl
        cases hs : pSeq (ws.map pKF19) bs' with
        | none => rw [hs] at hl; simp at hl
        | some q' =>
          rw [hs] at hl
          simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at hl
          obtain ⟨rfl, _⟩ := hl
          apply pSeq_out (P := fun v : List (Int × Nat) => ∀ p ∈ v, canonicalPair p) _ _ _ _ _ hs
          intro pk hpk bs'' v r3 hv
          obtain ⟨w, _, rfl⟩ := List.mem_map.mp hpk
          exact pKF19_canonical hv

/-! ## The checked view: the §11 key domain -/

/-- **§11's key domain**: a stored DSA indexer key `k` is a value of the machine only when `k = 0` or
`|k| · H · d · 2^30 < 2^63` (`H` the indexer's heads, `d` its key width). -/
@[expose] def isKeyInDomain (H d : Nat) (k : Int) : Bool :=
  k == 0 || decide (k.natAbs * H * d * 2 ^ 30 < 2 ^ 63)

/-- The flat view, kept for the conformance's control: every third vector is taken as a key. The
checked entry point does not use it (a plain two-part row is not a key, and a separate `d` is not a geometry). -/
@[expose] def areKeysInDomain (H d : Nat) : Nat → List (List (Int × Nat)) → Bool
  | _, [] => true
  | i, v :: vs => (i % 3 != 2 || v.all (fun p => isKeyInDomain H d (p.1 * 2 ^ p.2))) && areKeysInDomain H d (i + 1) vs

/-- **Every indexed row's key, in ONE pass**: consume `c_kv`, `k_rot` and the key from the flat cache,
check each key component once, and recur on the predecessor row and the remainder. A successful walk therefore makes
exactly three outer-list steps per row and visits each key component once; an incomplete triple or a leftover part is
refused. -/
@[expose] def keysInDomainRows (H d : Nat) : Nat → List (List (Int × Nat)) → Bool
  | 0, [] => true
  | 0, _ :: _ => false
  | _ + 1, [] => false
  | n + 1, _ckv :: _krot :: key :: rest =>
    key.all (fun p => isKeyInDomain H d (p.1 * 2 ^ p.2)) && keysInDomainRows H d n rest
  | _ + 1, _ => false

/-- **The named key of each indexed row**: on an MLA layer with an indexer, the third vector of every row must be in
the §11 domain at the layout's own head count and key width. A plain layer has no key and contributes nothing. -/
@[expose] def MlaLayerLayout.keysInDomain (l : MlaLayerLayout) (b : MlaLayerBytes) : Bool :=
  match l.indexer with
  | none => true
  | some (H, d) =>
    0 < H && 0 < d && keysInDomainRows H d l.rows b.cache

/-- **The checked view of `parseState`** (§8.7, §11): the bytes of a state under ONE named layout. The structural
parser's widths are derived from the layout, and every indexed row's named key is tested at that layout's head count
and key width; `none` otherwise. `parseState` stays structural (widths, not the domain). -/
@[expose] def parseStateChecked (L : StateLayout) (bs : List UInt8) : Option StateBytes :=
  match parseState L.toShape bs with
  | none => none
  | some st => if (L.mla.zip st.mla).all (fun (l, b) => l.keysInDomain b) then some st else none

/-- What the checked view returns, `parseState` returns, and every indexed row's named key is in the domain. -/
theorem parseStateChecked_sound {L : StateLayout} {bs : List UInt8} {st : StateBytes}
    (h : parseStateChecked L bs = some st) :
    parseState L.toShape bs = some st ∧ (L.mla.zip st.mla).all (fun (l, b) => l.keysInDomain b) = true := by
  unfold parseStateChecked at h
  split at h
  · exact absurd h (by simp)
  · rename_i st' hp
    split at h
    · rename_i hk
      cases h
      exact ⟨hp, hk⟩
    · exact absurd h (by simp)

/-- A state `parseState` reads under the layout, holding an indexed row's key outside the domain, is refused. -/
theorem parseStateChecked_refuses {L : StateLayout} {bs : List UInt8} {st : StateBytes}
    (hp : parseState L.toShape bs = some st)
    (hk : (L.mla.zip st.mla).all (fun (l, b) => l.keysInDomain b) = false) :
    parseStateChecked L bs = none := by
  unfold parseStateChecked
  rw [hp]
  simp [hk]

end K3Q

end
