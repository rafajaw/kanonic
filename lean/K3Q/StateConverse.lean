module

public import Mathlib.Tactic
public import K3Q.KF19Converse

/-!
# The state's bytes: the converse (§8.2)

`StateParse.lean` proves the round trip (`parseState_serialize`) and the trailing
refusal. This file proves the converse: **every byte string `parseState` accepts
under a shape is the serialization of the state it parses to, and that state fits
the shape**. With the round trip: a state has exactly one encoding under a shape.

Each piece's parser gets its "out" lemma (what it accepted is its serializer's
bytes, followed by the rest): `pI32_out`, `pKF19_out`, `pMany_out`,
`pSeq_map_out`, `pWindow_out`, `pKda_out`, `pMla_out`; then
`parseState_converse`. What the converse gives that was only claimed before: a
parsed state's trailer is exactly `pos` as 8 bytes and 8 zero bytes, and every
KF19 pair of a parsed state (the KDA windows' and the MLA caches') is canonical,
both as parts of `StateFits`.
-/

public section

namespace K3Q

/-- **Four bytes are the encoding of their i32**, and it is in range. -/
theorem i32LE_i32Decode {bs : List UInt8} (h : bs.length = 4) :
    i32LE (i32Decode bs) = bs ∧ -2 ^ 31 ≤ i32Decode bs ∧ i32Decode bs < 2 ^ 31 := by
  have hlt := bytesToNat_lt bs
  rw [h] at hlt
  have hn : i32Nat (i32Decode bs) = bytesToNat bs := by
    unfold i32Nat i32Decode
    split_ifs with h' <;> omega
  refine ⟨?_, ?_, ?_⟩
  · unfold i32LE
    rw [hn]
    have := bytesLE_bytesToNat bs
    rw [h] at this
    exact this
  · unfold i32Decode; split_ifs <;> omega
  · unfold i32Decode; split_ifs <;> omega

theorem pI32_out {bs r : List UInt8} {m : Int} (h : pI32 bs = some (m, r)) :
    bs = i32LE m ++ r ∧ -2 ^ 31 ≤ m ∧ m < 2 ^ 31 := by
  unfold pI32 at h
  cases ht : pTake 4 bs with
  | none => rw [ht] at h; simp at h
  | some q =>
    rw [ht] at h
    obtain ⟨b, r'⟩ := q
    simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    obtain ⟨e, l⟩ := pTake_out ht
    obtain ⟨h1, h2, h3⟩ := i32LE_i32Decode l
    exact ⟨by rw [h1]; exact e, h2, h3⟩

theorem pKF19_out {n : Nat} {bs r : List UInt8} {v : List (Int × Nat)} (h : pKF19 n bs = some (v, r)) :
    bs = serializeKF19 v ++ r ∧ v.length = n ∧ ∀ p ∈ v, canonicalPair p := by
  have hc := pKF19_canonical h
  unfold pKF19 at h
  split at h
  · simp at h
  · rename_i b r' hb
    cases hpk : parseKF19 n b with
    | none => rw [hpk] at h; simp at h
    | some ps =>
      rw [hpk] at h
      simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      obtain ⟨e, l⟩ := pTake_out hb
      obtain ⟨s, len⟩ := parseKF19_converse l hpk
      exact ⟨by rw [s]; exact e, len, hc⟩

/-- `pMany`'s out lemma, for any parser with one. -/
theorem pMany_out {α : Type} {p : Parser α} {enc : α → List UInt8} {P : α → Prop}
    (hp : ∀ bs x r, p bs = some (x, r) → bs = enc x ++ r ∧ P x) :
    ∀ (k : Nat) {bs r : List UInt8} {xs : List α}, pMany p k bs = some (xs, r) →
      bs = xs.flatMap enc ++ r ∧ xs.length = k ∧ ∀ x ∈ xs, P x
  | 0, bs, r, xs, h => by
    simp only [pMany, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    simp
  | k + 1, bs, r, xs, h => by
    simp only [pMany] at h
    split at h
    · simp at h
    · rename_i x r1 hx
      split at h
      · simp at h
      · rename_i xs' r2 hxs
        simp only [Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl⟩ := h
        obtain ⟨hb1, hx1⟩ := hp _ _ _ hx
        obtain ⟨hb2, hl2, ht2⟩ := pMany_out hp k hxs
        refine ⟨?_, by simp [hl2], ?_⟩
        · rw [hb1, hb2]; simp
        · intro t ht
          rcases List.mem_cons.mp ht with rfl | ht'
          · exact hx1
          · exact ht2 t ht'

/-- `pSeq`'s out lemma over a list of shapes: each value fits its own shape. -/
theorem pSeq_map_out {α σ : Type} {f : σ → Parser α} {enc : α → List UInt8} {Q : σ → α → Prop}
    (hf : ∀ s bs x r, f s bs = some (x, r) → bs = enc x ++ r ∧ Q s x) :
    ∀ (ss : List σ) {bs r : List UInt8} {xs : List α}, pSeq (ss.map f) bs = some (xs, r) →
      bs = xs.flatMap enc ++ r ∧ xs.length = ss.length ∧
        ∀ i (h1 : i < xs.length) (h2 : i < ss.length), Q ss[i] xs[i]
  | [], bs, r, xs, h => by
    simp only [List.map_nil, pSeq, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    simp
  | s :: ss, bs, r, xs, h => by
    simp only [List.map_cons, pSeq] at h
    split at h
    · simp at h
    · rename_i x r1 hx
      split at h
      · simp at h
      · rename_i xs' r2 hxs
        simp only [Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl⟩ := h
        obtain ⟨hb1, hq1⟩ := hf _ _ _ _ hx
        obtain ⟨hb2, hl2, hq2⟩ := pSeq_map_out hf ss hxs
        refine ⟨by rw [hb1, hb2]; simp, by simp [hl2], ?_⟩
        intro i h1 h2
        cases i with
        | zero => simpa using hq1
        | succ i => simpa using hq2 i (by simpa using h1) (by simpa using h2)

theorem pWindow_out {w : Nat} {bs r : List UInt8} {x : List (Int × Nat) × Int} (h : pWindow w bs = some (x, r)) :
    bs = (serializeKF19 x.1 ++ i32LE x.2) ++ r ∧
      x.1.length = w ∧ (∀ p ∈ x.1, canonicalPair p) ∧ -2 ^ 31 ≤ x.2 ∧ x.2 < 2 ^ 31 := by
  unfold pWindow at h
  split at h
  · simp at h
  · rename_i v r1 hv
    cases hi : pI32 r1 with
    | none => rw [hi] at h; simp at h
    | some q =>
      rw [hi] at h
      obtain ⟨m, r2⟩ := q
      simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      obtain ⟨e1, l1, c1⟩ := pKF19_out hv
      obtain ⟨e2, lo, hi'⟩ := pI32_out hi
      exact ⟨by rw [e1, e2]; simp, l1, c1, lo, hi'⟩

theorem pKda_out {sLen : Nat} {ws : List Nat} {bs r : List UInt8} {l : KdaLayerBytes}
    (h : pKda sLen ws bs = some (l, r)) : bs = serializeKda l ++ r ∧ KdaFits l (sLen, ws) := by
  unfold pKda at h
  split at h
  · simp at h
  · rename_i s r1 hs
    cases hw : pSeq (ws.map pWindow) r1 with
    | none => rw [hw] at h; simp at h
    | some q =>
      rw [hw] at h
      obtain ⟨wins, r2⟩ := q
      simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      obtain ⟨e1, l1, t1⟩ := pMany_out (enc := i32LE) (P := fun m => -2 ^ 31 ≤ m ∧ m < 2 ^ 31)
        (fun _ _ _ h => pI32_out h) sLen hs
      obtain ⟨e2, l2, t2⟩ := pSeq_map_out (f := pWindow) (enc := fun w => serializeKF19 w.1 ++ i32LE w.2)
        (Q := fun w x => x.1.length = w ∧ (∀ p ∈ x.1, canonicalPair p) ∧ -2 ^ 31 ≤ x.2 ∧ x.2 < 2 ^ 31)
        (fun _ _ _ _ h => pWindow_out h) ws hw
      refine ⟨?_, ?_⟩
      · unfold serializeKda
        rw [e1, e2]
        simp
      · unfold KdaFits
        dsimp only
        refine ⟨l1, t1, ?_, ?_⟩
        · apply List.ext_getElem
          · simp [l2]
          · intro i h1 h2
            simp only [List.getElem_map]
            exact (t2 i (by simpa using h1) h2).1
        · intro w hw'
          obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hw'
          exact (t2 i hi (l2 ▸ hi)).2

theorem pMla_out {ws : List Nat} {bs r : List UInt8} {l : MlaLayerBytes} (h : pMla ws bs = some (l, r)) :
    bs = serializeMla l ++ r ∧ MlaFits l ws := by
  unfold pMla at h
  cases hs : pSeq (ws.map pKF19) bs with
  | none => rw [hs] at h; simp at h
  | some q =>
    rw [hs] at h
    obtain ⟨cache, r1⟩ := q
    simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    obtain ⟨e, l2, t2⟩ := pSeq_map_out (f := pKF19) (enc := serializeKF19)
      (Q := fun w v => v.length = w ∧ ∀ p ∈ v, canonicalPair p) (fun _ _ _ _ h => pKF19_out h) ws hs
    refine ⟨?_, ?_⟩
    · unfold serializeMla
      exact e
    · unfold MlaFits
      dsimp only
      refine ⟨?_, ?_⟩
      · apply List.ext_getElem
        · simp [l2]
        · intro i h1 h2
          simp only [List.getElem_map]
          exact (t2 i (by simpa using h1) h2).1
      · intro v hv
        obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hv
        exact (t2 i hi (l2 ▸ hi)).2

/-- A KDA layer's windows as `pWins` reads them: the vectors, then the bases. -/
@[expose] def winsEnc (w : List (List (Int × Nat) × Int)) : List UInt8 :=
  w.flatMap (fun x => serializeKF19 x.1) ++ w.flatMap (fun x => i32LE x.2)

theorem pWins_out {ws : List Nat} {bs r : List UInt8} {w : List (List (Int × Nat) × Int)}
    (h : pWins ws bs = some (w, r)) :
    bs = winsEnc w ++ r ∧ w.map (fun x => x.1.length) = ws ∧
      ∀ x ∈ w, (∀ p ∈ x.1, canonicalPair p) ∧ -2 ^ 31 ≤ x.2 ∧ x.2 < 2 ^ 31 := by
  unfold pWins at h
  split at h
  · simp at h
  · rename_i vs r1 hv
    cases hb : pMany pI32 ws.length r1 with
    | none => rw [hb] at h; simp at h
    | some q =>
      rw [hb] at h
      obtain ⟨bases, r2⟩ := q
      simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      obtain ⟨e1, l1, t1⟩ := pSeq_map_out (f := pKF19) (enc := serializeKF19)
        (Q := fun w v => v.length = w ∧ ∀ p ∈ v, canonicalPair p) (fun _ _ _ _ h => pKF19_out h) ws hv
      obtain ⟨e2, l2, t2⟩ := pMany_out (enc := i32LE) (P := fun m => -2 ^ 31 ≤ m ∧ m < 2 ^ 31)
        (fun _ _ _ h => pI32_out h) ws.length hb
      have hf : (vs.zip bases).map Prod.fst = vs := List.map_fst_zip (by omega)
      have hs : (vs.zip bases).map Prod.snd = bases := List.map_snd_zip (by omega)
      refine ⟨?_, ?_, ?_⟩
      · unfold winsEnc
        rw [flatMap_fst, hf, show (vs.zip bases).flatMap (fun x => i32LE x.2) = ((vs.zip bases).map Prod.snd).flatMap i32LE
          by simp [List.flatMap_map], hs, e1, e2]
        simp
      · rw [show (vs.zip bases).map (fun x => x.1.length) = ((vs.zip bases).map Prod.fst).map List.length by
          simp [List.map_map], hf]
        apply List.ext_getElem
        · simp [l1]
        · intro i h1 h2
          simp only [List.getElem_map]
          exact (t1 i (by simpa using h1) (by simpa using h2)).1
      · intro x hx
        have hx1 := (List.of_mem_zip hx).1
        have hx2 := (List.of_mem_zip hx).2
        obtain ⟨i, hi, hvi⟩ := List.getElem_of_mem hx1
        refine ⟨?_, t2 x.2 hx2⟩
        rw [← hvi]
        exact (t1 i hi (by omega)).2

theorem zipWith_mk_flatMap_s : ∀ (ss : List (List Int)) (ws : List (List (List (Int × Nat) × Int))),
    ss.length = ws.length →
    (List.zipWith KdaLayerBytes.mk ss ws).flatMap (fun l => l.s.flatMap i32LE) = ss.flatMap (fun s => s.flatMap i32LE)
  | [], [], _ => rfl
  | s :: ss, w :: ws, h => by
    simp only [List.zipWith_cons_cons, List.flatMap_cons]
    rw [zipWith_mk_flatMap_s ss ws (by simpa using h)]
  | [], _ :: _, h => by simp at h
  | _ :: _, [], h => by simp at h

theorem zipWith_mk_flatMap_w : ∀ (ss : List (List Int)) (ws : List (List (List (Int × Nat) × Int))),
    ss.length = ws.length →
    (List.zipWith KdaLayerBytes.mk ss ws).flatMap serializeWins = ws.flatMap winsEnc
  | [], [], _ => rfl
  | s :: ss, w :: ws, h => by
    simp only [List.zipWith_cons_cons, List.flatMap_cons]
    rw [zipWith_mk_flatMap_w ss ws (by simpa using h)]
    rfl
  | [], _ :: _, h => by simp at h
  | _ :: _, [], h => by simp at h

/-- **The converse**: an accepted string is the serialization of the state it parses
to, and that state fits the shape. -/
theorem parseState_converse {sh : StateShape} {bs : List UInt8} {st : StateBytes}
    (h : parseState sh bs = some st) : serializeState st = bs ∧ StateFits st sh := by
  unfold parseState at h
  split at h
  · simp at h
  · rename_i ss r0 hs
    split at h
    · simp at h
    · rename_i wins r hw
      split at h
      · simp at h
      · rename_i mla r' hm
        split_ifs at h with ht
        simp only [Option.some.injEq] at h
        subst h
        obtain ⟨_, hz⟩ := ht
        obtain ⟨e0, l0, t0⟩ := pSeq_map_out (f := fun l : Nat × List Nat => pMany pI32 l.1)
          (enc := fun s => s.flatMap i32LE) (Q := fun l x => x.length = l.1 ∧ ∀ m ∈ x, -2 ^ 31 ≤ m ∧ m < 2 ^ 31)
          (fun _ _ _ _ h => pMany_out (enc := i32LE) (P := fun m => -2 ^ 31 ≤ m ∧ m < 2 ^ 31)
            (fun _ _ _ h => pI32_out h) _ h) sh.kda hs
        obtain ⟨e1, l1, t1⟩ := pSeq_map_out (f := fun l : Nat × List Nat => pWins l.2) (enc := winsEnc)
          (Q := fun l x => x.map (fun w => w.1.length) = l.2 ∧
            ∀ w ∈ x, (∀ p ∈ w.1, canonicalPair p) ∧ -2 ^ 31 ≤ w.2 ∧ w.2 < 2 ^ 31)
          (fun _ _ _ _ h => pWins_out h) sh.kda hw
        obtain ⟨e2, l2, t2⟩ := pSeq_map_out (f := pMla) (enc := serializeMla)
          (Q := fun s x => MlaFits x s) (fun _ _ _ _ h => pMla_out h) sh.mla hm
        have h8 : (r'.take 8).length = 8 := by
          have := congrArg List.length hz
          simp only [List.length_drop, List.length_replicate] at this
          simp; omega
        have hb := bytesLE_bytesToNat (r'.take 8)
        rw [h8] at hb
        have htr : r' = bytesLE (bytesToNat (r'.take 8)) 8 ++ List.replicate 8 0 := by
          rw [hb, ← hz]
          exact (List.take_append_drop 8 r').symm
        have hsw : ss.length = wins.length := by omega
        refine ⟨?_, ?_⟩
        · unfold serializeState
          dsimp only
          rw [zipWith_mk_flatMap_s ss wins hsw, zipWith_mk_flatMap_w ss wins hsw, e0, e1, e2]
          conv_rhs => rw [htr]
          simp
        · unfold StateFits
          dsimp only
          have hzl : (List.zipWith KdaLayerBytes.mk ss wins).length = sh.kda.length := by
            simp [List.length_zipWith]; omega
          refine ⟨?_, hzl, ?_, l2, fun i h1 h2 => t2 i h1 h2⟩
          · have := bytesToNat_lt (r'.take 8)
            rw [h8] at this
            exact lt_of_lt_of_eq this (by norm_num)
          · intro i h1 h2
            have hi0 : i < ss.length := by omega
            have hi1 : i < wins.length := by omega
            rw [List.getElem_zipWith]
            obtain ⟨a1, a2⟩ := t0 i hi0 h2
            obtain ⟨b1, b2⟩ := t1 i hi1 h2
            unfold KdaFits
            exact ⟨a1, a2, b1, b2⟩

end K3Q

end
