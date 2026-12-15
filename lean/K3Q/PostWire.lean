module

public import Mathlib.Tactic
public import K3Q.RequestWire

/-!
# A trench post's bytes (§8.5)

`kanonic_dispute::wire::encode_post`: `j ‖ count ‖ ids ‖ ops_root`, integers u64
little-endian, under the request's decoding rules (a count above `2^24` or past the
bytes left is refused, and so are a short buffer and trailing bytes).

What is proved, as for the request (`RequestWire.lean`):
- `decodePost_encode`: a well-formed post decodes back to itself;
- `decodePost_append_ne_nil`: trailing bytes are refused;
- `encodePost_decode`: every accepted string is the encoding of the well-formed post
  it decodes to. So a post has **exactly one encoding**.
-/

public section

namespace K3Q

/-- A trench post as its bytes see it. -/
structure PostBytes where
  index : Nat
  ids : List Nat
  opsRoot : List UInt8
  deriving DecidableEq

@[expose] def encodePost (p : PostBytes) : List UInt8 :=
  u64Bytes p.index ++ u64Bytes p.ids.length ++ p.ids.flatMap u64Bytes ++ p.opsRoot

@[expose] def decodePost (bs : List UInt8) : Option PostBytes :=
  match pU64 bs with
  | none => none
  | some (j, r1) =>
  match pCount r1 with
  | none => none
  | some (n, r2) =>
  match pMany pU64 n r2 with
  | none => none
  | some (ids, r3) =>
  match pTake 32 r3 with
  | none => none
  | some (root, r4) => if r4 = [] then some ⟨j, ids, root⟩ else none

/-- A post is well formed for its bytes. -/
@[expose] def PostOk (p : PostBytes) : Prop :=
  p.index < 2 ^ 64 ∧ p.ids.length ≤ 2 ^ 24 ∧ (∀ t ∈ p.ids, t < 2 ^ 64) ∧ p.opsRoot.length = 32

theorem decodePost_prefix {p : PostBytes} (h : PostOk p) (rest : List UInt8) :
    decodePost (encodePost p ++ rest) = if rest = [] then some p else none := by
  obtain ⟨hj, hn, ht, hr⟩ := h
  unfold decodePost encodePost
  simp only [List.append_assoc]
  rw [pU64_append hj]; simp only
  have hcount : pCount (u64Bytes p.ids.length ++ (p.ids.flatMap u64Bytes ++ (p.opsRoot ++ rest))) =
      some (p.ids.length, p.ids.flatMap u64Bytes ++ (p.opsRoot ++ rest)) := by
    unfold pCount
    rw [pU64_append (by omega)]
    simp only
    have hle : 8 * p.ids.length ≤ (p.ids.flatMap u64Bytes ++ (p.opsRoot ++ rest)).length := by
      rw [List.length_append, flatMap_u64_length]
      omega
    simp only [hn, hle, and_self, ↓reduceIte]
  rw [hcount]; simp only
  rw [pMany_append (enc := u64Bytes) p.ids (fun t h' r' => pU64_append (ht t h') r')]; simp only
  rw [pTake32_append hr]

theorem decodePost_encode {p : PostBytes} (h : PostOk p) : decodePost (encodePost p) = some p := by
  simpa using decodePost_prefix h []

theorem decodePost_append_ne_nil {p : PostBytes} (h : PostOk p) {extra : List UInt8} (he : extra ≠ []) :
    decodePost (encodePost p ++ extra) = none := by
  rw [decodePost_prefix h extra]
  simp [he]

/-- **One encoding**: an accepted string is the encoding of the well-formed post it decodes to. -/
theorem encodePost_decode {bs : List UInt8} {p : PostBytes} (h : decodePost bs = some p) :
    encodePost p = bs ∧ PostOk p := by
  unfold decodePost at h
  split at h; · simp at h
  rename_i j r1 h1
  split at h; · simp at h
  rename_i n r2 h2
  split at h; · simp at h
  rename_i ids r3 h3
  split at h; · simp at h
  rename_i root r4 h4
  split_ifs at h with hr
  simp only [Option.some.injEq] at h
  subst h hr
  obtain ⟨e1, j64⟩ := pU64_out h1
  unfold pCount at h2
  cases hc : pU64 r1 with
  | none => rw [hc] at h2; simp at h2
  | some q =>
    rw [hc] at h2
    obtain ⟨n', r2'⟩ := q
    simp only at h2
    split_ifs at h2 with hb
    simp only [Option.some.injEq, Prod.mk.injEq] at h2
    obtain ⟨rfl, rfl⟩ := h2
    obtain ⟨e2, _⟩ := pU64_out hc
    obtain ⟨e3, l3, t64⟩ := pMany_u64_out _ h3
    obtain ⟨e4, l4⟩ := pTake_out h4
    refine ⟨?_, j64, by rw [l3]; exact hb.1, t64, l4⟩
    unfold encodePost
    simp only [List.append_assoc]
    rw [e1, e2, e3, e4, l3]
    simp

end K3Q

end
