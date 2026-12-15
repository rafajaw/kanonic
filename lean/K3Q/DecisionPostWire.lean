module

public import Mathlib.Tactic
public import K3Q.DecisionWire

/-!
# A decision post's bytes (§8.8)

`kanonic_dispute::wire::encode_decision_post`: the tag `DECISION_POST`, then
`index ‖ ops_root ‖ count ‖ score`, each score entry a `u32` carried as a u64. The
decoder refuses another tag, a count above `2^24` or past the bytes left, an entry at
or above `2^32`, a short buffer and trailing bytes.

What is proved: a well-formed decision post round-trips (`decodeDecPost_encode`),
trailing bytes are refused (`decodeDecPost_append_ne_nil`), and every accepted string
is the encoding of the well-formed post it decodes to (`encodeDecPost_decode`):
**exactly one encoding**.
-/

public section

namespace K3Q

@[expose] def DECISION_POST_TAG : List UInt8 := "kanonic:k3q:decision-post:v1".toUTF8.toList

/-- A decision post as its bytes see it. -/
structure DecPostBytes where
  index : Nat
  opsRoot : List UInt8
  score : List Nat
  deriving DecidableEq

@[expose] def encodeDecPost (p : DecPostBytes) : List UInt8 :=
  DECISION_POST_TAG ++ u64Bytes p.index ++ p.opsRoot ++ u64Bytes p.score.length ++ p.score.flatMap u64Bytes

@[expose] def decodeDecPost (bs : List UInt8) : Option DecPostBytes :=
  match pTake DECISION_POST_TAG.length bs with
  | none => none
  | some (tag, r0) =>
  if tag ≠ DECISION_POST_TAG then none else
  match pU64 r0 with
  | none => none
  | some (j, r1) =>
  match pTake 32 r1 with
  | none => none
  | some (root, r2) =>
  match pCount r2 with
  | none => none
  | some (n, r3) =>
  match pMany pOption n r3 with
  | none => none
  | some (score, r4) => if r4 = [] then some ⟨j, root, score⟩ else none

/-- A decision post is well formed for its bytes. -/
@[expose] def DecPostOk (p : DecPostBytes) : Prop :=
  p.index < 2 ^ 64 ∧ p.opsRoot.length = 32 ∧ p.score.length ≤ 2 ^ 24 ∧ ∀ x ∈ p.score, x < 2 ^ 32

theorem decodeDecPost_prefix {p : DecPostBytes} (h : DecPostOk p) (rest : List UInt8) :
    decodeDecPost (encodeDecPost p ++ rest) = if rest = [] then some p else none := by
  obtain ⟨hj, hr, hn, hs⟩ := h
  unfold decodeDecPost encodeDecPost
  simp only [List.append_assoc]
  rw [pTake_append]; simp only [ne_eq, not_true_eq_false, ↓reduceIte]
  rw [pU64_append hj]; simp only
  rw [pTake32_append hr]; simp only
  rw [pCount_append hn]; simp only
  rw [pMany_append (enc := u64Bytes) p.score (fun x hx r' => pOption_append (hs x hx) r')]

theorem decodeDecPost_encode {p : DecPostBytes} (h : DecPostOk p) : decodeDecPost (encodeDecPost p) = some p := by
  simpa using decodeDecPost_prefix h []

theorem decodeDecPost_append_ne_nil {p : DecPostBytes} (h : DecPostOk p) {extra : List UInt8} (he : extra ≠ []) :
    decodeDecPost (encodeDecPost p ++ extra) = none := by
  rw [decodeDecPost_prefix h extra]
  simp [he]

/-- **One encoding.** -/
theorem encodeDecPost_decode {bs : List UInt8} {p : DecPostBytes} (h : decodeDecPost bs = some p) :
    encodeDecPost p = bs ∧ DecPostOk p := by
  unfold decodeDecPost at h
  split at h; · simp at h
  rename_i tag r0 h0
  split_ifs at h with htag
  split at h; · simp at h
  rename_i j r1 h1
  split at h; · simp at h
  rename_i root r2 h2
  split at h; · simp at h
  rename_i n r3 h3
  split at h; · simp at h
  rename_i score r4 h4
  split_ifs at h with hr
  simp only [Option.some.injEq] at h
  subst h hr
  rw [not_not] at htag
  subst htag
  obtain ⟨e0, _⟩ := pTake_out h0
  obtain ⟨e1, j64⟩ := pU64_out h1
  obtain ⟨e2, l2⟩ := pTake_out h2
  obtain ⟨e3, b3⟩ := pCount_out h3
  obtain ⟨e4, l4, t4⟩ := pMany_option_out _ h4
  refine ⟨?_, j64, l2, by rw [l4]; exact b3, t4⟩
  unfold encodeDecPost
  simp only [List.append_assoc]
  rw [e0, e1, e2, e3, e4, l4]
  simp

end K3Q

end
