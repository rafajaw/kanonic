module

public import Mathlib.Tactic
public import K3Q.RequestWire

/-!
# The decision request's bytes (§8.8)

`kanonic_dispute::wire::encode_decision_request`: the tag `DECISION_REQUEST`, then
`spec_root ‖ model_root ‖ start state root ‖ n_in ‖ input tokens ‖ n_opt ‖ options ‖
temperature_q12 ‖ client_nonce ‖ state_commit_interval`. The decoder refuses another
tag, a count above `2^24` or past the bytes left, an option at or above `2^32` (an
option is a `u32`), a short buffer and trailing bytes.

What is proved:
- `decodeDecision_encode`: a well-formed decision request decodes back to itself;
- `decodeDecision_append_ne_nil`: trailing bytes are refused;
- `encodeDecision_decode`: every accepted string is the encoding of the well-formed
  request it decodes to: **exactly one encoding**.
-/

public section

namespace K3Q

@[expose] def DECISION_REQUEST_TAG : List UInt8 := "kanonic:k3q:decision-request:v1".toUTF8.toList

/-- A decision request as its bytes see it. -/
structure DecBytes where
  spec : List UInt8
  model : List UInt8
  state : List UInt8
  input : List Nat
  options : List Nat
  temp : Nat
  nonce : List UInt8
  k : Nat
  deriving DecidableEq

@[expose] def encodeDecision (r : DecBytes) : List UInt8 :=
  DECISION_REQUEST_TAG ++ r.spec ++ r.model ++ r.state ++ u64Bytes r.input.length ++ r.input.flatMap u64Bytes ++
    u64Bytes r.options.length ++ r.options.flatMap u64Bytes ++ u64Bytes r.temp ++ r.nonce ++ u64Bytes r.k

/-- An option: a u64 below `2^32`. -/
@[expose] def pOption : Parser Nat := fun bs =>
  match pU64 bs with
  | none => none
  | some (o, r) => if o < 2 ^ 32 then some (o, r) else none

@[expose] def decodeDecision (bs : List UInt8) : Option DecBytes :=
  match pTake DECISION_REQUEST_TAG.length bs with
  | none => none
  | some (tag, r0) =>
  if tag ≠ DECISION_REQUEST_TAG then none else
  match pTake 32 r0 with
  | none => none
  | some (spec, r1) =>
  match pTake 32 r1 with
  | none => none
  | some (model, r2) =>
  match pTake 32 r2 with
  | none => none
  | some (state, r3) =>
  match pCount r3 with
  | none => none
  | some (n, r4) =>
  match pMany pU64 n r4 with
  | none => none
  | some (input, r5) =>
  match pCount r5 with
  | none => none
  | some (m, r6) =>
  match pMany pOption m r6 with
  | none => none
  | some (options, r7) =>
  match pU64 r7 with
  | none => none
  | some (temp, r8) =>
  match pTake 32 r8 with
  | none => none
  | some (nonce, r9) =>
  match pU64 r9 with
  | none => none
  | some (k, r10) => if r10 = [] then some ⟨spec, model, state, input, options, temp, nonce, k⟩ else none

/-- A decision request is well formed for its bytes. -/
@[expose] def DecOk (r : DecBytes) : Prop :=
  r.spec.length = 32 ∧ r.model.length = 32 ∧ r.state.length = 32 ∧ r.nonce.length = 32 ∧
    r.input.length ≤ 2 ^ 24 ∧ (∀ t ∈ r.input, t < 2 ^ 64) ∧ r.options.length ≤ 2 ^ 24 ∧
    (∀ o ∈ r.options, o < 2 ^ 32) ∧ r.temp < 2 ^ 64 ∧ r.k < 2 ^ 64

theorem pOption_append {o : Nat} (h : o < 2 ^ 32) (rest : List UInt8) :
    pOption (u64Bytes o ++ rest) = some (o, rest) := by
  unfold pOption
  rw [pU64_append (by omega)]
  have : o < 4294967296 := by norm_num at h; exact h
  simp [this]

theorem pCount_append {xs : List Nat} (hn : xs.length ≤ 2 ^ 24) (rest : List UInt8) :
    pCount (u64Bytes xs.length ++ (xs.flatMap u64Bytes ++ rest)) =
      some (xs.length, xs.flatMap u64Bytes ++ rest) := by
  unfold pCount
  rw [pU64_append (by omega)]
  simp only
  have hle : 8 * xs.length ≤ (xs.flatMap u64Bytes ++ rest).length := by
    rw [List.length_append, flatMap_u64_length]; omega
  simp only [hn, hle, and_self, ↓reduceIte]

theorem decodeDecision_prefix {r : DecBytes} (h : DecOk r) (rest : List UInt8) :
    decodeDecision (encodeDecision r ++ rest) = if rest = [] then some r else none := by
  obtain ⟨hs, hm, hst, hn, hin, hts, hon, hos, hte, hk⟩ := h
  unfold decodeDecision encodeDecision
  simp only [List.append_assoc]
  rw [pTake_append]; simp only [ne_eq, not_true_eq_false, ↓reduceIte]
  rw [pTake32_append hs]; simp only
  rw [pTake32_append hm]; simp only
  rw [pTake32_append hst]; simp only
  rw [pCount_append hin]; simp only
  rw [pMany_append (enc := u64Bytes) r.input (fun t ht r' => pU64_append (hts t ht) r')]; simp only
  rw [pCount_append hon]; simp only
  rw [pMany_append (enc := u64Bytes) r.options (fun o ho r' => pOption_append (hos o ho) r')]; simp only
  rw [pU64_append hte]; simp only
  rw [pTake32_append hn]; simp only
  rw [pU64_append hk]

theorem decodeDecision_encode {r : DecBytes} (h : DecOk r) : decodeDecision (encodeDecision r) = some r := by
  simpa using decodeDecision_prefix h []

theorem decodeDecision_append_ne_nil {r : DecBytes} (h : DecOk r) {extra : List UInt8} (he : extra ≠ []) :
    decodeDecision (encodeDecision r ++ extra) = none := by
  rw [decodeDecision_prefix h extra]
  simp [he]

theorem pOption_out {bs r : List UInt8} {o : Nat} (h : pOption bs = some (o, r)) :
    bs = u64Bytes o ++ r ∧ o < 2 ^ 32 := by
  unfold pOption at h
  cases hc : pU64 bs with
  | none => rw [hc] at h; simp at h
  | some q =>
    rw [hc] at h
    obtain ⟨o', r'⟩ := q
    simp only at h
    split_ifs at h with ho
    simp only [Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    exact ⟨(pU64_out hc).1, ho⟩

theorem pMany_option_out : ∀ (k : Nat) {bs r : List UInt8} {xs : List Nat}, pMany pOption k bs = some (xs, r) →
    bs = xs.flatMap u64Bytes ++ r ∧ xs.length = k ∧ ∀ o ∈ xs, o < 2 ^ 32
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
        obtain ⟨hb1, hx32⟩ := pOption_out hx
        obtain ⟨hb2, hl2, ht2⟩ := pMany_option_out k hxs
        refine ⟨?_, by simp [hl2], ?_⟩
        · rw [hb1, hb2]; simp
        · intro t ht
          rcases List.mem_cons.mp ht with rfl | ht'
          · exact hx32
          · exact ht2 t ht'

theorem pCount_out {bs r : List UInt8} {n : Nat} (h : pCount bs = some (n, r)) :
    bs = u64Bytes n ++ r ∧ n ≤ 2 ^ 24 := by
  unfold pCount at h
  cases hc : pU64 bs with
  | none => rw [hc] at h; simp at h
  | some q =>
    rw [hc] at h
    obtain ⟨n', r'⟩ := q
    simp only at h
    split_ifs at h with hb
    simp only [Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    exact ⟨(pU64_out hc).1, hb.1⟩

/-- **One encoding**: an accepted string is the encoding of the well-formed request it decodes to. -/
theorem encodeDecision_decode {bs : List UInt8} {r : DecBytes} (h : decodeDecision bs = some r) :
    encodeDecision r = bs ∧ DecOk r := by
  unfold decodeDecision at h
  split at h; · simp at h
  rename_i tag r0 h0
  split_ifs at h with htag
  split at h; · simp at h
  rename_i spec r1 h1
  split at h; · simp at h
  rename_i model r2 h2
  split at h; · simp at h
  rename_i state r3 h3
  split at h; · simp at h
  rename_i n r4 h4
  split at h; · simp at h
  rename_i input r5 h5
  split at h; · simp at h
  rename_i m r6 h6
  split at h; · simp at h
  rename_i options r7 h7
  split at h; · simp at h
  rename_i temp r8 h8
  split at h; · simp at h
  rename_i nonce r9 h9
  split at h; · simp at h
  rename_i k r10 h10
  split_ifs at h with hr
  simp only [Option.some.injEq] at h
  subst h hr
  rw [not_not] at htag
  subst htag
  obtain ⟨e0, _⟩ := pTake_out h0
  obtain ⟨e1, l1⟩ := pTake_out h1
  obtain ⟨e2, l2⟩ := pTake_out h2
  obtain ⟨e3, l3⟩ := pTake_out h3
  obtain ⟨e4, b4⟩ := pCount_out h4
  obtain ⟨e5, l5, t5⟩ := pMany_u64_out _ h5
  obtain ⟨e6, b6⟩ := pCount_out h6
  obtain ⟨e7, l7, t7⟩ := pMany_option_out _ h7
  obtain ⟨e8, te⟩ := pU64_out h8
  obtain ⟨e9, l9⟩ := pTake_out h9
  obtain ⟨e10, k64⟩ := pU64_out h10
  refine ⟨?_, l1, l2, l3, l9, by rw [l5]; exact b4, t5, by rw [l7]; exact b6, t7, te, k64⟩
  unfold encodeDecision
  simp only [List.append_assoc]
  rw [e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, l5, l7]
  simp

end K3Q

end
