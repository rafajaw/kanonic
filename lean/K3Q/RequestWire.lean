module

public import Mathlib.Tactic
public import K3Q.StateParse

/-!
# The request's bytes (§8.4)

`kanonic_dispute::wire::encode_request`: integers u64 little-endian, digests 32
bytes, the token list prefixed by its count:

```
spec_root ‖ model_root ‖ start state root ‖ n_in ‖ input tokens ‖ max_output_tokens ‖ temperature_q12 ‖ top_p_q16
‖ client_nonce ‖ state_commit_interval
```

A decoder refuses a count above `2^24` or past the bytes left, a short buffer and
trailing bytes, so a request has exactly one encoding.

What is proved:
- `decodeRequest_encode`: a well-formed request (32-byte digests and nonce, at most
  `2^24` input tokens, every integer below `2^64`) decodes back to itself;
- `decodeRequest_append_ne_nil`: trailing bytes are refused;
- `decodeRequest_count_above`: a count above `2^24` is refused, whatever follows.

- `encodeRequest_decode`: **the converse**: every ACCEPTED byte string is the
  encoding of the request it decodes to, and that request is well formed. With the
  round trip: **exactly one encoding**.
-/

public section

namespace K3Q

/-- A request as its bytes see it. -/
structure ReqBytes where
  spec : List UInt8
  model : List UInt8
  state : List UInt8
  input : List Nat
  maxOut : Nat
  temp : Nat
  topP : Nat
  nonce : List UInt8
  k : Nat
  deriving DecidableEq

@[expose] def u64Bytes (n : Nat) : List UInt8 := bytesLE n 8

@[expose] def encodeRequest (r : ReqBytes) : List UInt8 :=
  r.spec ++ r.model ++ r.state ++ u64Bytes r.input.length ++ r.input.flatMap u64Bytes ++ u64Bytes r.maxOut ++
    u64Bytes r.temp ++ u64Bytes r.topP ++ r.nonce ++ u64Bytes r.k

/-- One u64. -/
@[expose] def pU64 : Parser Nat := fun bs => (pTake 8 bs).map fun p => (bytesToNat p.1, p.2)

/-- A count: at most `2^24`, and not past the bytes left (`8` bytes each). -/
@[expose] def pCount : Parser Nat := fun bs =>
  match pU64 bs with
  | none => none
  | some (n, r) => if n ≤ 2 ^ 24 ∧ 8 * n ≤ r.length then some (n, r) else none

@[expose] def decodeRequest (bs : List UInt8) : Option ReqBytes :=
  match pTake 32 bs with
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
  match pU64 r5 with
  | none => none
  | some (maxOut, r6) =>
  match pU64 r6 with
  | none => none
  | some (temp, r7) =>
  match pU64 r7 with
  | none => none
  | some (topP, r8) =>
  match pTake 32 r8 with
  | none => none
  | some (nonce, r9) =>
  match pU64 r9 with
  | none => none
  | some (k, r10) => if r10 = [] then some ⟨spec, model, state, input, maxOut, temp, topP, nonce, k⟩ else none

/-- The request is well formed for its bytes. -/
@[expose] def ReqOk (r : ReqBytes) : Prop :=
  r.spec.length = 32 ∧ r.model.length = 32 ∧ r.state.length = 32 ∧ r.nonce.length = 32 ∧
    r.input.length ≤ 2 ^ 24 ∧ (∀ t ∈ r.input, t < 2 ^ 64) ∧ r.maxOut < 2 ^ 64 ∧ r.temp < 2 ^ 64 ∧
    r.topP < 2 ^ 64 ∧ r.k < 2 ^ 64

theorem u64Bytes_length (n : Nat) : (u64Bytes n).length = 8 := bytesLE_length _ _

theorem pU64_append {n : Nat} (h : n < 2 ^ 64) (rest : List UInt8) :
    pU64 (u64Bytes n ++ rest) = some (n, rest) := by
  unfold pU64
  rw [show (8 : Nat) = (u64Bytes n).length from (u64Bytes_length n).symm, pTake_append]
  simp only [Option.map_some]
  unfold u64Bytes
  rw [bytesToNat_bytesLE, Nat.mod_eq_of_lt (by norm_num; omega)]

theorem pTake32_append {xs : List UInt8} (h : xs.length = 32) (rest : List UInt8) :
    pTake 32 (xs ++ rest) = some (xs, rest) := by
  rw [← h]; exact pTake_append xs rest

theorem flatMap_u64_length (ts : List Nat) : (ts.flatMap u64Bytes).length = 8 * ts.length := by
  induction ts with
  | nil => simp
  | cons t ts ih => simp [List.flatMap_cons, u64Bytes_length, ih]; ring

/-- The request decodes from its bytes followed by `rest`, leaving `rest` (the core of
both the round trip and the trailing-bytes refusal). -/
theorem decode_prefix {r : ReqBytes} (h : ReqOk r) (rest : List UInt8) :
    decodeRequest (encodeRequest r ++ rest) = if rest = [] then some r else none := by
  obtain ⟨hs, hm, hst, hn, hin, hts, hmo, hte, htp, hk⟩ := h
  unfold decodeRequest encodeRequest
  simp only [List.append_assoc]
  rw [pTake32_append hs]; simp only
  rw [pTake32_append hm]; simp only
  rw [pTake32_append hst]; simp only
  have hcount : pCount (u64Bytes r.input.length ++ (r.input.flatMap u64Bytes ++ (u64Bytes r.maxOut ++
      (u64Bytes r.temp ++ (u64Bytes r.topP ++ (r.nonce ++ (u64Bytes r.k ++ rest))))))) =
      some (r.input.length, r.input.flatMap u64Bytes ++ (u64Bytes r.maxOut ++ (u64Bytes r.temp ++
        (u64Bytes r.topP ++ (r.nonce ++ (u64Bytes r.k ++ rest)))))) := by
    unfold pCount
    rw [pU64_append (by omega)]
    simp only
    have hle : 8 * r.input.length ≤ (r.input.flatMap u64Bytes ++ (u64Bytes r.maxOut ++ (u64Bytes r.temp ++
        (u64Bytes r.topP ++ (r.nonce ++ (u64Bytes r.k ++ rest)))))).length := by
      rw [List.length_append, flatMap_u64_length]
      omega
    simp only [hin, hle, and_self, ↓reduceIte]
  rw [hcount]
  simp only
  rw [pMany_append (enc := u64Bytes) r.input (fun t ht r' => pU64_append (hts t ht) r')]
  simp only
  rw [pU64_append hmo]; simp only
  rw [pU64_append hte]; simp only
  rw [pU64_append htp]; simp only
  rw [pTake32_append hn]; simp only
  rw [pU64_append hk]

/-- **The round trip.** -/
theorem decodeRequest_encode {r : ReqBytes} (h : ReqOk r) : decodeRequest (encodeRequest r) = some r := by
  have := decode_prefix h []
  simpa using this

/-- **Trailing bytes are refused.** -/
theorem decodeRequest_append_ne_nil {r : ReqBytes} (h : ReqOk r) {extra : List UInt8} (he : extra ≠ []) :
    decodeRequest (encodeRequest r ++ extra) = none := by
  rw [decode_prefix h extra]
  simp [he]

/-- **A count above `2^24` is refused**, whatever follows. -/
theorem decodeRequest_count_above {pre rest : List UInt8} (hpre : pre.length = 96) {n : Nat}
    (hn : 2 ^ 24 < n) (hn64 : n < 2 ^ 64) : decodeRequest (pre ++ u64Bytes n ++ rest) = none := by
  unfold decodeRequest
  have e1 : pre = pre.take 32 ++ ((pre.drop 32).take 32 ++ (pre.drop 32).drop 32) := by
    rw [List.take_append_drop, List.take_append_drop]
  have h1 : (pre.take 32).length = 32 := by simp [hpre]
  have h2 : ((pre.drop 32).take 32).length = 32 := by simp [hpre]
  have h3 : ((pre.drop 32).drop 32).length = 32 := by simp [hpre]
  rw [e1]
  simp only [List.append_assoc]
  rw [pTake32_append h1]; simp only
  rw [pTake32_append h2]; simp only
  rw [pTake32_append h3]; simp only
  unfold pCount
  rw [pU64_append hn64]
  simp only
  have : ¬ (n ≤ 2 ^ 24 ∧ 8 * n ≤ rest.length) := by omega
  simp only [this, ↓reduceIte]

/-! ## The converse: an accepted string is the encoding of what it decodes to -/

theorem bytesLE_succ (P len : Nat) :
    bytesLE P (len + 1) = UInt8.ofNat (P % 256) :: bytesLE (P / 256) len := by
  rw [bytesLE, List.range_succ_eq_map, List.map_cons, List.map_map]
  congr 1
  · simp
  · unfold bytesLE
    apply List.map_congr_left
    intro i _
    simp only [Function.comp_apply, Nat.succ_eq_add_one]
    congr 2
    rw [pow_succ, mul_comm, ← Nat.div_div_eq_div_mul]

/-- The bytes of a number read from bytes are those bytes. -/
theorem bytesLE_bytesToNat : ∀ (b : List UInt8), bytesLE (bytesToNat b) b.length = b
  | [] => by simp [bytesLE]
  | a :: t => by
    rw [List.length_cons, bytesLE_succ]
    simp only [bytesToNat]
    have h1 : (a.toNat + 256 * bytesToNat t) % 256 = a.toNat := by
      have := a.toNat_lt; omega
    have h2 : (a.toNat + 256 * bytesToNat t) / 256 = bytesToNat t := by
      have := a.toNat_lt; omega
    rw [h1, h2, bytesLE_bytesToNat t]
    simp

theorem bytesToNat_lt : ∀ (b : List UInt8), bytesToNat b < 256 ^ b.length
  | [] => by simp [bytesToNat]
  | a :: t => by
    simp only [bytesToNat, List.length_cons, pow_succ]
    have := a.toNat_lt
    have := bytesToNat_lt t
    omega

theorem pTake_out {n : Nat} {bs xs r : List UInt8} (h : pTake n bs = some (xs, r)) :
    bs = xs ++ r ∧ xs.length = n := by
  unfold pTake at h
  split_ifs at h with hn
  simp only [Option.some.injEq, Prod.mk.injEq] at h
  obtain ⟨rfl, rfl⟩ := h
  exact ⟨(List.take_append_drop n bs).symm, by simp [hn]⟩

theorem pU64_out {bs r : List UInt8} {n : Nat} (h : pU64 bs = some (n, r)) :
    bs = u64Bytes n ++ r ∧ n < 2 ^ 64 := by
  unfold pU64 at h
  cases ht : pTake 8 bs with
  | none => rw [ht] at h; simp at h
  | some p =>
    rw [ht] at h
    obtain ⟨x, r'⟩ := p
    simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    obtain ⟨hb, hl⟩ := pTake_out ht
    refine ⟨?_, ?_⟩
    · unfold u64Bytes
      rw [hb, ← hl, bytesLE_bytesToNat]
    · have := bytesToNat_lt x
      rw [hl] at this
      norm_num at this ⊢
      exact this

theorem pMany_u64_out : ∀ (k : Nat) {bs r : List UInt8} {xs : List Nat}, pMany pU64 k bs = some (xs, r) →
    bs = xs.flatMap u64Bytes ++ r ∧ xs.length = k ∧ ∀ t ∈ xs, t < 2 ^ 64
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
        obtain ⟨hb1, hx64⟩ := pU64_out hx
        obtain ⟨hb2, hl2, ht2⟩ := pMany_u64_out k hxs
        refine ⟨?_, by simp [hl2], ?_⟩
        · rw [hb1, hb2]; simp
        · intro t ht
          rcases List.mem_cons.mp ht with rfl | ht'
          · exact hx64
          · exact ht2 t ht'

/-- **The converse: one encoding.** A string the decoder accepts is exactly the
encoding of the request it decodes to, and that request is well formed. With
`decodeRequest_encode`, the bytes and the well-formed requests are in one-to-one
correspondence. -/
theorem encodeRequest_decode {bs : List UInt8} {r : ReqBytes} (h : decodeRequest bs = some r) :
    encodeRequest r = bs ∧ ReqOk r := by
  unfold decodeRequest at h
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
  rename_i maxOut r6 h6
  split at h; · simp at h
  rename_i temp r7 h7
  split at h; · simp at h
  rename_i topP r8 h8
  split at h; · simp at h
  rename_i nonce r9 h9
  split at h; · simp at h
  rename_i k r10 h10
  split_ifs at h with hr
  simp only [Option.some.injEq] at h
  subst h hr
  obtain ⟨e1, l1⟩ := pTake_out h1
  obtain ⟨e2, l2⟩ := pTake_out h2
  obtain ⟨e3, l3⟩ := pTake_out h3
  unfold pCount at h4
  cases hc : pU64 r3 with
  | none => rw [hc] at h4; simp at h4
  | some q =>
    rw [hc] at h4
    obtain ⟨n', r4'⟩ := q
    simp only at h4
    split_ifs at h4 with hb
    simp only [Option.some.injEq, Prod.mk.injEq] at h4
    obtain ⟨rfl, rfl⟩ := h4
    obtain ⟨e4, n64⟩ := pU64_out hc
    obtain ⟨e5, l5, t64⟩ := pMany_u64_out _ h5
    obtain ⟨e6, m64⟩ := pU64_out h6
    obtain ⟨e7, te64⟩ := pU64_out h7
    obtain ⟨e8, tp64⟩ := pU64_out h8
    obtain ⟨e9, l9⟩ := pTake_out h9
    obtain ⟨e10, k64⟩ := pU64_out h10
    refine ⟨?_, l1, l2, l3, l9, by rw [l5]; exact hb.1, t64, m64, te64, tp64, k64⟩
    unfold encodeRequest
    simp only [List.append_assoc]
    rw [e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, l5]
    simp

end K3Q

end
