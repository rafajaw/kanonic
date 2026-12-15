module

public import Mathlib.Tactic
public import K3Q.Bytes
public import K3Q.Packing

/-!
# KF19's bytes (§2.5)

A vector of `n` canonical values is `n` mantissas as i16 little-endian, then
the `n` exponents packed 3 bits each, `2n + ⌈3n/8⌉` bytes.

The theorem here is the one the commitment needs: the serialization is
INJECTIVE on canonical vectors — the bytes have exactly one reading. The
parser's three refusals (short buffer, nonzero pad bit, non-canonical pair) are
the complement of this and are the next step.
-/

public section

namespace K3Q

/-- A canonical KF19 pair (§4.1): an i16 mantissa and a 3-bit exponent, with
`|m| < 2^15` (so not `−2^15`) and `2^14 ≤ |m|` when `x > 0`. (The ranges alone,
which every decoded pair meets, would make the parser's "non-canonical pair"
refusal vacuous: `conformance/KF19Vectors.lean`'s refused vectors check it.) -/
@[expose] def canonicalPair (p : Int × Nat) : Prop :=
  -32768 ≤ p.1 ∧ p.1 < 32768 ∧ (p.2 < 8 ∧ p.1 ≠ -32768 ∧ (p.2 = 0 ∨ 16384 ≤ |p.1|))

/-- **The canonical pairs are exactly the `KF19` values' pairs** (`K3Q/KF19.lean`'s
structure, §4.1's canonical form). -/
theorem canonicalPair_iff_KF19 (p : Int × Nat) : canonicalPair p ↔ ∃ v : KF19, (v.m, v.x) = p := by
  constructor
  · rintro ⟨h1, h2, h3, h4, h5⟩
    refine ⟨⟨p.1, p.2, by omega, ?_, ?_⟩, rfl⟩
    · rw [abs_lt]; constructor <;> omega
    · rcases h5 with h | h
      · exact Or.inl h
      · exact Or.inr (by norm_num; exact h)
  · rintro ⟨v, rfl⟩
    have hm := v.m_lt
    have hc := v.canon
    have hx := v.x_le
    rw [abs_lt] at hm
    norm_num at hm hc
    refine ⟨by omega, by omega, by omega, by omega, ?_⟩
    rcases hc with h | h
    · exact Or.inl h
    · exact Or.inr h

/-- Decode the mantissa block: two little-endian bytes per value. -/
@[expose] def decodeMantissas : List UInt8 → List Int
  | [] => []
  | b0 :: b1 :: rest => i16Decode b0 b1 :: decodeMantissas rest
  | [_] => []

theorem flatMap_i16LE_length (ps : List (Int × Nat)) :
    (ps.flatMap (fun p => i16LE p.1)).length = 2 * ps.length := by
  induction ps with
  | nil => simp
  | cons p ps ih =>
      rw [List.flatMap_cons, List.length_append, ih]
      unfold i16LE
      simp
      omega

theorem decodeMantissas_flatMap (ps : List (Int × Nat))
    (h : ∀ p ∈ ps, canonicalPair p) :
    decodeMantissas (ps.flatMap (fun p => i16LE p.1)) = ps.map Prod.fst := by
  induction ps with
  | nil => simp [decodeMantissas]
  | cons p ps ih =>
      have hp : canonicalPair p := h p (by simp)
      have hps : ∀ q ∈ ps, canonicalPair q := by intro q hq; exact h q (by simp [hq])
      rw [List.flatMap_cons]
      have hhead : i16LE p.1 = [UInt8.ofNat (i16Nat p.1), UInt8.ofNat (i16Nat p.1 / 256)] := rfl
      rw [hhead]
      simp only [List.cons_append, List.nil_append, decodeMantissas, List.map_cons]
      rw [i16Decode_i16LE p.1 hp.1 hp.2.1, ih hps]

/-- The serialized KF19 vector. -/
@[expose] def serializeKF19 (ps : List (Int × Nat)) : List UInt8 :=
  (ps.flatMap (fun p => i16LE p.1)) ++
    bytesLE (packDigits (ps.map Prod.snd)) (packedByteLen ps.length)

/-- The serializer's length: `2n + ⌈3n/8⌉`. -/
theorem serializeKF19_length (ps : List (Int × Nat)) :
    (serializeKF19 ps).length = 2 * ps.length + packedByteLen ps.length := by
  unfold serializeKF19
  rw [List.length_append, bytesLE_length, flatMap_i16LE_length]

/-- The length `2n + ⌈3n/8⌉` is injective in `n`. -/
theorem packedLength_inj {m n : Nat}
    (h : 2 * m + packedByteLen m = 2 * n + packedByteLen n) : m = n := by
  unfold packedByteLen at h
  omega

/-- `2^(3n) ≤ 256^⌈3n/8⌉`. -/
theorem pow_three_le_256 (n : Nat) : 2 ^ (3 * n) ≤ 256 ^ packedByteLen n := by
  unfold packedByteLen
  have h1 : 3 * n ≤ 8 * ((3 * n + 7) / 8) := by omega
  calc 2 ^ (3 * n) ≤ 2 ^ (8 * ((3 * n + 7) / 8)) := by
        exact Nat.pow_le_pow_right (by norm_num) h1
    _ = 256 ^ ((3 * n + 7) / 8) := by
        rw [show (256 : Nat) = 2 ^ 8 by norm_num, ← pow_mul]

/-- The exponent block decodes to the packed exponents. -/
theorem bytesToNat_exponent_block (ps : List (Int × Nat))
    (h : ∀ p ∈ ps, canonicalPair p) :
    bytesToNat (bytesLE (packDigits (ps.map Prod.snd)) (packedByteLen ps.length))
      = packDigits (ps.map Prod.snd) := by
  rw [bytesToNat_bytesLE]
  apply Nat.mod_eq_of_lt
  have hlt := packDigits_lt (ps.map Prod.snd) (by
    intro x hx
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hx
    exact (h p hp).2.2.1)
  have h8 : 8 ^ (ps.map Prod.snd).length = 2 ^ (3 * (ps.map Prod.snd).length) := by
    rw [show (8 : Nat) = 2 ^ 3 by norm_num, ← pow_mul]
  have hlen : 2 ^ (3 * (ps.map Prod.snd).length) ≤ 256 ^ packedByteLen ps.length := by
    have : (ps.map Prod.snd).length = ps.length := by simp
    rw [this]
    exact pow_three_le_256 ps.length
  calc packDigits (ps.map Prod.snd) < 8 ^ (ps.map Prod.snd).length := hlt
    _ = 2 ^ (3 * (ps.map Prod.snd).length) := h8
    _ ≤ 256 ^ packedByteLen ps.length := hlen

/-- Two equal-length lists of pairs are equal when both projections agree. -/
theorem map_pair_eq {ps qs : List (Int × Nat)}
    (h1 : ps.map Prod.fst = qs.map Prod.fst)
    (h2 : ps.map Prod.snd = qs.map Prod.snd)
    (hlen : ps.length = qs.length) : ps = qs := by
  induction ps generalizing qs with
  | nil => cases qs <;> simp_all
  | cons p ps ih =>
      cases qs with
      | nil => simp at hlen
      | cons q qs =>
          simp only [List.map_cons, List.cons.injEq] at h1 h2
          obtain ⟨hp1, h1'⟩ := h1
          obtain ⟨hp2, h2'⟩ := h2
          have hp : p = q := Prod.ext hp1 hp2
          subst hp
          rw [ih h1' h2' (by simpa using hlen)]

/-- The serialization is injective on canonical vectors: the bytes have exactly
one reading. -/
theorem serializeKF19_injective {ps qs : List (Int × Nat)}
    (hp : ∀ p ∈ ps, canonicalPair p) (hq : ∀ q ∈ qs, canonicalPair q)
    (h : serializeKF19 ps = serializeKF19 qs) : ps = qs := by
  have hlen : ps.length = qs.length := by
    apply packedLength_inj
    have := congrArg List.length h
    rw [serializeKF19_length, serializeKF19_length] at this
    exact this
  have hm : (ps.flatMap (fun p => i16LE p.1)).length =
            (qs.flatMap (fun q => i16LE q.1)).length := by
    rw [flatMap_i16LE_length, flatMap_i16LE_length, hlen]
  obtain ⟨hman, hexp⟩ := List.append_inj h hm
  have hman' : ps.map Prod.fst = qs.map Prod.fst := by
    rw [← decodeMantissas_flatMap ps hp, ← decodeMantissas_flatMap qs hq, hman]
  have hexp' : packDigits (ps.map Prod.snd) = packDigits (qs.map Prod.snd) := by
    rw [← bytesToNat_exponent_block ps hp, ← bytesToNat_exponent_block qs hq, hexp]
  have hp8 : ∀ x ∈ ps.map Prod.snd, x < 8 := by
    intro x hx; obtain ⟨p, hp', rfl⟩ := List.mem_map.mp hx; exact (hp p hp').2.2.1
  have hq8 : ∀ x ∈ qs.map Prod.snd, x < 8 := by
    intro x hx; obtain ⟨q, hq', rfl⟩ := List.mem_map.mp hx; exact (hq q hq').2.2.1
  have hunpack : ps.map Prod.snd = qs.map Prod.snd := by
    rw [← unpackDigits_pack (ps.map Prod.snd) hp8,
        ← unpackDigits_pack (qs.map Prod.snd) hq8]
    have hlen' : (ps.map Prod.snd).length = (qs.map Prod.snd).length := by simp [hlen]
    rw [hlen', hexp']
  exact map_pair_eq hman' hunpack hlen

/-- Zipping the two projections of a list of pairs recovers the list. -/
theorem zip_map_pair (ps : List (Int × Nat)) :
    (ps.map Prod.fst).zip (ps.map Prod.snd) = ps := by
  induction ps with
  | nil => rfl
  | cons p ps ih => simp [ih]

/-- The canonicality check as a `Bool`. -/
@[expose] def canonicalPairB (p : Int × Nat) : Bool :=
  decide (-32768 ≤ p.1 ∧ p.1 < 32768 ∧ (p.2 < 8 ∧ p.1 ≠ -32768 ∧ (p.2 = 0 ∨ 16384 ≤ |p.1|)))

theorem canonicalPairB_eq_true {p : Int × Nat} :
    canonicalPairB p = true ↔ canonicalPair p := by
  unfold canonicalPairB canonicalPair
  simp

/-- The parser. It refuses a short buffer, a nonzero pad bit (the packed number
must fit `3n` bits), and a non-canonical pair. -/
@[expose] def parseKF19 (n : Nat) (bs : List UInt8) : Option (List (Int × Nat)) :=
  if bs.length < 2 * n + packedByteLen n then none
  else
    let manBytes := bs.take (2 * n)
    let P := bytesToNat ((bs.drop (2 * n)).take (packedByteLen n))
    if P < 8 ^ n then
      let ps := (decodeMantissas manBytes).zip (unpackDigits P n)
      if ps.all canonicalPairB then some ps else none
    else none

/-- The parser is a left inverse of the serializer on canonical vectors: the
bytes have exactly one reading. -/
theorem parseKF19_serialize (ps : List (Int × Nat))
    (h : ∀ p ∈ ps, canonicalPair p) :
    parseKF19 ps.length (serializeKF19 ps) = some ps := by
  set n := ps.length with hn
  set man := ps.flatMap (fun p => i16LE p.1) with hman
  set exp := bytesLE (packDigits (ps.map Prod.snd)) (packedByteLen n) with hexp
  have hman_len : man.length = 2 * n := by rw [hman, hn]; exact flatMap_i16LE_length ps
  have hexp_len : exp.length = packedByteLen n := by rw [hexp, hn]; exact bytesLE_length _ _
  have hs : serializeKF19 ps = man ++ exp := by
    unfold serializeKF19; rw [← hman, ← hexp]
  have hman_dec : decodeMantissas man = ps.map Prod.fst :=
    decodeMantissas_flatMap ps h
  have hexp_dec : bytesToNat exp = packDigits (ps.map Prod.snd) :=
    bytesToNat_exponent_block ps h
  have hp8 : ∀ x ∈ ps.map Prod.snd, x < 8 := by
    intro x hx; obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hx; exact (h p hp).2.2.1
  have hunp : unpackDigits (packDigits (ps.map Prod.snd)) n = ps.map Prod.snd := by
    have hlen2 : n = (ps.map Prod.snd).length := by rw [hn]; simp
    rw [hlen2]
    exact unpackDigits_pack _ hp8
  have hlt : packDigits (ps.map Prod.snd) < 8 ^ n := by
    have hlen2 : (ps.map Prod.snd).length = n := by rw [hn]; simp
    rw [← hlen2]; exact packDigits_lt _ hp8
  have hall : ps.all canonicalPairB = true := by
    rw [List.all_eq_true]; intro p hp; exact canonicalPairB_eq_true.mpr (h p hp)
  rw [hs]
  unfold parseKF19
  rw [ite_eq_right (by rw [List.length_append, hman_len, hexp_len]; omega)]
  dsimp only
  rw [show (man ++ exp).take (2 * n) = man by rw [← hman_len, List.take_left]]
  rw [show (man ++ exp).drop (2 * n) = exp by rw [← hman_len, List.drop_left]]
  rw [show packedByteLen n = exp.length from hexp_len.symm, List.take_length]
  rw [hexp_dec, hman_dec, hunp]
  rw [ite_eq_left hlt]
  rw [show (ps.map Prod.fst).zip (ps.map Prod.snd) = ps from zip_map_pair ps]
  rw [hall]
  rfl

/-- Refusal 1: a short buffer. -/
theorem parseKF19_short (n : Nat) (bs : List UInt8)
    (h : bs.length < 2 * n + packedByteLen n) : parseKF19 n bs = none := by
  unfold parseKF19
  rw [ite_eq_left h]

/-- Refusal 2: a nonzero pad bit (the packed number does not fit `3n` bits). -/
theorem parseKF19_pad (n : Nat) (bs : List UInt8)
    (hshort : ¬ bs.length < 2 * n + packedByteLen n)
    (hpad : 8 ^ n ≤ bytesToNat ((bs.drop (2 * n)).take (packedByteLen n))) :
    parseKF19 n bs = none := by
  unfold parseKF19
  rw [ite_eq_right hshort]
  dsimp only
  rw [ite_eq_right (by omega : ¬ bytesToNat ((bs.drop (2 * n)).take (packedByteLen n)) < 8 ^ n)]

/-- Refusal 3: a non-canonical pair. Any pair the parser emits is canonical. -/
theorem parseKF19_some_canonical {n : Nat} {bs : List UInt8} {ps : List (Int × Nat)}
    (h : parseKF19 n bs = some ps) : ∀ p ∈ ps, canonicalPair p := by
  unfold parseKF19 at h
  dsimp only at h
  split at h
  · simp at h
  · split at h
    · rename_i hpad
      split at h
      · rename_i hall
        simp only [Option.some.injEq] at h
        subst h
        intro p hp
        exact canonicalPairB_eq_true.mp ((List.all_eq_true.mp hall) p hp)
      · simp at h
    · simp at h

end K3Q

end
