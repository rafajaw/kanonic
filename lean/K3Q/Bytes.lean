module

public import Mathlib.Tactic
public import K3Q.Primitives

/-!
# Byte encodings (§2.5, §8.2)

* `bytesLE P len`: `len` little-endian bytes of a number, with the round-trip
  `bytesToNat (bytesLE P len) = P % 256^len`;
* `i16LE m`: a signed 16-bit value as two little-endian bytes, and its
  round-trip for `−32768 ≤ m < 32768`.

Both are exact; a canonical encoding is a bijection on its range.
-/

public section

namespace K3Q

/-- `len` little-endian bytes of `P` (low byte first). -/
@[expose] def bytesLE (P len : Nat) : List UInt8 :=
  (List.range len).map (fun i => UInt8.ofNat ((P / 256 ^ i) % 256))

/-- The number a little-endian byte list denotes. -/
@[expose] def bytesToNat : List UInt8 → Nat
  | [] => 0
  | b :: bs => b.toNat + 256 * bytesToNat bs

theorem bytesLE_length (P len : Nat) : (bytesLE P len).length = len := by
  simp [bytesLE]

/-- The byte round-trip: `len` little-endian bytes denote `P % 256^len`. -/
theorem bytesToNat_bytesLE (P len : Nat) :
    bytesToNat (bytesLE P len) = P % 256 ^ len := by
  induction len generalizing P with
  | zero => simp [bytesLE, bytesToNat, Nat.mod_one]
  | succ len ih =>
      rw [bytesLE, List.range_succ_eq_map, List.map_cons, List.map_map]
      have htail : (List.map ((fun i => UInt8.ofNat (P / 256 ^ i % 256)) ∘ Nat.succ)
            (List.range len)) = bytesLE (P / 256) len := by
        unfold bytesLE
        apply List.map_congr_left
        intro i _
        simp only [Function.comp_apply, Nat.succ_eq_add_one]
        congr 2
        rw [pow_succ, mul_comm, ← Nat.div_div_eq_div_mul]
      rw [htail]
      simp only [bytesToNat]
      have h0 : (UInt8.ofNat (P / 256 ^ 0 % 256)).toNat = P % 256 := by simp
      rw [h0, ih (P / 256)]
      rw [pow_succ', Nat.mod_mul]

/-! ## Signed 16-bit -/

/-- `m`'s 16-bit two's-complement value as a Nat in `[0, 65536)`. -/
@[expose] def i16Nat (m : Int) : Nat := (m % 65536).toNat

/-- `m` as two little-endian bytes. -/
@[expose] def i16LE (m : Int) : List UInt8 :=
  [UInt8.ofNat (i16Nat m), UInt8.ofNat (i16Nat m / 256)]

/-- The signed value of two little-endian bytes. -/
@[expose] def i16Decode (b0 b1 : UInt8) : Int :=
  let u := b0.toNat + 256 * b1.toNat
  if u < 32768 then (u : Int) else (u : Int) - 65536

theorem i16LE_length (m : Int) : (i16LE m).length = 2 := by
  simp [i16LE]

/-- The signed round-trip on the 16-bit range, on the two components. -/
theorem i16Decode_i16LE (m : Int) (hlo : -32768 ≤ m) (hhi : m < 32768) :
    i16Decode (UInt8.ofNat (i16Nat m)) (UInt8.ofNat (i16Nat m / 256)) = m := by
  have h0 : 0 ≤ m % 65536 := Int.emod_nonneg m (by norm_num)
  have h1 : m % 65536 < 65536 := Int.emod_lt_of_pos m (by norm_num)
  have huval : (i16Nat m : Int) = m % 65536 := by
    unfold i16Nat; exact Int.toNat_of_nonneg h0
  have hlt : i16Nat m < 65536 := by omega
  have hb0 : (UInt8.ofNat (i16Nat m)).toNat = i16Nat m % 256 := by simp
  have hb1 : (UInt8.ofNat (i16Nat m / 256)).toNat = i16Nat m / 256 := by
    simp [Nat.mod_eq_of_lt (by omega : i16Nat m / 256 < 256)]
  have hrecover : i16Nat m % 256 + 256 * (i16Nat m / 256) = i16Nat m := by
    have := Nat.div_add_mod (i16Nat m) 256
    omega
  unfold i16Decode
  rw [hb0, hb1, hrecover]
  by_cases hm : 0 ≤ m
  · have hmod : m % 65536 = m := Int.emod_eq_of_lt hm (by omega)
    have hnat : (i16Nat m : Int) = m := by rw [huval, hmod]
    have hlt' : i16Nat m < 32768 := by omega
    simp [hlt']
    exact hnat
  · have hmneg : m < 0 := by omega
    have hmod : m % 65536 = m + 65536 := by
      have h1 : (m + 65536) % 65536 = m + 65536 :=
        Int.emod_eq_of_lt (by omega) (by omega)
      have h2 : (m + 65536) % 65536 = m % 65536 := by
        have : m + 65536 = m + 1 * 65536 := by ring
        rw [this, Int.add_mul_emod_self_right]
      omega
    have hnat : (i16Nat m : Int) = m + 65536 := by rw [huval, hmod]
    have hge : ¬ i16Nat m < 32768 := by omega
    simp [hge]
    omega

/-- The round-trip as the byte list: the first two bytes of `i16LE m` decode to
`m` on the 16-bit range. -/
theorem i16LE_decode (m : Int) (hlo : -32768 ≤ m) (hhi : m < 32768) :
    (match i16LE m with | [b0, b1] => i16Decode b0 b1 | _ => 0) = m := by
  simp only [i16LE]
  exact i16Decode_i16LE m hlo hhi

end K3Q

end
