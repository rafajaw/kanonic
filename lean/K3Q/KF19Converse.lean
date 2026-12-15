module

public import Mathlib.Tactic
public import K3Q.RequestWire

/-!
# A KF19 vector's bytes: the converse (§2.5)

`Serialize.lean` proves `parseKF19_serialize`: a canonical vector's bytes parse back
to it. This file proves the converse: **every byte string the parser accepts is the
serialization of what it parses to**, so a KF19 vector has exactly one encoding.

- `packDigits_unpack`: a number below `8^n` is the packing of its `n` base-8 digits;
- `i16LE_i16Decode`: two bytes are the encoding of their signed value;
- `flatMap_decodeMantissas`: an even-length mantissa block re-encodes to itself;
- `parseKF19_converse`: `parseKF19 n bs = some ps` with `bs` exactly `2n + ⌈3n/8⌉` bytes
  gives `serializeKF19 ps = bs` and `ps.length = n`.
-/

public section

namespace K3Q

theorem unpackDigits_succ (P n : Nat) : unpackDigits P (n + 1) = P % 8 :: unpackDigits (P / 8) n := by
  unfold unpackDigits
  rw [List.range_succ_eq_map, List.map_cons, List.map_map]
  congr 1
  · simp
  · apply List.map_congr_left
    intro i _
    simp only [Function.comp_apply]
    congr 1
    rw [pow_succ, mul_comm, ← Nat.div_div_eq_div_mul]

/-- **A number below `8^n` is the packing of its `n` base-8 digits.** -/
theorem packDigits_unpack : ∀ (n P : Nat), P < 8 ^ n → packDigits (unpackDigits P n) = P
  | 0, P, h => by simp [unpackDigits] at h ⊢; omega
  | n + 1, P, h => by
    rw [unpackDigits_succ, packDigits_cons, packDigits_unpack n (P / 8) (by rw [pow_succ] at h; omega)]
    omega

theorem unpackDigits_lt (P n : Nat) : ∀ x ∈ unpackDigits P n, x < 8 := by
  intro x hx
  obtain ⟨i, _, rfl⟩ := List.mem_map.mp hx
  exact Nat.mod_lt _ (by norm_num)

/-- **Two bytes are the encoding of their signed value.** -/
theorem i16LE_i16Decode (b0 b1 : UInt8) : i16LE (i16Decode b0 b1) = [b0, b1] := by
  have h0 := b0.toNat_lt
  have h1 := b1.toNat_lt
  have hn : i16Nat (i16Decode b0 b1) = b0.toNat + 256 * b1.toNat := by
    unfold i16Nat i16Decode
    dsimp only
    split_ifs with h <;> omega
  unfold i16LE
  rw [hn]
  have e0 : (b0.toNat + 256 * b1.toNat) % 256 = b0.toNat := by omega
  have e1 : (b0.toNat + 256 * b1.toNat) / 256 = b1.toNat := by omega
  simp only [List.cons.injEq, and_true]
  constructor
  · apply UInt8.toNat_inj.mp
    rw [UInt8.toNat_ofNat']; omega
  · apply UInt8.toNat_inj.mp
    rw [UInt8.toNat_ofNat', e1]; omega

/-- **An even-length mantissa block re-encodes to itself**, one value per two bytes. -/
theorem flatMap_decodeMantissas : ∀ (bs : List UInt8), bs.length % 2 = 0 →
    (decodeMantissas bs).flatMap i16LE = bs ∧ (decodeMantissas bs).length = bs.length / 2
  | [], _ => by simp [decodeMantissas]
  | [_], h => by norm_num at h
  | b0 :: b1 :: rest, h => by
    obtain ⟨ih1, ih2⟩ := flatMap_decodeMantissas rest (by simp at h; omega)
    simp only [decodeMantissas, List.flatMap_cons, i16LE_i16Decode, ih1, List.length_cons, ih2]
    refine ⟨rfl, by omega⟩

theorem flatMap_fst {α β γ : Type} (l : List (α × β)) (g : α → List γ) :
    l.flatMap (fun p => g p.1) = (l.map Prod.fst).flatMap g := by
  simp [List.flatMap_map]

/-- **The converse**: an accepted string of exactly `2n + ⌈3n/8⌉` bytes is the
serialization of the vector it parses to, and that vector has `n` values. -/
theorem parseKF19_converse {n : Nat} {bs : List UInt8} {ps : List (Int × Nat)}
    (hlen : bs.length = 2 * n + packedByteLen n) (h : parseKF19 n bs = some ps) :
    serializeKF19 ps = bs ∧ ps.length = n := by
  unfold parseKF19 at h
  dsimp only at h
  split_ifs at h with hshort hpad hall
  simp only [Option.some.injEq] at h
  subst h
  set man := bs.take (2 * n)
  set exb := (bs.drop (2 * n)).take (packedByteLen n)
  have hman_len : man.length = 2 * n := by simp [man, hlen]
  have hexb : exb = bs.drop (2 * n) := by
    simp only [exb]
    rw [List.take_of_length_le (by simp [hlen])]
  obtain ⟨hflat, hdl⟩ := flatMap_decodeMantissas man (by omega)
  rw [hman_len, show 2 * n / 2 = n by omega] at hdl
  have hud : (unpackDigits (bytesToNat exb) n).length = n := by simp [unpackDigits]
  have hzl : ((decodeMantissas man).zip (unpackDigits (bytesToNat exb) n)).length = n := by
    simp [List.length_zip, hdl, hud]
  refine ⟨?_, hzl⟩
  unfold serializeKF19
  have hfst : ((decodeMantissas man).zip (unpackDigits (bytesToNat exb) n)).map Prod.fst = decodeMantissas man :=
    List.map_fst_zip (by rw [hdl, hud])
  have hsnd : ((decodeMantissas man).zip (unpackDigits (bytesToNat exb) n)).map Prod.snd =
      unpackDigits (bytesToNat exb) n := List.map_snd_zip (by rw [hdl, hud])
  have hfm : ((decodeMantissas man).zip (unpackDigits (bytesToNat exb) n)).flatMap (fun p => i16LE p.1) =
      (decodeMantissas man).flatMap i16LE := by
    rw [flatMap_fst, hfst]
  have hexl : exb.length = packedByteLen n := by
    rw [hexb]; simp [hlen]
  rw [hfm, hflat, hsnd, hzl, packDigits_unpack n _ hpad, ← hexl, bytesLE_bytesToNat, hexb]
  exact List.take_append_drop _ _

end K3Q

end
