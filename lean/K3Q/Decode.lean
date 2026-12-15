module

public import Mathlib.Tactic
public import K3Q.Primitives

public section

/-!
# Weights: checkpoint bytes to integer operands (§3)

A bf16 word is decoded to its **exact dyadic** value `±sig · 2^exp`, and a
non-finite word (exponent bits all ones) is refused. A dyadic is rounded to a
grid by one `rshr` (or an exact left shift), which is `quantize_rows_bf16`'s
`RNE(w_j / 2^e_row)`.

The row grid is `e_row = ⌈log2 amax⌉ − 14`; `Nat.clog` is `⌈log2⌉`, and the
theorem `amax_le_pow_eRow` is the bound the 15-bit mantissa rests on.
-/

namespace K3Q

/-- An exact dyadic `man · 2^exp`. `exp` may be negative; the value is exact. -/
structure Dyadic where
  man : Int
  exp : Int

namespace Dyadic

/-- Round the exact value to grid `e`: `RNE(man · 2^exp / 2^e)`. An exact left
shift when `e ≤ exp`, one `rshr` otherwise. -/
@[expose] def roundAt (d : Dyadic) (e : Int) : Int :=
  if e ≤ d.exp then d.man * (2 : Int) ^ (d.exp - e).toNat
  else rshr d.man (e - d.exp).toNat

theorem roundAt_exact (d : Dyadic) {e : Int} (h : e ≤ d.exp) :
    d.roundAt e = d.man * (2 : Int) ^ (d.exp - e).toNat := by
  unfold roundAt
  rw [ite_eq_left h]

end Dyadic

/-- Decode a 16-bit bf16 word. The sign is bit 15, the exponent field bits
14–7, the mantissa bits 6–0. An exponent field of `255` is an infinity or a
NaN and has no value, so it is refused. -/
@[expose] def bf16Decode (w : Nat) : Option Dyadic :=
  let sign := w / 32768
  let e := (w / 128) % 256
  let mant : Int := (w % 128 : Nat)
  if e = 255 then none
  else if e = 0 then
    some ⟨if sign = 1 then -mant else mant, -133⟩
  else
    let sig : Int := 128 + mant
    some ⟨if sign = 1 then -sig else sig, (e : Int) - 134⟩

/-- A non-finite bf16 word is exactly the one whose exponent field is all ones;
every other word decodes. -/
theorem bf16Decode_none_iff (w : Nat) :
    bf16Decode w = none ↔ (w / 128) % 256 = 255 := by
  unfold bf16Decode
  by_cases h : (w / 128) % 256 = 255
  · simp [h]
  · by_cases h0 : (w / 128) % 256 = 0 <;> simp [h, h0]

/-- The row grid `e_row = ⌈log2 amax⌉ − 14` (`Nat.clog` is `⌈log2⌉`). -/
@[expose] def eRow (amax : Nat) : Int := (Nat.clog 2 amax : Int) - 14

/-- The bound the row grid gives: a positive `amax` satisfies
`amax ≤ 2^(e_row + 14)`. This is the bound the 15-bit mantissa proof
rests on (`quantizeElem` below is the rule; its 15-bit bound is the next
milestone). -/
theorem amax_le_pow_eRow (amax : Nat) :
    (amax : Int) ≤ (2 : Int) ^ (eRow amax + 14).toNat := by
  unfold eRow
  have h := Nat.le_pow_clog (b := 2) (by norm_num) amax
  have hle : (amax : Int) ≤ (2 : Int) ^ Nat.clog 2 amax := by
    exact_mod_cast h
  have he : ((Nat.clog 2 amax : Int) - 14 + 14).toNat = Nat.clog 2 amax := by
    have : (0 : Int) ≤ (Nat.clog 2 amax : Int) := by positivity
    omega
  rw [he]
  exact hle

/-- §3.2's row grid for a row of bf16 values, given `amax` scaled by `2^133` (every
bf16 value is an integer multiple of `2^−133`, so the scaled row is on grid 0):
`⌈log2 amax⌉ − 14`, and `−40` for a ZERO row (the spec's own value; `eRow` alone gives
it no special case). -/
@[expose] def rowGrid (amaxScaled : Nat) : Int := if amaxScaled = 0 then -40 else eRow amaxScaled - 133

theorem rowGrid_zero : rowGrid 0 = -40 := rfl

theorem rowGrid_pos {a : Nat} (h : 0 < a) : rowGrid a = eRow a - 133 := by
  unfold rowGrid; rw [ite_eq_right (by omega)]

/-! ## The weight exponent bound (spec §11) -/

/-- **The weight domain** (spec §3.2, §11): every `e_row`, and every MXFP4 block's `s`, of an admitted checkpoint lies in
`[−56, 16]` (`WEIGHT_EXP_MIN` to `WEIGHT_EXP_MAX`); a checkpoint with one outside is refused where the operand is built.
It is the domain §11's bounds are stated for. -/
@[expose] def WeightDomain (e : Int) : Prop := -56 ≤ e ∧ e ≤ 16

/-- An all-zero row (`e_row = −40`) is inside the domain (spec §11). -/
theorem rowGrid_zero_mem : WeightDomain (rowGrid 0) := by
  rw [rowGrid_zero]; unfold WeightDomain; norm_num

/-- The largest finite bf16 magnitude, `255 · 2^120` (exponent field 254, mantissa 127), scaled by `2^133`. -/
theorem bf16_max_scaled_le : 255 * 2 ^ 253 ≤ 2 ^ 261 := by
  calc 255 * 2 ^ 253 ≤ 2 ^ 8 * 2 ^ 253 := by gcongr; norm_num
    _ = 2 ^ 261 := by rw [← pow_add]

theorem bf16_max_scaled_gt : 2 ^ 260 < 255 * 2 ^ 253 := by
  calc 2 ^ 260 = 2 ^ 7 * 2 ^ 253 := by rw [← pow_add]
    _ < 255 * 2 ^ 253 := by gcongr; norm_num

set_option exponentiation.threshold 300 in
/-- **Over bf16, a nonzero row's grid lies in `[−147, 114]`**: its scaled `amax` is between the smallest subnormal's `1`
and the largest finite value's `255 · 2^253`. -/
theorem rowGrid_bf16_mem {a : Nat} (h0 : 0 < a) (h1 : a ≤ 255 * 2 ^ 253) :
    -147 ≤ rowGrid a ∧ rowGrid a ≤ 114 := by
  rw [rowGrid_pos h0]
  unfold eRow
  have hc : Nat.clog 2 a ≤ 261 := by
    apply (Nat.clog_le_iff_le_pow (by norm_num)).mpr
    exact le_trans h1 bf16_max_scaled_le
  have hc0 : (0 : Int) ≤ (Nat.clog 2 a : Int) := by positivity
  constructor <;> omega

theorem rowGrid_one : rowGrid 1 = -147 := by
  rw [rowGrid_pos (by norm_num)]; unfold eRow; simp

set_option exponentiation.threshold 300 in
theorem rowGrid_bf16_max : rowGrid (255 * 2 ^ 253) = 114 := by
  rw [rowGrid_pos (by positivity)]
  unfold eRow
  have hc : Nat.clog 2 (255 * 2 ^ 253) = 261 := by
    apply le_antisymm
    · exact (Nat.clog_le_iff_le_pow (by norm_num)).mpr bf16_max_scaled_le
    · exact (Nat.lt_clog_iff_pow_lt (by norm_num)).mpr bf16_max_scaled_gt
  rw [hc]; norm_num

/-- **The domain is a restriction of bf16** (spec §11: "no site is required to be total over the bf16 exponent range"):
both ends of a bf16 row's grid, `−147` (the smallest subnormal alone) and `114` (the largest finite value), are outside
`[−56, 16]`, so the load's refusal is what keeps a checkpoint inside the domain. -/
theorem weightDomain_proper : ¬ WeightDomain (rowGrid 1) ∧ ¬ WeightDomain (rowGrid (255 * 2 ^ 253)) := by
  rw [rowGrid_one, rowGrid_bf16_max]; unfold WeightDomain; norm_num

/-- The row quantization: `sat_16(RNE(w / 2^e_row))` for an exact integer `w`
on grid 0. This is `quantize_rows_bf16`'s per-element rule. -/
@[expose] def quantizeElem (amax : Nat) (w : Int) : Int :=
  satW 16 ((Dyadic.roundAt ⟨w, 0⟩ (eRow amax)))

/-! ## f32 → bf16 (§3.3, `kanonic_load::bf16::f32_to_bf16`) -/

/-- The machine's conversion, as it is written: a NaN keeps its high half with the quiet
bit forced; otherwise `(bits + 0x7FFF + lsb) >> 16`, the lsb being bit 16 (the carry
runs into the exponent, and to infinity on overflow). -/
@[expose] def f32ToBf16 (bits : Nat) : Nat :=
  if 0x7F800000 < bits % 2 ^ 31 then (bits / 65536) ||| 0x40
  else ((bits + 0x7FFF + (bits / 65536) % 2) / 65536) % 65536

/-- **The increment trick is round-half-even**: on a magnitude `u`, adding `0x7FFF` and
bit 16 then shifting by 16 is `RNE(u / 2^16)`. -/
theorem trick_rne (u : Nat) : (u + 32767 + (u / 65536) % 2) / 65536 = (rneDiv (u : Int) 65536).toNat := by
  unfold rneDiv
  split_ifs <;> omega

/-- **Off NaN, the conversion is the sign and the magnitude rounded half-even at 16
bits.** (`bits` a 32-bit word.) -/
theorem f32ToBf16_rne {bits : Nat} (hb : bits < 2 ^ 32) (hn : ¬ 0x7F800000 < bits % 2 ^ 31) :
    f32ToBf16 bits = (bits / 2 ^ 31) * 32768 + (rneDiv ((bits % 2 ^ 31 : Nat) : Int) 65536).toNat := by
  unfold f32ToBf16
  rw [ite_eq_right hn, ← trick_rne]
  set u := bits % 2 ^ 31 with hu
  set b := bits / 2 ^ 31 with hbd
  have hsplit : bits = 2 ^ 31 * b + u := (Nat.div_add_mod bits (2 ^ 31)).symm
  have hb1 : b ≤ 1 := by omega
  have hlsb : (bits / 65536) % 2 = (u / 65536) % 2 := by omega
  have hq : (bits + 32767 + (bits / 65536) % 2) / 65536 = 32768 * b + (u + 32767 + (u / 65536) % 2) / 65536 := by
    rw [hlsb]; omega
  have hc : (u + 32767 + (u / 65536) % 2) / 65536 ≤ 32640 := by omega
  rw [hq, Nat.mod_eq_of_lt (by omega)]
  ring


/-- Shifting an RNE by an EVEN number of units is exact (ties go to even, and an even
shift keeps the parity). -/
theorem rneDiv_add_even_mul (n c : Int) (hc : c % 2 = 0) :
    rneDiv (n + c * 65536) 65536 = rneDiv n 65536 + c := by
  unfold rneDiv
  have h1 : (n + c * 65536) % 65536 = n % 65536 := by omega
  have h2 : (n + c * 65536) / 65536 = n / 65536 + c := by omega
  rw [h1, h2]
  split_ifs <;> omega

/-- A 23-bit mantissa rounds to at most 128 units of `2^16`. -/
theorem rneDiv_mant_le (M : Int) (h0 : 0 ≤ M) (h1 : M < 2 ^ 23) : 0 ≤ rneDiv M 65536 ∧ rneDiv M 65536 ≤ 128 := by
  obtain ⟨a, b, _⟩ := rneDiv_spec M (by norm_num : (0 : Int) < 65536)
  constructor <;> omega

/-- A normal bf16 word, composed: sign `s`, exponent field `e` in `1 … 254`, mantissa `m`. -/
theorem bf16Decode_word {s e m : Nat} (hs : s ≤ 1) (he1 : 1 ≤ e) (he2 : e ≤ 254) (hm : m < 128) :
    bf16Decode (s * 32768 + 128 * e + m) =
      some ⟨(if s = 1 then -1 else 1) * (128 + (m : Int)), (e : Int) - 134⟩ := by
  unfold bf16Decode
  have h1 : (s * 32768 + 128 * e + m) / 32768 = s := by omega
  have h2 : (s * 32768 + 128 * e + m) / 128 % 256 = e := by omega
  have h3 : (s * 32768 + 128 * e + m) % 128 = m := by omega
  have h4 : e ≠ 255 := by omega
  have h5 : e ≠ 0 := by omega
  simp only [h1, h2, h3, h4, h5, ↓reduceIte]
  rcases Nat.le_one_iff_eq_zero_or_eq_one.mp hs with h | h <;> subst h <;> simp

/-- **§3.3's "f32 → bf16 by RNE", at the value**: for a NORMAL f32 word (exponent field
`E` in `1 … 254`) whose rounding does not overflow, the bf16 word decodes to a value
that, on the grid `E − 134`, is the f32 significand `2^23 + M` rounded half-even at 16
bits, with the f32's sign (the carry into the exponent included). -/
theorem f32ToBf16_value {bits : Nat} (hb : bits < 2 ^ 32)
    (hE1 : 1 ≤ (bits / 2 ^ 23) % 256) (hE2 : (bits / 2 ^ 23) % 256 ≤ 254)
    (hov : ¬ ((bits / 2 ^ 23) % 256 = 254 ∧ rneDiv ((bits % 2 ^ 23 : Nat) : Int) 65536 = 128)) :
    ∃ d : Dyadic, bf16Decode (f32ToBf16 bits) = some d ∧ (((bits / 2 ^ 23) % 256 : Nat) : Int) - 134 ≤ d.exp ∧
      d.man * 2 ^ (d.exp - (((bits / 2 ^ 23) % 256 : Nat) - 134 : Int)).toNat =
        (if bits / 2 ^ 31 = 1 then -1 else 1) * rneDiv (2 ^ 23 + ((bits % 2 ^ 23 : Nat) : Int)) 65536 := by
  set E := (bits / 2 ^ 23) % 256 with hE
  set M := bits % 2 ^ 23 with hM
  set sg := bits / 2 ^ 31 with hsg
  have hs1 : sg ≤ 1 := by omega
  have hu : bits % 2 ^ 31 = E * 2 ^ 23 + M := by omega
  have hnan : ¬ 0x7F800000 < bits % 2 ^ 31 := by omega
  obtain ⟨r0, r128⟩ := rneDiv_mant_le (M : Int) (by positivity) (by omega)
  set r := rneDiv (M : Int) 65536 with hr
  have hsig : rneDiv (2 ^ 23 + (M : Int)) 65536 = 128 + r := by
    have h := rneDiv_add_even_mul (M : Int) 128 (by norm_num)
    rw [show (2 : Int) ^ 23 + (M : Int) = (M : Int) + 128 * 65536 by omega, h]
    omega
  have hword : rneDiv ((bits % 2 ^ 31 : Nat) : Int) 65536 = (128 * E : Int) + r := by
    have h := rneDiv_add_even_mul (M : Int) (128 * E) (by omega)
    rw [show ((bits % 2 ^ 31 : Nat) : Int) = (M : Int) + (128 * E : Int) * 65536 by omega, h]
    omega
  rw [f32ToBf16_rne hb hnan, hword, hsig]
  rcases lt_or_eq_of_le r128 with hlt | heq
  · -- no carry: exponent E, mantissa r
    have hw : sg * 32768 + ((128 * E : Int) + r).toNat = sg * 32768 + 128 * E + r.toNat := by omega
    rw [hw, bf16Decode_word hs1 hE1 hE2 (by omega)]
    refine ⟨_, rfl, by dsimp only; omega, ?_⟩
    simp only [sub_self, Int.toNat_zero, pow_zero, mul_one]
    rw [show ((r.toNat : Nat) : Int) = r by omega]
  · -- the carry: exponent E + 1, mantissa 0
    have hE3 : E < 254 := by
      rcases lt_or_eq_of_le hE2 with h | h
      · exact h
      · exact absurd ⟨h, heq⟩ hov
    have hw : sg * 32768 + ((128 * E : Int) + r).toNat = sg * 32768 + 128 * (E + 1) + 0 := by omega
    rw [hw, bf16Decode_word hs1 (by omega) (by omega) (by omega)]
    refine ⟨_, rfl, by dsimp only; push_cast; omega, ?_⟩
    have hx : (((E + 1 : Nat) : Int) - 134 - ((E : Int) - 134)).toNat = 1 := by omega
    simp only [hx, pow_one]
    rw [heq]
    push_cast
    ring

/-- **The overflow hypothesis is needed** (the edge): the largest finite f32,
`0x7F7FFFFF` (exponent field 254, the carry), rounds to bf16's infinity `0x7F80`,
which has no value. -/
theorem f32ToBf16_max_overflows : f32ToBf16 0x7F7FFFFF = 0x7F80 ∧ bf16Decode 0x7F80 = none := by
  constructor
  · unfold f32ToBf16; norm_num
  · rw [bf16Decode_none_iff]

/-- **A SUBNORMAL f32 (exponent field 0)**: the value `M · 2^−149` rounds, on bf16's
subnormal grid `2^−133`, to `RNE(M / 2^16)` units, with the sign, whether the result is
still subnormal or carries into the first normal binade (`±128 · 2^−133`). -/
theorem f32ToBf16_subnormal {bits : Nat} (hb : bits < 2 ^ 32) (hE : (bits / 2 ^ 23) % 256 = 0) :
    bf16Decode (f32ToBf16 bits) =
      some ⟨(if bits / 2 ^ 31 = 1 then -1 else 1) * rneDiv ((bits % 2 ^ 23 : Nat) : Int) 65536, -133⟩ := by
  set M := bits % 2 ^ 23 with hM
  set sg := bits / 2 ^ 31 with hsg
  have hs1 : sg ≤ 1 := by omega
  have hu : bits % 2 ^ 31 = M := by omega
  have hnan : ¬ 0x7F800000 < bits % 2 ^ 31 := by omega
  obtain ⟨r0, r128⟩ := rneDiv_mant_le (M : Int) (by positivity) (by omega)
  set r := rneDiv (M : Int) 65536 with hr
  rw [f32ToBf16_rne hb hnan, hu, ← hsg, ← hr]
  have hrt : ((r.toNat : Nat) : Int) = r := Int.toNat_of_nonneg r0
  rcases lt_or_eq_of_le r128 with hlt | heq
  · -- still subnormal: exponent field 0, mantissa r
    unfold bf16Decode
    dsimp only
    have h1 : (sg * 32768 + r.toNat) / 32768 = sg := by omega
    have h2 : (sg * 32768 + r.toNat) / 128 % 256 = 0 := by omega
    have h3 : (sg * 32768 + r.toNat) % 128 = r.toNat := by omega
    rw [h1, h2, h3]
    simp only [show ¬ (0 : Nat) = 255 by omega, ↓reduceIte, hrt]
    rcases Nat.le_one_iff_eq_zero_or_eq_one.mp hs1 with h | h <;> simp [h]
  · -- the carry into the first normal binade: 128 · 2^(1 − 134)
    have hw : sg * 32768 + r.toNat = sg * 32768 + 128 * 1 + 0 := by omega
    rw [hw, bf16Decode_word hs1 (by omega) (by omega) (by omega), heq]
    rcases Nat.le_one_iff_eq_zero_or_eq_one.mp hs1 with h | h <;> simp [h]

end K3Q

end
