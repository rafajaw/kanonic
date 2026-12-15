module

public import Mathlib.Tactic
public import K3Q.Decode

/-!
# MXFP4: the packed expert codes (§3.3)

A stored byte holds two elements, the LOW nibble first. In a nibble bit 3 is
the sign and bits 0–2 index the doubled magnitudes `[0,1,2,3,4,6,8,12]`. A
scale byte `u` gives `s = u − 127` (the byte `0xFF` is not special-cased), and
an element's value is `code · 2^(s − 1)`.

The theorem proved is that every decoded code is one of the nine doubled
levels: no byte can produce a code outside the format's set.
-/

public section

namespace K3Q

/-- The doubled magnitudes, indexed by the nibble's bits 0–2. -/
@[expose] def mxfp4MagIdx : Nat → Int
  | 0 => 0
  | 1 => 1
  | 2 => 2
  | 3 => 3
  | 4 => 4
  | 5 => 6
  | 6 => 8
  | _ => 12

/-- One nibble: bit 3 is the sign, bits 0–2 the doubled magnitude. -/
@[expose] def mxfp4Nibble (n : Nat) : Int :=
  if (n / 8) % 2 = 1 then -(mxfp4MagIdx (n % 8)) else mxfp4MagIdx (n % 8)

/-- The nine doubled codes `{0, ±1, ±2, ±3, ±4, ±6, ±8, ±12}`. -/
@[expose] def mxfp4Codes : List Int :=
  [0, 1, -1, 2, -2, 3, -3, 4, -4, 6, -6, 8, -8, 12, -12]

/-- Every nibble decodes to a format code. -/
theorem mxfp4Nibble_mem (n : Nat) : mxfp4Nibble n ∈ mxfp4Codes := by
  unfold mxfp4Nibble
  have h8 : n % 8 < 8 := Nat.mod_lt _ (by norm_num)
  interval_cases n % 8 <;>
    (by_cases hs : (n / 8) % 2 = 1 <;> simp [mxfp4MagIdx, mxfp4Codes, hs])

/-- A byte's two codes: the low nibble (the even column) first. -/
@[expose] def unpackByte (b : Nat) : Int × Int :=
  (mxfp4Nibble (b % 16), mxfp4Nibble (b / 16 % 16))

theorem unpackByte_fst_mem (b : Nat) : (unpackByte b).1 ∈ mxfp4Codes :=
  mxfp4Nibble_mem _

theorem unpackByte_snd_mem (b : Nat) : (unpackByte b).2 ∈ mxfp4Codes :=
  mxfp4Nibble_mem _

/-- The scale exponent: `s = u − 127`. -/
@[expose] def mxfp4Scale (u : Nat) : Int := (u : Int) - 127

theorem mxfp4Scale_127 : mxfp4Scale 127 = 0 := by norm_num [mxfp4Scale]
theorem mxfp4Scale_255 : mxfp4Scale 255 = 128 := by norm_num [mxfp4Scale]

/-- An element's exact value: `code · 2^(s − 1)`. -/
@[expose] def mxfp4Elem (code s : Int) : Dyadic := ⟨code, s - 1⟩

end K3Q

end
