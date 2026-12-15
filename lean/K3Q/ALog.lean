module

public import Mathlib.Tactic
public import K3Q.Decode
public import K3Q.Lut

/-!
# The KDA decay constant (§3.4)

A KDA layer's `A_log` is stored with at least `num_heads` (`H`) entries. The
entries beyond `H` must be zero (a word whose magnitude bits are all zero: `+0`
or `−0`), or the checkpoint does not load, and they are dropped. Each kept entry
is taken as its bf16 word, and the decay scale is the table `L_alog` of §5
indexed by the word's 16 bits:

```
q_h = L_alog[word(A_log[h])] = sat_16(RNE(exp(A_log[h]) · 2^11))      Q4.11
```

A word whose exponent bits are all ones (an infinity or a NaN) has no value: the
machine refuses the checkpoint. (`kanonic_load::weights` checks the length and
the padding; `kanonic_machine::model::Model::new` refuses a non-finite word
through `Luts::exp_a_log_q411`.)

What is proved, for every word list and every table:
- `aLogWords_eq_some_iff`, `aLogWords_length`: the normalization keeps exactly
  the first `H` words, and only when there are at least `H` and every word past
  them is zero;
- `aLogConsts_eq_none_iff`: the constants are refused EXACTLY when there are
  fewer than `H` words, a word past `H` is not zero, or one of the first `H` is
  non-finite (`bf16Decode` refuses it, `Decode.lean`);
- `aLogConsts_length`, `aLogConsts_getElem`: otherwise there is one constant per
  head, the table's entry at that head's word;
- `aLogConsts_index_eq`: for a 16-bit word the index IS the word (the table is
  read at the word's own 16 bits, inside its 65,536 entries);
- `aLogConsts_range`: if the table's entries lie in `[0, 32767]` (Q4.11 of a
  positive value, saturating), so does every constant. The entries themselves
  are data (the trust base), anchored by `reference/lut_vectors.py`.

Not here: an f32-stored `A_log` is rounded to bf16 first (§3.2's dtypes), which
this file takes as given.
-/

public section

namespace K3Q

/-- A stored bf16 word is ZERO when its magnitude bits (0–14) are: `+0` or `−0`
(the machine's `w & 0x7fff == 0`). -/
@[expose] def bf16IsZero (w : Nat) : Bool := w % 32768 == 0

/-- §3.4's normalization of a layer's stored words to `H` heads. -/
@[expose] def aLogWords (ws : List Nat) (H : Nat) : Option (List Nat) :=
  if H ≤ ws.length ∧ (ws.drop H).all bf16IsZero = true then some (ws.take H) else none

/-- The decay constants of one KDA layer: each kept word's `L_alog` entry. A
non-finite kept word refuses the layer. -/
@[expose] def aLogConsts (t : Table) (ws : List Nat) (H : Nat) : Option (List Int) :=
  match aLogWords ws H with
  | none => none
  | some hs =>
    if hs.all (fun w => (bf16Decode w).isSome) = true then some (hs.map fun w => t (w % 65536))
    else none

theorem aLogWords_eq_some_iff (ws : List Nat) (H : Nat) (hs : List Nat) :
    aLogWords ws H = some hs ↔
      H ≤ ws.length ∧ (∀ w ∈ ws.drop H, w % 32768 = 0) ∧ hs = ws.take H := by
  unfold aLogWords
  constructor
  · intro h
    split_ifs at h with hc
    · obtain ⟨h1, h2⟩ := hc
      refine ⟨h1, ?_, (Option.some.inj h).symm⟩
      intro w hw
      have := List.all_eq_true.mp h2 w hw
      simpa [bf16IsZero] using this
  · rintro ⟨h1, h2, rfl⟩
    refine ite_eq_left_iff.mpr fun hn => absurd ⟨h1, List.all_eq_true.mpr fun w hw => ?_⟩ hn
    simpa [bf16IsZero] using h2 w hw

theorem aLogWords_length {ws : List Nat} {H : Nat} {hs : List Nat}
    (h : aLogWords ws H = some hs) : hs.length = H := by
  obtain ⟨h1, _, rfl⟩ := (aLogWords_eq_some_iff ws H hs).mp h
  simp [List.length_take, h1]

/-- The constants are refused exactly when the words are too few, a padding word is
not zero, or a kept word is non-finite. -/
theorem aLogConsts_eq_none_iff (t : Table) (ws : List Nat) (H : Nat) :
    aLogConsts t ws H = none ↔
      ws.length < H ∨ (∃ w ∈ ws.drop H, w % 32768 ≠ 0) ∨
        (∃ w ∈ ws.take H, (w / 128) % 256 = 255) := by
  unfold aLogConsts
  cases hw : aLogWords ws H with
  | none =>
    simp only [true_iff]
    unfold aLogWords at hw
    split_ifs at hw with hc
    rw [not_and_or] at hc
    rcases hc with hc | hc
    · left; omega
    · right; left
      rw [Bool.not_eq_true, List.all_eq_false] at hc
      obtain ⟨w, hm, hz⟩ := hc
      exact ⟨w, hm, by simpa [bf16IsZero] using hz⟩
  | some hs =>
    obtain ⟨h1, h2, rfl⟩ := (aLogWords_eq_some_iff ws H hs).mp hw
    simp only
    constructor
    · intro h
      split_ifs at h with hc
      right; right
      rw [Bool.not_eq_true, List.all_eq_false] at hc
      obtain ⟨w, hm, hn⟩ := hc
      refine ⟨w, hm, ?_⟩
      have : bf16Decode w = none := by simpa using hn
      exact (bf16Decode_none_iff w).mp this
    · rintro (h | ⟨w, hm, hn⟩ | ⟨w, hm, hn⟩)
      · omega
      · exact absurd (h2 w hm) hn
      · refine ite_eq_right_iff.mpr fun hc => absurd hc ?_
        rw [Bool.not_eq_true, List.all_eq_false]
        refine ⟨w, hm, ?_⟩
        have : bf16Decode w = none := (bf16Decode_none_iff w).mpr hn
        simp [this]

theorem aLogConsts_length {t : Table} {ws : List Nat} {H : Nat} {qs : List Int}
    (h : aLogConsts t ws H = some qs) : qs.length = H := by
  unfold aLogConsts at h
  cases hw : aLogWords ws H with
  | none => rw [hw] at h; simp at h
  | some hs =>
    rw [hw] at h
    simp only at h
    split_ifs at h
    rw [← Option.some.inj h, List.length_map]
    exact aLogWords_length hw

/-- Head `h`'s constant is the table's entry at head `h`'s stored word. -/
theorem aLogConsts_getElem {t : Table} {ws : List Nat} {H : Nat} {qs : List Int}
    (h : aLogConsts t ws H = some qs) (i : Nat) (hi : i < qs.length) :
    ∃ hw : i < ws.length, qs[i] = t (ws[i] % 65536) ∧ (bf16Decode ws[i]).isSome := by
  unfold aLogConsts at h
  cases hw : aLogWords ws H with
  | none => rw [hw] at h; simp at h
  | some hs =>
    rw [hw] at h
    simp only at h
    split_ifs at h with hc
    obtain ⟨h1, _, rfl⟩ := (aLogWords_eq_some_iff ws H hs).mp hw
    have hq := Option.some.inj h
    subst hq
    have hi' : i < (ws.take H).length := by simpa using hi
    have hiw : i < ws.length := by
      have := List.length_take_le H ws
      omega
    refine ⟨hiw, ?_, ?_⟩
    · simp [List.getElem_take]
    · have hmem : ws[i] ∈ ws.take H := by
        rw [List.mem_iff_getElem]
        exact ⟨i, hi', by simp [List.getElem_take]⟩
      exact List.all_eq_true.mp hc _ hmem

/-- For a 16-bit word, the table is read at the word itself: an index inside its
65,536 entries. -/
theorem aLogConsts_index_eq {w : Nat} (hw : w < 65536) : w % 65536 = w :=
  Nat.mod_eq_of_lt hw

/-- If the table's entries lie in `[0, 32767]`, so does every constant. -/
theorem aLogConsts_range {t : Table} (ht : InRange t 0 32767) {ws : List Nat} {H : Nat}
    {qs : List Int} (h : aLogConsts t ws H = some qs) : ∀ q ∈ qs, 0 ≤ q ∧ q ≤ 32767 := by
  intro q hq
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hq
  obtain ⟨_, he, _⟩ := aLogConsts_getElem h i hi
  rw [he]
  exact ht _ (Nat.mod_lt _ (by norm_num))

end K3Q

end
