module

public import Mathlib.Tactic

/-!
# The model's layers (§1)

The config lists the MLA layers ONE-BASED (`full_attn_layers`) and the KDA layers
one-based (`kda_layers`), or the complement when that list is absent. A layer
listed in both or neither is refused. A layer is MoE iff
`l ≥ first_k_dense_replace` and `l mod moe_layer_freq = 0` (0-based). On a config
with the DSA indexer, `dsa_layers` (one-based) must equal the MLA layers exactly.

What is proved:
- `layerKinds_eq_some_iff`: the kinds are accepted EXACTLY when every layer is in
  exactly one of the two lists (or, with `kda_layers` absent, always);
- `layerKinds_length`, `layerKinds_getElem`: then layer `l` is MLA iff `l + 1` is
  in `full_attn_layers` — the one-based reading;
- `layerKinds_absent`: with `kda_layers` absent the kinds are always accepted, and
  every layer not listed MLA is KDA;
- `dsaOk_mla`: an accepted DSA list names exactly the MLA layers;
- `isMoe_k31`: at `first_k_dense_replace = 1` and `moe_layer_freq = 1` (K3.1 Pro),
  layer 0 is dense and every later layer MoE.
-/

public section

namespace K3Q

/-- Layer `l` (0-based) is listed MLA. -/
@[expose] def listedMla (fullAttn : List Nat) (l : Nat) : Bool := (l + 1) ∈ fullAttn

/-- Layer `l` is listed KDA: by `kda_layers` when present, else the complement. -/
@[expose] def listedKda (fullAttn : List Nat) (kda : Option (List Nat)) (l : Nat) : Bool :=
  match kda with
  | some ks => (l + 1) ∈ ks
  | none => !listedMla fullAttn l

/-- Every listed id names a layer: one-based, `1 ..= n` (the Rust `one_based_list` refuses any other). -/
@[expose] def idsInRange (n : Nat) (xs : List Nat) : Bool := xs.all (fun x => 1 ≤ x && x ≤ n)

/-- The listed ids of both lists are in range (an absent KDA list has none). -/
@[expose] def listsInRange (n : Nat) (fullAttn : List Nat) (kda : Option (List Nat)) : Bool :=
  idsInRange n fullAttn && (kda.map (idsInRange n)).getD true

/-- The kinds of `n` layers (`true` = MLA), or a refusal when an id is not a layer, or a layer is listed in both or
neither. -/
@[expose] def layerKinds (n : Nat) (fullAttn : List Nat) (kda : Option (List Nat)) : Option (List Bool) :=
  if listsInRange n fullAttn kda ∧ (List.range n).all (fun l => listedMla fullAttn l != listedKda fullAttn kda l) then
    some ((List.range n).map (listedMla fullAttn))
  else none

theorem layerKinds_eq_some_iff (n : Nat) (fullAttn : List Nat) (kda : Option (List Nat)) :
    (∃ ks, layerKinds n fullAttn kda = some ks) ↔
      listsInRange n fullAttn kda = true ∧
      ∀ l < n, (listedMla fullAttn l = true ↔ listedKda fullAttn kda l = false) := by
  unfold layerKinds
  constructor
  · rintro ⟨ks, h⟩
    split_ifs at h with hc
    refine ⟨hc.1, fun l hl => ?_⟩
    have := List.all_eq_true.mp hc.2 l (List.mem_range.mpr hl)
    cases hm : listedMla fullAttn l <;> cases hk : listedKda fullAttn kda l <;> simp_all
  · rintro ⟨hr, h⟩
    refine ⟨_, ite_eq_left_iff.mpr fun hn => absurd ⟨hr, List.all_eq_true.mpr fun l hl => ?_⟩ hn⟩
    have := h l (List.mem_range.mp hl)
    cases hm : listedMla fullAttn l <;> cases hk : listedKda fullAttn kda l <;> simp_all

/-- An id outside `1 ..= n` is refused, whatever the rest. -/
theorem layerKinds_out_of_range {n : Nat} {fullAttn : List Nat} {kda : Option (List Nat)} {x : Nat}
    (hx : x ∈ fullAttn) (hout : x = 0 ∨ n < x) : layerKinds n fullAttn kda = none := by
  unfold layerKinds listsInRange idsInRange
  split_ifs with h
  · simp only [Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at h
    have := h.1.1 x hx
    omega
  · rfl

theorem layerKinds_length {n : Nat} {fullAttn : List Nat} {kda : Option (List Nat)} {ks : List Bool}
    (h : layerKinds n fullAttn kda = some ks) : ks.length = n := by
  unfold layerKinds at h
  split_ifs at h
  simp only [Option.some.injEq] at h
  subst h
  simp

/-- The one-based reading: layer `l` is MLA iff `l + 1` is listed. -/
theorem layerKinds_getElem {n : Nat} {fullAttn : List Nat} {kda : Option (List Nat)} {ks : List Bool}
    (h : layerKinds n fullAttn kda = some ks) (l : Nat) (hl : l < ks.length) :
    ks[l] = true ↔ (l + 1) ∈ fullAttn := by
  unfold layerKinds at h
  split_ifs at h
  simp only [Option.some.injEq] at h
  subst h
  simp [listedMla]

/-- The edge: a one-layer config whose MLA list names layer 2 is refused. -/
theorem layerKinds_one_layer_refuses_id_two : layerKinds 1 [2] none = none := by decide

/-- With `kda_layers` absent and every MLA id a layer, the kinds are accepted: the complement. -/
theorem layerKinds_absent (n : Nat) (fullAttn : List Nat) (hr : idsInRange n fullAttn = true) :
    layerKinds n fullAttn none = some ((List.range n).map (listedMla fullAttn)) := by
  unfold layerKinds
  exact ite_eq_left_iff.mpr fun hn =>
    absurd ⟨by simp [listsInRange, hr], List.all_eq_true.mpr fun l _ => by simp [listedKda]⟩ hn

/-- A DSA list is accepted when it names exactly the MLA layers (as one-based sets). -/
@[expose] def dsaOk (fullAttn dsa : List Nat) : Prop := ∀ k, k ∈ dsa ↔ k ∈ fullAttn

/-- An accepted DSA list names exactly the MLA layers. -/
theorem dsaOk_mla {fullAttn dsa : List Nat} (h : dsaOk fullAttn dsa) (l : Nat) :
    (l + 1) ∈ dsa ↔ listedMla fullAttn l = true := by
  simp [listedMla, h (l + 1)]

/-- Layer `l` (0-based) is MoE. -/
@[expose] def isMoe (firstKDense freq l : Nat) : Bool := decide (firstKDense ≤ l) && l % freq == 0

/-- K3.1 Pro (`first_k_dense_replace = 1`, `moe_layer_freq = 1`): layer 0 dense, every later layer MoE. -/
theorem isMoe_k31 (l : Nat) : isMoe 1 1 l = true ↔ 1 ≤ l := by
  simp [isMoe, Nat.mod_one]

end K3Q

end
