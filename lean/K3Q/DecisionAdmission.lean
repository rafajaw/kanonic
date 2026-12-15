module

public import Mathlib.Tactic
public import K3Q.Admission

/-!
# The decision claim's admission (§8.8)

"The request's rules of §8.4, and: 2 to 8 options; no repeated option; every option
below the vocabulary." Admitted exactly when every rule holds; a refusal's hint names
one failing rule, which one not specified (the rules are a conjunction, as in §8.4).
A decision request carries no `max_output_tokens` and no `top_p`; its sampler check is
its temperature's. `decisionAdmit` (the request's rules, then the options', the Rust's
order) is one conforming implementation.

What is proved:
- `decisionRefusals`: every failing rule, each judged on its own;
- `decisionAdmit_none_iff`: admitted exactly when every request rule holds, there are
  2 to 8 options, none repeated, each below the vocabulary;
  `decisionAdmit_none_iff_refusals`: exactly when no rule fails;
- `decisionAdmit_mem`: its refusal is one of the failing rules;
- `decisionAdmit_edges`: two and eight distinct in-vocabulary options pass the
  options' rules; one and nine are refused `OptionsCount`.
-/

public section

namespace K3Q

/-- Why a decision request's options are not admitted. -/
inductive OptionError
  | count | repeated | outOfVocab
  deriving DecidableEq

/-- A decision request's refusal: a request rule's, or an options rule's. -/
inductive DecisionError
  | request (e : RequestError)
  | options (e : OptionError)
  deriving DecidableEq

/-- The options' rules, in order. -/
@[expose] def optionsCheck (vocab : Nat) (opts : List Nat) : Option OptionError :=
  if !(2 ≤ opts.length ∧ opts.length ≤ 8) then some .count
  else if !opts.Nodup then some .repeated
  else if !opts.all (· < vocab) then some .outOfVocab
  else none

/-- One conforming decision admission: the request's rules, then the options' (the Rust's order). -/
@[expose] def decisionAdmit (vocab : Nat) (media : List Nat) (r : ReqView) (opts : List Nat) :
    Option DecisionError :=
  match admit vocab media r with
  | some e => some (.request e)
  | none => (optionsCheck vocab opts).map .options

theorem optionsCheck_none_iff (vocab : Nat) (opts : List Nat) :
    optionsCheck vocab opts = none ↔
      (2 ≤ opts.length ∧ opts.length ≤ 8) ∧ opts.Nodup ∧ ∀ o ∈ opts, o < vocab := by
  unfold optionsCheck
  split_ifs with h1 h2 h3 <;> simp_all <;> omega

/-- **Admitted exactly when every rule holds.** -/
theorem decisionAdmit_none_iff (vocab : Nat) (media : List Nat) (r : ReqView) (opts : List Nat) :
    decisionAdmit vocab media r opts = none ↔
      admit vocab media r = none ∧ (2 ≤ opts.length ∧ opts.length ≤ 8) ∧ opts.Nodup ∧ ∀ o ∈ opts, o < vocab := by
  unfold decisionAdmit
  cases ha : admit vocab media r with
  | some e => simp
  | none =>
    simp only [Option.map_eq_none_iff, true_and]
    exact optionsCheck_none_iff vocab opts

/-- The options' rules that fail, each judged on its own. -/
@[expose] def optionsRefusals (vocab : Nat) (opts : List Nat) : List OptionError :=
  (if !(2 ≤ opts.length ∧ opts.length ≤ 8) then [.count] else []) ++
  (if !opts.Nodup then [.repeated] else []) ++
  (if !opts.all (· < vocab) then [.outOfVocab] else [])

/-- **Every rule of a decision request that fails**, each judged on its own. -/
@[expose] def decisionRefusals (vocab : Nat) (media : List Nat) (r : ReqView) (opts : List Nat) : List DecisionError :=
  (admitRefusals vocab media r).map .request ++ (optionsRefusals vocab opts).map .options

theorem optionsCheck_none_iff_refusals (vocab : Nat) (opts : List Nat) :
    optionsCheck vocab opts = none ↔ optionsRefusals vocab opts = [] := by
  unfold optionsCheck optionsRefusals
  split_ifs <;> simp_all

theorem optionsCheck_mem {vocab : Nat} {opts : List Nat} {e : OptionError} (h : optionsCheck vocab opts = some e) :
    e ∈ optionsRefusals vocab opts := by
  unfold optionsCheck at h
  unfold optionsRefusals
  split_ifs at h <;> cases h <;> simp_all

theorem decisionAdmit_none_iff_refusals (vocab : Nat) (media : List Nat) (r : ReqView) (opts : List Nat) :
    decisionAdmit vocab media r opts = none ↔ decisionRefusals vocab media r opts = [] := by
  unfold decisionAdmit decisionRefusals
  cases ha : admit vocab media r with
  | some e =>
    have hm := admit_mem ha
    simp only [reduceCtorEq, false_iff, List.append_eq_nil_iff, List.map_eq_nil_iff, not_and]
    intro h
    rw [h] at hm
    simp at hm
  | none =>
    rw [(admit_none_iff_refusals vocab media r).1 ha]
    simp only [Option.map_eq_none_iff, List.map_nil, List.nil_append, List.map_eq_nil_iff]
    exact optionsCheck_none_iff_refusals vocab opts

/-- **`decisionAdmit`'s refusal is one of the failing rules.** -/
theorem decisionAdmit_mem {vocab : Nat} {media : List Nat} {r : ReqView} {opts : List Nat} {e : DecisionError}
    (h : decisionAdmit vocab media r opts = some e) : e ∈ decisionRefusals vocab media r opts := by
  unfold decisionAdmit at h
  unfold decisionRefusals
  cases ha : admit vocab media r with
  | some e' =>
    rw [ha] at h
    cases h
    exact List.mem_append_left _ (List.mem_map.2 ⟨e', admit_mem ha, rfl⟩)
  | none =>
    rw [ha] at h
    simp only [Option.map_eq_some_iff] at h
    obtain ⟨o, ho, rfl⟩ := h
    exact List.mem_append_right _ (List.mem_map.2 ⟨o, optionsCheck_mem ho, rfl⟩)

/-- **The edges**: two and eight distinct in-vocabulary options pass; one and nine are
refused for their count. -/
theorem decisionAdmit_edges (vocab : Nat) (hv : 9 ≤ vocab) :
    optionsCheck vocab [0, 1] = none ∧ optionsCheck vocab [0, 1, 2, 3, 4, 5, 6, 7] = none ∧
      optionsCheck vocab [0] = some .count ∧ optionsCheck vocab [0, 1, 2, 3, 4, 5, 6, 7, 8] = some .count := by
  refine ⟨?_, ?_, by simp [optionsCheck], by simp [optionsCheck]⟩
  · rw [optionsCheck_none_iff]; simp; omega
  · rw [optionsCheck_none_iff]; simp; omega

end K3Q

end
