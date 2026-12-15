module

public import Mathlib.Tactic

/-!
# The request's admission (§8.4)

A request is admitted exactly when EVERY rule holds (spec §8.4):
1. its spec root is the verifier's (`SpecRoot`), 2. its model root is (`ModelRoot`);
3. its start is permitted (`StartRoot`);
4. `K` is in `1 ..= 1024` (`Cadence`);
5. the sampler fields are valid (`Sampler`);
6. the input is not empty (`EmptyInput`);
7. the input holds at most `2^24` tokens, the wire's bound (`InputTooLong`);
8. the input holds no media token (`MediaToken`);
9. every input token is below the vocabulary (`TokenOutOfVocab`).
(The spec numbers the two roots as one rule, so its list reads 1–8.) The roots, the
start's permission and the sampler's validity are their own checks, taken here
as the booleans they produce.

The rules are a CONJUNCTION, not a sequence: a
refusal's hint names one failing rule, which one is not specified when several fail,
and nothing may depend on it. `admit` (the first failing rule in the spec's listing,
the Rust's order) is ONE conforming implementation.

What is proved:
- `admitRefusals`: every rule that fails, each judged on its own;
- `admit_none_iff`: admitted EXACTLY when every rule holds; `admit_none_iff_refusals`;
- `admit_mem`: `admit`'s refusal is one of the failing rules;
- `AdmitConforms`, `admit_conforms`, `admitConforms_same`: any two conforming
  implementations admit exactly the same requests, whatever order they check in;
- `inputTooLong_mem_iff`: rule 7 fails exactly when the input is longer than `2^24`,
  whatever else fails; `inputTooLong_not_at_bound`: an input of exactly `2^24` tokens
  never fails it (the edge).
-/

public section

namespace K3Q

/-- Why a request is not admitted. -/
inductive RequestError
  | specRoot | modelRoot | startRoot | cadence | sampler | emptyInput | inputTooLong | mediaToken | tokenOutOfVocab
  deriving DecidableEq, Repr

/-- What admission reads of a request: the checks of its roots, start and sampler,
its cadence and its input. -/
structure ReqView where
  specOk : Bool
  modelOk : Bool
  startOk : Bool
  k : Nat
  samplerOk : Bool
  input : List Nat

/-- The wire's bound on the input. -/
@[expose] def maxInput : Nat := 2 ^ 24

/-- The rules, in the spec's listing: each a refusal's hint and the condition that passes it. -/
@[expose] def rules (vocab : Nat) (media : List Nat) : List (RequestError × (ReqView → Bool)) :=
  [ (.specRoot, fun r => r.specOk),
    (.modelRoot, fun r => r.modelOk),
    (.startRoot, fun r => r.startOk),
    (.cadence, fun r => decide (1 ≤ r.k ∧ r.k ≤ 1024)),
    (.sampler, fun r => r.samplerOk),
    (.emptyInput, fun r => !r.input.isEmpty),
    (.inputTooLong, fun r => decide (r.input.length ≤ maxInput)),
    (.mediaToken, fun r => !r.input.any (· ∈ media)),
    (.tokenOutOfVocab, fun r => r.input.all (· < vocab)) ]

/-- The first failing rule of a list. -/
@[expose] def firstFail (rs : List (RequestError × (ReqView → Bool))) (r : ReqView) : Option RequestError :=
  (rs.find? fun e => !e.2 r).map Prod.fst

/-- **One conforming admission: the first failing rule in the spec's listing** (the
Rust's order), or `none` (admitted). Any other order conforms too (`AdmitConforms`). -/
@[expose] def admit (vocab : Nat) (media : List Nat) (r : ReqView) : Option RequestError :=
  firstFail (rules vocab media) r

theorem firstFail_nil (r : ReqView) : firstFail [] r = none := rfl

theorem firstFail_cons (e : RequestError) (p : ReqView → Bool) (rs : List (RequestError × (ReqView → Bool)))
    (r : ReqView) : firstFail ((e, p) :: rs) r = if p r then firstFail rs r else some e := by
  unfold firstFail
  simp only [List.find?_cons]
  cases p r <;> simp

/-- **Admitted exactly when every rule holds.** -/
theorem admit_none_iff (vocab : Nat) (media : List Nat) (r : ReqView) :
    admit vocab media r = none ↔ ∀ e ∈ rules vocab media, e.2 r = true := by
  unfold admit firstFail
  rw [Option.map_eq_none_iff, List.find?_eq_none]
  simp

/-- **Every rule that fails**, each judged on its own, in the spec's listing (not a checking order). -/
@[expose] def admitRefusals (vocab : Nat) (media : List Nat) (r : ReqView) : List RequestError :=
  ((rules vocab media).filter fun e => !e.2 r).map Prod.fst

theorem admit_none_iff_refusals (vocab : Nat) (media : List Nat) (r : ReqView) :
    admit vocab media r = none ↔ admitRefusals vocab media r = [] := by
  rw [admit_none_iff]
  unfold admitRefusals
  simp [List.filter_eq_nil_iff]

/-- **`admit`'s refusal is one of the failing rules.** -/
theorem admit_mem {vocab : Nat} {media : List Nat} {r : ReqView} {e : RequestError}
    (h : admit vocab media r = some e) : e ∈ admitRefusals vocab media r := by
  unfold admit firstFail at h
  unfold admitRefusals
  rw [Option.map_eq_some_iff] at h
  obtain ⟨⟨e', p⟩, hf, rfl⟩ := h
  have hm := List.mem_of_find?_eq_some hf
  have hp := List.find?_some hf
  exact List.mem_map.2 ⟨(e', p), List.mem_filter.2 ⟨hm, hp⟩, rfl⟩

/-- **An admission as §8.4 states it:** admitted exactly when no rule fails; otherwise
refused, naming some failing rule. -/
@[expose] def AdmitConforms (vocab : Nat) (media : List Nat) (f : ReqView → Option RequestError) : Prop :=
  ∀ r, (admitRefusals vocab media r = [] → f r = none) ∧
    (admitRefusals vocab media r ≠ [] → ∃ e ∈ admitRefusals vocab media r, f r = some e)

theorem admit_conforms (vocab : Nat) (media : List Nat) : AdmitConforms vocab media (admit vocab media) := by
  intro r
  refine ⟨fun h => (admit_none_iff_refusals vocab media r).2 h, fun h => ?_⟩
  cases ha : admit vocab media r with
  | none => exact absurd ((admit_none_iff_refusals vocab media r).1 ha) h
  | some e => exact ⟨e, admit_mem ha, rfl⟩

/-- **Two conforming admissions admit exactly the same requests**: the order of the
rules changes only the hint. -/
theorem admitConforms_same {vocab : Nat} {media : List Nat} {f g : ReqView → Option RequestError}
    (hf : AdmitConforms vocab media f) (hg : AdmitConforms vocab media g) (r : ReqView) :
    f r = none ↔ g r = none := by
  by_cases h : admitRefusals vocab media r = []
  · simp [(hf r).1 h, (hg r).1 h]
  · obtain ⟨e, -, he⟩ := (hf r).2 h
    obtain ⟨e', -, he'⟩ := (hg r).2 h
    simp [he, he']

/-- **Rule 7 on its own**: it fails exactly when the input is longer than `2^24`. -/
theorem inputTooLong_mem_iff (vocab : Nat) (media : List Nat) (r : ReqView) :
    RequestError.inputTooLong ∈ admitRefusals vocab media r ↔ maxInput < r.input.length := by
  unfold admitRefusals
  simp only [List.mem_map, List.mem_filter]
  constructor
  · rintro ⟨⟨e, p⟩, ⟨hm, hp⟩, he⟩
    simp only at he
    subst he
    simp only [rules, List.mem_cons, Prod.mk.injEq, reduceCtorEq, false_and, false_or, true_and,
      List.not_mem_nil, or_false] at hm
    subst hm
    simpa using hp
  · intro h
    refine ⟨(.inputTooLong, fun r => decide (r.input.length ≤ maxInput)), ⟨?_, ?_⟩, rfl⟩
    · simp [rules]
    · simpa using h

/-- **The edge**: an input of exactly `2^24` tokens never fails rule 7. -/
theorem inputTooLong_not_at_bound (vocab : Nat) (media : List Nat) (r : ReqView) (h : r.input.length = maxInput) :
    RequestError.inputTooLong ∉ admitRefusals vocab media r := by
  rw [inputTooLong_mem_iff]
  omega

end K3Q

end
