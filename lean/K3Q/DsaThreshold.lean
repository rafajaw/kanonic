module

public import Mathlib.Tactic
public import K3Q.MLA

/-!
# The DSA selection by threshold (§6.5): the spec's "Equivalently"

§6.5 defines the selection as the `index_topk` best positions (score descending, a tie
to the LOWER position: `dsaSel`) and says: "Equivalently (`dsa_select_by_threshold`):
with `τ` the `index_topk`-th largest score, every position scoring above `τ`, then the
lowest positions scoring exactly `τ` until `index_topk` are chosen." The machine's
`ops::dsa_select_by_threshold` writes the second half with prefix counts:
`s ∈ S ⇔ score_s > τ ∨ (score_s = τ ∧ eq[s] < k − gt[n])`, with `gt[n]` the positions
above `τ` and `eq[s]` the positions before `s` scoring exactly `τ`.

What is proved:
- `rank_split`: a position's rank is the positions scoring above it plus the earlier
  positions scoring the same;
- `exists_rank`: for `1 ≤ k ≤ n` some position has rank `k − 1` (its score is `τ`);
- `thrSel_eq_dsaSel`: with `τ` the score at rank `k − 1`, the threshold rule IS the
  selection;
- `dsaTau_select`: so `thrSel` at `dsaTau` (the machine's `τ`) is `dsaSel` for
  `1 ≤ k < n`, and `dsaTau_all`: for `n ≤ k`, where `τ` is i64's minimum, it selects
  every position when the scores are in i64. The spec's "Equivalently" holds.
-/

public section

namespace K3Q

/-- `gt[n]`: the positions below `n` scoring above `τ`. -/
@[expose] def gtCount (f : Nat → Int) (τ : Int) (n : Nat) : Nat :=
  ((Finset.range n).filter (fun s => τ < f s)).card

/-- `eq[s]`: the positions before `s` scoring exactly `τ`. -/
@[expose] def eqBefore (f : Nat → Int) (τ : Int) (s : Nat) : Nat :=
  ((Finset.range s).filter (fun z => f z = τ)).card

/-- `dsa_select_by_threshold`: above `τ`, or at `τ` while `eq[s] < k − gt[n]`. -/
@[expose] def thrSel (f : Nat → Int) (n k : Nat) (τ : Int) : Finset Nat :=
  (Finset.range n).filter (fun s => τ < f s ∨ (f s = τ ∧ eqBefore f τ s + gtCount f τ n < k))

/-- The machine's `τ`: the score at rank `k − 1`, and i64's minimum when `n ≤ k`. -/
@[expose] def dsaTau (f : Nat → Int) (n k : Nat) : Int :=
  if n ≤ k then -(2 ^ 63) else
  match (List.range n).find? (fun i => dsaRank f n i + 1 = k) with
  | some p => f p
  | none => -(2 ^ 63)

theorem eqBefore_mono {f : Nat → Int} {τ : Int} {a b : Nat} (h : a ≤ b) : eqBefore f τ a ≤ eqBefore f τ b := by
  unfold eqBefore
  apply Finset.card_le_card
  apply Finset.filter_subset_filter
  intro x hx
  rw [Finset.mem_range] at hx ⊢
  omega

theorem eqBefore_succ_of_eq {f : Nat → Int} {τ : Int} {s : Nat} (h : f s = τ) :
    eqBefore f τ (s + 1) = eqBefore f τ s + 1 := by
  unfold eqBefore
  rw [Finset.range_add_one, Finset.filter_insert]
  simp [h]

theorem eqBefore_lt {f : Nat → Int} {τ : Int} {s p : Nat} (hs : f s = τ) (h : s < p) :
    eqBefore f τ s < eqBefore f τ p := by
  have h1 := eqBefore_succ_of_eq (f := f) hs
  have h2 := eqBefore_mono (f := f) (τ := τ) (show s + 1 ≤ p by omega)
  omega

/-- **A rank is the positions above plus the earlier ones at the same score.** -/
theorem rank_split {f : Nat → Int} {n p : Nat} (hp : p < n) :
    dsaRank f n p = gtCount f (f p) n + eqBefore f (f p) p := by
  unfold dsaRank gtCount eqBefore
  have hsplit : (Finset.range n).filter (fun z => outranks f z p) =
      (Finset.range n).filter (fun z => f p < f z) ∪ (Finset.range p).filter (fun z => f z = f p) := by
    ext z
    simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_union]
    constructor
    · rintro ⟨hz, h⟩
      unfold outranks at h
      rcases h with h | ⟨he, hlt⟩
      · exact Or.inl ⟨hz, h⟩
      · exact Or.inr ⟨hlt, he⟩
    · rintro (⟨hz, h⟩ | ⟨hlt, he⟩)
      · exact ⟨hz, Or.inl h⟩
      · exact ⟨by omega, Or.inr ⟨he, hlt⟩⟩
  rw [hsplit, Finset.card_union_of_disjoint]
  rw [Finset.disjoint_left]
  intro z h1 h2
  simp only [Finset.mem_filter, Finset.mem_range] at h1 h2
  omega

/-- For `1 ≤ k ≤ n`, some position has rank `k − 1`. -/
theorem exists_rank {f : Nat → Int} {n k : Nat} (h1 : 1 ≤ k) (h2 : k ≤ n) :
    ∃ p, p < n ∧ dsaRank f n p + 1 = k := by
  have hc1 := dsaSel_card_eq f n k
  have hc0 := dsaSel_card_eq f n (k - 1)
  rw [min_eq_right h2] at hc1
  rw [min_eq_right (by omega)] at hc0
  have hsub : dsaSel f n (k - 1) ⊂ dsaSel f n k := by
    rw [Finset.ssubset_iff_subset_ne]
    constructor
    · intro i hi
      rw [dsaSel_mem_iff] at hi ⊢
      omega
    · intro he
      rw [he] at hc0
      omega
  obtain ⟨p, hp, hnp⟩ := Finset.exists_of_ssubset hsub
  rw [dsaSel_mem_iff] at hp
  have hn : ¬ dsaRank f n p < k - 1 := fun h => hnp (dsaSel_mem_iff.mpr ⟨hp.1, h⟩)
  exact ⟨p, hp.1, by omega⟩

/-- **The threshold rule is the selection**, with `τ` the score at rank `k − 1`. -/
theorem thrSel_eq_dsaSel {f : Nat → Int} {n k p : Nat} (hp : p < n) (hk : dsaRank f n p + 1 = k) :
    thrSel f n k (f p) = dsaSel f n k := by
  have hr := rank_split (f := f) hp
  ext s
  rw [dsaSel_mem_iff]
  simp only [thrSel, Finset.mem_filter, Finset.mem_range]
  constructor
  · rintro ⟨hs, h | ⟨he, hc⟩⟩
    · refine ⟨hs, ?_⟩
      have := dsaRank_strict (f := f) (Or.inl h : outranks f s p) hs hp
      omega
    · refine ⟨hs, ?_⟩
      by_cases hsp : s = p
      · subst hsp; omega
      · rcases lt_or_gt_of_ne hsp with hlt | hgt
        · have := dsaRank_strict (f := f) (Or.inr ⟨he, hlt⟩ : outranks f s p) hs hp
          omega
        · exfalso
          have := eqBefore_lt (f := f) (τ := f p) rfl hgt
          omega
  · rintro ⟨hs, hrk⟩
    refine ⟨hs, ?_⟩
    rcases lt_trichotomy (f s) (f p) with hlt | heq | hgt
    · exfalso
      have := dsaRank_strict (f := f) (Or.inl hlt : outranks f p s) hp hs
      omega
    · right
      refine ⟨heq, ?_⟩
      by_cases hsp : s = p
      · subst hsp; omega
      · rcases lt_or_gt_of_ne hsp with hl | hg
        · have := eqBefore_lt (f := f) (τ := f p) heq hl
          omega
        · exfalso
          have := dsaRank_strict (f := f) (Or.inr ⟨heq.symm, hg⟩ : outranks f p s) hp hs
          omega
    · exact Or.inl hgt

/-- **The spec's "Equivalently"**, for `1 ≤ k < n`: the threshold rule at the machine's
`τ` is the selection. -/
theorem dsaTau_select {f : Nat → Int} {n k : Nat} (h1 : 1 ≤ k) (h2 : k < n) :
    thrSel f n k (dsaTau f n k) = dsaSel f n k := by
  unfold dsaTau
  simp only [show ¬ n ≤ k by omega, ↓reduceIte]
  cases hq : (List.range n).find? (fun i => dsaRank f n i + 1 = k) with
  | none =>
    exfalso
    obtain ⟨p, hp, hk⟩ := exists_rank (f := f) h1 h2.le
    have := List.find?_eq_none.mp hq p (List.mem_range.mpr hp)
    simp only [decide_eq_true_eq] at this
    exact this hk
  | some q =>
    have hqp := List.find?_some hq
    have hqm := List.mem_of_find?_eq_some hq
    simp only [decide_eq_true_eq] at hqp
    exact thrSel_eq_dsaSel (List.mem_range.mp hqm) hqp

/-- For `n ≤ k`, `τ` is i64's minimum and the rule selects every position, which is the
selection, when the scores are in i64. -/
theorem dsaTau_all {f : Nat → Int} {n k : Nat} (h : n ≤ k) (hf : ∀ s < n, -(2 : Int) ^ 63 ≤ f s) :
    thrSel f n k (dsaTau f n k) = dsaSel f n k := by
  unfold dsaTau
  simp only [h, ↓reduceIte]
  rw [dsaSel_all f h]
  ext s
  simp only [thrSel, Finset.mem_filter, Finset.mem_range]
  constructor
  · exact fun h => h.1
  · intro hs
    refine ⟨hs, ?_⟩
    rcases lt_or_eq_of_le (hf s hs) with hlt | heq
    · exact Or.inl hlt
    · right
      refine ⟨heq.symm, ?_⟩
      have hsub : (Finset.range s).filter (fun z => f z = -(2 : Int) ^ 63) ∪
          (Finset.range n).filter (fun z => -(2 : Int) ^ 63 < f z) ⊆ (Finset.range n).erase s := by
        intro z hz
        simp only [Finset.mem_union, Finset.mem_filter, Finset.mem_range] at hz
        rw [Finset.mem_erase, Finset.mem_range]
        rcases hz with ⟨hz, _⟩ | ⟨hz, hlt⟩
        · exact ⟨by omega, by omega⟩
        · refine ⟨?_, hz⟩
          rintro rfl
          rw [← heq] at hlt
          exact lt_irrefl _ hlt
      have hdisj : Disjoint ((Finset.range s).filter (fun z => f z = -(2 : Int) ^ 63))
          ((Finset.range n).filter (fun z => -(2 : Int) ^ 63 < f z)) := by
        rw [Finset.disjoint_left]
        intro z h1 h2
        simp only [Finset.mem_filter] at h1 h2
        rw [h1.2] at h2
        exact lt_irrefl _ h2.2
      have hc := Finset.card_le_card hsub
      rw [Finset.card_union_of_disjoint hdisj, Finset.card_erase_of_mem (Finset.mem_range.mpr hs),
        Finset.card_range] at hc
      unfold eqBefore gtCount
      omega

end K3Q

end
