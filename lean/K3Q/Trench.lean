module

public import Mathlib.Tactic

/-!
# The trenches (§8.5)

At cadence `K`, a claim of `n` passes has `m = ⌈n / K⌉` trenches; trench `j`
(1-based) holds the passes `(j − 1) · K … min(j · K, n) − 1`. One post per trench.

What is proved, for every `K ≥ 1`:
- `inTrench_trenchOf`, `trenchOf_unique`: pass `p < n` lies in trench
  `p / K + 1` and in no other: **the trenches partition the passes**;
- `trenchOf_le_count`: that trench is one of the `⌈n / K⌉`;
- `trench_nonempty`: every trench `1 … ⌈n / K⌉` holds at least one pass (its first,
  `(j − 1) · K < n`); `trench_beyond`: a trench past `⌈n / K⌉` holds none.
-/

public section

namespace K3Q

/-- The number of trenches: `⌈n / K⌉`. -/
@[expose] def trenchCount (K n : Nat) : Nat := (n + K - 1) / K

/-- Pass `p` lies in trench `j` (1-based). -/
@[expose] def InTrench (K n j p : Nat) : Prop := 1 ≤ j ∧ (j - 1) * K ≤ p ∧ p < min (j * K) n

/-- The trench of pass `p`. -/
@[expose] def trenchOf (K p : Nat) : Nat := p / K + 1

theorem inTrench_trenchOf {K n p : Nat} (hK : 0 < K) (hp : p < n) : InTrench K n (trenchOf K p) p := by
  unfold InTrench trenchOf
  have hdm := Nat.div_add_mod p K
  have hmod := Nat.mod_lt p hK
  refine ⟨by simp, ?_, ?_⟩
  · simp only [Nat.add_sub_cancel]
    rw [Nat.mul_comm]; omega
  · rw [lt_min_iff]
    refine ⟨?_, hp⟩
    rw [Nat.add_mul, one_mul, Nat.mul_comm]; omega

theorem trenchOf_unique {K n j p : Nat} (_ : 0 < K) (h : InTrench K n j p) : j = trenchOf K p := by
  obtain ⟨hj, hlo, hhi⟩ := h
  rw [lt_min_iff] at hhi
  unfold trenchOf
  have hd : p / K = j - 1 := by
    apply Nat.div_eq_of_lt_le
    · exact hlo
    · have : j - 1 + 1 = j := by omega
      rw [this]; exact hhi.1
  omega

theorem trenchOf_le_count {K n p : Nat} (hK : 0 < K) (hp : p < n) : trenchOf K p ≤ trenchCount K n := by
  unfold trenchOf trenchCount
  have h1 : p / K + 1 = (p + K) / K := by rw [Nat.add_div_right _ hK]
  rw [h1]
  exact Nat.div_le_div_right (by omega)

theorem trench_nonempty {K n j : Nat} (hK : 0 < K) (hj1 : 1 ≤ j) (hj : j ≤ trenchCount K n) :
    (j - 1) * K < n := by
  unfold trenchCount at hj
  have h := (Nat.le_div_iff_mul_le hK).mp hj
  have : (j - 1) * K + K = j * K := by
    have e : j = (j - 1) + 1 := by omega
    conv_rhs => rw [e]
    ring
  omega

theorem trench_beyond {K n j p : Nat} (hK : 0 < K) (hj : trenchCount K n < j) : ¬ InTrench K n j p := by
  rintro ⟨_, hlo, hhi⟩
  rw [lt_min_iff] at hhi
  unfold trenchCount at hj
  have h := (Nat.div_lt_iff_lt_mul hK).mp hj
  have : (j - 1) * K + K = j * K := by
    have e : j = (j - 1) + 1 := by omega
    conv_rhs => rw [e]
    ring
  omega

end K3Q

end
