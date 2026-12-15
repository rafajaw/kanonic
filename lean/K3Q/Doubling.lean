module

public import Mathlib.Tactic
public import K3Q.Primitives
public import K3Q.Encoder

/-!
# The doubling relation between adjacent `rshr` shifts

`|rshr v (k−1)| ≤ 2·|rshr v k| + 1`: one step coarser is at most twice the
finer value plus one. It is what turns the KF19 first-fit ("the previous
exponent failed") into the canonical lower bound `|m| ≥ 2^14`.

The proof is the rounding error's: if `q_k = RNE(v/2^k)` and
`q_{k-1} = RNE(v/2^{k-1})`, their errors differ by `2^{k-1}·(q_{k-1} − 2q_k)`,
which is at most `1.5·2^{k-1}`; being an integer multiple of `2^{k-1}`, it is at
most one quantum, so `|q_{k-1} − 2q_k| ≤ 1`.
-/

public section

namespace K3Q

theorem rshr_double (v : Int) {k : Nat} (hk : 1 ≤ k) :
    |rshr v (k - 1)| ≤ 2 * |rshr v k| + 1 := by
  have hd1 : (0 : Int) < 2 ^ (k - 1) := by positivity
  have hd2 : (0 : Int) < 2 ^ k := by positivity
  have hdk : (2 : Int) ^ k = 2 * 2 ^ (k - 1) := by
    have hk' : k = (k - 1) + 1 := by omega
    calc (2 : Int) ^ k = 2 ^ ((k - 1) + 1) := by
          exact congrArg (fun n => (2 : Int) ^ n) hk'
      _ = 2 * 2 ^ (k - 1) := by rw [pow_succ']
  unfold rshr
  set d1 : Int := 2 ^ (k - 1) with hd1def
  set d2 : Int := 2 ^ k with hd2def
  set q1 : Int := rneDiv v d1 with hq1def
  set q2 : Int := rneDiv v d2 with hq2def
  have hd2' : d2 = 2 * d1 := by dsimp [d1, d2]; exact hdk
  have h1 := rneDiv_spec v hd1
  have h2 := rneDiv_spec v hd2
  have hb1 : 2 * |v - q1 * d1| ≤ d1 := by
    have h := abs_le.mpr ⟨h1.1, h1.2.1⟩
    rw [abs_mul] at h
    have h2v : |(2 : Int)| = 2 := by norm_num
    rwa [h2v] at h
  have hb2 : 2 * |v - q2 * d2| ≤ d2 := by
    have h := abs_le.mpr ⟨h2.1, h2.2.1⟩
    rw [abs_mul] at h
    have h2v : |(2 : Int)| = 2 := by norm_num
    rwa [h2v] at h
  have he : d1 * (q1 - 2 * q2) = (v - q2 * d2) - (v - q1 * d1) := by
    rw [hd2']; ring
  have htri : |(v - q2 * d2) - (v - q1 * d1)| ≤
      |v - q2 * d2| + |v - q1 * d1| := by
    have h := abs_add_le (v - q2 * d2) (-(v - q1 * d1))
    have h1 : (v - q2 * d2) + -(v - q1 * d1) = (v - q2 * d2) - (v - q1 * d1) := by ring
    rw [h1, abs_neg] at h
    exact h
  have hsum : 2 * |(v - q2 * d2) - (v - q1 * d1)| ≤ 3 * d1 := by
    nlinarith [hb1, hb2, htri, abs_nonneg (v - q2 * d2),
      abs_nonneg (v - q1 * d1), hd2', hd1]
  have habs : |d1 * (q1 - 2 * q2)| = d1 * |q1 - 2 * q2| := by
    rw [abs_mul, abs_of_pos hd1]
  rw [← he, habs] at hsum
  have hq : 2 * |q1 - 2 * q2| ≤ 3 := by
    have h' : d1 * (2 * |q1 - 2 * q2|) ≤ d1 * 3 := by nlinarith [hsum]
    exact Int.le_of_mul_le_mul_left h' hd1
  have hq' : |q1 - 2 * q2| ≤ 1 := by omega
  have htri2 : |q1| ≤ |q1 - 2 * q2| + |2 * q2| := by
    have h := abs_add_le (q1 - 2 * q2) (2 * q2)
    have heq : (q1 - 2 * q2) + 2 * q2 = q1 := by ring
    rwa [heq] at h
  have h2q : |2 * (q2 : Int)| = 2 * |q2| := by
    rw [abs_mul]
    norm_num
  rw [h2q] at htri2
  omega

/-- The adjacent candidates' doubling relation for the grid move: one step
coarser is at most twice the finer value plus one. -/
theorem regrid_double_bound (v : Int) (g : Int) (b : Int) (x : Nat) (_hx : 1 ≤ x) :
    |regrid v g (b + (x : Int) - 1)| ≤ 2 * |regrid v g (b + (x : Int))| + 1 := by
  set s : Int := b + (x : Int) with hs
  by_cases hA : g ≥ s
  · have hA1 : g ≥ s - 1 := by omega
    have hshift : (g - (s - 1)).toNat = (g - s).toNat + 1 := by
      have h : g - (s - 1) = (g - s) + 1 := by ring
      rw [h]
      omega
    have heq : regrid v g (s - 1) = 2 * regrid v g s := by
      rw [regrid_of_ge hA1, regrid_of_ge hA, hshift, pow_succ']
      ring
    rw [heq, abs_mul]
    have h2 : |(2 : Int)| = 2 := by norm_num
    rw [h2]
    omega
  · have hB : g < s := by omega
    by_cases hB1 : g ≥ s - 1
    · have hg : g = s - 1 := by omega
      rw [regrid_of_ge hB1]
      rw [show (g - (s - 1)).toNat = 0 by omega, pow_zero, mul_one]
      rw [regrid_of_lt (by omega)]
      have h1 : (s - g).toNat = 1 := by omega
      rw [h1]
      have hd := rshr_double v (k := 1) (by norm_num)
      simpa using hd
    · have hB2 : g < s - 1 := by omega
      rw [regrid_of_lt (by omega), regrid_of_lt (by omega)]
      set k : Nat := (s - g).toNat with hk
      have hkpos : 1 ≤ k := by
        have : 0 < s - g := by omega
        omega
      have hkm1 : ((s - 1) - g).toNat = k - 1 := by
        have h : (s - 1) - g = (s - g) - 1 := by ring
        rw [h, hk]
        have h0 : 0 < s - g := by omega
        omega
      rw [hkm1]
      exact rshr_double v hkpos

/-- The KF19 encoder is canonical: a positive chosen exponent implies the
mantissa is at least `2^14`. This discharges the hypothesis of
`encodeFrom_canonical`. -/
theorem encodeKF19_canonical {v g b : Int} {m : Int} {k : Nat}
    (h : encodeKF19 v g b = some (m, k)) (hk : 0 < k) : 2 ^ 14 ≤ |m| := by
  have hs := encodeKF19_spec h
  have hspec := encodeFrom_spec (x := 0) (n := 8) h
  have hm : m = regrid v g (b + (k : Int)) := hs.2.1
  have hprev : ¬ |regrid v g (b + ((k - 1 : Nat) : Int))| < 2 ^ 15 := by
    have := hs.2.2.2 (k - 1) (by omega)
    exact this
  have hdouble : |regrid v g (b + ((k - 1 : Nat) : Int))| ≤ 2 * |m| + 1 := by
    have hd := regrid_double_bound v g b k (by omega)
    have hbk : b + (k : Int) - 1 = b + ((k - 1 : Nat) : Int) := by omega
    rw [hbk, ← hm] at hd
    exact hd
  have hge : 2 ^ 15 ≤ |regrid v g (b + ((k - 1 : Nat) : Int))| := by omega
  omega

/-- The encoder's output is a canonical KF19 pair: exponent ≤ 7, mantissa in
15 bits, and the canonical lower bound when the exponent is positive. -/
theorem encodeKF19_canonical_all {v g b : Int} {m : Int} {k : Nat}
    (h : encodeKF19 v g b = some (m, k)) :
    k ≤ 7 ∧ |m| < 2 ^ 15 ∧ (k = 0 ∨ 2 ^ 14 ≤ |m|) := by
  have hs := encodeKF19_spec h
  refine ⟨hs.1, hs.2.2.1, ?_⟩
  by_cases hk : k = 0
  · exact Or.inl hk
  · exact Or.inr (encodeKF19_canonical h (by omega))

end K3Q

end
