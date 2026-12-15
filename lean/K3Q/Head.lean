module

public import Mathlib.Tactic
public import K3Q.Forward
public import K3Q.NormOut
public import K3Q.AttnRes
public import K3Q.Align

/-!
# The head as a composition (§6.8)

`hf = mix(p, B, model.output_attn_res pair)`, then `hn = RMSNorm(hf, model.norm)` on base `2^−13`, then each
`lm_head` row's exact dot moved to the Q9.6 logit grid `2^−6` (`head_one`). Built from `mix` (AttnRes), `rmsNorm`
(NormOut), `dot` (Products) and `headLogit` (Forward).

What is proved:
- `headLogits_length`: one logit per `lm_head` row;
- `headLogit_fits_i64`, `headLogits_fit_i64`: over the weight domain and a hidden width of at most `2^16`, every logit
  fits i64 (the machine's `to_fixed` asserts it);
- `head_example`: one worked example equal to the machine's own outputs.
-/

public section

namespace K3Q

/-- **The head's logits** (spec §6.8) from the mix's output `hf` (the residual on the P grid `2^−16`): the final
RMSNorm `(nw, e_nw)` onto base `2^−13` (its input grid `−16` is above the floor, so no regrid: `rmsNormStored_eq`),
then each `lm_head` row `(ŵ, e_row)`'s exact dot on grid `e_row − 13`, moved to the Q9.6 grid `2^−6`. -/
@[expose] def headLogits (hf nw : List Int) (enw : Int) (rows : List (List Int × Int)) : List Int :=
  rows.map fun r => headLogit (dot r.1 (rmsNorm hf nw enw (-16))) (r.2 - 13)

/-- **The head** (spec §6.8): `hf = mix(p, B, model.output_attn_res pair)`, then `headLogits`. -/
@[expose] def head (expTab : Int → Int) (p : List Int) (B : List (List Int)) (w : List Int) (e_w : Int)
    (nw : List Int) (enw : Int) (rows : List (List Int × Int)) : List Int :=
  headLogits (mix expTab p B w e_w) nw enw rows

theorem headLogits_length (hf nw : List Int) (enw : Int) (rows : List (List Int × Int)) :
    (headLogits hf nw enw rows).length = rows.length := by
  simp [headLogits]

/-- **A logit fits i64 over the weight domain** (spec §6.8: "a vector of `vocab_size` int64 values"; §11): a row of
at most `2^16` values with `|ŵ| < 2^15` against a norm output (`|x̂| < 2^22`) has `|d| ≤ 2^53`; the move to `−6` is a
left shift of at most `16 − 7 = 9` (to `2^62`) or a right shift, which never grows it. -/
theorem headLogit_fits_i64 {ws xs : List Int} {e : Int} (hlen : ws.length = xs.length) (hN : ws.length ≤ 2 ^ 16)
    (hw : ∀ w ∈ ws, |w| < 2 ^ 15) (hx : ∀ x ∈ xs, |x| < 2 ^ 22) (he : WeightDomain e) :
    |headLogit (dot ws xs) (e - 13)| < 2 ^ 63 := by
  have hd := dot_bound hlen hw hx
  have hN' : ((ws.length : Nat) : Int) ≤ 2 ^ 16 := by exact_mod_cast hN
  have hd' : |dot ws xs| ≤ 2 ^ 53 := by
    calc |dot ws xs| ≤ (ws.length : Int) * 2 ^ 37 := hd
      _ ≤ 2 ^ 16 * 2 ^ 37 := by gcongr
      _ = 2 ^ 53 := by norm_num
  unfold headLogit
  by_cases hge : e - 13 ≥ -6
  · rw [regrid_of_ge hge, abs_mul, abs_of_pos (by positivity : (0 : Int) < 2 ^ (e - 13 - -6).toNat)]
    have hk : (e - 13 - -6).toNat ≤ 9 := by unfold WeightDomain at he; omega
    have hp : (2 : Int) ^ (e - 13 - -6).toNat ≤ 2 ^ 9 := pow_le_pow_right₀ (by norm_num) hk
    calc |dot ws xs| * 2 ^ (e - 13 - -6).toNat ≤ 2 ^ 53 * 2 ^ 9 := by
          apply mul_le_mul hd' hp (by positivity) (by positivity)
      _ < 2 ^ 63 := by norm_num
  · rw [regrid_of_lt hge]
    calc |rshr (dot ws xs) (-6 - (e - 13)).toNat| ≤ |dot ws xs| := abs_rshr_le _ _
      _ < 2 ^ 63 := by linarith

/-- **Every logit of the head fits i64** when every `lm_head` row is in the weight domain and the hidden width is at
most `2^16` (K3.1's is 7,168): the machine's `to_fixed` never meets its i64 assertion on an admitted checkpoint. -/
theorem headLogits_fit_i64 {hf nw : List Int} {enw : Int} {rows : List (List Int × Int)}
    (hn : nw.length = hf.length) (hN : hf.length ≤ 2 ^ 16)
    (hrows : ∀ r ∈ rows, r.1.length = hf.length ∧ (∀ w ∈ r.1, |w| < 2 ^ 15) ∧ WeightDomain r.2) :
    ∀ l ∈ headLogits hf nw enw rows, |l| < 2 ^ 63 := by
  intro l hl
  unfold headLogits at hl
  obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hl
  obtain ⟨hrl, hrw, hre⟩ := hrows r hr
  have hlen : (rmsNorm hf nw enw (-16)).length = hf.length := rmsNorm_length hn enw (-16)
  exact headLogit_fits_i64 (by rw [hrl, hlen]) (by rw [hrl]; exact hN) hrw (rmsNorm_abs_lt hf nw enw (-16)) hre

/-- HEAD1's final-norm scale: `ss = 2.5·10^9`, `v = 1310720000000000 + ε̂(−16)`, `ε̂(−16) = 45035996274`. -/
theorem normScale_head_example : normScale [30000, 40000] (-16) = 36204489 := by
  unfold normScale rmsScale rmsScaleArg isqrt epsHat divRNE
  have h : rneDiv ((([30000, 40000] : List Int).map fun x => x * x).sum * 2 ^ 20)
      (([30000, 40000] : List Int).length : Int) +
      rneDiv (1 * 2 ^ (20 - 2 * (-16 : Int)).toNat) 100000 = 1310765035996274 := by
    simp [rneDiv]
  rw [h, show (1310765035996274 : Int).toNat = 1310765035996274 from rfl]
  symm; rw [Nat.eq_sqrt]; norm_num

/-- **HEAD1**, against the machine (`rmsnorm`, `matmul_bf16`, `to_fixed(−6)` on the same inputs):
`hf = [30000, 40000]`, the final norm's weights 1, three `lm_head` rows, the third at `e_row = 10` (its dot's grid
`−3`, a left shift of 3 to Q9.6). -/
theorem head_example :
    headLogits [30000, 40000] [16384, 16384] (-14) [([16384, 0], -14), ([-8192, 16384], -14), ([300, -20000], 10)] =
      [54, 45, -1466197600] := by
  have hn : rmsNorm [30000, 40000] [16384, 16384] (-14) (-16) = [6951, 9268] := by
    unfold rmsNorm
    rw [normScale_head_example]
    simp [storeKF19Div, encodeKF19Div, encodeDivFrom, divCand, rneDiv]
  unfold headLogits
  rw [hn]
  simp [headLogit, dot, regrid, rshr, rneDiv]

end K3Q

end
