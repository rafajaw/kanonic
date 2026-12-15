module

public import Mathlib.Tactic
public import K3Q.Norm
public import K3Q.Encoder
public import K3Q.Align

/-!
# The residual stream and the norms' laws (§6.1, §6.2)

**§6.1.** An AF1 vector is added into the residual `p` (int32 on the P grid
`2^−16`) element by element: `p_j ← sat_32(p_j + regrid(a_j, base, −16))`.

**§6.2.** The norm-input rule `g_in = max(g_rep, −28)`; the LayerNorm's centered
vector `c_j = n · x_j − Σ x`; the L2 norm `sat_16(divRNE(x_j, s, 15))` with
`s = isqrt(Σ x² + ε̂)`. (`Norm.lean` defines ε̂, the RMS scale argument and the
scale constant.)

What is proved:
- `addIntoP_exact`: when the AF1 grid is at or above the P grid and the sum fits
  i32, the add is EXACT: `p + a · 2^(base + 16)`; `addIntoP_range`: the result is
  always an i32; `addIntoP_restart`: a restarting residual is `0 + a`;
- `normInputGrid_ge`, `normInputGrid_eq`: no norm computes on a grid below `−28`,
  and a stored grid at or above it is used as it is;
- `center_sum`: the centered vector sums to exactly 0;
- `l2_input_le`: every input of the L2 norm is at most its scale `s` in
  magnitude; `l2_out_le`: so each output, before saturation, is at most `2^15` in
  magnitude, and the saturation fires only at exactly `±2^15`;
- the full RMSNorm (`rmsNorm`, steps 2–5; `rmsNormStored`, step 1 before it) and the
  LayerNorm with a bias (`layerNormBias`) as functions: their lengths, every output below
  `2^22` at base `−13`, a zero input normalized to zeros (`rmsNorm_zero_input`), and the
  all-zeros branch (`s = 0`) reached by no nonzero input of length at most `2^20`
  (`normScale_pos`); a stored grid at or above the floor is not regridded
  (`rmsNormStored_eq`).
-/

public section

namespace K3Q

/-! ## §6.1 The residual stream -/

/-- `add_af1_into_p`, one element: `sat_32(p + regrid(a, base, −16))`. -/
@[expose] def addIntoP (p a base : Int) : Int := satW 32 (p + regrid a base (-16))

/-- **Exact** when the AF1 grid is at or above the P grid and the sum fits i32. -/
theorem addIntoP_exact {p a base : Int} (hb : -16 ≤ base)
    (hlo : -2 ^ 31 ≤ p + a * 2 ^ (base + 16).toNat) (hhi : p + a * 2 ^ (base + 16).toNat ≤ 2 ^ 31 - 1) :
    addIntoP p a base = p + a * 2 ^ (base + 16).toNat := by
  unfold addIntoP
  rw [regrid_of_ge (by omega), show base - -16 = base + 16 by ring]
  exact satW_eq_of_mem (by norm_num; linarith) (by norm_num; linarith)

/-- The result is always an i32. -/
theorem addIntoP_range (p a base : Int) :
    -2 ^ 31 ≤ addIntoP p a base ∧ addIntoP p a base ≤ 2 ^ 31 - 1 := by
  unfold addIntoP
  have h1 := satW_lower 32 (p + regrid a base (-16))
  have h2 := satW_upper 32 (p + regrid a base (-16))
  norm_num at h1 h2 ⊢
  exact ⟨h1, h2⟩

/-- A residual that restarts is `0 + a` by the same rule. -/
theorem addIntoP_restart (a base : Int) : addIntoP 0 a base = satW 32 (regrid a base (-16)) := by
  simp [addIntoP]

/-! ## §6.0 step 1, the embedding read -/

/-- **The embedding read** (spec §6.0 step 1, `embed_chunk`, `af1_to_p`): the token's row `(ŵ, e_row)`, read as an AF1
vector on base `e_row`, added into a zero residual on the P grid (§6.1). -/
@[expose] def embedRead (q : List Int) (eRow : Int) : List Int := q.map fun w => addIntoP 0 w eRow

theorem embedRead_length (q : List Int) (eRow : Int) : (embedRead q eRow).length = q.length := by
  simp [embedRead]

/-- **At `e_row ∈ [−16, 0]` the read is the exact left shift** `ŵ · 2^(e_row + 16)`: it never meets the counted `sat_32`. -/
theorem embedRead_exact {q : List Int} {eRow : Int} (h1 : -16 ≤ eRow) (h2 : eRow ≤ 0) (hq : ∀ w ∈ q, |w| < 2 ^ 15) :
    embedRead q eRow = q.map fun w => w * 2 ^ (eRow + 16).toNat := by
  unfold embedRead
  apply List.map_congr_left
  intro w hw
  have hw' := hq w hw
  have hp : (2 : Int) ^ (eRow + 16).toNat ≤ 2 ^ 16 := pow_le_pow_right₀ (by norm_num) (by omega)
  have hpos : (0 : Int) < 2 ^ (eRow + 16).toNat := by positivity
  have hb : |w * 2 ^ (eRow + 16).toNat| < 2 ^ 31 := by
    rw [abs_mul, abs_of_pos hpos]
    calc |w| * 2 ^ (eRow + 16).toNat ≤ |w| * 2 ^ 16 := by gcongr
      _ < 2 ^ 15 * 2 ^ 16 := by gcongr
      _ = 2 ^ 31 := by norm_num
  rw [abs_lt] at hb
  have := addIntoP_exact (p := 0) (a := w) h1 (by linarith [hb.1]) (by linarith [hb.2])
  simpa using this

/-- **Below `−16` it is one `rshr`**, which never grows a value: no saturation either. So `sat_32` is reachable only for
`e_row > 0` (K3.1's measured rows lie in `−39 … −10`). -/
theorem embedRead_coarse {q : List Int} {eRow : Int} (h : eRow < -16) (hq : ∀ w ∈ q, |w| < 2 ^ 15) :
    embedRead q eRow = q.map fun w => rshr w (-16 - eRow).toNat := by
  unfold embedRead
  apply List.map_congr_left
  intro w hw
  have hw' := hq w hw
  have hr := abs_rshr_le w (-16 - eRow).toNat
  rw [addIntoP_restart, regrid_of_lt (by omega)]
  have hb : |rshr w (-16 - eRow).toNat| < 2 ^ 31 := by linarith
  rw [abs_lt] at hb
  exact satW_eq_of_mem (by norm_num; linarith [hb.1]) (by norm_num; linarith [hb.2])

/-- **EMB**, against the machine (`Model::af1_to_p` on the same rows): the row `[16384, −32767, 5]` at
`e_row = −20` (one `rshr` by 4: `−2047.94 → −2048`, `0.31 → 0`) and at `e_row = 1` (past the domain the law covers: the
counted `sat_32` fires). -/
theorem embedRead_example :
    embedRead [16384, -32767, 5] (-20) = [1024, -2048, 0] ∧
      embedRead [16384, -32767, 5] 1 = [2147483647, -2147483648, 655360] := by
  constructor <;> decide


/-! ## §6.2 The norms -/

/-- The norm-input grid `g_in = max(g_rep, −28)`. -/
@[expose] def normInputGrid (gRep : Int) : Int := max gRep (-28)

/-- No norm computes on a grid below `−28`. -/
theorem normInputGrid_ge (gRep : Int) : -28 ≤ normInputGrid gRep := le_max_right _ _

/-- A representation grid at or above `−28` is used as it is. -/
theorem normInputGrid_eq {gRep : Int} (h : -28 ≤ gRep) : normInputGrid gRep = gRep := max_eq_left h

/-- The LayerNorm's centered vector `c_j = n · x_j − Σ x` (exact). -/
@[expose] def center (xs : List Int) : List Int := xs.map fun x => (xs.length : Int) * x - xs.sum

theorem sum_map_affine (n S : Int) : ∀ (xs : List Int),
    (xs.map fun x => n * x - S).sum = n * xs.sum - xs.length * S
  | [] => by simp
  | y :: ys => by
    simp only [List.map_cons, List.sum_cons, List.length_cons, sum_map_affine n S ys]
    push_cast
    ring

/-- **The centered vector sums to exactly 0.** -/
theorem center_sum (xs : List Int) : (center xs).sum = 0 := by
  unfold center
  rw [sum_map_affine]
  ring

/-- Every input of the L2 norm is at most its scale in magnitude:
`|x_j| ≤ isqrt(Σ x² + ε̂)`. -/
theorem l2_input_le {xs : List Int} {eps : Int} (heps : 0 ≤ eps) {x : Int} (hx : x ∈ xs) :
    |x| ≤ (isqrt ((xs.map fun y => y * y).sum + eps).toNat : Int) := by
  set v := (xs.map fun y => y * y).sum + eps with hv
  have hsq : x * x ≤ (xs.map fun y => y * y).sum := by
    have hmem : x * x ∈ xs.map fun y => y * y := List.mem_map.mpr ⟨x, hx, rfl⟩
    exact List.single_le_sum (fun y hy => by
      obtain ⟨z, _, rfl⟩ := List.mem_map.mp hy
      exact mul_self_nonneg z) _ hmem
  have hv0 : 0 ≤ v := by
    have : 0 ≤ (xs.map fun y => y * y).sum :=
      List.sum_nonneg (fun y hy => by obtain ⟨z, _, rfl⟩ := List.mem_map.mp hy; exact mul_self_nonneg z)
    omega
  obtain ⟨_, hlt⟩ := isqrt_witness v.toNat
  set s := isqrt v.toNat
  have hlt' : v < ((s : Int) + 1) * ((s : Int) + 1) := by
    have : ((v.toNat : Nat) : Int) = v := Int.toNat_of_nonneg hv0
    rw [← this]
    exact_mod_cast hlt
  have hxx : |x| * |x| < ((s : Int) + 1) * ((s : Int) + 1) := by
    rw [abs_mul_abs_self]; linarith
  have hs0 : (0 : Int) ≤ s := by positivity
  nlinarith [abs_nonneg x]

/-- **The L2 output before saturation is at most `2^15`**: `|x| ≤ s` gives
`|divRNE(x, s, 15)| ≤ 2^15`, so `sat_16` fires only at exactly `±2^15`. -/
theorem l2_out_le {x s : Int} (hs : 0 < s) (h : |x| ≤ s) : |divRNE x s 15| ≤ 2 ^ 15 := by
  obtain ⟨h1, h2⟩ := divRNE_spec x hs 15
  set q := divRNE x s 15
  rw [abs_le] at h ⊢
  constructor
  · by_contra hc
    rw [not_le] at hc
    have : q ≤ -(2 ^ 15) - 1 := by omega
    have : q * s ≤ (-(2 ^ 15) - 1) * s := Int.mul_le_mul_of_nonneg_right this hs.le
    nlinarith
  · by_contra hc
    rw [not_le] at hc
    have : (2 ^ 15) + 1 ≤ q := by omega
    have : ((2 ^ 15) + 1) * s ≤ q * s := Int.mul_le_mul_of_nonneg_right this hs.le
    nlinarith

/-! ## §6.2 The full RMSNorm and the LayerNorm with a bias -/

/-- The RMSNorm scale `s = isqrt(RNE(ss · 2^20 / D) + ε̂)` of a vector on its input grid (spec §6.2, steps 2–4). -/
@[expose] def normScale (xs : List Int) (g : Int) : Nat :=
  rmsScale (rmsScaleArg (xs.map fun x => x * x).sum xs.length g)

/-- **The RMSNorm** (spec §6.2, steps 2–5) of values `xs` on their input grid `g` with a per-tensor weight `(ws, e_w)`:
all zeros if `s = 0`, otherwise each output the KF19 store on the fixed base `2^−13` of the exact rational
`x̂_j · ŵ_j · 2^(e_w + 10 + 13) / s` (`kf19_encode_div`). -/
@[expose] def rmsNorm (xs ws : List Int) (ew g : Int) : List Int :=
  if normScale xs g = 0 then xs.map fun _ => 0
  else List.zipWith (fun x w => storeKF19Div (x * w) (normScale xs g : Int) (ew + 23)) xs ws

/-- **Step 1 before it, the norm-input rule**: values stored on grid `stored` are regridded ONCE to
`g_in = max(g_rep, −28)`, `g_rep` the AF1 exponent for the three AF1-input norms and the stored grid otherwise. -/
@[expose] def rmsNormStored (xs ws : List Int) (ew stored gRep : Int) : List Int :=
  rmsNorm (xs.map fun x => regrid x stored (normInputGrid gRep)) ws ew (normInputGrid gRep)

/-- **The LayerNorm with a bias** (spec §6.2; the DSA indexer's key norm): the centered vector `c_j = n · x̂_j − Σ x̂`
on grid `g − log2 n` (`n` a power of two), regridded to `max(g − log2 n, −28)` and normalized by the RMSNorm; the bias
`(bs, e_b)` regridded to `2^−13`, added exactly, and the sum re-encoded as KF19 on base `2^−13`. -/
@[expose] def layerNormBias (xs ws bs : List Int) (ew eb g : Int) : List Int :=
  let gc := g - (Nat.log 2 xs.length : Int)
  let y := rmsNorm ((center xs).map fun c => regrid c gc (normInputGrid gc)) ws ew (normInputGrid gc)
  List.zipWith (fun yj b => storeKF19 (yj + regrid b eb (-13)) (-13) (-13)) y bs

theorem rmsNorm_length {xs ws : List Int} (h : ws.length = xs.length) (ew g : Int) :
    (rmsNorm xs ws ew g).length = xs.length := by
  unfold rmsNorm
  split <;> simp [List.length_zipWith, h]

/-- Every RMSNorm output is below `2^22` at its base, the rail included. -/
theorem rmsNorm_abs_lt (xs ws : List Int) (ew g : Int) : ∀ y ∈ rmsNorm xs ws ew g, |y| < 2 ^ 22 := by
  unfold rmsNorm
  split
  · intro y hy; simp at hy; obtain ⟨_, _, rfl⟩ := hy; norm_num
  · intro y hy
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hy
    simp only [List.getElem_zipWith]
    exact abs_storeKF19Div_lt _ _ _

theorem rneDiv_zero_num {d : Int} (hd : 0 < d) : rneDiv 0 d = 0 := by
  unfold rneDiv; simp [hd]

/-- The KF19 quotient store of a zero numerator is zero. -/
theorem storeKF19Div_zero {d : Int} (hd : 0 < d) (k : Int) : storeKF19Div 0 d k = 0 := by
  unfold storeKF19Div encodeKF19Div
  have h0 : divCand 0 d k 0 = 0 := by
    unfold divCand
    split
    · simp [rneDiv_zero_num hd]
    · exact rneDiv_zero_num (by positivity)
  simp [encodeDivFrom, h0]

/-- **A zero input is normalized to zeros**, through either branch (`s = 0`, or `ε̂` alone making `s` positive). -/
theorem rmsNorm_zero_input {xs : List Int} (hx : ∀ x ∈ xs, x = 0) (ws : List Int) (ew g : Int) :
    ∀ y ∈ rmsNorm xs ws ew g, y = 0 := by
  unfold rmsNorm
  split
  · intro y hy; simp at hy; obtain ⟨_, _, rfl⟩ := hy; rfl
  · rename_i hs
    intro y hy
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hy
    simp only [List.getElem_zipWith]
    have hi' : i < xs.length := by simp [List.length_zipWith] at hi; omega
    rw [hx _ (List.getElem_mem hi'), zero_mul]
    exact storeKF19Div_zero (by omega) _

theorem one_le_rneDiv {n d : Int} (hd : 0 < d) (hn : d ≤ n) : 1 ≤ rneDiv n d := by
  have h := rneDiv_spec n hd
  by_contra hc
  have : rneDiv n d * d ≤ 0 := by nlinarith
  linarith [h.2.1]

/-- **The all-zeros branch is the zero vector's** (spec §6.2 step 4, "if `s = 0` the output is all zeros"): a vector
with a nonzero value and at most `2^20` values has `s ≥ 1` at every grid, so it is normalized, never zeroed. -/
theorem normScale_pos {xs : List Int} (hx : ∃ x ∈ xs, x ≠ 0) (hD : xs.length ≤ 2 ^ 20) (g : Int) :
    0 < normScale xs g := by
  obtain ⟨x, hxm, hx0⟩ := hx
  have hlen : 0 < xs.length := List.length_pos_of_mem hxm
  have hsq : 1 ≤ x * x := by
    rcases lt_or_gt_of_ne hx0 with h | h <;> nlinarith
  have hss : 1 ≤ (xs.map fun x => x * x).sum := by
    have := List.single_le_sum (l := xs.map fun x => x * x) (fun y hy => by
      obtain ⟨z, _, rfl⟩ := List.mem_map.mp hy; nlinarith) (x * x) (List.mem_map.mpr ⟨x, hxm, rfl⟩)
    linarith
  have hD' : ((xs.length : Nat) : Int) ≤ (xs.map fun x => x * x).sum * 2 ^ 20 := by
    have : ((xs.length : Nat) : Int) ≤ 2 ^ 20 := by exact_mod_cast hD
    nlinarith
  have hr := one_le_rneDiv (by exact_mod_cast hlen) hD'
  have he := epsHat_nonneg g
  unfold normScale rmsScale rmsScaleArg isqrt
  apply Nat.sqrt_pos.mpr
  omega

/-- A norm whose stored grid is its own representative grid, at or above the floor, is not regridded. -/
theorem rmsNormStored_eq {g : Int} (hg : -28 ≤ g) (xs ws : List Int) (ew : Int) :
    rmsNormStored xs ws ew g g = rmsNorm xs ws ew g := by
  unfold rmsNormStored
  rw [normInputGrid_eq hg]
  simp

theorem layerNormBias_length {xs ws bs : List Int} (hw : ws.length = xs.length) (hb : bs.length = xs.length)
    (ew eb g : Int) : (layerNormBias xs ws bs ew eb g).length = xs.length := by
  unfold layerNormBias
  simp only [List.length_zipWith]
  rw [rmsNorm_length (by simp [center, hw])]
  simp [center, hb]

/-- Every LayerNorm output is below `2^22` at its base, the rail included. -/
theorem layerNormBias_abs_lt (xs ws bs : List Int) (ew eb g : Int) :
    ∀ y ∈ layerNormBias xs ws bs ew eb g, |y| < 2 ^ 22 := by
  intro y hy
  unfold layerNormBias at hy
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hy
  simp only [List.getElem_zipWith]
  exact abs_storeKF19_lt _ _ _

/-! ## §6.2 Worked examples, against the machine

No conformance vector pins the norms (spec §13). These four values are the machine's own outputs
(`kanonic_machine::ops::rmsnorm`, `layernorm_bias`, run on the same inputs), and RMS1 was also derived
by hand from the spec's steps. A definition that moved a constant of step 3 or step 5 (the `2^20`, `ε̂`'s `10^5`, the
`e_w + 23`, the bias's grid `−13`) fails one of them. -/

/-- RMS1's scale: `ss = 25`, `v = 13107200 + ε̂(0) = 13107200 + 10`, `s = isqrt(v)`. -/
theorem normScale_example : normScale [3, 4] 0 = 3620 := by
  unfold normScale rmsScale rmsScaleArg isqrt epsHat divRNE
  have h : rneDiv ((([3, 4] : List Int).map fun x => x * x).sum * 2 ^ 20) (([3, 4] : List Int).length : Int) +
      rneDiv (1 * 2 ^ (20 - 2 * (0 : Int)).toNat) 100000 = 13107210 := by
    simp [rneDiv]
  rw [h, show (13107210 : Int).toNat = 13107210 from rfl]
  symm; rw [Nat.eq_sqrt]; norm_num

/-- **RMS1**: `x̂ = [3, 4]` on grid 0, `ŵ = [16384, 16384]` at `e_w = −14` (each weight 1): `[6952, 9269]` on base
`−13`, that is `0.8486 ≈ 3/√12.5` and `1.1315 ≈ 4/√12.5`. -/
theorem rmsNorm_example : rmsNorm [3, 4] [16384, 16384] (-14) 0 = [6952, 9269] := by
  unfold rmsNorm
  rw [normScale_example]
  simp [storeKF19Div, encodeKF19Div, encodeDivFrom, divCand, rneDiv]

theorem normScale_example_floor : normScale [-5, 12, 0, 1] (-28) = 869240264 := by
  unfold normScale rmsScale rmsScaleArg isqrt epsHat divRNE
  have h : rneDiv ((([-5, 12, 0, 1] : List Int).map fun x => x * x).sum * 2 ^ 20)
      (([-5, 12, 0, 1] : List Int).length : Int) +
      rneDiv (1 * 2 ^ (20 - 2 * (-28 : Int)).toNat) 100000 = 755578637303707714 := by
    simp [rneDiv]
  rw [h, show (755578637303707714 : Int).toNat = 755578637303707714 from rfl]
  symm; rw [Nat.eq_sqrt]; norm_num

/-- **RMS2**, at the floor grid `−28`, where `ε̂ = 755578637259143234` dominates the sum of squares. -/
theorem rmsNorm_example_floor :
    rmsNorm [-5, 12, 0, 1] [16384, -8192, 100, 32767] (-10) (-28) = [-1, -1, 0, 0] := by
  unfold rmsNorm
  rw [normScale_example_floor]
  simp [storeKF19Div, encodeKF19Div, encodeDivFrom, divCand, rneDiv]

theorem normScale_example_centered : normScale [-8, -4, 0, 12] (-5) = 7663 := by
  unfold normScale rmsScale rmsScaleArg isqrt epsHat divRNE
  have h : rneDiv ((([-8, -4, 0, 12] : List Int).map fun x => x * x).sum * 2 ^ 20)
      (([-8, -4, 0, 12] : List Int).length : Int) +
      rneDiv (1 * 2 ^ (20 - 2 * (-5 : Int)).toNat) 100000 = 58730993 := by
    simp [rneDiv]
  rw [h, show (58730993 : Int).toNat = 58730993 from rfl]
  symm; rw [Nat.eq_sqrt]; norm_num

/-- **LN1**: `x̂ = [1, 2, 3, 6]` on grid `−3`, `n = 4`: centered `[−8, −4, 0, 12]` on grid `−5`, weights 1, the bias
`[100, −200, 0, 300]` at `e_b = −20` moved to `−13` (`[1, −2, 0, 2]`). -/
theorem layerNormBias_example :
    layerNormBias [1, 2, 3, 6] [16384, 16384, 16384, 16384] [100, -200, 0, 300] (-14) (-20) (-3) =
      [-8757, -4381, 0, 13138] := by
  have hlog : Nat.log 2 ([1, 2, 3, 6] : List Int).length = 2 := by
    show Nat.log 2 (2 ^ 2) = 2
    exact Nat.log_pow (by norm_num) 2
  have hc : center ([1, 2, 3, 6] : List Int) = [-8, -4, 0, 12] := by simp [center]
  unfold layerNormBias
  simp only [hlog, hc]
  have hg : normInputGrid ((-3 : Int) - ((2 : Nat) : Int)) = -5 := by simp [normInputGrid]
  rw [hg]
  have hm : ([-8, -4, 0, 12] : List Int).map (fun c => regrid c ((-3 : Int) - ((2 : Nat) : Int)) (-5)) =
      [-8, -4, 0, 12] := by simp [regrid]
  rw [hm]
  unfold rmsNorm
  rw [normScale_example_centered]
  simp [storeKF19Div, encodeKF19Div, encodeDivFrom, divCand, rneDiv, storeKF19, encodeKF19, encodeFrom, regrid, rshr]

end K3Q

end
