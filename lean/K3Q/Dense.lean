module

public import Mathlib.Tactic
public import K3Q.AF1
public import K3Q.Forward

/-!
# The dense FFN as a composition (§6.7)

`g` = `gate_proj` on the input and `u` = `up_proj` on it, each stored as AF1 (`af1StoreRows`, AF1); the activation is
SiTU-GLU of their Q6.9 reads (`situGlu`, Forward), stored as AF1 from `2^−21`; the output is `down_proj` on that, stored
as AF1 (`Model::mlp_bf16`: layer 0 and the shared experts).

What is proved:
- `denseFfn_length`: one output per `down_proj` row; `denseFfn_abs_lt`: every output below `2^22` at its base;
- `denseFfn_zero`: a zero input gives the all-zero AF1 vector, given `L_tanh4(0) = 0`;
- `denseFfn_example`: one worked example equal to the machine's own output.
-/

public section

namespace K3Q

/-- A bf16 product's raw rows (`matmul_bf16`, §4.1): each row's exact dot on grid `e_row + b`. -/
@[expose] def matRows (rows : List (List Int × Int)) (x : List Int) (b : Int) : List (Int × Int) :=
  rows.map fun r => (dot r.1 x, r.2 + b)

/-- An AF1 vector's Q6.9 read (`af1_to_q69`, §4.2): each value regridded from its base to `2^−9`, `sat_16`. -/
@[expose] def af1ToQ69 (vals : List Int) (b : Int) : List Int := vals.map fun v => toFixedI16 v b (-9)

/-- **The dense FFN** (spec §6.7, `Model::mlp_bf16`): `g`, `u` the gate and up products stored as AF1, SiTU-GLU of
their Q6.9 reads (the tables as functions), stored as AF1 from `2^−21`, then the down product stored as AF1. -/
@[expose] def denseFfn (tanh4 sig tanh25 : Int → Int) (gate up down : List (List Int × Int)) (x : List Int) (b : Int) :
    List Int × Int :=
  let gr := matRows gate x b
  let ur := matRows up x b
  let act := List.zipWith (situGlu tanh4 sig tanh25) (af1ToQ69 (af1StoreRows gr) (af1RowsBase gr))
    (af1ToQ69 (af1StoreRows ur) (af1RowsBase ur))
  let ar := act.map fun v => (v, (-21 : Int))
  let dr := matRows down (af1StoreRows ar) (af1RowsBase ar)
  (af1StoreRows dr, af1RowsBase dr)

/-- `regrid 0 = 0` (MLA's `regrid_zero`, restated: MLA is not imported here). -/
theorem regrid_zero_val (gf gt : Int) : regrid 0 gf gt = 0 := by
  unfold regrid; split
  · simp
  · exact rshr_zero_value _

theorem denseFfn_length (tanh4 sig tanh25 : Int → Int) (gate up down : List (List Int × Int)) (x : List Int) (b : Int) :
    (denseFfn tanh4 sig tanh25 gate up down x b).1.length = down.length := by
  simp [denseFfn, af1StoreRows_length, matRows]

theorem denseFfn_abs_lt (tanh4 sig tanh25 : Int → Int) (gate up down : List (List Int × Int)) (x : List Int) (b : Int) :
    ∀ v ∈ (denseFfn tanh4 sig tanh25 gate up down x b).1, |v| < 2 ^ 22 :=
  af1StoreRows_abs_lt _

/-- **A zero input gives the all-zero AF1 vector** (base `−47`), given `L_tanh4(0) = 0`. -/
theorem denseFfn_zero (tanh4 sig tanh25 : Int → Int) (h4 : tanh4 0 = 0) (gate up down : List (List Int × Int))
    {x : List Int} (hx : ∀ v ∈ x, v = 0) (b : Int) :
    (∀ v ∈ (denseFfn tanh4 sig tanh25 gate up down x b).1, v = 0) ∧
      (denseFfn tanh4 sig tanh25 gate up down x b).2 = -47 := by
  have hrows : ∀ rows : List (List Int × Int), ∀ p ∈ matRows rows x b, p.1 = 0 := by
    intro rows p hp
    simp only [matRows, List.mem_map] at hp
    obtain ⟨r, _, rfl⟩ := hp
    exact dot_zero_right _ _ hx
  have hq : ∀ rows : List (List Int × Int), ∀ v ∈ af1ToQ69 (af1StoreRows (matRows rows x b))
      (af1RowsBase (matRows rows x b)), v = 0 := by
    intro rows v hv
    simp only [af1ToQ69, List.mem_map] at hv
    obtain ⟨w, hw, rfl⟩ := hv
    rw [(af1StoreRows_zero (hrows rows)).2 w hw]
    simp [toFixedI16, regrid_zero_val, satW]
  have hact : ∀ p ∈ (List.zipWith (situGlu tanh4 sig tanh25)
      (af1ToQ69 (af1StoreRows (matRows gate x b)) (af1RowsBase (matRows gate x b)))
      (af1ToQ69 (af1StoreRows (matRows up x b)) (af1RowsBase (matRows up x b)))).map
      (fun v => (v, (-21 : Int))), p.1 = 0 := by
    intro p hp
    simp only [List.mem_map] at hp
    obtain ⟨a, ha, rfl⟩ := hp
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp ha
    simp only [List.getElem_zipWith]
    rw [hq gate _ (List.getElem_mem _), hq up _ (List.getElem_mem _)]
    exact situGlu_zero tanh4 sig tanh25 h4
  have hdown : ∀ p ∈ matRows down (af1StoreRows ((List.zipWith (situGlu tanh4 sig tanh25)
      (af1ToQ69 (af1StoreRows (matRows gate x b)) (af1RowsBase (matRows gate x b)))
      (af1ToQ69 (af1StoreRows (matRows up x b)) (af1RowsBase (matRows up x b)))).map
      (fun v => (v, (-21 : Int))))) (af1RowsBase ((List.zipWith (situGlu tanh4 sig tanh25)
      (af1ToQ69 (af1StoreRows (matRows gate x b)) (af1RowsBase (matRows gate x b)))
      (af1ToQ69 (af1StoreRows (matRows up x b)) (af1RowsBase (matRows up x b)))).map
      (fun v => (v, (-21 : Int))))), p.1 = 0 := by
    intro p hp
    simp only [matRows, List.mem_map] at hp
    obtain ⟨r, _, rfl⟩ := hp
    exact dot_zero_right _ _ (af1StoreRows_zero hact).2
  obtain ⟨hb, hv⟩ := af1StoreRows_zero hdown
  exact ⟨hv, hb⟩

/-- **FFN1**, against the machine (`matmul_bf16`, `to_af1`, `af1_to_q69`, `situ_glu`, `af1_store_i64` with the spec's
tables): the six table values it reads are the hypotheses (`L_tanh4(250) = 1990`, `L_sig(250) = 20306`,
`L_tanh25(−125) = −250`, `L_tanh25(1250) = 2492`, and at 0), so any tables agreeing there give the machine's output. -/
theorem denseFfn_example (tanh4 sig tanh25 : Int → Int)
    (h1 : tanh4 250 = 1990) (h2 : tanh4 0 = 0) (h3 : sig 250 = 20306) (h4 : sig 0 = 16384)
    (h5 : tanh25 (-125) = -250) (h6 : tanh25 1250 = 2492) :
    denseFfn tanh4 sig tanh25 [([16384, 4096, 0], -14), ([-16384, 0, 32767], -14)]
      [([8192, 8192, 8192], -14), ([0, -16384, 16384], -14)]
      [([16384, 0], -14), ([0, 16384], -14), ([8192, -8192], -14)] [8000, -16000, 4000] (-13) =
      ([-1233984, 0, -616992], -24) := by
  have hg : af1ToQ69 (af1StoreRows (matRows [([16384, 4096, 0], -14), ([-16384, 0, 32767], -14)] [8000, -16000, 4000] (-13)))
      (af1RowsBase (matRows [([16384, 4096, 0], -14), ([-16384, 0, 32767], -14)] [8000, -16000, 4000] (-13))) = [250, 0] := by
    decide
  have hu : af1ToQ69 (af1StoreRows (matRows [([8192, 8192, 8192], -14), ([0, -16384, 16384], -14)] [8000, -16000, 4000] (-13)))
      (af1RowsBase (matRows [([8192, 8192, 8192], -14), ([0, -16384, 16384], -14)] [8000, -16000, 4000] (-13))) = [-125, 1250] := by
    decide
  unfold denseFfn
  simp only [hg, hu, List.zipWith, situGlu, situGluT, h1, h2, h3, h4, h5, h6]
  decide

end K3Q

end
