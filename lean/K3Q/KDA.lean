module

public import Mathlib.Tactic
public import K3Q.Primitives
public import K3Q.Products
public import K3Q.Norm
public import K3Q.Lut
public import K3Q.Forward
public import K3Q.Bounds

/-!
# §6.4 KDA: the full linear-attention step

The step is composed from the spec's named functions. The projections (§4.1),
the RMSNorm (§6.2) and the LUT tables are the inputs the spec's text gives them
(their own modules prove their arithmetic); this module defines the convolution
with SiLU, the decay and update gates, the recurrence over the state `S`, the
per-head output, and the shift of the convolution window, and proves the step's
laws: shapes, the int32 state, the per-head composition, the gate ranges from
the tables' ranges, and the window shift.

The chunkwise form of the recurrence is a different function (§9) and is not
formalized here.
-/

public section

namespace K3Q

/-- A `sat_16` store is in int16. -/
theorem satW16_mem (x : Int) : -2 ^ 15 ≤ satW 16 x ∧ satW 16 x ≤ 2 ^ 15 - 1 := by
  constructor
  · simpa using satW_lower 16 x
  · simpa using satW_upper 16 x

/-! ## The L2 norm (spec §6.2, the KDA query and key) -/

/-- The L2 norm of a vector on grid `2^g`, `g ≤ 0` (`l2norm_q015_exact`): the
values are moved to `g₂ = g + sh`, the squared sum is exact, `ε̂` is the L2
epsilon, `s = isqrt(ss + ε̂)`, and each output is `sat_16(divRNE(x̂, s, 15))` on
Q0.15; a zero scale gives the zero vector. -/
@[expose] def l2NormQ15 (xs : List Int) (g : Int) : List Int :=
  let amax := (xs.map Int.natAbs).foldr max 0
  let sh := l2Shift amax
  let g2 := g + sh
  let xs' := xs.map (fun x => regrid x g g2)
  let ss := sum (xs'.map (fun x => x * x))
  let s := rmsScale (ss + l2EpsHat g2)
  if s = 0 then xs.map (fun _ => 0)
  else xs'.map (fun x => satW 16 (divRNE x (s : Int) 15))

/-- The L2 norm preserves the vector's length. -/
theorem l2NormQ15_length (xs : List Int) (g : Int) :
    (l2NormQ15 xs g).length = xs.length := by
  dsimp only [l2NormQ15]
  split <;> simp

/-- Every L2 output is an int16 (Q0.15, the saturation a counted site). -/
theorem l2NormQ15_mem (xs : List Int) (g : Int) :
    ∀ y ∈ l2NormQ15 xs g, -2 ^ 15 ≤ y ∧ y ≤ 2 ^ 15 - 1 := by
  intro y hy
  dsimp only [l2NormQ15] at hy
  split at hy
  · simp only [List.mem_map] at hy
    obtain ⟨x, _, rfl⟩ := hy
    constructor <;> norm_num
  · simp only [List.mem_map] at hy
    obtain ⟨x, _, rfl⟩ := hy
    exact satW16_mem _

/-! ## The convolution with SiLU (spec §6.4 steps 2) -/

/-- The convolution's exact accumulator for channel `j` over the window and the
current projection vector: `acc_j = Σ_t taps_{j,t} · x_t[j]` on the finest aligned
grid (the alignment is a preprocessing shift; the dot is exact). -/
@[expose] def kdaConvAcc (taps : List (List Int)) (win : List (List Int)) (j : Nat) : Int :=
  dot ((taps[j]?).getD []) (win.map (fun v => (v[j]?).getD 0))

/-- `σ_j = L_sig(clamp(regrid(acc_j, g, −9)))`: the sigmoid table read after the
counted input clamp (the table's domain `[−32768, 32767]`). -/
@[expose] def kdaConvSig (sigTab : Table) (acc : Int) (g : Int) : Int :=
  lookupClamped sigTab (-32768) 32767 (regrid acc g (-9))

/-- q and k keep the EXACT product `acc_j · σ_j` on grid `g − 15`. -/
@[expose] def kdaConvQK (sigTab : Table) (taps : List (List Int)) (win : List (List Int)) (j : Nat) (g : Int) : Int :=
  kdaConvAcc taps win j * kdaConvSig sigTab (kdaConvAcc taps win j) g

/-- The convolution's output vector (q or k) on grid `g − 15`, one entry per
channel; the v path stores the same exact product as KF19 on base `2^−13`
(§2.5, a store this module takes as given, as the spec's named function). -/
@[expose] def kdaConvOut (sigTab : Table) (taps : List (List Int)) (win : List (List Int)) (c : Nat) (g : Int) : List Int :=
  (List.range c).map (fun j => kdaConvQK sigTab taps win j g)

/-- The convolution's output has one entry per channel. -/
theorem kdaConvOut_length (sigTab : Table) (taps : List (List Int)) (win : List (List Int)) (c : Nat) (g : Int) :
    (kdaConvOut sigTab taps win c g).length = c := by
  unfold kdaConvOut
  simp

/-- The window shift: the current projection vector replaces the oldest entry,
so the four entries (three previous and the current) are what the convolution
reads, and the window keeps its three-vector length. -/
@[expose] def kdaWindowShift (win : List (List Int)) (cur : List Int) : List (List Int) :=
  (win ++ [cur]).drop 1

/-- The shift preserves a three-vector window. -/
theorem kdaWindowShift_length {win : List (List Int)} (h : win.length = 3) (cur : List Int) :
    (kdaWindowShift win cur).length = 3 := by
  unfold kdaWindowShift
  rw [List.length_drop, List.length_append, h]
  simp

/-- The shifted window is the last three of the four convolution entries (the
oldest is dropped). -/
theorem kdaWindowShift_eq_drop (win : List (List Int)) (cur : List Int) :
    kdaWindowShift win cur = (win ++ [cur]).drop 1 := rfl

/-! ## The decay and update gates (spec §6.4 steps 3 and 4) -/

/-- The bounded decay gate's value is in Q0.16's range when the `expg` table is. -/
theorem kdaAlphaBounded_mem (sigTab expgTab : Int → Int) (z9 E : Int)
    (hexp : ∀ g, 0 ≤ expgTab g ∧ expgTab g ≤ 65535) :
    0 ≤ kdaAlphaBounded sigTab expgTab z9 E ∧ kdaAlphaBounded sigTab expgTab z9 E ≤ 65535 :=
  hexp _

/-- The softplus decay gate's value is in Q0.16's range when the `exp` table is. -/
theorem kdaAlphaSoftplus_mem (spTab expTab : Int → Int) (z9 E : Int)
    (hexp : ∀ g, 0 ≤ expTab g ∧ expTab g ≤ 65535) :
    0 ≤ kdaAlphaSoftplus spTab expTab z9 E ∧ kdaAlphaSoftplus spTab expTab z9 E ≤ 65535 :=
  hexp _

/-- The update gate is in Q1.15's range when the sigmoid table is. -/
theorem kdaBeta_mem (sigTab : Int → Int) (x : Int)
    (hsig : ∀ y, 0 ≤ sigTab y ∧ sigTab y ≤ 32767) :
    0 ≤ sigTab (clamp x (-32768) 32767) ∧ sigTab (clamp x (-32768) 32767) ≤ 32767 :=
  hsig _

/-! ## The recurrence (spec §6.4 step 6) -/

/-- Column `j` of the state: the key-dimension entries `S_ij` for `i` ascending. -/
@[expose] def kdaCol (S : List (List Int)) (j : Nat) : List Int :=
  S.map (fun row => (row[j]?).getD 0)

/-- The number of value dimensions: the first row's length. -/
@[expose] def kdaDv (S : List (List Int)) : Nat := (S.head?.map List.length).getD 0

/-- One head's recurrence, in the spec's order: decay every entry, row `i` (key
dimension `i`) by its own `α_i` (spec §6.4 step 6.1: `S_ij ← mulh(S_ij, α_i, 16)`);
`sk_j` from the decayed state; `δ_j`; the `sat_32` update; the output from the
UPDATED state. `α` is the head's per-key-dimension decay, `β` its update gate. -/
@[expose] def kdaRecur (S : List (List Int)) (q k v : List Int) (α : List Int) (β : Int) : List (List Int) × List Int :=
  let Sd := S.mapIdx (fun i row => row.map (fun s => kdaDecayEntry s ((α[i]?).getD 0)))
  let dv := kdaDv S
  let δs := (List.range dv).map (fun j => kdaDelta β ((v[j]?).getD 0) (kdaSk (kdaCol Sd j) k))
  let S' := Sd.mapIdx (fun i row =>
    row.mapIdx (fun j s => kdaUpdateEntry s ((k[i]?).getD 0) ((δs[j]?).getD 0)))
  let o := (List.range dv).map (fun j => kdaOut (kdaCol S' j) q)
  (S', o)

/-- The recurrence preserves the state's row count. -/
theorem kdaRecur_state_length (S : List (List Int)) (q k v : List Int) (α : List Int) (β : Int) :
    (kdaRecur S q k v α β).1.length = S.length := by
  unfold kdaRecur
  simp

/-- Every state entry after the recurrence is in int32 (the update is the
spec's `sat_32`, a counted FORBIDDEN site). -/
theorem kdaRecur_entries_mem (S : List (List Int)) (q k v : List Int) (α : List Int) (β : Int) :
    ∀ row ∈ (kdaRecur S q k v α β).1, ∀ x ∈ row, -2 ^ 31 ≤ x ∧ x ≤ 2 ^ 31 - 1 := by
  intro row hrow x hx
  unfold kdaRecur at hrow
  simp only [List.mem_mapIdx] at hrow
  obtain ⟨_i, hi, rfl⟩ := hrow
  simp only [List.mem_mapIdx] at hx
  obtain ⟨j, hj, rfl⟩ := hx
  exact satW32_mem _

/-- The recurrence's output has one entry per value dimension. -/
theorem kdaRecur_out_length (S : List (List Int)) (q k v : List Int) (α : List Int) (β : Int) :
    (kdaRecur S q k v α β).2.length = kdaDv S := by
  unfold kdaRecur
  simp [kdaDv]

/-- A zero query gives a zero output (the op-level form; the recurrence's
output is this function of the updated state). -/
theorem kdaOut_zero_query (scol : List Int) :
    kdaOut scol (List.replicate scol.length 0) = 0 := by
  unfold kdaOut
  rw [dot_replicate]
  simp
  exact rshr_zero_value 7

/-- One head's inputs to the recurrence: its own `q̂`, `k̂`, `v` slices, its
per-key-dimension decay `α` and its update gate `β` (spec §6.4 steps 3–5: every
one of them is per head). -/
structure KdaHeadIn where
  q : List Int
  k : List Int
  v : List Int
  α : List Int
  β : Int

/-- The per-head composition: each head steps its own state with its OWN inputs
(`KdaHeadIn`), and never touches another head's state. -/
@[expose] def kdaHeads (heads : List (List (List Int))) (ins : List KdaHeadIn) : List (List (List Int)) :=
  (heads.zip ins).map (fun (S, i) => (kdaRecur S i.q i.k i.v i.α i.β).1)

/-- The per-head composition has one state per head given one input each. -/
theorem kdaHeads_length (heads : List (List (List Int))) (ins : List KdaHeadIn) :
    (kdaHeads heads ins).length = min heads.length ins.length := by
  unfold kdaHeads
  simp

end K3Q

end
