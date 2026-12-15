module

public import Mathlib.Tactic
public import K3Q.Primitives
public import K3Q.Products
public import K3Q.KF19
public import K3Q.Encoder
public import K3Q.Lut
public import K3Q.Attn
public import K3Q.Forward
public import K3Q.Decision

/-!
# MLA with the DSA indexer (§6.5)

The latent-attention step, as the spec writes it: the indexer's op-input format
(`in16`), the score of one cached position, the selection (the `index_topk`
highest scores, ties to the LOWER position, ascending), the cache's committed
part against its derived rows, the logits' aggregation, and the Q1.15 gate.

What is proved here is what holds for the arithmetic alone: the mantissa read
fits 16 bits with no clamp; the score is nonnegative in its weights and inside
an i64 at K3.1's shape under SUFFICIENT input bounds; the selection
is the top `k` by (score descending, position ascending), it has at most `k`
positions, it is every position when the cache is no longer than `k`, a tie goes
to the lower position, and no unselected position outranks a selected one; the
derived `k_pass`/`v` rows are a function of the committed `c_kv` and the weights
alone; equal logits weight the selected positions equally; and a KF19 scaled by
`Q1.15` is the single `mulh` whenever it fits the base grid, and zero when the
gate is zero.

Not proved here: the weights (the projections and the norms are §4.1–§4.3 and
§6.2), the tables' values (the trust base), and the game's soundness (§8.7, not
formalized).
-/

public section

namespace K3Q

/-! ## Two arithmetic laws this file rests on -/

/-- The exact dot's magnitude with two different element bounds. -/
theorem dot_bound_pair : ∀ {a b : List Int} {A B : Int}, a.length = b.length →
    (∀ x ∈ a, |x| ≤ A) → (∀ x ∈ b, |x| ≤ B) →
    |dot a b| ≤ (a.length : Int) * (A * B)
  | [], [], _, _, _, _, _ => by simp [dot]
  | [], _ :: _, _, _, hlen, _, _ => by simp at hlen
  | _ :: _, [], _, _, hlen, _, _ => by simp at hlen
  | x :: xs, y :: ys, A, B, hlen, ha, hb => by
      have hlen' : xs.length = ys.length := by simpa using hlen
      have ha' : ∀ z ∈ xs, |z| ≤ A := by intro z hz; exact ha z (by simp [hz])
      have hb' : ∀ z ∈ ys, |z| ≤ B := by intro z hz; exact hb z (by simp [hz])
      have ih := dot_bound_pair hlen' ha' hb'
      have hA : 0 ≤ A := le_trans (abs_nonneg x) (ha x (by simp))
      have hxy : |x * y| ≤ A * B := by
        rw [abs_mul]
        exact mul_le_mul (ha x (by simp)) (hb y (by simp)) (abs_nonneg y) hA
      show |x * y + dot xs ys| ≤ ((xs.length + 1 : Nat) : Int) * (A * B)
      push_cast
      calc |x * y + dot xs ys| ≤ |x * y| + |dot xs ys| := abs_add_le _ _
        _ ≤ A * B + (xs.length : Int) * (A * B) := by linarith
        _ = ((xs.length : Int) + 1) * (A * B) := by ring

/-- A dot of two nonnegative vectors is nonnegative. -/
theorem dot_nonneg : ∀ {a b : List Int}, (∀ x ∈ a, 0 ≤ x) → (∀ x ∈ b, 0 ≤ x) →
    0 ≤ dot a b
  | [], _, _, _ => by simp [dot]
  | _ :: _, [], _, _ => by simp [dot]
  | x :: xs, y :: ys, ha, hb => by
      simp only [dot]
      have hxy : 0 ≤ x * y := mul_nonneg (ha x (by simp)) (hb y (by simp))
      have hrec := dot_nonneg (a := xs) (b := ys)
        (fun z hz => ha z (by simp [hz])) (fun z hz => hb z (by simp [hz]))
      linarith

/-- A dot whose right vector is all zeros is zero. -/
theorem dot_replicate_zero_left (m : Nat) (v : List Int) :
    dot (List.replicate m 0) v = 0 := by
  induction m generalizing v with
  | zero => simp [dot]
  | succ m ih =>
      cases v with
      | nil => simp [dot]
      | cons x xs => rw [List.replicate_succ, dot, zero_mul, zero_add]; exact ih xs

/-- A grid move of the zero vector is zero (both branches). -/
theorem regrid_zero (gf gt : Int) : regrid (0 : Int) gf gt = 0 := by
  unfold regrid
  by_cases h : gf ≥ gt
  · rw [ite_eq_left h]; simp
  · rw [ite_eq_right h]; exact rshr_zero_value _

/-- The exact sum of a constant list is `n·c`. -/
theorem sum_replicate (n : Nat) (c : Int) : sum (List.replicate n c) = (n : Int) * c := by
  induction n with
  | zero => simp
  | succ n ih => rw [List.replicate_succ, sum_cons, ih]; push_cast; ring

/-! ## The indexer's op input (step 5) -/

/-- `in16(v) = rshr(v, 7)`: a stored AF1 value (wide, at the base `e − 7`) read as
its 16-bit mantissa at the AF1 exponent `e`. -/
@[expose] def dsaIn16 (v : Int) : Int := rshr v 7

theorem dsaIn16_zero : dsaIn16 0 = 0 := rshr_zero_value 7

/-- `in16` needs no clamp: a stored value of magnitude at most `32767·2^7` (the
mantissa rail included) reads as a magnitude at most `32767`. -/
theorem dsaIn16_bound {v : Int} (h : |v| ≤ 32767 * 2 ^ 7) : |dsaIn16 v| ≤ 32767 := by
  have h128 : (2 : Int) ^ 7 = 128 := by norm_num
  have hlim : (32767 : Int) * 128 = 4194176 := by norm_num
  rw [h128, hlim] at h
  obtain ⟨hlo, hhi⟩ := abs_le.mp h
  obtain ⟨hs1, hs2, _⟩ := rneDiv_spec v (by norm_num : (0 : Int) < 128)
  rw [abs_le]
  unfold dsaIn16 rshr
  rw [h128]
  constructor <;> omega

/-- The rail reads as the mantissa rail: `in16(32767·2^7) = 32767`. -/
theorem dsaIn16_rail : dsaIn16 (32767 * 2 ^ 7) = 32767 := by
  unfold dsaIn16 rshr rneDiv
  norm_num

/-! ## The score (step 5) -/

/-- One index head's term: `in16(w_h) · max(0, Σ_j in16(q_{h,j}) · idx_k_i[j])`. -/
@[expose] def dsaHeadScore (w : Int) (q k : List Int) : Int :=
  dsaIn16 w * max 0 (dot (q.map dsaIn16) k)

/-- The score of one cached position: the sum over the index heads. The engines'
factor `(head_dim · heads)^(−1/2)` is positive and common to every position, so
it cannot move the selection, and it is omitted. -/
@[expose] def dsaScore (w : List Int) (q : List (List Int)) (k : List Int) : Int :=
  dot (w.map dsaIn16) (q.map (fun row => max 0 (dot (row.map dsaIn16) k)))

/-- A head whose dot is not positive contributes nothing (`max(0, ·)`). -/
theorem dsaHeadScore_of_nonpos (w : Int) (q k : List Int)
    (h : dot (q.map dsaIn16) k ≤ 0) : dsaHeadScore w q k = 0 := by
  unfold dsaHeadScore
  rw [max_eq_left h, mul_zero]

/-- A zero weight scores zero. -/
theorem dsaHeadScore_zero_w (q k : List Int) : dsaHeadScore 0 q k = 0 := by
  unfold dsaHeadScore
  rw [dsaIn16_zero, zero_mul]

theorem dsaScore_nil : dsaScore [] [] [] = 0 := by
  simp [dsaScore, dot]

/-- A zero weight vector scores zero whatever the query. -/
theorem dsaScore_zero_w (m : Nat) (row k : List Int) :
    dsaScore (List.replicate m 0) (List.replicate m row) k = 0 := by
  unfold dsaScore
  rw [List.map_replicate, List.map_replicate, dsaIn16_zero]
  exact dot_replicate_zero_left m _

/-- Nonnegative weights give a nonnegative score. -/
theorem dsaScore_nonneg {w : List Int} {q : List (List Int)} {k : List Int}
    (_hlen : w.length = q.length) (hw : ∀ x ∈ w, 0 ≤ dsaIn16 x) :
    0 ≤ dsaScore w q k := by
  unfold dsaScore
  apply dot_nonneg
  · intro x hx
    obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hx
    exact hw y hy
  · intro x hx
    obtain ⟨row, _, rfl⟩ := List.mem_map.mp hx
    exact le_max_left _ _

/-- The score's magnitude from SUFFICIENT input bounds: `|in16| ≤ 32767` for the
query and the weights, `|idx_k| < 2^21`, and `q` holding one row of `|idx_k|`
values per head (the shape hypotheses are what exclude the truncation the
`dot` would otherwise do on unequal lists). The bounds are SUFFICIENT for the
i64 result and are the machine's DOMAIN: the
checked Rust scorer refuses (`None`) a stored key outside `|idx_k| · heads · d ·
2^30 < 2^63`, and the state and pre-state parsers refuse it as a typed VOID
before a score is computed. (A scorer without the domain would compute any input
that fits i64 — a zero query times a key of `2^21` gives 0 — which is why this
module states the bound as a hypothesis rather than deriving it.) -/
theorem dsaScore_bound {w : List Int} {q : List (List Int)} {k : List Int}
    (hlen : w.length = q.length)
    (hrows : ∀ row ∈ q, row.length = k.length)
    (hq : ∀ row ∈ q, ∀ x ∈ row, |dsaIn16 x| ≤ 32767)
    (hw : ∀ x ∈ w, |dsaIn16 x| ≤ 32767)
    (hk : ∀ x ∈ k, |x| < 2 ^ 21) :
    |dsaScore w q k| ≤
      (w.length : Int) * (32767 * ((k.length : Int) * (32767 * 2 ^ 21))) := by
  unfold dsaScore
  have hlen' : (w.map dsaIn16).length =
      (q.map (fun row => max 0 (dot (row.map dsaIn16) k))).length := by
    simp [hlen]
  have ha : ∀ x ∈ w.map dsaIn16, |x| ≤ 32767 := by
    intro x hx
    obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hx
    exact hw y hy
  have hb : ∀ x ∈ q.map (fun row => max 0 (dot (row.map dsaIn16) k)),
      |x| ≤ (k.length : Int) * (32767 * 2 ^ 21) := by
    intro x hx
    obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hx
    have hr := hrows row hrow
    have hrowq : ∀ y ∈ row.map dsaIn16, |y| ≤ 32767 := by
      intro y hy
      obtain ⟨z, hz, rfl⟩ := List.mem_map.mp hy
      exact hq row hrow z hz
    have hk' : ∀ y ∈ k, |y| ≤ 2 ^ 21 := fun y hy => le_of_lt (hk y hy)
    have hbnd := dot_bound_pair (a := row.map dsaIn16) (b := k) (A := 32767) (B := 2 ^ 21)
      (by simp [hr]) hrowq hk'
    have hmax0 : 0 ≤ max 0 (dot (row.map dsaIn16) k) := le_max_left _ _
    have hmax : max 0 (dot (row.map dsaIn16) k) ≤ |dot (row.map dsaIn16) k| :=
      max_le (abs_nonneg _) (le_abs_self _)
    rw [abs_of_nonneg hmax0]
    calc max 0 (dot (row.map dsaIn16) k) ≤ |dot (row.map dsaIn16) k| := hmax
      _ ≤ ((row.map dsaIn16).length : Int) * (32767 * 2 ^ 21) := hbnd
      _ = (k.length : Int) * (32767 * 2 ^ 21) := by simp [hr]
  simpa [List.length_map] using dot_bound_pair hlen' ha hb

/-- At K3.1's shape — `32` index heads of `128` index dims, so `heads · d ≤ 2^12`
— and with `idx_k` under `2^21`, the score is inside an i64: the bounds are
SUFFICIENT conditions, and the machine's fallible scorer (`dsa_score_checked`,
`i128` then a checked conversion) refuses only an overflow or a shape mismatch,
not an input that violates a bound. -/
theorem dsaScore_fits_i64 {w : List Int} {q : List (List Int)} {k : List Int}
    (hlen : w.length = q.length)
    (hrows : ∀ row ∈ q, row.length = k.length)
    (hq : ∀ row ∈ q, ∀ x ∈ row, |dsaIn16 x| ≤ 32767)
    (hw : ∀ x ∈ w, |dsaIn16 x| ≤ 32767)
    (hk : ∀ x ∈ k, |x| < 2 ^ 21)
    (hshape : w.length * k.length ≤ 2 ^ 12) :
    |dsaScore w q k| < 2 ^ 63 := by
  have h := dsaScore_bound hlen hrows hq hw hk
  have hHd : (w.length : Int) * (k.length : Int) ≤ 4096 := by
    have : ((w.length * k.length : Nat) : Int) ≤ ((2 ^ 12 : Nat) : Int) := by
      exact_mod_cast hshape
    simpa using this
  have hmid : (32767 : Int) * 32767 * 2 ^ 21 < 2 ^ 51 := by norm_num
  have hkey : (w.length : Int) * (32767 * ((k.length : Int) * (32767 * 2 ^ 21)))
      < 4096 * 2 ^ 51 := by
    have hEq : (w.length : Int) * (32767 * ((k.length : Int) * (32767 * 2 ^ 21)))
        = ((w.length : Int) * (k.length : Int)) * ((32767 : Int) * 32767 * 2 ^ 21) := by
      ring
    rw [hEq]
    calc ((w.length : Int) * (k.length : Int)) * ((32767 : Int) * 32767 * 2 ^ 21)
        ≤ 4096 * ((32767 : Int) * 32767 * 2 ^ 21) :=
          mul_le_mul_of_nonneg_right hHd (by positivity)
      _ < 4096 * 2 ^ 51 := by
          exact mul_lt_mul_of_pos_left hmid (by norm_num)
  have h4096 : (4096 : Int) * 2 ^ 51 = 2 ^ 63 := by norm_num
  rw [h4096] at hkey
  exact lt_of_le_of_lt h hkey

/-- The score's magnitude for ANY key bound `K` (spec §11's general statement): `|q̂|, |ŵ| ≤ 32767` and `|k̂| ≤ K` give
`|score| ≤ H · 32767 · d · 32767 · K`. (`dsaScore_bound` is its K3.1 instance, `K = 2^21`.) -/
theorem dsaScore_bound_of_key {w : List Int} {q : List (List Int)} {k : List Int} {K : Int}
    (hlen : w.length = q.length)
    (hrows : ∀ row ∈ q, row.length = k.length)
    (hq : ∀ row ∈ q, ∀ x ∈ row, |dsaIn16 x| ≤ 32767)
    (hw : ∀ x ∈ w, |dsaIn16 x| ≤ 32767)
    (hk : ∀ x ∈ k, |x| ≤ K) :
    |dsaScore w q k| ≤ (w.length : Int) * (32767 * ((k.length : Int) * (32767 * K))) := by
  unfold dsaScore
  have hlen' : (w.map dsaIn16).length =
      (q.map (fun row => max 0 (dot (row.map dsaIn16) k))).length := by
    simp [hlen]
  have ha : ∀ x ∈ w.map dsaIn16, |x| ≤ 32767 := by
    intro x hx
    obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hx
    exact hw y hy
  have hb : ∀ x ∈ q.map (fun row => max 0 (dot (row.map dsaIn16) k)),
      |x| ≤ (k.length : Int) * (32767 * K) := by
    intro x hx
    obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hx
    have hr := hrows row hrow
    have hrowq : ∀ y ∈ row.map dsaIn16, |y| ≤ 32767 := by
      intro y hy
      obtain ⟨z, hz, rfl⟩ := List.mem_map.mp hy
      exact hq row hrow z hz
    have hbnd := dot_bound_pair (a := row.map dsaIn16) (b := k) (A := 32767) (B := K)
      (by simp [hr]) hrowq hk
    have hmax0 : 0 ≤ max 0 (dot (row.map dsaIn16) k) := le_max_left _ _
    have hmax : max 0 (dot (row.map dsaIn16) k) ≤ |dot (row.map dsaIn16) k| :=
      max_le (abs_nonneg _) (le_abs_self _)
    rw [abs_of_nonneg hmax0]
    calc max 0 (dot (row.map dsaIn16) k) ≤ |dot (row.map dsaIn16) k| := hmax
      _ ≤ ((row.map dsaIn16).length : Int) * (32767 * K) := hbnd
      _ = (k.length : Int) * (32767 * K) := by simp [hr]
  simpa [List.length_map] using dot_bound_pair hlen' ha hb

/-- **The DSA score fits an i64 on its whole domain** (spec §11): a stored key with `|k̂| ≤ K` and
`K · H · d · 2^30 < 2^63` (the machine's domain; outside it the state is a typed VOID) gives `|score| < 2^63`, at any
shape. `32767² < 2^30` is what the domain's `2^30` pays for. -/
theorem dsaScore_fits_domain {w : List Int} {q : List (List Int)} {k : List Int} {K : Int}
    (hlen : w.length = q.length)
    (hrows : ∀ row ∈ q, row.length = k.length)
    (hq : ∀ row ∈ q, ∀ x ∈ row, |dsaIn16 x| ≤ 32767)
    (hw : ∀ x ∈ w, |dsaIn16 x| ≤ 32767)
    (hk : ∀ x ∈ k, |x| ≤ K)
    (hdom : K * ((w.length : Int) * (k.length : Int)) * 2 ^ 30 < 2 ^ 63) :
    |dsaScore w q k| < 2 ^ 63 := by
  have h := dsaScore_bound_of_key hlen hrows hq hw hk
  have hEq : (w.length : Int) * (32767 * ((k.length : Int) * (32767 * K)))
      = (K * ((w.length : Int) * (k.length : Int))) * ((32767 : Int) * 32767) := by ring
  have hc : ((32767 : Int) * 32767) ≤ 2 ^ 30 := by norm_num
  have hn : 0 ≤ K * ((w.length : Int) * (k.length : Int)) := by
    rcases k with _ | ⟨x, xs⟩
    · simp
    · have hK : 0 ≤ K := le_trans (abs_nonneg x) (hk x (by simp))
      positivity
  calc |dsaScore w q k| ≤ (K * ((w.length : Int) * (k.length : Int))) * ((32767 : Int) * 32767) := by
        rw [← hEq]; exact h
    _ ≤ (K * ((w.length : Int) * (k.length : Int))) * 2 ^ 30 := mul_le_mul_of_nonneg_left hc hn
    _ < 2 ^ 63 := hdom

/-! ## The selection (step 5) -/

/-- Position `z` outranks position `i`: a higher score, and on a tie the LOWER
position. This is the (score descending, position ascending) order. -/
@[expose] def outranks (f : Nat → Int) (z i : Nat) : Prop :=
  f z > f i ∨ (f z = f i ∧ z < i)

theorem outranks_irrefl (f : Nat → Int) (i : Nat) : ¬ outranks f i i := by
  intro h
  rcases h with h | ⟨_, h⟩ <;> omega

theorem outranks_trans {f : Nat → Int} {x y z : Nat}
    (hxy : outranks f x y) (hyz : outranks f y z) : outranks f x z := by
  rcases hxy with h1 | ⟨h1, h2⟩ <;> rcases hyz with h3 | ⟨h3, h4⟩
  · exact Or.inl (by omega)
  · exact Or.inl (by omega)
  · exact Or.inl (by omega)
  · exact Or.inr ⟨by omega, by omega⟩

theorem outranks_total {f : Nat → Int} {x y : Nat} (h : x ≠ y) :
    outranks f x y ∨ outranks f y x := by
  rcases lt_or_gt_of_ne h with hlt | hlt
  · rcases lt_trichotomy (f x) (f y) with h1 | h1 | h1
    · exact Or.inr (Or.inl h1)
    · exact Or.inl (Or.inr ⟨h1, hlt⟩)
    · exact Or.inl (Or.inl h1)
  · rcases lt_trichotomy (f x) (f y) with h1 | h1 | h1
    · exact Or.inr (Or.inl h1)
    · exact Or.inr (Or.inr ⟨h1.symm, hlt⟩)
    · exact Or.inl (Or.inl h1)

/-- The order is decidable (the filters below need it). -/
instance decidablePredOutranks (f : Nat → Int) (i : Nat) :
    DecidablePred (fun z => outranks f z i) :=
  fun z => by unfold outranks; infer_instance

/-- The rank of position `i` among `n` cached positions: how many of them outrank
it. `0` is the best. -/
@[expose] def dsaRank (f : Nat → Int) (n i : Nat) : Nat :=
  ((Finset.range n).filter (fun z => outranks f z i)).card

/-- A cached position's rank is below the cache's length: it does not outrank
itself. -/
theorem dsaRank_lt {f : Nat → Int} {n i : Nat} (hi : i < n) : dsaRank f n i < n := by
  unfold dsaRank
  have hsub : (Finset.range n).filter (fun z => outranks f z i) ⊆ (Finset.range n).erase i := by
    intro z hz
    rw [Finset.mem_filter] at hz
    rw [Finset.mem_erase]
    exact ⟨fun hzi => outranks_irrefl f i (hzi ▸ hz.2), hz.1⟩
  have hcard := Finset.card_le_card hsub
  rw [Finset.card_erase_of_mem (Finset.mem_range.mpr hi), Finset.card_range] at hcard
  omega

/-- An outranking position has the strictly smaller rank: the rank is the index in
the (score descending, position ascending) order. -/
theorem dsaRank_strict {f : Nat → Int} {n x y : Nat}
    (hxy : outranks f x y) (hx : x < n) (_hy : y < n) :
    dsaRank f n x + 1 ≤ dsaRank f n y := by
  unfold dsaRank
  have hxmem : x ∈ (Finset.range n).filter (fun z => outranks f z y) := by
    rw [Finset.mem_filter]
    exact ⟨Finset.mem_range.mpr hx, hxy⟩
  have hsub : (Finset.range n).filter (fun z => outranks f z x) ⊆
      ((Finset.range n).filter (fun z => outranks f z y)).erase x := by
    intro z hz
    rw [Finset.mem_filter] at hz
    rw [Finset.mem_erase, Finset.mem_filter]
    exact ⟨fun hzx => outranks_irrefl f x (hzx ▸ hz.2), hz.1, outranks_trans hz.2 hxy⟩
  have hcard := Finset.card_le_card hsub
  rw [Finset.card_erase_of_mem hxmem] at hcard
  have hpos : 0 < ((Finset.range n).filter (fun z => outranks f z y)).card :=
    Finset.card_pos.mpr ⟨x, hxmem⟩
  omega

/-- Two distinct cached positions have distinct ranks, so there is no tie between
positions: a tie is broken by the lower position. -/
theorem dsaRank_ne {f : Nat → Int} {n x y : Nat}
    (hx : x < n) (hy : y < n) (hne : x ≠ y) : dsaRank f n x ≠ dsaRank f n y := by
  rcases outranks_total (f := f) hne with h | h
  · have := dsaRank_strict h hx hy
    omega
  · have := dsaRank_strict h hy hx
    omega

/-- The selection: every cached position whose rank is below `index_topk` — the
`index_topk` highest scores, a tie going to the LOWER position. -/
@[expose] def dsaSel (f : Nat → Int) (n k : Nat) : Finset Nat :=
  (Finset.range n).filter (fun i => dsaRank f n i < k)

theorem dsaSel_mem_iff {f : Nat → Int} {n k i : Nat} :
    i ∈ dsaSel f n k ↔ i < n ∧ dsaRank f n i < k := by
  unfold dsaSel
  rw [Finset.mem_filter, Finset.mem_range]

/-- The selection has at most `index_topk` positions. -/
theorem dsaSel_card_le (f : Nat → Int) (n k : Nat) : (dsaSel f n k).card ≤ k := by
  unfold dsaSel
  have hinj : ∀ x ∈ (Finset.range n).filter (fun i => dsaRank f n i < k),
      ∀ y ∈ (Finset.range n).filter (fun i => dsaRank f n i < k),
      dsaRank f n x = dsaRank f n y → x = y := by
    intro x hx y hy hxy
    by_contra hne
    rw [Finset.mem_filter, Finset.mem_range] at hx hy
    exact dsaRank_ne hx.1 hy.1 hne hxy
  have hsub : ((Finset.range n).filter (fun i => dsaRank f n i < k)).image (dsaRank f n) ⊆
      Finset.range k := by
    intro y hy
    obtain ⟨x, hx, rfl⟩ := Finset.mem_image.mp hy
    exact Finset.mem_range.mpr (Finset.mem_filter.mp hx).2
  calc ((Finset.range n).filter (fun i => dsaRank f n i < k)).card
      = (((Finset.range n).filter (fun i => dsaRank f n i < k)).image (dsaRank f n)).card := by
        rw [Finset.card_image_of_injOn hinj]
    _ ≤ k := by simpa using Finset.card_le_card hsub

/-- The law pins the SET, not just its size: on scores `[3, 2, 1]` with
`k = 2` the selection is `{0, 1}` (a counterexample to the weaker
"at most `k`, tie-closed, no inversion" trio, which `{0}` also satisfies), and
on a tie `[3, 3, 1]` with `k = 1` it is `{0}` — the LOWER position. -/
example : dsaSel (fun i => if i = 0 then (3 : Int) else if i = 1 then 2 else 1) 3 2
    = ({0, 1} : Finset Nat) := by decide

example : dsaSel (fun i => if i = 0 then (3 : Int) else if i = 1 then 3 else 1) 3 1
    = ({0} : Finset Nat) := by decide

/-- A cache no longer than `index_topk` is selected whole: every position, which
is also the non-DSA layer's attention set. -/
theorem dsaSel_all (f : Nat → Int) {n k : Nat} (h : n ≤ k) :
    dsaSel f n k = Finset.range n := by
  unfold dsaSel
  rw [Finset.filter_true_of_mem]
  intro i hi
  have := dsaRank_lt (f := f) (Finset.mem_range.mp hi)
  omega

/-- The selection takes exactly `min n k` positions: the ranks are distinct and
all below `n` (`dsaRank_ne`, `dsaRank_lt`), so they are a permutation of
`0 … n−1`, and filtering on `rank < k` keeps exactly the `k` best — the
machine's "take the first `k` of the (score desc, position asc) order". -/
theorem dsaSel_card_eq (f : Nat → Int) (n k : Nat) :
    (dsaSel f n k).card = min n k := by
  have hle : (dsaSel f n k).card ≤ k := dsaSel_card_le f n k
  have hsub : dsaSel f n k ⊆ Finset.range n := by
    intro i hi
    exact Finset.mem_range.mpr (dsaSel_mem_iff.mp hi).1
  have hlen : (dsaSel f n k).card ≤ n := by
    have h := Finset.card_le_card hsub
    rwa [Finset.card_range] at h
  rcases Nat.lt_or_ge n k with hnk | hkn
  · rw [dsaSel_all f (le_of_lt hnk), Finset.card_range, Nat.min_eq_left (le_of_lt hnk)]
  · have hinj : ∀ x ∈ Finset.range n, ∀ y ∈ Finset.range n,
        dsaRank f n x = dsaRank f n y → x = y := by
      intro x hx y hy hxy
      by_contra hne
      exact dsaRank_ne (Finset.mem_range.mp hx) (Finset.mem_range.mp hy) hne hxy
    have hRcard : ((Finset.range n).image (dsaRank f n)).card = n := by
      rw [Finset.card_image_of_injOn hinj, Finset.card_range]
    have hR : ((Finset.range n).image (dsaRank f n)) = Finset.range n := by
      apply Finset.eq_of_subset_of_card_le
      · intro j hj
        obtain ⟨i, hi, hri⟩ := Finset.mem_image.mp hj
        rw [← hri]
        exact Finset.mem_range.mpr (dsaRank_lt (Finset.mem_range.mp hi))
      · rw [hRcard, Finset.card_range]
    have himg : Finset.range k ⊆ (dsaSel f n k).image (dsaRank f n) := by
      intro j hj
      have hjk : j < k := Finset.mem_range.mp hj
      have hjR : j ∈ (Finset.range n).image (dsaRank f n) := by
        rw [hR]
        exact Finset.mem_range.mpr (by omega)
      obtain ⟨i, hi, hri⟩ := Finset.mem_image.mp hjR
      rw [Finset.mem_image]
      refine ⟨i, ?_, hri⟩
      rw [dsaSel_mem_iff]
      exact ⟨Finset.mem_range.mp hi, by rw [hri]; exact hjk⟩
    have hcardImg : ((dsaSel f n k).image (dsaRank f n)).card = (dsaSel f n k).card := by
      rw [Finset.card_image_of_injOn]
      intro x hx y hy hxy
      by_contra hne
      exact dsaRank_ne (dsaSel_mem_iff.mp hx).1 (dsaSel_mem_iff.mp hy).1 hne hxy
    have hge : k ≤ (dsaSel f n k).card := by
      calc k = (Finset.range k).card := by rw [Finset.card_range]
        _ ≤ ((dsaSel f n k).image (dsaRank f n)).card := Finset.card_le_card himg
        _ = (dsaSel f n k).card := hcardImg
    rw [Nat.min_eq_right hkn]
    omega

/-- A tie goes to the LOWER position: if `j < i` and they score the same, `i`
being selected selects `j`. -/
theorem dsaSel_tie {f : Nat → Int} {n k j i : Nat} (hji : j < i) (he : f j = f i)
    (hi : i ∈ dsaSel f n k) : j ∈ dsaSel f n k := by
  rw [dsaSel_mem_iff] at hi ⊢
  refine ⟨by omega, ?_⟩
  have hsub : (Finset.range n).filter (fun z => outranks f z j) ⊆
      (Finset.range n).filter (fun z => outranks f z i) := by
    intro z hz
    rw [Finset.mem_filter] at hz ⊢
    refine ⟨hz.1, ?_⟩
    rcases hz.2 with h1 | ⟨h1, h2⟩
    · exact Or.inl (by omega)
    · exact Or.inr ⟨by omega, by omega⟩
  have hle := Finset.card_le_card hsub
  exact lt_of_le_of_lt hle hi.2

/-- No unselected position outranks a selected one: the selection really is the
top by (score descending, position ascending). -/
theorem dsaSel_top {f : Nat → Int} {n k j i : Nat} (hi : i ∈ dsaSel f n k)
    (hj : j < n) (hjn : j ∉ dsaSel f n k) : ¬ outranks f j i := by
  intro ho
  rw [dsaSel_mem_iff] at hi
  have hst := dsaRank_strict (f := f) (n := n) ho hj hi.1
  rw [dsaSel_mem_iff] at hjn
  exact hjn ⟨hj, by omega⟩

/-- The selection as the attention runs it: the chosen positions in ascending
order (integer sums, so the order is not load-bearing). -/
@[expose] def dsaTopK (f : Nat → Int) (n k : Nat) : List Nat := (dsaSel f n k).sort (· ≤ ·)

theorem dsaTopK_nodup (f : Nat → Int) (n k : Nat) : (dsaTopK f n k).Nodup :=
  (dsaSel f n k).sort_nodup _

theorem dsaTopK_pairwise (f : Nat → Int) (n k : Nat) :
    List.Pairwise (· ≤ ·) (dsaTopK f n k) :=
  (dsaSel f n k).pairwise_sort _

theorem dsaTopK_mem_iff {f : Nat → Int} {n k i : Nat} :
    i ∈ dsaTopK f n k ↔ i < n ∧ dsaRank f n i < k := by
  unfold dsaTopK
  rw [Finset.mem_sort, dsaSel_mem_iff]

theorem dsaTopK_length_le (f : Nat → Int) (n k : Nat) : (dsaTopK f n k).length ≤ k := by
  unfold dsaTopK
  rw [Finset.length_sort]
  exact dsaSel_card_le f n k

/-! ## The cache: committed against derived (steps 2–4, §8.1) -/

/-- One cached position's COMMITTED part: `c_kv` (`kv_lora_rank` values), the
shared `k_rot` (`qk_rope_head_dim` values), and — on a DSA layer — `idx_k`
(`index_head_dim` values), all KF19 on base `2^−13`. `k_pass` and `v` are NOT
here: they are derived. -/
structure MlaCommitted where
  cKv : List Int
  kRot : List Int
  idxK : List Int

/-- The derived rows of one cached position, `f(c_kv, W)`: `c_kv`'s norm, then
one exact dot per `kv_b_proj` row — per head, `qk_nope_head_dim` of `k_pass` and
then `v_head_dim` of `v`. -/
@[expose] def mlaDerivedRows (norm : List Int → List Int) (rows : List (List Int))
    (cKv : List Int) : List Int :=
  let n := norm cKv
  rows.map (fun r => dot r n)

/-- The derived rows depend ONLY on the committed `c_kv` and the weights: whatever
a party holds for `k_pass`/`v`, the rows `c_kv` derives are its own. -/
theorem mlaDerivedRows_congr {norm₁ norm₂ : List Int → List Int}
    {rows₁ rows₂ : List (List Int)} {c₁ c₂ : List Int}
    (hn : norm₁ = norm₂) (hr : rows₁ = rows₂) (hc : c₁ = c₂) :
    mlaDerivedRows norm₁ rows₁ c₁ = mlaDerivedRows norm₂ rows₂ c₂ := by
  rw [hn, hr, hc]

/-- One derived value per PROJECTION row of the weights (`kv_b_proj`'s rows:
per head, `qk_nope_head_dim` then `v_head_dim`), which is what the derivation
computes. The number of CACHED positions is a different count: it is
`rederive_length` below, and the machine's `c_kv.len() = k_pass.len() =
v.len()` is that one. -/
theorem mlaDerivedRows_length (norm : List Int → List Int) (rows : List (List Int))
    (cKv : List Int) : (mlaDerivedRows norm rows cKv).length = rows.length := by
  unfold mlaDerivedRows
  simp

/-- Rederiving a whole cache from its committed `c_kv` column gives one row list
per cached position, in the same order. -/
theorem rederive_length (norm : List Int → List Int) (rows : List (List Int))
    (cs : List (List Int)) :
    (cs.map (mlaDerivedRows norm rows)).length = cs.length := by
  simp

/-- A row derived lazily at step `i` equals the eagerly rederived row: dropping
the derived rows from a committed state and deriving on demand changes no bits. -/
theorem lazy_eq_eager (norm : List Int → List Int) (rows : List (List Int))
    (cs : List (List Int)) (i : Nat) (h : i < cs.length) :
    (cs.map (mlaDerivedRows norm rows))[i]'(by simpa using h) =
      mlaDerivedRows norm rows (cs[i]'h) := by
  simp

/-! ## The aggregation and the gate (steps 7–8) -/

/-- With equal logits (`z`) the softmax numerators are all one value, `L_exp 0`,
so a tie weights the selected positions equally and a constant element (`c`,
independent of the logit) over the selection comes back unchanged. -/
theorem mlaAgg_tie {expTab : Int → Int} {e z c : Int} {n : Nat} (hn : 0 < n)
    (hE : 0 < expTab (clamp (regrid (0 : Int) e (-10)) (-32768) 0)) :
    softmaxAgg (List.replicate n (softmaxNum expTab e z z)) (List.replicate n c)
      (sum (List.replicate n (softmaxNum expTab e z z))) = c := by
  have hnum : softmaxNum expTab e z z =
      expTab (clamp (regrid (0 : Int) e (-10)) (-32768) 0) := by
    unfold softmaxNum
    rw [show z - z = (0 : Int) by ring]
  have hlen : (List.replicate n (softmaxNum expTab e z z)).length = n := List.length_replicate
  have hrep : List.replicate n c =
      List.replicate (List.replicate n (softmaxNum expTab e z z)).length c := by
    rw [hlen]
  have hpos : 0 < sum (List.replicate n (softmaxNum expTab e z z)) := by
    rw [sum_replicate, hnum]
    exact mul_pos (by exact_mod_cast hn) hE
  rw [hrep]
  exact softmaxAgg_const rfl hpos

/-- The equal numerator of a tie, spelled out: `softmaxNum expTab e c c` does not
depend on the logit's common value, only on `L_exp 0`. -/
theorem softmaxNum_tie (expTab : Int → Int) (e c₁ c₂ : Int) :
    softmaxNum expTab e c₁ c₁ = softmaxNum expTab e c₂ c₂ := by
  unfold softmaxNum
  rw [show c₁ - c₁ = (0 : Int) by ring, show c₂ - c₂ = (0 : Int) by ring]

/-- The gate: a KF19 value scaled by a Q1.15 factor is the exact product on grid
`2^(b−15)`, re-encoded on the base `b` (§2.5). -/
@[expose] def kf19Scale (w g : Int) (b : Int) : Option (Int × Nat) :=
  encodeKF19 (w * g) (b - 15) b

/-- A zero gate stores zero. -/
theorem kf19Scale_zero (w b : Int) : kf19Scale w 0 b = some (0, 0) := by
  unfold kf19Scale encodeKF19 encodeFrom
  rw [mul_zero, regrid_zero]
  norm_num

/-- Below `2^15` the re-encode is exactly `mulh w g 15`: exponent `0`, the one
rounding. Above it the exponent steps up and EVERY candidate rounds the
ORIGINAL exact product `w·g` to its own grid — the first fit, never a rounding
of a rounding. -/
theorem kf19Scale_eq_mulh {w g b : Int} {m : Int} {k : Nat}
    (h : kf19Scale w g b = some (m, k)) (hfit : |mulh w g 15| < 2 ^ 15) :
    k = 0 ∧ m = mulh w g 15 := by
  obtain ⟨_, hm, _, hprev⟩ := encodeKF19_spec h
  have hbase : regrid (w * g) (b - 15) b = mulh w g 15 := by
    rw [regrid_of_lt (by omega : ¬ b - 15 ≥ b)]
    have h15 : (b - (b - 15)).toNat = 15 := by omega
    rw [h15]
    rfl
  have hb0 : b + ((0 : Nat) : Int) = b := by simp
  have hk0 : k = 0 := by
    by_contra _
    have h0 := hprev 0 (by omega)
    rw [hb0, hbase] at h0
    exact h0 hfit
  refine ⟨hk0, ?_⟩
  rw [hm, hk0, hb0]
  exact hbase

/-- A zero gate stores a zero KF19 value (`m = 0`), so a projection of the gated
row is zero. -/
theorem kf19Scale_zero_value {w b m : Int} {k : Nat}
    (h : kf19Scale w 0 b = some (m, k)) : m * 2 ^ k = 0 := by
  rw [kf19Scale_zero] at h
  simp only [Option.some.injEq, Prod.mk.injEq] at h
  rw [← h.1, ← h.2]
  simp

end K3Q

end
