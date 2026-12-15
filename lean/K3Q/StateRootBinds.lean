module

public import Mathlib.Tactic
public import K3Q.StateRootOf
public import K3Q.SpecRoot
public import K3Q.StateParse

/-!
# The state root binds the state's bytes (§8.3), in parts

Under the one assumption of the development (`Function.Injective blake3`):
- `stateRoot_inj`: the state record binds the position (below `2^64`) and the layer
  list (in model order, of fewer than `2^64` layers);
- `interleave_inj`: given the layer kinds and the counts they fix, the interleaving
  back into model order is injective: the KDA records and the MLA records are each
  determined;
- `i32LE_inj`, `flatMap_i32LE_inj`: in-range i32 values are determined by their bytes;
- `flatMap_serializeKF19_inj`: canonical KF19 vectors of known widths are determined by
  their concatenated bytes;
- `kdaRootOf_inj`: a KDA layer's record binds its `S` (cut into the heads' blocks) and its
  windows (each a canonical vector of a known width and a base in range);
- `mlaRootOf_inj`: an MLA layer's record binds its cache (whole positions of `parts`
  canonical vectors of known widths);
- **`stateRootOf_binds`: the state root binds the state's bytes**: two states that fit one
  shape (whose kinds, heads and MLA parts are the shape's) and have the same root are the
  same state (the position, every KDA layer's `S` and windows, every MLA cache). With
  `StateParse`/`StateConverse`, a state's bytes, its parse and its root are one object.
-/

public section

namespace K3Q

noncomputable section

/-- **The state record binds the position and the layers.** -/
theorem stateRoot_inj (hb : Function.Injective blake3) {p p' : Nat} {ls ls' : List Digest}
    (hp : p < 2 ^ 64) (hp' : p' < 2 ^ 64) (hl : ls.length < 2 ^ 64) (hl' : ls'.length < 2 ^ 64)
    (h : stateRoot p ls = stateRoot p' ls') : p = p' ∧ ls = ls' := by
  unfold stateRoot at h
  have hf := recordRoot_inj_len hb (by simp) (by simp) h
  simp only [List.cons.injEq, and_true] at hf
  exact ⟨u64LE_inj hp hp' (valueLeaf_injective hb hf.1), listRoot_inj hb hl hl' hf.2⟩

/-- **The interleaving is injective** given the kinds and the counts they fix. -/
theorem interleave_inj : ∀ (ks : List Bool) (a a' b b' : List Digest),
    a.length = (ks.filter id).length → a'.length = (ks.filter id).length →
    b.length = (ks.filter (!·)).length → b'.length = (ks.filter (!·)).length →
    interleave ks a b = interleave ks a' b' → a = a' ∧ b = b'
  | [], a, a', b, b', h1, h2, h3, h4, _ => by
    simp at h1 h2 h3 h4
    subst h1 h2 h3 h4
    exact ⟨rfl, rfl⟩
  | true :: ks, a, a', b, b', h1, h2, h3, h4, h => by
    cases a with
    | nil => simp at h1
    | cons x a =>
      cases a' with
      | nil => simp at h2
      | cons x' a' =>
        simp only [interleave, List.cons.injEq] at h
        obtain ⟨ha, hbb⟩ := interleave_inj ks a a' b b' (by simpa using h1) (by simpa using h2)
          (by simpa using h3) (by simpa using h4) h.2
        exact ⟨by rw [h.1, ha], hbb⟩
  | false :: ks, a, a', b, b', h1, h2, h3, h4, h => by
    cases b with
    | nil => simp at h3
    | cons y b =>
      cases b' with
      | nil => simp at h4
      | cons y' b' =>
        simp only [interleave, List.cons.injEq] at h
        obtain ⟨ha, hbb⟩ := interleave_inj ks a a' b b' (by simpa using h1) (by simpa using h2)
          (by simpa using h3) (by simpa using h4) h.2
        exact ⟨ha, by rw [h.1, hbb]⟩

/-- An in-range i32 is determined by its four bytes. -/
theorem i32LE_inj {m m' : Int} (hm : -2 ^ 31 ≤ m ∧ m < 2 ^ 31) (hm' : -2 ^ 31 ≤ m' ∧ m' < 2 ^ 31)
    (h : i32LE m = i32LE m') : m = m' := by
  have := congrArg i32Decode h
  rwa [i32Decode_i32LE hm.1 hm.2, i32Decode_i32LE hm'.1 hm'.2] at this

/-- In-range i32 lists of one length are determined by their bytes. -/
theorem flatMap_i32LE_inj : ∀ (xs ys : List Int), xs.length = ys.length →
    (∀ m ∈ xs, -2 ^ 31 ≤ m ∧ m < 2 ^ 31) → (∀ m ∈ ys, -2 ^ 31 ≤ m ∧ m < 2 ^ 31) →
    xs.flatMap i32LE = ys.flatMap i32LE → xs = ys
  | [], [], _, _, _, _ => rfl
  | x :: xs, y :: ys, hl, hx, hy, h => by
    simp only [List.flatMap_cons] at h
    obtain ⟨h1, h2⟩ := List.append_inj h (by rw [i32LE_length, i32LE_length])
    rw [i32LE_inj (hx x (by simp)) (hy y (by simp)) h1,
      flatMap_i32LE_inj xs ys (by simpa using hl) (fun m hm => hx m (by simp [hm])) (fun m hm => hy m (by simp [hm])) h2]
  | [], _ :: _, hl, _, _, _ => by simp at hl
  | _ :: _, [], hl, _, _, _ => by simp at hl

/-- Canonical KF19 vectors of the same widths are determined by their concatenated bytes. -/
theorem flatMap_serializeKF19_inj : ∀ (vs ws : List (List (Int × Nat))), vs.map List.length = ws.map List.length →
    (∀ v ∈ vs, ∀ p ∈ v, canonicalPair p) → (∀ w ∈ ws, ∀ p ∈ w, canonicalPair p) →
    vs.flatMap serializeKF19 = ws.flatMap serializeKF19 → vs = ws
  | [], [], _, _, _, _ => rfl
  | v :: vs, w :: ws, hl, hv, hw, h => by
    simp only [List.map_cons, List.cons.injEq] at hl
    simp only [List.flatMap_cons] at h
    obtain ⟨h1, h2⟩ := List.append_inj h (by rw [serializeKF19_length, serializeKF19_length, hl.1])
    rw [serializeKF19_injective (hv v (by simp)) (hw w (by simp)) h1,
      flatMap_serializeKF19_inj vs ws hl.2 (fun x hx => hv x (by simp [hx])) (fun x hx => hw x (by simp [hx])) h2]
  | [], _ :: _, hl, _, _, _ => by simp at hl
  | _ :: _, [], hl, _, _, _ => by simp at hl


/-- Two lists mapped to equal lists are pointwise related. -/
theorem map_eq_getElem {α β γ : Type} {f : α → γ} {g : β → γ} {xs : List α} {ys : List β}
    (h : xs.map f = ys.map g) (i : Nat) (hi : i < xs.length) (hj : i < ys.length) : f xs[i] = g ys[i] := by
  have := congrArg (fun l => l[i]?) h
  simp only [List.getElem?_map, List.getElem?_eq_getElem hi, List.getElem?_eq_getElem hj, Option.map_some,
    Option.some.injEq] at this
  exact this

/-- A window's leaf bytes (its KF19 vector, then its base) determine the window, for a
canonical vector of a known width and a base in range. -/
theorem window_leaf_inj {w w' : List (Int × Nat) × Int} (hlen : w.1.length = w'.1.length)
    (hc : ∀ p ∈ w.1, canonicalPair p) (hc' : ∀ p ∈ w'.1, canonicalPair p)
    (hr : -2 ^ 31 ≤ w.2 ∧ w.2 < 2 ^ 31) (hr' : -2 ^ 31 ≤ w'.2 ∧ w'.2 < 2 ^ 31)
    (h : serializeKF19 w.1 ++ i32LE w.2 = serializeKF19 w'.1 ++ i32LE w'.2) : w = w' := by
  obtain ⟨h1, h2⟩ := List.append_inj h (by rw [serializeKF19_length, serializeKF19_length, hlen])
  exact Prod.ext (serializeKF19_injective hc hc' h1) (i32LE_inj hr hr' h2)

/-- `S` is determined by its `heads` blocks of `n` entries. -/
theorem eq_of_blocks {α : Type} {s s' : List α} {heads n : Nat} (hl : s.length = heads * n) (hl' : s'.length = heads * n)
    (hb : ∀ h < heads, (s.drop (h * n)).take n = (s'.drop (h * n)).take n) : s = s' := by
  apply List.ext_getElem (by rw [hl, hl'])
  intro i h1 h2
  have hn : 0 < n := by
    rcases Nat.eq_zero_or_pos n with h0 | h0
    · rw [hl, h0] at h1; simp at h1
    · exact h0
  have hq : i / n < heads := by
    rw [hl] at h1
    exact (Nat.div_lt_iff_lt_mul hn).mpr h1
  have hj : i % n < n := Nat.mod_lt _ hn
  have hblk := congrArg (fun l => l[i % n]?) (hb (i / n) hq)
  simp only [List.getElem?_take, hj, ↓reduceIte, List.getElem?_drop] at hblk
  rw [show i / n * n + i % n = i by rw [mul_comm]; exact Nat.div_add_mod i n] at hblk
  rw [List.getElem?_eq_getElem h1, List.getElem?_eq_getElem h2] at hblk
  exact Option.some.inj hblk

/-- **A KDA layer's record binds the layer**: equal `kdaRootOf`, equal `S` and windows,
for layers that fit one shape whose `S` is `heads` blocks. -/
theorem kdaRootOf_inj (hb : Function.Injective blake3) {heads : Nat} {shape : Nat × List Nat}
    {l l' : KdaLayerBytes} (hf : KdaFits l shape) (hf' : KdaFits l' shape)
    (hblocks : heads * (shape.1 / heads) = shape.1) (hh : heads < 2 ^ 64) (hw : shape.2.length < 2 ^ 64)
    (h : kdaRootOf heads l = kdaRootOf heads l') : l = l' := by
  obtain ⟨hs, hsr, hwl, hwc⟩ := hf
  obtain ⟨hs', hsr', hwl', hwc'⟩ := hf'
  unfold kdaRootOf kdaLayerRoot at h
  dsimp only at h
  have hrec := recordRoot_inj_len hb (by simp) (by simp) h
  simp only [List.cons.injEq, and_true] at hrec
  have hwlen : l.windows.length = shape.2.length := by rw [← hwl]; simp
  have hwlen' : l'.windows.length = shape.2.length := by rw [← hwl']; simp
  have hH := listRoot_inj hb (by simpa using hh) (by simpa using hh) hrec.1
  have hW := listRoot_inj hb (by simpa [hwlen] using hw) (by simpa [hwlen'] using hw) hrec.2
  rw [hs, hs'] at hH
  have hS : l.s = l'.s := by
    apply eq_of_blocks (n := shape.1 / heads) (heads := heads) (by rw [hs, hblocks]) (by rw [hs', hblocks])
    intro i hi
    have := map_eq_getElem hH i (by simpa using hi) (by simpa using hi)
    simp only [List.getElem_range] at this
    have hbytes := valueLeaf_injective hb this
    exact flatMap_i32LE_inj _ _ (by simp [hs, hs'])
      (fun m hm => hsr m (List.mem_of_mem_drop (List.mem_of_mem_take hm)))
      (fun m hm => hsr' m (List.mem_of_mem_drop (List.mem_of_mem_take hm))) hbytes
  have hWin : l.windows = l'.windows := by
    apply List.ext_getElem (by rw [hwlen, hwlen'])
    intro i h1 h2
    have := valueLeaf_injective hb (map_eq_getElem hW i h1 h2)
    have hl1 : (l.windows[i]).1.length = (l'.windows[i]).1.length := by
      have a := map_eq_getElem (f := fun w => w.1.length) (g := id) (by simpa using hwl) i h1 (by omega)
      have b := map_eq_getElem (f := fun w => w.1.length) (g := id) (by simpa using hwl') i h2 (by omega)
      simp only [id] at a b
      rw [a, b]
    obtain ⟨c1, r1⟩ := hwc _ (List.getElem_mem h1)
    obtain ⟨c2, r2⟩ := hwc' _ (List.getElem_mem h2)
    exact window_leaf_inj hl1 c1 c2 r1 r2 this
  cases l; cases l'
  simp only at hS hWin
  rw [hS, hWin]


/-- **An MLA layer's record binds the layer**: equal `mlaRootOf`, equal caches, for
layers that fit one shape of whole positions of `parts` vectors. -/
theorem mlaRootOf_inj (hb : Function.Injective blake3) {parts : Nat} {ws : List Nat} {l l' : MlaLayerBytes}
    (hf : MlaFits l ws) (hf' : MlaFits l' ws) (hparts : parts * (ws.length / parts) = ws.length)
    (hpos : ws.length < 2 ^ 64) (h : mlaRootOf parts l = mlaRootOf parts l') : l = l' := by
  obtain ⟨hw, hc⟩ := hf
  obtain ⟨hw', hc'⟩ := hf'
  have hlen : l.cache.length = ws.length := by rw [← hw]; simp
  have hlen' : l'.cache.length = ws.length := by rw [← hw']; simp
  unfold mlaRootOf mlaLayerRoot at h
  have hrec := recordRoot_inj_len hb (by simp) (by simp) h
  simp only [List.cons.injEq, and_true] at hrec
  have hpl : ws.length / parts < 2 ^ 64 := lt_of_le_of_lt (Nat.div_le_self _ _) hpos
  rw [hlen, hlen'] at hrec
  have hL := listRoot_inj hb (by simpa using hpl) (by simpa using hpl) hrec
  have hC : l.cache = l'.cache := by
    apply eq_of_blocks (heads := ws.length / parts) (n := parts)
      (by rw [hlen, mul_comm, hparts]) (by rw [hlen', mul_comm, hparts])
    intro i hi
    have := map_eq_getElem hL i (by simpa using hi) (by simpa using hi)
    simp only [List.getElem_range] at this
    have hbytes := valueLeaf_injective hb this
    apply flatMap_serializeKF19_inj _ _ _ (fun v hv => hc v (List.mem_of_mem_drop (List.mem_of_mem_take hv)))
      (fun v hv => hc' v (List.mem_of_mem_drop (List.mem_of_mem_take hv))) hbytes
    rw [List.map_take, List.map_drop, List.map_take, List.map_drop, hw, hw']
  cases l; cases l'
  simp only at hC
  rw [hC]


/-- **The state root binds the state's bytes**: two states that fit one shape, whose layer
kinds, heads and MLA parts are the shape's, and that have the same `stateRootOf`, are
the same state: the position, every KDA layer's `S` and windows, every MLA cache. -/
theorem stateRootOf_binds (hb : Function.Injective blake3) {kinds : List Bool} {heads : Nat}
    {parts : List Nat} {sh : StateShape} {st st' : StateBytes} (hf : StateFits st sh) (hf' : StateFits st' sh)
    (hk : (kinds.filter id).length = sh.kda.length) (hm : (kinds.filter (!·)).length = sh.mla.length)
    (hp : parts.length = sh.mla.length) (hlayers : kinds.length < 2 ^ 64) (hh : heads < 2 ^ 64)
    (hkda : ∀ i (hi : i < sh.kda.length),
      heads * (sh.kda[i].1 / heads) = sh.kda[i].1 ∧ sh.kda[i].2.length < 2 ^ 64)
    (hmla : ∀ i (h1 : i < sh.mla.length) (h2 : i < parts.length),
      parts[i] * (sh.mla[i].length / parts[i]) = sh.mla[i].length ∧ sh.mla[i].length < 2 ^ 64)
    (h : stateRootOf kinds heads parts st = stateRootOf kinds heads parts st') : st = st' := by
  obtain ⟨hpos, hkl, hkf, hml, hmf⟩ := hf
  obtain ⟨hpos', hkl', hkf', hml', hmf'⟩ := hf'
  unfold stateRootOf at h
  have hlen : ∀ (s : StateBytes), s.kda.length = sh.kda.length → s.mla.length = sh.mla.length →
      (interleave kinds (s.kda.map (kdaRootOf heads)) ((s.mla.zip parts).map fun q => mlaRootOf q.2 q.1)).length =
        kinds.length := by
    intro s h1 h2
    apply interleave_length
    · simp [h1, hk]
    · simp [List.length_zip, h2, hp, hm]
  obtain ⟨hP, hLs⟩ := stateRoot_inj hb hpos hpos' (by rw [hlen st hkl hml]; exact hlayers)
    (by rw [hlen st' hkl' hml']; exact hlayers) h
  obtain ⟨hK, hM⟩ := interleave_inj kinds _ _ _ _ (by simp [hkl, hk]) (by simp [hkl', hk])
    (by simp [List.length_zip, hml, hp, hm]) (by simp [List.length_zip, hml', hp, hm]) hLs
  have hKda : st.kda = st'.kda := by
    apply List.ext_getElem (by rw [hkl, hkl'])
    intro i h1 h2
    have e := map_eq_getElem hK i (by simpa using h1) (by simpa using h2)
    have hi : i < sh.kda.length := by omega
    exact kdaRootOf_inj hb (hkf i h1 hi) (hkf' i h2 hi) (hkda i hi).1 hh (hkda i hi).2 e
  have hMla : st.mla = st'.mla := by
    apply List.ext_getElem (by rw [hml, hml'])
    intro i h1 h2
    have hz1 : i < (st.mla.zip parts).length := by simp [List.length_zip]; omega
    have hz2 : i < (st'.mla.zip parts).length := by simp [List.length_zip]; omega
    have e := map_eq_getElem hM i (by simpa using hz1) (by simpa using hz2)
    simp only [List.getElem_zip] at e
    have hi : i < sh.mla.length := by omega
    have hpi : i < parts.length := by omega
    exact mlaRootOf_inj hb (hmf i h1 hi) (hmf' i h2 hi) (hmla i hi hpi).1 (hmla i hi hpi).2 e
  cases st; cases st'
  simp only at hP hKda hMla
  rw [hP, hKda, hMla]

end

end K3Q

end
