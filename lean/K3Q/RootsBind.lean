module

public import Mathlib.Tactic
public import K3Q.OpsRoot
public import K3Q.StateRootBinds

/-!
# Every root of §8.4–§8.5 binds its content

Under the one assumption of the development (`Function.Injective blake3`), and with
every u64 field below `2^64` and every list shorter than `2^64`:
- `tokensRoot_binds`: `tokens(ids)` binds the ids, in order;
- `startRoot_binds`: a start binds its spec root, model root and start state's root;
- `requestRoot_binds`: a request binds its start, its input (as token leaves), its
  `max_output_tokens`, temperature, top-p, nonce and cadence `K`;
- `postRoot_binds`: a post binds its index, its drawn tokens and its operations root;
- `derivedRoot_binds`: the root derived over the posts binds the request root and every
  post root, in order;
- `traceRoot_binds`: a trace root binds `v_0` and every layer record, in order.

With `opsRoot_binds`, `stateRootOf_binds`, `modelRootOf_binds` and `specRoot_binds`, a
party that matches a posted root has committed to exactly the content the spec names.
-/

public section

namespace K3Q

noncomputable section

theorem u64Leaf_inj (hb : Function.Injective blake3) {m n : Nat} (hm : m < 2 ^ 64) (hn : n < 2 ^ 64)
    (h : u64Leaf m = u64Leaf n) : m = n :=
  u64LE_inj hm hn (valueLeaf_injective hb h)

/-- **`tokens(ids)` binds the ids.** -/
theorem tokensRoot_binds (hb : Function.Injective blake3) {ids ids' : List Nat}
    (hl : ids.length < 2 ^ 64) (hl' : ids'.length < 2 ^ 64)
    (hi : ∀ t ∈ ids, t < 2 ^ 64) (hi' : ∀ t ∈ ids', t < 2 ^ 64)
    (h : tokensRoot ids = tokensRoot ids') : ids = ids' := by
  unfold tokensRoot at h
  have hm := listRoot_inj hb (by simpa using hl) (by simpa using hl') h
  have hlen : ids.length = ids'.length := by simpa using congrArg List.length hm
  apply List.ext_getElem hlen
  intro i h1 h2
  exact u64Leaf_inj hb (hi _ (List.getElem_mem h1)) (hi' _ (List.getElem_mem h2)) (map_eq_getElem hm i h1 h2)

/-- **A start binds its three roots.** -/
theorem startRoot_binds (hb : Function.Injective blake3) {a b c a' b' c' : Digest}
    (h : startRoot a b c = startRoot a' b' c') : a = a' ∧ b = b' ∧ c = c' := by
  unfold startRoot at h
  have hf := recordRoot_inj_len hb (by simp) (by simp) h
  simp only [List.cons.injEq, and_true] at hf
  exact hf

/-- **A request binds every field.** -/
theorem requestRoot_binds (hb : Function.Injective blake3) {s s' : Digest} {inp inp' : List Digest}
    {mo t p k mo' t' p' k' : Nat} {nc nc' : Nonce32}
    (hl : inp.length < 2 ^ 64) (hl' : inp'.length < 2 ^ 64)
    (h64 : mo < 2 ^ 64 ∧ t < 2 ^ 64 ∧ p < 2 ^ 64 ∧ k < 2 ^ 64)
    (h64' : mo' < 2 ^ 64 ∧ t' < 2 ^ 64 ∧ p' < 2 ^ 64 ∧ k' < 2 ^ 64)
    (h : requestRoot s inp mo t p nc k = requestRoot s' inp' mo' t' p' nc' k') :
    s = s' ∧ inp = inp' ∧ mo = mo' ∧ t = t' ∧ p = p' ∧ nc = nc' ∧ k = k' := by
  unfold requestRoot at h
  have hf := recordRoot_inj_len hb (by simp) (by simp) h
  simp only [List.cons.injEq, and_true] at hf
  obtain ⟨e1, e2, e3, e4, e5, e6, e7⟩ := hf
  refine ⟨e1, listRoot_inj hb hl hl' e2, u64LE_inj h64.1 h64'.1 (valueLeaf_injective hb e3),
    u64LE_inj h64.2.1 h64'.2.1 (valueLeaf_injective hb e4), u64LE_inj h64.2.2.1 h64'.2.2.1 (valueLeaf_injective hb e5),
    Subtype.ext (valueLeaf_injective hb e6), u64LE_inj h64.2.2.2 h64'.2.2.2 (valueLeaf_injective hb e7)⟩

/-- **A post binds its index, its tokens and its operations root.** -/
theorem postRoot_binds (hb : Function.Injective blake3) {j j' : Nat} {ids ids' : List Digest} {o o' : Digest}
    (hj : j < 2 ^ 64) (hj' : j' < 2 ^ 64) (hl : ids.length < 2 ^ 64) (hl' : ids'.length < 2 ^ 64)
    (h : postRoot j ids o = postRoot j' ids' o') : j = j' ∧ ids = ids' ∧ o = o' := by
  unfold postRoot at h
  have hf := recordRoot_inj_len hb (by simp) (by simp) h
  simp only [List.cons.injEq, and_true] at hf
  exact ⟨u64LE_inj hj hj' (valueLeaf_injective hb hf.1), listRoot_inj hb hl hl' hf.2.1, hf.2.2⟩

/-- **The derived root binds the request and every post, in order.** -/
theorem derivedRoot_binds (hb : Function.Injective blake3) {r r' : Digest} {ps ps' : List Digest}
    (hl : ps.length + 1 < 2 ^ 64) (hl' : ps'.length + 1 < 2 ^ 64)
    (h : derivedRoot r ps = derivedRoot r' ps') : r = r' ∧ ps = ps' := by
  unfold derivedRoot at h
  have hm := listRoot_inj hb (by simpa using hl) (by simpa using hl') h
  simp only [List.cons.injEq] at hm
  exact hm

/-- **A trace root binds `v_0` and every layer record, in order.** -/
theorem traceRoot_binds (hb : Function.Injective blake3) {v v' : Digest} {ls ls' : List Digest}
    (hl : ls.length < 2 ^ 64) (hl' : ls'.length < 2 ^ 64)
    (h : traceRoot v ls = traceRoot v' ls') : v = v' ∧ ls = ls' := by
  unfold traceRoot at h
  have hf := recordRoot_inj_len hb (by simp) (by simp) h
  simp only [List.cons.injEq, and_true] at hf
  exact ⟨hf.1, listRoot_inj hb hl hl' hf.2⟩

end

end K3Q

end
