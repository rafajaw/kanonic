module

public import Mathlib.Tactic
public import K3Q.Commit
public import K3Q.SpecRoot

/-!
# A trench's operations root (§8.5)

```
ops_root_j    record(TRENCH_OPS, [list(TRACES, the trench's trace roots R_p), C_j])
```

`Commit.lean`'s `postRoot` takes `ops_root_j` as given; this is its definition: one
trace root per pass of the trench and the state root `C_j` after its last pass. It is
the root the game descends into (§8.7).

- `opsRoot_binds`: under the one assumption (`Function.Injective blake3`), equal
  operations roots have the same trace roots, pass by pass, and the same end state.
-/

public section

namespace K3Q

noncomputable section

@[expose] def TRACES : List UInt8 := tag "kanonic:k3q:traces:v1"
@[expose] def TRENCH_OPS : List UInt8 := tag "kanonic:k3q:trench-ops:v1"

/-- `ops_root_j`. -/
@[expose] def opsRoot (traces : List Digest) (state : Digest) : Digest :=
  recordRoot TRENCH_OPS [listRoot TRACES traces, state]

/-- **The operations root binds the trench**: its trace roots, in order, and its end state. -/
theorem opsRoot_binds (hb : Function.Injective blake3) {ts ts' : List Digest} {s s' : Digest}
    (ht : ts.length < 2 ^ 64) (ht' : ts'.length < 2 ^ 64) (h : opsRoot ts s = opsRoot ts' s') :
    ts = ts' ∧ s = s' := by
  unfold opsRoot at h
  have hl := recordRoot_inj_len hb (by simp) (by simp) h
  simp only [List.cons.injEq, and_true] at hl
  exact ⟨listRoot_inj hb ht ht' hl.1, hl.2⟩

/-- `tokens(ids) = list(TOKENS, [u64_leaf(id) for each id])`. -/
@[expose] def tokensRoot (ids : List Nat) : Digest := listRoot TOKENS (ids.map u64Leaf)

end

end K3Q

end
