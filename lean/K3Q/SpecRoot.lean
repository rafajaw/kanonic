module

public import Mathlib.Tactic
public import K3Q.ListRoot

/-!
# The spec root (§8.6) over the file entries (§3.5)

A file's entry is `record(FILE, [value_leaf(name as UTF-8), u64_leaf(length),
value_leaf(BLAKE3(bytes))])`, `u64_leaf(n) = value_leaf(n as 8 little-endian
bytes)`; the spec root is `list(SPEC, the entries, in a fixed order)`, over the
spec, the table manifest, the eight tables and the conformance vector files. The
start binds it, so a request made under another spec has another root.

What is proved, under the development's one assumption (`Function.Injective
blake3`, an explicit hypothesis):
- `recordRoot_inj_len`: two records of one tag and of equal field counts with one
  root have the same fields;
- `fileEntry_inj`: a file entry binds the name, the length (below `2^64`) and the
  hash;
- `specRoot_binds`: **one spec root, one file list**: the same files, in the same
  order, with the same names, lengths and hashes.
-/

public section

namespace K3Q

noncomputable section

@[expose] def SPEC_TAG : List UInt8 := tag "kanonic:k3q:spec:v1"
@[expose] def FILE_TAG : List UInt8 := tag "kanonic:k3q:file:v1"

/-- A spec file as its entry sees it: the name's UTF-8 bytes, the length, the hash's bytes. -/
structure SpecFile where
  name : List UInt8
  len : Nat
  hash : List UInt8

/-- `u64_leaf(n)`: the value leaf of `n` as 8 little-endian bytes. -/
@[expose] def u64Leaf (n : Nat) : Digest := valueLeaf (u64LE n)

/-- A file's entry. -/
@[expose] def fileEntry (f : SpecFile) : Digest :=
  recordRoot FILE_TAG [valueLeaf f.name, u64Leaf f.len, valueLeaf f.hash]

/-- The spec root. -/
@[expose] def specRoot (fs : List SpecFile) : Digest := listRoot SPEC_TAG (fs.map fileEntry)

/-- Two records of one tag and of equal field counts with one root have the same fields. -/
theorem recordRoot_inj_len (hb : Function.Injective blake3) {t : List UInt8} {a b : List Digest}
    (hne : a ≠ []) (hlen : a.length = b.length) (h : recordRoot t a = recordRoot t b) : a = b := by
  unfold recordRoot at h
  have h1 := List.append_cancel_left (hb h)
  have hbne : b ≠ [] := by
    intro hb0; subst hb0; exact hne (by simpa using hlen)
  obtain ⟨x, hx⟩ := Option.ne_none_iff_exists'.mp (tree_ne_none a hne)
  obtain ⟨y, hy⟩ := Option.ne_none_iff_exists'.mp (tree_ne_none b hbne)
  rw [hx, hy] at h1
  simp only [Option.elim] at h1
  have hxy : x = y := Subtype.ext h1
  apply tree_inj_len hb hlen
  rw [hx, hy, hxy]

/-- **A file entry binds its name, its length and its hash.** -/
theorem fileEntry_inj (hb : Function.Injective blake3) {f g : SpecFile} (hf : f.len < 2 ^ 64)
    (hg : g.len < 2 ^ 64) (h : fileEntry f = fileEntry g) : f = g := by
  unfold fileEntry at h
  have hl := recordRoot_inj_len hb (by simp) (by simp) h
  simp only [List.cons.injEq, and_true] at hl
  obtain ⟨hn, hlen, hh⟩ := hl
  have hn' := valueLeaf_injective hb hn
  have hh' := valueLeaf_injective hb hh
  unfold u64Leaf at hlen
  have hl' := u64LE_inj hf hg (valueLeaf_injective hb hlen)
  cases f; cases g
  simp_all

/-- **One spec root, one file list**: the same files in the same order, each with the
same name, length and hash. -/
theorem specRoot_binds (hb : Function.Injective blake3) {fs gs : List SpecFile}
    (hfs : fs.length < 2 ^ 64) (hgs : gs.length < 2 ^ 64)
    (hlf : ∀ f ∈ fs, f.len < 2 ^ 64) (hlg : ∀ g ∈ gs, g.len < 2 ^ 64)
    (h : specRoot fs = specRoot gs) : fs = gs := by
  unfold specRoot at h
  have hm := listRoot_inj hb (by simpa using hfs) (by simpa using hgs) h
  clear h hfs hgs
  induction fs generalizing gs with
  | nil => cases gs with
    | nil => rfl
    | cons _ _ => simp at hm
  | cons f ft ih => cases gs with
    | nil => simp at hm
    | cons g gt =>
      simp only [List.map_cons, List.cons.injEq] at hm
      obtain ⟨h1, h2⟩ := hm
      have := fileEntry_inj hb (hlf f (List.mem_cons_self ..)) (hlg g (List.mem_cons_self ..)) h1
      rw [this, ih (fun x hx => hlf x (List.mem_cons_of_mem _ hx)) (fun x hx => hlg x (List.mem_cons_of_mem _ hx)) h2]

end

end K3Q

end
