module

public import Mathlib.Tactic
public import K3Q.SpecRoot

/-!
# The checkpoint commitment, the model root (§3.5)

```
file entry    record(FILE, [value_leaf(name as UTF-8), u64_leaf(length), value_leaf(BLAKE3(bytes))])
file set      config.json, model.safetensors.index.json (if present) and every *.safetensors file in the
              directory, in byte-wise ascending order of the name; config.json and one .safetensors are required
model_root    list(MODEL, the file set's entries)
```

The file entry is `SpecRoot.lean`'s `fileEntry` (the same record, the same tag). What is
defined and proved:
- `inFileSet`, `fileSet`: the selection and the byte-wise order of the names;
  `fileSetOk`: `config.json` and one `.safetensors` present;
- `modelRootOf`, `modelRoot`: the root over the file set's entries;
- `modelRootOf_binds`: under the one assumption (`Function.Injective blake3`), equal
  model roots have equal entry lists, so equal names, lengths and hashes, file by
  file and in order: **the model root binds every committed file's name, length and
  BLAKE3**.
-/

public section

namespace K3Q

noncomputable section

@[expose] def MODEL_TAG : List UInt8 := tag "kanonic:k3q:model:v1"

/-- A file of the checkpoint directory: its name, its bytes' length and their BLAKE3. -/
structure CkptFile where
  name : String
  len : Nat
  hash : List UInt8

/-- The file set's members: `config.json`, the index, every `.safetensors`. -/
@[expose] def inFileSet (n : String) : Bool :=
  n == "config.json" || n == "model.safetensors.index.json" || n.endsWith ".safetensors"

/-- Byte-wise lexicographic order on names. -/
@[expose] def bytesLt : List UInt8 → List UInt8 → Bool
  | [], [] => false
  | [], _ :: _ => true
  | _ :: _, [] => false
  | a :: as, b :: bs => a < b || (a == b && bytesLt as bs)

/-- The file set, in byte-wise ascending order of the name. -/
@[expose] def fileSet (dir : List CkptFile) : List CkptFile :=
  (dir.filter fun f => inFileSet f.name).mergeSort fun a b => !bytesLt b.name.toUTF8.toList a.name.toUTF8.toList

/-- `config.json` and one `.safetensors` are required. -/
@[expose] def fileSetOk (dir : List CkptFile) : Bool :=
  dir.any (·.name == "config.json") && dir.any (·.name.endsWith ".safetensors")

/-- A checkpoint file as its entry sees it. -/
@[expose] def CkptFile.spec (f : CkptFile) : SpecFile := ⟨f.name.toUTF8.toList, f.len, f.hash⟩

/-- The root over a list of entries, in the given order. -/
@[expose] def modelRootOf (fs : List SpecFile) : Digest := listRoot MODEL_TAG (fs.map fileEntry)

/-- `model_root`: the root over the directory's file set. -/
@[expose] def modelRoot (dir : List CkptFile) : Digest := modelRootOf ((fileSet dir).map CkptFile.spec)

/-- **The model root binds the file set**: equal roots, equal entries (names, lengths,
hashes), file by file, in order. -/
theorem modelRootOf_binds (hb : Function.Injective blake3) {fs gs : List SpecFile}
    (hfs : fs.length < 2 ^ 64) (hgs : gs.length < 2 ^ 64)
    (hlf : ∀ f ∈ fs, f.len < 2 ^ 64) (hlg : ∀ g ∈ gs, g.len < 2 ^ 64)
    (h : modelRootOf fs = modelRootOf gs) : fs = gs := by
  unfold modelRootOf at h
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
