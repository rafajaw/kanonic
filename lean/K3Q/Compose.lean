module

public import Mathlib.Tactic

/-!
# The token step and prefill (§6.0, §9)

A layer is `f : α → σ → α × σ`: a vector and that layer's state in, the next
vector and state out. A model is a list of layers with one state each.

`tokenMajor` runs one token at a time (the normative order); `layerMajor` runs
one layer at a time over the whole chunk (the chunkwise order). The structural
lemmas prove §9's premise — a layer advances its state exactly once per token
and its output depends only on the token and that state.
-/

public section

namespace K3Q

variable {α σ : Type}

/-- One layer over a chunk, in token order. -/
@[expose] def layerChunk (f : α → σ → α × σ) : σ → List α → List α × σ
  | s, [] => ([], s)
  | s, x :: xs =>
      ((f x s).1 :: (layerChunk f (f x s).2 xs).1,
       (layerChunk f (f x s).2 xs).2)

/-- One token through all layers, threading the per-layer states. -/
@[expose] def tokenStep : List (α → σ → α × σ) → α → List σ → α × List σ
  | [], x, ss => (x, ss)
  | _ :: _, x, [] => (x, [])
  | f :: fs', x, s :: ss =>
      ((tokenStep fs' (f x s).1 ss).1,
       (f x s).2 :: (tokenStep fs' (f x s).1 ss).2)

/-- Token-major over a chunk: one token at a time, all layers. -/
@[expose] def tokenMajor (fs : List (α → σ → α × σ)) : List σ → List α → List α × List σ
  | ss, [] => ([], ss)
  | ss, x :: xs =>
      ((tokenStep fs x ss).1 :: (tokenMajor fs (tokenStep fs x ss).2 xs).1,
       (tokenMajor fs (tokenStep fs x ss).2 xs).2)

/-- Layer-major over a chunk: one layer at a time, all tokens. -/
@[expose] def layerMajor : List (α → σ → α × σ) → List σ → List α → List α × List σ
  | [], ss, xs => (xs, ss)
  | f :: fs', s :: ss, xs =>
      ((layerMajor fs' ss (layerChunk f s xs).1).1,
       (layerChunk f s xs).2 :: (layerMajor fs' ss (layerChunk f s xs).1).2)
  | _ :: _, [], xs => (xs, [])

/-! ## The structural facts -/

theorem layerChunk_fst_length (f : α → σ → α × σ) (s : σ) (xs : List α) :
    (layerChunk f s xs).1.length = xs.length := by
  induction xs generalizing s with
  | nil => simp [layerChunk]
  | cons x xs ih => simp [layerChunk, ih]

theorem tokenStep_snd_length : ∀ (fs : List (α → σ → α × σ)) (x : α) (ss : List σ),
    (tokenStep fs x ss).2.length = ss.length
  | [], x, ss => by simp [tokenStep]
  | _ :: _, x, [] => by simp [tokenStep]
  | f :: fs, x, s :: ss => by
      simp [tokenStep, tokenStep_snd_length fs (f x s).1 ss]

theorem tokenMajor_snd_length (fs : List (α → σ → α × σ)) (ss : List σ) (xs : List α) :
    (tokenMajor fs ss xs).2.length = ss.length := by
  induction xs generalizing ss with
  | nil => simp [tokenMajor]
  | cons x xs ih =>
      simp [tokenMajor, ih, tokenStep_snd_length]

theorem tokenMajor_fst_length (fs : List (α → σ → α × σ)) (ss : List σ) (xs : List α) :
    (tokenMajor fs ss xs).1.length = xs.length := by
  induction xs generalizing ss with
  | nil => simp [tokenMajor]
  | cons x xs ih => simp [tokenMajor, ih]

theorem layerMajor_fst_length (fs : List (α → σ → α × σ)) (ss : List σ) (xs : List α)
    (hlen : ss.length = fs.length) : (layerMajor fs ss xs).1.length = xs.length := by
  induction fs generalizing ss xs with
  | nil =>
      have : ss = [] := List.length_eq_zero_iff.mp (by simpa using hlen)
      subst this; simp [layerMajor]
  | cons f fs ih =>
      cases ss with
      | nil => simp at hlen
      | cons s ss =>
          have hlen' : ss.length = fs.length := by simpa using hlen
          simp only [layerMajor]
          rw [ih ss (layerChunk f s xs).1 hlen', layerChunk_fst_length]

/-- Processing a chunk token-major equals: the first token through every
layer, then the rest of the chunk. This is the recursion the layer-major order
must satisfy as well. -/
theorem tokenMajor_cons (f : α → σ → α × σ) (fs : List (α → σ → α × σ))
    (s : σ) (ss : List σ) (xs : List α) :
    tokenMajor (f :: fs) (s :: ss) xs =
      ((tokenMajor fs ss (layerChunk f s xs).1).1,
       (layerChunk f s xs).2 :: (tokenMajor fs ss (layerChunk f s xs).1).2) := by
  induction xs generalizing s ss with
  | nil => simp [tokenMajor, layerChunk]
  | cons x xs ih =>
      simp only [tokenMajor, tokenStep, layerChunk]
      rw [ih (s := (f x s).2) (ss := (tokenStep fs (f x s).1 ss).2)]

/-- No layers: the chunk passes through unchanged. -/
theorem tokenMajor_nil (xs : List α) :
    tokenMajor ([] : List (α → σ → α × σ)) [] xs = (xs, []) := by
  induction xs with
  | nil => simp [tokenMajor]
  | cons x xs ih => simp [tokenMajor, tokenStep, ih]

/-- §9: the chunkwise (layer-major) order computes the token-at-a-time order. -/
theorem layerMajor_eq_tokenMajor (fs : List (α → σ → α × σ)) :
    ∀ (ss : List σ) (xs : List α), ss.length = fs.length →
      layerMajor fs ss xs = tokenMajor fs ss xs := by
  induction fs with
  | nil =>
      intro ss xs hlen
      have hss : ss = [] := List.length_eq_zero_iff.mp (by simpa using hlen)
      subst hss
      simp [layerMajor, tokenMajor_nil]
  | cons f fs ih =>
      intro ss xs hlen
      cases ss with
      | nil => simp at hlen
      | cons s ss =>
          have hlen' : ss.length = fs.length := by simpa using hlen
          simp only [layerMajor]
          rw [tokenMajor_cons, ih ss (layerChunk f s xs).1 hlen']

end K3Q

end
