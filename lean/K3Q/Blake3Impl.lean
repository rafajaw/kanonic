module

public import Mathlib.Tactic

/-!
# A computable BLAKE3 (hash mode), for EVALUATION only

The library models the hash as an opaque `blake3` (`K3Q/Tree.lean`): every theorem
takes its injectivity as a hypothesis, and no proof ever unfolds it. This file is a
plain implementation of BLAKE3's hash mode from the BLAKE3 specification (the
compression function's seven rounds, 1024-byte chunks of 64-byte blocks, the binary
tree of chaining values whose left subtree holds the largest power of two of chunks
leaving at least one for the right, the ROOT flag on the root node), attached to the
opaque by `@[implemented_by]` so that the conformance files can EVALUATE the
library's commitment definitions on the vectors. It is checked first against the
BLAKE3 team's official test vectors (`conformance/Blake3Vectors.lean`). It proves
nothing and nothing proved depends on it.
-/

public section

namespace K3Q.Blake3Impl

def IV : Array UInt32 :=
  #[0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19]

def PERM : Array Nat := #[2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8]

def CHUNK_START : UInt32 := 1
def CHUNK_END : UInt32 := 2
def PARENT : UInt32 := 4
def ROOT : UInt32 := 8

def rotr (x : UInt32) (n : UInt32) : UInt32 := (x >>> n) ||| (x <<< (32 - n))

def g (s : Array UInt32) (a b c d : Nat) (x y : UInt32) : Array UInt32 := Id.run do
  let mut s := s
  s := s.set! a (s[a]! + s[b]! + x)
  s := s.set! d (rotr (s[d]! ^^^ s[a]!) 16)
  s := s.set! c (s[c]! + s[d]!)
  s := s.set! b (rotr (s[b]! ^^^ s[c]!) 12)
  s := s.set! a (s[a]! + s[b]! + y)
  s := s.set! d (rotr (s[d]! ^^^ s[a]!) 8)
  s := s.set! c (s[c]! + s[d]!)
  s := s.set! b (rotr (s[b]! ^^^ s[c]!) 7)
  return s

def round (s m : Array UInt32) : Array UInt32 :=
  let s := g s 0 4 8 12 m[0]! m[1]!
  let s := g s 1 5 9 13 m[2]! m[3]!
  let s := g s 2 6 10 14 m[4]! m[5]!
  let s := g s 3 7 11 15 m[6]! m[7]!
  let s := g s 0 5 10 15 m[8]! m[9]!
  let s := g s 1 6 11 12 m[10]! m[11]!
  let s := g s 2 7 8 13 m[12]! m[13]!
  g s 3 4 9 14 m[14]! m[15]!

def permute (m : Array UInt32) : Array UInt32 := PERM.map fun i => m[i]!

/-- The compression function's first eight output words (the chaining value, or the
root output's first 32 bytes). -/
def compress (cv m : Array UInt32) (counter : Nat) (blen flags : UInt32) : Array UInt32 := Id.run do
  let mut s := cv ++ #[IV[0]!, IV[1]!, IV[2]!, IV[3]!, (counter % 2 ^ 32).toUInt32,
    (counter / 2 ^ 32 % 2 ^ 32).toUInt32, blen, flags]
  let mut m := m
  for i in [0:7] do
    s := round s m
    if i < 6 then m := permute m
  return (Array.range 8).map fun i => s[i]! ^^^ s[i + 8]!

/-- Sixteen little-endian words from the bytes `[off, off + len)` (`len ≤ 64`), zero-padded. -/
def blockWords (bs : ByteArray) (off len : Nat) : Array UInt32 :=
  (Array.range 16).map fun i =>
    let b (k : Nat) : UInt32 := if 4 * i + k < len then (bs.get! (off + 4 * i + k)).toUInt32 else 0
    b 0 ||| (b 1 <<< 8) ||| (b 2 <<< 16) ||| (b 3 <<< 24)

/-- A chunk's chaining value (or, with `rootFlag = ROOT`, the root output of a one-chunk input):
the bytes `[start, start + len)`, `len ≤ 1024`, chunk counter `ctr`. -/
def chunkOut (bs : ByteArray) (start len ctr : Nat) (rootFlag : UInt32) : Array UInt32 := Id.run do
  let nb := max 1 ((len + 63) / 64)
  let mut cv := IV
  for j in [0:nb] do
    let blen := min 64 (len - 64 * j)
    let flags := (if j = 0 then CHUNK_START else 0) ||| (if j + 1 = nb then CHUNK_END ||| rootFlag else 0)
    cv := compress cv (blockWords bs (start + 64 * j) blen) ctr blen.toUInt32 flags
  return cv

/-- The largest power of two strictly below `n` (`n ≥ 2`): the left subtree's chunks. -/
def leftChunks (n : Nat) : Nat := 2 ^ Nat.log2 (n - 1)

/-- The chaining value of the subtree over chunks `[c0, c0 + n)`. -/
def subtreeCV (bs : ByteArray) (L : Nat) : (fuel c0 n : Nat) → Array UInt32
  | 0, _, _ => IV
  | fuel + 1, c0, n =>
    if n ≤ 1 then chunkOut bs (1024 * c0) (min 1024 (L - 1024 * c0)) c0 0
    else
      let l := leftChunks n
      compress IV (subtreeCV bs L fuel c0 l ++ subtreeCV bs L fuel (c0 + l) (n - l)) 0 64 PARENT

/-- BLAKE3's 32-byte hash of `bs`. -/
def hashBytes (bs : ByteArray) : List UInt8 :=
  let L := bs.size
  let n := max 1 ((L + 1023) / 1024)
  let out :=
    if n = 1 then chunkOut bs 0 L 0 ROOT
    else
      let l := leftChunks n
      compress IV (subtreeCV bs L 64 0 l ++ subtreeCV bs L 64 l (n - l)) 0 64 (PARENT ||| ROOT)
  out.toList.flatMap fun (w : UInt32) => [w.toUInt8, (w >>> 8).toUInt8, (w >>> 16).toUInt8, (w >>> 24).toUInt8]

def hash (bs : List UInt8) : List UInt8 := hashBytes ⟨bs.toArray⟩


/-! ## Verified slices (§3.5: a byte range opens against its file's hash)

The bytes of the 1,024-byte chunks covering the range and the sibling chaining values,
in pre-order. Evaluation only, like the rest of this file. -/

def cvBytes (cv : Array UInt32) : List UInt8 :=
  cv.toList.flatMap fun (w : UInt32) => [w.toUInt8, (w >>> 8).toUInt8, (w >>> 16).toUInt8, (w >>> 24).toUInt8]

def cvWords (b : List UInt8) : Array UInt32 :=
  (Array.range 8).map fun i =>
    let g (k : Nat) : UInt32 := (b.getD (4 * i + k) 0).toUInt32
    g 0 ||| (g 1 <<< 8) ||| (g 2 <<< 16) ||| (g 3 <<< 24)

/-- `open_slice`: the covering chunks' byte range and the sibling chaining values. -/
def openSlice (bs : ByteArray) (start len : Nat) : Nat × Nat × List (List UInt8) :=
  let L := bs.size
  let n := max 1 ((L + 1023) / 1024)
  let first := start / 1024
  let last := (start + len - 1) / 1024
  let rec walk : (fuel lo m : Nat) → List (List UInt8)
    | 0, _, _ => []
    | f + 1, lo, m =>
      if first ≤ lo ∧ lo + m ≤ last + 1 then []
      else if lo + m ≤ first ∨ last < lo then [cvBytes (subtreeCV bs L 64 lo m)]
      else
        let l := leftChunks m
        walk f lo l ++ walk f (lo + l) (m - l)
  (first * 1024, min ((last + 1) * 1024) L, walk 64 0 n)

/-- `verify_slice`: the range's bytes if `covered` and `cvs` open it against `fileHash`. -/
def verifySlice (fileHash : List UInt8) (total start len : Nat) (covered : List UInt8)
    (cvs : List (List UInt8)) : Option (List UInt8) := Id.run do
  if total = 0 ∨ len = 0 ∨ total < start + len then return none
  let first := start / 1024
  let last := (start + len - 1) / 1024
  if covered.length ≠ min ((last + 1) * 1024) total - first * 1024 then return none
  let n := (total + 1023) / 1024
  -- the file as far as the covered chunks go (other bytes are never read)
  let full : ByteArray := ⟨(List.replicate (first * 1024) (0 : UInt8) ++ covered).toArray⟩
  let rec cvOf : (fuel lo m : Nat) → List (List UInt8) → Option (Array UInt32 × List (List UInt8))
    | 0, _, _, _ => none
    | f + 1, lo, m, q =>
      if first ≤ lo ∧ lo + m ≤ last + 1 then some (subtreeCV full total 64 lo m, q)
      else if lo + m ≤ first ∨ last < lo then
        match q with
        | [] => none
        | c :: rest => some (cvWords c, rest)
      else
        let l := leftChunks m
        match cvOf f lo l q with
        | none => none
        | some (a, q1) =>
          match cvOf f (lo + l) (m - l) q1 with
          | none => none
          | some (b, q2) => some (compress IV (a ++ b) 0 64 PARENT, q2)
  let rootOut : Option (Array UInt32 × List (List UInt8)) :=
    if n = 1 then some (chunkOut full 0 total 0 ROOT, cvs)
    else
      let l := leftChunks n
      match cvOf 64 0 l cvs with
      | none => none
      | some (a, q1) =>
        match cvOf 64 l (n - l) q1 with
        | none => none
        | some (b, q2) => some (compress IV (a ++ b) 0 64 (PARENT ||| ROOT), q2)
  match rootOut with
  | some (root, []) =>
    if cvBytes root == fileHash then
      let off := start - first * 1024
      return some ((covered.drop off).take len)
    else return none
  | _ => return none

end K3Q.Blake3Impl

end
