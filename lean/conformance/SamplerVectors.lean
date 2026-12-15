import K3Q.TopP
import K3Q.TextVectors

/-!
# Conformance: the sampled draw against `spec/sampler_vectors.txt`

Not part of the library, and it proves nothing: it EVALUATES the ChaCha20 block
(RFC 8439 §2.3, checked first against the RFC's own §2.3.2 block) and the Lean
definitions of §7.2's selection (`topPThreshold`, `drawOrder`, `keptLen`,
`drawIndex`, `pick`) on every record of the independent vectors
(`reference/sampler_vectors.py`, written from the spec text), and prints how many
differ. Run from `lean/`: `lake env lean conformance/SamplerVectors.lean`.

- `V sigma t top_p ehat u D theta kept Dp r token`: the full draw from `(σ, t)`;
- `R u top_p ehat D theta kept Dp r token`: the selection from a given `u`;
- `ehat` is `L:<list>` or `G:<seed>:<n>` (splitmix64, as the reference's `gen_ehat`).
-/

namespace K3Q.Conformance

open K3Q

/-! ## ChaCha20 (RFC 8439 §2.3) -/

def rotl (x : UInt32) (n : UInt32) : UInt32 := (x <<< n) ||| (x >>> (32 - n))

def quarter (s : Array UInt32) (a b c d : Nat) : Array UInt32 := Id.run do
  let mut s := s
  s := s.set! a (s[a]! + s[b]!); s := s.set! d (rotl (s[d]! ^^^ s[a]!) 16)
  s := s.set! c (s[c]! + s[d]!); s := s.set! b (rotl (s[b]! ^^^ s[c]!) 12)
  s := s.set! a (s[a]! + s[b]!); s := s.set! d (rotl (s[d]! ^^^ s[a]!) 8)
  s := s.set! c (s[c]! + s[d]!); s := s.set! b (rotl (s[b]! ^^^ s[c]!) 7)
  return s

def leWords (bs : List UInt8) : List UInt32 :=
  (List.range (bs.length / 4)).map fun i =>
    let b := fun k => (bs.getD (4 * i + k) 0).toUInt32
    b 0 ||| (b 1 <<< 8) ||| (b 2 <<< 16) ||| (b 3 <<< 24)

def chachaBlock (key : List UInt8) (counter : UInt32) (nonce : List UInt8) : Array UInt32 := Id.run do
  let init : Array UInt32 :=
    #[0x61707865, 0x3320646E, 0x79622D32, 0x6B206574] ++ (leWords key).toArray ++ #[counter] ++ (leWords nonce).toArray
  let mut s := init
  for _ in [0:10] do
    s := quarter s 0 4 8 12; s := quarter s 1 5 9 13; s := quarter s 2 6 10 14; s := quarter s 3 7 11 15
    s := quarter s 0 5 10 15; s := quarter s 1 6 11 12; s := quarter s 2 7 8 13; s := quarter s 3 4 9 14
  return (List.range 16).toArray.map fun i => s[i]! + init[i]!

def wordsLE (ws : Array UInt32) : List UInt8 :=
  ws.toList.flatMap fun (w : UInt32) =>
    [UInt32.toUInt8 w, UInt32.toUInt8 (w >>> 8), UInt32.toUInt8 (w >>> 16), UInt32.toUInt8 (w >>> 24)]

def hexDigit (c : Char) : Option Nat :=
  if '0' ≤ c ∧ c ≤ '9' then some (c.toNat - '0'.toNat)
  else if 'a' ≤ c ∧ c ≤ 'f' then some (c.toNat - 'a'.toNat + 10)
  else none

def hexBytes (s : String) : Option (List UInt8) :=
  let cs := s.toList
  (List.range (cs.length / 2)).mapM fun i => do
    let h ← hexDigit (cs.getD (2 * i) ' ')
    let l ← hexDigit (cs.getD (2 * i + 1) ' ')
    return (16 * h + l).toUInt8

/-- The draw's `u`: the first 8 bytes of block `t`, little-endian, key `σ`, nonce zero. Spec §7.2 requires the pass
below `2^32` (the block counter is 32 bits); `none` past it, where `toUInt32` would wrap to block 0. -/
def drawU (sigma : List UInt8) (t : Nat) : Option Nat :=
  if t < 2 ^ 32 then
    let b := chachaBlock sigma t.toUInt32 (List.replicate 12 0)
    some (b[0]!.toNat + b[1]!.toNat * 2 ^ 32)
  else none

/-! ## The reference's numerator generator -/

def splitmix64 (st : UInt64) : UInt64 × UInt64 :=
  let st := st + 0x9E3779B97F4A7C15
  let z := st
  let z := (z ^^^ (z >>> 30)) * 0xBF58476D1CE4E5B9
  let z := (z ^^^ (z >>> 27)) * 0x94D049BB133111EB
  (st, z ^^^ (z >>> 31))

def genEhat (seed n : Nat) : List Nat := Id.run do
  let mut st : UInt64 := seed.toUInt64
  let mut out : Array Nat := #[]
  for _ in [0:n] do
    let (st', z) := splitmix64 st
    st := st'
    out := out.push (if z &&& 7 == 0 then 0 else ((z >>> 48) &&& 0xFFFF).toNat)
  return (out.set! (seed % n) 65535).toList

def parseEhat (s : String) : Option (List Nat) :=
  match s.splitOn ":" with
  | ["L", l] => (l.splitOn ",").mapM String.toNat?
  | ["G", seed, n] => do return genEhat (← seed.toNat?) (← n.toNat?)
  | _ => none

/-! ## The selection, from the Lean definitions -/

/-- `(D, θ, kept, D', r, token)` for numerators `e`, `top_p_q16` and `u`. -/
def select (e : List Nat) (topP u : Nat) : Nat × Int × Nat × Nat × Nat × Nat :=
  let D := e.sum
  let θ := topPThreshold topP D
  let a := e.toArray
  -- `drawOrder e`, evaluated through the array (`drawOrder_eq_array`: the same list)
  let order := (List.range e.length).mergeSort (orderLeA a)
  let vals := order.map fun i => a.getD i 0
  let kept := keptLen vals θ.toNat
  let Dp := (vals.take kept).sum
  let r := drawIndex u Dp
  (D, θ, kept, Dp, r, order.getD (pick (vals.take kept) r) 0)

def checkLine (line : String) : Option String :=
  let f := vectorFields line
  let want (xs : List String) : Option (List Int) := xs.mapM String.toInt?
  match f with
  | ["V", sig, t, tp, eh, u, D, th, kept, Dp, r, tok] =>
    match hexBytes sig, t.toNat?, tp.toNat?, parseEhat eh, u.toNat?, want [D, th, kept, Dp, r, tok] with
    | some sigma, some t, some tp, some e, some u, some w =>
      match drawU sigma t with
      | none => some s!"V: a pass of {t} is past the 32-bit block counter"
      | some u' =>
        let (D', th', kept', Dp', r', tok') := select e tp u'
        let got : List Int := [D', th', kept', Dp', r', tok']
        if u' == u && got == w then none else some s!"V differs: u {u'} vs {u}; got {got}, want {w}"
    | _, _, _, _, _, _ => some s!"unparsable: {line.take 80}"
  | ["R", u, tp, eh, D, th, kept, Dp, r, tok] =>
    match u.toNat?, tp.toNat?, parseEhat eh, want [D, th, kept, Dp, r, tok] with
    | some u, some tp, some e, some w =>
      let (D', th', kept', Dp', r', tok') := select e tp u
      let got : List Int := [D', th', kept', Dp', r', tok']
      if got == w then none else some s!"R differs: got {got}, want {w}"
    | _, _, _, _ => some s!"unparsable: {line.take 80}"
  | _ => some s!"unparsable: {line.take 80}"

/-- RFC 8439 §2.3.2: key 00..1f, nonce 00:00:00:09:00:00:00:4a:00:00:00:00, counter 1. -/
def rfc232 : Bool :=
  let key := (List.range 32).map Nat.toUInt8
  let nonce := hexBytes "000000090000004a00000000"
  let want := hexBytes ("10f1e7e4d13b5915500fdd1fa32071c4c7d1f4c733c068030422aa9ac3d46c4e" ++
    "d2826446079faa0914c2d705d98b02a2b5129cd1de164eb9cbd083e8a2503c4e")
  match nonce, want with
  | some n, some w => wordsLE (chachaBlock key 1 n) == w
  | _, _ => false

/-- A family's verdict: printed, and counted as a FAILURE when any record differs or `n ≠ expected`, so the run
exits nonzero. -/
def verdict (fails : IO.Ref Nat) (line : String) (expected n bad : Nat) : IO Unit := do
  IO.println line
  if bad ≠ 0 ∨ n ≠ expected then fails.modify (· + 1)

#eval show IO Unit from do
  let fails ← IO.mkRef 0
  verdict fails s!"CHACHA20_RFC8439_2_3_2: {if rfc232 then "EQUAL" else "DIFFERS"}" 1 1 ((if rfc232 then 0 else 1))
  let text ← IO.FS.readFile "../spec/sampler_vectors.txt"
  let mut nv := 0
  let mut bv := 0
  let mut nr := 0
  let mut br := 0
  let mut nt := 0
  let mut nn := 0
  let mut malformed := 0
  let mut ln := 0
  for line in text.splitOn "\n" do
    ln := ln + 1
    match vectorFields line with
    | ["V", _, _, _, _, _, _, _, _, _, _, _] =>
      nv := nv + 1
      match checkLine line with
      | none => pure ()
      | some msg => bv := bv + 1; if bv ≤ 5 then IO.println (vectorDiag "sampler_vectors.txt" ln "V" msg)
    | ["R", _, _, _, _, _, _, _, _, _] =>
      nr := nr + 1
      match checkLine line with
      | none => pure ()
      | some msg => br := br + 1; if br ≤ 5 then IO.println (vectorDiag "sampler_vectors.txt" ln "R" msg)
    | ["T", _, _, _, _, _, _, _, _] => nt := nt + 1
    | ["N", _] => nn := nn + 1
    | ts =>
      let tag := ts.headD ""
      if vectorBlankOrComment line then pure ()
      else
        malformed := malformed + 1
        if malformed ≤ 5 then IO.println (vectorDiag "sampler_vectors.txt" ln tag s!"malformed: {line.take 80}")
  verdict fails s!"SAMPLER_V_VECTORS: {nv} records, {bv} differ" 635 (nv) (bv)
  verdict fails s!"SAMPLER_R_VECTORS: {nr} records, {br} differ" 100 (nr) (br)
  verdict fails s!"SAMPLER_T_INVENTORY: {nt} records" 324 (nt) 0
  verdict fails s!"SAMPLER_N_INVENTORY: {nn} records" 3 (nn) 0
  if malformed ≠ 0 then fails.modify (· + 1)
  let f ← fails.get
  if f ≠ 0 then throw (IO.userError s!"{f} famil(ies) differ or read no record")

end K3Q.Conformance
