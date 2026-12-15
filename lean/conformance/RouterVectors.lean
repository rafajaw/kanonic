import K3Q.MoE
import K3Q.TextVectors

/-!
# Conformance: the MoE router against `spec/router_vectors.txt`

Not part of the library, and it proves nothing about the machine: it EVALUATES the
Lean definitions on every record of the independent vectors (`reference/router_vectors.py`,
written from the text; `L_sig` read from `spec/luts/L_sig.bin` as data) and prints how
many differ. Run from `lean/`: `lake env lean conformance/RouterVectors.lean`.

- `C dot grid q clamped r`: `q = regrid(dot, grid, −9)` before the clamp, the clamp
  flag, and `r = routerScore` (the library's score, over the one-term row `[dot]·[1]`);
- `B q e_row bias`: `b̂ = routerBias(q, e_row)` (`regrid` to Q1.15, §6.6 step 2);
- `T k renorm r b sel w`: the selection `moeSel r b k` in rank order (`dsaRank`) and the
  weights `moeWeights` of the selected scores; `r` and `b` are literal (`L:`) or the
  reference's splitmix64 generator (`G:seed:n:mode`).

Up to 64 experts the records evaluate the library's `moeSel` itself; `moeBiased` reads
`r` and `b` by list index (linear), so the larger cases (the 896-expert ones) evaluate
`dsaSel` on an array-backed function, proved here equal to `moeBiased` (`biasedArr_eq`).
**A run counts only with exit 0**: the bridge theorem is part of it.
-/

namespace K3Q.Conformance

open K3Q

def sigTabOf (b : ByteArray) : Table := fun i =>
  ((b.get! (2 * i)).toNat + 256 * (b.get! (2 * i + 1)).toNat : Nat)

/-- `moeBiased`, array-backed. -/
def biasedArr (r b : Array Int) : Nat → Int := fun i => (r[i]?).getD 0 + (b[i]?).getD 0

theorem biasedArr_eq (r b : List Int) : biasedArr r.toArray b.toArray = moeBiased r b := by
  funext i
  simp [biasedArr, moeBiased]

def M64 : Nat := 2 ^ 64

def splitmix64 (st : Nat) : Nat × Nat :=
  let st := (st + 0x9E3779B97F4A7C15) % M64
  let z := st
  let z := ((z ^^^ (z >>> 30)) * 0xBF58476D1CE4E5B9) % M64
  let z := ((z ^^^ (z >>> 27)) * 0x94D049BB133111EB) % M64
  (st, z ^^^ (z >>> 31))

def gen (seed n mode : Nat) : List Int := Id.run do
  let mut st := seed % M64
  let mut out : Array Int := #[]
  for _ in [0:n] do
    let (st', z) := splitmix64 st
    st := st'
    let v : Int := match mode with
      | 0 => (z >>> 49 : Nat)
      | 1 => ((z >>> 61) <<< 12 : Nat)
      | 2 => if z % 4 ≠ 0 then 0 else (z >>> 49 : Nat)
      | 3 => ((z >>> 52 : Nat) : Int) - 2048
      | _ => 0
    out := out.push v
  return out.toList

def intList (s : String) : Option (List Int) := if s = "" then some [] else (s.splitOn ",").mapM String.toInt?

def spec (s : String) : Option (List Int) :=
  match s.splitOn ":" with
  | ["L", xs] => intList xs
  | ["G", seed, n, mode] =>
    match seed.toNat?, n.toNat?, mode.toNat? with
    | some a, some b, some c => some (gen a b c)
    | _, _, _ => none
  | _ => none

def checkC (sig : Table) (dot grid q cl r : Int) : Option String :=
  let q' := regrid dot grid (-9)
  let cl' : Int := if clamp q' (-32768) 32767 = q' then 0 else 1
  let r' := routerScore sig [dot] [1] grid
  if (q', cl', r') == (q, cl, r) then none else some s!"C {dot} {grid}: got {(q', cl', r')}, want {(q, cl, r)}"

def checkT (k : Nat) (renorm : Bool) (r b : List Int) (sel w : List Int) : Option String :=
  -- up to 64 experts: the library's own `moeSel` / `moeBiased`; above, the array-backed twin (`biasedArr_eq`)
  let f := if r.length ≤ 64 then moeBiased r b else biasedArr r.toArray b.toArray
  let n := r.length
  let chosen := (if r.length ≤ 64 then moeSel r b k else dsaSel f n k).sort (· ≤ ·)
  let ranked := chosen.mergeSort (fun i j => dsaRank f n i ≤ dsaRank f n j)
  let rArr := r.toArray
  let ws := moeWeights (ranked.map fun i => (rArr[i]?).getD 0) renorm
  if ranked.map (fun i => (i : Int)) == sel && ws == w then none
  else some s!"T k {k} n {n}: got sel {ranked.take 8} w {ws.take 8}, want {sel.take 8} {w.take 8}"

/-- A family's verdict: printed, and counted as a FAILURE when any record differs or `n ≠ expected`, so the run
exits nonzero. -/
def verdict (fails : IO.Ref Nat) (line : String) (expected n bad : Nat) : IO Unit := do
  IO.println line
  if bad ≠ 0 ∨ n ≠ expected then fails.modify (· + 1)

#eval show IO Unit from do
  let fails ← IO.mkRef 0
  let sigB ← IO.FS.readBinFile "../spec/luts/L_sig.bin"
  if sigB.size != 131072 then throw (IO.userError "L_sig.bin")
  let sig := sigTabOf sigB
  let text ← IO.FS.readFile "../spec/router_vectors.txt"
  let mut c := 0
  let mut cb := 0
  let mut bn := 0
  let mut bb := 0
  let mut t := 0
  let mut tb := 0
  let mut small := 0
  let mut malformed := 0
  let mut ln := 0
  for line in text.splitOn "\n" do
    ln := ln + 1
    match vectorFields line with
    | ["C", dot, grid, q, cl, r] =>
      c := c + 1
      match dot.toInt?, grid.toInt?, q.toInt?, cl.toInt?, r.toInt? with
      | some a, some g, some q, some l, some r =>
        match checkC sig a g q l r with
        | none => pure ()
        | some m => cb := cb + 1; if cb ≤ 3 then IO.println (vectorDiag "router_vectors.txt" ln "C" m)
      | _, _, _, _, _ => cb := cb + 1; if cb ≤ 3 then IO.println (vectorDiag "router_vectors.txt" ln "C" s!"unparsable record: {line.take 80}")
    | ["B", q, e, bias] =>
      bn := bn + 1
      match q.toInt?, e.toInt?, bias.toInt? with
      | some q, some e, some bias => if routerBias q e != bias then bb := bb + 1
      | _, _, _ => bb := bb + 1; if bb ≤ 3 then IO.println (vectorDiag "router_vectors.txt" ln "B" s!"unparsable record: {line.take 80}")
    | ["T", k, rn, rs, bs, sel, w] =>
      t := t + 1
      -- The flag is exactly `0` or `1`; any other text is a parse failure, not "false".
      let renorm? : Option Bool := match rn with | "0" => some false | "1" => some true | _ => none
      match k.toNat?, renorm?, spec rs, spec bs, intList sel, intList w with
      | some k, some renorm, some r, some b, some sel, some w =>
        if r.length ≤ 64 then small := small + 1
        match checkT k renorm r b sel w with
        | none => pure ()
        | some m => tb := tb + 1; if tb ≤ 3 then IO.println (vectorDiag "router_vectors.txt" ln "T" m)
      | _, _, _, _, _, _ => tb := tb + 1; if tb ≤ 3 then IO.println (vectorDiag "router_vectors.txt" ln "T" s!"unparsable record: {line.take 100}")
    | ts =>
      let tag := ts.headD ""
      if vectorBlankOrComment line then pure ()
      else
        malformed := malformed + 1
        if malformed ≤ 5 then IO.println (vectorDiag "router_vectors.txt" ln tag s!"malformed: {line.take 80}")
  if malformed ≠ 0 then fails.modify (· + 1)
  verdict fails s!"ROUTER_C_VECTORS: {c} records, {cb} differ" 510 (c) (cb)
  verdict fails s!"ROUTER_B_VECTORS: {bn} records, {bb} differ (routerBias)" 260 (bn) (bb)
  verdict fails s!"ROUTER_T_VECTORS: {t} records, {tb} differ ({small} through moeSel itself)" 518 (t) (tb)
  -- The small-`moeSel` partition has its own literal check and its own diagnostic.
  if small ≠ 510 then do
    fails.modify (· + 1)
    IO.println s!"ROUTER_T_SMALL_SELECTIONS: expected 510, observed {small}"
  let f ← fails.get
  if f ≠ 0 then throw (IO.userError s!"{f} famil(ies) differ or read no record")

end K3Q.Conformance
