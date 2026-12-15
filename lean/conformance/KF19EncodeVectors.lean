import K3Q.Encoder
import K3Q.TextVectors

/-!
# Conformance: the KF19 encoder against `spec/kf19_vectors.txt`

Not part of the library, and it proves nothing: it EVALUATES `encodeKF19`
(`K3Q/Encoder.lean`) on every `I v g b w` record of the independent vectors
(`reference/kf19_vectors.py`, an exact-rational encoder written from the format text)
and prints how many differ: the value `v·2^g` encoded onto base `b` is the canonical
wide value `w = m·2^x`, or `SAT+` / `SAT-` for the rail (Lean's `none`); and every
`D n d k w` record by `encodeKF19Div` (`kf19_encode_div`, the exact quotient `n·2^k/d`). Run from `lean/`: `lake env lean conformance/KF19EncodeVectors.lean`.
-/

namespace K3Q.Conformance

open K3Q

def checkW (tag : String) (v : Int) (got : Option (Int × Nat)) (w : String) : Option String :=
  match w, got with
  | "SAT+", none => if 0 < v then none else some s!"{tag}: rail, but the value ≤ 0"
  | "SAT-", none => if v < 0 then none else some s!"{tag}: rail, but the value ≥ 0"
  | _, some (m, x) =>
    match w.toInt? with
    | some wi => if m * (2 : Int) ^ x == wi then none else some s!"{tag}: got {m}·2^{x}, want {wi}"
    | none => some s!"{tag}: got {m}·2^{x}, want {w}"
  | _, none => some s!"{tag}: got the rail, want {w}"

/-- A family's verdict: printed, and counted as a FAILURE when any record differs or `n ≠ expected`, so the run
exits nonzero. -/
def verdict (fails : IO.Ref Nat) (line : String) (expected n bad : Nat) : IO Unit := do
  IO.println line
  if bad ≠ 0 ∨ n ≠ expected then fails.modify (· + 1)

#eval show IO Unit from do
  let fails ← IO.mkRef 0
  let text ← IO.FS.readFile "../spec/kf19_vectors.txt"
  let mut n := 0
  let mut d := 0
  let mut ibad := 0
  let mut dbad := 0
  -- The rail's stored VALUE, not only "no exponent fits": §2.5's ±(2^15 − 1)·2^7.
  let mut rail := 0
  let mut railBad := 0
  let mut malformed := 0
  let mut ln := 0
  for line in text.splitOn "\n" do
    ln := ln + 1
    match vectorFields line with
    | ["I", v, g, b, w] =>
      n := n + 1
      match v.toInt?, g.toInt?, b.toInt? with
      | some v, some g, some b =>
        match checkW s!"I {v} {g} {b}" v (encodeKF19 v g b) w with
        | none => pure ()
        | some msg => ibad := ibad + 1; if ibad ≤ 5 then IO.println msg
        if w == "SAT+" || w == "SAT-" then
          rail := rail + 1
          if storeKF19 v g b != (if w == "SAT+" then 4194176 else -4194176) then railBad := railBad + 1
      | _, _, _ => ibad := ibad + 1; if ibad ≤ 5 then IO.println (vectorDiag "kf19_vectors.txt" ln "I" s!"unparsable record: {line.take 80}")
    | ["D", nn, dd, kk, w] =>
      d := d + 1
      match nn.toInt?, dd.toInt?, kk.toInt? with
      | some nv, some dv, some kv =>
        match checkW s!"D {nv} {dv} {kv}" nv (encodeKF19Div nv dv kv) w with
        | none => pure ()
        | some msg => dbad := dbad + 1; if dbad ≤ 5 then IO.println msg
        if w == "SAT+" || w == "SAT-" then
          rail := rail + 1
          if storeKF19Div nv dv kv != (if w == "SAT+" then 4194176 else -4194176) then railBad := railBad + 1
      | _, _, _ => dbad := dbad + 1; if dbad ≤ 5 then IO.println (vectorDiag "kf19_vectors.txt" ln "D" s!"unparsable record: {line.take 80}")
    | ts =>
      let tag := ts.headD ""
      if vectorBlankOrComment line then pure ()
      else
        malformed := malformed + 1
        if malformed ≤ 5 then IO.println (vectorDiag "kf19_vectors.txt" ln tag s!"malformed: {line.take 80}")
  if malformed ≠ 0 then fails.modify (· + 1)
  verdict fails s!"KF19_I_VECTORS: {n} I records, {ibad} differ" 44238 (n) (ibad)
  verdict fails s!"KF19_D_VECTORS: {d} D records, {dbad} differ" 40000 (d) (dbad)
  verdict fails s!"KF19_RAIL: {rail} rail records, {railBad} whose stored value is not ±(2^15 − 1)·2^7 (storeKF19)" 4098 (rail) (railBad)
  let f ← fails.get
  if f ≠ 0 then throw (IO.userError s!"{f} famil(ies) differ or read no record")

end K3Q.Conformance
