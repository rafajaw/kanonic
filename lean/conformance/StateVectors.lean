import Lean.Data.Json
import K3Q.StateConverse
import K3Q.StateRootOf
import K3Q.TextVectors

/-!
# Conformance: the state's bytes (§8.2) against `spec/state_vectors.json`'s states

Not part of the library, and it proves nothing: it EVALUATES `parseState` and
`serializeState` (`K3Q/StateParse.lean`, `K3Q/StateBytes.lean`) on each of the 60
states of the independent vectors (`reference/state_vectors.py`), under the shape
their fields give, and each state's refused variants (`bad`), and each state's ROOT
through `stateRootOf` (`K3Q/StateRootOf.lean`) on the parsed bytes. Run from `lean/`:
`lake env lean conformance/StateVectors.lean`. It checks §8.2's order: a model of the
state's bytes in the per-layer leaf-value order reads back 0 of the 51 states with KDA
layers.
-/

namespace K3Q.Conformance

open K3Q Lean

def hexDigit (c : Char) : Option Nat :=
  if '0' ≤ c ∧ c ≤ '9' then some (c.toNat - '0'.toNat)
  else if 'a' ≤ c ∧ c ≤ 'f' then some (c.toNat - 'a'.toNat + 10)
  else none

def hexBytes (s : String) : Option (List UInt8) :=
  if s.length % 2 ≠ 0 then none else
  let cs := s.toList
  (List.range (cs.length / 2)).mapM fun i => do
    let h ← hexDigit (cs.getD (2 * i) ' ')
    let l ← hexDigit (cs.getD (2 * i + 1) ' ')
    return (16 * h + l).toUInt8

/-- The shape the state's fields give: per KDA layer `heads·hd²` entries of `S` and nine
windows of `heads·hd`; per MLA layer its rows (`c_kv`, `k_rot`, and `idx_k` when present). -/
def shapeOf (j : Json) : Except String StateShape := do
  let heads ← j.getObjValAs? Nat "heads"
  let hd ← j.getObjValAs? Nat "head_dim"
  let kinds ← j.getObjValAs? (Array Bool) "layer_is_kda"
  let ckv ← j.getObjValAs? Nat "mla_ckv"
  let krot ← j.getObjValAs? Nat "mla_krot"
  let idxk ← j.getObjValAs? Nat "mla_idx_k"
  let mla ← j.getObjValAs? (Array Json) "mla"
  let nk := (kinds.toList.filter id).length
  let row := if idxk = 0 then [ckv, krot] else [ckv, krot, idxk]
  -- an MLA layer's cached positions are its own rows (NOT the position counter, which the vectors push to 2^64 − 1)
  let mlaShapes ← mla.toList.mapM fun l => do
    let rows ← l.getObjValAs? (Array Json) "c_kv"
    return (List.replicate rows.size row).flatten
  return ⟨List.replicate nk (heads * hd * hd, List.replicate 9 (heads * hd)), mlaShapes⟩

/-- The named layout the state's fields give: the KDA widths as `shapeOf`, each MLA layer's `c_kv`/`k_rot`,
its row count, and its indexer (the declared head count and key width) when the file carries one. -/
def layoutOf (j : Json) : Except String StateLayout := do
  let heads ← j.getObjValAs? Nat "heads"
  let hd ← j.getObjValAs? Nat "head_dim"
  let kinds ← j.getObjValAs? (Array Bool) "layer_is_kda"
  let ckv ← j.getObjValAs? Nat "mla_ckv"
  let krot ← j.getObjValAs? Nat "mla_krot"
  let idxk ← j.getObjValAs? Nat "mla_idx_k"
  let indexHeads ← match idxk with
    | 0 => pure 0
    | _ => j.getObjValAs? Nat "index_heads"
  let mla ← j.getObjValAs? (Array Json) "mla"
  let nk := (kinds.toList.filter id).length
  let mlaLayouts ← mla.toList.mapM fun l => do
    let rows ← l.getObjValAs? (Array Json) "c_kv"
    let indexer := if idxk = 0 then none else some (indexHeads, idxk)
    match MlaLayerLayout.make ckv krot rows.size indexer with
    | some x => pure x
    | none => throw "StateVectors: the layout's active indexer has a zero head count or key width"
  return ⟨List.replicate nk (heads * hd * hd, List.replicate 9 (heads * hd)), mlaLayouts⟩

/-- The flat checked view, as a test adapter: a flat shape and a SEPARATELY supplied `(H, d)`. It is the
logic the controls compare against; the library's checked entry point does not have this signature. -/
def oldChecked (sh : StateShape) (H d : Nat) (bs : List UInt8) : Option StateBytes :=
  match parseState sh bs with
  | none => none
  | some st => if st.mla.all (fun l => areKeysInDomain H d 0 l.cache) then some st else none

/-- A flat shape for the flat adapter: one MLA layer of `rows` rows, two or three parts each. -/
def flatShape (cKv kRot rows : Nat) (indexed : Bool) : StateShape :=
  { kda := [], mla := [ (List.replicate rows (if indexed then [cKv, kRot, 128] else [cKv, kRot])).flatten ] }

/-- The named layout for the Lean-only controls: one MLA layer, no KDA layers. -/
def mlaLayout (cKv kRot rows : Nat) (indexer : Option (Nat × Nat)) : StateLayout :=
  { kda := [], mla := [{ cKv := cKv, kRot := kRot, rows := rows, indexer := indexer }] }

/-- A one-MLA-layer state for the controls (the bytes are `serializeState`'s). -/
def mlaState (cache : List (List (Int × Nat))) : StateBytes := ⟨0, [], [⟨cache⟩]⟩

/-- A family's verdict: printed, and counted as a FAILURE when any record differs or `n ≠ expected`, so the run
exits nonzero. -/
def verdict (fails : IO.Ref Nat) (line : String) (expected n bad : Nat) : IO Unit := do
  IO.println line
  if bad ≠ 0 ∨ n ≠ expected then fails.modify (· + 1)

#eval show IO Unit from do
  let fails ← IO.mkRef 0
  let d ← IO.ofExcept (Json.parse (← IO.FS.readFile "../spec/state_vectors.json"))
  let states ← IO.ofExcept (d.getObjValAs? (Array Json) "states")
  let mut withKda := 0
  let mut badKda := 0
  let mut noKda := 0
  let mut badNo := 0
  let mut refusedOk := 0
  let mut refusedAll := 0
  for s in states do
    let sh ← IO.ofExcept (shapeOf s)
    let some bs := hexBytes (← IO.ofExcept (s.getObjValAs? String "hex")) | throw (IO.userError "hex")
    let ok := match parseState sh bs with
      | some st => serializeState st == bs
      | none => false
    if sh.kda.isEmpty then
      noKda := noKda + 1
      if !ok then badNo := badNo + 1
    else
      withKda := withKda + 1
      if !ok then badKda := badKda + 1
    for b in ← IO.ofExcept (s.getObjValAs? (Array String) "bad") do
      refusedAll := refusedAll + 1
      match hexBytes b with
      | some bb => if (parseState sh bb).isNone then refusedOk := refusedOk + 1
      | none => pure ()
  verdict fails s!"STATE_BYTES without KDA layers: {noKda} states, {badNo} not parsed back to themselves" 9 (noKda) (badNo)
  verdict fails s!"STATE_BYTES with KDA layers: {withKda} states, {badKda} not parsed back to themselves" 51 (withKda) (badKda)
  verdict fails s!"STATE_BAD: {refusedAll} variants, {refusedAll - refusedOk} accepted (should be refused)" 214 (refusedAll) (refusedAll - refusedOk)
  let mut rootBad := 0
  for s in states do
    let sh ← IO.ofExcept (shapeOf s)
    let some bs := hexBytes (← IO.ofExcept (s.getObjValAs? String "hex")) | throw (IO.userError "hex")
    let kinds ← IO.ofExcept (s.getObjValAs? (Array Bool) "layer_is_kda")
    let heads ← IO.ofExcept (s.getObjValAs? Nat "heads")
    let idxk ← IO.ofExcept (s.getObjValAs? Nat "mla_idx_k")
    let want ← IO.ofExcept (s.getObjValAs? String "root")
    let parts := List.replicate sh.mla.length (if idxk = 0 then 2 else 3)
    match parseState sh bs, hexBytes want with
    | some st, some w => if (stateRootOf kinds.toList heads parts st).val != w then rootBad := rootBad + 1
    | _, _ => rootBad := rootBad + 1
  verdict fails s!"STATE_ROOTS: {states.size} states, {rootBad} differ (stateRootOf on the parsed bytes)" 60 (states.size) (rootBad)
  -- The §11 key domain through `parseStateChecked` (`parseState` is structural: it reads every one).
  let domain ← IO.ofExcept (d.getObjValAs? (Array Json) "domain")
  let mut domBad := 0
  let mut insideN := 0
  let mut outsideN := 0
  for s in domain do
    let sh ← IO.ofExcept (shapeOf s)
    let L ← IO.ofExcept (layoutOf s)
    let some bs := hexBytes (← IO.ofExcept (s.getObjValAs? String "hex")) | throw (IO.userError "hex")
    let inside ← IO.ofExcept (s.getObjValAs? Bool "in_domain")
    if inside then insideN := insideN + 1 else outsideN := outsideN + 1
    let structural := (parseState sh bs).isSome
    -- A record past the domain has no root (null): an accepted one is a difference, counted, never a read of it.
    let rootOk ← match parseStateChecked L bs with
      | some st =>
        if !inside then pure false else do
          let want ← IO.ofExcept (s.getObjValAs? String "root")
          let kinds ← IO.ofExcept (s.getObjValAs? (Array Bool) "layer_is_kda")
          let heads ← IO.ofExcept (s.getObjValAs? Nat "heads")
          pure (hexBytes want == some (stateRootOf kinds.toList heads (List.replicate sh.mla.length 3) st).val)
      | none => pure !inside
    if !(structural && rootOk) then domBad := domBad + 1
  verdict fails s!"STATE_DOMAIN: {domain.size} states, {domBad} differ (parseStateChecked: inside the §11 key domain to the reference's root, past it refused)" 24 (domain.size) (domBad)
  -- Each side of the domain partition has its own literal check and diagnostic.
  if insideN ≠ 12 then do
    fails.modify (· + 1)
    IO.println s!"STATE_DOMAIN_INSIDE: expected 12, observed {insideN}"
  if outsideN ≠ 12 then do
    fails.modify (· + 1)
    IO.println s!"STATE_DOMAIN_OUTSIDE: expected 12, observed {outsideN}"
  -- The layout controls (Lean-only inputs, outside spec/): the named view vs the flat view and independent d.
  let z : Int × Nat := (0, 0)
  let k21 : Int × Nat := (16384, 7)   -- 2^21 in canonical KF19 (x ≤ 7)
  let n21 : Int × Nat := (-16384, 7)
  let k16 : Int × Nat := (16384, 2)   -- 2^16 in canonical KF19 (x > 0 needs |m| ≥ 2^14)
  let key64 (k : Int × Nat) : List (Int × Nat) := k :: List.replicate 63 z
  let key128 (k : Int × Nat) : List (Int × Nat) := k :: List.replicate 127 z
  let mut ctrl := 0
  let mut ran := 0
  -- 1. A plain two-part row with 2^21 in the second row's first (non-key) part: the flat view takes every third
  --    vector as a key and rejects it; the named view consumes two parts and parses it.
  let plain := mlaState [[z], [z], [k21], [z]]
  let plainBs := serializeState plain
  let oldPlain := oldChecked (flatShape 1 1 2 false) 32 128 plainBs
  let newPlain := parseStateChecked (mlaLayout 1 1 2 none) plainBs
  if !(oldPlain.isNone && newPlain.isSome) then ctrl := ctrl + 1
  ran := ran + 1
  IO.println s!"LAYOUT_PLAIN_SECOND_ROW: old {(if oldPlain.isNone then "rejected" else "accepted")}, new {(if newPlain.isSome then "parsed" else "refused")}"
  -- 2. The true key width 128 and the key 2^21 at H=32: the named view uses 128 and refuses (2^63); the flat adapter with
  --    a too-small d=64 accepts it (2^62).
  let indexedBs := serializeState (mlaState [[z], [z], key128 k21])
  let oldSmall := oldChecked (flatShape 1 1 1 true) 32 64 indexedBs
  let newTrue := parseStateChecked (mlaLayout 1 1 1 (some (32, 128))) indexedBs
  if !(oldSmall.isSome && newTrue.isNone) then ctrl := ctrl + 1
  ran := ran + 1
  IO.println s!"LAYOUT_TOO_SMALL_D: old {(if oldSmall.isSome then "accepted" else "refused")}, new {(if newTrue.isSome then "parsed" else "refused")}"
  -- 3. The same 2^21 at H=32, d=64 (the declared geometry) is inside and parses.
  let pass21 := parseStateChecked (mlaLayout 1 1 1 (some (32, 64))) (serializeState (mlaState [[z], [z], key64 k21]))
  if pass21.isNone then ctrl := ctrl + 1
  ran := ran + 1
  IO.println s!"LAYOUT_H32_D64_2P21: {(if pass21.isSome then "parsed" else "refused")}"
  -- 4. At H=64, d=64 the same 2^21 is exactly 2^63: refused, either sign.
  let eqPos := parseStateChecked (mlaLayout 1 1 1 (some (64, 64))) (serializeState (mlaState [[z], [z], key64 k21]))
  let eqNeg := parseStateChecked (mlaLayout 1 1 1 (some (64, 64))) (serializeState (mlaState [[z], [z], key64 n21]))
  if !(eqPos.isNone && eqNeg.isNone) then ctrl := ctrl + 1
  ran := ran + 1
  IO.println s!"LAYOUT_H64_D64_2P21: + {(if eqPos.isSome then "parsed" else "refused")}, − {(if eqNeg.isSome then "parsed" else "refused")}"
  -- 5. 2^16 at H=64, d=64 is representable and parses.
  let pass16 := parseStateChecked (mlaLayout 1 1 1 (some (64, 64))) (serializeState (mlaState [[z], [z], key64 k16]))
  if pass16.isNone then ctrl := ctrl + 1
  ran := ran + 1
  IO.println s!"LAYOUT_H64_D64_2P16: {(if pass16.isSome then "parsed" else "refused")}"
  -- 6. A zero-head active indexer is refused by the constructor and by the reader.
  let zeroHead := (MlaLayerLayout.make 1 1 1 (some (0, 128))).isNone &&
    (parseStateChecked (mlaLayout 1 1 1 (some (0, 128))) (serializeState (mlaState [[z], [z], key128 k21]))).isNone
  if !zeroHead then ctrl := ctrl + 1
  ran := ran + 1
  IO.println s!"LAYOUT_ZERO_HEAD: {(if zeroHead then "refused" else "accepted")}"
  -- 7. A mismatched key width (the layout says 2, the bytes carry a 3-wide key) is refused.
  let mis := parseStateChecked (mlaLayout 1 1 1 (some (32, 2))) (serializeState (mlaState [[z], [z], [k21, z, z]]))
  if mis.isSome then ctrl := ctrl + 1
  ran := ran + 1
  IO.println s!"LAYOUT_MISMATCHED_WIDTH: {(if mis.isSome then "accepted" else "refused")}"
  -- 8. An incomplete row and a trailing byte are refused.
  let good := serializeState (mlaState [[z], [z], key64 k21])
  let short := parseStateChecked (mlaLayout 1 1 1 (some (32, 64))) (good.take (good.length - 1))
  let extra := parseStateChecked (mlaLayout 1 1 1 (some (32, 64))) (good ++ [0])
  if !(short.isNone && extra.isNone) then ctrl := ctrl + 1
  ran := ran + 1
  IO.println s!"LAYOUT_SHORT_EXTRA: short {(if short.isSome then "parsed" else "refused")}, extra {(if extra.isSome then "parsed" else "refused")}"
  -- 9. An empty cache under valid geometry parses.
  let empty := parseStateChecked (mlaLayout 1 1 0 none) (serializeState (mlaState []))
  if empty.isNone then ctrl := ctrl + 1
  ran := ran + 1
  IO.println s!"LAYOUT_EMPTY_CACHE: {(if empty.isSome then "parsed" else "refused")}"
  -- 10. Distinct widths: the decoded parts have the named widths.
  let widths := match parseStateChecked (mlaLayout 1 2 1 none) (serializeState (mlaState [[z], [z, z]])) with
    | some st => st.mla.map (fun l => l.cache.map List.length) == [[1, 2]]
    | none => false
  if !widths then ctrl := ctrl + 1
  ran := ran + 1
  IO.println s!"LAYOUT_DISTINCT_WIDTHS: {(if widths then "1 and 2" else "wrong")}"
  -- 11. Two rows with distinct part widths AND 2^21 in the second row's first (non-key) part: the flat view's
  --     every-third-vector test rejects it; the named plain view consumes two parts and parses it.
  let twoRows := mlaState [[z], [z, z], [k21], [z, z]]
  let twoRowsBs := serializeState twoRows
  let oldTwo := oldChecked (flatShape 1 2 2 false) 32 128 twoRowsBs
  let newTwo := parseStateChecked (mlaLayout 1 2 2 none) twoRowsBs
  if !(oldTwo.isNone && newTwo.isSome) then ctrl := ctrl + 1
  ran := ran + 1
  IO.println s!"LAYOUT_TWO_ROWS_DISTINCT_2P21: old {(if oldTwo.isNone then "rejected" else "accepted")}, new {(if newTwo.isSome then "parsed" else "refused")}"
  -- 12. **The two-row indexed fixture:** widths 1, 2 and 64, H = 64, both keys zero, 2^21 in the
  --     second row's first (non-key) part. All six decoded parts come back in order, values included.
  let row1 : List (List (Int × Nat)) := [[z], [z, z], key64 z]
  let row2 : List (List (Int × Nat)) := [[k21], [z, z], key64 z]
  let idxLayout := mlaLayout 1 2 2 (some (64, 64))
  let idxBs := serializeState (mlaState (row1 ++ row2))
  let recovered := match parseStateChecked idxLayout idxBs with
    | some st => st.mla.map (fun l => l.cache) == [row1 ++ row2]
    | none => false
  ran := ran + 1
  if !recovered then ctrl := ctrl + 1
  IO.println s!"LAYOUT_TWO_ROW_INDEXED_ZERO_KEYS: {(if recovered then "recovered all six parts" else "wrong")}"
  -- 13/14. A sign at the SECOND row's key is refused at H=64, d=64 (the domain expression is 2^63).
  let keyPos := key64 k21
  let keyNeg := key64 n21
  let posBs := serializeState (mlaState (row1 ++ [[z], [z, z], keyPos]))
  let negBs := serializeState (mlaState (row1 ++ [[z], [z, z], keyNeg]))
  let posRefused := (parseStateChecked idxLayout posBs).isNone
  let negRefused := (parseStateChecked idxLayout negBs).isNone
  ran := ran + 1
  if !posRefused then ctrl := ctrl + 1
  IO.println s!"LAYOUT_TWO_ROW_INDEXED_KEY_PLUS_2P21: {(if posRefused then "refused" else "parsed")}"
  ran := ran + 1
  if !negRefused then ctrl := ctrl + 1
  IO.println s!"LAYOUT_TWO_ROW_INDEXED_KEY_MINUS_2P21: {(if negRefused then "refused" else "parsed")}"
  -- 15. 2^16 at the second key parses and recovers all six parts.
  let key16Row : List (List (Int × Nat)) := [[z], [z, z], key64 k16]
  let recover16 := match parseStateChecked idxLayout (serializeState (mlaState (row1 ++ key16Row))) with
    | some st => st.mla.map (fun l => l.cache) == [row1 ++ key16Row]
    | none => false
  ran := ran + 1
  if !recover16 then ctrl := ctrl + 1
  IO.println s!"LAYOUT_TWO_ROW_INDEXED_KEY_2P16: {(if recover16 then "parsed" else "refused")}"
  -- 16. The same +2^21 at H=32, d=64 is inside (2^62) and parses.
  let passH32Two := (parseStateChecked (mlaLayout 1 2 2 (some (32, 64))) posBs).isSome
  ran := ran + 1
  if !passH32Two then ctrl := ctrl + 1
  IO.println s!"LAYOUT_TWO_ROW_INDEXED_H32_2P21: {(if passH32Two then "parsed" else "refused")}"
  -- 17. Omitting the final key part, with the trailer intact, is refused under the original two-row layout.
  let missingRow2 : List (List (Int × Nat)) := [[z], [z, z], List.replicate 63 z]
  let missingBs := serializeState (mlaState (row1 ++ missingRow2))
  let missingRefused := (parseStateChecked idxLayout missingBs).isNone
  ran := ran + 1
  if !missingRefused then ctrl := ctrl + 1
  IO.println s!"LAYOUT_TWO_ROW_INDEXED_MISSING_KEY_PART: {(if missingRefused then "refused" else "parsed")}"
  -- 18. A separate extra-byte refusal on the same indexed bytes.
  let extraIndexed := (parseStateChecked idxLayout (idxBs ++ [0])).isNone
  ran := ran + 1
  if !extraIndexed then ctrl := ctrl + 1
  IO.println s!"LAYOUT_TWO_ROW_INDEXED_EXTRA_BYTE: {(if extraIndexed then "refused" else "parsed")}"
  -- 19. A FIRST-ROW-ONLY key check accepts the bad second-row key on the same bytes; the full walk refuses it.
  let firstRowOnly : Bool :=
    match parseState idxLayout.toShape posBs with
    | some st => match st.mla with
      | l :: _ => (l.cache.getD 2 []).all (fun p => isKeyInDomain 64 64 (p.1 * 2 ^ p.2))
      | [] => false
    | none => false
  ran := ran + 1
  if !(firstRowOnly && (parseStateChecked idxLayout posBs).isNone) then ctrl := ctrl + 1
  IO.println s!"LAYOUT_TWO_ROW_INDEXED_FIRST_ROW_ONLY: first-row-only {(if firstRowOnly then "accepted" else "refused")}, full walk {(if (parseStateChecked idxLayout posBs).isNone then "refused" else "accepted")}"
  verdict fails s!"STATE_LAYOUT_CONTROLS: {ran} cases, {ctrl} differ" 19 ran ctrl
  let f ← fails.get
  if f ≠ 0 then throw (IO.userError s!"{f} famil(ies) differ or read no record")

end K3Q.Conformance
