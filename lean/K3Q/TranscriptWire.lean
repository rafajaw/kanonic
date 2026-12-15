module

public import Mathlib.Tactic
public import K3Q.EvidenceWire

/-!
# A transcript's framing (§8.7): exactly one reading

`kanonic_dispute::transcript`: a game's target, then the bytes of every move that
counted, in order, then the evidence. No length is written: each move's size is the
game's own (a reveal is `reveal_len` bytes; a point or a token finish is a CHOICE, a
tag 0 or 1 and a u64; the evidence is what is left, checked by its own length,
`EvidenceWire.lean`).

The game is modeled as any state machine: what it awaits in a state (a reveal of a
given length, a choice, or nothing more: evidence or a ruling), and its transitions,
each of which may refuse. Nothing about the game is assumed beyond that.

What is proved:
- `pChoice_append`, `pChoice_out`: a choice's 9 bytes; a tag other than 0 or 1 is
  refused (`pChoice_tag`);
- `replay_run`: the replay of a run's bytes, followed by anything, returns that run,
  its end state and the bytes after it;
- `replay_out`: every replay that succeeds read a run of the game, and the bytes are
  that run's encoding followed by what is left;
- `one_reading`, `transcript_one_reading`: **two runs whose bytes coincide (whatever
  follows each) are the same run, with the same end state and the same remainder**:
  a transcript has exactly one reading;
- `pDecTarget_out`, `decision_one_reading`, `decision_game_one_reading`: what the
  decision target parser accepts is a target's encoding; a decision transcript's first
  byte 2 is the score game's target, any other a trench's; two decision transcripts
  whose bytes coincide have the same target (a score's is never read as a trench's)
  and, for a trench, the same run.
-/

public section

namespace K3Q

/-! ## A choice: a tag and a u64 -/

@[expose] def encChoice (tok : Bool) (n : Nat) : List UInt8 := (if tok then (1 : UInt8) else 0) :: u64Bytes n

@[expose] def pChoice : Parser (Bool × Nat) := fun bs =>
  match bs with
  | [] => none
  | t :: r =>
    match pU64 r with
    | none => none
    | some (n, r') => if t = 0 then some ((false, n), r') else if t = 1 then some ((true, n), r') else none

theorem pChoice_append {tok : Bool} {n : Nat} (h : n < 2 ^ 64) (rest : List UInt8) :
    pChoice (encChoice tok n ++ rest) = some ((tok, n), rest) := by
  cases tok <;> simp [pChoice, encChoice, pU64_append h]

theorem pChoice_out {bs r : List UInt8} {tok : Bool} {n : Nat} (h : pChoice bs = some ((tok, n), r)) :
    bs = encChoice tok n ++ r ∧ n < 2 ^ 64 := by
  unfold pChoice at h
  split at h
  · simp at h
  · rename_i t r0
    cases hu : pU64 r0 with
    | none => rw [hu] at h; simp at h
    | some q =>
      rw [hu] at h
      obtain ⟨m, r'⟩ := q
      obtain ⟨e, hm⟩ := pU64_out hu
      simp only at h
      split_ifs at h with h0 h1
      · simp only [Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨⟨rfl, rfl⟩, rfl⟩ := h
        subst h0
        exact ⟨by simp [encChoice, e], hm⟩
      · simp only [Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨⟨rfl, rfl⟩, rfl⟩ := h
        subst h1
        exact ⟨by simp [encChoice, e], hm⟩

/-- **A tag other than 0 or 1 is refused.** -/
theorem pChoice_tag {t : UInt8} (h0 : t ≠ 0) (h1 : t ≠ 1) (r : List UInt8) : pChoice (t :: r) = none := by
  unfold pChoice
  dsimp only
  cases pU64 r with
  | none => rfl
  | some q => simp [h0, h1]

/-! ## The game, as any state machine -/

/-- What a game awaits: a reveal of `len` bytes, a choice, or no more moves. -/
inductive Await
  | reveal (len : Nat)
  | choice
  | done

structure GameM (S : Type) where
  await : S → Await
  reveal : S → List UInt8 → Option S
  choose : S → Bool → Nat → Option S

inductive Move
  | reveal (bs : List UInt8)
  | choice (tok : Bool) (n : Nat)

@[expose] def encMove : Move → List UInt8
  | .reveal bs => bs
  | .choice tok n => encChoice tok n

/-- `transcript::replay`'s loop, with fuel (the Rust's loop ends because the game does). -/
@[expose] def replay {S : Type} (G : GameM S) : Nat → S → List UInt8 → Option (S × List Move × List UInt8)
  | 0, _, _ => none
  | f + 1, s, bs =>
    match G.await s with
    | .reveal len =>
      match pTake len bs with
      | none => none
      | some (rv, r) =>
        match G.reveal s rv with
        | none => none
        | some s' => (replay G f s' r).map fun q => (q.1, .reveal rv :: q.2.1, q.2.2)
    | .choice =>
      match pChoice bs with
      | none => none
      | some ((tok, n), r) =>
        match G.choose s tok n with
        | none => none
        | some s' => (replay G f s' r).map fun q => (q.1, .choice tok n :: q.2.1, q.2.2)
    | .done => some (s, [], bs)

/-- A run of the game: the moves it accepts, from `s` to `t`. -/
inductive Run {S : Type} (G : GameM S) : S → List Move → S → Prop
  | done {s : S} : G.await s = .done → Run G s [] s
  | reveal {s s' t : S} {ms : List Move} {rv : List UInt8} {len : Nat} :
      G.await s = .reveal len → rv.length = len → G.reveal s rv = some s' → Run G s' ms t →
        Run G s (.reveal rv :: ms) t
  | choice {s s' t : S} {ms : List Move} {tok : Bool} {n : Nat} :
      G.await s = .choice → n < 2 ^ 64 → G.choose s tok n = some s' → Run G s' ms t →
        Run G s (.choice tok n :: ms) t

/-- **A run's bytes replay to that run**, whatever follows them. -/
theorem replay_run {S : Type} {G : GameM S} {s t : S} {ms : List Move} (h : Run G s ms t) :
    ∀ (f : Nat), ms.length < f → ∀ rest, replay G f s (ms.flatMap encMove ++ rest) = some (t, ms, rest) := by
  induction h with
  | done hd =>
    intro f hf rest
    obtain ⟨f, rfl⟩ : ∃ g, f = g + 1 := ⟨f - 1, by simp at hf; omega⟩
    simp [replay, hd]
  | @reveal s s' t ms rv len hd hl hs _ ih =>
    intro f hf rest
    obtain ⟨f, rfl⟩ : ∃ g, f = g + 1 := ⟨f - 1, by simp at hf; omega⟩
    simp only [List.flatMap_cons, encMove, List.append_assoc]
    rw [replay, hd]
    simp only
    rw [← hl, pTake_append]
    simp only [hs]
    rw [ih f (by simp at hf; omega) rest]
    rfl
  | @choice s s' t ms tok n hd hn hs _ ih =>
    intro f hf rest
    obtain ⟨f, rfl⟩ : ∃ g, f = g + 1 := ⟨f - 1, by simp at hf; omega⟩
    simp only [List.flatMap_cons, encMove, List.append_assoc]
    rw [replay, hd]
    simp only
    rw [pChoice_append hn]
    simp only [hs]
    rw [ih f (by simp at hf; omega) rest]
    rfl

/-- **A replay that succeeds read a run**, and the bytes are its encoding and what is left. -/
theorem replay_out {S : Type} {G : GameM S} :
    ∀ (f : Nat) {s t : S} {bs rest : List UInt8} {ms : List Move},
      replay G f s bs = some (t, ms, rest) → Run G s ms t ∧ bs = ms.flatMap encMove ++ rest
  | 0, _, _, _, _, _, h => by simp [replay] at h
  | f + 1, s, t, bs, rest, ms, h => by
    rw [replay] at h
    split at h
    · rename_i len hd
      split at h
      · simp at h
      · rename_i rv r hrv
        split at h
        · simp at h
        · rename_i s' hs
          cases hr : replay G f s' r with
          | none => rw [hr] at h; simp at h
          | some q =>
            rw [hr] at h
            obtain ⟨t', ms', rest'⟩ := q
            simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
            obtain ⟨rfl, rfl, rfl⟩ := h
            obtain ⟨hrun, hb⟩ := replay_out f hr
            obtain ⟨e, l⟩ := pTake_out hrv
            exact ⟨.reveal hd l hs hrun, by rw [e, hb]; simp [encMove]⟩
    · rename_i hd
      split at h
      · simp at h
      · rename_i tok n r hc
        split at h
        · simp at h
        · rename_i s' hs
          cases hr : replay G f s' r with
          | none => rw [hr] at h; simp at h
          | some q =>
            rw [hr] at h
            obtain ⟨t', ms', rest'⟩ := q
            simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
            obtain ⟨rfl, rfl, rfl⟩ := h
            obtain ⟨hrun, hb⟩ := replay_out f hr
            obtain ⟨e, hn⟩ := pChoice_out hc
            exact ⟨.choice hd hn hs hrun, by rw [e, hb]; simp [encMove]⟩
    · rename_i hd
      simp only [Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl, rfl⟩ := h
      exact ⟨.done hd, by simp⟩

/-- **One reading**: two runs from one state whose bytes coincide, whatever follows
each, are the same run, with the same end state and the same remainder. -/
theorem one_reading {S : Type} {G : GameM S} {s t t' : S} {ms ms' : List Move} {r r' : List UInt8}
    (h : Run G s ms t) (h' : Run G s ms' t') (he : ms.flatMap encMove ++ r = ms'.flatMap encMove ++ r') :
    ms = ms' ∧ t = t' ∧ r = r' := by
  have a := replay_run h (ms.length + ms'.length + 1) (by omega) r
  have b := replay_run h' (ms.length + ms'.length + 1) (by omega) r'
  rw [he, b] at a
  simp only [Option.some.injEq, Prod.mk.injEq] at a
  obtain ⟨h1, h2, h3⟩ := a
  exact ⟨h2.symm, h1.symm, h3.symm⟩

/-- **A whole transcript has one reading**: the target (a choice), then the run from the
state the target opens; two transcripts whose bytes coincide have the same target, the
same run, the same end state and the same evidence bytes. -/
theorem transcript_one_reading {S : Type} {G : GameM S} {openG : Bool → Nat → Option S}
    {tk tk' : Bool} {n n' : Nat} {s s' t t' : S} {ms ms' : List Move} {r r' : List UInt8}
    (hn : n < 2 ^ 64) (hn' : n' < 2 ^ 64) (ho : openG tk n = some s) (ho' : openG tk' n' = some s')
    (h : Run G s ms t) (h' : Run G s' ms' t')
    (he : encChoice tk n ++ (ms.flatMap encMove ++ r) = encChoice tk' n' ++ (ms'.flatMap encMove ++ r')) :
    tk = tk' ∧ n = n' ∧ ms = ms' ∧ t = t' ∧ r = r' := by
  have a := pChoice_append (tok := tk) hn (ms.flatMap encMove ++ r)
  rw [he, pChoice_append hn'] at a
  simp only [Option.some.injEq, Prod.mk.injEq] at a
  obtain ⟨⟨rfl, rfl⟩, hrest⟩ := a
  rw [ho] at ho'
  simp only [Option.some.injEq] at ho'
  subst ho'
  obtain ⟨h1, h2, h3⟩ := one_reading h h' hrest.symm
  exact ⟨rfl, rfl, h1, h2, h3⟩

/-! ## The decision transcript: tag 2 is the score game

`transcript::needs_decision_with_size` / `verify_decision`: a first byte 2 is the score
game's target (tag 2 and the claim's last pass), followed directly by its evidence;
any other first byte is a transcript of a trench of the same claim (tags 0 and 1, then
its run). -/

inductive DecTarget
  | score (p : Nat)
  | game (tok : Bool) (n : Nat)

@[expose] def encDecTarget : DecTarget → List UInt8
  | .score p => (2 : UInt8) :: u64Bytes p
  | .game tok n => encChoice tok n

@[expose] def pDecTarget : Parser DecTarget := fun bs =>
  match bs with
  | [] => none
  | t :: r =>
    if t = 2 then (pU64 r).map fun q => (.score q.1, q.2)
    else (pChoice bs).map fun q => (.game q.1.1 q.1.2, q.2)

@[expose] def DecTargetOk : DecTarget → Prop
  | .score p => p < 2 ^ 64
  | .game _ n => n < 2 ^ 64

theorem pDecTarget_append {t : DecTarget} (h : DecTargetOk t) (rest : List UInt8) :
    pDecTarget (encDecTarget t ++ rest) = some (t, rest) := by
  cases t with
  | score p =>
    simp only [encDecTarget, List.cons_append, pDecTarget, ↓reduceIte]
    rw [pU64_append h]
    rfl
  | game tok n =>
    have hc := pChoice_append (tok := tok) h rest
    cases tok <;> simp_all [pDecTarget, encDecTarget, encChoice]

/-- **What the decision target parser accepts is a target's encoding**: tag 2 and a u64,
or a choice (tags 0 and 1). -/
theorem pDecTarget_out {bs r : List UInt8} {t : DecTarget} (h : pDecTarget bs = some (t, r)) :
    bs = encDecTarget t ++ r ∧ DecTargetOk t := by
  unfold pDecTarget at h
  split at h
  · simp at h
  · rename_i b r0
    split_ifs at h with h2
    · cases hu : pU64 r0 with
      | none => rw [hu] at h; simp at h
      | some q =>
        rw [hu] at h
        obtain ⟨p, r1⟩ := q
        simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl⟩ := h
        obtain ⟨e, hp⟩ := pU64_out hu
        subst h2
        exact ⟨by simp [encDecTarget, e], hp⟩
    · cases hc : pChoice (b :: r0) with
      | none => rw [hc] at h; simp at h
      | some q =>
        rw [hc] at h
        obtain ⟨⟨tok, n⟩, r1⟩ := q
        simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl⟩ := h
        obtain ⟨e, hn⟩ := pChoice_out hc
        exact ⟨by simp [encDecTarget, e], hn⟩

/-- **A decision transcript has one reading**: two whose bytes coincide have the same
target, and for a trench's game the same run, end state and evidence bytes; a score
transcript and a trench's can never be read as each other. -/
theorem decision_one_reading {t t' : DecTarget} {r r' : List UInt8} (ht : DecTargetOk t) (ht' : DecTargetOk t')
    (he : encDecTarget t ++ r = encDecTarget t' ++ r') : t = t' ∧ r = r' := by
  have a := pDecTarget_append ht r
  rw [he, pDecTarget_append ht'] at a
  simp only [Option.some.injEq, Prod.mk.injEq] at a
  exact ⟨a.1.symm, a.2.symm⟩

/-- With a trench's target: the run is read once too. -/
theorem decision_game_one_reading {S : Type} {G : GameM S} {openG : Bool → Nat → Option S}
    {tk tk' : Bool} {n n' : Nat} {s s' t t' : S} {ms ms' : List Move} {r r' : List UInt8}
    (hn : n < 2 ^ 64) (hn' : n' < 2 ^ 64) (ho : openG tk n = some s) (ho' : openG tk' n' = some s')
    (h : Run G s ms t) (h' : Run G s' ms' t')
    (he : encDecTarget (.game tk n) ++ (ms.flatMap encMove ++ r) =
      encDecTarget (.game tk' n') ++ (ms'.flatMap encMove ++ r')) :
    tk = tk' ∧ n = n' ∧ ms = ms' ∧ t = t' ∧ r = r' :=
  transcript_one_reading hn hn' ho ho' h h' he

end K3Q

end
