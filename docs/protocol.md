# The protocol

A Kanonic machine is one exact function: given committed weights and a request, it produces one token sequence, one
trace of the values passed between layers at every pass, and the machine's state after each pass. The first machine is
K3-Q, for Kimi K3.1 Pro. Everything below is built on that determinism. Two honest parties computing the same claim
get the same bytes, so any difference is evidence, and the first difference can be located and judged without trusting
either party.

The normative definitions are in [`spec/K3Q-SPEC.md`](../spec/K3Q-SPEC.md). This page is the overview.

## Roles

- **The client** sends a request (spec §7.1):
  - the input token ids;
  - the sampling parameters (`temperature_q12`, `top_p_q16`);
  - the bound `max_output_tokens`;
  - a nonce it chose;
  - the cadence `K`.
- **The operator** runs K3-Q on the committed weights and publishes the claim AS IT STREAMS (`kanonic claim --posts`):
  the request first, then one post per **trench** of `K` passes. It keeps, or can recompute, what a dispute asks it
  to reveal.
- **A challenger** is anyone who replays the posts (`kanonic challenge --posts`). If it finds a difference, it opens
  a dispute.
- **A defender** answers a dispute's reveals. It is the operator, or anyone else holding the model: every answer can
  be recomputed by replay.
- **A referee** rules on the game (below). It holds the weights of the one rule the game ends at: half of one layer,
  one row of the embedding, or the head. It stores them, or fetches them from sources it does not trust, every byte
  checked against the model root (`docs/M3-weight-commitment.md`).
- **A verifier** is any third party that rules on a finished game from its transcript, holding the same one piece.

Who holds a bond, who sets deadlines and who pays are not part of this repository. A chain or other embedder imports
`kanonic-api`, which provides three things, each a pure function of bytes and a model the embedder holds:
- the checks on the request and on each post;
- the game's state machine, with every move as bytes;
- the parties' moves;
- the replay of a game's transcript.

It also states the embedder's duties. The game has no clock: the embedder enforces each move's deadline. **An
embedder reads [`SECURITY_CONSIDERATIONS.md`](../SECURITY_CONSIDERATIONS.md) in full:** the core does not cap what one
dispute can demand of a referee, and that file says what to bound and why.

## The posts

A claim (spec §8.5) is a sequence of posts on a medium that stores, orders and addresses them:
- **Post 0, the request.** It includes the start: the spec root (spec §8.6), the model root (the checkpoint
  commitment, spec §3.5) and the start state's root. A request made under another spec or other weights has another
  root.
- **Post `j`, one per trench:** the trench's index, the token ids its passes draw, and ONE 32-byte root, `ops_root`.
  That root commits:
  - **one trace root per pass of the trench.** A trace root commits the `L + 1` vectors passed between layers (the
    embedding residual and each layer's output) and each layer's post-attention residual `m_l` (spec §8.3). Every
    value a layer receives from another layer is among them, so a referee holding one layer's weights can re-execute
    that layer alone;
  - **the state after the trench's last pass.**

There is no root over the whole claim. The posts ARE the claim: the stop rule (spec §7.3) marks its end, and the
medium's order is its history. An operator cannot wait for the whole reply and then choose what to commit: each
trench is committed when it is posted.

**The sampler's seed** is derived from the request's root (spec §7.2). The operator cannot choose its randomness, and
the client's nonce makes it fresh.

Two checks need no replay:
- **The checks at posting time** (`kanonic_api::posts`; spec §8.4, §8.5). The request: the spec and the weights
  are the verifier's, the start is the empty state or an authorized one, `K` is from 1 to 1024, the sampler fields
  are valid, and the input is not empty, holds at most 2^24 tokens, holds no media token and is in the vocabulary.
  Each post: its index is the next one, its ids are in the vocabulary, their count is what the trench's passes draw,
  nothing follows the stop token, the reply does not exceed `max_output_tokens`, and nothing is accepted after the
  end. A request or a post passes exactly when every check holds, in any order; a refusal carries a hint naming one
  check that failed, and nothing depends on which. They tell a well-formed stream from a malformed one. They do not
  tell a true claim from a false one.
- **The client's check:** post 0 is the client's own request, every field it chose included. Because the nonce is
  the client's, an operator cannot grind the seed, and an old claim cannot be replayed against a new request.

## Authorized starts

A claim starts from the empty state, or from a state the verifier has authorized: a cached system prompt, for example
(spec §8.4). The verifier keeps the set itself, in a text file it writes: one `HEX POSITION` line per start (`#` begins
a comment). The binary never edits it; it prints a start's line:

```
kanonic start-root --model DIR --commitment FILE --model-root HEX --state prefix.state >> accepted-starts.txt
```

`start-root` computes the start root from the state, this spec and the checkpoint, and prints it with the state's
position counter.
**Authorize only a state you computed yourself**: run the start's prefix from the empty state with the pinned model
(`kanonic claim --save-final-state FILE` on that prefix) and authorize that file, never one someone else made. No check
of a state's bytes shows that a run reaches it (SECURITY_CONSIDERATIONS.md §1.1). `start-root` still refuses a state that
fails the model's checks (spec §8.4: the layer kinds, every MLA layer's rows, widths and keys, every KDA window's width
and AF1 base, the position's range): from such a state every honest evidence of a layer would be void.
The set is passed to `kanonic challenge`, `kanonic dispute` and `kanonic verify` with
`--accepted-starts FILE`, and the challenger is given the start state's bytes with `--start-state FILE`. An
operator makes such a state with `kanonic claim --save-final-state FILE` and claims from it with `kanonic claim
--start-state FILE`.

- **The counters.** The state after `t` passes of a claim from a start at position `P` is at position `P + t`. The
  sampler's counter is the request's own pass index `t` (spec §7.2).
- **A start's prompt is not private.** Every challenger is given the start's state to replay from, and an MLA cache can
  be inverted back to the tokens that produced it.
- The set is the verifier's trust. It is unrelated to any cache, checkpoint or snapshot an operator keeps.

## Checking a claim: replay

A challenger re-runs K3-Q over the posts' own tokens from the start (`kanonic challenge --posts DIR`). For every
trench it compares:
- its own `ops_root` with the post's;
- where a pass draws a token, its own §7.2 draw on its own logits with the posted token.

Agreement everywhere means the claim is what K3-Q computes. The first trench whose root differs, or the first drawn
token that differs where the root agrees, is what a dispute opens at. Replay needs the weights and the machine's full
cost.

## The game: a dispute narrowed to one rule

`kanonic_dispute::game`, normative in spec §8.7. A dispute is about ONE trench of the accepted posts, or one posted
token. It does not wait for the reply's end.

**A trench's tree.** `ops_root` is the root of a tree whose shape follows from the trench's pass count and the
model's layer count alone: the passes' trace roots, each over its layers' records, and the end state over its layers'
records. The referee derives every tag, count and position from that layout, so no party ever states a shape.

**The moves.**
1. **A reveal.** A defender answers the pointed node (first, the root) with the digests of the nodes four levels
   below it: at most 16 digests, 512 bytes. The referee recomputes the pointed node from them.
2. **A point.** The challenger names one of those nodes, by its index: the first that differs from its own tree.
   The path only descends, so at `K = 1024` and 93 layers a descent makes at most 5 reveals.
3. **The evidence.** The descent ends at a **rule point**: a trace value (an embedding, a layer's post-attention
   residual, a layer's output), a layer's record of the end state, or the end state's position. One K3-Q rule
   recomputes it: the embedding; a layer's attention half, replayed over the trench's passes from the layer's state
   at the trench's start; a layer's FFN half, one pass; the schedule. Anyone submits the rule's inputs, each with the
   path that authenticates it against what the game has already seen. The referee recomputes the value and compares.

A wrong **token** needs no descent when its trench's root agrees: the head recomputes the draw from the trace of its
pass. When the root differs too, the challenger may finish on the token from the reveals made so far.

**No move states a length.** The referee derives each move's exact size (`Game::reveal_len`, `Game::evidence_len`)
and refuses any other before it parses anything, and it derives which inputs a rule reads: the evidence carries only
values and digests.

**The outcomes.**
- **Fraud.** The claim is false: the ruling names the trench, the rule point or token, and what differed.
- **This challenge is refuted.** That is not a verdict on the claim: another challenge may still convict it.
- **Void.** A reveal that does not recompute, or evidence that does not authenticate or falls outside the machine's
  domain, changes nothing, and the move stays owed. Void is never a ruling.
- **Silence** is the embedder's to rule on. A defender owes each reveal, and no valid reveal in time loses the claim:
  a posted root with no tree under it has no valid reveal, so only that deadline ends it. The challenger owes each
  point and the evidence, and a challenger that does not move lets its challenge lapse. Only the challenger may send
  its points and its token finish: they are choices, not checked values, and another party's point can steer the
  descent away from the first difference (spec §8.7).

**Anyone may defend.** `kanonic dispute` shows it: the defender answers from the operator's kept digests
(`kanonic claim --trenches-dir`), from its nearest snapshot (`--snapshots-dir`), or, holding nothing, by replaying the
posts from the start.

**A game as one artifact.** A game's target and the bytes of every move that counted, kept in order, are its
**transcript** (`kanonic dispute --transcript FILE`; spec §8.7). A third party holding the accepted posts and the one
piece of the model the last move needs replays it and reads the game's own ruling (`kanonic verify --posts DIR
--transcript FILE`):
- a transcript that ends in fraud is a portable proof that the claim is false;
- its reveals need no signature: a reveal that recomputes the posted root is an opening of what the operator posted,
  whoever relays it;
- a transcript that does not replay exactly rules nothing;
- with `--weights DIR --model-root HEX` the verifier fetches that piece from an untrusted directory, checked against
  the root it trusts, and keeps the model's package in `--keep DIR` when it names one.
  **The directory is a stable local one** (one writer, files that do not change underneath): the regular-file check
  and the open resolve the pathname separately, so a live, supplier-controlled mount is outside §1.1's assumption.
  Stage the checkpoint locally, or have the source serve each slice with its proof.
  When the bytes cannot be fetched and checked, it COULD NOT RULE (exit 3): neither a ruling nor a void.

**Why it holds, in short** (the argument is spec §8.7):
- **Against a false claim:** an honest challenger disputes the first trench that differs and, at every reveal, points
  at the first node that differs. The descent ends at the first rule point that differs. Every input of its rule
  comes earlier, so it is the challenger's own honest value, and the path the game has seen authenticates it. The
  rule recomputes the honest value, which differs from the committed one: fraud.
- **For a true claim:** every rule reproduces its value, and every honest answer authenticates and lies in the
  domain.

## The operator's duties

An operator that publishes claims must:
- run the machine exactly (any other arithmetic is a false claim);
- serve the client's nonce, and bind the client's `max_output_tokens` and cadence;
- post each trench as it completes, and stop at the stop token or at `max_output_tokens`;
- for a claim from an authorized start, serve the start state's bytes to every challenger (a DEPLOYMENT duty: the core
  cannot enforce service, and a verifier that computes its own start as `SECURITY_CONSIDERATIONS.md` §1.1 requires does
  not depend on it);
- be able to reveal any node of any posted trench's tree, by keeping each trench's digests or by recomputing them
  from a kept state;
- answer every reveal a dispute asks for inside the embedder's window.
