# Fidelity: how close K3-Q is to the model as its publisher serves it

K3-Q is an exact integer version of Kimi K3.1 Pro (see [the model page](model.md)): every value sits on a stated grid,
so it cannot be bit-identical to a floating-point run. This page measures how far apart the two are, on the whole
93-layer model.

## The result

- **~99% top-1 agreement:** at **446 of 451** positions (98.9%), K3-Q's most likely next token is exactly the token
  the publisher's own served model ranks first.
- **Where they agree, K3-Q is confident:** the median gap between its first and second choice is **6.10 nats**, a
  split of about **99.8% against 0.2%** between the two.
- **Where they differ (5 positions), the original model was itself at a coin flip:** its own split between its top two
  tokens was between **50.4 / 49.6** and **57.2 / 42.8**. K3-Q's split at the same positions is just as close, the
  other way.

| reply | publisher's top-1 | K3-Q's top-1 | publisher's gap (split) | K3-Q's gap (split) |
|---|---|---|---|---|
| turn 4 | `,\n` | `,` | 0.239 nats (55.9 / 44.1) | 0.172 nats (54.3 / 45.7) |
| turn 4 | `A` | `The` | 0.121 nats (53.0 / 47.0) | 0.297 nats (57.4 / 42.6) |
| turn 4 | `Against` | `A` | 0.291 nats (57.2 / 42.8) | 0.109 nats (52.7 / 47.3) |
| turn 5 | ` The` | ` Following` | 0.056 nats (51.4 / 48.6) | 0.156 nats (53.9 / 46.1) |
| turn 7 | ` generally` | ` typically` | 0.016 nats (50.4 / 49.6) | 0.031 nats (50.8 / 49.2) |
| **the 446 agreeing positions** | | | | **median 6.10 nats (99.8 / 0.2)** |

Each gap is that model's log-probability of its own top-1 minus that of the other token in the row, in nats. The split
is the same gap read as the share between the two tokens alone: `p = 1 / (1 + e^(−gap))`. A gap of 0 is 50 / 50.

**What the differences mean.** At a near-tie, a floating-point model can return either token for the same prompt
with the same parameters: serving stacks are not bit-deterministic across batch sizes, kernels and cards. So at these
points the published model's own output varies, and the output quality is the same whichever of the two is chosen.
K3-Q's output, in contrast, is the same on any hardware, every time.

## How it was measured

- **The reference:** the publisher's own hosted service for Kimi K3.1 Pro, asked for its log-probabilities, with
  reasoning off and temperature 0.
- **The text:** one conversation of 8 user turns, each a short generic public-domain passage or question. The
  service's reply to each turn (up to 64 tokens) was kept as the conversation's history for the next turn.
- **The same tokens on both sides:** the whole conversation (857 token ids), rendered with the model's chat template
  and tokenized by `kanonic-tokenizer` on the model's own vocabulary file, was run through K3-Q's 93 layers and its
  head on one NVIDIA H200, reading the service's tokens as given (teacher forcing). At each of the 451 reply
  positions, K3-Q's top-1 token is compared with the service's top-1.
- **The weights:** all 96 checkpoint shards, byte-identical to the publisher's SHA-256 (about 1.56 TB).

## A distribution-level comparison

The gaps above compare the top of two distributions. On 128 positions of one held-out text, against a float32 forward
pass of the same weights, an earlier implementation of the same K3-Q arithmetic measured:

| measure | K3-Q | float32 |
|---|---|---|
| KL divergence between the next-token distributions | 0.00206 nats | — |
| greedy agreement (the same argmax) | 124 of 128 (96.9%) | — |
| negative log-likelihood of the text | 2.8318 | 2.8367 |
| top-1 accuracy on the text | 49.2% | 49.2% |
