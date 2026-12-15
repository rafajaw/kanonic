# The first supported model, and how K3-Q computes it

## Kimi K3.1 Pro

K3-Q targets Kimi K3.1 Pro (Moonshot AI), as published at revision `d9e99b0` of its model repository. The
architecture, with the values the machine reads from its `config.json` (spec §1):

- **93 layers.** 69 use KDA (linear attention with a recurrent state); 24 use MLA (latent attention with an
  append-only cache), each with a DSA indexer that selects the 2048 cached positions it attends to.
- **The FFNs.** Layer 0 has a dense FFN. Layers 1 to 92 are MoE: 896 routed experts, of which 16 are chosen per
  token, plus 2 shared experts, through a latent width of 3584.
- **AttnRes** mixes each layer's input from snapshots of earlier blocks.
- Hidden size 7168, a vocabulary of 163,840 tokens, routed experts stored as MXFP4.

The weights are about 1.56 TB, committed as stored bytes (spec §3.5).

## What K3-Q is

K3-Q is an integer function. Every value is an integer on a stated grid, every rounding is round-to-nearest-even at a
stated place, and every transcendental is a 65,536-entry table with exact entries (spec §5). So two implementations
that follow the spec agree bit for bit, on any hardware and at any thread count, which is what makes a claim
checkable. This repository's GPU engine matches the CPU machine byte for byte, on real K3.1 Pro layers, on the whole
model decoding on one card, and split across several ([results](results.md)).

**Exact:**
- The products. A bf16 weight is a per-row integer grid; an MXFP4 expert weight times an MXFP8 activation is exact
  inside each 32-block (spec §3, §4).
- The sums, the state updates, the commitments, and the sampler's arithmetic.

**Approximated, at stated places:**
- **Activations** are stored in two formats built on a signed 16-bit mantissa: KF19 (the mantissa and a 3-bit
  exponent, 19 bits a value), and AF1 (a KF19 vector with one floating base per vector) (spec §2.5).
- **The nonlinearities** are tables: σ, SiLU, exp, tanh at two scales, softplus. Each has a fixed input resolution
  (spec §5).
- **The norms** take an integer square root (rounded down) and divide with one rounding to their output grids
  (spec §6.2).
- **The expert activations** are quantized to MXFP8 (8-bit E4M3 with a shared scale per 32 values) before the expert
  products (spec §4.3).

## How far it is from the float model

Against the publisher's own served model, on the whole 93-layer checkpoint, K3-Q's most likely next token is the
served model's at **446 of 451** positions (~99%). At the 5 others the served model itself was at a near coin flip
between its top two tokens (between 50.4 / 49.6 and 57.2 / 42.8); where the two agree, K3-Q's median split between its
first and second choice is about 99.8 / 0.2. The table, the method, and a distribution-level comparison against a
float32 forward pass are in [fidelity](fidelity.md).
