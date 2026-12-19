# Muse Glimmer 1.5 30B (text)

**Hardware:** gfx1150 (measured); gfx1151 and gfx90c not yet measured.
**Quantization:** MLS4 RTN, text decoder only (the vision tower is excluded by the conversion).

A dense 30B model — 52 layers, 32 attention heads with 2 KV heads, `head_dim` 128, 6656 hidden,
19968 intermediate. The architecture is not Qwen-shaped:

- Weightless RMS norm of Q and K before RoPE, with a Q scale of 3.87 (`qk_scale_factor`) and K unscaled.
- Every fourth layer is NoPE (no position embeddings, `layer_rope_theta == 0`) with **full** attention;
  the other three are RoPE layers (theta 500000) with a **sliding window** of 2048.
- A separate attention gate: `o_proj(attn · sigmoid(gate_proj(x)))`.
- Centered RMS norms (`MuseGlimmerTextCenteredRMSNorm`) on every residual branch — `x·rsqrt(mean(x²)+eps)·(1+w)`,
  stored as `w`, eps 1e-5 on the input/pre-FFN norms and 1e-8 (`post_norm_eps`) on the two post norms —
  so both the attention and the FFN output are normalized before they join the residual stream.
- Logits pass through the soft cap `20·tanh(logits · 0.19612 / 20)` (`output_multiplier`,
  `final_logit_softcapping`).

The template writes Harmony-style channels: an assistant turn is segments of
`<|start|>assistant to=RECIPIENT<|message|>…` closed by `<|eom|>` (turn continues) or `<|eot|>` (turn
ends). `to=self` is private reasoning, `to=user`/`to=commentary` are text, and any other recipient is a
tool call written as atem XML. The API splits the stream on those markers (the `channel` turn format).

## Platforms

| Platform | File | Prefill | Decode | Notes |
|---|---|---|---|---|
| gfx1150 | `muse-glimmer-1.5-30b-text-mls4.malleus` | see bench below | see bench below | measured |
| gfx1151 | not measured | not measured | not measured | — |
| gfx90c | not measured | not measured | not measured | — |
| CPU | not measured | not measured | not measured | — |

## Speed (2026-12-19, gfx1150, Malleus release build, branch `feat/muse-glimmer`)

`malleus bench --model muse-glimmer-1.5-30b-text-mls4.malleus --prompt 512 --decode 64 --chunk 512`,
Framework 16, Radeon 890M (16 CU), 93 GiB shared GTT:

| prompt | decode | prefill | decode |
|---|---|---|---|
| 512 tok | 64 tok | **28.9 tok/s** (pp512, 17.71 s) | **1.97 tok/s** (tg64) |

Bench decode is raw single-stream decode with no speculative draft. A separate served measurement
(`serve`, short prompt, `--think`) reached ~3-4 tok/s decode and 45-49 tok/s TTFT-prefill.

Dense 30B at 4-bit is bandwidth bound: 17.8 GB of weights per token against ~80 GB/s of measured
memory bandwidth (`malleus bench-bw`) is a roofline of ~4.5 tok/s, so the decode number is the machine,
not the kernels.

## At depth

Not measured. The page carries short-prompt bench numbers only; prefill/decode at depth and recall
(`bench/needle.py`) are open.

## Known limits (first version)

- **Prefill on full-attention layers scales with context length**: `muse_attn` walks the keys one at a
  time with three barriers per key, so the NoPE/full-attention layers (every fourth) get slow at long
  context. This is a correctness-first kernel, not a tuned one.
- **Sliding-window layers allocate K/V for the whole context**, not the 2048-token window — memory
  overhead on every RoPE layer rather than a rolling window.
- **Batching is excluded** for the family until `muse_attn` is validated under batching.
- **Vision is out of scope**: the converter keeps the text decoder and `lm_head` only.
- Long-context prefill/decode at depth and recall are **not measured** (see "At depth" above).

## Quality (2026-12-19, gfx1150)

`malleus golden` of the MLS4 file against bf16 references generated with `scripts/golden.py --cpu`
(transformers git main, `MuseGlimmerForConditionalGeneration`, chat template at `reasoning_effort=low`),
20 text prompts:

- **last-token top1: 20/20**, worst last-token KL 0.00002 (one prompt 0.00002, the rest 0.00000);
- all-position argmax agreement 71.03 % (4-bit divergence compounds across positions; the decisive
  last-token distribution is exact).

The reference generator gained a CPU text-only path and Muse's conditional-generation class so this
gate can be re-run on a host without a torch GPU. The reference blobs are large and stay out of the
repo; regeneration is one `scripts/golden.py --cpu --skip-images --skip-greedy` run.
