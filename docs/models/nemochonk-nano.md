# NemoChonk-Nano-95B-A7B

`mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 Nano), under the Mistral 5 Ecosystem Open-Weight License (a
modified MIT: attribution in every copy, and a separate commercial license from Mistral for a model-as-a-service
business or above 1 billion USD of yearly revenue). A 95B / 7B-active hybrid, **text + images**, 1 048 576 positions
native: 40 blocks of one mixer and at most one feed-forward — 32 Gated DeltaProduct mixers (24 heads, three
Householder steps) and 8 sparse MQA mixers (16 query heads, one K/V head of 256, no positions, a ReLU indexer that
keeps 2048 keys per query past 2048 tokens) — a latent MoE (512 experts, 10 active, latent 768) on 28 blocks and a
dense feed-forward on 4, joined by a wide residual of three streams. One MTP layer and a 30-layer vision tower
(patch 14, 2D rotary positions, 2×2 merge) ship with it.

## Files

On Hugging Face: [`duckpage/nemochonk-nano-95b-a7b-preview-malleus`](https://huggingface.co/duckpage/nemochonk-nano-95b-a7b-preview-malleus).

| file | dense linears | experts | on disk | on the device |
|---|---|---|---|---|
| `nemochonk-nano-95b-a7b-mls4-mls8.malleus` | MLS4 GPTQ (decode) + MLS8 copy (prefill), head MLS8 | MXFP4 as released | 59.9 GB | 55.5 GB |

The routed experts stay in the release's MXFP4: requantizing them to MLS4 adds 10.5 % weight error, as much as
round-to-nearest on a Gaussian, for no gain in bytes. Their prefill GEMMs widen the e2m1 codes to int8 exactly. The
MLS8 prefill copy is worth 660 against 606 of 741 positions on the golden below, for ~3.5 GB on the device. The vision
tower runs from the MLS8 copy of its linears; the MTP head is in the file, opt-in (below).

```sh
malleus convert --model /models/nemochonk-src --out /models/nemochonk-nano-95b-a7b-mls4-mls8.malleus \
  --prefill-int8 --mls4-from /calib/nemochonk-nano
```

## Quality

Against the f32 reference of `scripts/nemochonk_ref.py` (`--no-act-quant`, the release's FP8 weights rounded as
deployed), 20 prompts, 2026-12-19:

| path | last-token top-1 | all-position argmax, gfx1150 | all-position argmax, gfx1151 (v0.3.3) |
|---|---|---|---|
| prompt (MLS8 copy) | 20/20 | 660/741 (89.07 %) | 658/741 (88.80 %) |
| decode (MLS4 GPTQ) | 20/20 on gfx1151, gfx1150 not recorded | 81.24 % | 602/741 (81.24 %) |

Agent task (`docs/benchmarks.md#agent-tasks`, `famulus-reminders`, pi 1.10.0 at `high`): **98.6** on this file, the
same score and the same single failed case as `mistralai/mistral-5-nano` on OpenRouter (Mistral provider, the
release's own precision: MXFP4 experts, FP8 linears).

Vision tower against a torch f32 reference from the release weights (`scripts/nemochonk_vision_ref.py`, a 900×600
image, 1944 patches): relative error 6.0 %, mean cosine 0.998 over the image rows — closer than the same reference
computed in bf16 (11.2 %, 0.995). Through the API it reads printed text and names shapes, colours and their order.

## Speed

gfx1150 (Radeon 890M, 96 GB), `malleus bench --chunk 2048`, branch `feat/nemochonk`, 2026-12-19:

| depth | prefill | decode |
|---|---|---|
| 8K | 330 tok/s | 16.4 tok/s |
| 32K | 270 tok/s | 16.1 tok/s |
| 128K | 178 tok/s (54 % of 8K) | 13.7 tok/s (84 % of 8K) |

Recall at depth (`bench/needle.py --neutral`, a fact at 10/50/90 % of the text): 3/3 at 9K, 35K and 135K tokens.
Memory: 59.7 GiB live on the device at 409 600 tokens of context.

gfx1151 (Radeon 8060S, 128 GB), v0.3.3, `malleus bench --chunk 2048 --decode 32`, 2026-12-19:

| depth | prefill | decode |
|---|---|---|
| 8K | 851 tok/s | 35.5 tok/s |
| 32K | 764 tok/s | 34.1 tok/s |
| 128K | 536 tok/s (63 % of 8K) | 29.9 tok/s (84 % of 8K) |

Recall at depth on gfx1151 (`bench/needle.py --neutral`, served by v0.3.3 at `MALLEUS_CTX=409600`): 9/9, three
positions at each of 9K, 35K and 135K tokens; one 9K case reasoned past 2048 tokens and answered with `max_tokens 4096`.
Memory: 61.2 GiB live on the device at 409 600 tokens of context.

An image costs 1.6 s in the tower at 1944 patches (900×600, 486 prompt rows plus one break per row); the tower is
quadratic in the patches, capped at 2048 by `MALLEUS_VISION_MAX_PATCHES`.

**MTP** (`MALLEUS_NC_MTP=1`, off by default): every verified token is bit-identical to the serial step
(`malleus spec-exact`). With one draft a round, 400 tokens: 19.5 tok/s on code (79 % accepted), 17.9 on prose (61-65 %),
against 17.2 without; at three drafts a round acceptance falls to 35-55 % and decode is slower than without. It
stays opt-in until it wins on prose too.

## Platforms

| platform | status |
|---|---|
| gfx1150 | runs: text, images, the numbers above |
| gfx1151 | runs: text, the numbers above; images not measured |
| gfx90c | does not fit: ~57 GB of weights against 61 GB of memory, and the MXFP4 experts and the sparse attention have no SIMD kernels |
| CPU | not supported: no CPU kernel for the MXFP4 experts or the Gated DeltaProduct |

## Use

The model always reasons: `reasoning_effort` is `low`, `high` (default) or `max`, and `enable_thinking: false` does
not turn it off. Mistral recommends `temperature 1.0`, `top_p 1.0`, `min_p 0.005`.

## Open

- Speed on gfx1151: decode attention, the Gated DeltaProduct prefill and the launch gaps (#371).
- Images on gfx1151: not measured.
- A cheaper MTP draft: the head costs ~10 ms of a 57 ms step.
