# NemoChonk-Nano-95B-A7B (draft)

**Not published.** The file names and the numbers below are work in progress (#359), not a download.

`mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 Nano), under the Mistral 5 Ecosystem Open-Weight License (a modified MIT: attribution in every copy, and a separate commercial license from Mistral for a model-as-a-service business or above 1 billion USD of yearly revenue): a 95B / 7B-active hybrid. 40 blocks of one
mixer and at most one feed-forward: 32 Gated DeltaProduct mixers (24 heads, three Householder steps) and 8 sparse
MQA mixers (16 query heads, one K/V head of 256, no positions, a ReLU indexer that keeps 2048 keys per query past
2048 tokens), a latent MoE (512 experts, 10 active, latent 768) on 28 blocks and a dense feed-forward on 4, joined by
a wide residual of three streams. Native window 1 048 576. Text only so far: the vision tower and the MTP heads are
not ported yet.

## Files

| file | dense linears | experts | on disk | on the device |
|---|---|---|---|---|
| `nemochonk-nano-95b-a7b-mls4-mls8.malleus` | MLS4 (decode) + MLS8 copy (prefill), head MLS8 | MXFP4 as released | 59.9 GB | 55.5 GB |

The routed experts stay in the release's MXFP4: requantizing them to MLS4 adds 10.5 % weight error, as much as
round-to-nearest on a Gaussian, for no gain in bytes. Their prefill GEMMs widen the e2m1 codes to int8 exactly (the
four exponents of a 128-group span at most 3 steps on the release).

```sh
malleus convert --model /models/nemochonk-src --out /models/nemochonk-nano-95b-a7b-mls4-mls8.malleus \
  --prefill-int8 --mls4-from /calib/nemochonk-nano
```

## Quality

Against the f32 reference of `scripts/nemochonk_ref.py` (the release's FP8 weights rounded as deployed), 20 prompts,
gfx1150, prefill:

| file | last-token top-1 | all-position argmax | worst KL |
|---|---|---|---|
| dense MLS8 + MLS8 copy (prefill reads the copy) | 20/20 | 659/741 (88.9 %) | 0.0046 |
| *the reference with the deployment's MXFP8 activations* | — | 627/741 (84.6 %) | — |

With the linears in bf16 the engine matches the reference at every position: the misses are the rounding, on
positions the deployment's own activation rounding moves further. Decode reads the MLS4 linears; its golden with the
GPTQ file is not measured yet.

Agent task (`docs/benchmarks.md#agent-tasks`), cloud baseline: `mistralai/mistral-5-nano` on OpenRouter (Mistral
provider), pi 1.10.0 at `high`: **98.6**, 5.8 min, 43 turns. The local run is not measured yet.

## Speed

gfx1150, `malleus bench`, 2026-12-19, branch `feat/nemochonk`:

| file | pp512 | pp2048 | tg32 |
|---|---|---|---|
| `nemochonk-nano-95b-a7b-mls4-mls8.malleus` | 195 tok/s | 215 tok/s | 17.2 tok/s |

At depth: not measured. Recall at depth: not measured.

## Platforms

| platform | status |
|---|---|
| gfx1150 | runs (the numbers above) |
| gfx1151 | not measured; the same file fits (55.5 GB on the device) |
| gfx90c | not supported yet: the MXFP4 experts and the sparse attention have WMMA or scalar kernels only, none for the SIMD path |
| CPU | not supported yet: no CPU kernel for the MXFP4 experts or the Gated DeltaProduct |

## Open

- Vision tower and MTP (#359).
- Decode golden on the GPTQ MLS4 file; the local agent task against the cloud baseline.
- Speed and recall at depth (128K first).
