# Qwen4-35B-A3B

**Hardware:** gfx1150 and gfx1151 (the gates need `MALLEUS_MOE_W4A4=0` on gfx1151; 1M measured on gfx1151); not the
CPU. **Quantization:** MLS4 with GPTQ on 490/520 tensors, the hyper-connection mixers MLS4 in decode (calibrated) with
an MLS8 copy for the prefill.

The newest GPU model and the first `qwen4_moe` checkpoint Malleus carries. It is the Qwen3.8-Flash-Next graph at a
different size: 40 layers `[lin, lin, lin, full] × 10`, hidden 2048, 256 routed experts top-8 (inter 512) plus a
shared expert, hyper-connections of 4 streams at rank 256, one PLE layer, the QSA indexer and one MTP layer. Text and
images: the vision tower (27 layers, the Qwen3.5 one) is in the file at bf16 and runs through the shared Qwen vision
path; checked by hand on gfx1150, no image gate yet. The window is native (`max_position_embeddings` 1 048 576, rope theta 1e7,
no YaRN).

## Files

| File | Contents | On disk |
|---|---|---|
| `qwen4-35b-a3b-mls4.malleus` (published 2026-12-05) | one MLS4 copy, GPTQ on 490/520 tensors (128 × 2048 tokens, `scripts/calibrate.py --hc`), mixers MLS4 + their MLS8 prefill copy (`convert --hc-mls4`); sha256 `9840ec0c…` | 42.2 GB |

Of the 42.2 GB, ~22 GB are weights (~21 GB live on the device) and ~20 GB are the PLE n-gram table, read by row
from the file. It replaced, under the same name, the round-to-nearest file of 2026-12-04 (mixers MLS8, 41.9 GB).
v0.1.9 loads it and gives the same gates as `main`.

## Platforms

| Platform | Runs | Best file | Notes |
|---|---|---|---|
| gfx1150 (Radeon 890M) | yes: 615 tok/s prefill at 128K, 25.4-25.9 tok/s serial decode, ~30 served with MTP | `qwen4-35b-a3b-mls4.malleus` | 1 draft (`MALLEUS_SPEC_DRAFTS=1`, in the run profile). Needs ~21 GB + 33 KB a token of GTT: 256K fits a 48 GB GTT, `MALLEUS_CTX=auto` picks 875 520 tokens on a 96 GB GTT. |
| gfx1151 (Radeon 8060S) | yes: 1813 tok/s prefill at 128K, 942 at 1M; ~46-48 tok/s serial decode, 66-67 served | `qwen4-35b-a3b-mls4.malleus` | `MALLEUS_MOE_W4A4=0` and 2 drafts (both in the run profile). 1M fits a 128 GB machine. An MLS8 variant would fit too and is open (#227). |
| CPU | no | — | Malleus has no CPU path for this family. |

## Quality (gfx1150)

`golden` over 20 prompts at `--ctx 4096` against a layer-by-layer bf16 reference from `scripts/ref_layerwise.py`
(transformers 5.26.0). The published file is the last column; the others are the steps that led to it.

| Gate | RTN (2026-12-04) | GPTQ, mixers MLS8 | GPTQ, mixers MLS4 RTN | **published** |
|---|---|---|---|---|
| `golden` last-token top-1 | 14/20 | 15/20 | — | **15/20** |
| `golden` all-position argmax | 79.96 % | 81.73 % | — | **753/903 (83.39 %)** |
| `golden` worst KL | 9.36 | 7.05 | — | **1.06** |
| `golden --decode` | 78.96 %, KL 8.22 | 82.83 %, KL 5.29 | 79.96 %, KL 3.04 | **744/903 (82.39 %), KL 2.12** |
| `spec-exact` | identical | identical | identical | **identical** |

On gfx1151 the gates need **`MALLEUS_MOE_W4A4=0`**: on the RTN file the int4-activation expert prefill, that
machine's default, gave 15/20 and 74.86 % for +6 % of prefill (2125 against 2001 tok/s at 8K, 1914 against 1813 at
128K, interleaved). The published file is still to be gated on gfx1151.

The 4 bits cost more here than on the other 35B-A3B: streaming the engine's state into each bf16 layer gives a local
block error of 7-28 %, with no outlier layer. Keeping every attention projection at 8 bits leaves the argmax at
78.85 %, so the routed experts at 4 bits are what pays. GPTQ with the mixers calibrated too (#226) took the worst KL
from 9.36 to 1.06; the 8-bit variants (#227) are the open lever.

## Speed

`malleus bench --prompt 512 --decode 16 --chunk 8192 --depth N` (pp8192 / tg16 at that depth, fill time), gfx1150 with
the indexer defaults of #225, gfx1151 with `MALLEUS_MOE_W4A4=0`. Measured on the RTN file: the published one has the
same prefill and a faster decode (mixers at 4 bits, 25.4-25.9 against 22.9-23.5 tok/s serial on gfx1150, same
commit).

**As the context grows**: on gfx1151 the decode keeps **95 %** of its 8K speed at 1M (43.1 against 45.2 tok/s) and
the prefill **47 %** (942 against 2001); on gfx1150 neither drops up to 128K (565 → 615 tok/s prefill, 23.6 → 23.4 decode:
the sparse indexer selection makes the deep prefill cheaper than the short one). Recall: 6/6 at 253K on gfx1150, 4/4 at 1M on gfx1151.

| depth | gfx1150 pp / tg, fill | gfx1151 pp / tg, fill |
|---|---|---|
| 8K | 565 / 23.6 tok/s | 2001 / 45.2 tok/s |
| 128K | 615 / 23.4 tok/s, 232 s | 1813 / 45.9 tok/s, 74 s |
| 256K | ~600 tok/s (needle), 422 s | 1714 / 45.0 tok/s, 145 s |
| 512K | — | 1294 / 44.5 tok/s, 340 s |
| 1M | not measured (needs a 96 GB GTT) | **942 / 43.1 tok/s, 828 s** |

The serial decode is 22.8-23.3 tok/s on gfx1150 and 48.1 on gfx1151. The MTP head is what goes past it: on gfx1151
`malleus run --spec N` gives 70.8 / 78.2 / **80.1** tok/s on a code prompt (N = 1/2/3) and 59.9 / 60.0 / 61.6 on
prose; served, the best is **2 drafts, 65.8-67 tok/s** (`MALLEUS_SPEC_DRAFTS`). On gfx1150 the best is 1 draft,
30.5 against 23.2 serial on code. The first file's MTP was measured at 46 % of drafts accepted. A verify of 1-3 drafts costs 52.7-76.0 ms plus
4.7-8.9 ms of drafting on gfx1150 (the serial step is 43 ms), and 24.0-29.5 + 2.1-3.8 ms on gfx1151 (serial 20.7 ms).

## Context and memory

Native 1 048 576: a session is ~33.7 GiB of state, and `serve` at `MALLEUS_CTX=1048576` holds **59.4 GiB** on the
device. `bench/needle.py` recalls the fact **6/6** on gfx1150 at 124K and 253K tokens (English filler) and **4/4**
on gfx1151 at 543K and 1 028 200 tokens (Italian; the three 1M requests take 793 s each, decode 36-54 tok/s).

## Where the time goes

- Prefill (gfx1150, pp8192): hyper-connections 26 %, routed MoE 25 %, dense 4-bit GEMMs 20 %, attention 11 %,
  DeltaNet 7.5 %, indexer 2.3 %, 12.7 % idle. The 4-stream residual is f32 `[T, 8192]`, read and written several
  times per layer; the stream-major mix tile (#243) took `gemm_i8_hcmix` from 16.0 to 7.6 ms a launch (+3.2 % on
  gfx1151, +5-13 % on gfx1150).
- Decode (gfx1150): the two hyper-connection mixers are 12 ms of a 44.6 ms step (27 %), the dense GEMVs 16 ms, the
  MoE 9.4 ms. The 4-bit step reads ~1.6 GB, so on gfx1151 (231 GB/s) it runs at a third of the bandwidth.

Open: [decode and prefill efficiency on gfx115x #259](https://github.com/duckpage/malleus/issues/259), [MLS8 variant
#227](https://github.com/duckpage/malleus/issues/227), [`--int8-attn` names #231](https://github.com/duckpage/malleus/issues/231).
Done: prefill on gfx1150 (#232), GPTQ and the mixers at MLS4 (#226).
