# Benchmarks

Every number in [models](models/README.md) is a single run on the machine the page names, with the run-to-run noise
below. A difference under the noise is not a difference.

## Machines

| | gfx1150 (Strix Point) | gfx1151 (Strix Halo) |
|---|---|---|
| GPU | Radeon 890M, 16 CU | Radeon 8060S, **40 CU** |
| Memory | 93.4 GiB of GTT reported by the driver (the GPU reads the model from GTT, not from the host) | **128 GB** shared |
| Bandwidth | ~80 GB/s measured read (`malleus bench-bw`) | nominal ~256 GB/s; **231 GB/s measured read** (`malleus bench-bw`, `amd_iommu=off`) |
| Stack | ROCm 7.14.1; `llama.cpp` build 12407 (`e574a17b0`) from `ghcr.io/ggml-org/llama.cpp:full-rocm` for the comparisons | same |
| Noise | ~±8 % run to run on a single run | same |

The per-architecture defaults switch with the machine (see [architecture](architecture.md#kernels)); a page that
needs an override says so, for example `MALLEUS_MOE_W4A4=0` for Qwen4-35B-A3B on gfx1151.

## Degradation with context

Malleus is built for long context, and a long context is only worth having if the model is still fast and still
right at the end of it. **Every model is measured for how much it keeps as the context grows**, not only at a short
prompt:

- **Speed at depth.** `malleus bench --depth` on one session grown in place, at a short depth and at every power of
  two the machine fits up to the native window (for example `--depth 8192,32768,131072,262144,524288,1048576`, the
  same `--chunk` throughout). Report prefill and decode at each depth, the fill time, and the deepest point as a
  share of the short one: that share is the number the model page and the "At depth" column of the
  [index](models/README.md) carry.
- **Recall at depth.** `bench/needle.py` at the same depths, the fact planted at 10 %, 50 % and 90 % of the text
  (`--pos 0.1,0.5,0.9`, the default), through the server. A model that is fast at 1M but does not recall the fact
  there has not passed.
- **Changes are judged at depth too.** A performance change is measured interleaved at a short and at a long depth
  (at least 128K where the model has it). A change that wins at 8K and loses at depth is a regression, unless the
  pull request says so and why the trade is worth it. A change to the attention, the KV cache, the indexer or the
  memory plan is measured at the deepest context the machine fits.

## How these numbers are produced

The reference tensors the quality gates compare against are published next to the model files, with the same layout
as this repo plus the logits (`golden/<model>/text/<id>/logits_last.f32`, `images/<name>/*.f32`,
`eval/topk.bin`):

```sh
hf download duckpage/malleus-golden --local-dir /srv/models/malleus-golden
```

What generated them in the first place, and what to re-run when a model changes (it needs the bf16 checkpoint and a
GPU, so it happens once per model):

```sh
# engine level, prefill and decode at each depth (synthetic tokens)
scripts/dev.sh /target/release/malleus bench --model /models/ornith-15-35b-a3b-mls4.malleus \
  --depth 0,8192,16384,32768,65536,98304,131072 --chunk 8192 --decode 64

# the same on llama.cpp
PROMPTS=8192 GEN=64 LLAMA_ARGS="-d 0,8192,16384,32768,65536,98304,131072 -n 64" \
  bench/baseline-llamacpp.sh /srv/containers/aitools/models/gguf Ornith-1.5-35B-Q4_K_M.gguf

# in service: prefill and decode from the server's own timings
python3 bench/api_bench.py http://localhost:8090 --api-key KEY \
  --prefill 512,8192,32768,131072 --decode-ctx 0,32768,131072 --max-tokens 128

# long-context recall (the filler is any long text; 520 000 characters ~ 110 000 tokens)
python3 bench/needle.py http://localhost:8090 --api-key KEY --filler book.txt \
  --chars 32000,131000,520000 --pos 0.5

# quality against the bf16 checkpoint: engine level, then through the API for another engine
scripts/golden.sh python3 scripts/golden.py --model /models/bf16/ornith-ai/Ornith-1.5-35B-A3B \
  --out /golden/ornith-15-35b --blob-dir /golden/ornith-15-35b --skip-images --skip-greedy
scripts/dev.sh /target/release/malleus golden --model /models/ornith-15-35b-a3b-mls4.malleus \
  --golden /golden/ornith-15-35b/golden.json --blobs /golden/ornith-15-35b --greedy
python3 bench/quality_api.py http://localhost:8091 --golden /golden/ornith-15-35b/golden.json \
  --tokenizer /srv/llm/models/bf16/ornith-ai/Ornith-1.5-35B-A3B/tokenizer.json
```

`scripts/golden.py` writes both `golden.json` and the blobs; the greedy reference needs the GPU for ~200 s per 128
tokens (bf16, transformers), so pass `--skip-greedy` when only the last-token distribution is needed.

A page that publishes a number names the file, the engine version, the flags and the machine; a page without them
is a page to fix, not a number to trust. The gates that keep the numbers honest are in [quality](quality.md).
