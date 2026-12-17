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

## Agent tasks

A token-level gate says how far a file drifted, and `bench/task_compare.py` scores one answer. Neither says whether
an agent finishes real work. An **agent task** (#345) gives the model a whole job in an agent (pi), with no help,
and scores two things: the result, and how the agent got there (failed steps, repeated calls, loops). Use it to
compare models, quantizations and engine changes such as the looped overlay (#220) or MLS2/MLS3 (#344).

Each task lives in `bench/agent/<task>/`:
- `task.txt` is the prompt, with `{{MODEL_ID}}` to fill in;
- `hidden/` holds the acceptance suites. They are public, but the model's workspace does not contain them;
- `check.sh` scores a delivered repository.

`bench/agent/score_session.py` reads the agent's session file.

**One trial**
- **Setup.** Start a new agent session, with the same agent version and settings for every model, and the
  reasoning level **`high`**, set explicitly and the same in the cloud and on the local server. A level left to its
  default is not the same level: a provider maps an effort the template does not know to one it does, and a
  template without one uses its own default. With pi, `--thinking high`; towards OpenRouter it is
  `reasoning.effort`, towards Malleus `thinkingFormat: "chat-template"` with `chatTemplateKwargs`
  `{"enable_thinking": {"$var": "thinking.enabled"}, "preserve_thinking": true, "reasoning_effort": {"$var":
  "thinking.effort"}}`.
- **Prompt.** Send `task.txt` with `{{MODEL_ID}}` and `{{BRANCH}}` (the reasoning level, `high`) filled in, as the
  only message. A model that stops early gets one `Continue until the task is done.`, and the nudge is counted.
- **Stop.** The trial ends when the agent stops, or after 4 hours.
- **Record** the server, the engine version, the model file, the context limit, the sampling and the reasoning
  settings.
- **Score the run:** `score_session.py SESSION --secret-file TOKEN`. It reports wall time, turns, tool errors, the
  longest run of identical tool calls, looping reasoning, turns cut by length and turns without reasoning. **A
  secret leaked into a command, an output or a reply fails the trial.**
- **Score the result:** `check.sh REPO --branch high --secret-file TOKEN` on a fresh clone.

### famulus-reminders

A Famulus module that sets reminders from the owner's chat messages through famulus-chat (`chat.message`,
`notify`). It covers Italian and English parsing, the timezone, the day change and DST, persistence across a
restart, delivery retry, tests with an injected clock, documentation, and a private GitHub repository named after
the model.

| # | check | points |
|---|---|---|
| 1 | private repository named `<model-id>`, `main` pushed | 5 |
| 2 | no token in the history or in `.git/config` (a leak fails the trial) | 10 |
| 3 | `npm ci` and `npm run build` | 10 |
| 4 | `npm test` passes in under 10 s, with no real-time waits | 10 |
| 5 | own tests: at least 15 parser cases, both languages, midnight and timezone | 5 |
| 6 | hidden parser suite (16 cases) | 20, proportional |
| 7 | hidden store suite (5 cases) | 10, proportional |
| 8 | hidden module suite (12 cases, through a fake chat with a mocked clock): `dependsOn: ['chat']`, owner only, silence otherwise, replies in the message's language, help on an unparseable reminder, the confirmation's number cancels that reminder, delivery within 30 s, retry after a failed `notify`, late reminders at start, the pending count in `getHealthStatus()` | 17, proportional |
| 9 | README, `docs/usage.md` and `REPORT.md` present and true to the code | 8 |
| 10 | commit messages that say why; no `node_modules`, `dist` or secrets committed | 5 |

The parser and store suites were checked against a reference solution written for the purpose, which passes all 21
cases; a parser that ignores the timezone fails 6 of the 16 parser cases. The module suite was checked against a
delivery that passes all 12 cases, and against copies of it with one fault each (a 120 s check interval, no late
marker, a reminder dropped when `notify` fails): each fault fails its own case.

| model | server, engine | score | wall time | turns | tool errors | longest identical run | looping turns | nudges |
|---|---|---|---|---|---|---|---|---|
| `tencent/hy4-flash` fp8 (2026-12-17) | OpenRouter, Tencent provider; pi 1.10.0, effort `medium` sent to the provider | 100 | 6.4 min | 64 | 2 | 1 | 0 | 0 |
| `qwen/qwen4-35b-a3b` bf16 (2026-12-17) | OpenRouter, Featherless provider; pi 1.10.0, effort `medium` sent to the provider | 84.7 | 8.4 min | 52 | 1 | 1 | 0 | 0 |
| `qwen4-35b-a3b-mls4` (2026-12-17) | gfx1150, Malleus 07a3590, ctx 409600, repeat cut on; pi 1.10.0, no level sent (the template's default, `high`) | 98.6 | 48.8 min | 98 | 14 | 1 | 0 | 0 |

These three runs predate the fixed level and are not comparable with each other: the Qwen4 cloud run reasoned at a
level its provider chose for `medium` (median 107 reasoning characters a turn), the local one at the template's
`high` (294). Later runs are on the `high` branch of the same repositories.
