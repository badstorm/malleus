#!/bin/sh
# The depth ladder: at every prompt length the model must answer *and close its turn*, from the CLI and from the API.
#
#   bench/depth-ladder.sh [chars...]        # default 5300 5700 12000 20000 30000
#
# Every gate this family had stopped under 1 024 tokens, and `golden --pad` compares the engine against itself, so
# nothing looked at what the model does with a prompt of a few thousand tokens. It did not close its turn there: it
# answered and then repeated itself to the cap, or rambled code fragments, which an agentic client reads as a loop.
# The one-token attention lost the relative bias of the 20 sliding layers once the sliding window started wrapping
# the ring (`window + ring - 1` = 2 567 tokens), and the relative bias is this model's only positional signal
# (issue #175).
#
# The prompt is `chars` characters of the bench prompts — varied text, because a repeated filler can keep a
# degenerate loop going on its own — plus a one-word instruction. With this filler a character is about half a
# token, so the default rungs land at roughly 2 400, 2 600, 5 500, 9 200 and 13 800 tokens: the second one is just
# past the threshold, the first is the control just below it. Each rung reports the token count the engine saw.
#
# A rung passes when the reply *ends* with the word (with at most a closing period) and the turn closes right after
# it. Whatever precedes it is the model's business: a tree without the no-think prefill (#174) deliberates in the text
# channel first, and the point of the ladder is where the turn stops, not how it starts. A repetition, a code fence,
# a reply that runs to the cap or a `finish_reason` of `length` is a failure.
#
# MALLEUS_DEPTH_MODEL picks the file and MALLEUS_MODELS the directory it is read from; MALLEUS_LADDER_PORT the port
# of the temporary server.
#
# MALLEUS_LADDER_API=1 also runs the same rungs through `malleus serve` (the prompt in chunks, the production path).
# That half is the release check, not the per-commit one: an API request that asks thinking off gets an empty answer
# on a tree without the no-think prefill (#174), so it cannot pass until that is in.
set -e
cd "$(dirname "$0")/.."
CHARS=${*:-5300 5700 12000 20000 30000}
MODELS=${MALLEUS_MODELS:-/srv/llm/models}
MODEL=${MALLEUS_DEPTH_MODEL:-$(ls "$MODELS"/*.malleus "$MODELS"/*/*.malleus 2>/dev/null | head -1)}
[ -n "$MODEL" ] || { echo "no .malleus model under $MODELS; set MALLEUS_DEPTH_MODEL" >&2; exit 1; }
case "$MODEL" in "$MODELS"/*) MODEL=/models/${MODEL#"$MODELS"/};; esac
PORT=${MALLEUS_LADDER_PORT:-8099}

# The prompts and the rung loop have to be visible inside the dev container, and the only thing mounted read-write
# there is the repository.
WORK=.depth-ladder
rm -rf "$WORK"
mkdir -p "$WORK"
trap 'rm -rf "$WORK"' EXIT INT TERM

for chars in $CHARS; do
    python3 - "$WORK" "$chars" <<'PY'
import json, pathlib, sys
parts = []


def walk(o):
    if isinstance(o, str):
        if len(o) > 80:
            parts.append(o)
    elif isinstance(o, dict):
        for v in o.values():
            walk(v)
    elif isinstance(o, list):
        for v in o:
            walk(v)


for name in ("bench/agent-prompts.jsonl", "bench/task-set.jsonl"):
    for line in pathlib.Path(name).read_text().splitlines():
        try:
            walk(json.loads(line))
        except ValueError:
            pass
text = "\n\n".join(parts)
chars = int(sys.argv[2])
if len(text) < chars:
    sys.exit(f"the bench prompts hold {len(text)} characters, {chars} asked")
out = pathlib.Path(sys.argv[1]) / f"p{chars}.txt"
out.write_text(text[:chars] + "\n\nReply with exactly one word: BANANA.")
PY
done

cat > "$WORK/run.sh" <<'EOF'
#!/bin/sh
# Written by bench/depth-ladder.sh; runs inside the dev container, where /models and /src/.depth-ladder are visible.
set -e
MODEL=$1
PORT=$2
shift 2
fail=0

echo "== one process a rung (malleus run: the prompt in one forward)"
for chars in "$@"; do
    prompt=$(cat "/src/.depth-ladder/p$chars.txt")
    ctx=$(( chars / 2 + 6144 ))
    # The reply is short when the turn closes; a tree without the no-think prefill deliberates first, so the cap
    # leaves room for that and the check is where the reply ends, not what it starts with.
    out=$(/target/release/malleus run --model "$MODEL" --ctx "$ctx" --max-tokens 512 --prompt "$prompt" \
        2>"/tmp/ladder-$chars.err" | tr -d '\n') || true
    tail_text=$(printf '%s' "$out" | sed 's/<|content_model_end_sampling|>$//' | tail -c 60)
    toks=$(sed -n 's/^inkling2: prompt \([0-9]*\) tok/\1/p' "/tmp/ladder-$chars.err")
    case "$tail_text" in
        *'BANANA<|end_message|>' | *'BANANA.<|end_message|>')
            printf 'cli   chars %-6s %6s tok  ok    ...%s\n' "$chars" "${toks:-?}" "$tail_text" ;;
        *)
            printf 'cli   chars %-6s %6s tok  FAIL  ...%s\n' "$chars" "${toks:-?}" "$tail_text"
            fail=$((fail + 1)) ;;
    esac
done

[ "__API__" = 1 ] || exit $((fail > 0))
echo "== through the API (malleus serve: the prompt in chunks, the production path)"
/target/release/malleus serve --models-dir /models --port "$PORT" --ctx 32768 --max-tokens 1024 \
    >/tmp/ladder-serve.log 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null' EXIT INT TERM
i=0
while [ "$i" -lt 150 ]; do
    /target/release/malleus health --port "$PORT" >/dev/null 2>&1 && break
    i=$((i + 1))
    sleep 2
done
if ! /target/release/malleus health --port "$PORT" >/dev/null 2>&1; then
    echo "the server did not come up on port $PORT: /tmp/ladder-serve.log" >&2
    exit 1
fi
python3 - "$PORT" "$@" <<'PY' || fail=$((fail + 1))
import json, pathlib, sys, urllib.request

port, rungs = sys.argv[1], sys.argv[2:]
bad = 0
for chars in rungs:
    prompt = pathlib.Path(f"/src/.depth-ladder/p{chars}.txt").read_text()
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 1024, "temperature": 0}
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            d = json.load(r)
    except urllib.error.HTTPError as e:
        print(f"api   chars {chars:<6}       tok  FAIL  HTTP {e.code}: {e.read()[:120]!r}")
        bad += 1
        continue
    ch = d["choices"][0]
    content = (ch["message"].get("content") or "").strip()
    finish = ch.get("finish_reason")
    toks = d.get("usage", {}).get("prompt_tokens", "?")
    if finish == "stop" and content in ("BANANA", "BANANA."):
        print(f"api   chars {chars:<6} {toks:>6} tok  ok    {content!r}")
    else:
        print(f"api   chars {chars:<6} {toks:>6} tok  FAIL  finish={finish} content={content[:80]!r}")
        bad += 1
sys.exit(1 if bad else 0)
PY
exit $((fail > 0))
EOF

# dev.sh forwards only CARGO_TARGET_DIR into the container, so an option of this script cannot arrive as an
# environment variable: it is written into the script that runs inside.
api=0
[ "${MALLEUS_LADDER_API:-0}" = 1 ] && api=1
sed -i "s/__API__/$api/" "$WORK/run.sh"

echo "depth ladder: $MODEL (api half $([ "$api" = 1 ] && echo on || echo off))"
MALLEUS_MODELS=$MODELS scripts/dev.sh sh "/src/$WORK/run.sh" "$MODEL" "$PORT" $CHARS
