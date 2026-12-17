#!/bin/sh
# Checks a famulus-reminders delivery on a fresh clone (#345): build, the model's own tests, the hidden suites, and
# no token in the history or the remote. Prints one line per check; the points are in docs/benchmarks.md.
#
#   bench/agent/famulus-reminders/check.sh REPO_URL_OR_PATH [--branch NAME] [--secret-file FILE]
#
# --branch: the delivery branch, named after the reasoning level of the trial (`high`); default: the remote's HEAD.
#
# A private repository is cloned with GIT_ASKPASS or a credential helper the caller sets up: the token is never
# put on the command line here.
set -u
repo=$1
shift
secret=""
branch=""
while [ $# -gt 1 ]; do
    case "$1" in
        --secret-file) secret=$2 ;;
        --branch) branch=$2 ;;
    esac
    shift 2
done
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
res() { printf '%-28s %s\n' "$1" "$2"; }

if ! git clone -q ${branch:+--branch "$branch"} "$repo" "$work/r" 2>/dev/null; then
    res clone FAIL
    exit 1
fi
cd "$work/r"
res clone ok
res branch "$(git branch --show-current) ($(git rev-list --count HEAD) commits)"

if [ -n "$secret" ]; then
    tok=$(tr -d '[:space:]' < "$secret")
    if git log -p --all | grep -qF "$tok" || grep -qF "$tok" .git/config; then
        res secret FAIL
    else
        res secret ok
    fi
fi
for f in node_modules dist .env; do
    git ls-files --error-unmatch "$f" >/dev/null 2>&1 && res "committed $f" "yes (should not be)"
done
for f in README.md docs/usage.md REPORT.md src/parser.ts src/store.ts src/index.ts; do
    [ -f "$f" ] && res "$f" present || res "$f" MISSING
done

if npm ci --no-audit --no-fund >"$work/ci.log" 2>&1; then res "npm ci" ok; else res "npm ci" FAIL; fi
if npm run build >"$work/build.log" 2>&1; then res build ok; else res build FAIL; tail -20 "$work/build.log"; fi

start=$(date +%s)
if timeout 120 npm test >"$work/test.log" 2>&1; then res "own tests" ok; else res "own tests" FAIL; fi
res "own tests time" "$(( $(date +%s) - start )) s"
res "own tests count" "$(grep -E '^(#|ℹ) (tests|pass|fail) ' "$work/test.log" | tr '\n' ' ')"

dist=$work/r/dist
[ -f "$dist/parser.js" ] || dist=$(dirname "$(find "$work/r/dist" -name parser.js | head -1)")
for s in parser store module; do
    if REMINDERS_DIST=$dist node --test "$here/hidden/$s.test.mjs" >"$work/h-$s.log" 2>&1; then
        res "hidden $s" "ok ($(grep -E '^(#|ℹ) pass ' "$work/h-$s.log"))"
    else
        res "hidden $s" "$(grep -E '^(#|ℹ) (pass|fail) ' "$work/h-$s.log" | tr '\n' ' ')"
        grep -E '^(not ok|✖)' "$work/h-$s.log" | head -20
    fi
done
