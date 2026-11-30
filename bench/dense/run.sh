#!/bin/sh
# Builds and runs the dense-projection microbenchmark in the dev container. Usage: bench/dense/run.sh [t] [filter]
set -e
cd "$(dirname "$0")/../.."
. bench/guard.sh
exec scripts/dev.sh sh -c "hipcc -O3 --offload-arch=\${MALLEUS_ARCH:-gfx1151} -std=c++17 -o /target/dense_bench bench/dense/bench.hip && /target/dense_bench $*"
