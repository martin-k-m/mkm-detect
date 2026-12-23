#!/usr/bin/env bash
# One command: get quorum, test the generator, make traces, test, train, report.
#   ./run.sh           the full run behind results/ (about an hour and a half on 6 cores)
#   ./run.sh quick     the whole pipeline on a few hundred seeds, into results-quick/
#   ./run.sh show 5086 look at one seed
#   ./run.sh test      only the Go and Python tests
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WORK="$HERE/.work"
Q="$WORK/quorum"
COMMIT=44be132
MODE=${1:-full}

mkdir -p "$WORK"
# mkm-raft was called quorum; its Go module still is.
[ -d "$Q/.git" ] || git clone --quiet https://github.com/martin-k-m/mkm-raft "$Q"
git -C "$Q" checkout --quiet "$COMMIT"
mkdir -p "$Q/cmd/quorum-trace"
cp "$HERE/gen/main.go" "$HERE/gen/main_test.go" "$Q/cmd/quorum-trace/"
cp "$HERE/gen/zz_tap.go" "$HERE/gen/zz_tap_test.go" "$Q/internal/testsim/"
(cd "$Q" && go build -o "$WORK/quorum-trace" ./cmd/quorum-trace)
cd "$HERE"

go_tests() { (cd "$Q" && go test -count=1 ./cmd/quorum-trace ./internal/testsim); }
py_tests() {
  "$WORK/quorum-trace" -start 0 -n 400 -out "$WORK/traces-400.jsonl.gz"
  TRACES="$WORK/traces-400.jsonl.gz" uv run --locked pytest -q "$@"
}
pipeline() { # out directory, then extra flags for qa.train
  local out=$1
  shift
  uv run --locked python -m qa.train --generator "$WORK/quorum-trace" \
    --scores "$WORK/scores-$MODE.npz" --model "$WORK/cnn.pt" "$@"
  uv run --locked python -m qa.report --scores "$WORK/scores-$MODE.npz" --out "$out"
}

case "$MODE" in
show)
  SEED=${2:?usage: ./run.sh show SEED [KIND]}
  "$WORK/quorum-trace" -start "$SEED" -n 1 -kind "${3:-}" -out "$WORK/one.jsonl.gz"
  uv run --quiet python -m qa.show "$WORK/one.jsonl.gz" --model "$WORK/cnn.pt"
  ;;
test)
  go_tests
  py_tests
  ;;
quick)
  pipeline results-quick --quick
  ;;
full)
  go_tests
  # The checks on the published numbers cannot pass before they are written again.
  py_tests --ignore=tests/test_published.py
  pipeline results
  python3 tools/chart.py
  ;;
*) echo "usage: ./run.sh [full|quick|test|show SEED [KIND]]" >&2; exit 2 ;;
esac
