#!/usr/bin/env bash
# One command: get quorum, test the generator, make traces, test, train, report.
#   ./run.sh           the full run behind results/ (6000 seeds)
#   ./run.sh quick     a small run to watch it work (400 seeds, results-quick/)
#   ./run.sh show 3006 look at one seed
#   ./run.sh test      only the Go and Python tests, on 400 seeds (what CI runs)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WORK="$HERE/.work"
Q="$WORK/quorum"
COMMIT=44be132
MODE=${1:-full}

mkdir -p "$WORK"
[ -d "$Q/.git" ] || git clone --quiet https://github.com/martin-k-m/quorum "$Q"
git -C "$Q" checkout --quiet "$COMMIT"
mkdir -p "$Q/cmd/quorum-trace"
cp "$HERE/gen/main.go" "$HERE/gen/main_test.go" "$Q/cmd/quorum-trace/"
cp "$HERE/gen/zz_tap.go" "$HERE/gen/zz_tap_test.go" "$Q/internal/testsim/"
(cd "$Q" && go build -o "$WORK/quorum-trace" ./cmd/quorum-trace)
cd "$HERE"

case "$MODE" in
show)
  SEED=${2:?usage: ./run.sh show SEED}
  "$WORK/quorum-trace" -start "$SEED" -n 1 -out "$WORK/one.jsonl.gz"
  MODEL=results/cnn.pt
  [ -f "$MODEL" ] || MODEL=results-quick/cnn.pt
  uv run --quiet python -m qa.show "$WORK/one.jsonl.gz" --model "$MODEL"
  exit 0
  ;;
test)
  (cd "$Q" && go test -count=1 ./cmd/quorum-trace ./internal/testsim)
  "$WORK/quorum-trace" -start 0 -n 400 -out "$WORK/traces-400.jsonl.gz"
  TRACES="$WORK/traces-400.jsonl.gz" uv run --locked pytest -q
  exit 0
  ;;
full) N=6000 OUT=results ARGS="--seeds 6" ;;
quick) N=400 OUT=results-quick ARGS="--epochs 8 --seeds 1 --no-holdout" ;;
*) echo "usage: ./run.sh [full|quick|test|show SEED]" >&2; exit 2 ;;
esac

(cd "$Q" && go test -count=1 ./cmd/quorum-trace ./internal/testsim)
"$WORK/quorum-trace" -start 0 -n "$N" -out "$WORK/traces-$N.jsonl.gz"
# The test seeds (the last sixth) again with no fault, as a control.
"$WORK/quorum-trace" -healthy -start $((N * 5 / 6)) -n $((N - N * 5 / 6)) -out "$WORK/twins-$N.jsonl.gz"
TRACES="$WORK/traces-$N.jsonl.gz" uv run pytest -q
# shellcheck disable=SC2086
uv run python -m qa.train --data "$WORK/traces-$N.jsonl.gz" --twins "$WORK/twins-$N.jsonl.gz" \
  --out "$OUT" $ARGS
# The same again without the log-length inputs, to see how much they matter.
if [ "$MODE" = full ]; then
  uv run python -m qa.train --data "$WORK/traces-$N.jsonl.gz" --twins "$WORK/twins-$N.jsonl.gz" \
    --out "$OUT/without-log-lengths" --without len_low,len_high --seeds 6 --no-holdout
  # And with the CNN trained as it was before its inputs were scaled, for the before and after.
  uv run python -m qa.train --data "$WORK/traces-$N.jsonl.gz" --twins "$WORK/twins-$N.jsonl.gz" \
    --out "$OUT/before-scaling" --raw-inputs --seeds 6 --no-holdout
fi
