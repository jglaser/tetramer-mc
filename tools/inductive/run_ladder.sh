#!/usr/bin/env bash
# Train the model ladder on a cached dataset. Usage: run_ladder.sh CACHE.pt RUNS_DIR [EPOCHS] [EXTRA TRAIN ARGS...]
set -u
CACHE=$1; RUNS=$2; EPOCHS=${3:-30}; shift 3 || shift $#
PY=/vast/xvg/venvs/crystal-ml/bin/python
T=$(dirname "$(readlink -f "$0")")
mkdir -p "$RUNS"
run() { # name gpu model extra...
  local name=$1 gpu=$2 model=$3; shift 3
  $PY "$T/train.py" --data "$CACHE" --model "$model" --epochs "$EPOCHS" --out "$RUNS/$name" --device "cuda:$gpu" "$@" > "$RUNS/$name.log" 2>&1
}
run burial 0 burial "$@" &
run type 0 type "$@" &
run envnotype 1 envnotype "$@" &
run env 1 env "$@" &
run gnn 0 gnn "$@" &
run gnn-noise05 1 gnn --noise 0.5 "$@" &
run unary 1 unary "$@" &
wait
for n in burial type envnotype env unary gnn gnn-noise05; do
  $PY - "$RUNS/$n/result.json" "$n" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))["result"]
t, v = r["test"], r["val"]
print(f"{sys.argv[2]:12s} test: auc {t['auc']:.3f} hard {t['auc_hard']:.3f} matched {t['auc_matched']:.3f} top1 {t['top1']:.3f} (n={t['n']}) | val matched {v['auc_matched']:.3f} | train matched {r['train']['auc_matched']:.3f}")
EOF
done
