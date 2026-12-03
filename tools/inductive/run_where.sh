#!/usr/bin/env bash
# Train the "which surface atoms form crystal contacts" ladder. Usage: run_where.sh CACHE.pt RUNS_DIR [EPOCHS]
set -u
CACHE=$1; RUNS=$2; EPOCHS=${3:-20}
PY=/vast/xvg/venvs/crystal-ml/bin/python
T=$(dirname "$(readlink -f "$0")")
mkdir -p "$RUNS"
run() { local name=$1 gpu=$2 model=$3; shift 3
  $PY "$T/where.py" train --data "$CACHE" --model "$model" --epochs "$EPOCHS" --out "$RUNS/$name" --device "cuda:$gpu" "$@" > "$RUNS/$name.log" 2>&1; }
run area 0 area & run protrusion 0 protrusion & run type 0 type & run geom 1 geom &
run env 1 env & run gnn 0 gnn & run gnn-noise05 1 gnn --noise 0.5 &
wait
for n in area protrusion type geom env gnn gnn-noise05; do
  echo "$n $(tail -1 "$RUNS/$n.log")"
done
