#!/usr/bin/env bash
# Lattice packing search over all polymorph proteins. Usage: run_lattice.sh DATA_DIR OUT_DIR ALPHA [SHARDS_PER_GPU] [extra args]
set -u
D=$1; OUT=$2; ALPHA=$3; PER=${4:-6}; shift 4 || shift $#
PY=/vast/xvg/venvs/crystal-ml/bin/python
T=$(dirname "$(readlink -f "$0")")
mkdir -p "$OUT"
N=$((2 * PER))
for i in $(seq 0 $((N - 1))); do
  $PY "$T/lattice_test.py" --poly "$D/polymorphs.json" --npz "$D/polymono/npz" --out "$OUT/s$i.json" --alpha "$ALPHA" \
    --n-start 1024 --shard "$i/$N" --device "cuda:$((i % 2))" "$@" > "$OUT/s$i.log" 2>&1 &
done
wait
grep -h proteins "$OUT"/s*.log | sort -t/ -k1 -n | tail -3
echo finished
