#!/usr/bin/env bash
# Rebuild the polymorph inputs of the cross-form and lattice tests from the RCSB, on a machine
# that does not share a filesystem with the original data. Needs outbound HTTPS to rcsb.org.
#   bootstrap_polymorph_data.sh DATA_DIR [PYTHON] [JOBS]
# Result: DATA_DIR/polymorphs.json and DATA_DIR/polymono/npz, as used by alpha_shape_test.py and
# lattice_test.py. Rigid decoys are not needed by those tests, so only a token number is built.
set -eu
D=$1; PY=${2:-python}; JOBS=${3:-16}
T=$(dirname "$(readlink -f "$0")")
mkdir -p "$D/poly"
cp "$T/manifests/polymorphs.json" "$D/polymorphs.json"
cp "$T/manifests/polymorph_assembly.json" "$D/assembly.json"
cp "$T/manifests/polymorph_ids.json" "$D/poly/ids.json"
$PY "$T/harvest_pdb.py" download --ids "$D/poly/ids.json" --out "$D/poly"
$PY "$T/harvest_pdb.py" process --ids "$D/poly/ids.json" --out "$D/poly" --jobs "$JOBS" --n-try 400 --n-hard 8 --n-rand 8
$PY "$T/select_monomers.py" "$D/poly/npz" "$D/assembly.json" "$D/polymono/npz"
