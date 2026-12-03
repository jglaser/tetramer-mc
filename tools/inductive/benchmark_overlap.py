#!/usr/bin/env python3
"""List harvested entries that share >= 30% sequence identity with any of the 30 benchmark
structures. These are forced into the test split so that the benchmark families are never
seen in training (true zero-shot for the morph-mc nucleation benchmark).

  benchmark_overlap.py NPZ_DIR OUT_JSON
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import gemmi
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from geom import REPO, shape_path  # noqa: E402

ONE = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I", LEU="L",
           LYS="K", MET="M", PHE="F", PRO="P", SER="S", THR="T", TRP="W", TYR="Y", VAL="V")


def seq_from(resname, resnum):
    seen, out = set(), []
    for r, n in zip(resname, resnum):
        if n not in seen:
            seen.add(n)
            out.append(ONE.get(str(r), "X"))
    return "".join(out)


def bench_seqs():
    lib = json.loads((REPO / "examples/polymorphs/polymorph-contact-library.json").read_text())
    out = {}
    for p in lib["polymorphs"]:
        sh = json.loads(shape_path(p["polymorph"]).read_text())
        out.setdefault(p["protein_family"], seq_from([a[0] for a in sh["atom_names"]], [a[1] for a in sh["atom_names"]]))
    return out


BENCH = None


def identity(a, b):
    r = gemmi.align_string_sequences(list(a), list(b), [])
    return r.match_count / max(min(len(a), len(b)), 1)


def one(path):
    global BENCH
    if BENCH is None:
        BENCH = bench_seqs()
    d = np.load(path, allow_pickle=False)
    s = seq_from(d["resname"], d["resnum"])
    best = max(((identity(s, b), fam) for fam, b in BENCH.items()), default=(0.0, ""))
    return Path(path).stem, best[0], best[1]


def main():
    files = sorted(str(f) for f in Path(sys.argv[1]).glob("*.npz"))
    with Pool(32) as pool:
        rows = pool.map(one, files, chunksize=16)
    hit = {pid: (round(i, 3), fam) for pid, i, fam in rows if i >= 0.30}
    Path(sys.argv[2]).write_text(json.dumps(sorted(hit)))
    print(len(hit), "of", len(rows), "harvested entries overlap benchmark families:")
    for pid, (i, fam) in sorted(hit.items(), key=lambda kv: kv[1][1]):
        print(f"  {pid}  {fam:18s} identity {i:.2f}")


if __name__ == "__main__":
    main()
