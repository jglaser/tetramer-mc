#!/usr/bin/env python3
"""Summarise alpha_shape_test.py output per alpha (mean over proteins, standard error).

  alpha_shape_summary.py OUT.json SHARD.json [SHARD.json ...]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

AUC = ["self_rand", "cross_rand", "self_hard", "cross_hard"]
BUR = ["b_self", "b_cross", "b_rand", "b_hard", "area"]


def per_protein(rows, alpha, f):
    pc = defaultdict(list)
    for x in rows:
        if x["alpha"] == alpha:
            v = f(x)
            if v == v:
                pc[x["cluster"]].append(v)
    return np.array([np.mean(a) for a in pc.values()])


def table(rows, label):
    out = {}
    print(f"\n{label}: {len({x['cluster'] for x in rows})} proteins, {len({(x['A'], x['B']) for x in rows})} ordered pairs")
    print("alpha " + " ".join(f"{k:>13}" for k in AUC + ["self-cross"]) + " " + " ".join(f"{k:>8}" for k in BUR))
    for al in sorted({x["alpha"] for x in rows}):
        cells, rec = [], {}
        for k in AUC:
            v = per_protein(rows, al, lambda x: x[k])
            rec[k] = [float(v.mean()), float(v.std() / np.sqrt(len(v)))]
            cells.append(f"{v.mean():.3f}+-{v.std() / np.sqrt(len(v)):.3f}")
        v = per_protein(rows, al, lambda x: x["self_rand"] - x["cross_rand"])
        rec["self_minus_cross_rand"] = [float(v.mean()), float(v.std() / np.sqrt(len(v)))]
        cells.append(f"{v.mean():.3f}+-{v.std() / np.sqrt(len(v)):.3f}")
        bur = []
        for k in BUR:
            v = per_protein(rows, al, lambda x: x[k])
            rec[k] = float(v.mean())
            bur.append(f"{v.mean():8.0f}")
        out[str(al)] = rec
        print(f"{al:5.1f} " + " ".join(f"{c:>13}" for c in cells) + " " + " ".join(bur))
    return out


def main():
    rows = [x for p in sys.argv[2:] for x in json.loads(Path(p).read_text())]
    a0 = min(x["alpha"] for x in rows)
    print("contacts: self", sum(x["n_self"] for x in rows if x["alpha"] == a0), "cross", sum(x["n_cross"] for x in rows if x["alpha"] == a0))
    summary = dict(all=table(rows, "all"),
                   rmsd_le_0p8=table([x for x in rows if x["rmsd"] <= 0.8], "heavy-atom RMSD <= 0.8 A"),
                   rmsd_gt_1p2=table([x for x in rows if x["rmsd"] > 1.2], "heavy-atom RMSD > 1.2 A"))
    Path(sys.argv[1]).write_text(json.dumps(dict(summary=summary, rows=rows)))


if __name__ == "__main__":
    main()
