#!/usr/bin/env python3
"""Burial-matched comparison for sidechain_entropy.py output.

Each real contact (self or cross) is compared with the rigid decoys of the same conformer whose
burial is within 15% of its own. Reported: mean difference (real minus matched decoys) and the
fraction of matched decoys that freeze more side-chain entropy than the real contact.

  sidechain_entropy_matched.py OUT.json
"""
import json
import sys
from collections import defaultdict

import numpy as np

KEYS = [("chi3.0", "frozen dihedrals"), ("ds3.0", "T*dS (kcal/mol)"), ("free3.0", "free-side-chain dihedrals"),
        ("flex_share", "share of burial on Lys/Arg/Glu/Gln/Met side chains"), ("sc_share", "side-chain share of burial"),
        ("n_res", "residues with a buried side chain")]


def main():
    recs = json.load(open(sys.argv[1]))
    rng = np.random.default_rng(0)
    for decoy in ("hard", "random", "hard+random"):
        print(f"\nreal contact versus burial-matched {decoy} decoys (within 15%)")
        print(f"  {'':52s} {'self':>40s} {'cross':>40s}")
        for key, lab in KEYS:
            cells = []
            for kind in ("self", "cross"):
                diff, frac, mean_real = defaultdict(list), defaultdict(list), defaultdict(list)
                for r in recs:
                    dec = [p for l, p in r["poses"] if l in decoy.split("+")]
                    db = np.array([p["B"] for p in dec])
                    dv = np.array([p[key] for p in dec])
                    for l, p in r["poses"]:
                        if l != kind:
                            continue
                        m = np.abs(db - p["B"]) <= 0.15 * p["B"]
                        if m.sum() >= 5:
                            diff[r["cluster"]].append(p[key] - dv[m].mean())
                            frac[r["cluster"]].append(float((dv[m] > p[key]).mean() + 0.5 * (dv[m] == p[key]).mean()))
                            mean_real[r["cluster"]].append(p[key])
                d = np.array([np.mean(v) for v in diff.values()])
                f = np.array([np.mean(v) for v in frac.values()])
                mr = np.mean([np.mean(v) for v in mean_real.values()])
                bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
                cells.append(f"{mr:7.2f} diff {d.mean():+.3f} [{np.percentile(bs, 2.5):+.3f},{np.percentile(bs, 97.5):+.3f}] P={f.mean():.3f} n={len(d)}")
            print(f"  {lab:52s} {cells[0]:>40s}   {cells[1]:>40s}")
    print("\nP = fraction of matched decoys that freeze more than the real contact (0.5 = no difference)")


if __name__ == "__main__":
    main()
