#!/usr/bin/env python3
"""Rank of observed lattices among searched packings, split by precipitant class.

Joins lattice_test.py --radii output with the condition classes of pdb_forms.py. For the
own-form lattice of each conformer: the fraction of searched packings (all groups) that beat
it on packing fraction, on water-scale many-body depletion gain and on buried surface.

  lattice_by_condition.py FORMS_DIR SHARD.json [SHARD.json ...]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PHI_MAX = 0.85


def main():
    cls = {r["id"]: r for r in json.loads((Path(sys.argv[1]) / "table.json").read_text())}
    rows = [x for p in sys.argv[2:] for x in json.loads(Path(p).read_text())]
    conf = defaultdict(dict)
    for x in rows:
        conf[(x["cluster"], x["A"], x["B"])][x["sg"]] = x
    rec = []
    for (cl, A, B), per in conf.items():
        o = next(iter(per.values())).get("self")
        if not o or not o.get("dep") or A not in cls or not cls[A]["cls"]:
            continue
        phi = np.concatenate([np.array(x["phi"]) for x in per.values()])
        keep = phi <= PHI_MAX
        k14 = int(np.argmin(np.abs(np.array(next(iter(per.values()))["radii"]) - 1.4)))
        k6 = int(np.argmin(np.abs(np.array(next(iter(per.values()))["radii"]) - 6.0)))
        g14 = np.concatenate([np.array(x["dep"][k14]) for x in per.values()])[keep]
        g6 = np.concatenate([np.array(x["dep"][k6]) for x in per.values()])[keep]
        bur = np.concatenate([np.array(x["burial"]) for x in per.values()])[keep]
        phi = phi[keep]
        r = dict(cluster=cl, cls=cls[A]["cls"], solvent=cls[A]["solvent"],
                 dens_dep=float((phi > o["phi_deposited"]).mean()), g14_dep=float((g14 > o["dep"]["deposited"][k14]).mean()),
                 g6_dep=float((g6 > o["dep"]["deposited"][k6]).mean()), contacts=o["expanded"]["n_contact"])
        if o["relaxed"]:
            r.update(dens_rel=float((phi > o["relaxed"]["phi"]).mean()), g14_rel=float((g14 > o["dep"]["relaxed"][k14]).mean()),
                     bur_rel=float((bur > o["relaxed"]["burial"]).mean()))
        rec.append(r)
    print(f"{len(rec)} conformers with a condition class")
    names = [("dens_dep", "denser than the deposited cell"), ("g6_dep", "larger 6 A depletion gain than deposited"),
             ("g14_dep", "larger 1.4 A depletion gain than deposited"), ("dens_rel", "denser than relaxed observed"),
             ("g14_rel", "larger 1.4 A depletion gain than relaxed"), ("bur_rel", "more buried surface than relaxed"),
             ("solvent", "solvent fraction of the crystal"), ("contacts", "contacts of the observed lattice")]
    rng = np.random.default_rng(0)
    print(f"{'fraction of searched packings that are / have':46s} " + " ".join(f"{c:>18s}" for c in ("polymer", "salt", "small PEG")) + "   polymer - salt [95% CI]")
    for key, lab in names:
        cells, v = [], {}
        for c in ("polymer", "salt", "small PEG"):
            pc = defaultdict(list)
            for r in rec:
                if r["cls"] == c and key in r:
                    pc[r["cluster"]].append(r[key])
            v[c] = np.array([np.mean(a) for a in pc.values()])
            cells.append(f"{v[c].mean():.3f}+-{v[c].std() / np.sqrt(len(v[c])):.3f} ({len(v[c])})")
        bs = [v["polymer"][rng.integers(0, len(v["polymer"]), len(v["polymer"]))].mean() - v["salt"][rng.integers(0, len(v["salt"]), len(v["salt"]))].mean() for _ in range(4000)]
        print(f"{lab:46s} " + " ".join(f"{c:>18s}" for c in cells) + f"   {v['polymer'].mean() - v['salt'].mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")


if __name__ == "__main__":
    main()
