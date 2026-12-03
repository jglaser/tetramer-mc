#!/usr/bin/env python3
"""Summarise lattice_test.py output.

  lattice_summary.py OUT.json SHARD.json [SHARD.json ...]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PHI_MAX = 0.85
PANEL = ["P 21 21 21", "P 1 21 1", "C 1 2 1", "P 21 21 2", "P 1", "P 43 21 2", "P 41 21 2", "P 32 2 1", "P 31 2 1", "C 2 2 21"]


def by_protein(vals):
    """vals: list of (cluster, value) -> mean over proteins, standard error, n proteins."""
    pc = defaultdict(list)
    for c, v in vals:
        if v is not None and v == v:
            pc[c].append(v)
    m = np.array([np.mean(v) for v in pc.values()])
    return (float(m.mean()), float(m.std() / np.sqrt(len(m))), len(m)) if len(m) else (float("nan"), float("nan"), 0)


def fmt(t, p=3):
    return f"{t[0]:.{p}f} +- {t[1]:.{p}f} (n={t[2]})"


def main():
    rows = [x for p in sys.argv[2:] for x in json.loads(Path(p).read_text())]
    # Degenerate cells (possible only in P 1, where three free angles can flatten the cell beyond the
    # neighbour search range) show up as packing fractions no real packing reaches; drop them.
    n_bad = 0
    for x in rows:
        keep = np.array(x["phi"]) <= PHI_MAX
        n_bad += int((~keep).sum())
        for k in ("phi", "burial", "n_contact", "rank", "cosets", "recovered_self", "recovered_cross"):
            if k in x:
                x[k] = list(np.array(x[k])[keep])
        x["n_valid"] = int(keep.sum())
    print(f"dropped {n_bad} degenerate packings (packing fraction > {PHI_MAX})")
    conf = defaultdict(dict)
    for x in rows:
        conf[(x["cluster"], x["A"], x["B"])][x["sg"]] = x
    out = {}
    print(f"{len(conf)} conformers, {len({k[0] for k in conf})} proteins, {len(rows)} (conformer, space group) searches")
    allphi = [(x["cluster"], float(np.median(x["phi"]))) for x in rows if x["n_valid"]]
    print("searched packings, all space groups: median packing fraction", fmt(by_protein(allphi)))
    for tag in ("self", "cross"):
        st = defaultdict(list)
        for (cl, A, B), per in conf.items():
            any_row = next(iter(per.values()))
            if tag not in any_row:
                continue
            o = any_row[tag]
            x = per.get(o["sg"])
            if x is None or not x["n_valid"]:
                continue
            phi, bur, rk, nc = (np.array(x[k]) for k in ("phi", "burial", "rank", "n_contact"))
            pool = np.concatenate([np.array(per[s]["phi"]) for s in per])
            st["overlap depth as deposited (A)"].append((cl, -o["asis_gap"]))
            st["packing fraction, deposited cell"].append((cl, o["phi_deposited"]))
            st["cell scale to remove overlap"].append((cl, o["scale"]))
            st["fraction of searched packings denser than the deposited cell, same group"].append((cl, float((phi > o["phi_deposited"]).mean())))
            st["fraction of searched packings denser than the deposited cell, any group"].append((cl, float((pool > o["phi_deposited"]).mean())))
            st["packing fraction, expanded"].append((cl, o["expanded"]["phi"]))
            st["contacts, expanded"].append((cl, o["expanded"]["n_contact"]))
            st["3D-connected, expanded"].append((cl, float(o["expanded"]["rank"] == 3)))
            st["buried surface, expanded"].append((cl, o["expanded"]["burial"]))
            st["searched: median packing fraction, same group"].append((cl, float(np.median(phi))))
            st["searched: best packing fraction, same group"].append((cl, float(phi.max())))
            st["searched: best packing fraction, any group"].append((cl, float(pool.max())))
            st["searched: contacts (median)"].append((cl, float(np.median(nc))))
            st["searched: 3D-connected fraction"].append((cl, float((rk == 3).mean())))
            st["searched: buried surface (median)"].append((cl, float(np.median(bur))))
            st["fraction of searched packings denser than observed-expanded, same group"].append((cl, float((phi > o["expanded"]["phi"]).mean())))
            st["fraction of searched packings denser than observed-expanded, any group"].append((cl, float((pool > o["expanded"]["phi"]).mean())))
            st["fraction with more buried surface than observed-expanded, same group"].append((cl, float((bur > o["expanded"]["burial"]).mean())))
            if o["relaxed"]:
                r = o["relaxed"]
                st["packing fraction, relaxed"].append((cl, r["phi"]))
                st["observed contacts kept after relaxation"].append((cl, r["recovered"]))
                st["fraction of searched packings denser than observed-relaxed, same group"].append((cl, float((phi > r["phi"]).mean())))
                st["fraction of searched packings denser than observed-relaxed, any group"].append((cl, float((pool > r["phi"]).mean())))
                st["fraction with more buried surface than observed-relaxed, same group"].append((cl, float((bur > r["burial"]).mean())))
            rec = np.array(x.get(f"recovered_{tag}", []))
            if len(rec):
                st["search found the observed lattice (>= 75% of contacts)"].append((cl, float((rec >= 0.75).any())))
                st["search found the observed lattice (100% of contacts)"].append((cl, float((rec >= 0.999).any())))
                st["best contact recovery by any searched packing"].append((cl, float(rec.max())))
                if (rec >= 0.75).any():
                    best = phi[rec >= 0.75].max()
                    st["when found: fraction of searched packings denser than it, same group"].append((cl, float((phi > best).mean())))
                    st["when found: fraction of searched packings denser than it, any group"].append((cl, float((pool > best).mean())))
            # space-group ranking by best and by 99th-percentile packing fraction
            names = [s for s in per if per[s]["n_valid"] >= 20]
            if o["sg"] in names:
                for lab, f in (("best", np.max), ("p99", lambda v: np.percentile(v, 99)), ("median", np.median)):
                    sc = {s: f(np.array(per[s]["phi"])) for s in names}
                    rank = 1 + sum(sc[s] > sc[o["sg"]] for s in names)
                    st[f"rank of observed group by {lab} packing fraction (of {len(PANEL)}-{len(PANEL) + 2})"].append((cl, float(rank)))
                    st[f"observed group is top-1 by {lab} packing fraction"].append((cl, float(rank == 1)))
                st["number of groups compared"].append((cl, float(len(names))))
        print(f"\n== observed lattice: {tag} ==")
        out[tag] = {}
        for k, v in st.items():
            t = by_protein(v)
            out[tag][k] = t
            print(f"  {k:78s} {fmt(t)}")
    # which space group packs densest, pooled over conformers
    print("\n== packing fraction by space group (searched packings, panel) ==")
    out["by_group"] = {}
    for s in PANEL:
        med = by_protein([(x["cluster"], float(np.median(x["phi"]))) for x in rows if x["sg"] == s and x["n_valid"] >= 20])
        best = by_protein([(x["cluster"], float(np.max(x["phi"]))) for x in rows if x["sg"] == s and x["n_valid"] >= 20])
        valid = by_protein([(x["cluster"], x["n_valid"] / 1024.0) for x in rows if x["sg"] == s])
        r3 = by_protein([(x["cluster"], float((np.array(x["rank"]) == 3).mean())) for x in rows if x["sg"] == s and x["n_valid"] >= 20])
        wins = by_protein([(k[0], float(max(per, key=lambda q: max(per[q]["phi"]) if per[q]["n_valid"] >= 20 else 0) == s)) for k, per in conf.items()])
        nobs = sum(1 for k, per in conf.items() for t in ("self",) if t in next(iter(per.values())) and next(iter(per.values()))[t]["sg"] == s)
        out["by_group"][s] = dict(median=med, best=best, valid=valid, rank3=r3, densest=wins, n_observed=nobs)
        print(f"  {s:11s} median {med[0]:.3f}  best {best[0]:.3f}  valid {valid[0]:.2f}  3D {r3[0]:.2f}  densest for {wins[0]:.2f} of conformers  observed in {nobs}")
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
