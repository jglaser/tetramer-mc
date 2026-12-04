#!/usr/bin/env python3
"""Summarise the many-body depletion gains written by lattice_test.py --radii.

For each depletant radius: how the observed lattices (own form, other form) rank among the
searched packings by depletion gain, how closely the gain follows packing fraction, and
whether the group with the largest gain is the observed group.

  depletion_summary.py OUT.json SHARD.json [SHARD.json ...]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from lattice_summary import PHI_MAX, by_protein, fmt


def main():
    rows = [x for p in sys.argv[2:] for x in json.loads(Path(p).read_text())]
    rows = [x for x in rows if "dep" in x]
    radii = rows[0]["radii"]
    for x in rows:
        keep = np.array(x["phi"]) <= PHI_MAX
        x["phi"] = np.array(x["phi"])[keep]
        x["dep"] = np.array(x["dep"])[:, keep]
        if "dep_soft" in x:
            x["dep_soft"] = np.array(x["dep_soft"])[:, keep]
            x["phi_soft"] = np.array(x["phi_soft"])[keep]
    conf = defaultdict(dict)
    for x in rows:
        if len(x["phi"]) >= 20:
            conf[(x["cluster"], x["A"], x["B"])][x["sg"]] = x
    print(f"{len(conf)} conformers, {len({k[0] for k in conf})} proteins; depletant radii {radii}")
    out = {}
    for k, r in enumerate(radii):
        print(f"\n=== depletant radius {r} A ===")
        out[str(r)] = {}
        cor = [(x["cluster"], float(np.corrcoef(x["phi"], x["dep"][k])[0, 1])) for x in rows if len(x["phi"]) >= 20]
        print(f"  correlation of gain with packing fraction among searched packings   {fmt(by_protein(cor))}")
        print(f"  searched packings: median gain                                       {fmt(by_protein([(x['cluster'], float(np.median(x['dep'][k]))) for x in rows if len(x['phi']) >= 20]))}")
        for tag in ("self", "cross"):
            st = defaultdict(list)
            for (cl, A, B), per in conf.items():
                o = next(iter(per.values())).get(tag)
                if not o or not o.get("dep") or o["sg"] not in per:
                    continue
                same = per[o["sg"]]["dep"][k]
                pool = np.concatenate([per[s]["dep"][k] for s in per])
                for state in ("deposited", "expanded", "relaxed"):
                    v = o["dep"][state][k]
                    st[f"gain, {state}"].append((cl, v))
                    st[f"searched packings with larger gain than {state}, same group"].append((cl, float((same > v).mean())))
                    st[f"searched packings with larger gain than {state}, any group"].append((cl, float((pool > v).mean())))
                    st[f"{state} beats every searched packing, any group"].append((cl, float((pool > v).sum() == 0)))
                if tag == "self" and all("dep_soft" in per[s] for s in per):
                    v = o["dep"]["deposited"][k]
                    pool = np.concatenate([per[s]["dep_soft"][k] for s in per])
                    pphi = np.concatenate([per[s]["phi_soft"] for s in per])
                    st["equal overlap allowed: searched packings with larger gain than deposited, any group"].append((cl, float((pool > v).mean())))
                    st["equal overlap allowed: searched packings denser than deposited, any group"].append((cl, float((pphi > o["phi_deposited"]).mean())))
                    st["equal overlap allowed: deposited beats every searched packing"].append((cl, float((pool > v).sum() == 0)))
                    st["overlap allowed (A)"].append((cl, per[o["sg"]]["soft_tol"]))
                best = {s: float(per[s]["dep"][k].max()) for s in per}
                st["group with the largest gain is the observed group"].append((cl, float(max(best, key=best.get) == o["sg"])))
                st["observed group is P 21 21 21"].append((cl, float(o["sg"] == "P 21 21 21")))
            out[str(r)][tag] = {}
            print(f"  -- observed lattice: {tag} --")
            for name, v in st.items():
                t = by_protein(v)
                out[str(r)][tag][name] = t
                print(f"    {name:66s} {fmt(t)}")
    if any("fv" in x for x in rows):
        k14 = int(np.argmin(np.abs(np.array(radii) - 1.4)))
        print(f"\n=== cell-model free volume (translation + libration), with depletion gain at {radii[k14]} A ===")
        out["free_volume"] = {}

        def nondominated(g, f, g0, f0):
            return float(((g > g0) & (f > f0)).sum() == 0)

        for tag in ("self", "cross"):
            st = defaultdict(list)
            for (cl, A, B), per in conf.items():
                o = next(iter(per.values())).get(tag)
                if not o or not o.get("fv") or o["sg"] not in per or "fv" not in per[o["sg"]]:
                    continue
                fs = {s: np.array(per[s]["fv"]) for s in per if "fv" in per[s]}
                gs = {s: per[s]["dep"][k14][: len(fs[s])] for s in fs}
                ps = {s: per[s]["phi"][: len(fs[s])] for s in fs}
                same_f, pool_f, pool_g = fs[o["sg"]], np.concatenate(list(fs.values())), np.concatenate(list(gs.values()))
                st["searched packings: median accepted fraction"].append((cl, float(np.median(pool_f))))
                st["searched packings: correlation of free volume with packing fraction"].append((cl, float(np.corrcoef(pool_f, np.concatenate(list(ps.values())))[0, 1])))
                for state in ("expanded", "relaxed"):
                    v, g = o["fv"][state], o["dep"][state][k14]
                    st[f"accepted fraction, {state}"].append((cl, v))
                    st[f"searched packings with more free volume than {state}, same group"].append((cl, float((same_f > v).mean())))
                    st[f"searched packings with more free volume than {state}, any group"].append((cl, float((pool_f > v).mean())))
                    st[f"searched packings beating {state} on both gain and free volume"].append((cl, float(((pool_g > g) & (pool_f > v)).mean())))
                    st[f"{state} is non-dominated (no searched packing beats it on both)"].append((cl, nondominated(pool_g, pool_f, g, v)))
                idx = np.random.default_rng(0).choice(len(pool_f), min(200, len(pool_f)), replace=False)
                st["baseline: a searched packing is non-dominated"].append((cl, float(np.mean([nondominated(pool_g, pool_f, pool_g[i], pool_f[i]) for i in idx]))))
            out["free_volume"][tag] = {}
            print(f"  -- observed lattice: {tag} --")
            for name, v in st.items():
                t = by_protein(v)
                out["free_volume"][tag][name] = t
                print(f"    {name:72s} {fmt(t)}")
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
