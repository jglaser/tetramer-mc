#!/usr/bin/env python3
"""Fluctuation-response check of the depletion fingerprint (input: pdb_forms.py table).

If the forms of a protein are drawn with a weight exp(-n Pi V / kT), where V is the cell
volume per chain, Pi the osmotic pressure of an excluded polymer and n an effective number of
molecules, then to first order   <V>_polymer - <V>_salt = -n Pi Var(V) / kT,
with Var(V) the spread of V among the salt-grown forms (Pi = 0). Everything on the right is
measured except n, so the observed shift gives n.

Pi of PEG: log10(Pi / (dyn/cm^2)) = 1.57 + 2.75 * (weight percent)^0.21, an empirical fit for
high-molecular-weight PEG quoted from memory of the osmotic-stress literature (gives about
0.5 MPa at 20%); treat n as good to a factor of two at best.

  pdb_forms_response.py OUT_DIR
"""
import json
import sys
from collections import Counter, defaultdict

import numpy as np

KT = 1.380649e-23 * 293.0
rng = np.random.default_rng(0)


def peg_pressure(pct):
    return 0.1 * 10 ** (1.57 + 2.75 * pct ** 0.21)        # Pa


def main():
    rows = json.load(open(sys.argv[1] + "/table.json"))
    F = defaultdict(list)
    for r in rows:
        if r["cls"]:
            F[(r["protein"], r["form"])].append(r)
    forms = defaultdict(list)
    for (p, f), es in F.items():
        st = {}
        for e in es:
            st.setdefault(e["study"], e["cls"])
        top, cnt = Counter(st.values()).most_common(1)[0]
        if cnt / len(st) < 0.75:
            continue
        v = float(np.mean([e["vm"] for e in es])) * es[0]["n_res"] * 110.0      # A^3 per chain
        pct = [e["peg_pct"] for e in es if e["peg_pct"]]
        forms[p].append(dict(cls=top, v=v, pct=float(np.median(pct)) if pct else None, n_res=es[0]["n_res"]))
    recs = []
    for p, fs in forms.items():
        salt = [f["v"] for f in fs if f["cls"] == "salt"]
        poly = [f for f in fs if f["cls"] == "polymer" and f["pct"] and 5 <= f["pct"] <= 40]
        if len(salt) >= 2 and poly:
            recs.append(dict(var=float(np.var(salt, ddof=1)), vs=float(np.mean(salt)), dv=float(np.mean([f["v"] for f in poly]) - np.mean(salt)),
                             pi=float(np.mean([peg_pressure(f["pct"]) for f in poly])), n_res=fs[0]["n_res"]))
    print(f"{len(recs)} proteins with >= 2 salt-grown forms and a polymer-grown form")

    def report(rs, label):
        if len(rs) < 20:
            return
        a = lambda k: np.array([r[k] for r in rs])
        pred1 = -(a("pi") * a("var") * 1e-60 / KT) * 1e30                        # A^3, for n = 1
        est = lambda idx: float(a("dv")[idx].mean() / pred1[idx].mean())
        b = [est(rng.integers(0, len(rs), len(rs))) for _ in range(2000)]
        print(f"  {label:28s} n={len(rs):4d}  V per chain {a('vs').mean():8.0f} A^3  relative spread among salt forms {np.sqrt(a('var')).mean() / a('vs').mean():.3f}"
              f"  Pi {a('pi').mean() / 1e6:.2f} MPa  observed shift {a('dv').mean():+7.0f} A^3  predicted for n=1 {pred1.mean():+7.0f} A^3"
              f"  effective n {est(np.arange(len(rs))):.2f} [{np.percentile(b, 2.5):.2f}, {np.percentile(b, 97.5):.2f}]")

    report(recs, "all")
    report([r for r in recs if r["n_res"] < 150], "under 150 residues")
    report([r for r in recs if 150 <= r["n_res"] < 300], "150-299 residues")
    report([r for r in recs if r["n_res"] >= 300], "300 residues or more")


if __name__ == "__main__":
    main()
