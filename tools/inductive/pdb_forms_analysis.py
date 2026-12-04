#!/usr/bin/env python3
"""Three within-protein tests on PDB crystal forms (input: pdb_forms.py table).

1. Degeneracy: do the crystal forms of a protein saturate with the number of independent studies?
2. Conditions select: do entries of one protein from different studies share a form more often
   when grown under the same kind of conditions?
3. Depletion fingerprint: for one protein, are forms grown from polymer (PEG >= 1000) denser
   than forms grown from salt?

  pdb_forms_analysis.py OUT_DIR
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

rng = np.random.default_rng(0)


def mse(v):
    v = np.asarray(v, dtype=float)
    return f"{v.mean():.3f} +- {v.std() / np.sqrt(len(v)):.3f} (n={len(v)})"


def boot_ci(v, f=np.mean, n=2000):
    v = np.asarray(v, dtype=float)
    b = [f(v[rng.integers(0, len(v), len(v))]) for _ in range(n)]
    return f"{f(v):.3f} [{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]"


def sign_p(v):
    """Two-sided sign test p-value (normal approximation)."""
    v = np.asarray(v)
    pos, neg = int((v > 0).sum()), int((v < 0).sum())
    n = pos + neg
    if n == 0:
        return 1.0, pos, neg
    from math import erf, sqrt
    z = (abs(pos - neg) - 1) / sqrt(n)
    return 1 - erf(z / sqrt(2)), pos, neg


def main():
    out = Path(sys.argv[1])
    rows = json.loads((out / "table.json").read_text())
    by = defaultdict(list)
    for r in rows:
        by[r["protein"]].append(r)
    res = {}
    print(f"{len(rows)} entries, {len(by)} proteins, {len({(r['protein'], r['form']) for r in rows})} crystal forms")

    # ---------------------------------------------------------------- 1. degeneracy
    print("\n== 1. Number of crystal forms versus number of independent studies ==")
    stats = []
    for p, es in by.items():
        inc = defaultdict(set)                       # form -> studies
        for e in es:
            inc[e["form"]].add(e["study"])
        studies = {e["study"] for e in es}
        sgs = {e["sg"] for e in es}
        q1 = sum(len(s) == 1 for s in inc.values())
        q2 = sum(len(s) == 2 for s in inc.values())
        n = len(studies)
        chao = len(inc) + ((n - 1) / n) * (q1 * q1 / (2 * q2) if q2 else q1 * (q1 - 1) / 2) if n > 1 else float(len(inc))
        stats.append(dict(p=p, n_studies=n, n_forms=len(inc), n_sg=len(sgs), chao=chao, q1=q1, es=es, inc=inc))
    print("studies per protein | proteins | forms (mean) | space groups (mean) | Chao2 estimate of total forms | singletons / forms")
    for lo, hi in ((1, 1), (2, 2), (3, 4), (5, 9), (10, 19), (20, 49), (50, 10**6)):
        s = [x for x in stats if lo <= x["n_studies"] <= hi]
        if s:
            print(f"  {lo:>3}-{hi if hi < 10**6 else '':<4} {len(s):7d}   {np.mean([x['n_forms'] for x in s]):6.2f}   {np.mean([x['n_sg'] for x in s]):6.2f}"
                  f"   {np.mean([x['chao'] for x in s]):7.2f}   {np.sum([x['q1'] for x in s]) / np.sum([x['n_forms'] for x in s]):.2f}")
    big = [x for x in stats if x["n_studies"] >= 20]
    print(f"rarefaction, {len(big)} proteins with >= 20 studies: mean number of forms found in m randomly chosen studies")
    curve = {}
    for m in (1, 2, 3, 5, 8, 12, 16, 20):
        vals = []
        for x in big:
            st = sorted({e["study"] for e in x["es"]})
            forms_of = defaultdict(set)
            for e in x["es"]:
                forms_of[e["study"]].add(e["form"])
            vals.append(np.mean([len(set().union(*[forms_of[st[i]] for i in rng.choice(len(st), m, replace=False)])) for _ in range(40)]))
        curve[m] = float(np.mean(vals))
    print("  " + "  ".join(f"m={m}: {v:.2f}" for m, v in curve.items()))
    inc20 = np.mean([x["n_forms"] for x in big]) if big else float("nan")
    print(f"  all studies of those proteins (median {np.median([x['n_studies'] for x in big]):.0f} studies): {inc20:.2f} forms; Chao2 total {np.mean([x['chao'] for x in big]):.2f}")
    res["rarefaction"] = curve

    # ---------------------------------------------------------------- units: (protein, study, form)
    units = defaultdict(list)
    for r in rows:
        units[(r["protein"], r["study"], r["form"])].append(r)
    U = []
    for (p, s, f), es in units.items():
        cls = Counter(e["cls"] for e in es if e["cls"]).most_common(1)
        phs = [e["pH"] for e in es if e["pH"] is not None and 2 <= e["pH"] <= 12]
        U.append(dict(p=p, s=s, f=f, cls=cls[0][0] if cls else None, pH=float(np.median(phs)) if phs else None,
                      vm=float(np.mean([e["vm"] for e in es])), solvent=float(np.mean([e["solvent"] for e in es])),
                      n_chain=es[0]["n_chain"], sg=es[0]["sg"],
                      peg_mw=next((e["peg_mw"] for e in es if e["peg_mw"]), None), peg_pct=next((e["peg_pct"] for e in es if e["peg_pct"]), None),
                      salt_M=float(np.max([e["salt_M"] for e in es]))))
    byp = defaultdict(list)
    for u in U:
        byp[u["p"]].append(u)

    # ---------------------------------------------------------------- 2. conditions select
    print("\n== 2. Same form? Pairs of crystals of one protein from different studies ==")
    print("(per protein: fraction of pairs sharing a form; mean over proteins that have pairs of both kinds)")
    main_cls = ("polymer", "salt", "small PEG", "organic")

    def paired(cond_a, cond_b, label_a, label_b):
        da, db = [], []
        for us in byp.values():
            a, b = [], []
            for i in range(len(us)):
                for j in range(i + 1, len(us)):
                    x, y = us[i], us[j]
                    if x["s"] == y["s"]:
                        continue
                    same = float(x["f"] == y["f"])
                    if cond_a(x, y):
                        a.append(same)
                    elif cond_b(x, y):
                        b.append(same)
            if a and b:
                da.append(np.mean(a))
                db.append(np.mean(b))
        da, db = np.array(da), np.array(db)
        p, pos, neg = sign_p(da - db)
        print(f"  {label_a}: {da.mean():.3f}   {label_b}: {db.mean():.3f}   difference {boot_ci(da - db)}   proteins {len(da)} (+{pos}/-{neg}, sign test p={p:.1e})")
        return float(da.mean()), float(db.mean()), len(da)

    ok = lambda x, y: x["cls"] in main_cls and y["cls"] in main_cls
    res["class"] = paired(lambda x, y: ok(x, y) and x["cls"] == y["cls"], lambda x, y: ok(x, y) and x["cls"] != y["cls"],
                          "same precipitant class", "different class")
    hp = lambda x, y: x["pH"] is not None and y["pH"] is not None
    res["pH"] = paired(lambda x, y: hp(x, y) and abs(x["pH"] - y["pH"]) <= 0.5, lambda x, y: hp(x, y) and abs(x["pH"] - y["pH"]) >= 1.5,
                       "pH within 0.5", "pH differs by >= 1.5")
    res["both"] = paired(lambda x, y: ok(x, y) and hp(x, y) and x["cls"] == y["cls"] and abs(x["pH"] - y["pH"]) <= 0.5,
                         lambda x, y: ok(x, y) and hp(x, y) and x["cls"] != y["cls"] and abs(x["pH"] - y["pH"]) >= 1.5,
                         "same class and pH within 0.5", "different class and pH differs by >= 1.5")
    # how well do conditions predict the form: most common form of the same class (leave-one-study-out) vs most common form overall
    hit_c, hit_o, n = 0, 0, 0
    for us in byp.values():
        if len({u["s"] for u in us}) < 4 or len({u["f"] for u in us}) < 2:
            continue
        for u in us:
            if u["cls"] not in main_cls:
                continue
            others = [v for v in us if v["s"] != u["s"]]
            same_cls = [v["f"] for v in others if v["cls"] == u["cls"]]
            if not same_cls:
                continue
            n += 1
            hit_c += Counter(same_cls).most_common(1)[0][0] == u["f"]
            hit_o += Counter(v["f"] for v in others).most_common(1)[0][0] == u["f"]
    if n:
        print(f"  predict the form of a new study (proteins with >= 4 studies and >= 2 forms, {n} cases): "
              f"most common form overall {hit_o / n:.3f}; most common form among studies with the same precipitant class {hit_c / n:.3f}")
        res["predict"] = (hit_o / n, hit_c / n, n)

    # ---------------------------------------------------------------- 3. depletion fingerprint
    print("\n== 3. Solvent content of forms grown from polymer versus salt, same protein ==")
    F = defaultdict(list)                                # (protein, form) -> units
    for u in U:
        F[(u["p"], u["f"])].append(u)
    forms = defaultdict(list)
    for (p, f), us in F.items():
        cl = Counter(u["cls"] for u in us if u["cls"])
        if not cl:
            continue
        top, cnt = cl.most_common(1)[0]
        if cnt / sum(cl.values()) < 0.75:
            continue                                     # form grown from mixed kinds of precipitant
        forms[p].append(dict(cls=top, solvent=float(np.mean([u["solvent"] for u in us])), vm=float(np.mean([u["vm"] for u in us])),
                             n_chain=us[0]["n_chain"], sg=us[0]["sg"],
                             peg_mw=np.median([u["peg_mw"] for u in us if u["peg_mw"]]) if any(u["peg_mw"] for u in us) else None,
                             peg_pct=np.median([u["peg_pct"] for u in us if u["peg_pct"]]) if any(u["peg_pct"] for u in us) else None))

    def contrast(ca, cb, same_chain=False):
        d = []
        for p, fs in forms.items():
            a = [f for f in fs if f["cls"] == ca]
            b = [f for f in fs if f["cls"] == cb]
            if same_chain:
                ks = {f["n_chain"] for f in a} & {f["n_chain"] for f in b}
                a, b = [f for f in a if f["n_chain"] in ks], [f for f in b if f["n_chain"] in ks]
            if a and b:
                d.append(np.mean([f["solvent"] for f in a]) - np.mean([f["solvent"] for f in b]))
        if len(d) < 5:
            return None
        p, pos, neg = sign_p(np.array(d))
        tag = " (same number of chains in the asymmetric unit)" if same_chain else ""
        print(f"  solvent fraction, {ca} minus {cb}{tag}: {boot_ci(d)}; median {np.median(d):+.3f}; proteins {len(d)} (+{pos}/-{neg}, sign test p={p:.1e})")
        return float(np.mean(d)), len(d)

    all_forms = [f for fs in forms.values() for f in fs]
    for c in main_cls:
        v = [f["solvent"] for f in all_forms if f["cls"] == c]
        print(f"  all forms grown from {c:9s}: solvent fraction {mse(v)}")
    res["polymer_vs_salt"] = contrast("polymer", "salt")
    res["polymer_vs_salt_same_chain"] = contrast("polymer", "salt", same_chain=True)
    res["polymer_vs_smallpeg"] = contrast("polymer", "small PEG")
    res["smallpeg_vs_salt"] = contrast("small PEG", "salt")
    res["organic_vs_salt"] = contrast("organic", "salt")
    # dose-response within the polymer class: PEG size and concentration, protein fixed effects
    for key, lab, tr in (("peg_mw", "log10 PEG molecular weight", np.log10), ("peg_pct", "PEG percent", lambda x: x)):
        xs, ys, gs = [], [], []
        for p, fs in forms.items():
            ff = [f for f in fs if f["cls"] in ("polymer", "small PEG") and f[key]]
            if len(ff) >= 2 and len({round(float(tr(f[key])), 3) for f in ff}) >= 2:
                x = np.array([tr(f[key]) for f in ff], dtype=float)
                y = np.array([f["solvent"] for f in ff])
                xs.append(x - x.mean()); ys.append(y - y.mean()); gs.append(len(ff))
        if len(xs) >= 20:
            def slope(idx):
                X = np.concatenate([xs[i] for i in idx]); Y = np.concatenate([ys[i] for i in idx])
                return float((X * Y).sum() / (X * X).sum())
            b = [slope(rng.integers(0, len(xs), len(xs))) for _ in range(1000)]
            print(f"  within-protein slope of solvent fraction on {lab}: {slope(range(len(xs))):+.4f} [{np.percentile(b, 2.5):+.4f}, {np.percentile(b, 97.5):+.4f}] ({len(xs)} proteins, {sum(gs)} forms)")
            res["slope_" + key] = slope(range(len(xs)))
    # same form, different precipitant: does the cell itself shrink?
    d = []
    for (p, f), us in F.items():
        a = [u["vm"] for u in us if u["cls"] == "polymer"]
        b = [u["vm"] for u in us if u["cls"] == "salt"]
        if a and b:
            d.append(np.mean(a) / np.mean(b) - 1)
    if len(d) >= 5:
        p, pos, neg = sign_p(np.array(d))
        print(f"  same form grown both ways: relative cell volume, polymer vs salt: {boot_ci(d)}; forms {len(d)} (+{pos}/-{neg}, sign test p={p:.1e})")
        res["same_form_volume"] = float(np.mean(d))
    (out / "analysis.json").write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
