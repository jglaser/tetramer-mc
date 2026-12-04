#!/usr/bin/env python3
"""Do the searched hard-shape packings include the protein's other known crystal forms?

  known_forms_match.py manifest FORMS_DIR POLYMORPHS_JSON OUT_JSON   # known one-chain forms of the test proteins
  known_forms_match.py match MANIFEST_JSON SHARD.json [SHARD.json ...]  # shards from lattice_test.py --save-cells --radii

A searched packing matches a known form if the space group is the same and the cell has the
same shape: axis lengths divided by the cube root of the volume within 5%, angles within 4
degrees (searched packings sit at hard contact, so absolute size is not compared). Known forms
are split into "own" (the form the conformer was taken from), "pair" (the second form used in
the earlier tests) and "other" (forms never used here). Chance baseline: the same test against
known forms of other proteins.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PHI_MAX = 0.85
SORT_ALL = {"P 21 21 21", "P 2 2 2", "I 2 2 2", "F 2 2 2", "I 21 21 21"}
SORT_AB = {"P 21 21 2", "C 2 2 21", "C 2 2 2"}


def canon(cell, sg):
    """Cell shape, comparable between settings where axes can be relabelled."""
    c = np.array(cell, dtype=float).reshape(-1, 6).copy()
    L, A = c[:, :3], c[:, 3:]
    if sg in SORT_ALL:
        L = np.sort(L, 1)
    elif sg in SORT_AB:
        L = np.concatenate([np.sort(L[:, :2], 1), L[:, 2:]], 1)
    elif sg == "P 1 21 1":
        L = np.stack([np.minimum(L[:, 0], L[:, 2]), L[:, 1], np.maximum(L[:, 0], L[:, 2])], 1)
    if sg in ("P 1 21 1", "C 1 2 1"):
        A = A.copy()
        A[:, 1] = np.maximum(A[:, 1], 180 - A[:, 1])
    L = L / np.cbrt(L.prod(1, keepdims=True))
    return np.concatenate([L, A], 1)


def matches(search, known, tol_len=0.05, tol_ang=4.0):
    """Boolean [n_search] : which searched cells match one known cell."""
    d = np.abs(search - known[None])
    return (d[:, :3] <= tol_len * known[None, :3]).all(1) & (d[:, 3:] <= tol_ang).all(1)


def manifest(forms_dir, poly, out):
    rows = json.loads((Path(forms_dir) / "table.json").read_text())
    clusters = {g["cluster"] for g in json.loads(Path(poly).read_text())["groups"]}
    forms = defaultdict(dict)
    entry_form = {}
    for r in rows:
        if r["protein"] in clusters:
            entry_form[r["id"]] = r["form"]
            if r["n_chain"] == 1:
                f = forms[r["protein"]].setdefault(r["form"], dict(form=r["form"], sg=r["sg"], cells=[], cls=[], ids=[]))
                f["cells"].append(r["cell"])
                f["cls"].append(r["cls"])
                f["ids"].append(r["id"])
    out_d = {}
    for p, fs in forms.items():
        out_d[str(p)] = [dict(form=f["form"], sg=f["sg"], cell=[float(x) for x in np.median(np.array(f["cells"]), 0)],
                              n_entries=len(f["ids"]), cls=max(set(f["cls"]), key=f["cls"].count), ids=f["ids"][:50]) for f in fs.values()]
    Path(out).write_text(json.dumps(dict(forms=out_d, entry_form=entry_form)))
    n = [len(v) for v in out_d.values()]
    print(f"{len(out_d)} proteins, {sum(n)} one-chain forms (median {np.median(n):.0f}, max {max(n)})")


def match(man_path, shards):
    man = json.loads(Path(man_path).read_text())
    forms, entry_form = man["forms"], man["entry_form"]
    rows = [x for p in shards for x in json.loads(Path(p).read_text()) if "cells" in x]
    conf = defaultdict(dict)
    for x in rows:
        conf[(x["cluster"], x["A"], x["B"])][x["sg"]] = x
    rng = np.random.default_rng(0)
    by_sg = defaultdict(list)                                  # decoys: known forms of other proteins
    for p, fs in forms.items():
        for f in fs:
            by_sg[f["sg"]].append((p, f))
    rec = defaultdict(list)
    for (cl, A, B), per in conf.items():
        fa, fb = entry_form.get(A), entry_form.get(B)
        pool = {}
        for sg, x in per.items():
            phi = np.array(x["phi"])
            keep = phi <= PHI_MAX
            pool[sg] = dict(c=canon(np.array(x["cells"])[keep], sg), phi=phi[keep],
                            g=np.array(x["dep"][0])[keep] if "dep" in x else None)
        all_phi = np.concatenate([v["phi"] for v in pool.values()])
        all_g = np.concatenate([v["g"] for v in pool.values()]) if all(v["g"] is not None for v in pool.values()) else None
        n_tot = len(all_phi)
        top = np.percentile(all_phi, 90)

        def test(f, sg):
            m = matches(pool[sg]["c"], canon(f["cell"], sg)[0])
            r = dict(hit=bool(m.any()), frac=float(m.sum() / n_tot), n=int(m.sum()),
                     frac_top=float((m & (pool[sg]["phi"] >= top)).sum() / max((all_phi >= top).sum(), 1)))
            if m.any():
                r["dens_rank"] = float((all_phi > pool[sg]["phi"][m].max()).mean())
                if all_g is not None:
                    r["gain_rank"] = float((all_g > pool[sg]["g"][m].max()).mean())
            return r

        for f in forms.get(str(cl), []):
            if f["sg"] not in pool:
                continue
            kind = "own" if f["form"] == fa else "pair" if f["form"] == fb else "other"
            rec[kind].append((cl, test(f, f["sg"])))
        for sg in pool:                                         # decoys
            cand = [f for p, f in by_sg.get(sg, []) if p != str(cl)]
            for i in rng.choice(len(cand), min(6, len(cand)), replace=False) if cand else []:
                rec["decoy"].append((cl, test(cand[i], sg)))

    def agg(vals):
        pc = defaultdict(list)
        for c, v in vals:
            if v is not None and v == v:
                pc[c].append(v)
        m = np.array([np.mean(v) for v in pc.values()])
        return f"{m.mean():.4f} +- {m.std() / np.sqrt(len(m)):.4f} (n={len(m)})" if len(m) else "n/a"

    print(f"{len(conf)} conformers; known one-chain forms tested: " + ", ".join(f"{k} {len(v)}" for k, v in rec.items()))
    print("(means over proteins)")
    for kind in ("own", "pair", "other", "decoy"):
        v = rec[kind]
        if not v:
            continue
        print(f"-- {kind} forms --")
        print(f"  some searched packing has this cell shape                 {agg([(c, float(r['hit'])) for c, r in v])}")
        print(f"  share of all searched packings with this cell shape       {agg([(c, r['frac']) for c, r in v])}")
        print(f"  share of the densest 10% of packings with this cell shape {agg([(c, r['frac_top']) for c, r in v])}")
        print(f"  when matched: searched packings denser than the best match {agg([(c, r.get('dens_rank')) for c, r in v if r['hit']])}")
        print(f"  when matched: searched packings with larger 1.4 A gain     {agg([(c, r.get('gain_rank')) for c, r in v if r['hit'] and 'gain_rank' in r])}")


if __name__ == "__main__":
    if sys.argv[1] == "manifest":
        manifest(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        match(sys.argv[2], sys.argv[3:])
