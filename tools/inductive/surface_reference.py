#!/usr/bin/env python3
"""Residue composition of native-contact and decoy-contact atoms relative to a neutral
reference: the solvent-accessible surface of the same monomer (Shrake-Rupley, 1.4 A probe).

Tells apart "natives are special" from "decoys are biased".

  surface_reference.py NPZ_DIR OUT_JSON [--limit 400] [--jobs 32]
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dataset import AA  # noqa: E402


def sphere(n=64):
    k = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * k / n)
    th = np.pi * (1 + 5 ** 0.5) * k
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


def sasa(X, R, probe=1.4, pts=sphere()):
    tree = cKDTree(X)
    rr = R + probe
    out = np.zeros(len(X))
    for i in range(len(X)):
        P = X[i] + rr[i] * pts
        nb = [j for j in tree.query_ball_point(X[i], rr[i] + rr.max()) if j != i]
        if not nb:
            out[i] = 4 * np.pi * rr[i] ** 2
            continue
        d = np.linalg.norm(P[:, None] - X[nb][None], axis=-1)
        out[i] = 4 * np.pi * rr[i] ** 2 * float((d >= rr[nb][None]).all(1).mean())
    return out


def one(path):
    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    X, R = d["X"].astype(float), d["R"].astype(float)
    aa = np.array([AA.index(str(r)) for r in d["resname"]])
    area = sasa(X, R)
    surf = np.bincount(aa, weights=area, minlength=20)

    def comp(prefix, sel):
        off = d[f"{prefix}_off"]
        w = np.zeros(len(X))
        for k in range(len(off) - 1):
            if not sel(k):
                continue
            sl = slice(off[k], off[k + 1])
            psi = d[f"{prefix}_psi"][sl].astype(float)
            if psi.sum() < 40.0:
                continue
            # each contacting atom counted once per pose, weighted by its exposed area
            atoms = np.unique(np.r_[d[f"{prefix}_i"][sl], d[f"{prefix}_j"][sl]].astype(int))
            w[atoms] += area[atoms]
        return np.bincount(aa, weights=w, minlength=20)

    return dict(surf=surf.tolist(), nat=comp("nat", lambda k: True).tolist(),
                dec=comp("dec", lambda k: k < meta["n_hard"]).tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz_dir")
    ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--jobs", type=int, default=32)
    a = ap.parse_args()
    files = sorted(str(f) for f in Path(a.npz_dir).glob("*.npz"))[: a.limit]
    with Pool(a.jobs) as pool:
        rows = pool.map(one, files, chunksize=4)
    rng = np.random.default_rng(0)
    S, N, Dc = (np.array([r[k] for r in rows]) for k in ("surf", "nat", "dec"))

    def lo(A, B, idx):
        a_, b_ = A[idx].sum(0), B[idx].sum(0)
        return np.log2((a_ / a_.sum()) / (b_ / b_.sum()))

    full = np.arange(len(rows))
    res = {}
    print(f"{len(rows)} structures. log2 odds of exposed-area-weighted residue composition (95% CI)")
    print("res   native/surface          decoy/surface           native/decoy")
    tabs = {}
    for name, (A, B) in dict(nat_surf=(N, S), dec_surf=(Dc, S), nat_dec=(N, Dc)).items():
        v = lo(A, B, full)
        bs = np.array([lo(A, B, rng.integers(0, len(rows), len(rows))) for _ in range(200)])
        tabs[name] = (v, np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0))
    for k in np.argsort(-tabs["nat_surf"][0]):
        cells = "   ".join(f"{tabs[n][0][k]:+.2f} [{tabs[n][1][k]:+.2f},{tabs[n][2][k]:+.2f}]" for n in ("nat_surf", "dec_surf", "nat_dec"))
        print(f"{AA[k]}   {cells}")
        res[AA[k]] = {n: [float(tabs[n][j][k]) for j in range(3)] for n in tabs}
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
