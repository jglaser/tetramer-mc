#!/usr/bin/env python3
"""Side-chain entropy cost of crystal contacts versus rigid alternatives.

On the monomer of crystal form A, four kinds of pose are compared:
    self   : form A's own contacts
    cross  : form B's contacts transferred onto conformer A (never shaped by this conformer)
    hard   : rigid decoys refined for burial
    random : unrefined rigid touches
For each pose: burial B (sum of pair weights, as elsewhere) and the side-chain entropy it
would freeze, S = sum over residues of s(type) * min(1, b_sc / b0), with b_sc the burial on
the residue's side-chain atoms beyond CB. Three choices of s(type):
    chi   : number of side-chain dihedrals
    ds    : T*dS of side-chain freezing in kcal/mol (Doig & Sternberg 1995 scale, values quoted
            from memory; used only as a second opinion on the chi count)
    free  : chi count, weighted by how unpacked the side chain is in the isolated monomer
            (1 - neighbours/12 of its terminal atoms within 4.5 A, other residues only)

  sidechain_entropy.py --poly polymorphs.json --npz POLYMONO_DIR --out OUT.json
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from crossform import MIN_BURIAL, build_pair  # noqa: E402

BACKBONE = {"N", "CA", "C", "O", "OXT", "CB"}
NCHI = dict(ALA=0, GLY=0, PRO=0, SER=1, CYS=1, THR=1, VAL=1, ILE=2, LEU=2, ASP=2, ASN=2, HIS=2, PHE=2, TYR=2, TRP=2,
            MET=3, GLU=3, GLN=3, LYS=4, ARG=4)
DS = dict(ALA=0.0, GLY=0.0, PRO=0.0, ARG=2.03, ASN=1.57, ASP=1.25, CYS=0.55, GLN=2.11, GLU=1.81, HIS=0.96, ILE=0.89,
          LEU=0.78, LYS=1.94, MET=1.61, PHE=0.58, SER=1.71, THR=1.63, TRP=0.97, TYR=0.98, VAL=0.51)
FLEX = ("LYS", "ARG", "GLU", "GLN", "MET")          # three or more dihedrals
B0 = (1.5, 3.0, 6.0)


def setup(d):
    X = d["X"].astype(float)
    resnum = d["resnum"]
    names = [str(a) for a in d["atomname"]]
    rname = [str(r) for r in d["resname"]]
    keys, ridx = {}, np.zeros(len(X), dtype=int)
    for k, n in enumerate(resnum):
        ridx[k] = keys.setdefault(int(n), len(keys))
    nres = len(keys)
    rtype = [""] * nres
    for k in range(len(X)):
        rtype[ridx[k]] = rname[k]
    sc = np.array([n not in BACKBONE for n in names])
    # how unpacked each side chain is in the monomer: neighbours of its two outermost atoms
    tree = cKDTree(X)
    free = np.ones(nres)
    for r in range(nres):
        at = np.nonzero((ridx == r) & sc)[0]
        if len(at) == 0:
            continue
        tip = at[-2:]
        nb = [sum(1 for q in tree.query_ball_point(X[a], 4.5) if ridx[q] != r) for a in tip]
        free[r] = float(np.clip(1 - np.mean(nb) / 12.0, 0, 1))
    chi = np.array([NCHI.get(t, 0) for t in rtype], dtype=float)
    ds = np.array([DS.get(t, 0.0) for t in rtype])
    flex = np.array([t in FLEX for t in rtype])
    return dict(ridx=ridx, sc=sc, nres=nres, chi=chi, ds=ds, free=free, flex=flex)


def pose_stats(s, i, j, psi):
    n = len(s["ridx"])
    b = np.bincount(i, weights=psi, minlength=n) + np.bincount(j, weights=psi, minlength=n)   # burial per atom, both partners
    bsc = np.bincount(s["ridx"], weights=b * s["sc"], minlength=s["nres"])
    out = dict(B=float(psi.sum()), sc_share=float((b * s["sc"]).sum() / max(b.sum(), 1e-9)),
               flex_share=float(bsc[s["flex"]].sum() / max(b.sum(), 1e-9)), n_res=int((bsc > 0.5).sum()))
    for b0 in B0:
        f = np.minimum(1.0, bsc / b0)
        out[f"chi{b0}"] = float((s["chi"] * f).sum())
        out[f"ds{b0}"] = float((s["ds"] * f).sum())
        out[f"free{b0}"] = float((s["chi"] * s["free"] * f).sum())
    return out


def auc(pos, neg):
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None]
    return float(((pos > neg) + 0.5 * (pos == neg)).mean()) if pos.size and neg.size else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poly", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-rmsd", type=float, default=2.0)
    a = ap.parse_args()
    recs = []
    for g in json.loads(Path(a.poly).read_text())["groups"]:
        ids = [e["id"] for e in g["entries"] if (Path(a.npz) / f"{e['id']}.npz").exists()][:2]
        if len(ids) < 2:
            continue
        ds = {i: np.load(Path(a.npz) / f"{i}.npz", allow_pickle=False) for i in ids}
        for A, B in ((ids[0], ids[1]), (ids[1], ids[0])):
            d = ds[A]
            try:
                bp = build_pair(d, ds[B])
            except Exception:
                bp = None
            if bp is None or bp["rmsd"] > a.max_rmsd:
                continue
            s = setup(d)
            n_hard = json.loads(str(d["meta"]))["n_hard"]
            poses = []
            for prefix, lab in (("nat", "self"), ("dec", None)):
                off = d[f"{prefix}_off"]
                for k in range(len(off) - 1):
                    sl = slice(off[k], off[k + 1])
                    psi = d[f"{prefix}_psi"][sl].astype(float)
                    if psi.sum() < MIN_BURIAL and prefix == "nat":
                        continue
                    poses.append((lab or ("hard" if k < n_hard else "random"),
                                  pose_stats(s, d[f"{prefix}_i"][sl].astype(int), d[f"{prefix}_j"][sl].astype(int), psi)))
            for i, j, psi in bp["cross"]:
                poses.append(("cross", pose_stats(s, i.astype(int), j.astype(int), psi.astype(float))))
            recs.append(dict(cluster=g["cluster"], A=A, B=B, poses=poses))
    Path(a.out).write_text(json.dumps(recs))

    kinds = ("self", "cross", "hard", "random")
    print(f"{len(recs)} conformers, {len({r['cluster'] for r in recs})} proteins; poses: " +
          ", ".join(f"{k} {sum(1 for r in recs for l, _ in r['poses'] if l == k)}" for k in kinds))

    def per_protein(f):
        """f(record) -> value or None; mean over conformers of a protein, then mean and s.e. over proteins."""
        pc = defaultdict(list)
        for r in recs:
            v = f(r)
            if v is not None and v == v:
                pc[r["cluster"]].append(v)
        m = np.array([np.mean(v) for v in pc.values()])
        return m.mean(), m.std() / np.sqrt(len(m)), len(m)

    def col(r, kind, key):
        v = [p[key] for l, p in r["poses"] if l == kind]
        return np.array(v) if v else None

    print("\nper pose, mean over proteins (s.e. in the last digits)")
    print(f"{'':44s}" + "".join(f"{k:>16s}" for k in kinds))
    rows = [("burial B", lambda p: p["B"]), ("residues with a buried side chain", lambda p: p["n_res"]),
            ("side-chain share of burial", lambda p: p["sc_share"]),
            ("share of burial on Lys/Arg/Glu/Gln/Met side chains", lambda p: p["flex_share"]),
            ("frozen dihedrals, S_chi (b0 = 3)", lambda p: p["chi3.0"]),
            ("S_chi per 100 units of burial", lambda p: 100 * p["chi3.0"] / p["B"]),
            ("T*dS, kcal/mol (b0 = 3)", lambda p: p["ds3.0"]),
            ("T*dS per 100 units of burial", lambda p: 100 * p["ds3.0"] / p["B"]),
            ("free-side-chain S per 100 units of burial", lambda p: 100 * p["free3.0"] / p["B"])]
    for lab, f in rows:
        cells = []
        for k in kinds:
            m, se, n = per_protein(lambda r, k=k: np.mean([f(p) for l, p in r["poses"] if l == k]) if any(l == k for l, _ in r["poses"]) else None)
            cells.append(f"{m:9.3f}+-{se:.3f}")
        print(f"{lab:44s}" + "".join(f"{c:>16s}" for c in cells))

    print("\nranking against burial-refined rigid decoys: AUROC of the score B - lambda * S  (mean over proteins)")
    for key, unit in (("chi3.0", "burial units per frozen dihedral"), ("ds3.0", "burial units per kcal/mol"), ("free3.0", "burial units per free dihedral"),
                      ("chi1.5", "per dihedral, b0 = 1.5"), ("chi6.0", "per dihedral, b0 = 6")):
        print(f"  S = {key}; lambda in {unit}")
        for lam in (0, 5, 10, 20, 40, 80, 160):
            cells = []
            for kind in ("self", "cross"):
                def f(r, kind=kind, lam=lam, key=key):
                    pos = [p["B"] - lam * p[key] for l, p in r["poses"] if l == kind]
                    neg = [p["B"] - lam * p[key] for l, p in r["poses"] if l == "hard"]
                    return auc(pos, neg) if pos and neg else None
                m, se, n = per_protein(f)
                cells.append(f"{kind} {m:.3f}+-{se:.3f}")
            print(f"    lambda {lam:4d}: " + "   ".join(cells))
    print("\nS alone (lower is better for the real contacts): AUROC of -S per unit burial against burial-refined decoys")
    for key in ("chi3.0", "ds3.0", "free3.0"):
        cells = []
        for kind in ("self", "cross", "random"):
            def f(r, kind=kind, key=key):
                pos = [-p[key] / p["B"] for l, p in r["poses"] if l == kind]
                neg = [-p[key] / p["B"] for l, p in r["poses"] if l == "hard"]
                return auc(pos, neg) if pos and neg else None
            m, se, n = per_protein(f)
            cells.append(f"{kind} {m:.3f}+-{se:.3f} (n={n})")
        print(f"  {key}: " + "   ".join(cells))


if __name__ == "__main__":
    main()
