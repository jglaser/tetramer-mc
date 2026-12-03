#!/usr/bin/env python3
"""Model-free statistics of native crystal contacts versus hard decoys on the same protein.

Decoys are rigid surface-touching poses of the same monomer, so every contrast here is
controlled for the protein's own surface composition and accessibility.

Outputs (JSON + printed tables):
  1. single-descriptor AUROCs (per structure, averaged): which simple pose property separates
     native contacts from decoys. Includes fit-tightness controls that detect lattice imprint.
  2. residue-type log-odds of being in a native vs decoy interface.
  3. chemical-class pair log-odds (7 x 7), native vs decoy.
Bootstrap over structures gives the confidence intervals.

  rules.py NPZ_DIR OUT_JSON [--jobs 64]
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dataset import AA, chem_class  # noqa: E402

CLS = ["cation", "anion", "polarN", "polarO", "aromC", "aliphC", "sulfur"]
MIN_BURIAL = 40.0


def descriptors(i, j, psi, g, cls, res_idx):
    ci, cj = cls[i], cls[j]
    pol_i, pol_j = ci <= 3, cj <= 3
    w = psi.sum()
    hb = ((ci == 2) | (ci == 0) | (ci == 3)) & ((cj == 3) | (cj == 1) | (cj == 2)) & pol_i & pol_j & (g < 0.25)
    salt = ((ci == 0) & (cj == 1)) | ((ci == 1) & (cj == 0))
    like = ((ci == 0) & (cj == 0)) | ((ci == 1) & (cj == 1))
    apol = (ci >= 4) & (cj >= 4)
    mixed = pol_i ^ pol_j
    ni, nj = len(np.unique(i)), len(np.unique(j))
    return dict(
        burial=w,
        n_atoms=ni + nj,
        pairs_per_atom=len(i) / max(ni + nj, 1),
        frac_saturated=float((psi >= 0.999).mean()),
        frac_tight=float((g < 0.3).mean()),
        n_overlap=float((g < -0.05).sum()),
        mean_gap=float(g.mean()),
        n_hbond=float(hb.sum()),
        n_saltbridge=float((salt & (g < 1.0)).sum()),
        frac_apolar=float((psi * apol).sum() / w),
        frac_polar_polar=float((psi * (pol_i & pol_j)).sum() / w),
        frac_mixed=float((psi * mixed).sum() / w),
        frac_like_charge=float((psi * like).sum() / w),
        n_residues=float(len(np.unique(res_idx[i])) + len(np.unique(res_idx[j]))),
        asym=abs(ni - nj) / max(ni + nj, 1),
    )


def auc(pos, neg):
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None]
    return float(((pos > neg) + 0.5 * (pos == neg)).mean())


def one(path):
    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    resname, atomname, resnum = d["resname"], d["atomname"], d["resnum"]
    cls = np.array([chem_class(str(r), str(a)) for r, a in zip(resname, atomname)])
    aa_idx = np.array([AA.index(str(r)) for r in resname])
    out = {"pdb_id": meta["pdb_id"], "sg": meta["space_group"]}

    def collect(prefix, sel=None):
        off = d[f"{prefix}_off"]
        rows, res_w, pair_w = [], np.zeros(20), np.zeros((7, 7))
        for k in range(len(off) - 1):
            if sel is not None and not sel[k]:
                continue
            sl = slice(off[k], off[k + 1])
            i, j = d[f"{prefix}_i"][sl].astype(int), d[f"{prefix}_j"][sl].astype(int)
            psi, g = d[f"{prefix}_psi"][sl].astype(float), d[f"{prefix}_g"][sl].astype(float)
            if psi.sum() < MIN_BURIAL:
                continue
            rows.append(descriptors(i, j, psi, g, cls, resnum))
            np.add.at(res_w, aa_idx[i], psi)
            np.add.at(res_w, aa_idx[j], psi)
            np.add.at(pair_w, (cls[i], cls[j]), psi)
            np.add.at(pair_w, (cls[j], cls[i]), psi)
        return rows, res_w, pair_w

    nat, nat_res, nat_pair = collect("nat")
    hard = np.zeros(len(d["dec_off"]) - 1, bool)
    hard[: meta["n_hard"]] = True
    dec, dec_res, dec_pair = collect("dec", hard)
    if not nat or not dec:
        return None
    out["auc"] = {k: auc([r[k] for r in nat], [r[k] for r in dec]) for k in nat[0]}
    out["nat_mean"] = {k: float(np.mean([r[k] for r in nat])) for k in nat[0]}
    out["dec_mean"] = {k: float(np.mean([r[k] for r in dec])) for k in nat[0]}
    out["n_nat"] = len(nat)
    out["nat_res"], out["dec_res"] = nat_res.tolist(), dec_res.tolist()
    out["nat_pair"], out["dec_pair"] = nat_pair.tolist(), dec_pair.tolist()
    return out


def boot_logodds(nat, dec, rng, n_boot=300):
    """log2 odds of normalised native vs decoy weight, pooled over structures, bootstrap CI."""
    nat, dec = np.asarray(nat), np.asarray(dec)

    def lo(idx):
        a, b = nat[idx].sum(0), dec[idx].sum(0)
        return np.log2((a / a.sum() + 1e-9) / (b / b.sum() + 1e-9))

    full = lo(np.arange(len(nat)))
    bs = np.array([lo(rng.integers(0, len(nat), len(nat))) for _ in range(n_boot)])
    return full, np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz_dir")
    ap.add_argument("out")
    ap.add_argument("--jobs", type=int, default=64)
    a = ap.parse_args()
    files = sorted(str(f) for f in Path(a.npz_dir).glob("*.npz"))
    with Pool(a.jobs) as pool:
        rows = [r for r in pool.map(one, files, chunksize=8) if r]
    rng = np.random.default_rng(0)
    print(f"{len(rows)} structures, {sum(r['n_nat'] for r in rows)} native contacts (burial >= {MIN_BURIAL})\n")
    res = {"n_structures": len(rows)}
    print("1. single-descriptor AUROC, native vs hard decoys (0.5 = no information)")
    keys = list(rows[0]["auc"])
    tab = []
    for k in keys:
        v = np.array([r["auc"][k] for r in rows])
        se = v.std() / np.sqrt(len(v))
        tab.append((k, v.mean(), se, np.mean([r["nat_mean"][k] for r in rows]), np.mean([r["dec_mean"][k] for r in rows])))
    for k, m, se, nm, dm in sorted(tab, key=lambda t: -abs(t[1] - 0.5)):
        print(f"   {k:18s} AUROC {m:.3f} +- {se:.3f}   native mean {nm:8.3f}   decoy mean {dm:8.3f}")
    res["descriptor_auc"] = {k: dict(auc=m, se=se, native_mean=nm, decoy_mean=dm) for k, m, se, nm, dm in tab}

    print("\n2. residue-type log2 odds in native vs decoy interfaces (95% bootstrap CI)")
    lo, lo_l, lo_h = boot_logodds([r["nat_res"] for r in rows], [r["dec_res"] for r in rows], rng)
    for k in np.argsort(-lo):
        sig = "*" if (lo_l[k] > 0 or lo_h[k] < 0) else " "
        print(f"   {AA[k]}  {lo[k]:+.3f}  [{lo_l[k]:+.3f}, {lo_h[k]:+.3f}] {sig}")
    res["residue_log2odds"] = {AA[k]: [float(lo[k]), float(lo_l[k]), float(lo_h[k])] for k in range(20)}

    print("\n3. chemical-class pair log2 odds, native vs decoy (95% bootstrap CI)")
    P, Pl, Ph = boot_logodds([np.array(r["nat_pair"]).ravel() for r in rows],
                             [np.array(r["dec_pair"]).ravel() for r in rows], rng)
    P, Pl, Ph = P.reshape(7, 7), Pl.reshape(7, 7), Ph.reshape(7, 7)
    pairs = [(P[x, y], Pl[x, y], Ph[x, y], CLS[x], CLS[y]) for x in range(7) for y in range(x, 7)]
    for v, l, h, x, y in sorted(pairs, key=lambda t: -t[0]):
        sig = "*" if (l > 0 or h < 0) else " "
        print(f"   {x:7s} - {y:7s} {v:+.3f}  [{l:+.3f}, {h:+.3f}] {sig}")
    res["pair_log2odds"] = {f"{x}-{y}": [float(v), float(l), float(h)] for v, l, h, x, y in pairs}
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
