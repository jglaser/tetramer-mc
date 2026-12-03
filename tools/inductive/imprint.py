#!/usr/bin/env python3
"""How strongly is a crystal lattice imprinted in the deposited monomer conformation?

For proteins with crystal forms A and B, each contact of form B is rebuilt with two rigid
copies of the monomer taken from form A (superposed on B). If monomers were rigid, the
contact would be reproduced exactly. Reported per transplanted contact:
  clash    : number of atom pairs overlapping by more than 0.6 A at the exact transplanted pose
  shift    : retraction along the centre-of-mass axis needed to clear those clashes
  retained : burial after retraction / burial of the same contact in its own crystal

  imprint.py --poly polymorphs.json --npz POLY_DIR --assembly assembly.json --out OUT.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from crossform import atom_map, kabsch, retract_to, same_pose  # noqa: E402
from geom import pose_pairs  # noqa: E402

MIN_BURIAL = 40.0


def contacts(d):
    off = d["nat_off"]
    out = []
    for k in range(len(off) - 1):
        b = float(d["nat_psi"][off[k]:off[k + 1]].astype(float).sum())
        if b >= MIN_BURIAL:
            tc = d["nat_t_crystal"][k] if "nat_t_crystal" in d.files else d["nat_t"][k]
            out.append((d["nat_t"][k].astype(float), d["nat_R"][k].astype(float), b))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poly", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--assembly", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    asm = json.loads(Path(a.assembly).read_text())
    rows = []
    for g in json.loads(Path(a.poly).read_text())["groups"]:
        ids = [e["id"] for e in g["entries"] if (Path(a.npz) / f"{e['id']}.npz").exists() and asm.get(e["id"], {}).get("monomer")]
        ds = {i: np.load(Path(a.npz) / f"{i}.npz", allow_pickle=False) for i in ids}
        for A in ds:
            XA, RA = ds[A]["X"].astype(float), ds[A]["R"].astype(float)
            tree = cKDTree(XA)
            natA = [(t, Rm, None) for t, Rm, _ in contacts(ds[A])]
            for B in ds:
                if A == B:
                    continue
                ia, ib = atom_map(ds[A], ds[B])
                XB = ds[B]["X"].astype(float)
                if len(ia) < 0.9 * min(len(XA), len(XB)):
                    continue
                ca = np.array([k for k, i in enumerate(ia) if str(ds[A]["atomname"][i]) == "CA"])
                Q, c = kabsch(XA[ia[ca]], XB[ib[ca]])
                rmsd = float(np.sqrt((((XB[ib] @ Q.T + c) - XA[ia]) ** 2).sum(1).mean()))
                rmsd_ca = float(np.sqrt((((XB[ib[ca]] @ Q.T + c) - XA[ia[ca]]) ** 2).sum(1).mean()))
                for tB, RB, bB in contacts(ds[B]):
                    Rp = Q @ RB @ Q.T
                    tp = Q @ tB + c - Rp @ c
                    shared = same_pose(tp, Rp, natA)
                    i, j, psi, gp = pose_pairs(XA, RA, tree, tp, Rp)
                    clash = int((gp < -0.6).sum())
                    r = retract_to(XA, RA, tree, tp, Rp)
                    if r is None:
                        rows.append(dict(cluster=g["cluster"], A=A, B=B, rmsd=rmsd, rmsd_ca=rmsd_ca, shared=shared,
                                         clash=clash, shift=None, retained=0.0, burial_B=bB))
                        continue
                    i, j, psi, gp = pose_pairs(XA, RA, tree, r[0], Rp)
                    rows.append(dict(cluster=g["cluster"], A=A, B=B, rmsd=rmsd, rmsd_ca=rmsd_ca, shared=shared, clash=clash,
                                     shift=float(r[1]), retained=float(psi.sum() / bB), burial_B=bB))
    def summ(sel):
        r = [x for x in rows if sel(x)]
        if not r:
            return None
        ret = np.array([x["retained"] for x in r])
        sh = np.array([x["shift"] if x["shift"] is not None else 4.0 for x in r])
        cl = np.array([x["clash"] for x in r])
        return dict(n=len(r), n_proteins=len({x["cluster"] for x in r}), retained_median=float(np.median(ret)),
                    retained_mean=float(ret.mean()), frac_retained_below_half=float((ret < 0.5).mean()),
                    frac_clash_free=float((cl == 0).mean()), clash_median=float(np.median(cl)),
                    shift_median=float(np.median(sh)), frac_shift_over_1A=float((sh > 1.0).mean()))

    out = dict(all_rmsd_le_2=summ(lambda x: x["rmsd"] <= 2.0),
               new_contacts=summ(lambda x: x["rmsd"] <= 2.0 and not x["shared"]),
               shared_contacts=summ(lambda x: x["rmsd"] <= 2.0 and x["shared"]),
               new_contacts_rigid_backbone=summ(lambda x: x["rmsd_ca"] <= 0.5 and not x["shared"]),
               heavy_atom_rmsd_median=float(np.median([x["rmsd"] for x in rows])) if rows else None,
               ca_rmsd_median=float(np.median([x["rmsd_ca"] for x in rows])) if rows else None)
    print(json.dumps(out, indent=1))
    Path(a.out).write_text(json.dumps(dict(summary=out, rows=rows)))


if __name__ == "__main__":
    main()
