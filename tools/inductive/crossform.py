#!/usr/bin/env python3
"""Cross-crystal-form control: is a model reading rules, or the lattice imprint in the coordinates?

For a protein with crystal forms A and B (same sequence, different space group), the contacts
of form B are transferred onto the monomer taken from form A. A model that only sees monomer A
is then asked to rank
    self  : form A's own contacts            (coordinates adapted to these contacts)
    cross : form B's contacts on monomer A   (coordinates never saw these contacts)
against monomer A's decoys. A lattice-imprint reader scores self >> cross ~ decoys.

Also reports model-free polymorph statistics: how often a contact pose, or a surface patch,
is reused between crystal forms.

  crossform.py --poly polymorphs.json --npz DIR [--model RUN/model.pt ...] --out OUT.json [--only-split val,test]
"""
import argparse
import json
import sys
from pathlib import Path

import gemmi
import numpy as np
import torch
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from benchmark_overlap import seq_from, ONE  # noqa: E402
from dataset import featurise, split_of  # noqa: E402
from geom import min_gap, pose_inverse, pose_pairs, rot_angle_deg  # noqa: E402
from train import auroc, make_model, s_cos  # noqa: E402

MIN_BURIAL = 40.0


def residues(d):
    order, idx = [], {}
    for k, (r, n) in enumerate(zip(d["resname"], d["resnum"])):
        if n not in idx:
            idx[n] = len(order)
            order.append((int(n), str(r)))
    return order, idx


def atom_map(dA, dB):
    """Indices (ia, ib) of atoms present in both entries, matched through a sequence alignment."""
    ra, _ = residues(dA)
    rb, _ = residues(dB)
    sa = [ONE.get(r, "X") for _, r in ra]
    sb = [ONE.get(r, "X") for _, r in rb]
    al = gemmi.align_string_sequences(sa, sb, [])
    ga, gb = al.add_gaps("".join(sa), 1), al.add_gaps("".join(sb), 2)
    pa = pb = 0
    resmap = {}
    for ca, cb in zip(ga, gb):
        if ca != "-" and cb != "-" and ca == cb:
            resmap[ra[pa][0]] = rb[pb][0]
        pa += ca != "-"
        pb += cb != "-"
    keyB = {(int(n), str(a)): k for k, (n, a) in enumerate(zip(dB["resnum"], dB["atomname"]))}
    ia, ib = [], []
    for k, (n, a) in enumerate(zip(dA["resnum"], dA["atomname"])):
        m = resmap.get(int(n))
        if m is not None and (m, str(a)) in keyB:
            ia.append(k)
            ib.append(keyB[(m, str(a))])
    return np.array(ia), np.array(ib)


def kabsch(P, Q):
    """Rotation Rm and translation c with P ~ Q @ Rm.T + c."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (Q - qc).T @ (P - pc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    Rm = Vt.T @ np.diag([1, 1, d]) @ U.T
    return Rm, pc - Rm @ qc


def native_poses(d, min_burial=MIN_BURIAL):
    off = d["nat_off"]
    out = []
    for k in range(len(off) - 1):
        sl = slice(off[k], off[k + 1])
        if d["nat_psi"][sl].astype(float).sum() >= min_burial:
            out.append((d["nat_t"][k].astype(float), d["nat_R"][k].astype(float),
                        set(d["nat_i"][sl].tolist()) | set(d["nat_j"][sl].tolist())))
    return out


def same_pose(t, Rm, poses, dt=4.0, dang=25.0):
    ti, Ri = pose_inverse(t, Rm)
    return any((np.linalg.norm(tt - tn) < dt and rot_angle_deg(RR, Rn) < dang)
               for tn, Rn, _ in poses for tt, RR in ((t, Rm), (ti, Ri)))


def retract_to(X, R, tree, t, Rm, target=-0.6):
    com = X.mean(0)
    axis = (com @ Rm.T + t) - com
    n = np.linalg.norm(axis)
    if n < 1e-6:
        return None
    axis /= n
    if min_gap(X, R, tree, t, Rm) >= target:
        return t, 0.0
    lo, hi = 0.0, 4.0
    if min_gap(X, R, tree, t + hi * axis, Rm) < target:
        return None
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        if min_gap(X, R, tree, t + mid * axis, Rm) >= target:
            hi = mid
        else:
            lo = mid
    return t + hi * axis, hi


def build_pair(dA, dB):
    """Transfer form-B contacts onto monomer A. Returns dict or None."""
    ia, ib = atom_map(dA, dB)
    XA, XB = dA["X"].astype(float), dB["X"].astype(float)
    if len(ia) < 0.9 * min(len(XA), len(XB)):
        return None
    ca = np.array([k for k, i in enumerate(ia) if str(dA["atomname"][i]) == "CA"])
    Q, c = kabsch(XA[ia[ca]], XB[ib[ca]])
    rmsd = float(np.sqrt((((XB[ib] @ Q.T + c) - XA[ia]) ** 2).sum(1).mean()))
    natA, natB = native_poses(dA), native_poses(dB)
    RA = dA["R"].astype(float)
    tree = cKDTree(XA)
    b2a = dict(zip(ib.tolist(), ia.tolist()))
    cross, n_shared, n_fail = [], 0, 0
    patchA = set().union(*[p[2] for p in natA]) if natA else set()
    patch_overlap = []
    for tB, RB, atomsB in natB:
        Rp = Q @ RB @ Q.T
        tp = Q @ tB + c - Rp @ c
        mapped = {b2a[x] for x in atomsB if x in b2a}
        if mapped:
            patch_overlap.append(len(mapped & patchA) / len(mapped))
        if same_pose(tp, Rp, natA):
            n_shared += 1
            continue
        r = retract_to(XA, RA, tree, tp, Rp)
        if r is None or r[1] > 2.0:
            n_fail += 1
            continue
        i, j, psi, g = pose_pairs(XA, RA, tree, r[0], Rp)
        if psi.sum() < MIN_BURIAL:
            n_fail += 1
            continue
        cross.append((i, j, psi))
    return dict(rmsd=rmsd, cross=cross, n_shared=n_shared, n_fail=n_fail, n_natB=len(natB), n_natA=len(natA),
                patch_overlap=patch_overlap, patchA_frac=len(patchA))


def structure_tensors(d, cross, dev):
    X = d["X"].astype(np.float64)
    t, cls, f, nrm = featurise(X, d["resname"], d["atomname"])
    n = len(X)
    segs, lab = [], []

    def add(prefix, label, sel=None):
        off = d[f"{prefix}_off"]
        for k in range(len(off) - 1):
            sl = slice(off[k], off[k + 1])
            psi = d[f"{prefix}_psi"][sl].astype(np.float32)
            if label == "self" and psi.sum() < MIN_BURIAL:
                continue
            segs.append((d[f"{prefix}_i"][sl].astype(np.int64), d[f"{prefix}_j"][sl].astype(np.int64), psi))
            lab.append(label)

    add("nat", "self")
    add("dec", "decoy")
    for i, j, psi in cross:
        segs.append((i.astype(np.int64), j.astype(np.int64), psi.astype(np.float32)))
        lab.append("cross")
    pose = np.concatenate([np.full(len(s[0]), k) for k, s in enumerate(segs)])
    s = dict(n=n, X=torch.tensor(X, dtype=torch.float32), types=torch.tensor(t), feat=torch.tensor(f),
             normals=torch.tensor(nrm), pi=torch.tensor(np.concatenate([x[0] for x in segs])),
             pj=torch.tensor(np.concatenate([x[1] for x in segs])), psi=torch.tensor(np.concatenate([x[2] for x in segs])),
             pose=torch.tensor(pose), n_pose=len(segs))
    burial = np.array([float(x[2].sum()) for x in segs])
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in s.items()}, np.array(lab), burial


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poly", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--model", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--only-split", default="val,test")
    ap.add_argument("--forced", default=None)
    ap.add_argument("--max-rmsd", type=float, default=1.5)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    dev = torch.device(a.device)
    poly = json.loads(Path(a.poly).read_text())
    keep = set(a.only_split.split(",")) if a.only_split != "all" else {"train", "val", "test"}
    models = {}
    for m in a.model:
        ck = torch.load(m, weights_only=False)
        net = make_model(ck["model"])
        net.load_state_dict(ck["state"])
        models[Path(m).parent.name] = net.to(dev).eval()
    models.setdefault("burial", make_model("burial").to(dev))
    rows = []
    stats = dict(n_groups=0, n_pairs=0, n_natB=0, n_shared=0, n_fail=0, n_cross=0, patch_overlap=[], rmsd=[])
    for g in poly["groups"]:
        if split_of(f"c30:{g['c30']}") not in keep:
            continue
        files = {e["id"]: Path(a.npz) / f"{e['id']}.npz" for e in g["entries"]}
        ds = {k: np.load(f, allow_pickle=False) for k, f in files.items() if f.exists()}
        if len(ds) < 2:
            continue
        stats["n_groups"] += 1
        for A in ds:
            for B in ds:
                if A == B:
                    continue
                try:
                    bp = build_pair(ds[A], ds[B])
                except Exception:
                    bp = None
                if bp is None or bp["rmsd"] > a.max_rmsd:
                    continue
                stats["n_pairs"] += 1
                for k in ("n_natB", "n_shared", "n_fail"):
                    stats[k] += bp[k]
                stats["n_cross"] += len(bp["cross"])
                stats["patch_overlap"] += bp["patch_overlap"]
                stats["rmsd"].append(bp["rmsd"])
                if not bp["cross"]:
                    continue
                s, lab, burial = structure_tensors(ds[A], bp["cross"], dev)
                row = dict(A=A, B=B, cluster=g["cluster"], rmsd=bp["rmsd"], n_cross=len(bp["cross"]),
                           burial_self=float(burial[lab == "self"].mean()) if (lab == "self").any() else None,
                           burial_cross=float(burial[lab == "cross"].mean()))
                with torch.no_grad():
                    for name, net in models.items():
                        U, V, Av = net(s)
                        S = s_cos(U, V, Av, s["pi"], s["pj"], s["psi"], s["pose"], s["n_pose"], s["n"]).cpu()
                        sd = S[torch.tensor(lab == "decoy")]
                        row[f"{name}:self"] = auroc(S[torch.tensor(lab == "self")], sd)
                        row[f"{name}:cross"] = auroc(S[torch.tensor(lab == "cross")], sd)
                rows.append(row)
    po = np.array(stats.pop("patch_overlap"))
    rm = np.array(stats.pop("rmsd"))
    summary = dict(stats, mean_rmsd=float(rm.mean()) if len(rm) else None,
                   frac_contacts_shared_pose=stats["n_shared"] / max(stats["n_natB"], 1),
                   mean_patch_overlap=float(po.mean()) if len(po) else None)
    for name in models:
        for kind in ("self", "cross"):
            v = np.array([r[f"{name}:{kind}"] for r in rows], dtype=float)
            v = v[np.isfinite(v)]
            summary[f"{name}:{kind}"] = [float(v.mean()), float(v.std() / np.sqrt(max(len(v), 1))), len(v)]
    print(json.dumps(summary, indent=1))
    Path(a.out).write_text(json.dumps(dict(summary=summary, rows=rows), indent=1))


if __name__ == "__main__":
    main()
