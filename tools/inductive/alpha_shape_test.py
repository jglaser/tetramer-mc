#!/usr/bin/env python3
"""Is rigid shape predictive of crystal contacts, and at what resolution?

Each conformer is replaced by its alpha-closed solid: the region a probe sphere of radius
alpha cannot enter (alpha = 0 is the van der Waals union, large alpha approaches the convex
hull). The solid is stored as a signed-distance field on a grid. For a protein with crystal
forms A and B, on the shape of conformer A:
    self   : form A's contacts
    cross  : form B's contacts (pose transferred by superposition; never dropped)
    decoys : rigid poses optimised for burial on this same shape
Every pose is slid along the centre-of-mass axis until the two solids just touch, then scored
by buried surface (surface elements of either body within 2.8 A of the other, same kernel as
the atomistic score). No fitted parameters.

  alpha_shape_test.py --poly polymorphs.json --npz POLYMONO_DIR --out OUT.json [--alphas 0,1.4,3,6,12]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from crossform import atom_map, kabsch  # noqa: E402
from geom import pose_inverse, random_rotations, rot_angle_deg  # noqa: E402

SHELL = 2.8
MIN_BURIAL_ATOMISTIC = 40.0
_shell = [SHELL]       # current interaction range; changed only by --depletant


def build_shape(X, R, alpha, h, dev, max_pts=4000, seed=0, pad=None):
    pad = alpha + 6.0 if pad is None else pad
    lo = X.min(0) - pad
    n = np.ceil((X.max(0) + pad - lo) / h).astype(int) + 1
    ax = [lo[k] + h * np.arange(n[k]) for k in range(3)]
    G = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    d, idx = cKDTree(X).query(G, k=8)
    d_atoms = (d - R[idx]).min(1).reshape(n)
    if alpha > 0:
        probe_ok = d_atoms >= alpha                      # allowed probe centres
        solid = distance_transform_edt(~probe_ok, sampling=h) >= alpha
        solid |= d_atoms < 0
    else:
        solid = d_atoms < 0
    sdf = distance_transform_edt(~solid, sampling=h) - distance_transform_edt(solid, sampling=h)
    sdf = np.where(sdf > 0, sdf - 0.5 * h, sdf + 0.5 * h)
    er = np.zeros_like(solid)
    er[1:-1, 1:-1, 1:-1] = (solid[:-2, 1:-1, 1:-1] & solid[2:, 1:-1, 1:-1] & solid[1:-1, :-2, 1:-1]
                            & solid[1:-1, 2:, 1:-1] & solid[1:-1, 1:-1, :-2] & solid[1:-1, 1:-1, 2:])
    surf = np.argwhere(solid & ~er)
    pts = lo + h * surf
    area_total = len(pts) * h * h
    if len(pts) > max_pts:
        pts = pts[np.random.default_rng(seed).choice(len(pts), max_pts, replace=False)]
    w = area_total / len(pts)
    vol = torch.tensor(sdf, dtype=torch.float32, device=dev).permute(2, 1, 0)[None, None]  # [z, y, x]
    return dict(vol=vol, lo=torch.tensor(lo, dtype=torch.float32, device=dev),
                span=torch.tensor(h * (n - 1), dtype=torch.float32, device=dev),
                pts=torch.tensor(pts, dtype=torch.float32, device=dev), w=w,
                com=torch.tensor(pts.mean(0), dtype=torch.float32, device=dev),
                ext=float(np.linalg.norm(pts - pts.mean(0), axis=1).max()), volume=float(solid.sum() * h**3),
                area=float(area_total))


def sample(sh, P):
    """Signed distance at points P [..., 3] (positive outside)."""
    g = 2.0 * (P - sh["lo"]) / sh["span"] - 1.0
    out = F.grid_sample(sh["vol"], g.reshape(1, -1, 1, 1, 3), mode="bilinear", padding_mode="border", align_corners=True)
    return out.reshape(P.shape[:-1])


def psi(g):
    return torch.clamp((4.0 / 3.0) * (_shell[0] - g) / _shell[0], 0.0, 1.0)


def score(sh, Rm, t, chunk=600):
    """min gap and burial for poses (Rm [P,3,3], t [P,3]); partner = Rm @ x + t."""
    gaps, bur = [], []
    for k in range(0, len(Rm), chunk):
        R_, t_ = Rm[k:k + chunk], t[k:k + chunk]
        gB = sample(sh, sh["pts"][None] @ R_.transpose(1, 2) + t_[:, None])
        gA = sample(sh, (sh["pts"][None] - t_[:, None]) @ R_)
        gaps.append(torch.minimum(gB.min(1).values, gA.min(1).values))
        bur.append((psi(gB).sum(1) + psi(gA).sum(1)) * sh["w"])
    return torch.cat(gaps), torch.cat(bur)


def slide(sh, Rm, t0, axis, lo, hi, iters=13):
    """Bisection for the touching position t0 + s*axis (gap(lo) < 0 <= gap(hi) assumed)."""
    lo = torch.full((len(Rm),), lo, device=t0.device)
    hi = torch.full((len(Rm),), hi, device=t0.device)
    g_lo, _ = score(sh, Rm, t0 + lo[:, None] * axis)
    hi = torch.where(g_lo >= 0, lo, hi)  # already clear at the innermost position
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        g, _ = score(sh, Rm, t0 + mid[:, None] * axis)
        ok = g >= 0
        hi = torch.where(ok, mid, hi)
        lo = torch.where(ok, lo, mid)
    t = t0 + hi[:, None] * axis
    g, b = score(sh, Rm, t)
    return t, g, b


def com_axis(sh, Rm, t):
    a = (sh["com"] @ Rm.transpose(1, 2)).squeeze(1) + t - sh["com"] if Rm.dim() == 3 else None
    nrm = a.norm(dim=1, keepdim=True)
    rnd = F.normalize(torch.randn_like(a), dim=1)
    return torch.where(nrm > 1e-3, a / nrm.clamp(min=1e-6), rnd)


def touch_natives(sh, poses):
    if not poses:
        return torch.zeros(0, device=sh["pts"].device)
    Rm = torch.tensor(np.array([p[1] for p in poses]), dtype=torch.float32, device=sh["pts"].device)
    t = torch.tensor(np.array([p[0] for p in poses]), dtype=torch.float32, device=sh["pts"].device)
    ax = com_axis(sh, Rm, t)
    _, _, b = slide(sh, Rm, t, ax, -4.0, 2.0 * sh["ext"] + 8.0)
    return b


def small_rots(n, max_deg, dev):
    ax = F.normalize(torch.randn(n, 3, device=dev), dim=1)
    th = torch.deg2rad(torch.tensor(max_deg, device=dev)) * (2 * torch.rand(n, device=dev) - 1)
    K = torch.zeros(n, 3, 3, device=dev)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -ax[:, 2], ax[:, 1], ax[:, 2], -ax[:, 0], -ax[:, 1], ax[:, 0]
    return torch.eye(3, device=dev)[None] + torch.sin(th)[:, None, None] * K + (1 - torch.cos(th))[:, None, None] * (K @ K)


def make_decoys(sh, exclude, rng, n_try, n_refine, rounds, n_keep):
    dev = sh["pts"].device
    Rm = torch.tensor(random_rotations(rng, n_try), dtype=torch.float32, device=dev)
    ax = F.normalize(torch.tensor(rng.normal(size=(n_try, 3)), dtype=torch.float32, device=dev), dim=1)
    t0 = sh["com"][None] - (sh["com"] @ Rm.transpose(1, 2)).squeeze(1)  # centroids coincide
    t, _, b = slide(sh, Rm, t0, ax, 0.0, 2.0 * sh["ext"] + 8.0)
    random_b = b.clone()
    top = torch.argsort(-b)[:n_refine]
    Rm, t, b, ax = Rm[top], t[top], b[top], ax[top]
    for _ in range(rounds):
        dR = small_rots(len(Rm), 6.0, dev)
        cB = (sh["com"] @ Rm.transpose(1, 2)).squeeze(1) + t          # partner centroid
        Rn = dR @ Rm
        axn = F.normalize(ax + 0.1 * torch.randn_like(ax), dim=1)
        tn = cB + 0.5 * torch.randn_like(cB) - (sh["com"] @ Rn.transpose(1, 2)).squeeze(1)
        tt, _, bn = slide(sh, Rn, tn - 3.0 * axn, axn, 0.0, 9.0)
        acc = bn > b
        Rm = torch.where(acc[:, None, None], Rn, Rm)
        t = torch.where(acc[:, None], tt, t)
        ax = torch.where(acc[:, None], axn, ax)
        b = torch.where(acc, bn, b)
    Rn_, tn_, bn_ = Rm.cpu().numpy().astype(float), t.cpu().numpy().astype(float), b.cpu().numpy()
    keep = []
    for k in np.argsort(-bn_):
        ti, Ri = pose_inverse(tn_[k], Rn_[k])
        if any((np.linalg.norm(tt - te) < 6.0 and rot_angle_deg(RR, Re) < 35.0)
               for te, Re in exclude for tt, RR in ((tn_[k], Rn_[k]), (ti, Ri))):
            continue
        keep.append(bn_[k])
        if len(keep) >= n_keep:
            break
    return np.array(keep), random_b.cpu().numpy()


def auc(pos, neg):
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None]
    return float(((pos > neg) + 0.5 * (pos == neg)).mean()) if pos.size and neg.size else float("nan")


def native_poses(d):
    off = d["nat_off"]
    return [(d["nat_t"][k].astype(float), d["nat_R"][k].astype(float)) for k in range(len(off) - 1)
            if d["nat_psi"][off[k]:off[k + 1]].astype(float).sum() >= MIN_BURIAL_ATOMISTIC]


def same(t, Rm, poses, dt=4.0, dang=25.0):
    ti, Ri = pose_inverse(t, Rm)
    return any((np.linalg.norm(tt - tn) < dt and rot_angle_deg(RR, Rn) < dang) for tn, Rn in poses for tt, RR in ((t, Rm), (ti, Ri)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poly", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--alphas", default="0,1.4,3,6,12")
    ap.add_argument("--h", type=float, default=0.8)
    ap.add_argument("--max-groups", type=int, default=150)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--n-try", type=int, default=2500)
    ap.add_argument("--n-refine", type=int, default=300)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--n-keep", type=int, default=150)
    ap.add_argument("--max-rmsd", type=float, default=2.0)
    ap.add_argument("--depletant", action="store_true",
                    help="interaction range 2*alpha (depletant of radius alpha) instead of the fixed 2.8 A")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    dev = torch.device(a.device)
    alphas = [float(x) for x in a.alphas.split(",")]
    si, sn = (int(x) for x in a.shard.split("/"))
    groups = []
    for g in json.loads(Path(a.poly).read_text())["groups"]:
        ids = [e["id"] for e in g["entries"] if (Path(a.npz) / f"{e['id']}.npz").exists()][:2]
        if len(ids) == 2:
            groups.append((g["cluster"], ids))
    groups = groups[: a.max_groups][si::sn]
    rows = []
    for gi, (cluster, ids) in enumerate(groups):
        ds = {i: np.load(Path(a.npz) / f"{i}.npz", allow_pickle=False) for i in ids}
        for A, B in ((ids[0], ids[1]), (ids[1], ids[0])):
            XA, RA, XB = ds[A]["X"].astype(float), ds[A]["R"].astype(float), ds[B]["X"].astype(float)
            try:
                ia, ib = atom_map(ds[A], ds[B])
            except Exception:
                continue
            if len(ia) < 0.9 * min(len(XA), len(XB)):
                continue
            ca = np.array([k for k, i in enumerate(ia) if str(ds[A]["atomname"][i]) == "CA"])
            Q, c = kabsch(XA[ia[ca]], XB[ib[ca]])
            rmsd = float(np.sqrt((((XB[ib] @ Q.T + c) - XA[ia]) ** 2).sum(1).mean()))
            if rmsd > a.max_rmsd:
                continue
            natA = native_poses(ds[A])
            cross = []
            for tB, RB in native_poses(ds[B]):
                Rp = Q @ RB @ Q.T
                tp = Q @ tB + c - Rp @ c
                if not same(tp, Rp, natA):
                    cross.append((tp, Rp))
            if not natA or not cross:
                continue
            for al in alphas:
                rng = np.random.default_rng(hash((A, al)) % 2**32)
                torch.manual_seed(int(rng.integers(1 << 30)))
                _shell[0] = max(SHELL, 2.0 * al) if a.depletant else SHELL
                sh = build_shape(XA, RA, al, a.h, dev, pad=max(al + 6.0, _shell[0] + 3.0))
                bs = touch_natives(sh, natA).cpu().numpy()
                bc = touch_natives(sh, cross).cpu().numpy()
                hard, rand = make_decoys(sh, natA + cross, rng, a.n_try, a.n_refine, a.rounds, a.n_keep)
                rows.append(dict(cluster=cluster, A=A, B=B, alpha=al, rmsd=rmsd, n_self=len(bs), n_cross=len(bc),
                                 self_hard=auc(bs, hard), cross_hard=auc(bc, hard), self_rand=auc(bs, rand),
                                 cross_rand=auc(bc, rand), b_self=float(bs.mean()), b_cross=float(bc.mean()),
                                 b_hard=float(hard.mean()), b_rand=float(rand.mean()), shell=_shell[0], area=sh["area"], volume=sh["volume"]))
        if (gi + 1) % 5 == 0:
            print(f"{gi + 1}/{len(groups)} proteins", flush=True)
            Path(a.out).write_text(json.dumps(rows))
    Path(a.out).write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
