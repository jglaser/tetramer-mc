#!/usr/bin/env python3
"""Rebuild decoys so that they are neutral with respect to the protein surface.

v1 decoys (random ray through the centre of mass, slide to first touch) land on protruding
groups and are depleted in hydrophobic surface; a model can then "win" by recognising the
generator. Here decoys are built the way a featureless sticky surface would dock:

  1. anchor atoms i (on A) and j (on B) are drawn in proportion to solvent-accessible area,
  2. B is oriented so the two outward normals oppose, with a random twist, and slid along the
     normal to the common minimum surface gap,
  3. rigid-body refinement maximises burial,
  4. for every native contact, the K pool decoys closest in burial are selected, so native
     and decoy burial distributions match by construction.

  redecoy.py SRC_NPZ_DIR DST_NPZ_DIR [--jobs 96] [--n-anchor 3000] [--k-match 30]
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
from geom import hat_b12, pose_inverse, rot_angle_deg  # noqa: E402
from surface_reference import sasa  # noqa: E402

SHELL = 2.8
TARGET_GAP = -0.4
MIN_BURIAL = 40.0


class Mono:
    def __init__(self, X, R):
        self.X, self.R = X, R
        self.area = sasa(X, R)
        self.surf = np.where(self.area > 1.0)[0]
        self.Xs, self.Rs = X[self.surf], R[self.surf]
        self.tree_s = cKDTree(self.Xs)
        self.tree = cKDTree(X)
        self.rmax = float(R.max())
        tree = self.tree
        nrm = np.zeros_like(X)
        for i, nb in enumerate(tree.query_ball_point(X, 12.0)):
            v = X[i] - X[nb].mean(0)
            nrm[i] = v / max(np.linalg.norm(v), 1e-6)
        self.normal = nrm
        self.com = X.mean(0)

    def gap(self, t, Rm):
        XB = self.Xs @ Rm.T + t
        d, idx = self.tree_s.query(XB, k=4, distance_upper_bound=2 * self.rmax + 3.0)
        ok = np.isfinite(d)
        if not ok.any():
            return 9.0
        return float((d - self.Rs[np.where(ok, idx, 0)] - self.Rs[:, None])[ok].min())

    def slide(self, t0, Rm, axis, s_lo=-2.0, s_hi=14.0, tol=0.03):
        """Largest-s crossing of gap(t0 + s*axis) = TARGET_GAP found by bisection."""
        if self.gap(t0 + s_hi * axis, Rm) < TARGET_GAP:
            s_hi = 45.0
            if self.gap(t0 + s_hi * axis, Rm) < TARGET_GAP:
                return None
        if self.gap(t0 + s_lo * axis, Rm) >= TARGET_GAP:
            return None
        while s_hi - s_lo > tol:
            mid = 0.5 * (s_lo + s_hi)
            if self.gap(t0 + mid * axis, Rm) >= TARGET_GAP:
                s_hi = mid
            else:
                s_lo = mid
        return t0 + s_hi * axis

    def pairs(self, t, Rm):
        XB = self.Xs @ Rm.T + t
        sm = self.tree_s.sparse_distance_matrix(cKDTree(XB), 2 * self.rmax + SHELL, output_type="coo_matrix")
        i, j, d = sm.row, sm.col, sm.data
        g = d - (self.Rs[i] + self.Rs[j])
        k = g < SHELL
        i, j, g = i[k], j[k], g[k]
        psi = hat_b12(np.clip((SHELL - g) / SHELL, 0, 1))
        return self.surf[i], self.surf[j], psi, g


def rot_between(a, b):
    """Rotation taking unit vector a to unit vector b."""
    v = np.cross(a, b)
    c = float(a @ b)
    if c < -0.999999:
        p = np.cross(a, [1.0, 0, 0])
        if np.linalg.norm(p) < 1e-3:
            p = np.cross(a, [0, 1.0, 0])
        p /= np.linalg.norm(p)
        return 2 * np.outer(p, p) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def axis_rot(ax, th):
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def near_any(t, Rm, poses, dt=6.0, dang=35.0):
    ti, Ri = pose_inverse(t, Rm)
    return any((np.linalg.norm(tt - tn) < dt and rot_angle_deg(RR, Rn) < dang)
               for tn, Rn in poses for tt, RR in ((t, Rm), (ti, Ri)))


def process(args):
    src, dst, n_anchor, n_refine, k_match, seed = args
    dst = Path(dst)
    if dst.exists():
        return "cached"
    try:
        d = np.load(src, allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        X, R = d["X"].astype(float), d["R"].astype(float)
        m = Mono(X, R)
        rng = np.random.default_rng(seed)
        nat_poses = [(d["nat_t_crystal"][k].astype(float) if "nat_t_crystal" in d else d["nat_t"][k].astype(float),
                      d["nat_R"][k].astype(float)) for k in range(len(d["nat_t"]))]
        off = d["nat_off"]
        nat_burial = np.array([d["nat_psi"][off[k]:off[k + 1]].astype(float).sum() for k in range(len(off) - 1)])
        p = m.area[m.surf] / m.area[m.surf].sum()
        pool = []
        ai = rng.choice(m.surf, size=n_anchor, p=p)
        aj = rng.choice(m.surf, size=n_anchor, p=p)
        for i, j in zip(ai, aj):
            ni, nj = m.normal[i], m.normal[j]
            Rm = axis_rot(ni, rng.uniform(0, 2 * np.pi)) @ rot_between(nj, -ni)
            t0 = X[i] - Rm @ X[j]  # anchors coincide
            t = m.slide(t0, Rm, ni)
            if t is None or near_any(t, Rm, nat_poses):
                continue
            pi, pj, psi, g = m.pairs(t, Rm)
            pool.append(dict(t=t, R=Rm, axis=ni, i=pi, j=pj, psi=psi, g=g, w=float(psi.sum())))
        pool.sort(key=lambda c: -c["w"])
        for c in pool[:n_refine]:
            for _ in range(40):
                # rotate B about the current interface centre, then re-slide along the anchor normal
                ctr = 0.5 * (X[c["i"]].mean(0) + (X[c["j"]] @ c["R"].T + c["t"]).mean(0)) if len(c["i"]) else m.com
                ax = rng.normal(size=3)
                dR = axis_rot(ax / np.linalg.norm(ax), np.radians(5.0) * rng.uniform(-1, 1))
                Rn = dR @ c["R"]
                tn = dR @ (c["t"] - ctr) + ctr + 0.4 * rng.normal(size=3)
                axis = c["axis"] + 0.1 * rng.normal(size=3)
                axis /= np.linalg.norm(axis)
                tt = m.slide(tn - 1.0 * axis, Rn, axis, s_lo=-1.5, s_hi=6.0)
                if tt is None:
                    continue
                pi, pj, psi, g = m.pairs(tt, Rn)
                w = float(psi.sum())
                if w > c["w"] and not near_any(tt, Rn, nat_poses):
                    c.update(t=tt, R=Rn, axis=axis, i=pi, j=pj, psi=psi, g=g, w=w)
        w_pool = np.array([c["w"] for c in pool])
        used = np.zeros(len(pool), bool)
        matched, match_of = [], []
        for k in np.argsort(-nat_burial):
            if nat_burial[k] < MIN_BURIAL:
                continue
            cand = np.where(~used)[0]
            pick = cand[np.argsort(np.abs(w_pool[cand] - nat_burial[k]))[:k_match]]
            used[pick] = True
            matched += pick.tolist()
            match_of += [int(k)] * len(pick)
        rest = np.where(~used)[0]
        extra = rng.choice(rest, size=min(40, len(rest)), replace=False).tolist() if len(rest) else []
        sel = [pool[k] for k in matched + extra]
        offd = np.cumsum([0] + [len(c["i"]) for c in sel]).astype(np.int64)
        cat = lambda key, dt: (np.concatenate([c[key] for c in sel]).astype(dt) if sel else np.zeros(0, dt))
        keep = {k: d[k] for k in d.files if not k.startswith("dec_") and k != "meta"}
        meta.update(n_decoy=len(sel), n_hard=len(matched), decoy_version=2, pool_size=len(pool),
                    pool_max_burial=float(w_pool.max()) if len(pool) else 0.0)
        np.savez_compressed(
            dst, **keep, sasa=m.area.astype(np.float32),
            dec_t=np.array([c["t"] for c in sel], dtype=np.float32).reshape(-1, 3),
            dec_R=np.array([c["R"] for c in sel], dtype=np.float32).reshape(-1, 3, 3),
            dec_off=offd, dec_i=cat("i", np.int16), dec_j=cat("j", np.int16), dec_psi=cat("psi", np.float16),
            dec_g=cat("g", np.float16), dec_match=np.array(match_of + [-1] * len(extra), dtype=np.int32),
            meta=json.dumps(meta))
        return "ok"
    except Exception as e:  # noqa: BLE001
        return f"error {type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--jobs", type=int, default=96)
    ap.add_argument("--n-anchor", type=int, default=3000)
    ap.add_argument("--n-refine", type=int, default=250)
    ap.add_argument("--k-match", type=int, default=30)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    Path(a.dst).mkdir(parents=True, exist_ok=True)
    files = sorted(Path(a.src).glob("*.npz"))
    if a.limit:
        files = files[: a.limit]
    jobs = [(str(f), str(Path(a.dst) / f.name), a.n_anchor, a.n_refine, a.k_match, 7000 + k) for k, f in enumerate(files)]
    n_ok = 0
    with Pool(a.jobs, maxtasksperchild=20) as pool:
        for k, st in enumerate(pool.imap_unordered(process, jobs, chunksize=1)):
            n_ok += st in ("ok", "cached")
            if st.startswith("error"):
                print(st, flush=True)
            if (k + 1) % 100 == 0:
                print(f"{k + 1}/{len(jobs)} done, {n_ok} ok", flush=True)
    print(f"finished: {n_ok}/{len(jobs)} ok")


if __name__ == "__main__":
    main()
