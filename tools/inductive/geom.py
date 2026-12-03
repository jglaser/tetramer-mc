"""Geometry and scoring primitives shared by the leak-free crystal-contact benchmark.

Everything here mirrors the runtime definitions in `src/morph_mc.rs` so that a score
computed in Python is the score the sampler sees:

* pair list   : atoms i in A, j in B with surface gap g = d - (r_i + r_j) < 2.8 A,
                u = (2.8 - g) / 2.8 clamped to [0, 1], weight psi = B12(u) = min(4u/3, 1)
                (`pair_energy_with_radii_and_grid`).
* S_cos (raw) : `ChemistryModel::eval_cos_score_with_pose` before the Hill/rotation gates.

Pose convention (as in `polymorph-contact-library.json`): partner atoms expressed in the
frame of the reference monomer are  x_B = R_rel @ x + t.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

SHELL = 2.8
C0 = 0.25
REPO = Path(__file__).resolve().parents[2]


def load_shape(path):
    sh = json.loads(Path(path).read_text())
    X = np.array([a["center"] for a in sh["atoms"]], dtype=np.float64)
    R = np.array([a["radius"] for a in sh["atoms"]], dtype=np.float64)
    names = [tuple(n) for n in sh.get("atom_names", [])]
    return X, R, names


def shape_path(tag):
    if tag == "tetragonal-1LYZ":
        return REPO / "examples" / "monomer-shape.json"
    return REPO / "examples" / "polymorphs" / f"monomer-shape-{tag}.json"


def hat_b12(u):
    return np.minimum(4.0 * u / 3.0, 1.0)


def pose_pairs(X, R, tree, t, Rm, shell=SHELL):
    """Return (i, j, psi, gap) for all atom pairs of A (identity) and B = Rm @ X + t in the shell."""
    XB = X @ np.asarray(Rm).T + np.asarray(t)
    rmax = float(R.max())
    treeB = cKDTree(XB)
    sm = tree.sparse_distance_matrix(treeB, 2.0 * rmax + shell, output_type="coo_matrix")
    i, j, d = sm.row, sm.col, sm.data
    g = d - (R[i] + R[j])
    keep = g < shell
    i, j, g = i[keep], j[keep], g[keep]
    u = np.clip((shell - g) / shell, 0.0, 1.0)
    return i.astype(np.int32), j.astype(np.int32), hat_b12(u).astype(np.float32), g.astype(np.float32)


def min_gap(X, R, tree, t, Rm):
    XB = X @ np.asarray(Rm).T + np.asarray(t)
    rmax = float(R.max())
    best = np.inf
    d, idx = tree.query(XB, k=8, distance_upper_bound=2.0 * rmax + 6.0)
    ok = np.isfinite(d)
    if ok.any():
        jj = np.repeat(np.arange(len(XB))[:, None], d.shape[1], axis=1)
        gaps = d[ok] - (R[idx[ok]] + R[jj[ok]])
        best = float(gaps.min())
    return best


def s_cos_raw(i, j, psi, U, V, A, n):
    """Raw cosine complementarity score S_cos(A, B) for one pose (numpy, mirrors Rust)."""
    ai, aj = A[i], A[j]
    m = (psi > 0) & (ai > 1e-8) & (aj > 1e-8)
    if not m.any():
        return 0.0
    i, j, psi, ai, aj = i[m], j[m], psi[m], ai[m], aj[m]
    s = 0.5 * (np.einsum("pk,pk->p", U[i], V[j]) + np.einsum("pk,pk->p", U[j], V[i]))
    wj, wi = psi * aj, psi * ai
    num_a = np.bincount(i, weights=wj * s, minlength=n)
    den_a = np.bincount(i, weights=wj, minlength=n)
    num_b = np.bincount(j, weights=wi * s, minlength=n)
    den_b = np.bincount(j, weights=wi, minlength=n)
    sa = np.sum(np.where(den_a > 0, A * num_a / (den_a + C0), 0.0))
    sb = np.sum(np.where(den_b > 0, A * num_b / (den_b + C0), 0.0))
    return 0.5 * float(sa + sb)


def random_rotations(rng, n):
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        axis=1,
    )


def touching_pose(X, R, tree, Rm, direction, target_gap=0.3, tol=0.05):
    """Slide B = Rm @ X in along `direction` until the minimum surface gap equals target_gap."""
    Xr = X @ Rm.T
    com = X.mean(axis=0)
    comr = Xr.mean(axis=0)
    ext = float(np.linalg.norm(X - com, axis=1).max())
    lo, hi = 0.0, 2.0 * ext + 2.0 * float(R.max()) + 8.0

    def gap_at(s):
        t = com + direction * s - comr
        return min_gap(X, R, tree, t, Rm), t

    g_hi, t_hi = gap_at(hi)
    if g_hi < target_gap:
        return None
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        g, _ = gap_at(mid)
        if g > target_gap:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            break
    g, t = gap_at(hi)
    return t, g


def rot_angle_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def pose_inverse(t, Rm):
    Ri = np.asarray(Rm).T
    return -Ri @ np.asarray(t), Ri


def near_native(t, Rm, natives, dt=6.0, dang=35.0):
    """True if pose (or its inverse) is within (dt, dang) of any native contact pose."""
    ti, Ri = pose_inverse(t, Rm)
    for tn, Rn in natives:
        for tt, RR in ((t, Rm), (ti, Ri)):
            if np.linalg.norm(np.asarray(tt) - tn) < dt and rot_angle_deg(np.asarray(RR), Rn) < dang:
                return True
    return False


def sample_decoys(X, R, natives, n_keep, n_try, rng, target_gap=0.3):
    """Random surface-touching rigid poses, excluding the neighbourhood of native contacts.

    Returns a list of (t, Rm, n_pairs_weight). The caller picks hard (high-burial) decoys.
    """
    tree = cKDTree(X)
    out = []
    rots = random_rotations(rng, n_try)
    dirs = rng.normal(size=(n_try, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    for k in range(n_try):
        res = touching_pose(X, R, tree, rots[k], dirs[k], target_gap=target_gap)
        if res is None:
            continue
        t, _ = res
        if near_native(t, rots[k], natives):
            continue
        i, j, psi, g = pose_pairs(X, R, tree, t, rots[k])
        out.append((t, rots[k], float(psi.sum()), i, j, psi, g))
    out.sort(key=lambda r: -r[2])
    return out[:n_keep] if n_keep else out
