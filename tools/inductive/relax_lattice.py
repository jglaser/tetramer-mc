"""Local rigid-body crystal relaxation in the invariant strain subspace."""

from itertools import combinations, product

import gemmi
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def images(group, orth, center, xyz):
    """All possible 4 A neighbors, one per inverse pair, including cell shifts."""
    frac = np.linalg.inv(orth)
    radius = 2 * np.linalg.norm(xyz - center, axis=1).max() + 4
    span = radius * np.linalg.norm(frac, axis=1)
    for op in group.operations():
        rot = orth @ (np.array(op.rot) / op.DEN) @ frac
        offset = np.array(op.tran) / op.DEN
        mid = frac @ (center - rot @ center) - offset
        ranges = [
            range(int(np.ceil(x - s)), int(np.floor(x + s)) + 1)
            for x, s in zip(mid, span, strict=True)
        ]
        for shift in product(*ranges):
            if np.linalg.norm(orth @ (shift - mid)) > radius:
                continue
            g = op.translated([op.DEN * x for x in shift])
            if g == gemmi.Op() or g.triplet() > g.inverse().triplet():
                continue
            yield g, rot, orth @ (shift - mid)


def strains(group, orth):
    """Project symmetric strains onto those commuting with every point rotation."""
    basis = np.eye(9).reshape(9, 3, 3)
    basis = (basis + basis.transpose(0, 2, 1)) / 2
    rotations = [
        orth @ (np.array(op.rot) / op.DEN) @ np.linalg.inv(orth)
        for op in group.operations().sym_ops
    ]
    if not np.allclose([r.T @ r for r in rotations], np.eye(3), atol=1e-7):
        raise ValueError("cell inconsistent with space group")
    projected = np.mean([r @ basis @ r.T for r in rotations], axis=0)
    _, s, v = np.linalg.svd(projected.reshape(9, 9))
    return v[s > 0.5].reshape(-1, 3, 3)


def neighbors(group, orth, center, points, radii):
    tree = cKDTree(points)
    for g, rot, arm in images(group, orth, center, points + center):
        pairs = tree.sparse_distance_matrix(
            cKDTree(points @ rot.T + arm), 4.0, output_type="coo_matrix"
        )
        if pairs.nnz:
            gap = pairs.data - radii[pairs.row] - radii[pairs.col]
            yield g, pairs, gap


def relax(group, orth, xyz, radii, connected, restarts=0):
    """Find a nearby clash-free packing retaining a connected set of original edges."""
    center = xyz.mean(0)
    points = xyz - center
    rms = np.sqrt(np.mean(np.sum(points**2, axis=1)))
    basis = strains(group, orth)
    identity = np.eye(3)
    start = np.zeros(6 + len(basis))
    limits = np.array([3.0, np.deg2rad(12) * rms, 0.25 * 2 * rms])
    frac = np.linalg.inv(orth)

    def transform(x):
        stretch = identity + np.einsum("i,ijk->jk", x[6:] / (2 * rms), basis)
        rotation = Rotation.from_rotvec(x[3:6] / rms).as_matrix()
        return stretch, rotation

    def geometry(x):
        stretch, rotation = transform(x)
        return stretch @ orth, stretch @ center + x[:3], points @ rotation.T

    def bounds(x):
        return limits**2 - np.array([v @ v for v in (x[:3], x[3:6], x[6:])])

    active = set()
    original = {}
    for g, pairs, gap in neighbors(group, orth, center, points, radii):
        original[g] = list(zip(pairs.row, pairs.col, strict=True))
        active.update(
            (g, i, j) for (i, j), d in zip(original[g], gap, strict=True) if d < 0.15
        )

    def solve(required, x):
        # Constraint generation: re-enumerate the entire periodic neighborhood
        # after every solve, including operations absent in the starting graph.
        for _ in range(20):
            rows = sorted(active, key=lambda t: (t[0].triplet(), t[1], t[2]))
            cuts = [len(rows)]
            for g in required:
                rows.extend((g, i, j) for i, j in original[g])
                cuts.append(len(rows))
            if not rows:
                return x
            ops, i, j = zip(*rows)
            rotations = np.array([orth @ (np.array(g.rot) / g.DEN) @ frac for g in ops])
            arms = (
                rotations @ center
                - center
                + np.array([g.tran for g in ops]) @ orth.T / gemmi.Op.DEN
            )
            a, b = points[list(i)], points[list(j)]
            hard = (radii[list(i)] + radii[list(j)] + 1e-4) ** 2

            def constraints(v):
                stretch, rot = transform(v)
                delta = (
                    np.einsum("ijk,ik->ij", rotations, b @ rot.T + v[:3])
                    + arms @ stretch.T
                    - a @ rot.T
                    - v[:3]
                )
                d2 = np.einsum("ij,ij->i", delta, delta)
                # At least one original atom pair per required operator must remain.
                contact = [
                    3.99**2 - d2[left:right].min()
                    for left, right in zip(cuts, cuts[1:])
                ]
                return np.concatenate([bounds(v), (d2 - hard)[: cuts[0]], contact])

            fit = minimize(
                lambda v: v @ v,
                x,
                jac=lambda v: 2 * v,
                method="SLSQP",
                constraints={"type": "ineq", "fun": constraints},
                options={"maxiter": 100, "ftol": 1e-8},
            )
            x = fit.x
            if not np.isfinite(x).all() or constraints(x).min() < -1e-6:
                return None
            clashes = set()
            for g, pairs, gap in neighbors(group, *geometry(x), radii):
                clashes.update(
                    (g, i, j)
                    for i, j, d in zip(pairs.row, pairs.col, gap, strict=True)
                    if d < 0
                )
            if not clashes:
                return x
            active.update(clashes)
        return None

    def retained(x):
        return [g for g, _, _ in neighbors(group, *geometry(x), radii) if g in original]

    if not connected(original):
        return None
    rng = np.random.default_rng(42)
    minimal = []
    best = None
    for attempt in range(restarts + 1):
        if attempt:
            start[:3] = rng.normal(size=3) * 0.75
            start[3:6] = rng.normal(size=3) * np.deg2rad(4) * rms
        clear = solve((), start)
        if clear is not None and connected(retained(clear)):
            best = clear
            break
        if not minimal:
            for size in range(1, len(original) + 1):
                for subset in combinations(original, size):
                    if any(set(s).issubset(subset) for s in minimal) or not connected(
                        subset
                    ):
                        continue
                    minimal.append(subset)
        for subset in minimal:
            candidate = solve(subset, clear if clear is not None else start)
            if candidate is not None and (
                best is None or candidate @ candidate < best @ best
            ):
                best = candidate
        if best is not None:
            break
    if best is None:
        return None
    cell, com, body = geometry(best)
    gaps = [gap.min() for _, _, gap in neighbors(group, cell, com, body, radii)]
    if not gaps or min(gaps) < 0 or not connected(retained(best)):
        raise ValueError("invalid relaxation")
    stretch, rotation = transform(best)
    info = dict(
        attempt=attempt,
        cell=cell.tolist(),
        center=com.tolist(),
        rotation=rotation.tolist(),
        shift_A=float(np.linalg.norm(best[:3])),
        angle_deg=float(np.rad2deg(np.linalg.norm(best[3:6]) / rms)),
        volume_ratio=np.linalg.det(stretch),
        min_gap_A=min(gaps),
        retained=[g.triplet() for g in retained(best)],
    )
    return body + com, cell, info
