#!/usr/bin/env python3
"""Independent B2 check using a frozen mixture learned from an MC trajectory."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from virial_core import reduced_b2


def score(binary, folder, t, rot, *, basis=False, well_width=None):
    poses = [
        dict(position=x, orientation=q)
        for x, q in zip(
            t.tolist(), rot.as_quat(scalar_first=True).tolist(), strict=True
        )
    ]
    output = subprocess.check_output(
        [
            binary,
            folder / "shape.json",
            folder / ("raw.json" if basis else "endpoint.json"),
            "--score-poses",
            *(["--well-width", str(well_width)] if well_width else []),
            *(["--pair-basis"] if basis else []),
            "--samples",
            "0",
            "--seed",
            "0",
            "--triples",
            "0",
        ],
        input=json.dumps(poses).encode(),
    )
    data = json.loads(output)
    if well_width:
        return data["radius"], (
            *np.array(data["scores"]).T,
            np.array(data["well_counts"]),
        )
    if basis:
        return (
            data["radius"],
            np.array(data["scores"])[:, 0],
            np.asarray(data["pair_counts"]),
        )
    return data["radius"], np.array(data["scores"]).T


def discover(binary, folder):
    atoms = json.loads((folder / "shape.json").read_text())["atoms"]
    limit = 2 * max(np.linalg.norm(a["center"]) for a in atoms) + 4
    shifts, quats = [], []
    with (folder / "trajectory.jsonl").open() as frames:
        for line in frames:
            poses = json.loads(line)["poses"]
            x = np.array([p["position"] for p in poses])
            r = Rotation.from_quat([p["orientation"] for p in poses], scalar_first=True)
            edges = cKDTree(x).query_pairs(limit, output_type="ndarray")
            if not len(edges):
                continue
            i, j = np.vstack([edges, edges[:, ::-1]]).T
            shifts.extend(r[i].inv().apply(x[j] - x[i]))
            quats.extend((r[i].inv() * r[j]).as_quat())
    if not shifts:
        raise ValueError(f"no nearby molecules in {folder}")
    t, rot = np.array(shifts), Rotation.from_quat(quats)
    radius, (kind, e) = score(binary, folder, t, rot)
    ids = np.flatnonzero(kind == 1)
    if not len(ids):
        raise ValueError(f"no contacts in {folder}")
    shell = np.linalg.norm(t[ids], axis=1)
    anchors = ids[np.argsort(e[ids])[:32]]
    return (
        radius,
        max(0.0, shell.min() - 2),
        min(radius, shell.max() + 2),
        t[anchors],
        rot[anchors],
        e[anchors[0]],
    )


def directions(rng, n):
    d = rng.normal(size=(n, 3))
    return d / np.linalg.norm(d, axis=1)[:, None]


def mixture(rng, n, radius, lo, hi, centers, rotations, width=0.5, angle=np.deg2rad(5)):
    """Densities relative to d^3t times Haar probability, including overlapping caps."""
    branch = rng.random(n)
    shell, local = (branch >= 0.4) & (branch < 0.7), branch >= 0.7
    r3 = rng.uniform(0, radius**3, n)
    r3[shell] = rng.uniform(lo**3, hi**3, shell.sum())
    t = directions(rng, n) * np.cbrt(r3)[:, None]
    rot = Rotation.random(n, random_state=rng)
    m = local.sum()
    if m:
        ids = rng.integers(len(centers), size=m)
        t[local] = (
            centers[ids]
            + directions(rng, m) * (width * np.cbrt(rng.random(m)))[:, None]
        )
        # SO(3) radial CDF conditional on angle <= a: (theta-sin theta)/(a-sin a).
        target = rng.random(m) * (angle - np.sin(angle))
        left, right = np.zeros(m), np.full(m, angle)
        for _ in range(42):
            mid = (left + right) / 2
            less = mid - np.sin(mid) < target
            left, right = np.where(less, mid, left), np.where(less, right, mid)
        rot[local] = rotations[ids] * Rotation.from_rotvec(
            directions(rng, m) * mid[:, None]
        )
    r = np.linalg.norm(t, axis=1)
    volume = 4 * np.pi / 3
    q = 0.4 * (r <= radius) / (volume * radius**3)
    q += 0.3 * ((r >= lo) & (r <= hi)) / (volume * (hi**3 - lo**3))
    pairs = cKDTree(t).sparse_distance_matrix(
        cKDTree(centers), width, output_type="coo_matrix"
    )
    i, j = pairs.row, pairs.col
    if len(i):
        close = (rotations[j].inv() * rot[i]).magnitude() <= angle
        mass = (angle - np.sin(angle)) / np.pi
        q += (
            0.3
            * np.bincount(i[close], minlength=n)
            / (len(centers) * volume * width**3 * mass)
        )
    if not np.all(q > 0):
        raise ValueError("proposal outside mixture support")
    return t, rot, q


def training_bank(binary, folder, coefficients, seed, samples):
    """Search for anchors, then integrate with fresh draws from a frozen proposal."""
    from interface_mixture import basis

    rng = np.random.default_rng(seed)
    radius, _, _ = score(
        binary, folder, np.zeros((1, 3)), Rotation.identity(1), basis=True
    )
    n = 12000
    t = directions(rng, n) * (radius * np.cbrt(rng.random(n)))[:, None]
    rot = Rotation.random(n, random_state=rng)

    def objectives(t, rot):
        _, kind, counts = score(binary, folder, t, rot, basis=True)
        values = np.full((len(t), 3), -np.inf)
        if len(counts):
            values[kind == 1, 0] = counts.sum(1)
            values[kind == 1, 1:] = basis(counts) @ coefficients
        return values

    values = objectives(t, rot)
    shell = np.linalg.norm(t[np.isfinite(values[:, 0])], axis=1)
    if not len(shell):
        raise ValueError(f"no discovery contacts in {folder}")
    # Separate searches for close packing and attraction under each recipe.
    k = min(16, len(shell))
    goal = np.repeat(np.arange(3), k)
    ids = np.argsort(-values, axis=0)[:k].T.ravel()
    best = values[ids, goal]
    centers, rotations = t[ids], rot[ids]
    parent = np.repeat(np.arange(len(ids)), 8)
    for scale in np.geomspace(1.0, 0.08, 12):
        t = centers[parent] + rng.normal(size=(len(parent), 3)) * scale
        rot = rotations[parent] * Rotation.from_rotvec(
            rng.normal(size=t.shape) * np.deg2rad(3) * scale
        )
        scores = objectives(t, rot)[np.arange(len(parent)), goal[parent]]
        winners = scores.reshape(-1, 8).argmax(1) + 8 * np.arange(len(ids))
        better = scores[winners] > best
        if better.any():
            best[better] = scores[winners[better]]
            centers[better] = t[winners[better]]
            rotations[better] = rot[winners[better]]

    t, rot, q = mixture(
        rng,
        samples,
        radius,
        max(0, shell.min() - 2),
        min(radius, shell.max() + 2),
        centers,
        rotations,
        width=0.25,
        angle=np.deg2rad(1.0),
    )
    _, kind, counts = score(binary, folder, t, rot, basis=True)
    weights = 1 / q
    excluded = weights[kind == 0].sum()
    if not excluded or not len(counts):
        raise ValueError(f"empty importance stratum in {folder}")
    return counts.astype(np.int32), excluded, weights[kind == 1]


def estimate(binary, folder, proposal, seed, samples, well_scan=None):
    if well_scan:
        # The usual endpoint sphere has 4 A padding; the well needs 6 A.
        proposal = (proposal[0] + 2, *proposal[1:])
    t, rot, q = mixture(np.random.default_rng(seed), samples, *proposal[:-1])
    if well_scan:
        radius, (kind, e, counts) = score(binary, folder, t, rot, well_width=6)
        np.testing.assert_allclose(radius, proposal[0])
        return {
            str(eps): {
                name: well_moment(kind, energy - eps * counts, q)
                for name, energy in (("control", 0.0), ("combined", e))
            }
            for eps in well_scan
        }
    _, (kind, e) = score(binary, folder, t, rot)
    hard = (kind == 0) / q
    contact = (kind == 1) * np.expm1(-e) / q
    if not hard.sum() or not np.any(contact):
        raise ValueError("increase samples")
    return dict(
        b2=reduced_b2(contact.sum(), hard.sum()),
        hard_volume=hard.mean(),
        contact_integral=contact.mean(),
        minimum=e.min(),
        max_share=np.abs(contact).max() / np.abs(contact).sum(),
    )


def well_moment(kind, energy, q):
    hard = (kind == 0) / q
    # Stratum 2 is outside chemistry, but may be inside the square well.
    weighted = (kind != 0) * np.expm1(-energy) / q
    mass = np.abs(weighted)
    return dict(
        b2=reduced_b2(weighted.sum(), hard.sum()),
        max_share=mass.max() / mass.sum() if mass.any() else 0.0,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("binary", type=Path)
    ap.add_argument("runs", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--samples", type=int, default=30000)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--well-scan", nargs="+", type=float)
    args = ap.parse_args()
    paths = sorted(
        args.runs.glob(
            "*-to-*/released/endpoint.json"
            if args.well_scan
            else "*-to-*/*/endpoint.json"
        )
    )
    if not paths or args.samples < 1 or args.blocks < 2 or args.out.exists():
        ap.error("need runs, positive samples, at least two blocks and a fresh file")
    results = {}
    for path in paths:
        folder = path.parent
        proposal = discover(args.binary, folder)
        blocks = [
            estimate(
                args.binary, folder, proposal, 61000 + i, args.samples, args.well_scan
            )
            for i in range(args.blocks)
        ]
        name = str(folder.relative_to(args.runs))
        results[name] = dict(mc_minimum=proposal[-1], blocks=blocks)
        print(
            name,
            "MC minimum",
            proposal[-1],
            "B2*",
            [round(b["b2"], 3) for b in blocks] if not args.well_scan else blocks,
            flush=True,
        )
    args.out.write_text(
        json.dumps(
            dict(samples=args.samples, results=results), indent=2, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
