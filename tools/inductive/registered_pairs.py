"""Fraction of 6IZY dilute contact weight in selected directed lattice basins."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from field_assembly import PACKS, geometry
from importance_b2 import directions
from packing_scaling import bank, incidence
from quenched import load


def sample(rng, centers, count):
    # Uniform Haar rotations conditioned on angle < 25 degrees. The radial
    # density in the unit-quaternion vector part is proportional to 1/w.
    half = np.deg2rad(25) / 2
    n = len(centers) * count
    x = np.repeat(centers, count, axis=0)
    x += directions(rng, n) * (4 * np.cbrt(rng.random(n)))[:, None]
    radii = np.empty(n)
    left = np.arange(n)
    while left.size:
        u = np.sin(half) * np.cbrt(rng.random(left.size))
        ok = rng.random(left.size) * np.sqrt(1 - u**2) <= np.cos(half)
        radii[left[ok]] = u[ok]
        left = left[~ok]
    rot = Rotation.from_rotvec(directions(rng, n) * (2 * np.arcsin(radii))[:, None])
    return x, rot


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mc", type=Path)
    ap.add_argument("binary", type=Path)
    ap.add_argument("--count", type=int, default=5000)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    root = args.mc / "field-crossing-1/6IZY"
    base = args.mc / "replica-entropy-1/6IZY/zero"
    hold = args.mc / "solubility-holdout-1"
    cfg = load(hold / "settings.json")
    shape = load(base / "shape.json")
    radius = (
        2 * max(np.linalg.norm(a["center"]) + a["radius"] for a in shape["atoms"]) + 4
    )
    theta = np.deg2rad(25)
    mass = (4 / radius) ** 3 * (theta - np.sin(theta)) / np.pi
    data, h = bank(hold, "6IZY", "dilute")
    models = [load(root / f"{m}.json") for m in PACKS]
    fields = np.stack(
        [m.get("interface_field") or np.zeros(h.shape[1]) for m in models], axis=1
    )
    # Constant offsets cancel within each model's conditional fraction.
    weights = np.exp(h @ fields - data["energy"][:, None])
    total = cfg["poses"] * cfg["dilute_chunks"]
    normalizer = weights.sum(axis=0) / total
    print("columns", list(PACKS), "expected raw hits per packing", total * 6 * mass)
    for name in PACKS:
        centers = geometry(root, name)[1][0]
        if np.max(np.linalg.norm(centers, axis=1)) + 4 > radius:
            raise ValueError("registration ball not contained in dilute bank")

        def block(seed):
            x, rot = sample(np.random.default_rng(719000 + seed), centers, args.count)
            kind, energy, atoms = incidence(args.binary, base, x, rot)
            w = np.zeros((len(x), len(models)))
            w[kind == 1] = np.exp(atoms @ fields - energy[kind == 1, None])
            return w.reshape(6, args.count, -1).mean(axis=1) * mass / normalizer

        with ThreadPoolExecutor(args.jobs) as pool:
            fractions = np.array(list(pool.map(block, range(args.blocks))))
        sums = fractions.sum(axis=1)
        print(
            name,
            "fraction",
            sums.mean(axis=0),
            "numerator SE",
            sums.std(axis=0, ddof=1) / np.sqrt(args.blocks),
        )
        print("axis pairs", fractions.mean(axis=0).reshape(2, 3, 3).sum(axis=0))


if __name__ == "__main__":
    main()
