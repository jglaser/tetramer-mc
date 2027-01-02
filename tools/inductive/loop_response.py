"""Isolated loop free energies for a local, annealed internal phase per protein."""

import argparse
import json
import subprocess
from itertools import combinations, product
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from field_assembly import PACKS, geometry
from fragment_attachment import lattice_sites
from quenched import load
from seeded_mc import arrays


def gain(variance, width=0.5, length=4):
    """Mean log wrapped-normal closure weight over quenched Gaussian offsets."""
    t = length * width**2 / 2
    k = np.arange(1, int(np.ceil(40 / t)) + 1)
    # Jacobi triple product: Fourier series of log(theta_3), not log of its mean.
    constant = np.log1p(-np.exp(-2 * t * k)).sum()
    coef = (-1.0) ** (k + 1) / (k * np.sinh(k * t))
    return constant + np.exp(-0.5 * np.asarray(variance)[..., None] * k**2) @ coef


def squares(edges):
    """Chordless four-cycles, once each, starting at the smallest index."""
    adj = {}
    for i, j in edges:
        adj.setdefault(i, set()).add(j)
        adj.setdefault(j, set()).add(i)
    for i, row in adj.items():
        for j, last in combinations(sorted(v for v in row if v > i), 2):
            if last not in adj[j]:
                for k in (adj[j] & adj[last]) - row:
                    if k > i:
                        yield i, j, k, last


def directed(tree, x, r):
    """Unit signed incidence: incoming minus outgoing atom counts."""
    pairs = tree.sparse_distance_matrix(
        cKDTree(tree.data @ r.T + x), 4.0, output_type="coo_matrix"
    )
    n = tree.n
    h = np.bincount(pairs.col, minlength=n) - np.bincount(pairs.row, minlength=n)
    if not h.any():
        raise ValueError(f"zero directed incidence at displacement {x}")
    return h / np.linalg.norm(h)


def measure(tree, poses, edges, box=None):
    x, r = arrays(poses)
    cache = {}
    result = []
    for loop in squares(edges):
        path = list(zip(loop, loop[1:] + loop[:1], strict=True))
        dx = np.array([x[j] - x[i] for i, j in path])
        if box is not None:
            dx -= np.rint(np.linalg.solve(box, dx.T)).T @ box.T
            if np.linalg.norm(dx.sum(axis=0)) > 1e-6:
                continue
        fields = []
        for (i, j), d in zip(path, dx, strict=True):
            if (i, j) not in cache:
                h = directed(tree, r[i].T @ d, r[i].T @ r[j])
                cache[i, j], cache[j, i] = h, -h
            fields.append(cache[i, j])
        gram = np.array(fields) @ np.array(fields).T
        result.append(gram)
    return result


def summarize(grams):
    if not grams:
        return dict(loops=0)
    g = np.stack(grams)
    signs = np.array([(1, *s) for s in product((-1, 1), repeat=3)])
    v = np.einsum("si,nij,sj->ns", signs, g, signs).clip(min=0)
    a = gain(v)
    return dict(
        loops=len(g),
        variance=float(v[:, -1].mean()),
        opposite=float(-(g[:, 0, 2] + g[:, 1, 3]).mean() / 2),
        gain=float(a[:, -1].mean()),
        randomized=float(a.mean()),
    )


def endpoint(path):
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 131072))
        return json.loads(stream.readlines()[-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mc", type=Path)
    ap.add_argument("probe", type=Path)
    args = ap.parse_args()
    root = args.mc / "field-crossing-1/6IZY"
    tree = cKDTree([a["center"] for a in load(root / "shape.json")["atoms"]])
    sites = np.array(lattice_sites()[:64])
    edges = list(cKDTree(sites).query_pairs(1.01))
    for model in PACKS:
        ideal = geometry(root, model)[0][:64]
        print(model, "ideal", summarize(measure(tree, ideal, edges)))
        groups = {"seed": [], "aggregate": []}
        seed = args.mc / "terrace-6-8um-12k-72" / model / "72"
        for path in sorted(seed.glob("*/*/trajectory.jsonl")):
            frame = endpoint(path)
            raw = subprocess.check_output(
                [args.probe, "contacts", root / "shape.json", "/dev/stdin"],
                input=json.dumps(frame).encode(),
            )
            groups["seed"].append(
                measure(tree, frame["poses"], json.loads(raw)["edges"])
            )
        suffix = "" if model == "B1" else f"-{model}"
        agg = args.mc / f"repeat-content{suffix}-1/6IZY"
        for path in sorted(agg.glob("frames-*.jsonl")):
            f = endpoint(path)
            box = np.array(f["matrix"])
            reach = 2 * np.linalg.norm(tree.data, axis=1).max() + 4
            if 2 * reach * np.linalg.norm(np.linalg.inv(box), axis=1).max() >= 1:
                raise ValueError("contact may have multiple periodic images")
            groups["aggregate"].append(measure(tree, f["poses"], f["edges"], box))
        for label, samples in groups.items():
            print(model, label, [len(s) for s in samples], summarize(sum(samples, [])))


if __name__ == "__main__":
    main()
