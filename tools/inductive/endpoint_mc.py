#!/usr/bin/env python3
"""Seedless cross-form endpoint pilot; no lattice poses or native contacts as input."""

import argparse
import json
import subprocess
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from condition_contacts import POS, NEG
from paired_rank import recipe
from virial_core import interface_weight, mayer_energy


def export_model(fit, fold, condition, scale):
    model = next(m for m in fit["models"]["endpoints"] if m["fold"] == fold)
    values = np.array(model["energy"]) @ recipe(condition) * scale
    weights = {}
    for (shell, a, b), value in zip(fit["keys"], values, strict=True):
        if a == b:
            weights.setdefault(a, [None, None])[shell] = float(value / 2)
    for (shell, a, b), value in zip(fit["keys"], values, strict=True):
        if not np.isclose(
            weights[a][shell] + weights[b][shell], value, atol=1e-12, rtol=0
        ):
            raise ValueError("non-additive pair table")
    return dict(endpoint_weights=weights, flags=[], weights=[0.0] * 7)


def load_monomer(path):
    with np.load(path, allow_pickle=False) as d:
        xyz = d["X"].astype(float)
        xyz -= xyz.mean(0)
        names = list(
            zip(d["resname"].tolist(), d["resnum"].tolist(), d["atomname"].tolist())
        )
        atoms = [
            dict(center=x.tolist(), radius=float(r))
            for x, r in zip(xyz, d["R"], strict=True)
        ]
    return dict(atoms=atoms, atom_names=names)


def atom_type(res, atom):
    if (res, atom) in POS:
        return "+"
    if (res, atom) in NEG:
        return "-"
    if atom == "SE":
        return "Se"
    return "C" if atom.startswith("S") else atom[0]


def order(positions, rot, edges):
    """Largest component and multiplicity of the most repeated relative pose."""
    if not edges:
        return 1, 0
    i, j = np.array(sorted(edges)).T
    graph = csr_matrix((np.ones(len(i)), (i, j)), shape=(len(rot), len(rot)))
    _, labels = connected_components(graph, directed=False)
    # Include inverse transforms but count each physical edge at most once.
    a, b = np.r_[i, j], np.r_[j, i]
    inv = rot[a].inv()
    t = inv.apply(positions[b] - positions[a])
    q = (inv * rot[b]).as_quat()
    similar = np.linalg.norm(t[:, None] - t[None, :], axis=2) <= 2.0
    similar &= np.abs(q @ q.T) >= np.cos(np.deg2rad(10.0) / 2)
    matches = similar[:, : len(i)] | similar[:, len(i) :]
    return int(np.bincount(labels).max()), int(matches.sum(1).max())


def surface(shape):
    x = np.array([a["center"] for a in shape["atoms"]])
    radii = np.array([a["radius"] for a in shape["atoms"]])
    density = np.exp(-cdist(x, x, "sqeuclidean") / 3.5**2) * radii**3
    g = x * density.sum(1)[:, None] - density @ x
    length = np.linalg.norm(g, axis=1)
    g[length <= 1e-12] = x[length <= 1e-12]
    length = np.linalg.norm(g, axis=1)
    g[length <= 1e-12] = [1, 0, 0]
    roles = {"+": 1, "-": -1, "C": 2}
    role = np.array([roles.get(atom_type(r, a), 0) for r, _, a in shape["atom_names"]])
    return g / np.linalg.norm(g, axis=1)[:, None], role


def interface(x, y, nx, ny, roles, d):
    i, j = d.row, d.col
    code = roles[i] * roles[j]
    match = np.mean(np.isin(code, [-1, 4]).astype(float) - (code == 1))
    a, b = nx[i].mean(0), ny[j].mean(0)
    return (x[i].mean(0), a, b, match), (y[j].mean(0), b, a, match)


def junction(a, b):
    x, n, p, h = a
    y, m, q, k = b
    d = y - x
    near = np.exp(-(d @ d) / 128)
    return np.array(
        [
            n @ m,
            p @ q,
            (n @ q + m @ p) / 2,
            (1 - n @ n) * (1 - m @ m),
            near,
            (n - m) @ d / (2 * np.sqrt(1 + d @ d)),
            near * ((n + p) @ (m + q)),
            h * k * (p @ q),
        ]
    )


def snapshot(poses, xyz, weights, model=None, geometry=None):
    model = model or {}
    cap = model.get("endpoint_cap", 0.0) or np.inf
    wedge = model.get("endpoint_wedge", [])
    positions = np.array([p["position"] for p in poses])
    rot = Rotation.from_quat([p["orientation"] for p in poses], scalar_first=True)
    trees = [cKDTree(r.apply(xyz) + p) for r, p in zip(rot, positions)]
    if geometry is not None:
        normals, roles = geometry
        world = [r.apply(normals) for r in rot]
        patches = [[] for _ in poses]
    edges = set()
    energy = 0.0
    for i, j in sorted(
        cKDTree(positions).query_pairs(2 * np.linalg.norm(xyz, axis=1).max() + 4)
    ):
        d = trees[i].sparse_distance_matrix(trees[j], 4.0, output_type="coo_matrix")
        if d.nnz:
            edges.add((i, j))
            if geometry is not None:
                a, b = interface(
                    trees[i].data, trees[j].data, world[i], world[j], roles, d
                )
                patches[i].append(a)
                patches[j].append(b)
            shell = (d.data > 3.5).astype(int)
            if model.get("interface_weights"):
                from interface_mixture import histogram

                counts = histogram(
                    d.row,
                    d.col,
                    weights[d.row],
                    weights[d.col],
                    shell,
                    len(model["endpoint_weights"]),
                )
                table = model["interface_weights"][min(5, int(d.nnz).bit_length() - 1)]
                raw = -np.log(interface_weight(counts @ table, d.nnz))
            else:
                raw = float((weights[d.row, shell] + weights[d.col, shell]).sum())
            if model.get("endpoint_mayer") and not model.get("interface_weights"):
                raw = mayer_energy(raw)
            energy += float(np.clip(raw + model.get("endpoint_offset", 0.0), -cap, cap))
    if wedge:
        for i, p in enumerate(positions):
            nb = sorted(a + b - i for a, b in edges if i in (a, b))
            if len(nb) < 2:
                continue
            u = positions[nb] - p
            u /= np.linalg.norm(u, axis=1)[:, None]
            cos = (u @ u.T)[np.triu_indices(len(nb), 1)]
            if model.get("endpoint_mayer_wedge"):
                bins = np.clip(
                    ((cos + 1) * len(wedge) / 2).astype(int), 0, len(wedge) - 1
                )
                factors = np.array(wedge)[bins]
                if geometry is not None:
                    factors += (
                        np.array(
                            [junction(a, b) for a, b in combinations(patches[i], 2)]
                        )
                        @ model["endpoint_orientation"]
                    )
                energy += mayer_energy(factors).sum()
                continue
            energy += float(
                np.histogram(cos.clip(-1, 1), len(wedge), (-1, 1))[0] @ wedge
            )
    if geometry is not None and not model.get("endpoint_mayer_wedge"):
        for neighbors in patches:
            for a, b in combinations(neighbors, 2):
                energy += junction(a, b) @ model["endpoint_orientation"]
    return energy, edges, order(positions, rot, edges)


def command(args, out, model, *, seed_count=0):
    monomer = out / "shape.json"
    cmd = [
        str(args.binary),
        "run",
        "--shape",
        str(monomer),
        "--seed-count",
        str(seed_count),
        "--free-bodies",
        str(args.bodies),
        "--concentration-um",
        str(args.concentration),
        "--no-solvation",
        "--sweeps",
        str(args.sweeps),
        "--sample-every",
        str(args.sample_every),
        "--seed",
        str(args.seed),
        "--out",
        str(out),
    ]
    if model:
        path = out / "endpoint.json"
        cmd.extend(["--chemistry-model", str(path)])
    return cmd


def run(args, shape, model, out):
    out.mkdir(parents=True, exist_ok=False)
    (out / "shape.json").write_text(json.dumps(shape))
    if model:
        (out / "endpoint.json").write_text(json.dumps(model))
    subprocess.run(command(args, out, model), check=True)
    return analyze(out)


def analyze(out):
    shape = json.loads((out / "shape.json").read_text())
    xyz = np.array([a["center"] for a in shape["atoms"]])
    weights = np.zeros((len(xyz), 2))
    model = None
    if (out / "endpoint.json").exists():
        model = json.loads((out / "endpoint.json").read_text())
        weights = np.array(
            [
                model["endpoint_weights"][atom_type(r, a)]
                for r, _, a in shape["atom_names"]
            ]
        )
        if model.get("interface_weights"):
            types = sorted(model["endpoint_weights"])
            weights = np.array(
                [types.index(atom_type(r, a)) for r, _, a in shape["atom_names"]]
            )
    check = json.loads((out / "final_check.json").read_text())
    np.testing.assert_allclose(
        check["chemistry_cached"], check["chemistry_recomputed"], atol=1e-8
    )
    frames = []
    geometry = surface(shape) if model and model.get("endpoint_orientation") else None
    prev = set()
    with (
        (out / "trajectory.jsonl").open() as traj,
        (out / "progress.jsonl").open() as log,
    ):
        for t, p in zip(traj, log, strict=True):
            frame, stats = json.loads(t), json.loads(p)
            assert frame["sweep"] == stats["sweep"]
            energy, edges, (largest, motif) = snapshot(
                frame["poses"], xyz, weights, model, geometry
            )
            np.testing.assert_allclose(energy, stats["chemistry"], atol=1e-8)
            frames.append(
                dict(
                    sweep=frame["sweep"],
                    energy=energy,
                    contacts=len(edges),
                    retained=len(edges & prev),
                    largest=largest,
                    motif=motif,
                )
            )
            prev = edges
    (out / "contacts.json").write_text(json.dumps(frames))
    return dict(
        mean_contacts=np.mean([f["contacts"] for f in frames[1:]]),
        max_contacts=max(f["contacts"] for f in frames),
        max_retained=max(f["retained"] for f in frames),
        max_cluster=max(f["largest"] for f in frames),
        max_motif=max(f["motif"] for f in frames),
        min_energy=min(f["energy"] for f in frames),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("binary", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--targets", nargs="+", required=True, help="polymerID:saltID")
    ap.add_argument("--scale", type=float, default=1.0, help="kT per ranking unit")
    ap.add_argument("--bodies", type=int, default=32)
    ap.add_argument("--concentration", type=float, default=2800.0)
    ap.add_argument("--sweeps", type=int, default=10000)
    ap.add_argument("--sample-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    if (
        args.sample_every <= 0
        or args.sweeps < args.sample_every
        or args.sweeps % args.sample_every
    ):
        ap.error("sweeps must be a positive multiple of sample-every")
    fit = json.loads((args.root / "condcontacts/pair_energy.json").read_text())
    table = {
        r["id"]: r for r in json.loads((args.root / "pdbforms/table.json").read_text())
    }
    results = {}
    for target in args.targets:
        a, b = target.split(":")
        row = next(r for r in fit["rows"] if (r["polymer"], r["salt"]) == (a, b))
        for src, dst in [(a, b), (b, a)]:
            shape = load_monomer(args.root / "data/poly/npz" / f"{src}.npz")
            assert table[src]["c30"] == table[dst]["c30"] == row["c30"]
            assert table[src]["protein"] == table[dst]["protein"]
            assert table[src]["form"] != table[dst]["form"]
            model = export_model(fit, row["fold"], table[dst], args.scale)
            for label, chem in [("hard", None), ("endpoint", model)]:
                name = f"{src}-to-{dst}-{label}"
                results[name] = run(args, shape, chem, args.out / name)
                print(name, results[name], flush=True)
    (args.out / "summary.json").write_text(
        json.dumps(dict(scale=args.scale, runs=results), indent=2)
    )


if __name__ == "__main__":
    main()
