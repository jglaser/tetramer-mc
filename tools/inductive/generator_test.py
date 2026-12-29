#!/usr/bin/env python3
"""Retrospective connectivity of scored crystal interfaces, not a simulation bias."""

import argparse
import json
from functools import cache
from itertools import combinations
from math import gcd
from pathlib import Path

import gemmi
import numpy as np
from scipy.spatial import cKDTree

import interface_mixture as mixture
from endpoint_mc import atom_type
from harvest_pdb import extract_monomer
from paired_rank import recipe
from relax_lattice import images, relax
from thermo_data import TARGETS, assembly_counts, split


def cross(a, b):
    x, y, z = a
    u, v, w = b
    return y * w - z * v, z * u - x * w, x * v - y * u


def lattice(vectors):
    """Rank and index in Z^3 from integer minors; infinite index below rank 3."""
    rows = list({v for v in vectors if any(v)})
    rank = int(bool(rows))
    index = 0
    for i, j in combinations(range(len(rows)), 2):
        normal = cross(rows[i], rows[j])
        if any(normal):
            rank = 2
            x, y, z = normal
            for a, b, c in rows[j + 1 :]:
                index = gcd(index, x * a + y * b + z * c)
                if index == 1:
                    return 3, 1
    return (3, index) if index else (rank, None)


def connectivity(generators, order):
    """Traverse conventional-cell images, keeping unwrapped lifts for cycle shifts."""
    identity = gemmi.Op()
    lifts = {identity: identity}
    queue = [identity]
    shifts = set()
    for current in queue:
        for edge in generators:
            candidate = current.combine(edge)
            # Gemmi multiplication wraps; combine above deliberately does not.
            key = candidate * identity
            if key not in lifts:
                lifts[key] = candidate
                queue.append(candidate)
            else:
                shifts.add(
                    tuple(
                        (x - y) // edge.DEN
                        for x, y in zip(candidate.tran, lifts[key].tran, strict=True)
                    )
                )
    rank, index = lattice(shifts)
    return rank, len(lifts) == order and index == 1


def aligned_shape(root, source, target):
    """Place the MC source monomer in the target cell by matched C-alpha atoms."""
    from crossform import atom_map, kabsch

    npz = root / "data/poly/npz"
    with np.load(npz / f"{source}.npz") as a, np.load(npz / f"{target}.npz") as b:
        i, j = atom_map(a, b)
        ca = a["atomname"][i] == "CA"
        if ca.sum() < 3:
            raise ValueError("insufficient matched C-alpha atoms")
        xyz = a["X"].astype(float)
        rot, shift = kabsch(b["X"][j[ca]].astype(float), xyz[i[ca]])
        names = list(zip(a["resname"], a["resnum"], a["atomname"], strict=True))
        return xyz @ rot.T + shift, a["R"].astype(float), names


def transfer_matches(root, source, target, xyz, orth, ops, order):
    """Compare relaxed operations in the centered MC body frame with status labels."""
    from crossform import kabsch, same_pose
    from orientation_mc import references

    npz = root / "data/poly/npz"
    with np.load(npz / f"{source}.npz") as data:
        body = data["X"].astype(float)
    body -= body.mean(0)
    _, native = references(npz, f"{source}-to-{target}", body)
    q, center = kabsch(xyz, body)
    frac = np.linalg.inv(orth)
    matched = []
    for g in ops:
        rot = orth @ (np.array(g.rot) / g.DEN) @ frac
        arm = rot @ center - center + orth @ (np.array(g.tran) / g.DEN)
        if same_pose(q.T @ arm, q.T @ rot @ q, native):
            matched.append(g)
    rank, full = connectivity(matched, order)
    return dict(operations=[g.triplet() for g in matched], rank=rank, full=full)


def contacts(st, types, hard=False, shape=None, orth=None):
    """One full directed interface per inverse pair, including pure translations."""
    xyz, radii, names = shape if shape is not None else extract_monomer(st)[:3]
    kinds = np.array([types.index(atom_type(res, atom)) for res, _, atom in names])
    tree = cKDTree(xyz)
    if orth is None:
        orth = np.array(st.cell.orth.mat)
    center = xyz.mean(0)
    radius = 2 * np.linalg.norm(xyz - center, axis=1).max() + 4
    candidates = list(images(st.find_spacegroup(), orth, center, xyz))
    # Dilate the entire lattice, never retract individual arms independently:
    # all contact transformations must obey the same space-group relations.
    scale = 1.0
    for _ in range(100):
        edges = []
        increase = 0.0
        for g, rot, arm in candidates:
            if scale * np.linalg.norm(arm) > radius:
                continue
            image = (xyz - center) @ rot.T + center + scale * arm
            pairs = tree.sparse_distance_matrix(
                cKDTree(image), 4.0, output_type="coo_matrix"
            )
            if not pairs.nnz:
                continue
            i, j = pairs.row, pairs.col
            if hard:
                deficit = (radii[i] + radii[j]) ** 2 - pairs.data**2
                clash = deficit > 0
                if clash.any():
                    length = np.linalg.norm(arm)
                    proj = (image[j[clash]] - xyz[i[clash]]) @ arm / length
                    increase = max(
                        increase,
                        (np.sqrt(proj**2 + deficit[clash]) - proj).max() / length,
                    )
                    continue
            counts = mixture.histogram(
                i,
                j,
                kinds[i],
                kinds[j],
                (pairs.data > 3.5).astype(int),
                len(types),
            )
            edges.append((g, counts, len(set(i)) + len(set(j))))
        if not increase:
            return edges, scale
        scale += increase + 1e-9
    raise RuntimeError("failed to clear hard-core clashes")


def diagnostic(ops, order, scores):
    """Exact random-order null and tie-averaged prefix sizes for each milestone."""
    n = len(ops)

    @cache
    def state(ids):
        rank, full = connectivity([ops[i] for i in ids], order)
        return rank + int(full)

    def curve(values):
        values = np.asarray(values)
        prefix = set()
        expected = np.zeros(4)
        thresholds = [None] * 4
        for value in sorted(set(values), reverse=True):
            tied = set(np.flatnonzero(values == value))
            for k in range(len(tied)):
                levels = [
                    state(frozenset(prefix.union(c))) for c in combinations(tied, k)
                ]
                expected += np.cumsum(np.bincount(levels, minlength=5))[:4] / len(
                    levels
                )
            prefix.update(tied)
            for i in range(state(frozenset(prefix))):
                if thresholds[i] is None:
                    thresholds[i] = float(value)
        return dict(
            steps=[
                float(x) if t is not None else None
                for x, t in zip(expected, thresholds, strict=True)
            ],
            thresholds=thresholds,
            scores=values.tolist(),
        )

    result = {name: curve(v) for name, v in scores.items()}
    result["random"] = dict(steps=curve(np.zeros(n))["steps"])
    return result


def summarize(records, field, seed=123):
    # Same crystals for all comparisons; average within each held-out cluster first.
    rows = [r for r in records if r["models"]["random"]["steps"][field] is not None]
    if not rows:
        return {}
    groups, idx, counts = np.unique(
        [r["cluster"] for r in rows], return_inverse=True, return_counts=True
    )
    draws = np.random.default_rng(seed).integers(len(groups), size=(10000, len(groups)))

    def macro(x):
        return np.bincount(idx, weights=x) / counts

    baseline = macro([r["models"]["random"]["steps"][field] for r in rows])
    summary = {}
    for name in rows[0]["models"]:
        data = [r["models"][name] for r in rows]
        steps = macro([d["steps"][field] for d in data])
        gain = baseline - steps
        stats = dict(
            steps=steps.mean(),
            saved=gain.mean(),
            interval=np.quantile(gain[draws].mean(1), [0.025, 0.975]).tolist(),
        )
        shape = macro([r["models"]["atoms"]["steps"][field] for r in rows])
        stats["vs_atoms"] = np.quantile(
            (shape - steps)[draws].mean(1), [0.025, 0.975]
        ).tolist()
        if name not in ("random", "atoms", "pairs"):
            t = np.array([d["thresholds"][field] for d in data])
            stats.update(
                attractive=macro(t > 0).mean(), median_threshold=float(np.median(t))
            )
        summary[name] = stats
    return dict(structures=len(rows), clusters=len(groups), models=summary)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("runs", nargs="+")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--hard",
        action="store_true",
        help="expand cell uniformly until steric clashes clear",
    )
    mode.add_argument(
        "--relax",
        action="store_true",
        help="relax cell and molecular pose subject to full connectivity",
    )
    ap.add_argument("--transfers-only", action="store_true")
    args = ap.parse_args()
    if args.out.exists():
        ap.error("choose a fresh output file")
    _, entries, _, held = split(args.root)
    fits = {
        name: json.loads((args.root / "mc" / name / "fit.json").read_text())
        for name in args.runs
    }
    types = next(iter(fits.values()))["types"]
    for name, f in fits.items():
        if (
            not f["mixture"]
            or f["types"] != types
            or f["held"] != sorted(held)
            or held.intersection(f["train"])
        ):
            raise ValueError(f"incompatible fit: {name}")

    def evaluate(pid, source=None):
        r = entries[pid]
        st = gemmi.read_structure(str(args.root / f"condcontacts/cif/{pid}.cif.gz"))
        copies = assembly_counts(st)
        shape = aligned_shape(args.root, source, pid) if source else None
        group = st.find_spacegroup()
        order = len(group.operations())
        info = None
        orth = None
        if args.relax:
            xyz, radii, names = shape if shape is not None else extract_monomer(st)[:3]
            result = relax(
                group,
                np.array(st.cell.orth.mat),
                xyz,
                radii,
                lambda ops: connectivity(ops, order)[1],
                restarts=16 if source else 3,
            )
            if result is not None:
                xyz, orth, info = result
            shape = xyz, radii, names
        edges, scale = contacts(st, types, args.hard or args.relax, shape, orth)
        if info is not None and scale != 1:
            raise ValueError(f"{pid}: relaxed geometry still clashes")
        ops, counts, atoms = zip(*edges) if edges else ((), (), ())
        if source and info is not None:
            info["target_matches"] = transfer_matches(
                args.root, source, pid, xyz, orth, ops, order
            )
        counts = np.asarray(counts, dtype=int).reshape(
            len(edges), 2 * len(types) * (len(types) + 1)
        )
        scores = dict(atoms=atoms, pairs=counts.sum(1))
        for tied in (False, True):
            x = mixture.basis(counts, tied)
            for name, f in fits.items():
                w = np.array(f["extent_only" if tied else "mined"])
                a = mixture.coefficients(w, np.array(recipe(r)))
                scores[name + (":extent" if tied else "")] = np.log1p(x @ a)
        models = diagnostic(ops, order, scores)
        return dict(
            id=pid,
            source=source or pid,
            cluster=r["c30"],
            space_group=r["sg"],
            scale=scale,
            relaxation=info,
            monomer=bool(copies) and all(c == 1 for c in copies),
            operations=[op.triplet() for op in ops],
            models=models,
        )

    records = (
        []
        if args.transfers_only
        else [evaluate(pid) for pid, r in entries.items() if r["c30"] in held]
    )
    transfers = [
        evaluate(dst, src) for a, b in TARGETS for src, dst in ((a, b), (b, a))
    ]
    results = {}
    for label, rows in (
        ("all", records),
        ("monomers", [r for r in records if r["monomer"]]),
    ):
        results[label] = dict(
            total=len(rows),
            milestones={
                key: summarize(rows, i)
                for i, key in enumerate(["rank1", "rank2", "rank3", "full"])
            },
        )
        print(
            label,
            len(rows),
            "fully connectable:",
            results[label]["milestones"]["full"].get("structures", 0),
            flush=True,
        )
    args.out.write_text(
        json.dumps(
            dict(
                hard=args.hard or args.relax,
                relax=args.relax,
                summary=results,
                records=records,
                transfers=transfers,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
