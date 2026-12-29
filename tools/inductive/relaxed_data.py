#!/usr/bin/env python3
"""Prepare connected, clash-free native examples without fitting chemistry."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import gemmi
import numpy as np
from scipy.spatial import cKDTree

from endpoint_mc import atom_type, interface, junction, surface
from generator_test import connectivity
from harvest_pdb import extract_monomer
from interface_mixture import histogram
from orientation import bins
from relax_lattice import images, relax
from thermo_data import split

TYPES = ["+", "-", "C", "N", "O", "P", "Se"]


def features(group, cell, center, points, radii, names):
    """Use all directed neighboring molecules exactly once, including involutions."""
    shape = dict(
        atoms=[dict(center=x, radius=r) for x, r in zip(points, radii, strict=True)],
        atom_names=names,
    )
    normals, roles = surface(shape)
    kinds = np.array([TYPES.index(atom_type(r, a)) for r, _, a in names])
    tree = cKDTree(points)
    counts, arms, ops = [], [], []
    for g, rot, arm in images(group, cell, center, points + center):
        mates = [(g, rot, arm)]
        if g != g.inverse():
            mates.append((g.inverse(), rot.T, -rot.T @ arm))
        for op, q, t in mates:
            y = points @ q.T + t
            d = tree.sparse_distance_matrix(cKDTree(y), 4.0, output_type="coo_matrix")
            if not d.nnz:
                continue
            if np.any(d.data < radii[d.row] + radii[d.col]):
                raise ValueError("overlapping relaxed interface")
            counts.append(
                histogram(
                    d.row,
                    d.col,
                    kinds[d.row],
                    kinds[d.col],
                    (d.data > 3.5).astype(int),
                    len(TYPES),
                )
            )
            patch, _ = interface(points, y, normals, normals @ q.T, roles, d)
            arms.append((t / np.linalg.norm(t), patch))
            ops.append(op)
    if not connectivity(ops, len(group.operations()))[1]:
        raise ValueError("disconnected relaxed examples")
    wedges = [(bins(a @ b), junction(p, q)) for (a, p), (b, q) in combinations(arms, 2)]
    return (
        np.array(counts),
        np.array([i for i, _ in wedges]),
        np.array([f for _, f in wedges]),
        [op.triplet() for op in ops],
    )


def prepare(item):
    root, out, pid = item
    st = gemmi.read_structure(str(root / f"condcontacts/cif/{pid}.cif.gz"))
    group = st.find_spacegroup()
    xyz, radii, names, _ = extract_monomer(st)
    # Match the precision of the hard shapes used by the MC engine.
    xyz = xyz.astype(np.float32).astype(float)
    radii = radii.astype(np.float32).astype(float)
    order = len(group.operations())
    result = relax(
        group,
        np.array(st.cell.orth.mat),
        xyz,
        radii,
        lambda ops: connectivity(ops, order)[1],
        restarts=3,
    )
    if result is None:
        return pid, None
    relaxed, cell, info = result
    center = relaxed.mean(0)
    counts, angles, patches, ops = features(
        group, cell, center, relaxed - center, radii, names
    )
    np.savez_compressed(
        out / f"{pid}.npz", counts=counts, angles=angles, patches=patches
    )
    return pid, dict(**info, operations=ops)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument(
        "--test",
        action="store_true",
        help="evaluation only: process the separate holdout",
    )
    args = ap.parse_args()
    pairs, entries, _, held = split(args.root)
    ids = [pid for pid, r in entries.items() if (r["c30"] in held) == args.test]
    args.out.mkdir(parents=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        records = dict(pool.map(prepare, [(args.root, args.out, pid) for pid in ids]))
    valid = {pid for pid, v in records.items() if v is not None}
    matched = sum(a["id"] in valid and b["id"] in valid for a, b in pairs)
    print("Connected", len(valid), "of", len(ids), "structures;", matched, "pairs")
    (args.out / "panel.json").write_text(
        json.dumps(
            dict(test=args.test, held=sorted(held), types=TYPES, records=records),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
