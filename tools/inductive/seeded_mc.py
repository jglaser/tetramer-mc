#!/usr/bin/env python3
"""Release a relaxed crystal fragment or pin it and measure lattice recruitment."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import gemmi
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from endpoint_mc import command
from generator_test import aligned_shape, connectivity
from orientation_mc import DOCK


def move_flags(mode):
    if mode == "reinsertion":
        return ["--memory-refresh-per-sweep", "0"]
    flags = DOCK.copy()
    if mode == "memory":
        flags[flags.index("--dock-probability") + 1] = "0"
    elif mode in ("guided", "uniform"):
        # Keep both directions supported in the docking Hastings ratio.
        flags[flags.index("--dock-uniform-weight") + 1] = (
            "1e-9" if mode == "guided" else "0.999999999"
        )
    if mode != "both":
        flags.append("--no-reinsertion")
    return flags


def pose(x, r):
    return dict(
        position=x.tolist(),
        orientation=Rotation.from_matrix(r).as_quat(scalar_first=True).tolist(),
    )


def fragment(root, row, shape, size):
    from crossform import kabsch

    src, dst = row["source"], row["id"]
    info = row["relaxation"]
    xyz = np.array([a["center"] for a in shape["atoms"]])
    aligned, _, _ = aligned_shape(root, src, dst)
    q, shift = kabsch(aligned, xyz)
    np.testing.assert_allclose(xyz @ q.T + shift, aligned, atol=1e-6)
    q = np.array(info["rotation"]) @ q
    return lattice_fragment(info, q, row["operations"], row["space_group"], size)


def lattice_fragment(info, q, operations, space_group, size):
    cell, center = np.array(info["cell"]), np.array(info["center"])
    inv = np.linalg.inv(cell)

    def site(g):
        r = cell @ (np.array(g.rot) / g.DEN) @ inv
        return r @ center + cell @ (np.array(g.tran) / g.DEN) - center, r @ q

    generators = [gemmi.Op(s) for s in operations]
    order = len(gemmi.find_spacegroup_by_name(space_group).operations())
    if not connectivity(generators, order)[1]:
        raise ValueError("seed needs a connected transfer lattice")
    generators += [g.inverse() for g in generators if g.inverse() not in generators]
    # Grow through true contacting neighbors, preferring sites nearest the origin.
    selected = {}
    frontier = {gemmi.Op(): site(gemmi.Op())}
    for _ in range(size):
        g = min(frontier, key=lambda h: np.linalg.norm(frontier[h][0]))
        selected[g] = frontier.pop(g)
        for op in generators:
            h = g.combine(op)
            if h not in selected:
                frontier[h] = site(h)
    offset = np.mean([x for x, _ in selected.values()], axis=0)
    poses = [pose(x - offset, r) for x, r in selected.values()]
    ids = {g: i for i, g in enumerate(selected)}
    edges = [
        (i, ids[h])
        for g, i in ids.items()
        for op in generators
        if (h := g.combine(op)) in ids and i < ids[h]
    ]
    sites = [
        dict(
            **pose(x - offset, r),
            neighbors=[ids[h] for op in generators if (h := g.combine(op)) in ids],
        )
        for g, (x, r) in frontier.items()
    ]
    return dict(poses=poses, edges=edges, sites=sites)


def arrays(poses):
    return (
        np.array([p["position"] for p in poses]),
        Rotation.from_quat(
            [p["orientation"] for p in poses], scalar_first=True
        ).as_matrix(),
    )


def close(x, r, y, s):
    return np.linalg.norm(x - y) < 4 and (r * s).sum() > 1 + 2 * np.cos(np.deg2rad(25))


def measure(frame, seed, xyz, radii, fixed, *, bulk=False):
    """Count actual 4 A contacts, not just proximity to a reference pose."""
    n = len(seed["poses"])
    x, r = arrays(frame["poses"])
    initial, rot = arrays(seed["poses"])
    if fixed:
        np.testing.assert_allclose(x[:n], initial, atol=1e-7)
        np.testing.assert_allclose(r[:n], rot, atol=1e-7)
    trees = {}

    def tree(i):
        if i not in trees:
            trees[i] = cKDTree(xyz @ r[i].T + x[i])
        return trees[i]

    contacts = set()
    bound = 2 * np.linalg.norm(xyz, axis=1).max() + 4
    for i, j in cKDTree(x).query_pairs(bound):
        if (i >= n and not bulk) or (fixed and j < n and frame["sweep"]):
            continue
        pairs = tree(i).sparse_distance_matrix(tree(j), 4.0, output_type="coo_matrix")
        if pairs.nnz:
            if np.any(pairs.data < radii[pairs.row] + radii[pairs.col] - 1e-7):
                raise ValueError("overlap with seed")
            contacts.add((i, j))
    internal = {(i, j) for i, j in contacts if j < n}
    if frame["sweep"] == 0 and internal != set(map(tuple, seed["edges"])):
        raise ValueError("seed contact graph mismatch")
    attached = {j for i, j in contacts if i < n <= j}
    result = dict(sweep=frame["sweep"], attached=len(attached))
    if bulk:
        result["solution_contacts"] = sum(i >= n for i, j in contacts)
    if fixed:
        sx, sr = arrays(seed["sites"])
        matches = [
            (j, k)
            for j in attached
            for k, site in enumerate(seed["sites"])
            if close(x[j], r[j], sx[k], sr[k])
            and any((i, j) in contacts for i in site["neighbors"])
        ]
        result["matches"] = matches
    else:
        kept = []
        for i, j in seed["edges"]:
            if (i, j) not in contacts:
                continue
            if close(
                r[i].T @ (x[j] - x[i]),
                r[i].T @ r[j],
                rot[i].T @ (initial[j] - initial[i]),
                rot[i].T @ rot[j],
            ):
                kept.append((i, j))
        result["retained"] = len(kept)
        result["seed_contacts"] = len(internal)
    return result


def run(job):
    args, run_name, name, shape, model, seed, fixed = job
    mode = "pinned" if fixed else "released"
    out = args.out / run_name / name / mode
    out.mkdir(parents=True)
    for file, obj in [("shape", shape), ("endpoint", model), ("reference", seed)]:
        (out / f"{file}.json").write_text(json.dumps(obj))
    config = out / "seed.json"
    config.write_text(
        json.dumps({"initial_poses" if fixed else "placed_free_poses": seed["poses"]})
    )
    count = len(seed["poses"]) if fixed else 0
    # Rust sizes the vessel by mobile count. Keep total count and volume identical.
    settings = argparse.Namespace(**vars(args))
    settings.bodies -= count
    settings.concentration *= settings.bodies / args.bodies
    cmd = command(settings, out, model, seed_count=count) + [
        "--seed-config",
        str(config),
    ]
    if args.move_scan:
        cmd += move_flags(args.move)
    elif args.well_scan:
        cmd += [
            "--no-reinsertion",
            "--memory-refresh-per-sweep",
            "0",
            "--epsilon",
            str(args.epsilon),
            "--width",
            "6" if args.epsilon else "0",
        ]
    else:
        cmd += DOCK
    with (out / "run.log").open("w") as log:
        subprocess.run(["nice", *cmd], stdout=log, stderr=subprocess.STDOUT, check=True)
    check = json.loads((out / "final_check.json").read_text())
    for term in ("chemistry", "well"):
        np.testing.assert_allclose(
            check[term + "_cached"], check[term + "_recomputed"], atol=1e-8, rtol=1e-10
        )
    if args.move_scan:
        progress = json.loads((out / "progress.jsonl").read_text().splitlines()[-1])
        if bool(progress["dock_attempts"]) != (
            args.move not in ("memory", "reinsertion")
        ) or bool(progress["reinsertion_attempts"]) != (
            args.move in ("reinsertion", "both")
        ):
            raise ValueError("unexpected nonlocal move counts")
    elif args.well_scan:
        progress = json.loads((out / "progress.jsonl").read_text().splitlines()[-1])
        if progress["dock_attempts"] or progress["reinsertion_attempts"]:
            raise ValueError("nonlocal moves in well scan")
    xyz = np.array([a["center"] for a in shape["atoms"]])
    radii = np.array([a["radius"] for a in shape["atoms"]])
    with (out / "trajectory.jsonl").open() as traj:
        frames = [
            measure(
                f,
                seed,
                xyz,
                radii,
                fixed,
                bulk=args.well_scan and f["sweep"] in (0, args.sweeps),
            )
            for f in map(json.loads, traj)
        ]
    if [f["sweep"] for f in frames] != list(
        range(0, args.sweeps + 1, args.sample_every)
    ):
        raise ValueError("incomplete trajectory")
    result = dict(
        model=run_name,
        transfer=name,
        mode=mode,
        initial=len(seed["edges"]),
        frames=frames,
    )
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    print(run_name, name, mode, len(seed["edges"]), frames[-1], flush=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("binary", type=Path)
    ap.add_argument("generators", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--size", type=int, default=32)
    ap.add_argument("--bodies", type=int, default=256)
    ap.add_argument("--concentration", type=float, default=2800.0)
    ap.add_argument("--sweeps", type=int, default=5000)
    ap.add_argument("--sample-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=4)
    scan = ap.add_mutually_exclusive_group()
    scan.add_argument(
        "--move-scan",
        action="store_true",
        help="Release with separate memory, docking and reinsertion controls",
    )
    scan.add_argument(
        "--well-scan",
        nargs="+",
        type=float,
        help="Released local moves only; scan these well depths with and without chemistry",
    )
    ap.add_argument("--replicas", type=int, default=1)
    args = ap.parse_args()
    if (
        not 1 < args.size < args.bodies
        or min(args.jobs, args.concentration, args.sweeps, args.sample_every) <= 0
        or args.sweeps % args.sample_every
        or args.replicas < 1
        or (not args.well_scan and not args.move_scan and args.replicas != 1)
        or (
            args.well_scan
            and (
                not np.isfinite(args.well_scan).all()
                or min(args.well_scan) < 0
                or len(set(args.well_scan)) != len(args.well_scan)
            )
        )
    ):
        ap.error(
            "require 1 < size < bodies and positive sizes with sample-every dividing sweeps"
        )
    args.out.mkdir(parents=True)
    rows = json.loads(args.generators.read_text())["transfers"]
    jobs = []
    for row in rows:
        name = f"{row['source']}-to-{row['id']}"
        for index, run_name in enumerate(args.runs):
            folder = args.root / "mc" / run_name
            current = json.loads((folder / name / "source/shape.json").read_text())
            model = json.loads((folder / "results.json").read_text())[name]["model"]
            if not index:
                shape = current
                seed = fragment(args.root, row, shape, args.size)
            elif current != shape:
                raise ValueError("different source monomers")
            if args.move_scan:
                for replica in range(args.seed, args.seed + args.replicas):
                    for move in (
                        "reinsertion",
                        "memory",
                        "guided",
                        "uniform",
                        "dock",
                        "both",
                    ):
                        settings = argparse.Namespace(**vars(args))
                        settings.seed, settings.move = replica, move
                        label = f"{run_name}/{move}/seed-{replica}"
                        jobs.append((settings, label, name, shape, model, seed, False))
            elif args.well_scan:
                for replica in range(args.seed, args.seed + args.replicas):
                    for epsilon in args.well_scan:
                        settings = argparse.Namespace(**vars(args))
                        settings.seed, settings.epsilon = replica, epsilon
                        suffix = f"eps-{epsilon}/seed-{replica}"
                        jobs.append(
                            (
                                settings,
                                f"{run_name}/{suffix}",
                                name,
                                shape,
                                model,
                                seed,
                                False,
                            )
                        )
                        if not index:
                            jobs.append(
                                (
                                    settings,
                                    f"control/{suffix}",
                                    name,
                                    shape,
                                    None,
                                    seed,
                                    False,
                                )
                            )
            else:
                for fixed in (False, True):
                    jobs.append((args, run_name, name, shape, model, seed, fixed))
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(run, jobs))
    (args.out / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
