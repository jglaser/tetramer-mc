"""Released 6IZY crystal and seedless assembly with matched FK controls."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from fragment_attachment import PACKS, lattice, lattice_sites
from gp_order import network
from nucleus_screen import registered_components
from orientation_mc import DOCK
from quenched import load
from stability_analysis import matches, relative


def geometry(root, model):
    poses = lattice(load(root / f"cell-{PACKS[model]}.json"))
    # The first steps in x, y and z give all six directed lattice bonds.
    axes = [(0, i) for i in (1, 2, 4)]
    library = relative(poses, axes + [(j, i) for i, j in axes])
    return poses, library


def extensions(size, edges):
    """Pairs of newcomers completing a registered square on an original seed edge."""
    anchors = {}
    base = set()
    pairs = []
    for edge in edges:
        i, j = sorted(edge)
        if j < size:
            base.add((i, j))
        elif i < size:
            anchors.setdefault(j, set()).add(i)
        else:
            pairs.append((i, j))
    return [
        (i, j)
        for i, j in pairs
        if any(
            (min(a, b), max(a, b)) in base
            for a in anchors.get(i, ())
            for b in anchors.get(j, ())
        )
    ]


def complete_faces(poses, edges, library, size=8):
    """Require parallel outward bonds and intact grids on both sides of a face."""
    width = {8: 2, 64: 4}[size]
    bonds = {tuple(sorted(e)) for e in edges}
    cross = [(i, j) for i, j in bonds if i < size <= j]
    if len(cross) < width**2:
        return []
    x, r = relative(poses, cross)
    hits = matches(x[:, None, :], r[:, None, :], *library)
    faces = []
    sites = lattice_sites()[:size]
    for direction in range(6):
        axis, boundary = direction % 3, width - 1 if direction < 3 else 0
        grid = [i for i, site in enumerate(sites) if site[axis] == boundary]
        if size == 8:
            # Preserve the original cyclic rim order.
            order = (0, 2, 3, 1) if axis == 2 else (0, 1, 3, 2)
            grid = [grid[i] for i in order]
        outer = {
            i: j for (i, j), hit in zip(cross, hits[:, direction], strict=True) if hit
        }
        if not all(i in outer for i in grid):
            continue
        layer = tuple(outer[i] for i in grid)
        if len(set(layer)) == len(grid) and all(
            (i, j) in bonds and tuple(sorted((outer[i], outer[j]))) in bonds
            for i in grid
            for j in grid
            if i < j
            and sum(abs(a - b) for a, b in zip(sites[i], sites[j], strict=True)) == 1
        ):
            faces.append(layer)
    return faces


def seed_poses(poses, size):
    if size == 68:
        # The default layer is row-major; start with a corner island, not a strip.
        return poses[:64] + [poses[i] for i in (64, 65, 68, 69)]
    return poses[:size]


def terrace(poses, reg, library, size):
    """Registered +x attachments to the original 4x4 end face."""
    face = {i for i, site in enumerate(lattice_sites()[:64]) if site[0] == 3}
    cross = [(i, j) for i, j in map(sorted, reg) if i in face and j >= 64]
    x, r = relative(poses, cross)
    hits = matches(x, r, library[0][0], library[1][0])
    attached = {j for (_, j), hit in zip(cross, hits, strict=True) if hit}
    return dict(occupied=len(attached), original=sum(j < size for j in attached))


def run(args, job, restart=None):
    model, packing, size, seed, fk = job
    base = args.out / model / packing if args.cross else args.out / model
    folder = base / str(size) / str(seed) / str(fk)
    poses, library = geometry(args.root, packing)
    if not args.analyze:
        folder.mkdir(parents=True)
        cfg = dict(initial_surface_gap=1.5)
        if restart is not None:
            cfg["placed_free_poses"] = restart
        elif size:
            initial = seed_poses(poses, size)
            xyz = np.array([p["position"] for p in initial])
            cfg["placed_free_poses"] = [
                dict(p, position=x.tolist())
                for p, x in zip(initial, xyz - xyz.mean(0), strict=True)
            ]
        path = folder / "seed.json"
        path.write_text(json.dumps(cfg))
        dock = DOCK.copy()
        dock[dock.index("--dock-probability") + 1] = str(args.dock)
        cmd = [
            "nice",
            args.bin / "morph-mc",
            "run",
            "--shape",
            args.root / "shape.json",
            "--chemistry-model",
            args.root / f"{model}.json",
            "--seed-config",
            path,
            "--seed-count",
            "0",
            "--free-bodies",
            str(args.bodies),
            "--concentration-um",
            str(args.um),
            "--no-solvation",
            "--sweeps",
            str(args.sweeps),
            "--sample-every",
            "10",
            "--seed",
            str(seed),
            "--out",
            folder,
            "--dock-repeat-fraction",
            str(args.repeat),
            "--cluster-probability",
            str(fk),
            *dock,
        ]
        if getattr(args, "phase_field_seed", None) is not None:
            cmd.extend(["--phase-field-seed", str(args.phase_field_seed)])
            cmd.extend(["--phase-width", str(args.phase_width)])
        if getattr(args, "pair_fraction", 0):
            cmd.extend(["--dock-repeat-pair-fraction", str(args.pair_fraction)])
        with (folder / "run.log").open("w") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    check = load(folder / "final_check.json")
    if getattr(args, "phase_field_seed", None) is not None:
        np.testing.assert_allclose(
            check["phase_cached"], check["phase_recomputed"], atol=1e-8, rtol=1e-10
        )
    np.testing.assert_allclose(
        check["chemistry_cached"], check["chemistry_recomputed"], atol=1e-7, rtol=1e-10
    )
    if not 0 <= check["memory_sum_relative_error"] < 1e-7:
        raise ValueError(f"memory drift {folder}")
    traj = folder / "trajectory.jsonl"
    contacts = subprocess.check_output(
        [args.bin / "crystal-probe", "contacts", args.root / "shape.json", traj]
    ).splitlines()
    frames = []
    with traj.open() as stream:
        for t, line, raw in zip(
            range(0, args.sweeps + 1, 10), stream, contacts, strict=True
        ):
            frame, data = json.loads(line), json.loads(raw)
            if (
                frame["sweep"] != t
                or data["sweep"] != t
                or len(frame["poses"]) != args.bodies
            ):
                raise ValueError(f"incomplete trajectory {folder}")
            poses, edges = frame["poses"], data["edges"]
            x, r = relative(poses, edges)
            ok = matches(x[:, None, :], r[:, None, :], *library).any(axis=1)
            reg = [e for e, hit in zip(edges, ok, strict=True) if hit]
            largest, seeded, recruits = registered_components(args.bodies, size, reg)
            if not t and restart is None and (seeded != size or recruits):
                raise ValueError(f"unexpected starting graph {folder}")
            stats = network(poses, edges)
            frames.append(
                dict(
                    sweep=t,
                    monomer_um=args.um
                    * (1 - len({i for e in edges for i in e}) / args.bodies),
                    aggregate=stats["aggregate"],
                    repeat=stats["strict"]["largest"],
                    largest=largest,
                    seeded=seeded,
                    recruits=recruits,
                    registered=reg,
                    extensions=extensions(size, reg),
                    terrace=terrace(poses, reg, library, size) if size >= 64 else None,
                    faces=complete_faces(poses, reg, library, min(size, 64))
                    if size == 8 or size >= 64
                    else [],
                )
            )
    moves = json.loads((folder / "progress.jsonl").read_text().splitlines()[-1])
    result = dict(
        model=model,
        packing=packing,
        size=size,
        seed=seed,
        fk=fk,
        moves=moves,
        frames=frames,
    )
    (folder / "order.json").write_text(json.dumps(result))
    if restart is not None:
        return poses, edges, frames
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "root", type=Path, help="field-crossing-1/6IZY or solid-validation-10/6IZY"
    )
    ap.add_argument("bin", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--um", type=float, default=100, help="Total concentration in uM")
    ap.add_argument(
        "--bodies", type=int, default=96, help="Total mobile population including seed"
    )
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--sweeps", type=int, default=300)
    ap.add_argument("--phase-width", type=float)
    ap.add_argument("--dock", type=float, default=0.25)
    ap.add_argument("--repeat", type=float, default=0.5)
    ap.add_argument(
        "--pair-fraction",
        type=float,
        default=0,
        help="Fraction of repeat attempts made jointly",
    )
    ap.add_argument("--sizes", type=int, nargs="+", default=[31, 0])
    ap.add_argument(
        "--cross",
        action="store_true",
        help="Run every seed packing under every chemistry",
    )
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument(
        "--phase-field-seed",
        type=int,
        help="Internal phase field (no FK moves)",
    )
    args = ap.parse_args()
    if args.phase_width is not None and (
        args.phase_field_seed is None or not 0.25 <= args.phase_width <= 1
    ):
        ap.error("phase width requires a field seed and must be in [0.25, 1]")
    if args.phase_field_seed is not None and args.phase_width is None:
        args.phase_width = 0.5
    if not (0 < args.dock < 1 and 0 <= args.repeat <= 1):
        ap.error("expected docking probability in (0,1) and repeat fraction in [0,1]")
    if not 0 <= args.pair_fraction <= 1 or (args.pair_fraction and not args.repeat):
        ap.error("pair fraction must be in [0,1] and requires repeat docking")
    allowed = {0, 8, 31, 32, 64, 65, 68, 72}
    if len(set(args.sizes)) != len(args.sizes) or not set(args.sizes) <= allowed:
        ap.error(f"choose distinct sizes from {sorted(allowed)}")
    if args.sweeps <= 0 or args.sweeps % 10 or args.um <= 0:
        ap.error("use positive concentration and sweeps divisible by 10")
    if not args.analyze:
        if args.bodies <= max(args.sizes):
            ap.error("total bodies must exceed the largest seed")
        args.out.mkdir(parents=True)
        (args.out / "settings.json").write_text(json.dumps(vars(args), default=str))
    else:
        settings = load(args.out / "settings.json")
        args.sweeps, args.um = settings["sweeps"], settings["um"]
        args.bodies = settings.get("bodies", 96)
        args.sizes = settings.get("sizes", [31, 0])
        args.cross = settings.get("cross", False)
        args.phase_field_seed = settings.get("phase_field_seed")
        if Path(settings["root"]).resolve() != args.root.resolve():
            ap.error("analysis must use the original model directory")
    fk = (0,) if args.phase_field_seed is not None else (0, 0.2)
    jobs = [
        (m, p, n, s, f)
        for s, n, p, f in product(range(1, 4), args.sizes, PACKS, fk)
        for m in (PACKS if args.cross and n else [p])
    ]
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(lambda job: run(args, job), jobs))
    (args.out / "summary.json").write_text(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    main()
