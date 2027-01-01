"""Released 6IZY crystal and seedless assembly with matched FK controls."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from fragment_attachment import PACKS, lattice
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


def complete_faces(poses, edges, library):
    """Require four parallel outward bonds and both registered square rims."""
    bonds = {tuple(sorted(e)) for e in edges}
    cross = [(i, j) for i, j in bonds if i < 8 <= j]
    if len(cross) < 4:
        return []
    x, r = relative(poses, cross)
    hits = matches(x[:, None, :], r[:, None, :], *library)
    faces = []
    # Anchor order around the +x,+y,+z,-x,-y,-z faces of lattice()[:8].
    rims = [
        (1, 3, 7, 6),
        (2, 3, 7, 5),
        (4, 6, 7, 5),
        (0, 2, 5, 4),
        (0, 1, 6, 4),
        (0, 1, 3, 2),
    ]
    for direction, rim in enumerate(rims):
        outer = {
            i: j for (i, j), hit in zip(cross, hits[:, direction], strict=True) if hit
        }
        if not all(i in outer for i in rim):
            continue
        layer = tuple(outer[i] for i in rim)
        if len(set(layer)) == 4 and all(
            tuple(sorted((ring[k - 1], ring[k]))) in bonds
            for ring in (rim, layer)
            for k in range(4)
        ):
            faces.append(layer)
    return faces


def run(args, job):
    model, packing, size, seed, fk = job
    base = args.out / model / packing if args.cross else args.out / model
    folder = base / str(size) / str(seed) / str(fk)
    poses, library = geometry(args.root, packing)
    if not args.analyze:
        folder.mkdir(parents=True)
        cfg = dict(initial_surface_gap=1.5)
        if size:
            xyz = np.array([p["position"] for p in poses[:size]])
            cfg["placed_free_poses"] = [
                dict(p, position=x.tolist())
                for p, x in zip(poses[:size], xyz - xyz.mean(0), strict=True)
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
            "96",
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
        with (folder / "run.log").open("w") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    check = load(folder / "final_check.json")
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
            if frame["sweep"] != t or data["sweep"] != t or len(frame["poses"]) != 96:
                raise ValueError(f"incomplete trajectory {folder}")
            poses, edges = frame["poses"], data["edges"]
            x, r = relative(poses, edges)
            ok = matches(x[:, None, :], r[:, None, :], *library).any(axis=1)
            reg = [e for e, hit in zip(edges, ok, strict=True) if hit]
            largest, seeded, recruits = registered_components(96, size, reg)
            if not t and (seeded != size or recruits):
                raise ValueError(f"unexpected starting graph {folder}")
            stats = network(poses, edges)
            frames.append(
                dict(
                    sweep=t,
                    aggregate=stats["aggregate"],
                    repeat=stats["strict"]["largest"],
                    largest=largest,
                    seeded=seeded,
                    recruits=recruits,
                    registered=reg,
                    extensions=extensions(size, reg),
                    faces=complete_faces(poses, reg, library) if size == 8 else [],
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
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "root", type=Path, help="field-crossing-1/6IZY or solid-validation-10/6IZY"
    )
    ap.add_argument("bin", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--um", type=float, default=100)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--sweeps", type=int, default=300)
    ap.add_argument("--dock", type=float, default=0.25)
    ap.add_argument("--repeat", type=float, default=0.5)
    ap.add_argument("--sizes", type=int, nargs="+", default=[31, 0])
    ap.add_argument(
        "--cross",
        action="store_true",
        help="Run every seed packing under every chemistry",
    )
    ap.add_argument("--analyze", action="store_true")
    args = ap.parse_args()
    if not (0 < args.dock < 1 and 0 <= args.repeat <= 1):
        ap.error("expected docking probability in (0,1) and repeat fraction in [0,1]")
    allowed = {0, 8, 31, 32, 64}
    if len(set(args.sizes)) != len(args.sizes) or not set(args.sizes) <= allowed:
        ap.error(f"choose distinct sizes from {sorted(allowed)}")
    if args.sweeps <= 0 or args.sweeps % 10 or args.um <= 0:
        ap.error("use positive concentration and sweeps divisible by 10")
    if not args.analyze:
        args.out.mkdir(parents=True)
        (args.out / "settings.json").write_text(json.dumps(vars(args), default=str))
    else:
        settings = load(args.out / "settings.json")
        args.sweeps, args.um = settings["sweeps"], settings["um"]
        args.sizes = settings.get("sizes", [31, 0])
        args.cross = settings.get("cross", False)
        if Path(settings["root"]).resolve() != args.root.resolve():
            ap.error("analysis must use the original model directory")
    jobs = [
        (m, p, n, s, f)
        for s, n, p, f in product(range(1, 4), args.sizes, PACKS, (0, 0.2))
        for m in (PACKS if args.cross and n else [p])
    ]
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(lambda job: run(args, job), jobs))
    (args.out / "summary.json").write_text(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    main()
