#!/usr/bin/env python3
"""Long seedless runs from the frozen cross-form orientation pilot; references are status-only."""

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from endpoint_mc import command, snapshot

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chemistry_gap"))
from benchmark_polymorph_nucleation import read_last_jsonl  # noqa: E402

ROOT = Path("/vast/xvg/crystal-inductive")

# Historical nucleation proposal mix, with the corrected marked-memory sampler.
DOCK = """
--dock-probability 0.25 --dock-sigma-translation 0.25
--dock-sigma-rotation-degrees 2.5 --dock-uniform-weight 0.5
--dock-library-gap 2.8 --dock-library-beta 0.15
--surface-prior-samples 64 --surface-prior-beta 0.3
--memory-only --memory-lambda-N 32 --memory-lambda-floor 1
--memory-lambda-prior 16 --memory-death 0.01
--memory-sigma-translation 0.25 --memory-sigma-rotation-degrees 2.5
--memory-floor-sigma 30 --memory-refresh-per-sweep 2
""".split()


def launch(args):
    results = json.loads((args.pilot / "results.json").read_text())
    if (
        min(args.sweeps, args.sample_every, args.bodies) <= 0
        or args.sweeps % args.sample_every
    ):
        raise ValueError("use positive sizes and sweeps divisible by sample-every")
    if args.concentration <= 0 or args.seed < 0:
        raise ValueError("expected positive concentration and nonnegative seed")
    names = args.targets or list(results)
    if len(set(names)) != len(names) or not set(names) <= results.keys():
        raise ValueError(f"choose distinct targets from {list(results)}")
    jobs = []
    for name in names:
        model = results[name]["model"]
        if not model.get("endpoint_orientation"):
            raise ValueError(f"missing orientation weights for {name}")
        out = args.out_root / name / str(args.seed)
        if out.exists():
            raise FileExistsError(out)
        # Reuse the exact source coordinates on which the pair offset was calibrated.
        source = next(iter(results[name]["runs"]))
        shape = (args.pilot / name / source / "shape.json").read_bytes()
        cmd = command(args, out, model)
        if args.dock:
            cmd.extend(DOCK)
        jobs.append((out, shape, model, cmd))
    running = []
    for out, shape, model, cmd in jobs:
        if args.dry_run:
            print(shlex.join(cmd))
            continue
        out.mkdir(parents=True)
        (out / "shape.json").write_bytes(shape)
        (out / "endpoint.json").write_text(json.dumps(model))
        with (out / "run.log").open("w") as log:
            proc = subprocess.Popen(
                ["nice", *cmd],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        running.append(proc)
        print(out, "PID", proc.pid, flush=True)
    if args.wait:
        failed = [p.pid for p in running if p.wait()]
        if failed:
            raise SystemExit(f"failed PIDs {failed}; see run.log")


def references(npz, name, xyz):
    from crossform import atom_map, kabsch, native_poses

    src, dst = name.split("-to-")
    with np.load(npz / f"{src}.npz") as a, np.load(npz / f"{dst}.npz") as b:
        x = a["X"].astype(float)
        if not np.allclose(x - x.mean(0), xyz, atol=1e-6):
            raise ValueError(f"wrong source coordinates for {name}")
        ia, ib = atom_map(a, b)
        ca = a["atomname"][ia] == "CA"
        if ca.sum() < 3:
            raise ValueError(f"insufficient aligned C-alpha atoms for {name}")
        q, c = kabsch(xyz[ia[ca]], b["X"][ib[ca]].astype(float))

        def transform(d, rot, shift):
            # Conjugate the crystal operator into the centered source body frame.
            modes = []
            for t, r, atoms in native_poses(d, min_burial=0):
                m = rot @ r @ rot.T
                modes.append((rot @ t + shift - m @ shift, m, atoms))
            if not modes:
                raise ValueError(f"no reference poses for {name}")
            return modes

        return transform(a, np.eye(3), -x.mean(0)), transform(b, q, c)


def classify(poses, edges, source, target):
    from crossform import same_pose

    x = np.array([p["position"] for p in poses])
    rot = Rotation.from_quat(
        [p["orientation"] for p in poses], scalar_first=True
    ).as_matrix()
    counts = [0] * 4
    for i, j in edges:
        t, r = rot[i].T @ (x[j] - x[i]), rot[i].T @ rot[j]
        counts[int(same_pose(t, r, source)) + 2 * int(same_pose(t, r, target))] += 1
    return counts  # neither, source only, target only, shared


def status(args):
    print(
        "Cross-form     Seed   Sweeps          Target/all    Source-only  Neither  Shared  Free  Largest  Repeat  State"
    )
    paths = sorted(args.out_root.glob("*-to-*/*/endpoint.json"))
    if not paths:
        raise SystemExit(f"No orientation runs under {args.out_root}")
    for path in paths:
        out = path.parent
        name = out.parent.name
        prefix = f"{name:14} {out.name:5}"
        frame = read_last_jsonl(out / "trajectory.jsonl", max_bytes=2**20)
        if frame is None:
            print(prefix, "No complete frame; see run.log")
            continue
        cfg = json.loads((out / "config.json").read_text())
        xyz = np.array(
            [a["center"] for a in json.loads((out / "shape.json").read_text())["atoms"]]
        )
        source, target = references(args.npz, name, xyz)
        poses = frame["poses"]
        _, edges, (largest, repeat) = snapshot(poses, xyz, np.zeros((len(xyz), 2)))
        other, src, dst, shared = classify(poses, edges, source, target)
        free = len(poses) - len({i for pair in edges for i in pair})
        progress = f"{frame['sweep']}/{cfg['sweeps']}"
        native = f"{dst + shared}/{len(edges)}"
        state = "done" if (out / "final_check.json").exists() else "incomplete"
        print(
            f"{prefix}  {progress:16} {native:13} {src:11} {other:8} {shared:7} {free:5} {largest:8} {repeat:7}  {state}"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(required=True)
    start = sub.add_parser("launch")
    start.set_defaults(func=launch)
    start.add_argument("--pilot", type=Path, default=ROOT / "mc/orientation-1")
    start.add_argument("--binary", type=Path, default=ROOT / "target/release/morph-mc")
    start.add_argument("--targets", nargs="+")
    start.add_argument(
        "--dock", action="store_true", help="enable Poisson memory docking"
    )
    start.add_argument("--seed", type=int, default=1)
    start.add_argument("--sweeps", type=int, default=1000000)
    start.add_argument("--sample-every", type=int, default=500)
    start.add_argument("--free-bodies", dest="bodies", type=int, default=256)
    start.add_argument(
        "--concentration-um", dest="concentration", type=float, default=2800.0
    )
    start.add_argument("--dry-run", action="store_true")
    start.add_argument("--wait", action="store_true")
    s = sub.add_parser("status")
    s.set_defaults(func=status)
    s.add_argument("--npz", type=Path, default=ROOT / "data/poly/npz")
    for parser in (start, s):
        parser.add_argument("--out-root", type=Path, required=True)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
