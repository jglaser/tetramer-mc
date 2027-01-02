"""Paired, periodically refreshed and closed continuations of half-layer runs."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from field_assembly import run
from quenched import load


def refresh(poses, edges, radius, bound, rng):
    """Disperse only whole clusters outside the central 500 A; preserve labels."""
    xyz = np.array([p["position"] for p in poses], dtype=float)
    adj = [set() for _ in poses]
    for i, j in edges:
        adj[i].add(j)
        adj[j].add(i)
    protected = set(np.flatnonzero(np.linalg.norm(xyz, axis=1) <= 500))
    stack = list(protected)
    while stack:
        new = adj[stack.pop()] - protected
        protected.update(new)
        stack.extend(new)
    ids = [i for i, neighbors in enumerate(adj) if neighbors and i not in protected]
    moved = poses.copy()
    xyz[ids] = np.inf
    for i in ids:
        for _ in range(10000):
            x = rng.uniform(-radius, radius, 3)
            if not 500 < np.linalg.norm(x) < radius - bound:
                continue
            if np.min(np.linalg.norm(xyz - x, axis=1)) > 2 * bound + 4:
                xyz[i] = x
                q = Rotation.random(random_state=rng).as_quat(scalar_first=True)
                moved[i] = dict(position=x.tolist(), orientation=q.tolist())
                break
        else:
            raise RuntimeError("reservoir placement stalled")
    return moved, ids


def continue_run(args, source, feed):
    cfg = load(source / "config.json")
    fk = cfg["cluster_probability"]
    model = source.parents[2].name
    seed = int(source.parent.name)
    folder = args.out / ("feed" if feed else "closed") / model / str(seed) / source.name
    folder.mkdir(parents=True)
    with (source / "trajectory.jsonl").open() as stream:
        last = json.loads(next(reversed(stream.readlines())))
    if last["sweep"] != 12000 or len(last["poses"]) != 200:
        raise ValueError(f"wrong endpoint {source}")
    poses = last["poses"]
    edges = json.loads(
        subprocess.check_output(
            [
                args.bin / "crystal-probe",
                "contacts",
                args.root / "shape.json",
                "/dev/stdin",
            ],
            input=json.dumps(last).encode(),
        )
    )["edges"]
    rng = np.random.default_rng(91000 + seed)
    with (folder / "blocks.jsonl").open("w") as log:
        for start in range(12000, 50000, 2000):
            ids = []
            if feed:
                poses, ids = refresh(
                    poses, edges, cfg["vessel_radius"], args.bound, rng
                )
            block = argparse.Namespace(**vars(args))
            block.out = folder / str(start)
            job = (model, model, 72, start + seed, fk)
            expected = (200 - len({i for e in edges for i in e}) + len(ids)) / 16
            poses, edges, frames = run(block, job, restart=poses)
            np.testing.assert_allclose(frames[0]["monomer_um"], expected, atol=1e-8)
            row = dict(start=start, replaced=ids, frames=frames)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("bin", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=36)
    args = ap.parse_args()
    settings = load(args.source / "settings.json")
    args.root = Path(settings["root"])
    args.dock, args.repeat = settings["dock"], settings["repeat"]
    args.cross, args.analyze = False, False
    args.bodies, args.um, args.sweeps = 200, 12.5, 2000
    shape = load(args.root / "shape.json")
    args.bound = max(
        float(np.linalg.norm(a["center"])) + a["radius"] for a in shape["atoms"]
    )
    sources = sorted(p.parent for p in args.source.glob("*/72/*/*/final_check.json"))
    if (
        len(sources) != 18
        or settings["um"] != args.um
        or settings["bodies"] != args.bodies
    ):
        ap.error("expected 18 half-layer runs at 12.5 uM with 200 bodies")
    args.out.mkdir(parents=True)
    (args.out / "settings.json").write_text(json.dumps(vars(args), default=str))
    with ThreadPoolExecutor(args.jobs) as pool:
        tasks = [
            pool.submit(continue_run, args, p, feed)
            for p in sources
            for feed in (True, False)
        ]
        for task in tasks:
            task.result()


if __name__ == "__main__":
    main()
