"""Paired periodic bulk, fluid and slab starts under calibrated frozen chemistry."""

import argparse
import json
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import t

from gp_order import network
from quenched import load
from replica_entropy import SIGMAS
from reselection import MODELS
from seeded_mc import arrays
from stability_analysis import graph, matches, relative

IDS = ("6IZY", "4QHW", "4ABL")
STARTS = ("bulk", "fluid", "slab")
PRESSURE = 2800 * 6.02214076e-10


def make_cell(ref, shape, start, tiling=None):
    xyz, rotations = arrays(ref["poses"])
    lengths = np.array([np.ptp(x) / k for x, k in zip(xyz.T, (2, 2, 3), strict=True)])
    reach = (
        2 * max(np.linalg.norm(a["center"]) + a["radius"] for a in shape["atoms"]) + 4
    )
    repeats = np.maximum(3, np.ceil(2.1 * reach / lengths).astype(int))
    repeats[2] = max(4, repeats[2])
    if tiling is not None:
        if np.any(tiling < repeats):
            raise ValueError("insufficient image separation")
        repeats = np.array(tiling)
    box = lengths * repeats
    fill = 0
    poses = []
    if start == "fluid":
        fill = int(np.prod(repeats))
        box *= max(2.0, 1 / (PRESSURE * np.prod(lengths))) ** (1 / 3)
    else:
        for site in product(*(range(n) for n in repeats)):
            poses.append(
                dict(
                    position=((np.array(site) + 0.5) * lengths).tolist(),
                    orientation=ref["poses"][0]["orientation"],
                )
            )
        if start == "slab":
            fill = round(PRESSURE * np.prod(box))
            box[2] *= 2
    return dict(
        matrix=np.diag(box).tolist(),
        inverse=np.diag(1 / box).tolist(),
        poses=poses,
        fill=fill,
        repeats=repeats.tolist(),
        lengths=lengths.tolist(),
        axes=(np.diag(lengths) @ rotations[0]).tolist(),
    )


def prepare(args):
    summary = load(args.mc / "reselection-1/summary.json")
    runs = []
    for p in args.ids:
        choice = summary["winners"][summary["ids"].index(p)][0]
        ref = load(args.mc / f"reselection-1/{p}/crystals.json")[choice]
        source = args.mc / "replica-entropy-1" / p
        shape = load(source / "zero/shape.json")
        for start in args.starts:
            cell = make_cell(ref, shape, start)
            conditions = (
                [(0.0, "hard")] if args.hard else product(args.eps, args.models)
            )
            for eps, m in conditions:
                folder = args.out / p / start / str(eps) / m
                folder.mkdir(parents=True)
                model = load(source / ("zero" if args.hard else m) / "endpoint.json")
                if model.get("endpoint_repeat", 0):
                    raise ValueError("explicit repeat force")
                model["interface_offset"] -= eps
                for name, value in (
                    ("shape", shape),
                    ("endpoint", model),
                    ("cell", cell),
                ):
                    (folder / f"{name}.json").write_text(json.dumps(value))
                for seed in args.seeds:
                    runs.append(
                        dict(
                            pid=p,
                            start=start,
                            epsilon=eps,
                            model=m,
                            seed=seed,
                            folder=str(folder.relative_to(args.out)),
                            fill=cell["fill"],
                            choice=choice,
                        )
                    )
    return runs


def simulate(job):
    args, r = job
    folder = args.out / r["folder"]
    path = folder / f"{r['seed']}.jsonl"
    cmd = [
        args.bin / "crystal-probe",
        "phase",
        folder,
        str(r["seed"]),
        str(args.sweeps),
        "--fill",
        str(r["fill"]),
    ]
    if r["start"] != "slab":
        cmd.extend(["--pressure", str(PRESSURE), "--insertions", str(args.insertions)])
    if r["model"] == "hard":
        cmd.append("--hard")
    with path.with_suffix(".tmp").open("w") as stream:
        subprocess.run(cmd, stdout=stream, check=True)
    path.with_suffix(".tmp").replace(path)


def widom(frames):
    trials = sum(f["trials"] for f in frames)
    terms = np.array(
        [
            np.log(np.linalg.det(f["matrix"]) / (len(f["poses"]) + 1)) - cost
            for f in frames
            for cost in f["costs"]
        ]
    )
    if not len(terms):
        return dict(trials=trials, valid=0, ess=0.0, mu=None)
    total = logsumexp(terms)
    return dict(
        trials=trials,
        valid=len(terms),
        ess=np.exp(2 * total - logsumexp(2 * terms)),
        mu=np.log(trials) - total,
    )


def observations(frame, cell, start, ref, original, native):
    h = np.array(frame["matrix"])
    inverse = np.linalg.inv(h)
    box = dict(matrix=h, inverse=inverse)
    poses, edges = frame["poses"], frame["edges"]
    n = len(poses)
    n0 = len(cell["poses"])
    x, r = relative(poses, edges, box)
    ok = matches(x[:, None, :], r[:, None, :], *ref).any(1)
    registered = [(i, j) for (i, j), keep in zip(edges, ok, strict=True) if keep]
    coords = np.array([p["position"] for p in poses]) @ inverse.T
    modes = np.array(cell["repeats"])
    if start == "slab":
        modes[2] *= 2
    phase = np.exp(2j * np.pi * coords * modes)
    order = network(poses, edges, box)

    def bragg(v):
        return float(np.mean(abs(v.mean(0)) ** 2))

    result = dict(
        sweep=frame["sweep"],
        n=n,
        energy=frame["energy"] / n,
        volume=np.linalg.det(h) / n,
        coordination=2 * len(edges) / n,
        bragg=bragg(phase),
        largest=graph(n, registered)[1],
        aggregate=order["aggregate"],
        repeated=order["strict"]["largest"],
        registered=len(registered),
        changes=frame["changes"],
        relocated=frame["relocated"],
    )
    if n0:
        present = set(map(tuple, edges))
        kept = matches(*relative(poses, original, box), *native)
        result.update(
            retention=sum(
                bool(good) and edge in present
                for edge, good in zip(original, kept, strict=True)
            )
            / len(original),
            seed_bragg=bragg(phase[:n0]),
            net=len(registered) - len(original),
        )
    if start == "slab":
        recruited = np.bincount([j for i, j in registered if i < n0 <= j], minlength=n)
        result.update(
            single=int((recruited > 0).sum()),
            double=int((recruited >= 2).sum()),
            bound=len({j for i, j in edges if i < n0 <= j}),
        )
    return result


def analyze(args):
    settings = load(args.out / "settings.json")
    sweeps = settings["sweeps"]
    times = sorted(set(range(0, sweeps + 1, 25)) | {sweeps})
    rows = []
    starts = {}
    groups = defaultdict(list)
    for run in settings["runs"]:
        folder = args.out / run["folder"]
        cell = load(folder / "cell.json")
        frames = [
            json.loads(line)
            for line in (folder / f"{run['seed']}.jsonl").read_text().splitlines()
        ]
        if [f["sweep"] for f in frames] != times:
            raise ValueError("missing trajectory frames")
        start = run["start"]
        key = run["pid"], start, run["seed"]
        poses = frames[0]["poses"]
        if starts.setdefault(key, poses) != poses:
            raise ValueError("unpaired initial configurations")
        n0 = len(cell["poses"])
        original = [(i, j) for i, j in frames[0]["edges"] if j < n0]
        expected = 3 * n0 - (np.prod(cell["repeats"][:2]) if start == "slab" else 0)
        if len(original) != expected:
            raise ValueError(f"unexpected initial graph at {folder}")
        native = relative(poses, original, cell)
        if "axes" in cell:
            axes = np.array(cell["axes"])
        else:
            ref = load(args.mc / "reselection-1" / run["pid"] / "crystals.json")[
                run["choice"]
            ]
            axes = np.diag(cell["lengths"]) @ arrays(ref["poses"])[1][0]
        lib = np.vstack([axes, -axes]), np.eye(3).reshape(1, 9)
        obs = [observations(f, cell, start, lib, original, native) for f in frames]
        if n0 and obs[0]["retention"] != 1.0:
            raise ValueError("initial register mismatch")
        late = [i for i, t0 in enumerate(times) if t0 >= sweeps / 2]
        rows.append(dict(**run, frames=obs, widom=widom([frames[i] for i in late])))
        groups[run["folder"]].append(obs[-1])
    summary = {}
    for k, values in groups.items():
        summary[k] = {}
        for metric in values[0]:
            x = np.array([v[metric] for v in values])
            summary[k][metric] = dict(
                mean=x.mean(),
                half95=t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
                if len(x) > 1
                else None,
            )
    (args.out / "results.json").write_text(json.dumps(rows, allow_nan=False))
    (args.out / "summary.json").write_text(
        json.dumps(summary, allow_nan=False, indent=2)
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("mc", "bin", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--ids", nargs="+", default=IDS)
    ap.add_argument("--starts", nargs="+", choices=STARTS, default=STARTS)
    calibrated = ["zero", *(f"{i}-{sigma}" for i in (1, 2) for sigma in SIGMAS)]
    ap.add_argument("--models", nargs="+", choices=calibrated, default=MODELS)
    ap.add_argument("--eps", type=float, nargs="+", default=(-2.0, 0.0, 2.0))
    ap.add_argument("--seeds", type=int, nargs="+", default=(511, 512, 513))
    ap.add_argument("--sweeps", type=int, default=500)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--insertions", type=int, default=256)
    ap.add_argument("--hard", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    args = ap.parse_args()
    if args.analyze:
        analyze(args)
        return
    args.out.mkdir(parents=True)
    runs = prepare(args)
    (args.out / "settings.json").write_text(
        json.dumps(dict(runs=runs, sweeps=args.sweeps, pressure=PRESSURE))
    )
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(simulate, [(args, r) for r in runs]))


if __name__ == "__main__":
    main()
