"""Compare fixed-volume survival of a slab and independently assembled aggregates."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import t

from gp_order import network
from quenched import load
from reselection import MODELS
from stability_analysis import matches, relative


def inputs(args, folder, cell, model, eps):
    folder.mkdir(parents=True, exist_ok=True)
    root = args.mc / "replica-entropy-1/6IZY"
    shape = folder / "shape.json"
    if not shape.exists():
        shape.symlink_to((root / "zero/shape.json").resolve())
    chem = load(root / model / "endpoint.json")
    chem["interface_offset"] -= eps
    (folder / "endpoint.json").write_text(json.dumps(chem))
    (folder / "cell.json").write_text(json.dumps(cell))


def run(args, folder, seed, sweeps, fill=0, hard=False):
    cmd = [
        args.bin / "crystal-probe",
        "phase",
        folder,
        str(seed),
        str(sweeps),
        "--fill",
        str(fill),
    ]
    if hard:
        cmd.append("--hard")
    raw = subprocess.check_output(cmd, stderr=subprocess.PIPE)
    frames = [json.loads(line) for line in raw.splitlines()]
    if [f["sweep"] for f in frames] != list(range(0, sweeps + 1, 25)):
        raise ValueError("incomplete release")
    if sweeps:
        (folder / "trajectory.jsonl").write_bytes(raw)
    return frames


def random_start(args, folder, cell, seed, n):
    # Sequential insertion jams below the desired density. Relax between batches.
    poses = []
    for step in range(120):
        batch = 48 if not poses else 4 if step < 10 and len(poses) < 60 else 1
        batch = min(batch, n - len(poses))
        stage = folder / f"fill-{step}"
        inputs(args, stage, dict(cell, poses=poses, fill=batch), "zero", 0)
        try:
            sweeps = 200 if step < 10 else 25
            offset = 3000 if step < 10 else 40000
            frame = run(
                args, stage, seed + offset + step * 100, sweeps, batch, hard=True
            )[-1]
        except subprocess.CalledProcessError as err:
            if b"could not place molecule" not in (err.stderr or b"") or not poses:
                raise
            relax = 300 if step < 10 else 25
            offset = 7000 if step < 10 else 20000
            frame = run(args, stage, seed + offset + step * 100, relax, hard=True)[-1]
        poses = frame["poses"]
        if len(poses) == n:
            return poses
    raise ValueError("random packing remained jammed")


def prepare(args, seed):
    cell = load(args.mc / "phase-weak-1/6IZY/slab/-4.0/zero/cell.json")
    folder = args.out / str(seed)
    inputs(args, folder / "fill", cell, "zero", 0)
    if args.random_start:
        slab = run(args, folder / "fill", seed, 0, cell["fill"])[0]
        poses = random_start(args, folder, cell, seed, len(slab["poses"]))
    else:
        melt = run(args, folder / "fill", seed, 2000, cell["fill"], hard=True)
        slab = melt[0]
        poses = melt[-1]["poses"]
    inputs(args, folder / "assembly", dict(cell, poses=poses), "zero", 2)
    aggregate = run(args, folder / "assembly", seed + 1000, 1000)[-1]
    for name, frame in [("slab", slab), ("aggregate", aggregate)]:
        initial = dict(cell, poses=frame["poses"], fill=0)
        inputs(args, folder / name, initial, "zero", 0)
        order = network(frame["poses"], frame["edges"], initial)
        print(
            seed,
            name,
            len(frame["edges"]),
            order["aggregate"],
            order["strict"]["largest"],
            flush=True,
        )


def matched_offset(energy, target, contacts):
    return -4 + (energy - target) / contacts


def jobs(args, seed):
    # Include every molecule and contact, including those in the solution.
    targets = {}
    for name in ("slab", "aggregate"):
        folder = args.out / str(seed) / name
        cell = load(folder / "cell.json")
        energy = {}
        for m in MODELS:
            inputs(args, folder / m, cell, m, -4)
            frame = run(args, folder / m, seed, 0)[0]
            energy[m] = frame["energy"]
            yield folder / m, seed, -4, energy[m]
        if name == "slab":
            targets = energy
        n = len(frame["edges"])
        for m in MODELS[1:]:
            controls = [(f"match-{m}", "zero", energy[m])]
            if name == "aggregate":
                controls.extend(
                    [
                        (f"equal-{m}", m, targets[m]),
                        (f"equal-zero-{m}", "zero", targets[m]),
                    ]
                )
            for label, model, target in controls:
                eps = matched_offset(energy[model], target, n)
                inputs(args, folder / label, cell, model, eps)
                yield folder / label, seed, eps, target


def release(args, job):
    folder, seed, eps, target = job
    frames = run(args, folder, seed + 2000, 500)
    cell = load(folder / "cell.json")
    start = frames[0]
    if abs(start["energy"] - target) > 1e-7 or start["poses"] != cell["poses"]:
        raise ValueError(f"mismatched release: {folder}")
    edges = list(map(tuple, start["edges"]))
    ref = relative(start["poses"], edges, cell)
    retention = []
    for f in frames:
        present = set(map(tuple, f["edges"]))
        ok = matches(*relative(f["poses"], edges, cell), *ref)
        retention.append(
            float(
                np.mean(
                    [good and e in present for good, e in zip(ok, edges, strict=True)]
                )
            )
        )
    return dict(
        seed=seed,
        start=folder.parent.name,
        arm=folder.name,
        epsilon=eps,
        energy=target,
        contacts=len(edges),
        retention=retention,
    )


def interval(x):
    return dict(
        mean=float(np.mean(x)),
        half95=float(t.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))),
    )


def contrasts(rows, seeds, index=-1):
    values = {(r["start"], r["arm"], r["seed"]): r["retention"][index] for r in rows}

    def arm(name, label):
        return np.array([values[name, label, s] for s in seeds])

    out = {}
    for m in MODELS[1:]:
        slab = arm("slab", m) - arm("slab", f"match-{m}")
        agg = arm("aggregate", m) - arm("aggregate", f"match-{m}")
        equal = arm("aggregate", f"equal-{m}") - arm("aggregate", f"equal-zero-{m}")
        common = (arm("slab", m) - arm("slab", "zero")) - (
            arm("aggregate", m) - arm("aggregate", "zero")
        )
        out[m] = {
            k: interval(x)
            for k, x in dict(
                slab=slab,
                aggregate=agg,
                equal_aggregate=equal,
                within_start=slab - agg,
                equal_energy=slab - equal,
                common_offset=common,
            ).items()
        }
    return out


def summarize(args, rows):
    stats = {25 * i: contrasts(rows, args.seeds, i) for i in range(21)}
    for name, data in (("time_course", stats), ("summary", stats[500])):
        (args.out / f"{name}.json").write_text(
            json.dumps(data, indent=2, allow_nan=False)
        )


def disorder_scan(rows):
    """Compare the intermediate unit field to both ends on the same starts."""
    groups = {}
    for r in rows:
        key = r["pid"], r["start"], r["epsilon"]
        values = groups.setdefault(key, {}).setdefault(r["model"], {})
        if r["seed"] in values:
            raise ValueError("duplicate scan seed")
        values[r["seed"]] = r["frames"][-1]["retention"]
    results = {}
    for (pid, start, eps), models in groups.items():
        seeds = sorted(models["zero"])
        if len(seeds) < 2 or any(sorted(v) != seeds for v in models.values()):
            raise ValueError("unpaired scan")
        x = {m: np.array([v[s] for s in seeds]) for m, v in models.items()}
        stats = {m: interval(v) for m, v in x.items()}
        for i in (1, 2):
            stats[f"{i}-0.5 minus zero"] = interval(x[f"{i}-0.5"] - x["zero"])
            for other in ("zero", f"{i}-0.5", f"{i}-1.5"):
                stats[f"{i}-1.0 minus {other}"] = interval(x[f"{i}-1.0"] - x[other])
        results[f"{pid}/{start}/{eps}"] = stats
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("mc", "bin", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--jobs", type=int, default=16)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--release", action="store_true")
    mode.add_argument("--random-start", action="store_true")
    mode.add_argument(
        "--scan",
        action="store_true",
        help="Summarize an analyzed phase_screen disorder grid",
    )
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(531, 539)))
    args = ap.parse_args()
    if args.scan:
        stats = disorder_scan(load(args.out / "results.json"))
        (args.out / "scan.json").write_text(
            json.dumps(stats, indent=2, allow_nan=False)
        )
        return
    if len(set(args.seeds)) != len(args.seeds) or len(args.seeds) < 2:
        ap.error("provide at least two distinct seeds")
    with ThreadPoolExecutor(args.jobs) as pool:
        if not args.release:
            args.out.mkdir(parents=True)
            list(pool.map(lambda s: prepare(args, s), args.seeds))
            return
        batches = pool.map(lambda s: list(jobs(args, s)), args.seeds)
        work = [job for batch in batches for job in batch]
        rows = list(pool.map(lambda job: release(args, job), work))
    (args.out / "results.json").write_text(json.dumps(rows, allow_nan=False))
    summarize(args, rows)


if __name__ == "__main__":
    main()
