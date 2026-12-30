"""Direct B1-to-field switches on a crossed, preselected 6IZY packing panel."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from phase_free_energy import (
    KMAX,
    einstein,
    estimate,
    integrate,
    quadrature,
    read,
    reference,
    simulate as run_window,
)
from phase_screen import MODELS, PRESSURE, make_cell
from quenched import load

N = 60
TILINGS = ((3, 4, 5), (5, 3, 4), (3, 4, 5))
STARTS = ("fluid", "B1", "field1", "field2")


def prepare(args):
    root = args.mc / "replica-entropy-1/6IZY"
    summary = load(args.mc / "reselection-1/summary.json")
    winners = summary["winners"][summary["ids"].index("6IZY")]
    bank = load(args.mc / "reselection-1/6IZY/crystals.json")
    shape = load(root / "zero/shape.json")
    models = [load(root / m / "endpoint.json") for m in MODELS]

    def shared(d):
        return {
            k: v
            for k, v in d.items()
            if k not in ("interface_field", "interface_offset")
        }

    if tuple(summary["models"]) != MODELS or any(
        shared(m) != shared(models[0]) for m in models
    ):
        raise ValueError("incompatible field endpoints")
    for m in models:
        m["interface_offset"] -= args.eps
    for start in STARTS:
        i = max(0, STARTS.index(start) - 1)
        cell = make_cell(bank[winners[i]], shape, "bulk", TILINGS[i])
        if len(cell["poses"]) != N:
            raise ValueError("unmatched molecule count")
        folder = args.out / start
        folder.mkdir()
        (folder / "shape.json").symlink_to((root / "zero/shape.json").resolve())
        for name, data in [
            ("cell", cell),
            ("endpoint", models[0]),
            ("fields", models[1:]),
        ]:
            (folder / f"{name}.json").write_text(json.dumps(data))
        for anneal in (False, True):
            schedule = dict(
                pressure=PRESSURE if start == "fluid" else None,
                intervals=args.intervals,
                preparation=args.preparation,
                rounds=args.rounds,
                stride=args.stride,
                anneal=anneal,
            )
            (folder / f"{int(anneal)}.json").write_text(json.dumps(schedule))
    (args.out / "settings.json").write_text(
        json.dumps(dict(**vars(args), winners=winners), default=str)
    )


def simulate(args, job):
    seed, history, start = job
    folder = args.out / start
    path = folder / f"{seed}-{history}.jsonl"
    cmd = [
        args.bin / "crystal-probe",
        "exchange",
        folder,
        folder / f"{history}.json",
        str(seed + history * 100000),
    ]
    with path.with_suffix(".tmp").open("w") as stream:
        subprocess.run(cmd, stdout=stream, check=True)
    path.with_suffix(".tmp").replace(path)


def bar(left, right):
    """Equal-count Bennett estimate. Both inputs use forward energy differences."""
    work = np.concatenate([left, right])
    df = brentq(lambda v: expit(v - work).mean() - 0.5, work.min() - 1, work.max() + 1)
    return df, 2 * expit(df - left).mean()


def arm(data):
    # Columns go from B1 to the chosen endpoint, irrespective of ladder direction.
    steps = data.shape[1] - 1
    results = [
        bar(a / steps, b / steps) for a, b in zip(data.T[:-1], data.T[1:], strict=True)
    ]
    shift, overlap = np.array(results).T
    return dict(
        bar=shift.sum() / N,
        ti=np.trapezoid(data.mean(0), dx=1 / steps) / N,
        min_overlap=overlap.min(),
    )


def trips(ids):
    """Count completed end-to-end returns; a visit to the center alone is insufficient."""
    trips = 0
    for walker in np.unique(ids):
        hits = ids[:, [0, -1]] == walker
        ends = hits[hits.any(1), 1]
        trips += int(np.count_nonzero(np.diff(ends))) // 2
    return trips


def summarize(data, h):
    if not np.isfinite(data).all() or not np.all(
        np.sort(data[:, :, 0], axis=1) == np.arange(2 * h + 1)
    ):
        raise ValueError("nonfinite observations or missing walker")
    tail = data[len(data) // 3 :]
    ids = tail[:, :, 0].astype(int)
    stats = dict(
        trips=trips(ids),
        arm_trips=[trips(ids[:, : h + 1]), trips(ids[:, h:])],
        volume=tail[:, :, 4].mean(),
        degree=tail[:, :, 5].mean(),
        resizes=int(tail[:, :, 6].sum()),
        base_energy=tail[:, h, 1].mean() / N,
    )
    for k, work in enumerate((tail[:, h::-1, 2], tail[:, h:, 3]), 1):
        early, late = np.array_split(work, 2)
        stats[f"field{k}"] = dict(
            **arm(work), drift=arm(late)["bar"] - arm(early)["bar"]
        )
    return stats


def baseline(root, start, eps):
    path = root / f"{start}-baseline"
    settings = load(path / "settings.json")
    folder = path / "zero" / str(float(eps))
    ref = root / f"{start}-ref"
    cell = load(root / start / "cell.json")
    if (
        load(folder / "cell.json") != cell
        or load(ref / "zero/0/cell.json") != cell
        or load(folder / "endpoint.json") != load(root / start / "endpoint.json")
        or settings["pressure"] != PRESSURE
        or load(ref / "settings.json")["pressure"] != PRESSURE
    ):
        raise ValueError("incompatible baseline")
    nodes, w = quadrature(settings["order"])
    values = [0.0, *nodes, 1.0, 1.0, 1.0, *reversed(nodes), 0.0]
    anchors = reference(ref)
    hard = anchors[:, 2]
    paths = []
    for state in ("solid", "fluid"):
        paths.append(
            np.array(
                [
                    integrate(
                        read(folder, f"{state}-{s}", values, N, settings["samples"]), w
                    )
                    for s in settings["seeds"]
                ]
            )
        )
    if any(len(x) != len(hard) for x in paths):
        raise ValueError("need matching reference and coupling block counts")
    solid = anchors[:, :1] + paths[0][:, :2]
    fluid = anchors[:, 1:2] + paths[1][:, :2]
    return (
        solid,
        fluid,
        dict(
            hard=estimate(hard),
            solid_up=estimate(anchors[:, 0] + paths[0][:, 0]),
            solid_down=estimate(anchors[:, 0] + paths[0][:, 1]),
            solid_loop=estimate(paths[0][:, 2]),
            fluid_loop=estimate(paths[1][:, 2]),
        ),
    )


def pinned_schedule(refresh=False):
    # Turn chemistry on at a tight Einstein reference, then release and retighten.
    beta, _ = quadrature(6)
    k, _ = quadrature(24, True)
    return dict(
        refresh=refresh,
        burn=20,
        samples=40,
        coupling=[*beta, *([1.0] * (2 * len(k) + 2)), *reversed(beta)],
        springs=[
            *([KMAX] * len(beta)),
            *reversed(k),
            0.0,
            0.0,
            *k,
            *([KMAX] * len(beta)),
        ],
    )


def pinned(args):
    jobs = []
    name = "pinned-refresh" if args.refresh else "pinned"
    for start in STARTS[1:]:
        source = args.out / start
        endpoints = [load(source / "endpoint.json"), *load(source / "fields.json")]
        for model_id, model in zip(MODELS, endpoints, strict=True):
            folder = source / name / model_id
            folder.mkdir(parents=True)
            for file in ("cell.json", "shape.json"):
                (folder / file).symlink_to((source / file).resolve())
            (folder / "endpoint.json").write_text(json.dumps(model))
            jobs.extend(
                (folder, str(seed), seed, pinned_schedule(args.refresh))
                for seed in args.seeds
            )
    (args.out / f"{name}.json").write_text(json.dumps(args.seeds))
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(lambda job: run_window(args, job), jobs))


def spring_paths(frames):
    """Both paths have the same sign, from a hard Einstein reference to full chemistry."""
    _, w = quadrature(6)
    _, v = quadrature(24, True)
    x = np.array([np.mean(f["samples"], axis=0) for f in frames])

    m, n = len(w), len(v)
    if len(x) != 2 * (m + n + 1):
        raise ValueError("incomplete spring cycle")
    turn = m + n
    release = w @ x[:m, 3] - v @ x[m:turn, 0][::-1]
    retighten = w @ x[-m:, 3][::-1] - v @ x[turn + 2 : -m, 0]
    return np.array([release, retighten])


def pinned_energies(root, start, refresh=False):
    name = "pinned-refresh" if refresh else "pinned"
    seeds = load(root / f"{name}.json")
    schedule = pinned_schedule(refresh)
    volume = np.linalg.det(load(root / start / "cell.json")["matrix"])
    anchor = einstein(N, volume) + PRESSURE * volume / N

    values = []
    for model in MODELS:
        paths = []
        for seed in seeds:
            frames = read(
                root / start / name / model,
                str(seed),
                schedule["coupling"],
                N,
                schedule["samples"],
            )
            np.testing.assert_allclose(
                [f["spring"] for f in frames], schedule["springs"]
            )
            paths.append(anchor + spring_paths(frames))
        values.append(paths)
    return np.array(values)


def paired_paths(values):
    return dict(
        release=estimate(values[:, 0]),
        retighten=estimate(values[:, 1]),
        loop=estimate(values[:, 0] - values[:, 1]),
    )


def histories(x):
    direct, ramped = np.split(x, 2)
    return dict(direct=estimate(direct), ramped=estimate(ramped))


def analyze(root, include_baseline, include_pinned, refresh=False):
    cfg = load(root / "settings.json")
    h = cfg["intervals"]
    blocks = []
    for history, seed in product((0, 1), cfg["seeds"]):
        block = {}
        for start in STARTS:
            with (root / start / f"{seed}-{history}.jsonl").open() as stream:
                data = np.array([json.loads(line) for line in stream])
            if data.shape != (cfg["rounds"], 2 * h + 1, 7):
                raise ValueError("incomplete exchange")
            block[start] = summarize(data, h)
        blocks.append(block)
    results = dict(blocks=blocks, shifts={}, sampling={}, warnings=[])
    for phase in STARTS:
        phase_stats = [b[phase] for b in blocks]
        if any(s["trips"] == 0 for s in phase_stats):
            results["warnings"].append(f"{phase}: missing end-to-end returns")
        for field in STARTS[2:]:
            a, b = np.split(np.array([s[field]["bar"] for s in phase_stats]), 2)
            if max(a) < min(b) or max(b) < min(a):
                results["warnings"].append(
                    f"{phase}/{field}: disjoint preparation ranges"
                )
        results["sampling"][phase] = dict(
            trips=[v["trips"] for v in phase_stats],
            min_overlap=min(
                v[f]["min_overlap"] for f in STARTS[2:] for v in phase_stats
            ),
            degree=histories(np.array([v["degree"] for v in phase_stats])),
            energy=histories(np.array([v["base_energy"] for v in phase_stats])),
        )
    for start in STARTS[1:]:
        report = {}
        if include_baseline:
            solid_paths, fluid_paths, stats = baseline(root, start, cfg["eps"])
            gaps = solid_paths - fluid_paths
            report["baseline"] = dict(
                **stats, up=estimate(gaps[:, 0]), down=estimate(gaps[:, 1])
            )
            for key in ("solid_loop", "fluid_loop"):
                if abs(stats[key]["mean"]) > stats[key]["half95"]:
                    results["warnings"].append(
                        f"{start}/{key}: forward and reverse disagree"
                    )
        if include_pinned:
            pinned_values = pinned_energies(root, start, refresh)
            report["pinned"] = {
                m: paired_paths(x) for m, x in zip(MODELS, pinned_values, strict=True)
            }
            for model, paths in report["pinned"].items():
                loop = paths["loop"]
                if abs(loop["mean"]) > loop["half95"]:
                    results["warnings"].append(f"{start}/{model}: restraint loop open")
            if include_baseline:
                if len(pinned_values[0]) != len(solid_paths):
                    raise ValueError("need matching pinned and baseline block counts")
                report["solid_cycle"] = {}
                for j, direction in enumerate(("up", "down")):
                    residual = paired_paths(pinned_values[0] - solid_paths[:, j, None])
                    report["solid_cycle"][direction] = residual
                    for leg in ("release", "retighten"):
                        if abs(residual[leg]["mean"]) > residual[leg]["half95"]:
                            results["warnings"].append(
                                f"{start}/{direction}/{leg}: solid routes disagree"
                            )
        for i, field in enumerate(STARTS[2:], 1):

            def diff(metric):
                return np.array(
                    [
                        row[start][field][metric] - row["fluid"][field][metric]
                        for row in blocks
                    ]
                )

            shift = diff("bar")
            solid = np.array([row[start][field]["bar"] for row in blocks])
            entry = dict(
                **histories(shift),
                solid=histories(solid),
                fluid=histories(solid - shift),
                drift=histories(diff("drift")),
                max_ti_difference=np.max(np.abs(diff("ti") - shift)),
            )
            if "pinned" in report:
                entry["pinned_shift"] = paired_paths(
                    pinned_values[i] - pinned_values[0]
                )
            if include_baseline:
                # Preserve both histories and both directions, never pool conflicting paths.
                entry["conditional_gaps"] = {
                    name: (gaps.mean(0) + x.mean()).tolist()
                    for name, x in zip(
                        ("direct", "ramped"), np.split(shift, 2), strict=True
                    )
                }
            report[field] = entry
        results["shifts"][start] = report
    filename = "switch-refresh.json" if refresh else "switch.json"
    (root / filename).write_text(json.dumps(results, indent=2, allow_nan=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("mc", "bin", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--eps", type=float, default=6.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[711, 712])
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--intervals", type=int, default=8)
    ap.add_argument("--preparation", type=int, default=150)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=250)
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--pinned", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    if args.refresh and not args.pinned:
        ap.error("--refresh requires --pinned")
    if args.analyze:
        analyze(args.out, args.baseline, args.pinned, args.refresh)
        return
    if (
        len({s + 100000 * i for s in args.seeds for i in (0, 1)}) != 2 * len(args.seeds)
        or len(args.seeds) < 2
        or args.rounds < 6
        or min(args.intervals, args.stride, args.jobs) < 1
        or args.preparation < 0
    ):
        ap.error("need at least two independent seeds and six rounds")
    if args.pinned:
        pinned(args)
        return
    args.out.mkdir(parents=True)
    prepare(args)
    with ThreadPoolExecutor(args.jobs) as pool:
        list(
            pool.map(
                lambda job: simulate(args, job), product(args.seeds, (0, 1), STARTS)
            )
        )


if __name__ == "__main__":
    main()
