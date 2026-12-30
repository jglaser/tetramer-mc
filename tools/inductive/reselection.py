"""Expand competing libraries under their own fields and release selected P1 fragments."""

import argparse
import json
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import numpy as np
from scipy.special import logsumexp

from basin_competition import crystal_cut
from collective_selection import contrasts
from gp_order import frames, network
from packing_selection import candidate_bank
from quenched import load
from replica_entropy import N, descriptors, overlap, redistribution, trees
from stability_analysis import matches, measure, relative, templates
from stability_screen import simulate

MODELS = ("zero", "1-1.0", "2-1.0")
SOLUTION_SEED = 314
RELEASE_SEED = 315
SWEEPS = 1000
START = 16
SIZE = 40
INPUT_LOCK = Lock()


def solutions(args, pid, model):
    yield from cuts(args, pid, model, SOLUTION_SEED)
    for seed in (317, 318, 319):
        with ThreadPoolExecutor(len(MODELS)) as pool:
            jobs = [
                pool.submit(launch, args, pid, m, f"solution/{m}", seed) for m in MODELS
            ]
            for job in jobs:
                job.result()
        check_starts(args.out / pid / "solution", seed)
        yield from cuts(args, pid, model, seed)


def cuts(args, pid, model, seed):
    folder = args.out / pid / "solution" / model
    trajectory = folder / "ml" / str(seed) / "trajectory.jsonl"
    rng = np.random.default_rng([int(pid, 36), 316])
    snapshots = [
        (t, poses, edges)
        for t, poses, edges in frames(
            args.bin / "crystal-probe", folder / "shape.json", trajectory, SWEEPS
        )
        if t >= 300
    ]
    rng.shuffle(snapshots)
    # Visit distinct frames before trying another cut of the same frame.
    streams = [(t, trees(poses, edges, rng)) for t, poses, edges in snapshots]
    seen = set()
    while streams:
        remaining = []
        for t, cuts in streams:
            for ids, part in cuts:
                key = t, tuple(sorted(ids))
                if key not in seen:
                    seen.add(key)
                    remaining.append((t, cuts))
                    yield dict(model=model, seed=seed, sweep=t, ids=ids), part
                    break
        streams = remaining


def aggregates(job):
    args, pid = job
    folder = args.out / pid
    features = [
        descriptors(load(args.source / pid / f"aggregate-{i}.json"))
        for i in range(START)
    ]
    streams = {m: solutions(args, pid, m) for m in MODELS}
    labels = []
    for i in range(START, SIZE):
        model = MODELS[(i - START) % len(MODELS)]
        for label, points in streams[model]:
            f = descriptors(points)
            if any(overlap(f, g) == 1 for g in features):
                continue
            features.append(f)
            labels.append(label)
            (folder / f"aggregate-{i}.json").write_text(json.dumps(points))
            break
        else:
            raise ValueError(
                f"insufficient distinct aggregate cuts: {pid} {model} at {i}"
            )
    (folder / "aggregates.json").write_text(json.dumps(labels))


def crystals(job):
    args, pid = job
    folder = args.out / pid
    folder.mkdir(parents=True, exist_ok=True)
    src = args.source / pid
    bank, _ = candidate_bank(load(src / "zero/shape.json"), pid, 64)
    labels = load(src / "library.json")["crystal"]["labels"]
    features = []
    for i, idx in enumerate(labels):
        points = crystal_cut(bank[idx], N, 7)
        if points != load(src / f"crystal-{i}.json"):
            raise ValueError("packing bank changed")
        features.append(descriptors(points))
    if len(labels) != START:
        raise ValueError("unexpected prefix size")
    for idx in range(max(labels) + 1, len(bank)):
        points = crystal_cut(bank[idx], N, 7)
        f = descriptors(points)
        if any(overlap(f, g) == 1 for g in features):
            continue
        (folder / f"crystal-{len(labels)}.json").write_text(json.dumps(points))
        labels.append(idx)
        features.append(f)
        if len(labels) == SIZE:
            break
    if len(labels) != SIZE:
        raise ValueError(f"insufficient lattice cuts: {pid}")
    (folder / "crystals.json").write_text(json.dumps([bank[i] for i in labels]))


def integrate(job):
    args, pid, phase, i, model, b = job
    ref = args.out / pid / f"{phase}-{i}.json"
    sample = json.loads(
        subprocess.check_output(
            [
                args.bin / "crystal-probe",
                "basin",
                args.source / pid / model,
                ref,
                str(3021 + b),
                str(args.particles),
                str(args.steps),
            ]
        )
    )
    return dict(pid=pid, phase=phase, index=i, model=model, block=b, **sample)


def extend(args, ids, phase):
    if (args.out / f"{phase}.jsonl").exists():
        raise FileExistsError(f"Use a fresh output directory for {phase} integration")
    with ProcessPoolExecutor(min(len(ids), args.jobs)) as pool:
        prepare = crystals if phase == "crystal" else aggregates
        list(pool.map(prepare, [(args, p) for p in ids]))
    jobs = [
        (args, p, phase, i, m, b)
        for p in ids
        for i in range(START, SIZE)
        for m in MODELS
        for b in range(args.blocks)
    ]
    with (
        (args.out / f"{phase}.jsonl").open("x") as stream,
        ThreadPoolExecutor(args.jobs) as pool,
    ):
        for row in pool.map(integrate, jobs):
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()


def prepare_start(folder, inputs, ref):
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("shape.json", "endpoint.json"):
        if not (folder / name).exists():
            shutil.copy(inputs / name, folder)
        elif (folder / name).read_bytes() != (inputs / name).read_bytes():
            raise ValueError(f"input changed: {folder}")
    config = dict(initial_surface_gap=1.5)
    if ref is not None:
        config["placed_free_poses"] = ref["poses"]
    if not (folder / "seed.json").exists():
        (folder / "seed.json").write_text(json.dumps(config))
    elif load(folder / "seed.json") != config:
        raise ValueError(f"start changed: {folder}")


def launch(args, pid, model, path, seed, ref=None):
    folder = args.out / pid / path
    with INPUT_LOCK:
        prepare_start(folder, args.source / pid / model, ref)
    if simulate(args, (f"{pid}/{path}", seed, "ml"), sweeps=SWEEPS):
        raise RuntimeError(folder)
    run = folder / "ml" / str(seed)
    check = load(run / "final_check.json")
    np.testing.assert_allclose(
        check["chemistry_cached"], check["chemistry_recomputed"], atol=1e-7, rtol=1e-10
    )
    return run


def weights(args, ids, phase):
    z = np.full((len(ids), len(MODELS), SIZE, args.blocks), np.nan)
    hard = np.full_like(z, np.nan)
    for file in (args.source / "weights.jsonl", args.out / f"{phase}.jsonl"):
        with file.open() as stream:
            for row in map(json.loads, stream):
                if (
                    row["phase"] != phase
                    or row["model"] not in MODELS
                    or row["pid"] not in ids
                ):
                    continue
                key = (
                    ids.index(row["pid"]),
                    MODELS.index(row["model"]),
                    row["index"],
                    row["block"],
                )
                if np.isfinite(z[key]):
                    raise ValueError(f"duplicate {phase} block: {key}")
                z[key], hard[key] = row["log_z"], row["log_hard"]
    if not np.isfinite(z).all() or not np.all(np.ptp(hard, axis=1) < 1e-10):
        raise ValueError(f"incomplete or unpaired {phase} integration")
    return z


def pooled(z):
    return logsumexp(z, axis=-1) - np.log(z.shape[-1])


def release(job, seed=RELEASE_SEED):
    args, pid, idx, m = job
    ref = load(args.out / pid / "crystals.json")[idx]
    path = f"release/{idx}/{m}"
    run = launch(args, pid, m, path, seed, ref)
    native, lib = relative(ref["poses"], ref["edges"]), templates(ref)
    obs = []
    for t, poses, edges in frames(
        args.bin / "crystal-probe",
        args.out / pid / path / "shape.json",
        run / "trajectory.jsonl",
        SWEEPS,
    ):
        if t == 0 and sorted(edges) != ref["edges"]:
            raise ValueError(f"unexpected initial graph: {pid} {path}")
        stats = measure(poses, edges, ref, native, lib)
        x, r = relative(poses, edges)
        good = matches(x[:, None, :], r[:, None, :], *lib).any(axis=1)
        newcomers = [
            j for (i, j), ok in zip(edges, good, strict=True) if ok and i < 32 <= j
        ]
        obs.append(
            dict(
                sweep=t,
                retention=stats["kept"] / len(ref["edges"]),
                largest=stats["largest"],
                repeated=network(poses, edges)["strict"]["largest"],
                registered=int(np.bincount(newcomers, minlength=256).max()),
            )
        )
    return dict(pid=pid, index=idx, model=m, frames=obs)


def confirm(args):
    # Post hoc follow-up on the sole protein retaining a majority in both fields.
    pid = "6IZY"
    winners = pooled(weights(args, [pid], "crystal"))[0].argmax(-1)
    seeds = (320, 321, 322, 323)
    with ThreadPoolExecutor(args.jobs) as pool:
        jobs = {
            (seed, i, m): pool.submit(release, (args, pid, int(i), m), seed)
            for seed in seeds
            for i in np.unique(winners)
            for m in MODELS
        }
        frames_by_run = {k: job.result()["frames"] for k, job in jobs.items()}
    for seed, i, m in frames_by_run:
        if m == MODELS[0]:
            check_starts(args.out / pid / "release" / str(i), seed)
    result = dict(
        seeds=seeds,
        winners=winners.tolist(),
        recruitment=sum(
            any(f["registered"] >= 2 for f in fs) for fs in frames_by_run.values()
        ),
    )
    for key in ("retention", "largest", "repeated"):
        y = np.array(
            [
                [[frames_by_run[seed, i, m][-1][key] for m in MODELS] for i in winners]
                for seed in seeds
            ]
        )
        result[key] = dict(
            matrix=y.mean(0).tolist(),
            by_seed=y.tolist(),
            **{k: v.tolist() for k, v in contrasts(y).items()},
        )
    (args.out / "6IZY" / "confirmation.json").write_text(json.dumps(result, indent=2))


def releases(args, ids):
    choices = pooled(weights(args, ids, "crystal")).argmax(axis=2)
    jobs = [
        (args, p, int(i), m)
        for p, winners in zip(ids, choices, strict=True)
        for i in np.unique(winners)
        for m in MODELS
    ]
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(release, jobs))
    (args.out / "releases.json").write_text(json.dumps(rows, allow_nan=False))


def paired(values):
    boot = np.random.default_rng(123).integers(len(values), size=(10000, len(values)))
    return dict(
        mean=values.mean(0).tolist(),
        by_protein=values.tolist(),
        ci95=np.quantile(values[boot].mean(1), [0.025, 0.975], axis=0).tolist(),
    )


def effects(z):
    # Axes: protein, family (aggregate then crystal), field, packing.
    mass = logsumexp(z, axis=-1)
    lp = z - mass[..., None]
    entropy = -(np.exp(lp) * lp).sum(-1) / N
    fixed = (np.exp(lp[:, :, :1]) * (z - z[:, :, :1])).sum(-1) / N
    kl = redistribution(z)
    np.testing.assert_allclose((mass - mass[:, :, :1]) / N, fixed + kl, atol=1e-10)

    def change(x):
        gap = x[:, 1] - x[:, 0]
        return paired(gap[:, 1:].mean(1) - gap[:, 0])

    return dict(
        gain=change(mass / N),
        entropy=change(entropy),
        fixed=change(fixed),
        reweighting=change(kl),
        gap=paired((mass[:, 1] - mass[:, 0]) / N),
    )


def discovery(z):
    # Each new triplet comes from zero, A and B respectively. Cross discovery
    # field (rows) with scoring field (columns), holding library size fixed.
    banks = z[:, 0, :, START:].reshape(len(z), len(MODELS), -1, len(MODELS))
    scores = logsumexp(banks, axis=2).transpose(0, 2, 1) / N
    return {k: paired(v) for k, v in contrasts(scores).items()}


def source_control(z):
    """Hold all crystals fixed; change only the source of eight added trees."""
    crystal = logsumexp(z[:, 1], axis=-1)
    baseline = logsumexp(z[:, 0, :, :START], axis=-1)
    changes = []
    for source in range(len(MODELS)):
        extra = logsumexp(z[:, 0, :, START + source :: len(MODELS)], axis=-1)
        gap = (crystal - np.logaddexp(baseline, extra)) / N
        changes.append(gap[:, 1:] - gap[:, :1])
    return dict(
        universal=paired(changes[0].mean(1)),
        matched=paired((changes[1][:, 0] + changes[2][:, 1]) / 2),
        swapped=paired((changes[1][:, 1] + changes[2][:, 0]) / 2),
    )


def check_starts(folder, seed):
    starts = []
    for m in MODELS:
        with (folder / m / "ml" / str(seed) / "trajectory.jsonl").open() as stream:
            starts.append(json.loads(next(stream))["poses"])
    if any(s != starts[0] for s in starts[1:]):
        raise ValueError(f"unpaired starts: {folder}")


def analyze(args, ids):
    raw = np.stack(
        [weights(args, ids, phase) for phase in ("aggregate", "crystal")], axis=1
    )
    z = pooled(raw)
    winners = z[:, 1].argmax(-1)
    halves = raw[:, 1].argmax(2)
    summary = dict(
        ids=ids,
        models=MODELS,
        winners=winners.tolist(),
        agreement=(halves[:, :, 0] == halves[:, :, 1]).sum(0).tolist(),
        block_gain=[
            effects(block)["gain"]["mean"] for block in np.moveaxis(raw, -1, 0)
        ],
        libraries={n: effects(z[..., :n]) for n in (START, 28, SIZE)},
        fresh=effects(z[..., START:]),
        aggregate_discovery=discovery(z),
        source_control=source_control(z),
    )
    rows = load(args.out / "releases.json")
    data = {(r["pid"], r["index"], r["model"]): r["frames"] for r in rows}
    expected = {
        (p, i, m) for p, w in zip(ids, winners, strict=True) for i in w for m in MODELS
    }
    if set(data) != expected or len(rows) != len(data):
        raise ValueError("incomplete release crossover")
    for p, w in zip(ids, winners, strict=True):
        check_starts(args.out / p / "solution", SOLUTION_SEED)
        for i in np.unique(w):
            check_starts(args.out / p / "release" / str(i), RELEASE_SEED)
    summary["releases"] = len(rows)
    summary["recruitment"] = sum(
        any(f["registered"] >= 2 for f in obs) for obs in data.values()
    )
    for t in (0, 100, 300, 500, 1000, "late"):
        metrics = {}
        window = slice(50, None) if t == "late" else slice(t // 10, t // 10 + 1)
        for key in ("retention", "largest", "repeated", "registered"):
            y = np.array(
                [
                    [
                        [
                            np.mean([f[key] for f in data[p, i, m][window]])
                            for m in MODELS
                        ]
                        for i in w
                    ]
                    for p, w in zip(ids, winners, strict=True)
                ]
            )
            metrics[key] = dict(
                matrix=y.mean(0).tolist(),
                matched=paired((y[:, 1, 1] + y[:, 2, 2]) / 2),
                **{k: paired(v) for k, v in contrasts(y).items()},
            )
        summary[t] = metrics
    (args.out / "summary.json").write_text(
        json.dumps(summary, allow_nan=False, indent=2)
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("bin", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument(
        "--stage",
        choices=("solution", "crystal", "aggregate", "release", "analyze", "confirm"),
        default="solution",
    )
    args = ap.parse_args()
    settings = load(args.source / "settings.json")
    ids = sorted(
        settings["ids"],
        key=lambda p: -(args.source / p / "zero/shape.json").stat().st_size,
    )
    args.steps, args.particles, args.blocks = (
        settings[k] for k in ("steps", "particles", "blocks")
    )
    if args.stage in ("crystal", "aggregate"):
        extend(args, ids, args.stage)
        return
    if args.stage == "release":
        releases(args, ids)
        return
    if args.stage == "confirm":
        confirm(args)
        return
    if args.stage == "analyze":
        analyze(args, ids)
        return
    if args.stage != "solution":
        raise ValueError(args.stage)
    with ThreadPoolExecutor(args.jobs) as pool:
        jobs = [
            pool.submit(launch, args, p, m, f"solution/{m}", SOLUTION_SEED)
            for p in ids
            for m in MODELS
        ]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
