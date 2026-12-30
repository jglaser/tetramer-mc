"""Coupled replicas on a fixed, contact-matched library of disjoint pose caps."""

import argparse
import json
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp

from aeolotopic import calibrate, dilute_poses
from basin_competition import crystal_cut
from gp_order import frames, network
from importance_b2 import score
from packing_selection import candidate_bank
from quenched import load
from seeded_mc import arrays
from thermal_selection import ANGLE, RADIUS

N = 8
PHASES = ("aggregate", "crystal")
SIGMAS = (0.5, 1.0, 1.5)
COUPLINGS = np.array([0.0, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0])


def descriptors(poses):
    """Each site's positions and orientations in each possible anchor frame."""
    x, r = arrays(poses)
    inv = r.transpose(0, 2, 1)
    dx = (x[None, :, :] - x[:, None, :]) @ r
    return dx, (inv[:, None] @ r[None, :]).reshape(len(r), len(r), 9)


def overlap(left, right):
    # If the caps intersect modulo rigid motion/permutation, each anchor
    # can match all sites. Include the lever arm of anchor rotation.
    x, r = left
    y, s = right
    n = len(x)
    d = np.linalg.norm(x[:, None, :, None, :] - y[None, :, None, :, :], axis=-1)
    lever = np.minimum(
        np.linalg.norm(x, axis=-1)[:, None, :, None],
        np.linalg.norm(y, axis=-1)[None, :, None, :],
    )
    trace = np.einsum("ikd,jld->ijkl", r, s)
    ok = (d <= 4 * RADIUS + 2 * np.sin(ANGLE) * lever + 1e-8) & (
        trace >= 1 + 2 * np.cos(4 * ANGLE) - 1e-9
    )
    best = 1
    for matrix in ok.reshape(n * n, n, n):
        if matrix.any(axis=1).sum() <= best:
            continue
        row, col = linear_sum_assignment(matrix, maximize=True)
        best = max(best, int(matrix[row, col].sum()))
        if best == n:
            break
    return best / n


def trees(poses, edges, rng):
    """Grow induced trees from randomized roots, without energy-based selection."""
    adj = [set() for _ in poses]
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    for root in rng.permutation(len(poses)):
        ids = [int(root)]
        while len(ids) < N:
            frontier = set.union(*(adj[i] for i in ids)) - set(ids)
            choices = sorted(j for j in frontier if len(adj[j].intersection(ids)) == 1)
            if not choices:
                break
            ids.append(choices[rng.integers(len(choices))])
        if len(ids) == N:
            part = [poses[i] for i in ids]
            links = [
                (i, j) for i, j in combinations(range(N), 2) if ids[j] in adj[ids[i]]
            ]
            if network(part, links)["strict"]["largest"] == 1:
                yield ids, part


def aggregates(args, pid):
    rng = np.random.default_rng([int(pid, 36), 911])
    sources = [
        (args.mc / "basin-competition-1" / pid / "universal", 93),
        *[(args.mc / "gp-emergence-1" / pid / str(i), i) for i in (1, 2, 3)],
    ]
    snapshots = []
    for folder, rep in sources:
        for t, poses, edges in frames(
            args.bin / "crystal-probe",
            folder / "shape.json",
            folder / "ml" / str(rep) / "trajectory.jsonl",
            1000,
        ):
            if t >= 300:
                snapshots.append((rep, t, poses, edges))
    rng.shuffle(snapshots)
    seen = set()
    for rep, t, poses, edges in snapshots:
        for ids, part in trees(poses, edges, rng):
            key = rep, tuple(sorted(ids))
            if key not in seen:
                seen.add(key)
                yield dict(seed=rep, sweep=t, ids=ids), part
                break


def library(candidates, size):
    refs, labels, features = [], [], []
    q = np.eye(size)
    for label, poses in candidates:
        f = descriptors(poses)
        scores = [overlap(g, f) for g in features]
        if 1 in scores:
            continue
        i = len(refs)
        q[i, :i] = q[:i, i] = scores
        refs.append(poses)
        labels.append(label)
        features.append(f)
        if len(refs) == size:
            return refs, dict(labels=labels, q=q.tolist())
    raise ValueError(f"only {len(refs)} distinct basins")


def prepare(job):
    args, pid = job
    out = args.out / pid
    out.mkdir()
    src = args.mc / "basin-competition-1" / pid / "universal"
    shape = load(src / "shape.json")
    common = load(src / "endpoint.json")
    if common.get("interface_field") or common.get("endpoint_repeat"):
        raise ValueError("expected universal GP without atom field or repeat term")
    bank, _ = candidate_bank(shape, pid, 64)
    candidates = dict(
        aggregate=aggregates(args, pid),
        crystal=((i, crystal_cut(ref, N, 7)) for i, ref in enumerate(bank)),
    )
    meta = {}
    for phase in PHASES:
        refs, meta[phase] = library(candidates[phase], args.size)
        for i, poses in enumerate(refs):
            (out / f"{phase}-{i}.json").write_text(json.dumps(poses))
    # Interpolate actual dilute contact energies: at fixed geometry only
    # the atom term and the constant offset change with field amplitude.
    seed = int(pid, 36)
    samples = load(args.mc / "aeolotopic-1/settings.json")["samples"]
    _, t, rot = dilute_poses(shape, seed, samples)
    binary = args.bin / "endpoint-virial"
    _, (kind, u) = score(binary, src, t, rot)
    ids = np.flatnonzero(kind == 1)
    fit = ids < samples // 2
    target = u[ids]
    meta["models"] = {}
    for i in (1, 2):
        field = np.random.default_rng([seed, 912, i]).standard_normal(
            len(shape["atoms"])
        )
        folder = out / f"field-{i}"
        folder.mkdir()
        shutil.copy(src / "shape.json", folder)
        (folder / "endpoint.json").write_text(
            json.dumps(dict(common, interface_field=field.tolist()))
        )
        _, (hit, full) = score(binary, folder, t[ids], rot[ids])
        if not np.all(hit == 1):
            raise ValueError("contact support changed")
        for sigma in SIGMAS:
            label = f"{i}-{sigma}"
            model = out / label
            model.mkdir()
            shutil.copy(src / "shape.json", model)
            result = calibrate(target, target + sigma * (full - target), fit)
            adjusted = dict(
                common,
                interface_field=(sigma * field).tolist(),
                interface_offset=common["interface_offset"] + result["offset"],
            )
            (model / "endpoint.json").write_text(json.dumps(adjusted))
            meta["models"][label] = dict(field=i, sigma=sigma, **result)
    (out / "zero").mkdir()
    for file in ("shape.json", "endpoint.json"):
        shutil.copy(src / file, out / "zero" / file)
    meta["models"]["zero"] = dict(field=0, sigma=0.0, offset=0.0, validation_ratio=1.0)
    (out / "library.json").write_text(json.dumps(meta, allow_nan=False))
    print("prepared", pid, flush=True)


def integrate(job):
    args, pid, phase, i, model, b = job
    folder = args.out / pid
    result = json.loads(
        subprocess.check_output(
            [
                args.bin / "crystal-probe",
                "basin",
                folder / model,
                folder / f"{phase}-{i}.json",
                str(3021 + b),
                str(args.particles),
                str(args.steps),
            ]
        )
    )
    return dict(pid=pid, phase=phase, index=i, model=model, block=b, **result)


def replicas(log_z, q):
    """Exact sums over pairs of restricted states, for one realization."""
    total = logsumexp(log_z)
    lp = log_z - total
    p = np.exp(lp)
    if not np.array_equal(q == 1, np.eye(len(lp), dtype=bool)):
        raise ValueError("ambiguous basin equality")
    tilted = lp[None, None, :] + N * COUPLINGS[:, None, None] * q
    conditional = logsumexp(tilted, axis=2)
    log_pair = logsumexp(lp + conditional, axis=1)
    response = (np.exp(tilted - conditional[:, :, None]) * q).sum(axis=2)
    ref_q = response @ p
    sym_q = (response * np.exp(lp + conditional - log_pair[:, None])).sum(axis=1)
    # A high-overlap neighborhood can contain several distinct basins.
    high = logsumexp(np.where(q >= 0.75, lp, -np.inf), axis=1)
    return dict(
        entropy=-p @ lp / N,
        renyi=-logsumexp(2 * lp) / N,
        high_cost=-p @ high / N,
        collision=p @ p,
        peak=p.max(),
        mass=total / N,
        within=p @ log_z / N,
        ref_q=ref_q,
        sym_q=sym_q,
        ref_log=conditional @ p,
        sym_log=log_pair,
    )


def evaluate(log_z, q):
    # Axes: protein, phase, field, amplitude, basin.
    shape = log_z.shape[:-1]
    values = [replicas(log_z[idx], q[idx[:2]]) for idx in np.ndindex(shape)]
    return {
        k: np.array([r[k] for r in values]).reshape(*shape, *np.shape(v))
        for k, v in values[0].items()
    }


def entropy_effect(stats):
    # Positive: entropy changes favor the crystal relative to the aggregate.
    s = stats["entropy"]
    d = s[:, 1] - s[:, 0]
    return d - d[..., :1]


def redistribution(log_z):
    """Gain in log mass beyond changing each basin at fixed baseline occupancy."""
    lp = log_z - logsumexp(log_z, axis=-1, keepdims=True)
    base = lp[..., :1, :]
    return (np.exp(base) * (base - lp)).sum(-1) / N


def summarize(out):
    settings = load(out / "settings.json")
    ids = settings["ids"]
    size, blocks = settings["size"], settings["blocks"]
    labels = ["zero", *[f"{i}-{s}" for i in (1, 2) for s in SIGMAS]]
    libraries = [load(out / p / "library.json") for p in ids]
    q = np.array([[lib[phase]["q"] for phase in PHASES] for lib in libraries])
    with (out / "weights.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    index = {
        (r["pid"], r["phase"], r["model"], r["index"], r["block"]): r for r in rows
    }
    if (
        len(rows) != len(index)
        or len(rows) != len(ids) * 2 * len(labels) * size * blocks
    ):
        raise ValueError("missing or duplicate SMC blocks")
    ordered = [
        index[p, phase, m, i, b]
        for p in ids
        for phase in PHASES
        for m in labels
        for i in range(size)
        for b in range(blocks)
    ]

    def table(k):
        return np.array([r[k] for r in ordered]).reshape(
            len(ids), 2, len(labels), size, blocks
        )

    if np.any(np.ptp(table("log_hard"), axis=2) > 1e-10):
        raise ValueError("different hard reference")
    raw = table("log_z")
    z = logsumexp(raw, axis=-1) - np.log(blocks)
    grid = np.column_stack(
        (np.zeros(2, dtype=int), np.arange(1, len(labels)).reshape(2, -1))
    )
    full = np.take(z, grid, axis=2)
    by_field = evaluate(full, q)
    stats = {k: v.mean(2) for k, v in by_field.items()}
    np.testing.assert_allclose(
        stats["mass"], stats["within"] + stats["entropy"], atol=1e-10
    )

    def paired(values):
        boot = np.random.default_rng(123).integers(
            len(values), size=(10000, len(values))
        )
        return dict(
            mean=values.mean(0).tolist(),
            by_protein=values.tolist(),
            ci95=np.quantile(values[boot].mean(1), [0.025, 0.975], axis=0).tolist()
            if len(values) > 1
            else None,
        )

    def shift(x):
        return paired(x - x[:, :1])

    ratios = np.array(
        [[lib["models"][m]["validation_ratio"] for m in labels] for lib in libraries]
    )[:, grid]
    # Keep a fixed set of fields across the full sweep for this sensitivity check.
    kept = (np.abs(ratios - 1) <= 0.2).all(axis=-1)
    effects = entropy_effect(by_field)
    retained = [
        v[mask].mean(0) for v, mask in zip(effects, kept, strict=True) if mask.any()
    ]
    prob = np.exp(full - logsumexp(full, axis=-1, keepdims=True))
    cross = (prob[:, :, 0] * prob[:, :, 1]).sum(axis=-1)
    kl = redistribution(full).mean(2)
    frozen = (prob[..., :1, :] * (full - full[..., :1, :])).sum(-1).mean(2) / N
    np.testing.assert_allclose(
        stats["mass"] - stats["mass"][..., :1], frozen + kl, atol=1e-10
    )
    gain = by_field["mass"][:, 1] - by_field["mass"][:, 0]
    retained_gap = [
        v[mask].mean(0) for v, mask in zip(gain, kept, strict=True) if mask.any()
    ]
    summary = dict(
        ids=ids,
        phases=PHASES,
        sigmas=[0.0, *SIGMAS],
        epsilon=COUPLINGS.tolist(),
        validation=np.quantile(ratios, [0, 0.25, 0.5, 0.75, 1], axis=(0, 1)).tolist(),
        min_ess=np.quantile(table("min_ess"), [0, 0.5, 1]).tolist(),
        sd=np.quantile(raw.std(axis=-1) / N, [0.5, 0.95, 1]).tolist(),
        means={k: v.mean(0).tolist() for k, v in stats.items()},
        entropy_effect=paired(entropy_effect(stats)),
        validation_subset=dict(
            fields=int(kept.sum()),
            proteins=len(retained),
            effect=paired(np.stack(retained)) if retained else None,
            gap=shift(np.stack(retained_gap)) if retained_gap else None,
        ),
        cross_collision=cross.mean(0).tolist(),
        gap_effect=shift(stats["mass"][:, 1] - stats["mass"][:, 0]),
        within_effect=shift(stats["within"][:, 1] - stats["within"][:, 0]),
        redistribution=paired(kl[:, 1] - kl[:, 0]),
        fixed_occupancy=paired(frozen[:, 1] - frozen[:, 0]),
        phase_redistribution=kl.mean(0).tolist(),
        phase_fixed=frozen.mean(0).tolist(),
        high_effect=shift(stats["high_cost"][:, 1] - stats["high_cost"][:, 0]),
        phase_entropy=[shift(stats["entropy"][:, i]) for i in range(2)],
        split=[
            entropy_effect(evaluate(np.take(raw[..., b], grid, axis=2), q))
            .mean((0, 1))
            .tolist()
            for b in range(blocks)
        ],
        subsets=[
            entropy_effect(evaluate(full[..., s], q[:, :, s, s])).mean((0, 1)).tolist()
            for s in (slice(None, size // 2), slice(size // 2, None))
        ],
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    for key in ("entropy", "renyi", "high_cost", "collision", "mass"):
        print(key, np.round(summary["means"][key], 4))
    for key in ("entropy_effect", "gap_effect", "high_effect"):
        print(key, np.round(summary[key]["mean"], 4), summary[key]["ci95"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mc", type=Path)
    ap.add_argument("bin", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--size", type=int, default=16)
    ap.add_argument("--particles", type=int, default=96)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--ids", nargs="+")
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()
    if args.analyze_only:
        summarize(args.out)
        return
    if (
        not 2 <= args.size <= 64
        or min(args.jobs, args.steps, args.particles, args.blocks) < 1
    ):
        ap.error("require 2-64 basins and positive jobs, particles, steps and blocks")
    ids = args.ids or load(args.mc / "collective-selection-1/summary.json")["ids"]
    args.out.mkdir()
    args.ids = ids
    (args.out / "settings.json").write_text(json.dumps(vars(args), default=str))
    with ProcessPoolExecutor(min(args.jobs, len(ids))) as pool:
        list(pool.map(prepare, [(args, p) for p in ids]))
    with ThreadPoolExecutor(args.jobs) as pool:
        jobs = [
            (args, p, phase, i, m, b)
            for p in ids
            for phase in PHASES
            for i in range(args.size)
            for m in load(args.out / p / "library.json")["models"]
            for b in range(args.blocks)
        ]
        jobs.sort(key=lambda j: -(args.out / j[1] / "zero/shape.json").stat().st_size)
        with (args.out / "weights.jsonl").open("x") as stream:
            for row in pool.map(integrate, jobs):
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
    summarize(args.out)


if __name__ == "__main__":
    main()
