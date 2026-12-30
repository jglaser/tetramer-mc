"""Matched dilute association, released native/artificial lattices and seedless controls."""

import argparse
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.special import logsumexp

from endpoint_mc import order
from importance_b2 import directions, score
from quenched import load
from seeded_mc import arrays, pose
from stability_analysis import matches, measure, relative, templates
from stability_screen import simulate

ARMS = ("baseline", "universal", "field", "repeat")
STARTS = ("native", "periodic", "solution")


def artificial(shape, native, rng):
    """Orthorhombic P1 control; optionally exclude a specified native library."""
    xyz = np.array([a["center"] for a in shape["atoms"]])
    if max(a["radius"] for a in shape["atoms"]) >= 1.875:
        raise ValueError("3.75 A target too short for this shape")
    for _ in range(32):
        rot = Rotation.random(random_state=rng).as_matrix()
        x = xyz @ rot.T
        lengths = []
        for axis in range(3):
            tree = cKDTree(np.delete(x, axis, axis=1))
            i, j = tree.query_pairs(3.75, output_type="ndarray").T
            dx = np.abs(x[i, axis] - x[j, axis])
            transverse = np.delete(x[i] - x[j], axis, axis=1)
            reach = np.sqrt(np.maximum(0, 3.75**2 - (transverse**2).sum(1)))
            lengths.append((dx + reach).max(initial=3.75))
        lengths = np.asarray(lengths)
        # Check every other lattice image within the bounding box, including diagonals.
        span = np.floor((np.ptp(x, axis=0) + 4) / lengths).astype(int)
        tree = cKDTree(x)
        if any(
            tree.query(x + lengths * h, distance_upper_bound=4)[0].min() <= 4
            for h in product(*(range(-s, s + 1) for s in span))
            if sum(map(abs, h)) > 1
        ):
            continue
        axes = np.vstack((np.eye(3), -np.eye(3))) * lengths
        if (
            native is not None
            and matches(
                (axes @ rot)[:, None, :], np.eye(3).reshape(1, 1, 9), *templates(native)
            ).any()
        ):
            continue
        cells = np.array(
            sorted(
                product(range(-4, 5), repeat=3),
                key=lambda h: np.linalg.norm(lengths * h),
            )[:32]
        )
        offset = cells.mean(0) * lengths
        poses = [pose(h * lengths - offset, rot) for h in cells]
        edges = sorted(cKDTree(cells).query_pairs(1.01))
        if sum(i == 0 for i, j in edges) == 6:
            return dict(poses=poses, edges=edges, sites=[], lengths=lengths.tolist())
    raise ValueError("no suitable P1 control")


def calibrate(base, trial, fit):
    """Equal integrated pair weight on the common contact region; outside is identical."""
    shift = logsumexp(-trial[fit]) - logsumexp(-base[fit])
    check = logsumexp(-trial[~fit]) - shift - logsumexp(-base[~fit])
    return dict(offset=shift, validation_ratio=np.exp(check))


def dilute_poses(shape, seed, samples):
    rng = np.random.default_rng([seed, 42])
    radius = (
        2 * max(np.linalg.norm(a["center"]) + a["radius"] for a in shape["atoms"]) + 4
    )
    t = directions(rng, samples) * (radius * np.cbrt(rng.random(samples)))[:, None]
    return radius, t, Rotation.random(samples, random_state=rng)


def prepare(args, pid, draws):
    src = args.root / "mc/stability-2" / pid
    out = args.out / pid
    out.mkdir()
    native, shape = load(src / "reference.json"), load(src / "shape.json")
    seed = int(pid, 36)
    periodic = artificial(shape, native, np.random.default_rng([seed, 41]))
    (out / "periodic.json").write_text(json.dumps(periodic))
    base = load(src / "endpoint.json")
    radius, t, rot = dilute_poses(shape, seed, args.samples)
    binary = args.bin / "endpoint-virial"
    bound, (kind, energy) = score(binary, src, t, rot)
    np.testing.assert_allclose(bound, radius)
    ids = np.flatnonzero(kind == 1)
    fit = ids < args.samples // 2
    if min(fit.sum(), (~fit).sum()) < 100:
        raise ValueError(f"insufficient dilute contacts: {pid}")
    report = dict(fit=int(fit.sum()), validation=int((~fit).sum()), models={})
    for rep, w in enumerate(draws.T, 1):
        universal = dict(base, interface_residual=w.reshape(6, -1).tolist())
        field = np.random.default_rng([seed, 43, rep]).standard_normal(
            len(shape["atoms"])
        )
        models = dict(
            baseline=base,
            universal=universal,
            field=dict(universal, interface_field=field.tolist()),
            repeat=dict(base, endpoint_repeat=args.repeat),
        )
        for arm, chem in models.items():
            folder = out / str(rep) / arm
            folder.mkdir(parents=True)
            shutil.copy(src / "shape.json", folder)
            path = folder / "endpoint.json"
            path.write_text(json.dumps(chem))
            if arm in ("universal", "field"):
                _, (hit, trial) = score(binary, folder, t[ids], rot[ids])
                if not np.all(hit == 1):
                    raise ValueError("contact support changed")
                result = calibrate(energy[ids], trial, fit)
                report["models"][f"{rep}/{arm}"] = result
                path.write_text(
                    json.dumps(dict(chem, interface_offset=result["offset"]))
                )
    (out / "calibration.json").write_text(json.dumps(report, allow_nan=False))


def run(args, job):
    pid, rep, start, arm = job
    parent = args.out / pid / str(rep) / arm
    folder = parent / start
    folder.mkdir()
    src = args.root / "mc/stability-2" / pid
    native = load(src / "reference.json")
    ref = load(args.out / pid / "periodic.json") if start == "periodic" else native
    config = dict(initial_surface_gap=1.5)
    if start != "solution":
        config["placed_free_poses"] = ref["poses"]
    (folder / "seed.json").write_text(json.dumps(config))
    for name in ("shape.json", "endpoint.json"):
        shutil.copy(parent / name, folder)
    settings = argparse.Namespace(bin=args.bin, out=parent)
    if simulate(settings, (start, rep, "ml")):
        raise RuntimeError(job)
    run_dir = folder / "ml" / str(rep)
    check = load(run_dir / "final_check.json")
    np.testing.assert_allclose(
        check["chemistry_cached"], check["chemistry_recomputed"], atol=1e-7, rtol=1e-10
    )
    traj = run_dir / "trajectory.jsonl"
    lines = traj.read_text().splitlines()
    contacts = subprocess.check_output(
        [args.bin / "crystal-probe", "contacts", folder / "shape.json", traj]
    ).splitlines()
    initial = [] if start == "solution" else [list(e) for e in ref["edges"]]
    if sorted(json.loads(contacts[0])["edges"]) != sorted(initial):
        raise ValueError(f"initial graph mismatch: {job}")
    if start == "native" and arm in ("baseline", "repeat"):
        old = (
            src / "ml" / str(rep)
            if arm == "baseline"
            else args.root
            / f"mc/repeat-site-2/replica-{rep}"
            / pid
            / "repeat"
            / str(rep)
        )
        if traj.read_bytes() != (old / "trajectory.jsonl").read_bytes():
            raise ValueError(f"unmatched control: {job}")
    library = templates(ref)
    original = relative(ref["poses"], initial)
    frames = []
    for t, line, contact in zip(range(0, 101, 10), lines, contacts, strict=True):
        frame, data = json.loads(line), json.loads(contact)
        poses, edges = frame["poses"], data["edges"]
        if frame["sweep"] != t or data["sweep"] != t:
            raise ValueError(job)
        pos, rot = arrays(poses)
        aggregate, multiplicity = order(pos, Rotation.from_matrix(rot), edges)
        x, r = relative(poses, edges)
        registered = matches(x[:, None, :], r[:, None, :], *library).any(axis=1)
        stats = dict(
            contacts=len(edges),
            aggregate=aggregate,
            multiplicity=multiplicity,
            registered=int(registered.sum()),
        )
        if initial:
            kept = measure(poses, edges, ref, original, library)
            stats["retention"] = kept["kept"] / len(initial)
            stats["largest"] = kept["largest"]
            hits = [
                j
                for (i, j), ok in zip(edges, registered, strict=True)
                if ok and i < 32 <= j
            ]
            stats["multi"] = int((np.bincount(hits) >= 2).sum())
        frames.append(stats)
    return dict(pid=pid, replica=rep, start=start, arm=arm, frames=frames)


def summarize(out):
    rows = load(out / "results.json")
    ids = load(out / "settings.json")["ids"]
    final = {
        (r["pid"], r["replica"], r["start"], r["arm"]): r["frames"][-1] for r in rows
    }
    if len(final) != len(rows) or len(rows) != 3 * len(ids) * len(STARTS) * len(ARMS):
        raise ValueError("incomplete or duplicate runs")
    calibration = [load(out / p / "calibration.json")["models"] for p in ids]
    ratios = np.array(
        [
            [
                [m[f"{r}/{arm}"]["validation_ratio"] for arm in ("universal", "field")]
                for r in (1, 2, 3)
            ]
            for m in calibration
        ]
    )
    matched = (np.abs(ratios - 1) <= 0.2).all(axis=2)

    def values(start, arm, key):
        return np.array(
            [[final[p, r, start, arm][key] for r in (1, 2, 3)] for p in ids]
        )

    def contrast(delta, mask):
        means = np.array(
            [d[m].mean() for d, m in zip(delta, mask, strict=True) if m.any()]
        )
        if not len(means):
            return None
        boot = (
            np.random.default_rng(123).choice(means, size=(10000, len(means))).mean(1)
        )
        return dict(
            proteins=len(means),
            pairs=int(mask.sum()),
            mean=means.mean(),
            improved=int((means > 0).sum()),
            ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
        )

    summary = dict(
        validation_min_median_max=np.quantile(ratios, [0, 0.5, 1], axis=(0, 1)).tolist()
    )
    effects = {}
    for start in STARTS:
        solution = start == "solution"
        key = "contacts" if solution else "retention"
        summary[start] = {}
        for arm in ARMS:
            keys = (
                ("contacts", "aggregate", "registered")
                if solution
                else ("retention", "largest")
            )
            stats = {k: values(start, arm, k).mean() for k in keys}
            if solution:
                for k, threshold in (("multiplicity", 1), ("registered", 0)):
                    stats[f"ever_{k}"] = sum(
                        any(f[k] > threshold for f in r["frames"][1:])
                        for r in rows
                        if r["arm"] == arm and r["start"] == start
                    )
            else:
                stats["total_multi"] = int(values(start, arm, "multi").sum())
            summary[start][arm] = stats
        effects[start] = values(start, "field", key) - values(start, "universal", key)
    effects["specificity"] = effects["native"] - effects["periodic"]
    effects["native_vs_baseline"] = values("native", "field", "retention") - values(
        "native", "baseline", "retention"
    )
    effects["universal_vs_baseline"] = values(
        "native", "universal", "retention"
    ) - values("native", "baseline", "retention")
    for name, mask in (("all", np.ones_like(matched)), ("within_20_percent", matched)):
        summary[name] = {key: contrast(delta, mask) for key, delta in effects.items()}
    text = json.dumps(summary, indent=2, allow_nan=False)
    (out / "summary.json").write_text(text)
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("bin", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--samples", type=int, default=120000)
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()
    if args.analyze_only:
        summarize(args.out)
        return
    mc = args.root / "mc"
    ids = list(load(mc / "quenched-1/release.json")[0])
    args.repeat = load(mc / "repeat-site-2/fit.json")["endpoint_repeat"]
    with np.load(mc / "quenched-1/posterior.npz") as post:
        draws = post["mean"][:, None] + post["factor"] @ post["noise"][:, :3]
    args.out.mkdir()
    (args.out / "settings.json").write_text(
        json.dumps(dict(samples=args.samples, ids=ids))
    )
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(lambda p: prepare(args, p, draws), ids))
        jobs = list(product(ids, range(1, 4), STARTS, ARMS))
        rows = list(pool.map(lambda j: run(args, j), jobs))
    for pid, rep, start in product(ids, range(1, 4), STARTS):
        paths = [
            args.out
            / pid
            / str(rep)
            / arm
            / start
            / "ml"
            / str(rep)
            / "trajectory.jsonl"
            for arm in ARMS
        ]
        starts = []
        for path in paths:
            with path.open() as stream:
                starts.append(json.loads(stream.readline())["poses"])
        if any(x != starts[0] for x in starts[1:]):
            raise ValueError(f"unmatched starts: {pid}/{rep}/{start}")
    (args.out / "results.json").write_text(json.dumps(rows, allow_nan=False))
    summarize(args.out)


if __name__ == "__main__":
    main()
