"""Joint neighboring-cell selection and a crossed quenched-field release experiment."""

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from aeolotopic import calibrate, dilute_poses
from endpoint_mc import atom_type
from gp_order import frames, network
from importance_b2 import score
from packing_selection import candidate_bank
from quenched import load
from relaxed_data import TYPES
from stability_analysis import matches, measure, relative, templates
from stability_screen import simulate
from thermal_selection import (
    ANGLE,
    RADIUS,
    cells,
    free_energy,
    pair_scores,
    parameters,
    transform,
)

ARMS = ("universal", "a", "b")


def dimers(ref, xyz, radii, types, models, moves):
    t, rot, _ = moves
    single, external = cells(
        ref, xyz, radii, types, models, t, rot, exclude_partner=True
    )
    left, right = np.split(t, 2)
    ra, rb = np.split(rot, 2)
    n = len(left)
    edges = np.asarray(ref["edges"])
    shifts = relative(ref["poses"], edges)[0]
    # Orient each translation class consistently for common random numbers.
    flip = shifts[np.arange(len(edges)), abs(shifts).argmax(1)] < 0
    shifts[flip] *= -1
    edges = edges.copy()
    edges[flip] = edges[flip, ::-1]
    values, inv = np.unique(shifts.round(9), axis=0, return_inverse=True)
    joint = np.empty((n, len(models), len(edges)))
    reach = 4 + 2 * RADIUS + 4 * np.linalg.norm(xyz, axis=1).max() * np.sin(ANGLE / 2)
    tree = cKDTree(xyz)
    for k, shift in enumerate(values):
        pairs = tree.sparse_distance_matrix(
            cKDTree(xyz + shift), reach, output_type="coo_matrix"
        )
        i, j = pairs.row, pairs.col
        energy = np.empty((n, len(models)))
        for start in range(0, n, 512):
            s = slice(start, start + 512)
            dx = xyz[i] @ ra[s].transpose(0, 2, 1) - xyz[j] @ rb[s].transpose(0, 2, 1)
            dx += (left[s] - right[s] - shift)[:, None, :]
            energy[s] = pair_scores(
                types, models, i, j, np.einsum("nka,nka->nk", dx, dx), radii
            )
        for h in np.flatnonzero(inv == k):
            a, b = edges[h]
            joint[:, :, h] = energy + external(a, b)[:n] + external(b, a)[n:]
    return single, joint


def cover(single, joint, weights, degree):
    # Complete the sixfold site cover with singletons at the free surface.
    wa, wb = np.split(weights, 2)
    pair, ess = free_energy(joint, wa + wb)
    boundary = np.repeat(np.arange(len(degree)), 6 - degree)
    surface, _ = free_energy(single[:, :, boundary], weights)
    return (pair + surface) / 6, ess.min(axis=1)


def geometry(shape):
    xyz = np.array([a["center"] for a in shape["atoms"]])
    radii = np.array([a["radius"] for a in shape["atoms"]])
    types = np.array(
        [TYPES.index(atom_type(res, name)) for res, _, name in shape["atom_names"]]
    )
    return xyz, radii, types


def verify_choices(job):
    """Independently rescore only the three released packings, without reselection."""
    out, pid = job
    folder = out / pid
    geom = geometry(load(folder / "universal/shape.json"))
    models = [parameters(load(folder / a / "endpoint.json")) for a in ARMS]
    results = {}
    for arm in ARMS:
        ref = load(folder / arm / "reference.json")
        degree = np.bincount(np.ravel(ref["edges"]))
        singles, pairs, weights = [], [], []
        for seed in range(2101, 2105):
            u = qmc.Sobol(14, scramble=True, seed=seed).random_base2(13)
            moves = transform(np.vstack(np.split(u, 2, axis=1)))
            single, pair = dimers(ref, *geom, models, moves)
            singles.append(np.stack(np.split(single, 2)))
            pairs.append(pair)
            weights.append(np.stack(np.split(moves[2], 2)))
        w = np.concatenate(weights, axis=1).ravel()
        single = np.concatenate(singles, axis=1).reshape(-1, len(models), len(degree))
        f, ess = cover(single, np.concatenate(pairs), w, degree)
        results[arm] = dict(
            joint=f.tolist(),
            single=free_energy(single, w)[0].tolist(),
            min_ess=ess.tolist(),
        )
    (folder / "verification.json").write_text(json.dumps(results, allow_nan=False))


def prepare(job):
    args, pid = job
    src = args.source / pid / "1"
    out = args.out / pid
    out.mkdir()
    shape = load(src / "universal/shape.json")
    xyz, radii, types = geometry(shape)
    common = load(src / "universal/endpoint.json")
    seed = int(pid, 36)
    samples = load(args.source / "settings.json")["samples"]
    _, t, rot = dilute_poses(shape, seed, samples)
    binary = args.bin / "endpoint-virial"
    _, (kind, base) = score(binary, src / "baseline", t, rot)
    ids = np.flatnonzero(kind == 1)
    fit = ids < samples // 2
    models, calibration = [], {}
    for i, arm in enumerate(ARMS):
        folder = out / arm
        folder.mkdir()
        shutil.copy(src / "universal/shape.json", folder)
        model = dict(common, interface_offset=0.0)
        if i:
            model["interface_field"] = (
                np.random.default_rng([seed, 851, i]).standard_normal(len(xyz)).tolist()
            )
        path = folder / "endpoint.json"
        path.write_text(json.dumps(model))
        _, (hit, trial) = score(binary, folder, t[ids], rot[ids])
        if not np.all(hit == 1):
            raise ValueError("dilute contact support changed")
        calibration[arm] = calibrate(base[ids], trial, fit)
        model["interface_offset"] = calibration[arm]["offset"]
        if not i:
            np.testing.assert_allclose(
                model["interface_offset"], common["interface_offset"]
            )
        path.write_text(json.dumps(model))
        models.append(parameters(model))
    bank, _ = candidate_bank(shape, pid, 64)
    degree = np.bincount(np.ravel(bank[0]["edges"]))
    blocks = [
        qmc.Sobol(14, scramble=True, seed=s).random_base2(args.power)
        for s in (1041, 1042)
    ]
    u = np.concatenate(blocks)
    moves = transform(np.vstack(np.split(u, 2, axis=1)))
    # Insert a static pose at the start of each endpoint's sample array.
    t, rot, w = moves
    n = len(u)
    moves = (
        np.insert(t, [0, n], 0, axis=0),
        np.insert(rot, [0, n], np.eye(3)[None], axis=0),
        w,
    )
    scores, halves, minimum, static = [], [], [], []
    for ref in bank:
        single, joint = dimers(ref, xyz, radii, types, models, moves)
        static.append(single[0].sum(axis=1))
        check = (joint[0].sum(axis=1) + single[0] @ (6 - degree)) / 6
        np.testing.assert_allclose(check, static[-1], atol=1e-7)
        single = np.delete(single, [0, n + 1], axis=0)
        joint = joint[1:]
        f, ess = cover(single, joint, w, degree)
        scores.append(f)
        minimum.append(ess)
        halves.append(
            [
                cover(single[np.r_[s, s + n]], joint[s], w[np.r_[s, s + n]], degree)[0]
                for s in np.split(np.arange(n), 2)
            ]
        )
    axes = np.array([templates(ref)[0][:3] for ref in bank])
    for i, arm in enumerate(ARMS):
        _, (hit, e) = score(
            binary, out / arm, axes.reshape(-1, 3), Rotation.identity(3 * len(bank))
        )
        if not np.all(hit == 1):
            raise ValueError("missing static lattice contact")
        np.testing.assert_allclose(
            e.reshape(-1, 3) @ [20, 20, 23], np.array(static)[:, i], atol=1e-7
        )
        ref = bank[np.argmin(np.array(scores)[:, i])]
        (out / arm / "reference.json").write_text(json.dumps(ref))
    record = dict(
        calibration=calibration,
        scores=np.array(scores).T.tolist(),
        blocks=np.array(halves).T.tolist(),
        min_ess=np.array(minimum).T.tolist(),
        static=np.array(static).T.tolist(),
    )
    (out / "ranking.json").write_text(json.dumps(record, allow_nan=False))
    print("ranked", pid, flush=True)


def release(job):
    args, pid, selector, arm = job
    parent = args.out / pid
    name = f"{pid}/{selector}-{arm}"
    folder = args.out / name
    folder.mkdir()
    for file in ("shape.json", "endpoint.json"):
        shutil.copy(parent / arm / file, folder)
    ref = load(parent / selector / "reference.json")
    (folder / "seed.json").write_text(
        json.dumps(dict(placed_free_poses=ref["poses"], initial_surface_gap=1.5))
    )
    if simulate(args, (name, 71, "ml"), sweeps=args.sweeps):
        raise RuntimeError(name)
    run = folder / "ml/71"
    check = load(run / "final_check.json")
    np.testing.assert_allclose(
        check["chemistry_cached"], check["chemistry_recomputed"], atol=1e-7, rtol=1e-10
    )
    original, library = relative(ref["poses"], ref["edges"]), templates(ref)
    obs = []
    for t, poses, edges in frames(
        args.bin / "crystal-probe",
        folder / "shape.json",
        run / "trajectory.jsonl",
        args.sweeps,
    ):
        if t == 0 and sorted(edges) != ref["edges"]:
            raise ValueError(name)
        stats = measure(poses, edges, ref, original, library)
        x, r = relative(poses, edges)
        ok = matches(x[:, None, :], r[:, None, :], *library).any(axis=1)
        newcomers = [
            j for (i, j), v in zip(edges, ok, strict=True) if v and i < 32 <= j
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
    return dict(pid=pid, selector=selector, arm=arm, frames=obs)


def contrasts(y):
    """Rows select the packing; columns determine the release Hamiltonian."""
    matched = (y[:, 1, 1] + y[:, 2, 2]) / 2
    swapped = (y[:, 1, 2] + y[:, 2, 1]) / 2
    return dict(
        matched_minus_swapped=matched - swapped,
        matched_minus_no_field=matched - y[:, 1:, 0].mean(axis=1),
        matched_minus_universal_selection=matched - y[:, 0, 1:].mean(axis=1),
        matched_minus_universal_pipeline=matched - y[:, 0, 0],
    )


def summarize(out):
    rows = load(out / "results.json")
    ids = sorted({r["pid"] for r in rows})
    data = {(r["pid"], r["selector"], r["arm"]): r["frames"] for r in rows}
    if len(rows) != len(data) or len(data) != len(ids) * 9:
        raise ValueError("incomplete crossover")
    for p in ids:
        for selector in ARMS:
            starts = []
            for arm in ARMS:
                run = out / p / f"{selector}-{arm}" / "ml/71"
                with (run / "trajectory.jsonl").open() as stream:
                    starts.append(json.loads(next(stream))["poses"])
            if any(x != starts[0] for x in starts[1:]):
                raise ValueError(f"unpaired initial conditions: {p} {selector}")
    ranks = [load(out / p / "ranking.json") for p in ids]
    winners = np.argmin([r["scores"] for r in ranks], axis=-1)
    halves = np.argmin([r["blocks"] for r in ranks], axis=-1)
    ess = np.take_along_axis(
        np.array([r["min_ess"] for r in ranks]), winners[..., None], axis=2
    )
    ratios = [[r["calibration"][a]["validation_ratio"] for a in ARMS] for r in ranks]
    summary = dict(
        ids=ids,
        arms=ARMS,
        winners=winners.tolist(),
        different_fields=int(np.sum(winners[:, 1] != winners[:, 2])),
        block_agreement=(halves[:, :, 0] == halves[:, :, 1]).sum(0).tolist(),
        minimum_ess=np.quantile(ess, [0, 0.5, 1]).tolist(),
        validation=np.quantile(ratios, [0, 0.5, 1], axis=0).tolist(),
        growth_runs=sum(
            any(f["registered"] >= 2 for f in obs) for obs in data.values()
        ),
    )
    for p, choices in zip(ids, winners, strict=True):
        seen = {}
        for s, choice in zip(ARMS, choices, strict=True):
            for a in ARMS:
                obs = data[p, s, a]
                if seen.setdefault((choice, a), obs) != obs:
                    raise ValueError(f"identical selection did not replay: {p} {s} {a}")
    files = [out / p / "verification.json" for p in ids]
    if all(path.exists() for path in files):
        checks = [load(path) for path in files]
        joint, single, ess = [
            np.array([[v[a][key] for a in ARMS] for v in checks])
            for key in ("joint", "single", "min_ess")
        ]
        summary["verification"] = dict(
            own_wins=(joint.diagonal(axis1=1, axis2=2) <= joint.min(1) + 1e-9)
            .sum(0)
            .tolist(),
            changed=int((joint.argmin(1) != single.argmin(1)).sum()),
            joint_shift=float(np.median(joint - single) / 32),
            matching_gain=(-contrasts(joint)["matched_minus_swapped"] / 32).tolist(),
            minimum_ess=np.quantile(ess, [0, 0.5, 1]).tolist(),
        )
    indices = np.random.default_rng(123).integers(len(ids), size=(10000, len(ids)))
    for key in ("retention", "largest", "repeated"):
        y = np.array(
            [
                [[[f[key] for f in data[p, s, a]] for a in ARMS] for s in ARMS]
                for p in ids
            ]
        )
        summary[key] = dict(mean=y.mean(axis=0).tolist())
        for name, diff in contrasts(y).items():
            summary[key][name] = dict(
                estimate=diff.mean(axis=0).tolist(),
                final_by_protein=diff[:, -1].tolist(),
                ci95=np.quantile(
                    diff[:, -1][indices].mean(axis=1), [0.025, 0.975]
                ).tolist()
                if len(ids) > 1
                else None,
            )
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(summary["retention"]["matched_minus_swapped"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("bin", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--power", type=int, default=12)
    ap.add_argument("--sweeps", type=int, default=300)
    ap.add_argument("--ids", nargs="+")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--analyze-only", action="store_true")
    mode.add_argument("--verify-choices", action="store_true")
    args = ap.parse_args()
    if args.analyze_only:
        summarize(args.out)
        return
    ids = args.ids or load(args.source / "settings.json")["ids"]
    if args.verify_choices:
        with ProcessPoolExecutor(args.jobs) as pool:
            list(pool.map(verify_choices, [(args.out, p) for p in ids]))
        return
    args.out.mkdir()
    (args.out / "settings.json").write_text(json.dumps(vars(args), default=str))
    with ProcessPoolExecutor(args.jobs) as pool:
        list(pool.map(prepare, [(args, p) for p in ids]))
        rows = list(
            pool.map(
                release, [(args, p, s, a) for s in ARMS for a in ARMS for p in ids]
            )
        )
    (args.out / "results.json").write_text(json.dumps(rows, allow_nan=False))
    summarize(args.out)


if __name__ == "__main__":
    main()
