#!/usr/bin/env python3
"""Fit a local orientation residual and compare with an existing virial.py pilot."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.spatial import cKDTree
from scipy.special import logsumexp

from endpoint_mc import surface, interface, junction, run
from virial import N_BINS, calibrate, sample, virials, wedge_weights


def bins(cos):
    return np.clip(((cos + 1) * N_BINS / 2).astype(int), 0, N_BINS - 1)


def observed(path, shape, contact_rows=None):
    """Use only training crystal operators; remove hard overlaps along each arm."""
    x = np.array([a["center"] for a in shape["atoms"]])
    radii = np.array([a["radius"] for a in shape["atoms"]])
    normals, roles = surface(shape)
    tree = cKDTree(x)
    arms = []
    with np.load(path) as d:
        center = d["X"].astype(float).mean(0)
        for r, t in zip(d["nat_R"].astype(float), d["nat_t"].astype(float)):
            v = r @ center + t - center
            for rot, arm in ((r, v), (r.T, -r.T @ v)):
                u = arm / np.linalg.norm(arm)
                y = x @ rot.T + arm
                # Retract past the outermost forbidden interval of each clashing pair.
                for _ in range(10):
                    pairs = tree.sparse_distance_matrix(
                        cKDTree(y), 4.0, output_type="coo_matrix"
                    )
                    i, j = pairs.row, pairs.col
                    deficit = (radii[i] + radii[j]) ** 2 - pairs.data**2
                    clash = deficit > 0
                    if not clash.any():
                        break
                    proj = (y[j[clash]] - x[i[clash]]) @ u
                    y += u * ((np.sqrt(proj**2 + deficit[clash]) - proj).max() + 1e-6)
                else:
                    continue
                if not pairs.nnz or any(np.linalg.norm(arm - a[0]) < 0.3 for a in arms):
                    continue
                patch, _ = interface(x, y, normals, normals @ rot.T, roles, pairs)
                arms.append((arm, u, patch))
                if contact_rows is not None:
                    contact_rows.append(pairs)
    return [(bins(a[1] @ b[1]), junction(a[2], b[2])) for a, b in combinations(arms, 2)]


def contrast(native, bank, offset, cap):
    """Condition the reference on the same center-angle bin as each positive."""
    weight = wedge_weights(bank, offset, cap)
    groups = bins(bank["strata"][2, :, 4])
    rows = []
    for k in range(N_BINS):
        pos = [x for b, x in native if b == k]
        keep = (groups == k) & (weight > 0)
        if not pos or not keep.any():
            continue
        p = weight[keep] / weight[keep].sum()
        rows.append(
            (len(pos), np.mean(pos, axis=0), bank["features"][keep, 0], np.log(p))
        )
    return rows


def fit(examples):
    # Conditional density ratio, with equal family weight and a fixed L2 penalty.
    def loss(w):
        value, grad = 0.5 * (w @ w), w.copy()
        for rows in examples:
            total = sum(n for n, *_ in rows)
            for n, obs, x, logp in rows:
                logits = logp - x @ w
                z = logsumexp(logits)
                value += n / total * (obs @ w + z)
                grad += n / total * (obs - np.exp(logits - z) @ x)
        return value, grad

    result = minimize(loss, np.zeros(8), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("baseline", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seeds", nargs="+", type=int, default=[3, 4])
    ap.add_argument("--jobs", type=int, default=4)
    opts = ap.parse_args()
    base = opts.baseline
    args = argparse.Namespace(**json.loads((base / "args.json").read_text()))
    args.bin = Path(args.bin)
    args.binary = args.bin / "morph-mc"
    root = Path(args.root)
    results = json.loads((base / "results.json").read_text())
    fit_rows = json.loads((root / "condcontacts/pair_energy.json").read_text())["rows"]
    folds = {r[k]: r["fold"] for r in fit_rows for k in ("polymer", "salt")}
    opts.out.mkdir(parents=True, exist_ok=False)
    models = {}
    with ThreadPoolExecutor(opts.jobs) as pool:
        for fold in sorted({r["fold"] for r in results.values()}):
            examples = json.loads((base / f"wedge-{fold}.json").read_text())["examples"]

            def training(item):
                i, ex = item
                pid = ex["id"]
                if folds[pid] == fold:
                    raise ValueError("held-out cluster in training set")
                folder = base / f"train-{fold}" / pid
                native = observed(
                    root / f"data/poly/npz/{pid}.npz",
                    json.loads((folder / "shape.json").read_text()),
                )
                bank = sample(args, folder, 7000 + i, 6000, 5000, orientation=True)
                offset = calibrate(bank, args.target_b2, args.cap)
                return contrast(native, bank, offset, args.cap)

            data = list(pool.map(training, enumerate(examples)))
            if not any(data):
                raise ValueError("no matched training junctions")
            w = fit(data)
            models[fold] = w
            training_counts = {
                ex["id"]: sum(row[0] for row in rows)
                for ex, rows in zip(examples, data)
            }
            (opts.out / f"orientation-{fold}.json").write_text(
                json.dumps(dict(weights=w.tolist(), training=training_counts), indent=2)
            )
            print(
                fold,
                sum(bool(t) for t in data),
                sum(training_counts.values()),
                w,
                flush=True,
            )

        summary = {}
        for name, control in results.items():
            folder = base / name
            model = json.loads((folder / "coop/endpoint.json").read_text())
            wedge = np.array(model["endpoint_wedge"])
            w = models[control["fold"]]
            offset = model["endpoint_offset"]
            bank = sample(args, folder, 900, 50000, 40000, orientation=True)
            # One unlabeled thermodynamic counterterm, not a fit to the target lattice.
            target = virials(bank, offset, args.cap, wedge)[2]
            shift = brentq(
                lambda s: virials(bank, offset, args.cap, wedge + s, w)[2] - target,
                -10,
                10,
            )
            model.update(
                endpoint_wedge=(wedge + shift).tolist(), endpoint_orientation=w.tolist()
            )

            def block(i):
                validation = sample(
                    args, folder, 300 + i, 15000, 12000, orientation=True
                )
                return virials(validation, offset, args.cap, wedge + shift, w)

            v = np.array(list(pool.map(block, range(args.blocks))))
            np.testing.assert_allclose(
                v[:, :2], np.array(control["blocks"])[:, :2], atol=1e-9
            )
            delta = v[:, 3] - np.array(control["blocks"])[:, 3]
            summary[name] = dict(
                shift=shift,
                model=model,
                blocks=v.tolist(),
                mean=v.mean(0).tolist(),
                delta_b3=delta.mean(),
                se_delta_b3=delta.std(ddof=1) / np.sqrt(len(delta)),
            )
            print(
                name,
                "shift",
                shift,
                "B3*",
                v[:, 3].mean(),
                "difference",
                delta.mean(),
                "+/-",
                summary[name]["se_delta_b3"],
                flush=True,
            )

        def simulate(job):
            name, seed = job
            cfg = argparse.Namespace(**vars(args))
            cfg.seed = seed
            shape = json.loads((base / name / "shape.json").read_text())
            return run(cfg, shape, summary[name]["model"], opts.out / name / str(seed))

        jobs = [(name, seed) for name in results for seed in opts.seeds]
        for (name, seed), value in zip(jobs, pool.map(simulate, jobs)):
            summary[name].setdefault("runs", {})[seed] = value
            print(name, seed, value, flush=True)
        (opts.out / "results.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
