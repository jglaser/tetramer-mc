"""Contrastive Laplace GP on frozen B1, with one shared draw per MC trajectory."""

import argparse
import json
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, vstack
from scipy.special import expit, logsumexp

from interface_mixture import basis, coefficients
from paired_rank import recipe
from repeat_release import final
from site_loss import bank, pose_weights
from stability_screen import simulate
from thermo_data import split


def load(path):
    return json.loads(path.read_text())


def laplace(x, offset, mass):
    """Unit normal prior. Rows are native minus decoy log-weight features."""

    def objective(w):
        gap = offset + x @ w
        loss = mass @ np.logaddexp(0, -gap) + 0.5 * (w @ w)
        return loss, w - x.T @ (mass * expit(-gap))

    fit = minimize(
        objective,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-13},
    )
    if not fit.success or np.max(np.abs(fit.jac)) > 1e-4:
        raise RuntimeError(fit.message)
    p = expit(offset + x @ fit.x)
    curvature = mass * p * (1 - p)
    precision = np.eye(x.shape[1]) + (x.T @ x.multiply(curvature[:, None])).toarray()
    lower = np.linalg.cholesky(precision)
    return fit.x, solve_triangular(lower, np.eye(len(lower)), lower=True).T


def train(root, fit, entries):
    ids = fit["junction_ids"]
    sizes = Counter(entries[p]["c30"] for p in ids)
    rows, offsets, masses = [], [], []
    for pid in ids:
        with np.load(root / f"data/relaxed-train-1/{pid}.npz") as d:
            pos = basis(d["counts"])
        with np.load(root / f"mc/mixture-expanded-1/train/{pid}/interfaces.npz") as d:
            neg = basis(d["counts"])
        a = coefficients(np.asarray(fit["mined"]), np.asarray(recipe(entries[pid])))
        hard = np.argsort(-(neg @ a), kind="stable")[:32]
        i, j = np.indices((pos.shape[0], len(hard))).reshape(2, -1)
        rows.append(pos[i] - neg[hard[j]])
        offsets.append(np.log1p(pos @ a)[i] - np.log1p(neg @ a)[hard[j]])
        # The mined alternatives are not independent observations.
        masses.extend([1 / (len(hard) * sizes[entries[pid]["c30"]])] * len(i))
    x = vstack(rows, format="csr")
    mean, factor = laplace(x, np.concatenate(offsets), np.asarray(masses))
    return mean, factor, x.shape[0], len(sizes)


def occupancy(logits, native):
    """Normalize each column separately, including the empty state."""
    return np.exp(
        logsumexp(logits[native], axis=0) - np.logaddexp(0, logsumexp(logits, axis=0))
    )


def predict(base, native, features, mean, factor, noise):
    center = base + features @ mean
    white = features @ factor
    shift = white @ noise
    draws = occupancy(center[:, None] + shift, native)
    thermal = np.mean(draws * (1 - draws))
    disorder = draws.var()
    np.testing.assert_allclose(thermal + disorder, draws.mean() * (1 - draws.mean()))

    def odds(logits):
        return logsumexp(logits[native]) - logsumexp(logits[~native])

    return dict(
        baseline=occupancy(base, native),
        mean=occupancy(center, native),
        quenched=draws.mean(),
        centered_control=occupancy(base[:, None] + shift, native).mean(),
        thermal=thermal,
        disorder=disorder,
        binding_shift=logsumexp(center[native]) - logsumexp(base[native]),
        selectivity_shift=None if native.all() else odds(center) - odds(base),
        above_half=np.mean(draws > 0.5),
        annealed=occupancy(center + 0.5 * np.sum(white**2, axis=1), native),
    )


def site(args, item, mean, factor, noise):
    i, pid, info = item
    src = args.root / "mc/stability-2" / pid
    chem = load(src / "endpoint.json")
    g = np.r_[chem["endpoint_wedge"], chem["endpoint_orientation"]]
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        shutil.copy(src / "shape.json", folder)
        result = []
        for b in range(2):
            raw, rows, phi, _ = bank(
                args, folder, pid, info, chem, 831000 + 2 * i + b, pair_basis=True
            )
            native, logits, *_ = pose_weights(g, raw)
            incidence = csr_matrix(
                (np.ones(len(rows)), (rows, np.arange(len(rows)))),
                shape=(len(native), len(rows)),
            )
            result.append(
                predict(
                    logits + np.log(2800 * 6.02214076e-10),
                    native,
                    incidence @ phi,
                    mean,
                    factor,
                    noise,
                )
            )
        return result


def release(args, job):
    pid, rep, arm, w = job
    src = args.root / "mc/stability-2" / pid
    out = args.out / arm / str(rep)
    folder = out / pid
    folder.mkdir(parents=True)
    for name in ("shape.json", "seed.json"):
        shutil.copy(src / name, folder)
    chem = load(src / "endpoint.json")
    chem["interface_residual"] = w.reshape(6, -1).tolist()
    (folder / "endpoint.json").write_text(json.dumps(chem))
    if simulate(argparse.Namespace(bin=args.bin, out=out), (pid, rep, "ml")):
        raise RuntimeError(job[:3])
    seed = load(src / "reference.json")
    start, stats = final(
        args.bin / "crystal-probe", folder, folder / "ml" / str(rep), seed
    )
    with (src / "ml" / str(rep) / "trajectory.jsonl").open() as stream:
        if start != json.loads(stream.readline())["poses"]:
            raise ValueError("unmatched initial poses")
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("bin", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--release", action="store_true")
    args = ap.parse_args()
    args.surface_sites = True
    args.site_samples = 2400
    mc = args.root / "mc"
    _, entries, _, held = split(args.root)
    fit = load(mc / "geometry-B1/fit.json")
    test = list(load(mc / "stability-2/panel.json"))
    if (
        set(fit["held"]) != held
        or set(fit["train"]).intersection(held)
        or any(entries[p]["c30"] in held for p in fit["junction_ids"])
        or any(entries[p]["c30"] not in held for p in test)
    ):
        raise ValueError("unmatched split")
    args.out.mkdir()
    mean, factor, pairs, clusters = train(args.root, fit, entries)
    noise = np.random.default_rng(91473).standard_normal((len(mean), 256))
    np.savez(
        args.out / "posterior.npz",
        mean=mean,
        factor=factor,
        noise=noise,
        train=fit["junction_ids"],
    )
    print(len(fit["junction_ids"]), clusters, pairs, len(mean), flush=True)
    panel = load(args.root / "data/relaxed-test-1/panel.json")["records"]
    with ThreadPoolExecutor(args.jobs) as pool:
        work = [(i, p, panel[p]) for i, p in enumerate(test)]
        sites = dict(
            zip(
                test,
                pool.map(lambda j: site(args, j, mean, factor, noise), work),
                strict=True,
            )
        )
        reference = load(mc / "repeat-site-2/eval.json")["rows"]
        for p, blocks in sites.items():
            for block, ref in zip(blocks, reference[p]["blocks"], strict=True):
                np.testing.assert_allclose(
                    block["baseline"], ref["baseline"]["native"], rtol=1e-9, atol=0
                )
                block["repeat"] = ref["fit"]["native"]
        (args.out / "sites.json").write_text(json.dumps(sites, allow_nan=False))
        if not args.release:
            return
        controls = [
            load(mc / f"repeat-site-2/replica-{r}/release.json") for r in (1, 2, 3)
        ]
        jobs = []
        for r, control in enumerate(controls, 1):
            draw = mean + factor @ noise[:, r - 1]
            for p in control:
                if p not in test:
                    raise ValueError(p)
                jobs.extend([(p, r, "mean", mean), (p, r, "quenched", draw)])
        for (p, r, arm, _), stats in zip(
            jobs, pool.map(lambda j: release(args, j), jobs), strict=True
        ):
            controls[r - 1][p][arm] = stats
        (args.out / "release.json").write_text(json.dumps(controls, allow_nan=False))


if __name__ == "__main__":
    main()
