"""Matched joint refinements with dynamic physical negatives and label controls."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import gemmi
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit

import interface_mixture as mixture
import joint_site
import mayer
from endpoint_mc import atom_type
from joint_diagnostic import decompose, load, replay
from relaxed_data import TYPES
from surface_reference import sasa


def permutations(labels, radii, area, rng, n):
    # C/N/O radii span 1.52-1.70 A; keep larger atoms separate.
    radius = np.where((radii >= 1.51) & (radii <= 1.71), 1.6, radii)
    exposure = np.digitize(area, [5.0, 15.0, 30.0])
    out = np.tile(labels, (n, 1))
    for r, level in set(zip(radius, exposure, strict=True)):
        ids = np.flatnonzero((radius == r) & (exposure == level) & (area > 0))
        if len(ids) > 1:
            out[:, ids] = rng.permuted(out[:, ids], axis=1)
    return out


def shuffle_bank(shape, info, expected, seed, n=32):
    xyz = np.array([a["center"] for a in shape["atoms"]])
    radii = np.array([a["radius"] for a in shape["atoms"]])
    types = np.array([TYPES.index(atom_type(r, a)) for r, _, a in shape["atom_names"]])
    labels = permutations(
        types, radii, sasa(xyz, radii), np.random.default_rng(seed), n
    )
    points = xyz @ np.array(info["rotation"]).T
    tree = cKDTree(points)
    cell = np.array(info["cell"])
    center = np.array(info["center"])
    rows = []
    for s in info["operations"]:
        op = gemmi.Op(s)
        rot = cell @ (np.array(op.rot) / op.DEN) @ np.linalg.inv(cell)
        shift = rot @ center + cell @ (np.array(op.tran) / op.DEN) - center
        d = tree.sparse_distance_matrix(
            cKDTree(points @ rot.T + shift), 4.0, output_type="coo_matrix"
        )
        i, j = d.row, d.col
        shell = (d.data > 3.5).astype(int)
        rows.append(
            [
                mixture.histogram(i, j, t[i], t[j], shell, len(TYPES))
                for t in (types, *labels)
            ]
        )
    rows = np.asarray(rows)
    np.testing.assert_array_equal(rows[:, 0], expected)
    return mixture.basis(rows.reshape(-1, rows.shape[-1])), n + 1


def shuffle_loss(w, bank, cond):
    x, width = bank
    a = mixture.coefficients(w, cond)
    z = 1 + x @ a
    scores = np.log(z).reshape(-1, width)
    gap = scores[:, 1:] - scores[:, :1]
    p = expit(gap) / gap.size
    grad = np.column_stack((-p.sum(1), p)).ravel()
    da = x.T @ (grad / z)
    return np.logaddexp(0, gap).mean(), np.outer(da * (1 + a), cond).ravel()


def pair_loss(w, d, shuffles, dynamic):
    banks = mixture.mine_banks(w, d["banks"]) if dynamic else d["banks"]
    value, grad = mixture.loss(
        w, d["rank"], d["weights"], banks, True, d["settings"]["fixed_pooling"]
    )
    if shuffles is not None:
        for mass, bank, cond in zip(
            d["masses"], shuffles, d["conditions"], strict=True
        ):
            loss, delta = shuffle_loss(w, bank, cond)
            # Match the physical ranking weight: 0.25 on the observed half of each bank.
            value += 0.125 * mass * loss
            grad += 0.125 * mass * delta
    return value, grad


def train(args):
    d = replay(
        SimpleNamespace(root=args.root, bin=args.bin, out=args.cache, jobs=args.jobs)
    )
    cfg = d["settings"]
    panel = Path(cfg["matched_panel"])
    records = load(panel / "panel.json")["records"]

    def prepare(pid):
        shape = load(args.root / "mc/surface-joint-1/train" / pid / "shape.json")
        with np.load(panel / f"{pid}.npz") as data:
            return shuffle_bank(shape, records[pid], data["counts"], int(pid, 36))

    # The small per-atom SASA operations contend heavily in a thread pool.
    print("Reconstructed physical banks", flush=True)
    shuffles = list(map(prepare, d["pids"]))
    print("Verified shuffled interfaces", flush=True)
    pair = np.array(d["prior"]["mined"])
    g = np.array(d["prior"]["junction"])
    floor = np.hypot(g[-8:], 1e-5) @ [1, 1, 1, 1, 1, 1, 4, 1] + 1e-4
    params = np.r_[np.log(np.expm1(g[:-8] + 1 - floor)), g[-8:]]
    settings = (
        cfg["site_um"] * 6.02214076e-10,
        cfg["site_weight"],
        cfg["specificity_weight"],
    )
    base = d["fit"]
    np.testing.assert_allclose(
        decompose(d, pair, g)["total"], base["joint_refinement"]["initial"], atol=1e-7
    )
    args.out.mkdir(parents=True)

    def run(label):
        dynamic = label in ("B", "D")
        shuffle = label in ("C", "D")
        if label == "A":
            w = np.asarray(base["mined"])
            junction = np.asarray(base["junction"])
            report = base["joint_refinement"]
        else:
            w, v, report = joint_site.refine(
                pair,
                params,
                cfg["joint_steps"],
                lambda w: pair_loss(w, d, shuffles if shuffle else None, dynamic),
                d["triples"],
                d["masses"],
                d["sites"],
                d["conditions"],
                settings,
            )
            junction = mayer.wedge_coefficients(v)[0]
        metrics = decompose(d, w, junction)
        total = metrics["total"]
        if dynamic:
            total += metrics["mining_rematched"] - metrics["terms"]["mining"]
        if shuffle:
            total += 0.125 * sum(
                m * shuffle_loss(w, b, c)[0]
                for m, b, c in zip(d["masses"], shuffles, d["conditions"], strict=True)
            )
        np.testing.assert_allclose(total, report["final"], atol=1e-7)
        result = dict(
            dynamic=dynamic,
            shuffle=shuffle,
            refinement=report,
            mined=w.tolist(),
            junction=junction.tolist(),
            training=metrics["means"],
            fresh_penalty=metrics["fresh_penalty"],
        )
        (args.out / f"{label}.json").write_text(
            json.dumps(result, indent=2, allow_nan=False)
        )
        print(label, report, metrics["means"]["single_share"], flush=True)

    run("A")
    with ThreadPoolExecutor(min(3, args.jobs)) as pool:
        list(pool.map(run, "BCD"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("bin", type=Path)
    ap.add_argument("cache", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    if args.jobs < 1 or args.out.exists():
        ap.error("need positive jobs and a fresh output directory")
    train(args)


if __name__ == "__main__":
    main()
