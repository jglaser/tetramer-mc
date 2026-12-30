"""Paired physical and label-shuffled holdouts for negative_factorial.py."""

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import interface_mixture as mixture
import mayer
import site_loss
from negative_factorial import load, shuffle_bank
from paired_rank import recipe
from relaxed_eval import compare
from site_eval import contrasts
from stability_analysis import macro
from thermo_data import split
from virial import sample


def paired_summary(values, groups):
    estimates = {k: macro(v, groups) for k, v in values.items()}
    a, b, c, d = (estimates[k] for k in "ABCD")
    effects = {}
    for name, x in (
        ("dynamic", (b - a + d - c) / 2),
        ("shuffle", (c - a + d - b) / 2),
        ("interaction", d - c - b + a),
        ("D-A", d - a),
    ):
        boot = np.random.default_rng(123).choice(x, (10000, len(x))).mean(1)
        effects[name] = dict(
            mean=x.mean(), ci95=np.percentile(boot, [2.5, 97.5]).tolist()
        )
    return dict(means={k: v.mean() for k, v in estimates.items()}, effects=effects)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("bin", type=Path)
    ap.add_argument("run", type=Path)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    out = args.run / "heldout.json"
    if out.exists() or args.jobs < 1:
        ap.error("need fresh output and positive jobs")
    mc = args.root / "mc"
    pairs, entries, _, held = split(args.root)
    panel = args.root / "data/relaxed-test-1"
    metadata = load(panel / "panel.json")
    prior = load(mc / "surface-joint-eval-1.json")
    args.surface_sites = True
    args.site_samples = prior["samples"]
    density = prior["site_um"] * 6.02214076e-10
    ids = sorted(prior["records"])
    if (
        not metadata["test"]
        or metadata["held"] != sorted(held)
        or any(entries[p]["c30"] not in held for p in metadata["records"])
    ):
        raise ValueError("mismatched holdout")
    models = {k: load(args.run / f"{k}.json") for k in "ABCD"}
    models["B1"] = load(mc / "geometry-B1/fit.json")
    rows = {}
    for pid, info in metadata["records"].items():
        if info:
            with np.load(panel / f"{pid}.npz") as data:
                rows[pid] = data["counts"]
    test = [
        tuple(dict(r, n_pairs=rows[r["id"]].sum()) for r in pair)
        for pair in pairs
        if all(r["id"] in rows for r in pair)
    ]
    rank = mixture.rank_data(mayer.design(test, rows))
    accuracy = {}
    for name, model in models.items():
        delta = mixture.scores(np.array(model["mined"]), rank)[0].reshape(-1, 2)
        accuracy[name] = ((delta < 0) + 0.5 * (delta == 0)).mean(1)

    shuffles = {
        pid: shuffle_bank(
            load(mc / "stability-2" / pid / "shape.json"),
            metadata["records"][pid],
            rows[pid],
            int(pid, 36) + 2**32,
        )
        for pid in ids
    }

    def evaluate(item):
        i, pid = item
        src = mc / "stability-2" / pid
        chem = load(src / "endpoint.json")
        cond = np.array(recipe(entries[pid]))
        info = metadata["records"][pid]
        x, width = shuffles[pid]
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            shutil.copy(src / "shape.json", folder)
            shutil.copy(src / "endpoint.json", folder / "raw.json")
            poses = sample(
                args, folder, 71000 + list(rows).index(pid), 30000, 0, pair_basis=True
            )
            sites = [
                site_loss.bank(
                    args, folder, pid, info, chem, 92000 + 2 * i + j, pair_basis=True
                )
                for j in range(2)
            ]
        result = {}
        for name, model in models.items():
            coeff = mixture.coefficients(np.array(model["mined"]), cond)
            values = compare(rows[pid], poses["pair_counts"], coeff)
            scores = (x @ coeff).reshape(-1, width)
            gap = scores[:, :1] - scores[:, 1:]
            values["shuffle_auc"] = ((gap > 0) + 0.5 * (gap == 0)).mean()
            blocks = []
            for j, bank in enumerate(sites):
                loss, _, stats = site_loss.occupancy(
                    np.array(model["junction"]),
                    site_loss.reweight(bank, coeff)[0],
                    density,
                )
                if name == "A":
                    np.testing.assert_allclose(
                        loss,
                        prior["records"][pid]["blocks"][j]["fit"]["loss"],
                        atol=1e-8,
                    )
                blocks.append(dict(loss=loss, **stats))
            result[name] = dict(**values, blocks=blocks)
        return pid, result

    with ThreadPoolExecutor(args.jobs) as pool:
        records = dict(pool.map(evaluate, enumerate(ids)))
    summary = dict(
        accuracy=paired_summary(accuracy, np.array([a["c30"] for a, b in test]))
    )
    for field in ("auc", "matched_auc", "single_share", "shuffle_auc"):
        for cls in ("all", "salt", "polymer"):
            use = [
                p
                for p in ids
                if (cls == "all" or entries[p]["cls"] == cls)
                and records[p]["A"][field] is not None
            ]
            summary[f"{field}_{cls}"] = paired_summary(
                {k: np.array([records[p][k][field] for p in use]) for k in models},
                np.array([entries[p]["c30"] for p in use]),
            )
    for key in "BCD":
        summary[f"sites_{key}-A"] = contrasts(
            {
                p: dict(
                    cluster=entries[p]["c30"],
                    blocks=[
                        dict(
                            baseline=records[p]["A"]["blocks"][j],
                            fit=records[p][key]["blocks"][j],
                        )
                        for j in range(2)
                    ],
                )
                for p in ids
            }
        )
    out.write_text(
        json.dumps(dict(summary=summary, records=records), indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
