"""Paired frozen-vacancy estimates on the independent stability panel."""

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from interface_mixture import coefficients
from paired_rank import recipe
from site_loss import bank, occupancy, reweight
from stability_analysis import macro
from thermo_data import split


def contrasts(results):
    rows = list(results.values())
    groups = np.array([r["cluster"] for r in rows])

    def field(model, key):
        return np.array(
            [[b[model][key] for b in r["blocks"]] for r in rows], dtype=float
        )

    def paired(delta):
        # Require support in both blocks; never impute infinite selectivity.
        ok = np.isfinite(delta).all(axis=1)
        if not ok.any():
            return None
        d = delta[ok].mean(axis=1)
        c = macro(d, groups[ok])
        boot = np.random.default_rng(123).choice(c, (10000, len(c))).mean(axis=1)
        return dict(
            structures=len(d),
            clusters=len(c),
            mean=c.mean(),
            improved=int((d > 0).sum()),
            clusters_improved=int((c > 0).sum()),
            ci95=np.percentile(boot, [2.5, 97.5]).tolist(),
            median_block_difference=np.median(abs(delta[ok, 0] - delta[ok, 1])),
        )

    gain = field("baseline", "loss") - field("fit", "loss")
    native = field("fit", "log_native_odds") - field("baseline", "log_native_odds")
    selectivity = field("fit", "log_selectivity") - field("baseline", "log_selectivity")
    return dict(
        occupancy_gain=paired(gain),
        log_native_gain=paired(native),
        log_alternative_gain=paired(native - selectivity),
        log_selectivity_gain=paired(selectivity),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("bin", type=Path)
    ap.add_argument("fit", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--site-samples", type=int, default=2400)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    if args.out.exists() or min(args.jobs, args.site_samples) <= 0:
        ap.error("need positive settings and fresh output")
    _, entries, _, held = split(args.root)
    source = args.root / "mc/stability-2"
    records = json.loads((source / "panel.json").read_text())
    panel = json.loads((args.root / "data/relaxed-test-1/panel.json").read_text())
    base = json.loads((args.root / "mc/geometry-B1/fit.json").read_text())
    fit = json.loads((args.fit / "fit.json").read_text())
    settings = json.loads((args.fit / "args.json").read_text())
    args.surface_sites = settings.get("surface_sites", False)
    joint = bool(settings.get("joint_steps"))
    if (
        not panel["test"]
        or panel["held"] != sorted(held)
        or fit["held"] != sorted(held)
        or held.intersection(fit["train"])
        or any(entries[pid]["c30"] not in held for pid in records)
        or any(base[k] != fit[k] for k in ("types", "train", "mixture", "mayer_wedge"))
        or (not joint and base["mined"] != fit["mined"])
    ):
        raise ValueError("unmatched fit or holdout")
    density = settings["site_um"] * 6.02214076e-10

    def evaluate(item):
        i, pid = item
        src = source / pid
        chem = json.loads((src / "endpoint.json").read_text())
        cond = np.array(recipe(entries[pid]))
        np.testing.assert_allclose(
            np.asarray(chem["interface_weights"]).ravel(),
            1 + coefficients(np.asarray(base["mined"]), cond),
        )
        np.testing.assert_allclose(
            np.r_[chem["endpoint_wedge"], chem["endpoint_orientation"]],
            base["junction"],
        )
        blocks = []
        with TemporaryDirectory() as d:
            folder = Path(d)
            shutil.copy(src / "shape.json", folder)
            for j in range(2):
                sample = bank(
                    args,
                    folder,
                    pid,
                    panel["records"][pid],
                    chem,
                    92000 + 2 * i + j,
                    pair_basis=joint,
                )
                block = {}
                for key, model in [("baseline", base), ("fit", fit)]:
                    site = (
                        reweight(
                            sample, coefficients(np.asarray(model["mined"]), cond)
                        )[0]
                        if joint
                        else sample
                    )
                    loss, _, stats = occupancy(
                        np.array(model["junction"]), site, density
                    )
                    block[key] = dict(loss=loss, **stats)
                blocks.append(block)
        return pid, dict(cluster=entries[pid]["c30"], blocks=blocks)

    with ThreadPoolExecutor(args.jobs) as pool:
        results = dict(pool.map(evaluate, enumerate(sorted(records))))
    args.out.write_text(
        json.dumps(
            dict(
                samples=args.site_samples,
                site_um=settings["site_um"],
                surface_sites=args.surface_sites,
                contrasts=contrasts(results),
                records=results,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
