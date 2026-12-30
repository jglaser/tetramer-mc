"""Fit one four-body repeat coefficient on B1 and evaluate paired surface refills."""

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp

from interface_mixture import coefficients
from paired_rank import recipe
from site_eval import contrasts
from site_loss import bank
from stability_analysis import macro
from thermo_data import split


def evaluate(site, weight, density):
    registered, base, feature = site
    logits = base + np.log(density) + weight * feature
    reg = logsumexp(logits[registered])
    alt = logsumexp(logits[~registered])
    loss = np.logaddexp(0, np.logaddexp(reg, alt)) - reg
    return dict(
        loss=loss,
        native=np.exp(-loss),
        log_native_odds=reg,
        log_selectivity=reg - alt if np.isfinite(alt) else None,
        ess=np.exp(2 * reg - logsumexp(2 * logits[registered])),
    )


def calibrate(banks, labels, density):
    """Set the median cluster's log odds against empty + alternatives to zero."""

    def balance(w):
        odds = []
        for registered, base, feature in banks:
            logits = base + np.log(density) + w * feature
            odds.append(
                logsumexp(logits[registered])
                - np.logaddexp(0, logsumexp(logits[~registered]))
            )
        return np.median(macro(np.array(odds), labels))

    return brentq(balance, 0, 10)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("bin", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--site-samples", type=int, default=2400)
    ap.add_argument("--site-um", type=float, default=2800)
    args = ap.parse_args()
    args.surface_sites = True
    density = args.site_um * 6.02214076e-10
    mc = args.root / "mc"
    args.out.mkdir()
    _, entries, _, held = split(args.root)
    base = json.loads((mc / "geometry-B1/fit.json").read_text())
    train = base["junction_ids"]
    test = list(json.loads((mc / "stability-2/panel.json").read_text()))
    cluster = {p: entries[p]["c30"] for p in train + test}
    if (
        set(base["held"]) != held
        or set(base["train"]).intersection(held)
        or any(cluster[p] in held for p in train)
        or any(cluster[p] not in held for p in test)
    ):
        raise ValueError("unmatched split")

    def generate(ids, phase, blocks):
        panel = json.loads(
            (args.root / f"data/relaxed-{phase}-1/panel.json").read_text()
        )
        source = mc / ("surface-joint-1/train" if phase == "train" else "stability-2")

        def sample(item):
            i, pid = item
            src = source / pid
            chem = json.loads((src / "endpoint.json").read_text())
            np.testing.assert_allclose(
                np.ravel(chem["interface_weights"]),
                1
                + coefficients(np.array(base["mined"]), np.array(recipe(entries[pid]))),
            )
            np.testing.assert_allclose(
                np.r_[chem["endpoint_wedge"], chem["endpoint_orientation"]],
                base["junction"],
            )
            chem["endpoint_repeat"] = 1.0
            with TemporaryDirectory() as d:
                folder = Path(d)
                shutil.copy(src / "shape.json", folder)
                return [
                    bank(
                        args,
                        folder,
                        pid,
                        panel["records"][pid],
                        chem,
                        831000 + 2 * i + b,
                    )
                    for b in range(blocks)
                ]

        with ThreadPoolExecutor(args.jobs) as pool:
            return list(pool.map(sample, enumerate(ids)))

    banks = generate(train, "train", 1)
    labels = np.array([cluster[p] for p in train])

    weight = calibrate([s for (s,) in banks], labels, density)
    weights = dict(baseline=0.0, fit=weight)
    model = dict(endpoint_repeat=weight, train=train, args=vars(args))
    (args.out / "fit.json").write_text(json.dumps(model, default=str))
    print("endpoint_repeat", weight, flush=True)
    rows = {}
    for p, sites in zip(test, generate(test, "test", 2), strict=True):
        rows[p] = dict(
            cluster=cluster[p],
            blocks=[
                {k: evaluate(s, w, density) for k, w in weights.items()} for s in sites
            ],
        )
    report = contrasts(rows)
    print(json.dumps(report))
    (args.out / "eval.json").write_text(
        json.dumps(dict(report=report, rows=rows), allow_nan=False)
    )


if __name__ == "__main__":
    main()
