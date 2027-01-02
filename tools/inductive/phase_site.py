"""Registered attachment at the edge of a 6IZY half-layer with internal phases."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from field_assembly import PACKS, geometry
from quenched import load
from site_free_energy import summarize


def estimate(rows, resample):
    k = np.array([b["K"] for b in rows])
    half_gap = abs(np.log(k[: len(k) // 2].mean() / k[len(k) // 2 :].mean()))
    if resample:
        return dict(
            attachment=-np.log(8 * 6.02214076e-10 * k.mean()),
            half_gap=half_gap,
            peak_block=k.max() / k.sum(),
            block_se=k.std(ddof=1) / np.sqrt(len(k)) / k.mean(),
        )
    stats = summarize(rows, 8.0)
    return dict(
        attachment=-stats["detach_kt"],
        ess=stats["ess"],
        peak=stats["max_share"],
        half_gap=half_gap,
        resolved=bool(
            stats["ess"] >= 50 and stats["max_share"] <= 0.1 and half_gap <= 1
        ),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("probe", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--samples", type=int, default=4000)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--anneal", type=int, default=16)
    ap.add_argument("--resample", action="store_true")
    ap.add_argument("--seed", type=int, default=730000)
    args = ap.parse_args()
    if args.blocks < 2 or args.blocks % 2:
        ap.error("need an even number of independent blocks")
    args.out.mkdir(parents=True)
    (args.out / "settings.json").write_text(json.dumps(vars(args), default=str))
    sites = list(product(PACKS, (73, 74)))
    fields = range(4101, 4105)
    for model, n in sites:
        folder = args.out / model / str(n)
        folder.mkdir(parents=True)
        poses = geometry(args.root, model)[0][:n]
        (folder / "reference.json").write_text(json.dumps(dict(poses=poses)))
        (folder / "shape.json").symlink_to((args.root / "shape.json").resolve())
        (folder / "endpoint.json").symlink_to((args.root / f"{model}.json").resolve())

    def measure(job):
        model, n, field, block = job
        folder = args.out / model / str(n)
        cmd = [
            args.probe,
            "site",
            folder,
            str(n - 1),
            str(args.samples),
            str(args.seed + n * 1000 + block),
            "--anneal",
            str(args.anneal),
            "--phase-field-seed",
            str(field),
        ]
        if args.resample:
            cmd.append("--resample")
        row = json.loads(subprocess.check_output(cmd))
        if row["degree"] != n - 71 or row["phase_field_seed"] != field:
            raise ValueError("unexpected site geometry or field")
        (folder / f"{field}-{block}.json").write_text(json.dumps(row))

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(measure, product(PACKS, (73, 74), fields, range(args.blocks))))
    results = []
    for model, n in sites:
        folder = args.out / model / str(n)
        for field in fields:
            rows = [load(folder / f"{field}-{b}.json") for b in range(args.blocks)]
            baseline = estimate(rows, args.resample)
            for i, phase in enumerate(rows[0]["phases"]):
                effect = estimate([r["phases"][i] for r in rows], args.resample)
                results.append(
                    dict(
                        model=model,
                        n=n,
                        field=field,
                        width=phase["width"],
                        baseline=baseline,
                        phase=effect,
                        shift=effect["attachment"] - baseline["attachment"],
                    )
                )
    (args.out / "summary.json").write_text(
        json.dumps(results, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
