"""Registered site association volumes against a frozen fragment and ideal reservoir."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def summarize(blocks, concentration_um):
    k = np.array([block["K"] for block in blocks])
    density = concentration_um * 6.02214076e-10  # molecules/A^3
    return dict(
        blocks=blocks,
        k_mean=k.mean(),
        detach_kt=np.log(k.mean() * density),
        detach_block_range=np.log(np.array([k.min(), k.max()]) * density).tolist(),
        ess=k.sum() ** 2 / sum(b["K"] ** 2 / b["ess"] for b in blocks),
        max_share=max(b["max_share"] * b["K"] for b in blocks) / k.sum(),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("binary", type=Path)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--site", type=int, default=31)
    ap.add_argument("--samples", type=int, default=500000)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--anneal", type=int, default=0)
    ap.add_argument("--seed", type=int, default=91000)
    ap.add_argument("--concentration-um", type=float, default=2800.0)
    args = ap.parse_args()
    paths = sorted(args.root.glob("*-to-*/released"))
    if (
        not paths
        or args.blocks < 2
        or min(args.anneal, args.seed, args.site) < 0
        or min(args.samples, args.jobs, args.concentration_um) <= 0
        or args.out.exists()
    ):
        ap.error(
            "need released runs, positive settings, multiple blocks and fresh output"
        )

    def run(job):
        path, seed = job
        return json.loads(
            subprocess.check_output(
                [
                    "nice",
                    args.binary,
                    "site",
                    path,
                    str(args.site),
                    str(args.samples),
                    str(seed),
                    "--anneal",
                    str(args.anneal),
                ]
            )
        )

    jobs = [
        (path, args.seed + i * args.blocks + j)
        for i, path in enumerate(paths)
        for j in range(args.blocks)
    ]
    with ThreadPoolExecutor(args.jobs) as pool:
        data = list(pool.map(run, jobs))
    results = {}
    for i, path in enumerate(paths):
        blocks = data[i * args.blocks : (i + 1) * args.blocks]
        results[path.parent.name] = summarize(blocks, args.concentration_um)
    args.out.write_text(
        json.dumps(
            dict(concentration_um=args.concentration_um, results=results),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
