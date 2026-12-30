"""Independent discovery trajectories and disjoint P1 prefixes for the cycle test."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from pathlib import Path

import numpy as np
from scipy.stats import t

from cycle_selection import PER_SOURCE
from quenched import load
from reselection import MODELS, check_starts, launch, paired

SEEDS = (404, 405)


def discover(args):
    ids = load(args.source / "settings.json")["ids"]
    ids.sort(key=lambda p: -(args.source / p / "zero/shape.json").stat().st_size)
    with ThreadPoolExecutor(args.jobs) as pool:
        jobs = []
        for p in ids:
            bank = load(args.runs / p / "crystals.json")
            for k, seed in enumerate(SEEDS, start=1):
                folder = args.out / str(seed) / p
                folder.mkdir(parents=True, exist_ok=True)
                n = PER_SOURCE * len(MODELS)
                subset = bank[n * k : n * (k + 1)]
                if len(subset) != n:
                    raise ValueError(f"short crystal bank for {p}")
                (folder / "crystals.json").write_text(json.dumps(subset))
                run = copy(args)
                run.out = args.out / str(seed)
                for m in MODELS:
                    jobs.append(pool.submit(launch, run, p, m, f"solution/{m}", seed))
        for job in jobs:
            job.result()
    for seed in SEEDS:
        for p in ids:
            check_starts(args.out / str(seed) / p / "solution", seed)


def interval(values):
    x = np.asarray(values, dtype=float)
    result = dict(n=len(x), mean=x.mean(), positive=int((x > 0).sum()))
    if len(x) > 1:
        se = x.std(ddof=1) / np.sqrt(len(x))
        half = t.ppf(0.975, len(x) - 1) * se
        result.update(
            se=se, ci95=[x.mean() - half, x.mean() + half], bootstrap=paired(x)["ci95"]
        )
    return result


def combine(banks):
    """Give each protein one vote even when only one run yielded a cyclic cut."""
    ids = sorted(set().union(*banks))
    if not ids:
        return None
    by_protein = {p: np.mean([b[p] for b in banks if p in b]) for p in ids}
    return dict(**interval(list(by_protein.values())), by_protein=by_protein)


def endpoints(summary):
    result = {}
    for e, rank in (("8", 1), ("9", 2)):
        if e not in summary:
            continue
        s = summary[e]

        interactions = np.asarray(s["interaction"]["by_protein"])
        result[f"I{rank}"] = dict(zip(s["ids"], interactions[:, rank - 1], strict=True))
        result[f"gain{rank}"] = dict(
            zip(s["ids"], np.asarray(s["gain"]["by_protein"])[:, rank], strict=True)
        )
        if rank == 2:
            result["second_increment"] = dict(
                zip(
                    s["ids"],
                    np.diff(interactions, axis=1).ravel(),
                    strict=True,
                )
            )
    return result


def summarize(args):
    result = {}
    folders = [args.original, *(args.out / str(seed) / "cycles" for seed in SEEDS)]
    for file in ("summary.json", "siblings-summary.json"):
        banks = [endpoints(load(folder / file)) for folder in folders]
        table = {}
        for key in sorted(set().union(*banks)):
            original, a, b = [bank.get(key, {}) for bank in banks]
            common = sorted(original.keys() & a.keys() & b.keys())
            both = sorted(a.keys() & b.keys())
            table[key] = dict(
                original=combine([original]),
                fresh=combine([a, b]),
                each=[combine([x]) for x in (a, b)],
                all_banks=combine([original, a, b]),
                common_original=combine([{p: original[p] for p in common}]),
                common_fresh=combine([{p: (a[p] + b[p]) / 2 for p in common}]),
                paired_runs=len(both),
                rms_difference=np.sqrt(np.mean([(a[p] - b[p]) ** 2 for p in both]))
                if both
                else None,
            )
        result[file] = table
    (args.out / "intervals.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "runs", "bin", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument(
        "--original",
        type=Path,
        help="Summarize finished banks against this original cycle directory.",
    )
    args = ap.parse_args()
    if args.original:
        summarize(args)
    else:
        discover(args)


if __name__ == "__main__":
    main()
