"""Direct +10 test of 6IZY ordered-branch solubility on the frozen shortlist."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from field_crossing import EPS, LOW, MODELS, low, release, rows, run, winners
from packing_scaling import interval
from quenched import load
from solubility_screen import ideal_density, saturation

PID = "6IZY"
TARGET = 10.0
RHO = 10e-12 * 6.02214076e-4


def prepare(args):
    src = args.panel / PID
    dst = args.out / PID
    picks = load(src / "candidates.json")["picks"]
    dst.mkdir(parents=True, exist_ok=True)
    for name in [
        "shape",
        *(f"cell-{i}" for i in sorted({i for v in picks.values() for i in v})),
    ]:
        path = dst / f"{name}.json"
        source = (src / path.name).resolve()
        if not path.exists():
            path.symlink_to(source)
        elif path.resolve() != source:
            raise ValueError("different panel in output directory")
    for m in MODELS:
        model = load(src / f"{m}.json")
        model["interface_offset"] -= TARGET - EPS
        path = dst / f"{m}.json"
        if path.exists() and load(path) != model:
            raise ValueError("incompatible cached chemistry")
        if not path.exists():
            path.write_text(json.dumps(model))
    return picks


def volume(out, pack):
    cell = load(out / PID / f"cell-{pack}.json")
    return np.linalg.det(cell["matrix"]) / len(cell["poses"])


def rank(args):
    table = {m: {} for m in MODELS}
    for r in rows(args.out / "rank.jsonl"):
        table[r["ham"]][r["pack"]] = r["g"][0] + RHO * volume(args.out, r["pack"])
    return {m: sorted(v, key=v.get) for m, v in table.items()}


def integrate_low(h):
    """Keep the two time halves separate for a drift check."""
    h = np.asarray(h)
    if h.shape != (len(LOW), 2) or not np.isfinite(h).all():
        raise ValueError("incomplete low-K path")
    return -np.trapezoid(h * LOW[:, None], np.log(LOW), axis=0) - LOW[0] * h[0]


def finalists(ranked, model):
    # An overlooked B1 packing can remove the crossing; keep every B1 candidate.
    return ranked[model] if model == "B1" else ranked[model][:2]


def analyze(args, ranked):
    old = winners(SimpleNamespace(out=args.panel))
    prior = load(args.panel / "crossing-final-split.json")["proteins"][PID]
    association = load(args.panel / "competitor.json")[PID]["K"]
    final = rows(args.out / "final.jsonl")
    loose = rows(args.out / "low.jsonl")
    tight = {(r["ham"], r["pack"], r["seed"]): r["g"][0] for r in final}
    weak = {(r["ham"], r["pack"], r["seed"], r["j"]): r["h"] for r in loose}
    if len(tight) != len(final) or len(weak) != len(loose):
        raise ValueError("duplicate windows")
    result = {}
    gaps = {}
    limits = {}
    for m in MODELS:
        entries = []
        limits[m] = []
        for i in finalists(ranked, m):
            v = volume(args.out, i)
            bound = np.array([tight[m, i, s] for s in range(111, 115)])
            halves = np.array(
                [
                    integrate_low([weak[m, i, s, j] for j in range(len(LOW))])
                    for s in range(121, 125)
                ]
            )
            f = bound + halves.mean(1)
            gap = f + RHO * v - np.log(RHO)
            if not entries:
                gaps[m] = gap
            degree = [r["degree"] for r in loose if r["ham"] == m and r["pack"] == i]
            stats = interval(f)
            split = bound[:, None] + halves + RHO * v - np.log(RHO)
            drift = interval(halves[:, 1] - halves[:, 0])
            sat = [
                ideal_density(stats["mean"] + d * stats["half95"], v) / 6.02214076e-16
                for d in (-1, 0, 1)
            ]
            entries.append(
                dict(
                    pack=i,
                    degree=[min(degree), max(degree)],
                    gap=interval(gap),
                    K40_gap=interval(bound + RHO * v - np.log(RHO)),
                    release_drift=drift,
                    drift_detected=bool(abs(drift["mean"]) > drift["half95"]),
                    gap_halves=interval(split),
                    saturation_pM=sat,
                )
            )
            limits[m].append(sat)
        prev = old[PID, m]
        prior_g = prior["solid"][m] + prior["low"][m][0]
        prediction = saturation(
            prior_g, volume(args.out, prev), TARGET - EPS, association
        )
        result[m] = dict(
            rank=ranked[m],
            previous=prev,
            predicted_pM=prediction["molar"] * 1e12,
            candidates=entries,
        )
    result["gain"] = {m: interval(gaps["B1"] - gaps[m]) for m in MODELS[1:]}
    # Pointwise sensitivity screen only, not a simultaneous confidence interval.
    result["screen_pM"] = [
        max(min(s[2] for s in limits[m]) for m in MODELS[1:]),
        min(s[0] for s in limits["B1"]),
    ]
    result["pair_load"] = association * np.exp(TARGET - EPS) * RHO
    (args.out / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "bin", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("stage", choices=["rank", "final", "low", "analyze"])
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    args.split = True
    args.long = 300
    picks = prepare(args)
    if args.stage == "rank":
        jobs = [(PID, i, m, 101, 80, False) for m in MODELS for i in picks[m]]
        run(args, release, jobs, "rank")
        return
    ranked = rank(args)
    if any(set(ranked[m]) != set(picks[m]) for m in MODELS):
        raise ValueError("incomplete shortlist")
    if args.stage == "analyze":
        analyze(args, ranked)
    elif args.stage == "final":
        jobs = [
            (PID, i, m, s, 100, False)
            for s in range(111, 115)
            for m in MODELS
            for i in finalists(ranked, m)
        ]
        run(args, release, jobs, "final")
    else:
        jobs = [
            (PID, i, m, s, j, False)
            for s in range(121, 125)
            for m in MODELS
            for i in finalists(ranked, m)
            for j in range(len(LOW))
        ]
        run(args, low, jobs, "low")


if __name__ == "__main__":
    main()
