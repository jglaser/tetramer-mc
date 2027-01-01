"""Screen fixed ordered branches for dilute coexistence, not aggregate stability."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.special import logsumexp

from field_crossing import EPS, MODELS, PRESSURE, SIGMA, rows, winners
from packing_scaling import bank, field, interval
from quenched import load


def saturation(g, volume, delta, association):
    """Undo the original pressure work. Assume three intact bonds and ideal p=rho."""
    f = g - PRESSURE * volume - 3 * delta
    rho = ideal_density(f, volume)
    return dict(
        rho=rho,
        molar=rho / 6.02214076e-4,
        pair_load=rho * association * np.exp(delta),
    )


def ideal_density(f, volume):
    """Dilute solution of log(rho) = F/N + rho V/N in inverse cubic angstroms."""
    if f + np.log(volume) >= -1:
        raise ValueError("no dilute ideal-pressure root")
    rho = np.exp(f)
    for _ in range(100):
        new = np.exp(f + rho * volume)
        if abs(new - rho) < 1e-12 * rho:
            return new
        rho = new
    raise ValueError("ideal-pressure root did not converge")


def calibration(path, pid, offset):
    cfg = load(path / "settings.json")
    start = cfg.get("dilute_start", 0)
    stop = start + cfg["dilute_chunks"]
    files = {
        p.stem for p in (path / pid).glob("dilute-*.npz") if not p.stem.endswith("-h")
    }
    if files != {f"dilute-{i}" for i in range(start, stop)}:
        raise ValueError("unexpected dilute chunks")
    data, h = bank(path, pid, "dilute")
    scores = h @ np.stack([field(pid, i, h.shape[1]) for i in range(2)], axis=1)
    base = -data["energy"]
    work = base[:, None] + SIGMA * scores

    def fit(s):
        return logsumexp(work[s], axis=0) - logsumexp(base[s])

    logw = work - logsumexp(work, axis=0)
    return dict(
        ratio=np.exp(fit(slice(None)) - offset).tolist(),
        split_ratio=np.exp(fit(slice(1, None, 2)) - fit(slice(None, None, 2))).tolist(),
        effective_contacts=np.exp(-logsumexp(2 * logw, axis=0)).tolist(),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "bank", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--holdout", type=Path)
    ap.add_argument("--eps", type=float, default=10.0)
    args = ap.parse_args()
    root = args.panel
    win = winners(SimpleNamespace(out=root))
    panel = load(root / "crossing-final-split.json")["proteins"]
    comp = load(root / "competitor.json")
    degrees = {}
    for row in rows(root / "low.jsonl"):
        if not row["displaced"]:
            key = row["pid"], row["ham"]
            if win[key] != row["pack"]:
                raise ValueError("stale release")
            degrees.setdefault(key, []).append(row["degree"])
    cfg = load(args.bank / "settings.json")
    hold = load(args.holdout / "settings.json") if args.holdout else None
    if (
        hold
        and hold["dilute_start"] < cfg.get("dilute_start", 0) + cfg["dilute_chunks"]
    ):
        raise ValueError("holdout must follow calibration chunks")
    results = {}
    gains = []
    for pid, r in panel.items():
        offset = load(root / pid / "candidates.json")["offset"]
        report = dict(calibration=calibration(args.bank, pid, offset), ordered={})
        np.testing.assert_allclose(
            report["calibration"]["ratio"], 1.0, atol=1e-10, rtol=0
        )
        if hold and pid in hold["ids"]:
            report["holdout"] = calibration(args.holdout, pid, offset)
        for model in MODELS:
            key = pid, model
            cell = load(root / pid / f"cell-{win[key]}.json")
            volume = np.linalg.det(cell["matrix"]) / len(cell["poses"])
            g = r["solid"][model] + r["low"][model][0]
            d = degrees[key]
            report["ordered"][model] = dict(
                degree_range=[min(d), max(d)],
                **saturation(g, volume, args.eps - EPS, comp[pid]["K"]),
            )
        b, *fields = [report["ordered"][m] for m in MODELS]
        report["log_gain"] = [np.log(b["rho"] / f["rho"]) for f in fields]
        report["six_contact"] = all(
            max(abs(x - 6) for x in a["degree_range"]) < 0.01 for a in [b, *fields]
        )
        results[pid] = report
        if report["six_contact"]:
            gains.append(np.mean(report["log_gain"]))
    result = dict(eps=args.eps, proteins=results, six_contact_gain=interval(gains))
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
