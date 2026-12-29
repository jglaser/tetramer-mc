#!/usr/bin/env python3
"""Compare additive distance, endpoint and pair scores on the paired_rank folds."""

import argparse
import json
from collections import Counter
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from condition_contacts import one
from paired_rank import load_pairs, recipe


def extract(pairs, directory):
    entries = {r["id"]: r for pair in pairs for r in pair}
    hist = {}
    for pid, r in entries.items():
        counts = Counter()
        result = one((directory / "cif" / f"{pid}.cif.gz", pid), counts)
        if not result or "error" in result or sum(counts.values()) != r["n_pairs"]:
            raise ValueError(f"Contact mismatch for {pid}: {result}")
        hist[pid] = counts
    return hist


def design(hist, pairs):
    types = sorted(
        {t for counts in hist.values() for _, a, b in counts for t in (a, b)}
    )
    keys = [
        (s, a, b) for s in range(2) for a, b in combinations_with_replacement(types, 2)
    ]
    distance = np.eye(2)[[s for s, _, _ in keys]]
    endpoints = np.array(
        [[int(t == a) + int(t == b) for t in types] for _, a, b in keys]
    )
    unary = (distance[:, :, None] * endpoints[:, None, :]).reshape(len(keys), -1)
    # Each column maps a fitted coefficient to an unordered pair contribution.
    bases = {
        "distance": distance,
        "endpoints": np.c_[distance, unary],
        "pairs": np.c_[distance, unary, np.eye(len(keys))],
    }
    delta = np.array(
        [[hist[a["id"]][k] - hist[b["id"]][k] for k in keys] for a, b in pairs]
    )
    return keys, bases, delta


def fit(x, groups, reg):
    _, idx, counts = np.unique(groups, return_inverse=True, return_counts=True)
    weights = np.repeat(1.0 / counts[idx], 2)
    train = x.reshape(-1, x.shape[-1])
    scale = np.sqrt(np.average(train**2, axis=0, weights=weights))
    scale[scale == 0] = 1.0
    z = train / scale
    model = LogisticRegression(C=reg, fit_intercept=False, max_iter=500)
    model.fit(
        np.vstack([z, -z]),
        np.repeat([1, 0], len(z)),
        sample_weight=np.tile(weights, 2) / 2,
    )
    return model.coef_[0] / scale


def macro(v, groups):
    _, idx, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return np.bincount(idx, weights=v) / counts


def select(x, groups):
    losses = {}
    for reg in (0.0001, 0.001, 0.01, 0.1, 1.0):
        loss = np.empty(len(groups))
        for tr, va in GroupKFold(4).split(x, groups=groups):
            w = fit(x[tr], groups[tr], reg)
            loss[va] = np.logaddexp(0, -x[va] @ w).mean(1)
        losses[reg] = macro(loss, groups).mean()
    return min(losses, key=losses.get)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("table", type=Path)
    ap.add_argument("contacts", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    pairs = load_pairs(args.table, args.contacts)
    hist = extract(pairs, args.contacts)
    keys, bases, delta = design(hist, pairs)
    groups = np.array([a["c30"] for a, b in pairs])
    conditions = np.array([[recipe(a), recipe(b)] for a, b in pairs])
    rows = [dict(polymer=a["id"], salt=b["id"], c30=a["c30"]) for a, b in pairs]
    boot = np.random.default_rng(0).integers(
        len(set(groups)), size=(10000, len(set(groups)))
    )

    def interval(v):
        return [v.mean(), *np.percentile(v[boot].mean(1), [2.5, 97.5])]

    summary, scores, models = {}, {}, {}
    for name, basis in bases.items():
        x = ((delta @ basis)[:, None, :, None] * conditions[:, :, None, :]).reshape(
            len(pairs), 2, -1
        )
        x[:, 1] *= -1
        margins = np.empty((len(pairs), 2))
        models[name] = []
        for fold, (tr, te) in enumerate(GroupKFold(5).split(x, groups=groups)):
            reg = select(x[tr], groups[tr])
            w = fit(x[tr], groups[tr], reg)
            margins[te] = x[te] @ w
            # Lower energy is preferred. Export one score per shell, type pair and recipe term.
            energy = -basis @ w.reshape(len(basis.T), -1)
            models[name].append(dict(fold=fold, C=reg, energy=energy.tolist()))
            for i in te:
                rows[i]["fold"] = fold
                rows[i][name] = margins[i].tolist()
        hits = (margins > 0) + 0.5 * (margins == 0)
        scores[name] = macro(hits.mean(1), groups)
        summary[name] = dict(
            accuracy=interval(scores[name]),
            both=interval(macro((margins > 0).all(1), groups)),
            log_loss=macro(np.logaddexp(0, -margins).mean(1), groups).mean(),
        )
    for a, b in (
        ("pairs", "distance"),
        ("pairs", "endpoints"),
        ("endpoints", "distance"),
    ):
        summary[f"{a}_minus_{b}"] = interval(scores[a] - scores[b])
    print(json.dumps(summary, indent=2))
    args.output.write_text(
        json.dumps(dict(summary=summary, keys=keys, models=models, rows=rows), indent=2)
    )


if __name__ == "__main__":
    main()
