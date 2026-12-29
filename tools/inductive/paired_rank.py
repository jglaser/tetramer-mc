#!/usr/bin/env python3
"""Rank two observed forms under each recipe separately, holding out sequence clusters.

Usage: paired_rank.py pdbforms/table.json condcontacts output.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold


def load_pairs(table, directory):
    selected = json.loads((directory / "selection.json").read_text())
    contacts = {
        r["id"]: r for r in json.loads((directory / "contacts.json").read_text())
    }
    entries = {r["id"]: r for r in json.loads(table.read_text()) if r["id"] in contacts}
    families = defaultdict(set)
    forms = defaultdict(lambda: defaultdict(list))
    for s in selected:
        if s["id"] not in entries:
            continue
        r = entries[s["id"]]
        c = contacts[s["id"]]
        assert r["protein"] == s["protein"]
        families[r["protein"]].add(r["c30"])
        # The representative entry need not have the majority recipe of its form.
        if r["cls"] == s["cls"] and c["contact_atoms"] and c["n_res"]:
            forms[r["protein"]][r["cls"]].append({**r, **c})
    pairs = []
    for protein, classes in sorted(forms.items()):
        if len(families[protein]) != 1 or None in families[protein]:
            continue
        for a in classes["polymer"]:
            for b in classes["salt"]:
                if a["form"] != b["form"]:
                    pairs.append((a, b))
    return pairs


def features(r):
    return np.array(
        [
            r["solvent"],
            r["neighbours"],
            r["contact_atoms"] / r["n_atoms"],
            r["n_pairs"] / r["n_atoms"],
            r["carbon"] / r["contact_atoms"],
            r["apolar_pairs"] / max(1, r["n_pairs"]),
            r["salt_bridges"] / r["n_res"],
            r["like_charge"] / r["n_res"],
            r["hbonds"] / r["n_res"],
        ]
    )


def recipe(r):
    return [
        1.0,
        1.0 if r["cls"] == "polymer" else -1.0,
        (r["peg_pct"] or 0.0) / 20.0,
        r["salt_M"] / 2.0,
        ((r["pH"] if r["pH"] is not None else 7.0) - 7.0) / 2.0,
    ]


def predict(delta, conditions, groups):
    # Positive margin = observed form preferred. The second recipe targets form B.
    x = (delta[:, None, :, None] * conditions[:, :, None, :]).reshape(len(delta), 2, -1)
    x[:, 1] *= -1
    out = np.empty((len(delta), 2))
    folds = np.empty(len(delta), int)
    for fold, (tr, te) in enumerate(GroupKFold(5).split(x, groups=groups)):
        folds[te] = fold
        _, idx, counts = np.unique(groups[tr], return_inverse=True, return_counts=True)
        weights = np.repeat(1.0 / counts[idx], 2)
        train = x[tr].reshape(-1, x.shape[-1])
        scale = np.sqrt(np.average(train**2, axis=0, weights=weights))
        scale[scale == 0] = 1.0
        train /= scale
        # Both candidate orders, no intercept: swapping candidates negates the score.
        model = LogisticRegression(fit_intercept=False, max_iter=500)
        model.fit(
            np.vstack([train, -train]),
            np.repeat([1, 0], len(train)),
            sample_weight=np.tile(weights, 2) / 2,
        )
        out[te] = x[te] @ (model.coef_[0] / scale)
    return out, folds


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("table", type=Path)
    ap.add_argument("contacts", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    pairs = load_pairs(args.table, args.contacts)
    groups = np.array([a["c30"] for a, b in pairs])
    families, idx, counts = np.unique(groups, return_inverse=True, return_counts=True)
    print(
        len(pairs),
        "pairs,",
        len({a["protein"] for a, b in pairs}),
        "proteins,",
        len(families),
        "families",
    )
    delta = np.stack([features(a) - features(b) for a, b in pairs])
    conditions = np.array([[recipe(a), recipe(b)] for a, b in pairs])
    rows = [
        dict(polymer=a["id"], salt=b["id"], protein=a["protein"], c30=a["c30"])
        for a, b in pairs
    ]
    boot = np.random.default_rng(0).integers(len(families), size=(10000, len(families)))

    def macro(v):
        return np.bincount(idx, weights=v) / counts

    def interval(v):
        lo, hi = np.percentile(v[boot].mean(1), [2.5, 97.5])
        return [v.mean(), lo, hi]

    summary, accuracy = {}, {}
    for name, nf, nc in [
        ("unconditioned", 9, 1),
        ("density", 1, 5),
        ("geometry_class", 4, 2),
        ("full_class", 9, 2),
        ("geometry", 4, 5),
        ("full", 9, 5),
    ]:
        margins, folds = predict(delta[:, :nf], conditions[:, :, :nc], groups)
        for row, fold, m in zip(rows, folds, margins):
            row["fold"] = int(fold)
            row[name] = m.tolist()
        hit = (margins > 0) + 0.5 * (margins == 0)
        accuracy[name] = macro(hit.mean(1))
        summary[name] = dict(
            accuracy=interval(accuracy[name]),
            polymer=macro(hit[:, 0]).mean(),
            salt=macro(hit[:, 1]).mean(),
            both=interval(macro((margins > 0).all(1))),
        )
    summary["full_minus_geometry"] = interval(accuracy["full"] - accuracy["geometry"])
    summary["full_minus_density"] = interval(accuracy["full"] - accuracy["density"])
    summary["full_minus_class"] = interval(accuracy["full"] - accuracy["full_class"])
    summary["class_chemistry_gain"] = interval(
        accuracy["full_class"] - accuracy["geometry_class"]
    )
    print(json.dumps(summary, indent=2))
    args.output.write_text(json.dumps(dict(summary=summary, rows=rows), indent=2))


if __name__ == "__main__":
    main()
