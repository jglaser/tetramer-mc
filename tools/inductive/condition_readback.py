#!/usr/bin/env python3
"""Given two crystal forms of one protein, one polymer-grown and one salt-grown, how well can
the precipitant be read back from the lattices? (input: condition_contacts.py compute)

Logistic regression on differences of lattice features between the two forms, with the order
of each pair randomised; 5-fold cross-validation grouped by protein, repeated 5 times.

  condition_readback.py OUT_DIR
"""
import json
import sys
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

FEAT = {
    "solvent fraction": lambda r: r["solvent"],
    "contact atoms per 100 atoms": lambda r: 100 * r["contact_atoms"] / r["n_atoms"],
    "neighbouring molecules": lambda r: r["neighbours"],
    "carbon share of contact atoms": lambda r: r["carbon"] / r["contact_atoms"],
    "apolar share of contact pairs": lambda r: r["apolar_pairs"] / max(r["n_pairs"], 1),
    "salt bridges per 100 residues": lambda r: 100 * r["salt_bridges"] / r["n_res"],
    "like-charge pairs per 100 residues": lambda r: 100 * r["like_charge"] / r["n_res"],
}


def main():
    d = sys.argv[1].rstrip("/") + "/"
    sel = json.load(open(d + "selection.json"))
    con = {r["id"]: r for r in json.load(open(d + "contacts.json"))}
    byp = defaultdict(lambda: defaultdict(list))
    for s in sel:
        if s["id"] in con and con[s["id"]]["contact_atoms"] > 0:
            byp[s["protein"]][s["cls"]].append({**s, **con[s["id"]]})
    rng = np.random.default_rng(0)
    X, y, g = [], [], []
    for p, v in byp.items():
        for a in v.get("polymer", []):
            for b in v.get("salt", []):
                sgn = rng.choice([-1, 1])
                X.append(sgn * np.array([f(a) - f(b) for f in FEAT.values()]))
                y.append(int(sgn > 0))
                g.append(p)
    X, y, g = np.array(X), np.array(y), np.array(g)
    X = X / X.std(0)
    print(f"{len(y)} form pairs, {len(set(g))} proteins; chance 0.500")

    def cv(cols, label):
        acc = []
        for rep in range(5):
            perm = np.random.default_rng(rep).permutation(len(y))
            for tr, te in GroupKFold(5).split(X[perm], y[perm], g[perm]):
                m = LogisticRegression(fit_intercept=False).fit(X[perm][tr][:, cols], y[perm][tr])
                acc.append(m.score(X[perm][te][:, cols], y[perm][te]))
        print(f"  {label:40s} accuracy {np.mean(acc):.3f}")

    names = list(FEAT)
    for i, n in enumerate(names):
        cv([i], n + " alone")
    cv(list(range(1, len(names))), "contact features without density")
    cv(list(range(len(names))), "all features")
    m = LogisticRegression(fit_intercept=False).fit(X, y)
    print("  standardised weights (positive = more in the polymer-grown form):")
    for n, c in zip(names, m.coef_[0]):
        print(f"    {n:38s} {c:+.2f}")


if __name__ == "__main__":
    main()
