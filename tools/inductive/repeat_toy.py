"""Exact chain toy: one contact type repeated forever versus a constrained aggregate.

m contact types carry calibrated weights R = exp(sigma y) / mean, y standard normal.
The aggregate is a chain in which each type has k allowed successors; its free
energy per contact is the log Perron eigenvalue of the weighted successor table.
The crystal repeats the best of K self-compatible types. No sampling is involved.
"""

import argparse
import json

import numpy as np


def perron(a):
    v, old = np.ones(len(a)), 0.0
    for _ in range(100000):
        v = a @ v
        new = np.log(v.sum())
        v /= v.sum()
        if abs(new - old) < 1e-12:
            break
        old = new
    return new


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--types", type=int, default=1500)
    ap.add_argument("--packings", type=int, default=150)
    ap.add_argument("--successors", type=int, nargs="+", default=[1500, 150, 15, 3])
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.5, 1, 1.5, 2, 2.5, 3])
    ap.add_argument("--fields", type=int, default=8)
    args = ap.parse_args()
    m, rng = args.types, np.random.default_rng(1)
    tables = {}
    for k in args.successors:
        c = np.ones((m, m))
        if k < m:
            c[:] = 0
            for i in range(m):
                c[i, rng.choice(m, k, replace=False)] = 1
            np.fill_diagonal(c, 0)  # no exact repeat inside the aggregate
        tables[k] = c
    # The sparsest aggregate again, now allowed to repeat the crystal's types.
    mixed = tables[args.successors[-1]].copy()
    mixed[np.arange(args.packings), np.arange(args.packings)] = 1
    base = {k: perron(c) for k, c in tables.items()}
    rows = []
    for s in args.sigmas:
        crystal, aggregate, repeat = [], [], []
        for f in range(args.fields):
            r = np.exp(s * np.random.default_rng([7, f]).standard_normal(m))
            r /= r.mean()
            crystal.append(np.log(r[: args.packings]).max())
            aggregate.append([perron(c * r) - base[k] for k, c in tables.items()])
            repeat.append(perron(mixed * r) - perron(mixed))
        rows.append(dict(sigma=s, crystal=float(np.mean(crystal)),
                         aggregate=dict(zip(map(str, tables), np.mean(aggregate, 0).tolist())),
                         with_repeats=float(np.mean(repeat))))
    print(json.dumps(dict(entropy={str(k): v for k, v in base.items()}, rows=rows), indent=1))


if __name__ == "__main__":
    main()
