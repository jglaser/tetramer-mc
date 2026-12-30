"""Associated-fluid free energies and dilute nonideality for field_crossing.py.

Any condensed or aggregated state A obeys g_A(p) = g_A(p0) - int v_A dp, and
g_A(p0) >= g_fluid(p0), so g_fluid(p0) - v_A p0 bounds every sampled disordered
competitor at lower pressure. The dilute solution itself is ln(p) plus pair terms.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from field_crossing import EPS, MODELS, PRESSURE, reach, window
from packing_scaling import bank
from quenched import load


def hard(args, pid, seed, count):
    folder = args.out / pid / "fluid-B1"
    f = window(
        args.bin, folder, f"insert-{seed}-{count}",
        dict(count=count, pressure=PRESSURE, insertions=32, burn=200, samples=400),
        seed * 1000 + count,
    )[0]
    return np.mean(np.array(f["samples"])[:, 0]), f["vmin"]


def couple(args, pid, ham, seed):
    x, w = np.polynomial.legendre.leggauss(args.order)
    x, w = (x + 1) / 2, w / 2
    path = [0.0, *x, 1.0, 1.0, 1.0, *x[::-1], 0.0]
    f = window(
        args.bin, args.out / pid / f"fluid-{ham}", f"couple-{seed}",
        dict(coupling=path, count=args.n, pressure=PRESSURE, fine_volume=True,
             **({"cut_volume": True} if args.cut_volume else {}),
             burn=args.samples // 2, samples=args.samples),
        seed,
    )
    y = np.array([np.mean(a["samples"], axis=0) for a in f])
    m = args.order
    return dict(
        up=w @ y[1 : m + 1, 0], down=w @ y[-2 : -m - 2 : -1, 0],
        degree=y[m + 1 : m + 4, 2].tolist(), volume=y[m + 3, 1],
        changes=sum(a["changes"] for a in f[m + 1 : m + 4]),
    )


def task(job):
    kind, args, *key = job
    r = hard(args, *key) if kind == "hard" else couple(args, *key)
    return dict(kind=kind, key=key, value=r if kind == "couple" else list(r))


def dilute(args, pid):
    """K = int exp(-u) over contacts, per molecule volume, at the test cohesion."""
    d, _ = bank(args.bank, pid, "dilute")
    cfg = load(args.bank / "settings.json")
    shape = load(args.out / pid / "shape.json")
    total = cfg["poses"] * cfg["dilute_chunks"]
    v = 4 / 3 * np.pi * reach(shape) ** 3
    return v * np.exp(EPS - d["energy"]).sum() / total


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("mc", "bin", "bank", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--jobs", type=int, default=124)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--order", type=int, default=12)
    ap.add_argument("--samples", type=int, default=300)
    ap.add_argument("--seeds", type=int, nargs="+", default=[41, 42])
    ap.add_argument("--ids", nargs="+")
    ap.add_argument("--cut-volume", action="store_true")
    args = ap.parse_args()
    ids = args.ids or load(args.mc / "replica-entropy-1/summary.json")["ids"]
    for p in ids:
        root = args.out / p
        any_cell = sorted(root.glob("cell-*.json"))[0]
        for h in MODELS:
            f = root / f"fluid-{h}"
            f.mkdir(exist_ok=True)
            for name, src in (("cell", any_cell), ("shape", root / "shape.json"),
                              ("endpoint", root / f"{h}.json")):
                if not (f / f"{name}.json").is_symlink():
                    (f / f"{name}.json").symlink_to(src)
    jobs = [("couple", args, p, h, s) for p in ids for h in MODELS for s in args.seeds]
    jobs += [("hard", args, p, s, j) for p in ids for s in args.seeds for j in range(1, args.n)]
    with ThreadPoolExecutor(args.jobs) as pool:
        done = list(pool.map(task, jobs))
    result = {p: dict(K=dilute(args, p), hard=[], couple={h: [] for h in MODELS}) for p in ids}
    for p in ids:
        for s in args.seeds:
            v = [r["value"] for r in done if r["kind"] == "hard" and r["key"][:2] == [p, s]]
            x, vmin = np.array([a[0] for a in v]), v[0][1]
            result[p]["hard"].append(
                (PRESSURE * vmin - np.log(vmin + 1 / PRESSURE) - np.log(x).sum()) / args.n
            )
        for r in done:
            if r["kind"] == "couple" and r["key"][0] == p:
                result[p]["couple"][r["key"][1]].append(r["value"])
    (args.out / "competitor.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
