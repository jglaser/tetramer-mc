"""Small isobaric clusters under B1 and frozen fields, with an exact n = 2 check.

For two molecules, Z(V) = V (V - v_ex) + V W(lambda) with
W = int_contact (exp(-lambda u) - 1) over relative poses, so the coupling
integral must equal -ln(1 + W I1 / I2) / 2 with I1, I2 the isobaric moments.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.special import logsumexp

from aeolotopic import dilute_poses
from field_crossing import MODELS, PRESSURE, model, reach, window
from importance_b2 import score
from packing_scaling import SIGMAS, bank, energies, interval
from quenched import load

SIGMA = 2.0


def prepare(args, pid):
    root = args.out / pid
    root.mkdir(parents=True)
    src = args.mc / "replica-entropy-1" / pid / "zero"
    shape = load(src / "shape.json")
    _, _, _, c, _ = energies(args.bank, pid, (0, 1))
    s = SIGMAS.index(SIGMA)
    any_cell = sorted((args.mc / "field-crossing-1" / pid).glob("cell-*.json"))[0]
    for h, name in enumerate(MODELS):
        f = root / name
        f.mkdir()
        i, shift = (None, 0.0) if h == 0 else (h - 1, c[h - 1, s])
        (f / "endpoint.json").write_text(
            json.dumps(model(args.mc, pid, None, args.eps, i, SIGMA, shift))
        )
        (f / "shape.json").write_text(json.dumps(shape))
        (f / "cell.json").symlink_to(any_cell)
    # Orientation-averaged excluded volume from fresh uniform poses.
    radius, x, rot = dilute_poses(shape, int(pid, 36) + 777, 400000)
    _, (kind, _) = score(args.bin / "endpoint-virial", src, x, rot)
    sphere = 4 / 3 * np.pi * radius**3
    (root / "geometry.json").write_text(
        json.dumps(dict(v_ex=sphere * np.mean(kind == 0), offsets=c[:, s].tolist()))
    )


def exact_pair(args, pid, nodes):
    """Exact n = 2 mean energy per molecule along the coupling path, and its integral."""
    d, hd = bank(args.bank, pid, "dilute")
    cfg = load(args.bank / "settings.json")
    shape = load(args.out / pid / "B1/shape.json")
    geo = load(args.out / pid / "geometry.json")
    sphere = 4 / 3 * np.pi * reach(shape) ** 3
    total = cfg["poses"] * cfg["dilute_chunks"]
    vmin, p = (2 * reach(shape)) ** 3, PRESSURE
    # Moments of exp(-pV) over V > vmin, up to the common factor exp(-p vmin)/p.
    m1 = vmin + 1 / p
    m2 = vmin**2 + 2 * vmin / p + 2 / p**2
    ratio = m1 / (m2 - geo["v_ex"] * m1)
    from packing_scaling import field

    out = {}
    for h, name in enumerate(MODELS):
        u = d["energy"] - args.eps
        if h:
            u = u - SIGMA * (hd @ field(pid, h - 1, hd.shape[1])) + geo["offsets"][h - 1]

        def log_w(lam):
            # ln of int_contact exp(-lam u); the "-1" is the hard contact volume.
            return logsumexp(-lam * u) + np.log(sphere / total)

        contact = sphere * len(u) / total

        def free(lam):
            return -np.log1p((np.exp(log_w(lam)) - contact) * ratio) / 2

        def mean_u(lam):
            w = np.exp(-lam * u - logsumexp(-lam * u))
            bound = np.exp(log_w(lam)) * ratio
            return (w @ u) * bound / (1 + bound - contact * ratio) / 2

        out[name] = dict(
            total=free(1.0),
            curve=[mean_u(x) for x in nodes],
            ln_contact_integral=log_w(1.0),
        )
    return out


def run(args, pid, name, n, seed):
    folder = args.out / pid / name
    x, w = np.polynomial.legendre.leggauss(args.order)
    x, w = (x + 1) / 2, w / 2
    path = [0.0, *x, 1.0, 1.0, 1.0, *x[::-1], 0.0]
    f = window(
        args.bin, folder, f"couple-{n}-{seed}-{args.samples}",
        dict(coupling=path, count=n, pressure=PRESSURE, fine_volume=True,
             burn=args.samples // 4, samples=args.samples),
        seed * 10 + n,
    )
    y = np.array([np.mean(a["samples"], axis=0) for a in f])
    m = args.order
    hold = np.array(f[m + 3]["samples"])
    return dict(
        pid=pid, ham=name, n=n, seed=seed,
        up=float(w @ y[1 : m + 1, 0]), down=float(w @ y[-2 : -m - 2 : -1, 0]),
        curve_up=y[1 : m + 1, 0].tolist(), curve_down=y[-2 : -m - 2 : -1, 0].tolist(),
        degree=float(hold[:, 2].mean()),
        connected=float((hold[:, 2] >= 2 * (n - 1) / n - 1e-9).mean()),
        volume=float(hold[:, 1].mean()),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("mc", "bin", "bank", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--ids", nargs="+", default=["6IZY"])
    ap.add_argument("--sizes", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--eps", type=float, default=10.0)
    ap.add_argument("--order", type=int, default=64)
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(51, 59)))
    ap.add_argument("--jobs", type=int, default=100)
    args = ap.parse_args()
    for p in args.ids:
        if not (args.out / p).exists():
            prepare(args, p)
    jobs = [(p, h, n, s) for p in args.ids for h in MODELS for n in args.sizes for s in args.seeds]
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(lambda j: run(args, *j), jobs))
    (args.out / "rows.json").write_text(json.dumps(rows))
    nodes = (np.polynomial.legendre.leggauss(args.order)[0] + 1) / 2
    report = {}
    for p in args.ids:
        exact = exact_pair(args, p, nodes)
        for n in args.sizes:
            g = {
                h: np.array([[r["up"], r["down"]] for r in rows if (r["pid"], r["ham"], r["n"]) == (p, h, n)])
                for h in MODELS
            }
            entry = {}
            for h in MODELS:
                sel = [r for r in rows if (r["pid"], r["ham"], r["n"]) == (p, h, n)]
                entry[h] = dict(
                    up=interval(g[h][:, 0]), down=interval(g[h][:, 1]),
                    loop=interval(g[h][:, 0] - g[h][:, 1]),
                    degree=float(np.mean([r["degree"] for r in sel])),
                    connected=float(np.mean([r["connected"] for r in sel])),
                )
                if n == 2:
                    entry[h]["exact"] = float(exact[h]["total"])
                    entry[h]["ln_contact_integral"] = float(exact[h]["ln_contact_integral"])
                    c = np.mean([r["curve_up"] for r in sel], axis=0)
                    entry[h]["max_curve_error"] = float(np.abs(c - exact[h]["curve"]).max())
                if h != "B1":
                    entry[h]["shift"] = interval(g[h].mean(1) - g["B1"].mean(1))
            report[f"{p}/n={n}"] = entry
    (args.out / "summary.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
