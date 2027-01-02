"""Solid free energies of native packings at the calibrated chemistry, no added cohesion.

Rebuild a periodic cell from each native fragment (molecules of equal orientation
differ by lattice vectors), then release an Einstein crystal as in field_crossing.
With coordinates in angstroms and normalized orientations an ideal solution has
mu = log(rho), so exp(g) is the ordered-branch solubility in A^-3.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import field_crossing as fc
from field_crossing import LOW, cell, low, model, reach, release
from packing_scaling import bank, incidence, interval
from quenched import load

UM = 6.02214076e-10  # one micromolar in A^-3


def heights(rows):
    """Perpendicular heights of a cell whose rows are its lattice vectors."""
    return 1 / np.linalg.norm(np.linalg.inv(rows), axis=0)


def lattice(ref):
    pos = np.array([p["position"] for p in ref["poses"]])
    rot = Rotation.from_quat([p["orientation"] for p in ref["poses"]], scalar_first=True)
    kind = -np.ones(len(pos), int)
    for i in range(len(pos)):
        if kind[i] < 0:
            kind[((rot[i].inv() * rot).magnitude() < np.deg2rad(1)) & (kind < 0)] = kind.max() + 1
    t = np.concatenate([
        (pos[kind == c][:, None] - pos[kind == c][None]).reshape(-1, 3) for c in range(kind.max() + 1)
    ])
    t = t[np.linalg.norm(t, axis=1) > 1]
    t = t[np.argsort(np.linalg.norm(t, axis=1))]
    a = t[0]
    b = next(v for v in t if np.linalg.norm(np.cross(a, v)) > 1e-2 * np.linalg.norm(a) * np.linalg.norm(v))
    vol = lambda v: abs(np.linalg.det([a, b, v]))
    c = next(v for v in t if vol(v) > 1e-2 * np.linalg.norm(a) * np.linalg.norm(b) * np.linalg.norm(v))
    prim = np.array([a, b, c])
    if np.linalg.det(prim) < 0:
        prim[2] = -prim[2]
    coef = t @ np.linalg.inv(prim)
    if np.abs(coef - coef.round()).max() > 0.02:
        raise ValueError("translations are not integer combinations of the chosen basis")
    first = [int(np.flatnonzero(kind == k)[0]) for k in range(kind.max() + 1)]
    return prim, pos[first], rot[first]


def native_cell(ref, shape):
    prim, base, rot = lattice(ref)
    need = 2.02 * reach(shape)
    n = np.ones(3, int)
    while True:
        rows = prim * n[:, None]
        # Upper-triangular form with columns as cell vectors, tilts reduced.
        q, r = np.linalg.qr(rows.T)
        sign = np.sign(np.diag(r))
        q, r = q * sign, r * sign[:, None]
        r[:, 2] -= np.round(r[1, 2] / r[1, 1]) * r[:, 1]
        r[:, 2] -= np.round(r[0, 2] / r[0, 0]) * r[:, 0]
        r[:, 1] -= np.round(r[0, 1] / r[0, 0]) * r[:, 0]
        h = heights(r.T)
        if h.min() >= need:
            break
        n[np.argmin(h)] += 1
    if np.linalg.det(q) < 0:
        raise ValueError("improper frame")
    turn = Rotation.from_matrix(q.T)
    poses = []
    for s in product(*map(range, n)):
        for x, o in zip(base, rot):
            frac = np.linalg.solve(r, q.T @ (x + np.array(s) @ prim)) % 1
            poses.append(dict(position=(r @ frac).tolist(),
                              orientation=(turn * o).as_quat(scalar_first=True).tolist()))
    return dict(matrix=r.tolist(), inverse=np.linalg.inv(r).tolist(), poses=poses), len(base), n.tolist()


def static(args, pid, c, shape):
    """Contact energy per molecule of molecule zero in a periodic cell."""
    pos = np.array([p["position"] for p in c["poses"]])
    rot = Rotation.from_quat([p["orientation"] for p in c["poses"]], scalar_first=True)
    m = np.array(c["matrix"])
    images = np.array(list(product((-1, 0, 1), repeat=3))) @ m.T
    d = (pos[:, None] - pos[0] + images[None]).reshape(-1, 3)
    who = np.repeat(np.arange(len(pos)), len(images))
    near = (np.linalg.norm(d, axis=1) < reach(shape)) & (np.linalg.norm(d, axis=1) > 1)
    kind, e, _ = incidence(args.bin / "endpoint-virial", args.out / pid,
                           rot[0].inv().apply(d[near]), rot[0].inv() * rot[who[near]])
    return int((kind == 1).sum()), float(e[kind == 1].sum() / 2)


def prepare(args, pid):
    root = args.out / pid
    if root.exists():
        return
    root.mkdir(parents=True)
    src = args.mc / "replica-entropy-1" / pid / "zero"
    shape = load(src / "shape.json")
    (root / "shape.json").write_text(json.dumps(shape))
    chem = model(args.mc, pid, None, args.eps)
    (root / "B1.json").write_text(json.dumps(chem))
    (root / "endpoint.json").write_text(json.dumps(chem))
    c, z, n = native_cell(load(args.mc / "stability-2" / pid / "reference.json"), shape)
    (root / "cell-native.json").write_text(json.dumps(c))
    lat, _ = bank(args.bank, pid, "lattice")
    best = int(np.argmin(lat["energy"].sum(1)))
    b = cell(lat["lengths"][best], lat["quats"][best], shape)
    (root / "cell-bank.json").write_text(json.dumps(b))
    info = dict(z=z, supercell=n, bank=best)
    for name, x in (("native", c), ("bank", b)):
        info[name] = dict(zip(("neighbours", "energy"), static(args, pid, x, shape)),
                          molecules=len(x["poses"]),
                          volume=float(np.linalg.det(x["matrix"]) / len(x["poses"])))
    (root / "info.json").write_text(json.dumps(info))


def expand(args, pid, scale):
    """Native cell with all lattice spacings scaled; orientations unchanged."""
    root, name = args.out / pid, f"x{scale:g}"
    path = root / f"cell-{name}.json"
    if not path.exists():
        c = load(root / "cell-native.json")
        m = np.array(c["matrix"]) * scale
        for p in c["poses"]:
            p["position"] = (np.array(p["position"]) * scale).tolist()
        c.update(matrix=m.tolist(), inverse=np.linalg.inv(m).tolist())
        path.write_text(json.dumps(c))
        info = load(root / "info.json")
        info[name] = dict(zip(("neighbours", "energy"), static(args, pid, c, load(root / "shape.json"))),
                          molecules=len(c["poses"]), volume=float(np.linalg.det(m) / len(c["poses"])))
        (root / "info.json").write_text(json.dumps(info))
    return name


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("mc", "bin", "bank", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--eps", type=float, default=0.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 12, 13])
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--long", type=int, default=300)
    ap.add_argument("--jobs", type=int, default=100)
    ap.add_argument("--prepare", action="store_true", help="build cells and static energies only")
    ap.add_argument("--scales", type=float, nargs="+", help="expanded native cells in place of native and bank")
    ap.add_argument("--name", default="summary")
    args = ap.parse_args()
    args.split = False
    packs = ("native", "bank")
    for pid in args.ids:
        prepare(args, pid)
        if args.scales:
            packs = [expand(args, pid, s) for s in args.scales]
        print(pid, json.dumps(load(args.out / pid / "info.json")), flush=True)
    if args.prepare:
        return
    jobs = [(p, k, s) for p in args.ids for k in packs for s in args.seeds]
    lows = [(p, k, s, j) for p, k, s in jobs for j in range(len(LOW))]
    with ThreadPoolExecutor(args.jobs) as pool:
        tight = pool.map(lambda j: release(args, j[0], j[1], "B1", j[2], args.samples, True), jobs)
        loose = pool.map(lambda j: low(args, j[0], j[1], "B1", j[2] + 10, j[3], False), lows)
        tight, loose = list(tight), list(loose)
    out, t = {}, np.log(LOW)
    for pid in args.ids:
        info = load(args.out / pid / "info.json")
        out[pid] = dict(info=info)
        for k in packs:
            a = np.array([r["g"] for r in tight if (r["pid"], r["pack"]) == (pid, k)])
            h = np.array([[np.mean(r["h"]) for r in sorted(
                (r for r in loose if (r["pid"], r["pack"], r["seed"]) == (pid, k, s + 10)),
                key=lambda r: r["j"])] for s in args.seeds])
            # -int_0^KSTOP <H> dK per seed, as in crossing_summary.
            corr = -np.trapezoid(h * LOW, t, axis=1) - h[:, 0] * LOW[0]
            g = a.mean(1) + corr
            degree = min(r["degree"] for r in loose if (r["pid"], r["pack"]) == (pid, k))
            out[pid][k] = dict(
                g_k40=interval(a.mean(1)), loop=interval(a[:, 0] - a[:, 1]), low=interval(corr),
                g=interval(g), log10_molar=float((g.mean() - np.log(UM * 1e6)) / np.log(10)),
                min_low_degree=float(degree),
                tight_degree=float(min(r["degree"] for r in tight if (r["pid"], r["pack"]) == (pid, k))),
            )
    (args.out / f"{args.name}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
