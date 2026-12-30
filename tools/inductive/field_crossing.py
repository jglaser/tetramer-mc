"""Spring-bounded solid free energies of selected P1 packings, against the fluid.

A residual restraint K*H >= 0 can only lower the partition function, so
g_solid(K) >= g_solid(0) for every K: stopping the release at finite K is an
upper bound on the crystal free energy, with no hysteretic low-K branch.
"""

import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from packing_scaling import SIGMAS, energies, field
from quenched import load

PRESSURE = 2800 * 6.02214076e-10
KMAX = 1e5
LEVER = 20.0


def quadrature(kmin, kmax, order):
    x, w = np.polynomial.legendre.leggauss(order)
    a, b = np.log(kmin), np.log(kmax)
    k = np.exp(a + (x + 1) / 2 * (b - a))
    return k, w / 2 * (b - a) * k


def einstein(n, volume):
    a = KMAX * LEVER**2
    rot = np.sqrt(np.pi / (2 * a)) * (-np.expm1(-1 / (2 * a))) / np.pi
    return -(
        np.log(volume / n) + 1.5 * (n - 1) * np.log(2 * np.pi / KMAX)
    ) / n - np.log(rot)


def reach(shape):
    return 2 * max(np.linalg.norm(a["center"]) + a["radius"] for a in shape["atoms"]) + 4


def cell(lengths, quat, shape):
    lengths = np.asarray(lengths)
    rep = np.maximum(2, np.ceil(2.02 * reach(shape) / lengths).astype(int))
    box = lengths * rep
    poses = [
        dict(position=((np.array(s) + 0.5) * lengths).tolist(), orientation=list(quat))
        for s in product(*map(range, rep))
    ]
    return dict(
        matrix=np.diag(box).tolist(), inverse=np.diag(1 / box).tolist(), poses=poses
    )


def model(root, pid, out, eps, i=None, sigma=0.0, c=0.0):
    m = load(root / "replica-entropy-1" / pid / "zero/endpoint.json")
    m["interface_offset"] = m.get("interface_offset", 0.0) - eps
    if i is not None:
        n = len(load(root / "replica-entropy-1" / pid / "zero/shape.json")["atoms"])
        m["interface_field"] = (sigma * field(pid, i, n)).tolist()
        m["interface_offset"] += c
    return m


def distinct(order, quats, count, degrees=8.0):
    """Best-first packings, separated modulo the axis relabelings of a box."""
    axes = Rotation.create_group("O")
    keep = []
    for i in order:
        r = Rotation.from_quat(quats[i], scalar_first=True)
        if all((axes * r * q.inv()).magnitude().min() > np.deg2rad(degrees) for _, q in keep):
            keep.append((int(i), r))
        if len(keep) == count:
            break
    return [i for i, _ in keep]


def window(binary, folder, name, schedule, seed):
    path = folder / f"{name}.json"
    out = path.with_suffix(".jsonl")
    if out.exists():
        if load(path) != schedule:
            raise ValueError(f"cached schedule differs: {path}")
    else:
        path.write_text(json.dumps(schedule))
        tmp = path.with_suffix(".tmp")
        if os.environ.get("CRYSTAL_MODAL"):
            from modal_probe import submit

            tmp.write_text(submit(folder, path.read_text(), seed))
        else:
            with tmp.open("w") as stream:
                subprocess.run(
                    [binary / "crystal-probe", "thermo", folder, path, str(seed)],
                    stdout=stream, check=True,
                )
        tmp.replace(out)
    return [json.loads(x) for x in out.read_text().splitlines()]


SIGMA = 2.0
EPS = 6.0
KSTOP = 40.0
CHEMISTRY = 4
NODES = 14
MODELS = ("B1", "f0", "f1")
LOW = np.exp(np.linspace(np.log(0.05), np.log(KSTOP), 9))


def candidates(job):
    """Best distinct static packings under each Hamiltonian, equal effort for all."""
    args, pid = job
    root = args.out / pid
    root.mkdir()
    lat, u, d, c, _ = energies(args.bank, pid, (0, 1))
    s = SIGMAS.index(SIGMA)
    shape = load(args.mc / "replica-entropy-1" / pid / "zero/shape.json")
    static = np.stack([u, u + d[0, s], u + d[1, s]])
    info = dict(offset=c[:, s].tolist(), picks={}, static={})
    for h, name in enumerate(MODELS):
        i, shift = (None, 0.0) if h == 0 else (h - 1, c[h - 1, s])
        chem = model(args.mc, pid, None, EPS, i, SIGMA, shift)
        (root / f"{name}.json").write_text(json.dumps(chem))
        info["picks"][name] = distinct(
            np.argsort(static[h])[:5000], lat["quats"], args.top
        )
        info["static"][name] = static[:, info["picks"][name]].T.tolist()
    (root / "shape.json").write_text(json.dumps(shape))
    for i in {i for v in info["picks"].values() for i in v}:
        (root / f"cell-{i}.json").write_text(
            json.dumps(cell(lat["lengths"][i], lat["quats"][i], shape))
        )
    (root / "candidates.json").write_text(json.dumps(info))


def system(args, pid, pack, ham):
    root = args.out / pid
    folder = root / f"{pack}-{ham}"
    folder.mkdir(exist_ok=True)
    for name, source in (("cell", f"cell-{pack}"), ("shape", "shape"), ("endpoint", ham)):
        path = folder / f"{name}.json"
        try:
            path.symlink_to(root / f"{source}.json")
        except FileExistsError:
            pass  # another seed of the same packing got here first
    return folder


def release(args, pid, pack, ham, seed, samples, cycle):
    """Couple chemistry at the tight Einstein crystal, then loosen to KSTOP."""
    x, w = np.polynomial.legendre.leggauss(CHEMISTRY)
    x, w = (x + 1) / 2, w / 2
    k, v = quadrature(KSTOP, KMAX, NODES)
    beta = [*x, *([1.0] * len(k))]
    spring = [*([KMAX] * len(x)), *k[::-1]]
    if cycle and not args.split:
        beta, spring = beta + beta[::-1], spring + spring[::-1]
    folder = system(args, pid, pack, ham)

    def one(i):
        # Short task: one window. The perfect lattice is a razor-thin energy
        # minimum that full chemistry never leaves, so first decorrelate at the
        # weakest coupling node under the same spring.
        part = dict(burn=samples // 2, samples=samples, springs=[spring[i]] * 2,
                    coupling=[float(x[0]), beta[i]], refresh=True)
        return window(args.bin, folder, f"warm-{seed}-{i}", part, seed * 1000 + i)[-1]

    if args.split:
        cycle = False
        with ThreadPoolExecutor(len(beta)) as pool:
            f = list(pool.map(one, range(len(beta))))
    else:
        f = window(
            args.bin, folder, f"{'cycle' if cycle else 'rank'}-{seed}",
            dict(burn=samples // 2, samples=samples, springs=spring, coupling=beta,
                 refresh=True),
            seed,
        )
    y = np.array([np.mean(a["samples"], axis=0) for a in f])
    m = load(args.out / pid / f"cell-{pack}.json")
    n = len(m["poses"])
    base = einstein(n, np.linalg.det(m["matrix"]))
    legs = [y[: len(beta) // (1 + cycle)]]
    if cycle:
        legs.append(y[len(y) // 2 :][::-1])
    g = [
        base + w @ a[: len(x), 3] - v @ a[len(x) :, 0][::-1] for a in legs
    ]
    return dict(pid=pid, pack=pack, ham=ham, seed=seed, g=g, degree=y[:, 2].min(), n=n)


def low(args, pid, pack, ham, seed, j, displaced):
    """Long window below KSTOP, from the perfect or from a fully loosened lattice."""
    k = float(LOW[j])
    # Warm up at weak chemistry, settle at full chemistry, then measure; from
    # the tight side (KSTOP) or the loose side (LOW[0]) of the target spring.
    start = float(LOW[0]) if displaced else KSTOP
    weak = float((np.polynomial.legendre.leggauss(CHEMISTRY)[0][0] + 1) / 2)
    f = window(
        args.bin,
        system(args, pid, pack, ham),
        f"lowwarm-{seed}-{j}-{int(displaced)}",
        dict(burn=args.long // 2, samples=args.long, springs=[start, start, k],
             coupling=[weak, 1.0, 1.0], refresh=True),
        seed * 1000 + j,
    )
    y = np.array(f[-1]["samples"])
    a, b = np.array_split(y[:, 0], 2)
    return dict(pid=pid, pack=pack, ham=ham, seed=seed, j=j, displaced=displaced,
                h=[a.mean(), b.mean()], degree=y[:, 2].mean())


def run(args, function, jobs, name):
    from concurrent.futures import ThreadPoolExecutor

    out = args.out / f"{name}.jsonl"
    with ThreadPoolExecutor(args.jobs) as pool, out.open("w") as stream:
        for row in pool.map(lambda j: function(args, *j), jobs):
            stream.write(json.dumps(row) + "\n")
            stream.flush()


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def solid_g(out, row):
    """Raw rank/final g stores F/N. Apply cell-specific pressure work exactly once."""
    cell = load(out / row["pid"] / f"cell-{row['pack']}.json")
    if len(cell["poses"]) != row["n"]:
        raise ValueError("solid molecule count mismatch")
    return np.mean(row["g"]) + PRESSURE * np.linalg.det(cell["matrix"]) / row["n"]


def winners(args):
    best = {}
    for r in rows(args.out / "rank.jsonl"):
        key = r["pid"], r["ham"]
        g = solid_g(args.out, r)
        if key not in best or g < best[key][0]:
            best[key] = g, r["pack"]
    return {k: r[1] for k, r in best.items()}


def main():
    import argparse
    from concurrent.futures import ProcessPoolExecutor

    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("mc", "bin", "bank", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("stage", choices=["pick", "rank", "final", "low"])
    ap.add_argument("--jobs", type=int, default=124)
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--long", type=int, default=1500)
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 12, 13])
    ap.add_argument("--ids", nargs="+")
    ap.add_argument("--split", action="store_true", help="one task per window")
    ap.add_argument("--replicas", type=int, default=1, help="short low-K replicas")
    args = ap.parse_args()
    ids = args.ids or load(args.mc / "replica-entropy-1/summary.json")["ids"]
    size = {p: -(args.out / p / "shape.json").stat().st_size for p in ids if (args.out / p).exists()}
    if args.stage == "pick":
        args.out.mkdir()
        with ProcessPoolExecutor(12) as pool:
            list(pool.map(candidates, [(args, p) for p in ids]))
        return
    ids = sorted(ids, key=size.get)
    if args.stage == "rank":
        jobs = [
            (p, i, h, 1, 80, False)
            for p in ids
            for h, v in load(args.out / p / "candidates.json")["picks"].items()
            for i in v
        ]
        run(args, release, jobs, "rank")
        return
    win = winners(args)
    if args.stage == "final":
        jobs = [
            (p, win[p, a], b, s, 100, True)
            for p in ids
            for a in MODELS
            for b in MODELS
            for s in args.seeds
            if a == MODELS[0] or win[p, a] not in [win[p, q] for q in MODELS[: MODELS.index(a)]]
        ]
        run(args, release, jobs, "final-split" if args.split else "final")
    else:
        jobs = [
            (p, win[p, a], a, 21 + r, j, d)
            for p in ids for a in MODELS for j in range(len(LOW)) for d in (False, True)
            for r in range(args.replicas)
        ]
        run(args, low, jobs, "low")


if __name__ == "__main__":
    main()
