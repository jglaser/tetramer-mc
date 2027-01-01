"""Net crystal gain from frozen atom fields against packing-bank size and amplitude.

Build a large orthorhombic P1 bank (three contacts per molecule) and an independent
dilute contact bank per protein, both scored once under the common chemistry with
monomer atom incidences. Any atom field and amplitude is then linear algebra:
u(e) = u0(e) - sigma z.h(e) + c(sigma), with c fixing the dilute pair weight.
"""

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, load_npz, save_npz, vstack
from scipy.spatial.transform import Rotation
from scipy.special import logsumexp
from scipy.stats import t as student

from aeolotopic import artificial, dilute_poses
from quenched import load

SIGMAS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
SIZES = (1, 4, 16, 64, 256, 1024, 4096, 16384, 65536)
FIELDS = 16


def incidence(binary, folder, x, rot):
    """Common energies and unit-norm atom incidence of contacting poses."""
    poses = [
        dict(position=a, orientation=q)
        for a, q in zip(x.tolist(), rot.as_quat(scalar_first=True).tolist())
    ]
    cmd = [binary, folder / "shape.json", folder / "endpoint.json", "--score-poses"]
    cmd += ["--incidence", "--samples", "0", "--seed", "0", "--triples", "0"]
    data = json.loads(subprocess.check_output(cmd, input=json.dumps(poses).encode()))
    kind, e = np.array(data["scores"]).T
    n = len(load(folder / "shape.json")["atoms"])
    rows = []
    for ids in data["incidence"]:
        a, c = np.unique(np.asarray(ids, dtype=int).ravel(), return_counts=True)
        rows.append((a, c / np.linalg.norm(c)))
    ptr = np.cumsum([0, *(len(a) for a, _ in rows)])
    cat = [np.concatenate(v) if rows else np.zeros(0) for v in zip(*rows)] or [[], []]
    return kind, e, csr_matrix((cat[1], cat[0], ptr), shape=(len(rows), n))


def folder(args, pid):
    return args.mc / "replica-entropy-1" / pid / "zero"


def chunk(job):
    args, pid, part, i = job
    out = args.out / pid / f"{part}-{i}"
    if out.with_suffix(".npz").exists():
        return
    src = folder(args, pid)
    shape = load(src / "shape.json")
    seed = int(pid, 36)
    if part == "dilute":
        # Never the 120,000 poses used for the earlier calibration.
        _, x, rot = dilute_poses(shape, seed + 10**8 * (i + 1), args.poses)
        kind, e, h = incidence(args.bin / "endpoint-virial", src, x, rot)
        extra = dict(energy=e[kind == 1])
    else:
        rng = np.random.default_rng([seed, 3000, i])
        quats, lengths = [], []
        for _ in range(args.lattices):
            try:
                c = artificial(shape, None, rng)
            except ValueError:
                continue
            quats.append(c["poses"][0]["orientation"])
            lengths.append(c["lengths"])
        if not quats:
            raise ValueError(f"no lattices: {pid}/{i}")
        quats, lengths = np.array(quats), np.array(lengths)
        r = Rotation.from_quat(quats, scalar_first=True).as_matrix()
        # Lattice vectors in the monomer frame; neighbours share its orientation.
        x = (lengths[:, :, None] * r).reshape(-1, 3)
        kind, e, h = incidence(
            args.bin / "endpoint-virial", src, x, Rotation.identity(len(x))
        )
        if not np.all(kind == 1):
            raise ValueError("lattice translation without contact")
        extra = dict(energy=e.reshape(-1, 3), quats=quats, lengths=lengths)
    out.parent.mkdir(exist_ok=True)
    save_npz(out.with_name(out.name + "-h"), h)
    np.savez(out, **extra)


def bank(out, pid, part):
    files = sorted(
        (p for p in (out / pid).glob(f"{part}-*.npz") if not p.stem.endswith("-h")),
        key=lambda p: int(p.stem.split("-")[1]),
    )
    data = [np.load(p) for p in files]
    h = vstack([load_npz(p.with_name(p.stem + "-h.npz")) for p in files]).tocsr()
    return {k: np.concatenate([d[k] for d in data]) for k in data[0].files}, h


def field(pid, i, n):
    return np.random.default_rng([int(pid, 36), 3001, i]).standard_normal(n)


def energies(out, pid, fields=range(FIELDS)):
    """Per-molecule lattice energies: common, and [field, sigma, packing] shifts."""
    lat, h = bank(out, pid, "lattice")
    dil, hd = bank(out, pid, "dilute")
    z = np.stack([field(pid, i, h.shape[1]) for i in fields], axis=1)
    s = (h @ z).T.reshape(len(z.T), -1, 3).sum(-1)
    sd = (hd @ z).T
    w = -dil["energy"]
    half = np.arange(len(w)) % 2 == 0

    def offset(sig, m):
        return logsumexp(w[m] + sig * sd[:, m], axis=1) - logsumexp(w[m])

    c = np.stack([offset(v, slice(None)) for v in SIGMAS], 1)
    split = np.stack([offset(v, half) - offset(v, ~half) for v in SIGMAS], 1)
    sig = np.array(SIGMAS)
    shift = 3 * c[:, :, None] - sig[None, :, None] * s[:, None, :]
    return lat, lat["energy"].sum(1), shift, c, split


def interval(x):
    x = np.asarray(x)
    half = student.ppf(0.975, len(x) - 1) * x.std(0, ddof=1) / len(x) ** 0.5
    return dict(mean=x.mean(0).tolist(), half95=half.tolist())


def analyze(args):
    rows = {}
    for pid in args.ids:
        _, u, d, c, split = energies(args.out, pid)
        rng = np.random.default_rng([int(pid, 36), 3002])
        net = np.full((len(SIZES), FIELDS, len(SIGMAS)), np.nan)
        raw = net.copy()
        for a, k in enumerate(SIZES):
            if k > len(u):
                continue
            draws = []
            for _ in range(1 if k == len(u) else 64):
                j = rng.choice(len(u), k, replace=False)
                draws.append(
                    [u[j].min() - (u[j] + d[..., j]).min(-1), (-d[..., j]).max(-1)]
                )
            net[a], raw[a] = np.mean(draws, axis=0)
        rows[pid] = dict(
            packings=len(u),
            tau=u.std(),
            net=net,
            raw=raw,
            c=c,
            split=split,
            all_net=u.min() - (u + d).min(-1),
            spread=d.std(-1).mean(0),
            mean=-d.mean((0, 2)),
            annealed=logsumexp(-d, axis=(0, 2)) - np.log(d.shape[0] * d.shape[2]),
            same=((u + d).argmin(-1) == u.argmin()).mean(0),
        )
        print(pid, len(u), np.round(rows[pid]["all_net"].mean(0), 2), flush=True)
    keys = ("net", "raw", "c", "all_net")
    summary = dict(
        sigmas=SIGMAS,
        sizes=SIZES,
        fields=FIELDS,
        packings={p: r["packings"] for p, r in rows.items()},
        by_protein={p: r["all_net"].mean(0).tolist() for p, r in rows.items()},
        positive=np.mean([r["all_net"] > 0 for r in rows.values()], (0, 1)).tolist(),
        tau=interval([r["tau"] for r in rows.values()]),
        split_rms=np.sqrt(
            np.mean([r["split"] ** 2 for r in rows.values()], (0, 1))
        ).tolist(),
        **{
            k: interval([r[k].mean(-2) if r[k].ndim > 1 else r[k] for r in rows.values()])
            for k in (*keys, "spread", "mean", "annealed", "same")
        },
    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    for k in ("all_net", "positive", "c", "split_rms", "spread", "mean", "annealed", "same"):
        print(k, summary[k])
    for k in ("net", "raw"):
        print(k, "\n", np.round(summary[k]["mean"], 2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("mc", "bin", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--jobs", type=int, default=120)
    ap.add_argument("--poses", type=int, default=50000)
    ap.add_argument("--dilute-chunks", type=int, default=40)
    ap.add_argument("--dilute-start", type=int, default=0)
    ap.add_argument("--lattices", type=int, default=50)
    ap.add_argument("--lattice-chunks", type=int, default=210)
    ap.add_argument("--ids", nargs="+")
    ap.add_argument("--analyze", action="store_true")
    args = ap.parse_args()
    args.ids = args.ids or load(args.mc / "replica-entropy-1/summary.json")["ids"]
    if args.analyze:
        analyze(args)
        return
    args.out.mkdir(exist_ok=True)
    (args.out / "settings.json").write_text(json.dumps(vars(args), default=str))
    jobs = [
        (args, p, "dilute", args.dilute_start + i)
        for p in args.ids for i in range(args.dilute_chunks)
    ]
    jobs += [
        (args, p, "lattice", i) for p in args.ids for i in range(args.lattice_chunks)
    ]
    with ProcessPoolExecutor(args.jobs) as pool:
        for n, _ in enumerate(pool.map(chunk, jobs), 1):
            if n % 200 == 0:
                print(n, len(jobs), flush=True)


if __name__ == "__main__":
    main()
