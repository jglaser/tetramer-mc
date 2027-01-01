"""Repeat content of B1 aggregates and the field response it predicts.

Sample a dense B1 fluid, record the unit-norm atom incidence h(e) of every
contact, and evaluate for frozen atom fields z, with S_z = sum_e [sigma z.h(e) - c_z]:

  frozen    <S_z>/N               probabilities unchanged (lower bound on the gain)
  exact     log <exp S_z> / N     one-step reweighting of the B1 ensemble
  annealed  log E_z <exp S_z> / N Jensen upper bound on the field-averaged gain
  slope     sigma^2 (<|B - <B>|^2> - <M> v) / 2N, B = sum_e (h(e) - mu)

The cross term Q = sum_{e != f} (h(e)-mu).(h(f)-mu) in |B|^2 is the repeat content.
"""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.sparse import load_npz, save_npz
from scipy.spatial.transform import Rotation
from scipy.special import logsumexp

from field_crossing import PRESSURE, model, reach
from packing_scaling import SIGMAS, bank, energies, field, incidence, interval
from quenched import load

IMAGES = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)])


def sample(args, pid, seed):
    root = args.out / pid
    out = root / f"frames-{seed}.jsonl"
    if not out.exists():
        tmp = out.with_suffix(".tmp")
        cmd = [args.bin / "crystal-probe", "phase", root, str(seed), str(args.sweeps)]
        cmd += ["--pressure", str(PRESSURE), "--fill", str(args.n)]
        with tmp.open("w") as stream:
            subprocess.run(cmd, stdout=stream, check=True)
        tmp.replace(out)
    return [json.loads(x) for x in out.read_text().splitlines()]


def contacts(args, pid, seed):
    """Incidence rows of all contacts in the retained frames of one trajectory."""
    root = args.out / pid
    path = root / f"contacts-{seed}.npz"
    if not path.exists():
        frames = [f for f in sample(args, pid, seed) if f["sweep"] >= args.sweeps // 2]
        radius = reach(load(root / "shape.json"))
        x, q, frame = [], [], []
        for k, f in enumerate(frames):
            pos = np.array([p["position"] for p in f["poses"]])
            rot = Rotation.from_quat([p["orientation"] for p in f["poses"]], scalar_first=True)
            cell = np.array(f["matrix"])
            for i, j in f["edges"]:
                d = pos[j] - pos[i] + IMAGES @ cell.T
                d = d[np.linalg.norm(d, axis=1) < radius]
                x.append(rot[i].inv().apply(d))
                q.append(np.tile((rot[i].inv() * rot[j]).as_quat(), (len(d), 1)))
                frame += [k] * len(d)
        kind, e, h = incidence(
            args.bin / "endpoint-virial", root, np.concatenate(x), Rotation.from_quat(np.concatenate(q))
        )
        save_npz(root / f"contacts-{seed}-h", h)
        np.savez(path, frame=np.array(frame)[kind == 1], energy=e[kind == 1], frames=len(frames),
                 edges=sum(len(f["edges"]) for f in frames))
    d = np.load(path)
    return d["frame"], int(d["frames"]), int(d["edges"]), load_npz(root / f"contacts-{seed}-h.npz")


def prepare(args, pid):
    root = args.out / pid
    if root.exists():
        return
    root.mkdir(parents=True)
    src = args.mc / "replica-entropy-1" / pid / "zero"
    (root / "shape.json").write_text((src / "shape.json").read_text())
    chem = model(args.mc, pid, None, args.eps)
    if args.field is not None:
        # Aggregates formed under one frozen field, with its calibrated offset.
        c = energies(args.bank, pid, (args.field,))[3][0, SIGMAS.index(args.sigma)]
        chem = model(args.mc, pid, None, args.eps, args.field, args.sigma, c)
    (root / "endpoint.json").write_text(json.dumps(chem))
    side = ((args.n + 1) / PRESSURE) ** (1 / 3)
    (root / "cell.json").write_text(
        json.dumps(dict(matrix=(side * np.eye(3)).tolist(), inverse=(np.eye(3) / side).tolist(), poses=[]))
    )


def analyze(args, pid):
    dil, hd = bank(args.bank, pid, "dilute")
    w = -dil["energy"]
    p = np.exp(w - logsumexp(w))
    mu = hd.T @ p
    v = float(p @ np.asarray(hd.multiply(hd).sum(1)).ravel() - mu @ mu)
    z = np.stack([field(pid, i, hd.shape[1]) for i in range(args.fields)], 1)
    proj = hd @ z
    runs = []
    for seed in args.seeds:
        frame, count, edges, h = contacts(args, pid, seed)
        one = np.zeros((count, len(frame)))
        one[frame, np.arange(len(frame))] = 1
        runs.append(dict(m=one.sum(1), edges=edges / count, hz=one @ (h @ z), b=one @ h.toarray() - one.sum(1)[:, None] * mu[None, :],
                         own=one @ (np.asarray(h.multiply(h).sum(1)).ravel() - 2 * (h @ mu) + mu @ mu)))
    m = np.concatenate([r["m"] for r in runs])
    b = np.concatenate([r["b"] for r in runs])
    own = np.concatenate([r["own"] for r in runs])
    hz = np.concatenate([r["hz"] for r in runs])
    block = np.concatenate([[k] * len(r["m"]) for k, r in enumerate(runs)])
    n = args.n
    norm = (b * b).sum(1)
    out = dict(
        contacts=float(m.mean() / n), listed_edges=float(np.mean([r["edges"] for r in runs]) / n),
        v=v, mu_norm=float(mu @ mu),
        own=float((own / m).mean()),
        repeat=float(((norm - own) / m).mean()),
        between=float(((b.mean(0)) ** 2).sum() / m.mean()),
        slope=float(((b - b.mean(0)) ** 2).sum(1).mean() - m.mean() * v) / (2 * n),
        sigma={},
    )
    for sig in SIGMAS:
        c = logsumexp(w[:, None] + sig * proj, axis=0) - logsumexp(w)
        s = sig * hz - m[:, None] * c[None, :]
        exact = (logsumexp(s, axis=0) - np.log(len(s))) / n
        by_block = np.stack([(logsumexp(s[block == k], axis=0) - np.log((block == k).sum())) / n
                             for k in range(len(runs))])
        out["sigma"][str(sig)] = dict(
            offset=float(c.mean()),
            frozen=float(s.mean() / n),
            exact=interval(exact),
            exact_block=float(by_block.mean()),
            annealed=float((logsumexp(s) - np.log(s.size)) / n),
            second=float(sig**2 * out["slope"]),
            f0=float(exact[0]), f1=float(exact[1]),
            f0_frozen=float(s[:, 0].mean() / n), f1_frozen=float(s[:, 1].mean() / n),
        )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("mc", "bin", "bank", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--eps", type=float, default=6.0)
    ap.add_argument("--sweeps", type=int, default=2000)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(71, 79)))
    ap.add_argument("--fields", type=int, default=32)
    ap.add_argument("--field", type=int, help="sample under this frozen field instead of B1")
    ap.add_argument("--sigma", type=float, default=2.0)
    ap.add_argument("--jobs", type=int, default=96)
    args = ap.parse_args()
    for pid in args.ids:
        prepare(args, pid)
    jobs = [(pid, s) for pid in args.ids for s in args.seeds]
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(lambda j: sample(args, *j), jobs))
        list(pool.map(lambda j: contacts(args, *j), jobs))
    result = {pid: analyze(args, pid) for pid in args.ids}
    (args.out / "summary.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
