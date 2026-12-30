"""Compare favorable pair contacts to the independent dilute bank and follow them in MC."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.special import softmax

from aeolotopic import dilute_poses
from gp_order import frames
from importance_b2 import score
from quenched import load
from stability_analysis import matches, relative


def persistence(keys, x, r, tail, last):
    index = {key: i for i, key in enumerate(keys)}
    if len(index) != len(keys):
        raise ValueError("duplicate pair at a sweep")
    t = np.array([key[0] for key in keys])
    new = np.array([(s - 10, i, j) not in index for s, i, j in keys]) & (t > 0)
    nxt = np.array([index.get((s + 10, i, j), -1) for s, i, j in keys])
    present = nxt >= 0
    same = present & matches(x, r, x[nxt], r[nxt])
    crossing = present & ~tail & tail[nxt]
    if np.any(t == 0) or np.any(np.diff(t) < 0):
        raise ValueError(
            "expected an empty initial graph and time-ordered observations"
        )
    # Label an observed episode by its first energy, not its eventual lifetime.
    entered_tail = tail.copy()
    for k, (s, i, j) in enumerate(keys):
        if not new[k]:
            entered_tail[k] = entered_tail[index[s - 10, i, j]]
    stats = dict(
        new_tail=tail[new].mean(),
        entry_weighted=entered_tail.mean(),
        residence_gain=entered_tail.mean() - tail[new].mean(),
        switching_gain=tail.mean() - entered_tail.mean(),
        entered_later=np.mean(~entered_tail & tail),
        left_later=np.mean(entered_tail & ~tail),
        occupied_tail=tail[t > 0].mean(),
        late_tail=tail[t > last // 2].mean(),
        contacts=int((t > 0).sum()),
        arrivals=int(new.sum()),
        crossings=int(crossing.sum()),
        close_crossings=int((crossing & same).sum()),
    )
    for label, mask in (("tail", tail), ("other", ~tail)):
        eligible = new & mask & (t < last)
        stats[label] = dict(
            count=int(eligible.sum()),
            present=int((eligible & present).sum()),
            same=int((eligible & same).sum()),
            still_tail=int((eligible & same & tail[nxt]).sum()),
        )
    return stats


def analyze(job):
    args, pid = job
    base = args.mc / "aeolotopic-1"
    shape = args.out / pid / "1/shape.json"
    n = load(base / "settings.json")["samples"]
    _, t, rot = dilute_poses(load(shape), int(pid, 36), n)
    binary = args.bin / "endpoint-virial"
    t, rot = t[n // 2 :], rot[n // 2 :]
    _, (kind, b1) = score(binary, args.mc / "stability-2" / pid, t, rot)
    ids = kind == 1
    calibration = load(base / pid / "calibration.json")
    if ids.sum() != calibration["validation"]:
        raise ValueError("dilute validation split changed")
    rows = []
    for rep in (1, 2, 3):
        folder = args.out / pid / str(rep)
        _, (hit, bank) = score(binary, folder, t[ids], rot[ids])
        if not np.all(hit == 1):
            raise ValueError("dilute contact support changed")
        ratio = np.exp(-bank).sum() / np.exp(-b1[ids]).sum()
        np.testing.assert_allclose(
            ratio, calibration["models"][f"{rep}/universal"]["validation_ratio"]
        )
        cutoff = np.quantile(bank, 0.05)
        keys, positions, rotations = [], [], []
        path = folder / "ml" / str(rep) / "trajectory.jsonl"
        for sweep, poses, edges in frames(
            args.bin / "crystal-probe", shape, path, 1000
        ):
            x, r = relative(poses, edges)
            keys.extend((sweep, i, j) for i, j in edges)
            positions.append(x)
            rotations.append(r)
        x, r = np.vstack(positions), np.vstack(rotations)
        _, (kind, energy) = score(
            binary, folder, x, Rotation.from_matrix(r.reshape(-1, 3, 3))
        )
        if not np.all(kind == 1):
            raise ValueError(f"trajectory contact support changed: {pid}/{rep}")
        stats = persistence(keys, x, r, energy <= cutoff, 1000)
        rows.append(
            dict(
                pid=pid,
                replica=rep,
                cutoff=cutoff,
                uniform_tail=np.mean(bank <= cutoff),
                boltzmann_tail=softmax(-bank)[bank <= cutoff].sum(),
                **stats,
            )
        )
    return rows


def summarize(groups):
    def means(group):
        close = [r["close_crossings"] / r["crossings"] for r in group]
        row = {
            key: np.mean([r[key] for r in group])
            for key in (
                "uniform_tail",
                "boltzmann_tail",
                "new_tail",
                "entry_weighted",
                "residence_gain",
                "switching_gain",
                "entered_later",
                "left_later",
                "occupied_tail",
                "late_tail",
            )
        }
        row["close_crossing_fraction"] = np.mean(close)
        for label in ("tail", "other"):
            for k in ("present", "same", "still_tail"):
                row[f"{label}_{k}"] = np.mean(
                    [r[label][k] / r[label]["count"] for r in group]
                )
        row["same_gain"] = row["tail_same"] - row["other_same"]
        return row

    proteins = [means(group) for group in groups]
    summary = {k: np.mean([p[k] for p in proteins]) for k in proteins[0]}
    gain = np.array([p["same_gain"] for p in proteins])
    boot = np.random.default_rng(123).choice(gain, (10000, len(groups))).mean(1)
    summary["same_gain_ci"] = np.quantile(boot, [0.025, 0.975]).tolist()
    summary["proteins_positive"] = int((gain > 0).sum())
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mc", type=Path)
    ap.add_argument("bin", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    ids = sorted({p for p, _ in load(args.out / "jobs.json")})
    with ProcessPoolExecutor(args.jobs) as pool:
        groups = list(pool.map(analyze, [(args, p) for p in ids]))
    summary = summarize(groups)
    (args.out / "tail.json").write_text(
        json.dumps(dict(summary=summary, groups=groups), allow_nan=False)
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
