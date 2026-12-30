"""Graph survival, alternative contacts, and cluster-paired stability contrasts."""

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr

from seeded_mc import arrays
from stability_screen import EPSILON

ARMS = ("hard", "ml", "well")
TIMES = list(range(0, 101, 10))


def relative(poses, edges, cell=None):
    x, r = arrays(poses)
    i, j = np.asarray(edges, dtype=int).reshape(-1, 2).T
    inv = r[i].transpose(0, 2, 1)
    dx = x[j] - x[i]
    if cell is not None:
        dx = dx - np.rint(dx @ np.array(cell["inverse"]).T) @ np.array(cell["matrix"]).T
    return (inv @ dx[..., None])[..., 0], (inv @ r[j]).reshape(-1, 9)


def matches(x, r, y, s):
    return (np.sum((x - y) ** 2, axis=-1) < 16) & (
        np.sum(r * s, axis=-1) > 1 + 2 * np.cos(np.deg2rad(25))
    )


def graph(n, edges):
    i, j = np.asarray(edges, dtype=int).reshape(-1, 2).T
    adj = csr_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    _, label = connected_components(adj, directed=False)
    degree = np.bincount(np.r_[i, j], minlength=n)
    return degree, int(np.bincount(label).max())


def templates(seed):
    # Include missing neighbors just outside the fragment, not just surviving edges.
    poses = seed["poses"] + [s for s in seed["sites"] if 0 in s["neighbors"]]
    neighbors = [j for i, j in seed["edges"] if i == 0] + list(
        range(len(seed["poses"]), len(poses))
    )
    return relative(poses, [(0, j) for j in neighbors])


def measure(poses, edges, seed, native, library, cell=None):
    n = len(seed["poses"])
    x, r = relative(poses, seed["edges"], cell)
    present = set(map(tuple, edges))
    kept = [
        e
        for e, ok in zip(seed["edges"], matches(x, r, *native), strict=True)
        if ok and tuple(e) in present
    ]
    degree, largest = graph(n, kept)
    x, r = relative(poses, edges, cell)
    like = matches(x[:, None, :], r[:, None, :], *library).any(axis=1)
    return dict(
        kept=len(kept),
        largest=largest,
        degree=degree.tolist(),
        contacts=len(edges),
        alternative=int((~like).sum()),
        seed_contacts=sum(j < n for i, j in edges),
        solution_contacts=sum(i >= n for i, j in edges),
    )


def analyze(job):
    binary, folder, record = job
    seed = json.loads((folder / "reference.json").read_text())
    props = json.loads((folder / "properties.json").read_text())
    native = relative(seed["poses"], seed["edges"])
    library = templates(seed)
    degree, largest = graph(len(seed["poses"]), seed["edges"])
    if largest != 32 or degree.max() > len(library[0]):
        raise ValueError(f"bad reference {folder}")
    paths = [(arm, rep, folder / arm / str(rep)) for rep in range(1, 4) for arm in ARMS]
    contacts = iter(
        subprocess.check_output(
            [
                "nice",
                binary,
                "contacts",
                folder / "shape.json",
                *(p / "trajectory.jsonl" for _, _, p in paths),
            ]
        ).splitlines()
    )
    starts = {}
    runs = {arm: [] for arm in ARMS}
    acceptance = {arm: [] for arm in ARMS}
    for arm, rep, p in paths:
        check = json.loads((p / "final_check.json").read_text())
        for key in ("chemistry", "well"):
            np.testing.assert_allclose(
                check[key + "_cached"],
                check[key + "_recomputed"],
                atol=1e-7,
                rtol=1e-10,
            )
        progress = [
            json.loads(line) for line in (p / "progress.jsonl").read_text().splitlines()
        ]
        np.testing.assert_allclose(
            progress[0]["chemistry"],
            0 if arm == "hard" else props["chemistry"],
            atol=1e-7,
        )
        if not progress[-1]["dock_attempts"] or progress[-1]["sweep"] != 100:
            raise ValueError(f"missing docking or incomplete {p}")
        acceptance[arm].append(
            progress[-1]["dock_accepted"] / progress[-1]["dock_attempts"]
        )
        frames = []
        with (p / "trajectory.jsonl").open() as traj:
            for t, line in zip(TIMES, traj, strict=True):
                f = json.loads(line)
                c = json.loads(next(contacts))
                if t != f["sweep"] or t != c["sweep"]:
                    raise ValueError(f"misaligned {p}")
                if not t and starts.setdefault(rep, f["poses"]) != f["poses"]:
                    raise ValueError(f"unmatched poses {p}")
                frame = measure(f["poses"], c["edges"], seed, native, library)
                if not t and (
                    frame["kept"] != len(seed["edges"])
                    or frame["alternative"]
                    or frame["contacts"] != frame["kept"]
                ):
                    raise ValueError(f"unexpected start {p}: {frame}")
                frames.append(frame)
        runs[arm].append(frames)
    row = dict(
        **record,
        packing=props["volume"] / record["cell_per_body"],
        full_degree=len(library[0]),
        initial=len(seed["edges"]),
        properties=props,
        acceptance=acceptance,
        runs=runs,
    )
    (folder / "survival.json").write_text(json.dumps(row, allow_nan=False))
    return row


def macro(values, labels):
    return np.array([values[labels == g].mean(axis=0) for g in np.unique(labels)])


def summarize(rows):
    labels = np.array([r["cluster"] for r in rows])
    summary = dict(monomers=len(rows), clusters=len(set(labels)), times=TIMES)

    def means(x):
        return macro(np.asarray(x), labels).mean(axis=0)

    initial = np.array([r["initial"] for r in rows])
    full = np.array([r["full_degree"] for r in rows])[:, None]
    deg = np.array([r["runs"]["ml"][0][0]["degree"] for r in rows])
    costs = np.array([r["properties"]["costs"] for r in rows])
    well = np.array([r["properties"]["well_counts"] for r in rows]) * EPSILON
    data = {}
    size = np.array([r["residues"] for r in rows])
    cutoffs = np.quantile(size, [1 / 3, 2 / 3])
    summary["residue_cutoffs"] = cutoffs.tolist()
    for arm in ARMS:

        def metric(key):
            return np.array(
                [[[f[key] for f in run] for run in r["runs"][arm]] for r in rows]
            ).mean(axis=1)

        frac = metric("kept") / initial[:, None]
        largest = metric("largest")
        alt = metric("alternative")
        docking = np.array([np.mean(r["acceptance"][arm]) for r in rows])
        data[arm] = dict(
            retention=frac[:, -1],
            largest=largest[:, -1],
            alternative=alt[:, -1],
            docking=docking,
        )
        final = metric("degree")[:, -1] / deg
        bins = {}
        for name, mask in [
            ("1-2", deg <= 2),
            ("3-4", (deg >= 3) & (deg <= 4)),
            ("5+", deg >= 5),
            ("interior", deg == full),
            ("surface", deg < full),
        ]:
            valid = mask.any(axis=1)

            def subset(x):
                return macro(
                    ((x * mask).sum(axis=1)[valid] / mask.sum(axis=1)[valid]),
                    labels[valid],
                ).mean()

            bins[name] = dict(
                n=int(mask.sum()),
                structures=int(valid.sum()),
                retention=subset(final),
                ml_cost=subset(costs),
                well_increment=subset(well),
            )
        result = dict(
            retention=means(frac).tolist(),
            largest=means(largest).tolist(),
            alternative=means(alt).tolist(),
            new_lattice_like=means(metric("contacts") - alt - metric("kept")).tolist(),
            by_size=[],
            degree=bins,
            seed_contacts=means(metric("seed_contacts")).tolist(),
            solution_contacts=means(metric("solution_contacts")).tolist(),
            half=int((frac[:, -1] >= 0.5).sum()),
            connected_half=int((largest[:, -1] >= 16).sum()),
        )
        for group in range(3):
            mask = np.searchsorted(cutoffs, size) == group
            result["by_size"].append(
                dict(
                    n=int(mask.sum()),
                    retention=macro(frac[mask, -1], labels[mask]).mean(),
                    docking=macro(docking[mask], labels[mask]).mean(),
                )
            )
        if arm != "hard":
            features = {
                k: np.array([r[k] for r in rows])
                for k in ("residues", "packing", "full_degree")
            }
            features["cost"] = (costs + (well if arm == "well" else 0)).mean(axis=1)
            features["b2"] = np.array([r["properties"][arm]["b2"] for r in rows])
            shares = np.array([r["properties"][arm]["max_share"] for r in rows])
            features["initial_edges"] = initial
            result["spearman"] = {
                k: spearmanr(macro(v, labels), macro(frac[:, -1], labels)).statistic
                for k, v in features.items()
            }
            result["b2_median"] = np.median(features["b2"])
            result["b2_unstable"] = int((shares > 0.1).sum())
            ok = shares <= 0.1
            result["b2_filtered_rho"] = spearmanr(
                macro(features["b2"][ok], labels[ok]), macro(frac[ok, -1], labels[ok])
            ).statistic
        summary[arm] = result
    for a, b in [("ml", "hard"), ("well", "ml")]:
        contrast = {}
        for key in data[a]:
            diff = macro(data[a][key] - data[b][key], labels)
            boot = (
                np.random.default_rng(123).choice(diff, (10000, len(diff))).mean(axis=1)
            )
            contrast[key] = [diff.mean(), *np.quantile(boot, [0.025, 0.975])]
        summary[a + "-" + b] = contrast
        contrast["structures_improved"] = int(
            (data[a]["retention"] > data[b]["retention"]).sum()
        )
        contrast["clusters_improved"] = int(
            (macro(data[a]["retention"] - data[b]["retention"], labels) > 0).sum()
        )
        contrast["retention_size_rho"] = spearmanr(
            macro(size, labels),
            macro(data[a]["retention"] - data[b]["retention"], labels),
        ).statistic
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("binary", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--ids", nargs="+")
    args = ap.parse_args()
    records = json.loads((args.out / "panel.json").read_text())
    jobs = [(args.binary, args.out / k, records[k]) for k in (args.ids or records)]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(analyze, jobs))
    if not args.ids:
        (args.out / "summary.json").write_text(
            json.dumps(summarize(rows), indent=2, allow_nan=False)
        )


if __name__ == "__main__":
    main()
