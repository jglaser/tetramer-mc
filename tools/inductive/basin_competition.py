"""Compare equal-size P1 and seedless aggregate basins under fixed chemistry."""

import argparse
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from collective_selection import ARMS, contrasts
from gp_order import frames, network
from quenched import load
from stability_screen import simulate

SEED = 93


def connected_cut(edges, n):
    """Compact connected cut, independent of contact energies and orientations."""
    adj = {}
    for i, j in edges:
        adj.setdefault(i, set()).add(j)
        adj.setdefault(j, set()).add(i)
    unseen = set(adj)
    components = []
    while unseen:
        group = {min(unseen)}
        frontier = group.copy()
        while frontier:
            frontier = set.union(*(adj[i] for i in frontier)) - group
            group.update(frontier)
        unseen -= group
        components.append(group)
    group = max(components, key=len, default=set())
    if len(group) < n:
        return None
    order = [min(group, key=lambda i: (-len(adj[i]), i))]
    while len(order) < n:
        candidates = set.union(*(adj[i] for i in order)) - set(order)
        order.append(
            min(
                candidates,
                key=lambda i: (-len(adj[i].intersection(order)), -len(adj[i]), i),
            )
        )
    return order


def solution(job):
    args, pid, arm = job
    name = f"{pid}/{arm}"
    folder = args.out / name
    folder.mkdir(parents=True, exist_ok=True)
    for file in ("endpoint.json", "shape.json"):
        src = args.source / name / file
        if (folder / file).exists() and (
            folder / file
        ).read_bytes() != src.read_bytes():
            raise ValueError(f"changed inputs: {name}")
        shutil.copy(src, folder)
    (folder / "seed.json").write_text(json.dumps(dict(initial_surface_gap=1.5)))
    if simulate(args, (name, SEED, "ml"), sweeps=1000):
        raise RuntimeError(name)
    run = folder / "ml" / str(SEED)
    check = load(run / "final_check.json")
    np.testing.assert_allclose(
        check["chemistry_cached"], check["chemistry_recomputed"], atol=1e-7, rtol=1e-10
    )
    cuts = {}
    for t, poses, edges in frames(
        args.bin / "crystal-probe",
        folder / "shape.json",
        run / "trajectory.jsonl",
        1000,
    ):
        for n in (8, 32):
            ids = connected_cut(edges, n)
            if ids is not None:
                part = [poses[i] for i in ids]
                graph = [
                    [ids.index(i), ids.index(j)]
                    for i, j in edges
                    if i in ids and j in ids
                ]
                cuts[n] = dict(
                    sweep=t,
                    ids=ids,
                    poses=part,
                    contacts=len(graph),
                    strict=network(part, graph)["strict"]["largest"],
                )
    (folder / "cuts.json").write_text(json.dumps(cuts))


def crystal_cut(ref, n, contacts=None):
    xyz = np.array([p["position"] for p in ref["poses"]])
    # Inner two z layers contain a complete 2 x 2 x 2 corner.
    ids = list(range(len(xyz)))
    if contacts is not None:
        # Compact connected cuts with axis counts differing by at most one.
        extra = {
            7: [(-1, 0, -1), (-1, 0, 0), (0, -1, -1), (0, -1, 0)],
            8: [(-1, 0, 0), (0, -1, -1), (0, -1, 0), (0, 0, -1)],
            9: [(-1, 0, 0), (-1, 0, 1), (0, -1, 0), (0, -1, 1)],
        }
        sites = [(0, 0, 0), (0, 0, 1), (1, 0, 0), (0, 1, 0), *extra[contacts]]
        lattice = (
            np.column_stack([np.unique(x, return_inverse=True)[1] for x in xyz.T]) - 1
        )
        ids = [i for i, x in enumerate(lattice) if tuple(x) in sites]
    elif n == 8:
        ids = np.flatnonzero(
            (xyz[:, 0] <= 0)
            & (xyz[:, 1] <= 0)
            & (abs(xyz[:, 2]) < abs(xyz[:, 2]).max())
        ).tolist()
    edges = sum(i in ids and j in ids for i, j in ref["edges"])
    if len(ids) != n or edges != (contacts or {8: 12, 32: 63}[n]):
        raise ValueError("unexpected crystal cut")
    return [ref["poses"][i] for i in ids]


def integrate(job):
    args, pid, selector, phase, model, block = job
    folder = args.out / pid
    ref = folder / selector / f"{phase}-{args.label}.json"
    seed = 1951 + block
    result = json.loads(
        subprocess.check_output(
            [
                args.bin / "crystal-probe",
                "basin",
                folder / model,
                ref,
                str(seed),
                str(args.particles),
                str(args.steps),
            ]
        )
    )
    return dict(
        pid=pid, selector=selector, phase=phase, model=model, block=block, **result
    )


def compare(args, ids):
    n = args.size
    jobs = []
    for pid in ids:
        cuts = {s: load(args.out / pid / s / "cuts.json").get(str(n)) for s in ARMS}
        if not all(cuts.values()):
            print("incomplete size panel", pid, n)
            continue
        for s, cut in cuts.items():
            folder = args.out / pid / s
            poses = crystal_cut(
                load(args.source / pid / s / "reference.json"),
                n,
                cut["contacts"] if args.match_contacts else None,
            )
            for phase, points in (("crystal", poses), ("aggregate", cut["poses"])):
                (folder / f"{phase}-{args.label}.json").write_text(json.dumps(points))
                for m in ARMS:
                    for b in range(args.blocks):
                        jobs.append((args, pid, s, phase, m, b))
    if not jobs:
        raise ValueError("no complete comparisons")
    jobs.sort(
        key=lambda job: -(args.out / job[1] / job[2] / "shape.json").stat().st_size
    )
    with (
        (args.out / f"basins-{args.label}.jsonl").open("x") as stream,
        ThreadPoolExecutor(args.jobs) as pool,
    ):
        stream.write(json.dumps(vars(args), default=str) + "\n")
        for result in pool.map(integrate, jobs):
            stream.write(json.dumps(result, allow_nan=False) + "\n")
            stream.flush()


def advantages(gap):
    """Positive values favor the crystal. Axes: protein, selector, Hamiltonian."""
    return dict(
        universal=gap[:, 0, 0],
        matched=(gap[:, 1, 1] + gap[:, 2, 2]) / 2,
        fields_on_universal=gap[:, 0, 1:].mean(1) - gap[:, 0, 0],
        **contrasts(gap),
    )


def summarize(args):
    n = args.size
    with (args.out / f"basins-{args.label}.jsonl").open() as stream:
        config = json.loads(next(stream))
        rows = [json.loads(line) for line in stream]
    ids = sorted({r["pid"] for r in rows})
    index = {
        (r["phase"], r["pid"], r["selector"], r["model"], r["block"]): r for r in rows
    }
    blocks = config["blocks"]
    if not rows or len(index) != len(rows) or len(rows) != len(ids) * 18 * blocks:
        raise ValueError("incomplete basin comparison")

    def table(key):
        return np.array(
            [
                index[phase, p, s, m, b][key]
                for phase in ("crystal", "aggregate")
                for p in ids
                for s in ARMS
                for m in ARMS
                for b in range(blocks)
            ]
        ).reshape(2, len(ids), 3, 3, blocks)

    z = table("log_z")
    hard = table("log_hard")
    # Hard insertions precede tempering and share seeds across Hamiltonians.
    if np.any(np.ptp(hard, axis=3) > 1e-10):
        raise ValueError("hard reference changed")

    def pool(values):
        return (logsumexp(values, axis=-1) - np.log(values.shape[-1])) / n

    def gap(values):
        return values[0] - values[1]

    log_mass = pool(z)
    scores = advantages(gap(log_mass))
    # Compare the best among the same three candidates for each phase.
    best = gap(log_mass.max(axis=2))
    scores["best_field_gain"] = best[:, 1:].mean(1) - best[:, 0]
    for phase, values in zip(("crystal", "aggregate"), log_mass, strict=True):
        scores[phase + "_field_gain"] = contrasts(values)["matched_minus_no_field"]
    summary = dict(
        ids=ids,
        config=config,
        gap_matrix=gap(log_mass).mean(0).tolist(),
        mean_hard_gap=gap(pool(hard)).mean(0).tolist(),
        min_ess=np.quantile(table("min_ess"), [0, 0.5, 1]).tolist(),
        acceptance=np.quantile(table("acceptance"), [0, 0.5, 1]).tolist(),
        block_sd=np.quantile(z.std(axis=-1) / n, [0.5, 0.95, 1]).tolist(),
        contributions={},
    )
    boot = np.random.default_rng(123).integers(len(ids), size=(10000, len(ids)))
    for key, values in scores.items():
        summary["contributions"][key] = dict(
            mean=values.mean(),
            by_protein=values.tolist(),
            ci95=np.quantile(values[boot].mean(1), [0.025, 0.975]).tolist()
            if len(ids) > 1
            else None,
        )
    if blocks >= 2:
        summary["split"] = [
            {k: v.mean() for k, v in advantages(gap(pool(part))).items()}
            for part in np.array_split(z, 2, axis=-1)
        ]
    (args.out / f"summary-{args.label}.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)
    )
    print("proteins", ids)
    for k, v in summary["contributions"].items():
        print(k, round(v["mean"], 3), np.round(v["ci95"], 3) if v["ci95"] else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("bin", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--ids", nargs="+")
    ap.add_argument("--size", type=int, choices=(8, 32), default=8)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--particles", type=int, default=128)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--match-contacts", action="store_true")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--compare", action="store_true")
    mode.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()
    if args.match_contacts and args.size != 8:
        ap.error("contact-matched cuts require --size 8")
    args.label = "8-matched" if args.match_contacts else str(args.size)
    if args.analyze_only:
        summarize(args)
        return
    ids = args.ids or load(args.source / "summary.json")["ids"]
    if args.compare:
        compare(args, ids)
        summarize(args)
        return
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(solution, [(args, p, a) for a in ARMS for p in ids]))


if __name__ == "__main__":
    main()
