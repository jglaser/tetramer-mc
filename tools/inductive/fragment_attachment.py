"""Registered single-site attachment to nested, frozen 6IZY fragments at +10."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from basin_competition import connected_cut
from field_crossing import MODELS
from gp_order import frames, network
from quenched import load
from site_free_energy import summarize
from solid_validation import PID, RHO

SIZES = (2, 4, 8, 12, 16, 24, 32, 48, 64)
PACKS = {"B1": 56605, "f0": 66033, "f1": 21113}


def lattice_sites():
    """Complete successive rectangular layers, including the first site after 64."""
    sites = [(0, 0, 0)]
    lengths = [1, 1, 1]
    for axis in (0, 1, 2, 0, 0, 1, 1, 2, 2, 0):
        layer = [range(n) for n in lengths]
        layer[axis] = [lengths[axis]]
        sites.extend(product(*layer))
        lengths[axis] += 1
    return sites


def lattice(cell):
    q = cell["poses"][0]["orientation"]
    spacing = np.min([p["position"] for p in cell["poses"]], axis=0) * 2
    return [dict(position=(spacing * s).tolist(), orientation=q) for s in lattice_sites()]


def aggregate(args, seed):
    folder = args.mc / (
        f"gp-emergence-1/{PID}/3"
        if seed == 3
        else f"basin-competition-1/{PID}/universal"
    )
    trajectory = folder / "ml" / str(seed) / "trajectory.jsonl"
    for t, poses, edges in frames(args.binary, folder / "shape.json", trajectory, 1000):
        if t == 970:
            ids = connected_cut(edges, 65)
            if ids is None:
                break
            part = [poses[i] for i in ids]
            graph = [
                (ids.index(i), ids.index(j)) for i, j in edges if i in ids and j in ids
            ]
            if network(part, graph)["strict"]["largest"] != 1:
                raise ValueError("repeated contact in control")
            return part, graph
    raise ValueError("missing 65-body control")


def removable(n, graph):
    """Most coordinated site that leaves a connected parent; ties by index."""
    edges = [e for e in graph if max(e) < n]
    return max(
        (sum(i in e for e in edges), i)
        for i in range(n)
        if connected_cut([e for e in edges if i not in e], n - 1) is not None
    )[1]


def prepare(args):
    root = args.mc / "solid-validation-10" / PID
    paths = {m: lattice(load(root / f"cell-{i}.json")) for m, i in PACKS.items()}
    graphs = {}
    for seed in (3, 93):
        name = f"disordered-{seed}"
        paths[name], graphs[name] = aggregate(args, seed)
    for name, poses in paths.items():
        for n in args.sizes:
            part = poses[:n]
            if args.most_connected and name in graphs and n > 2:
                part.append(part.pop(removable(n, graphs[name])))
            xyz = np.array([p["position"] for p in part])
            centered = [
                dict(p, position=x.tolist())
                for p, x in zip(part, xyz - xyz.mean(0), strict=True)
            ]
            for m in MODELS:
                folder = args.out / name / str(n) / m
                folder.mkdir(parents=True)
                (folder / "shape.json").symlink_to((root / "shape.json").resolve())
                (folder / "endpoint.json").symlink_to((root / f"{m}.json").resolve())
                (folder / "reference.json").write_text(json.dumps(dict(poses=centered)))
    (args.out / "settings.json").write_text(
        json.dumps(
            dict(
                paths=list(paths),
                sizes=args.sizes,
                blocks=args.blocks,
                samples=args.samples,
                anneal=args.anneal,
                most_connected=args.most_connected,
                confirm=args.confirm,
                seed=args.seed,
                rho=RHO,
            )
        )
    )


def measure(args, job):
    name, n, m, block = job
    folder = args.out / name / str(n) / m
    path = folder / f"{block}.json"
    if not path.exists():
        seed = args.seed + n * 1000 + block
        raw = subprocess.check_output(
            [
                args.binary,
                "site",
                folder,
                str(n - 1),
                str(args.samples),
                str(seed),
                "--anneal",
                str(args.anneal),
            ]
        )
        json.loads(raw)
        path.write_bytes(raw)


def log_e_lower(blocks):
    """Lower bound on log mixture e-value for H0: rho*K <= 1."""
    b = 10.0 ** np.arange(-6, -0.9, 0.5)
    log_e = np.zeros_like(b)
    for r in blocks:
        mass = RHO * r["samples"] * r["K"]
        # Jensen with weights x/sum(x): log(1+c*x)/x is convex for x>=0.
        log_e += r["samples"] * np.log1p(-b) + r["ess"] * np.log1p(
            b * mass / ((1 - b) * r["ess"])
        )
    return logsumexp(log_e) - np.log(len(b))


def estimate(blocks):
    k = np.array([r["K"] for r in blocks])
    if len({r["degree"] for r in blocks}) != 1 or not np.all(k > 0):
        raise ValueError("inconsistent site")
    stats = summarize(blocks, RHO / 6.02214076e-10)
    halves = [-np.log(RHO * v.mean()) for v in np.split(k, 2)]
    loo = -np.log(RHO * (k.sum() - k) / (len(k) - 1))
    return dict(
        degree=blocks[0]["degree"],
        gap=-stats["detach_kt"],
        log_e_lower=log_e_lower(blocks),
        ess=stats["ess"],
        peak=stats["max_share"],
        halves=halves,
        jackknife_se=loo.std() * np.sqrt(len(k) - 1),
        passes_screen=bool(
            stats["ess"] >= 50
            and stats["max_share"] <= 0.1
            and abs(halves[1] - halves[0]) <= 1
        ),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("mc", "binary", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=sorted(set(SIZES) | {n + 1 for n in SIZES}),
    )
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--anneal", type=int, default=4)
    ap.add_argument("--most-connected", action="store_true")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--seed", type=int, default=310000)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--analyze", action="store_true")
    args = ap.parse_args()
    if args.confirm:
        args.most_connected = True
        args.sizes = list(SIZES[2:])
        args.seed = 510000
    if not args.analyze:
        if (
            min(args.sizes) < 2
            or max(args.sizes) > 65
            or args.blocks < 2
            or args.blocks % 2
            or args.blocks > 1000
            or args.samples <= 0
            or args.anneal < 0
            or len(set(args.sizes)) != len(args.sizes)
        ):
            ap.error("need 2..65 sites and an even block count")
        args.out.mkdir(parents=True)
        prepare(args)
    cfg = load(args.out / "settings.json")
    sites = list(product(cfg["paths"], cfg["sizes"], MODELS))
    if cfg.get("confirm", False):
        sites = [
            (p, n, m)
            for p, n, m in sites
            if p == m or (p == "disordered-93" and n in (48, 64))
        ]
    if not args.analyze:
        with ThreadPoolExecutor(args.jobs) as pool:
            list(
                pool.map(
                    lambda job: measure(args, job),
                    [(*s, b) for b in range(cfg["blocks"]) for s in sites],
                )
            )
    result = {}
    for name, n, m in sites:
        folder = args.out / name / str(n) / m
        blocks = [load(folder / f"{b}.json") for b in range(cfg["blocks"])]
        if any(
            r["site"] != n - 1
            or r["seed"] != cfg.get("seed", 310000) + n * 1000 + b
            or r["samples"] != cfg["samples"]
            or r["anneal"] != cfg["anneal"]
            for b, r in enumerate(blocks)
        ):
            raise ValueError(f"inconsistent site blocks: {folder}")
        row = estimate(blocks)
        row["favorable"] = bool(row["log_e_lower"] >= np.log(len(sites) / 0.05))
        result.setdefault(name, {}).setdefault(n, {})[m] = row
    (args.out / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
