"""Matched B1 seedless trajectories and finite-time fragment growth screen."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation

from endpoint_mc import order
from orientation_mc import DOCK
from seeded_mc import arrays
from stability_analysis import graph, matches, relative, templates

SIZES = (2, 4, 8, 16, 32)


def prepare(source, out, ids):
    for pid in ids:
        ref = json.loads((source / pid / "reference.json").read_text())
        model = json.loads((source / pid / "endpoint.json").read_text())
        if model.get("endpoint_repeat") or len(ref["poses"]) != 32:
            raise ValueError(f"expected B1 and 32-body reference for {pid}")
        for size in (0, *SIZES):
            folder = out / pid / str(size)
            folder.mkdir(parents=True)
            cfg = dict(initial_surface_gap=1.5)
            if size:
                # lattice_fragment adds one contacting neighbor at a time.
                poses = ref["poses"][:size]
                center = np.mean([p["position"] for p in poses], axis=0)
                cfg["placed_free_poses"] = [
                    dict(p, position=(p["position"] - center).tolist()) for p in poses
                ]
                edges = [(i, j) for i, j in ref["edges"] if j < size]
                if graph(size, edges)[1] != size:
                    raise ValueError(f"disconnected fragment {pid}/{size}")
            (folder / "seed.json").write_text(json.dumps(cfg))


def simulate(args, source, job):
    pid, size, rep = job
    folder = args.out / pid / str(size)
    run = folder / str(rep)
    run.mkdir()
    cmd = [
        "nice",
        args.bin / "morph-mc",
        "run",
        "--shape",
        source / pid / "shape.json",
        "--seed-config",
        folder / "seed.json",
        "--seed-count",
        "0",
        "--free-bodies",
        "256",
        "--concentration-um",
        "2800",
        "--no-solvation",
        "--chemistry-model",
        source / pid / "endpoint.json",
        "--sweeps",
        "100" if size else "1000",
        "--sample-every",
        "10",
        "--seed",
        str(rep),
        "--out",
        run,
        "--dock-repeat-fraction",
        "0.5",
        "--dock-repeat-local",
        *DOCK,
        "--cluster-probability",
        str(args.cluster_probability),
        "--gca-probability",
        str(args.gca_probability),
    ]
    with (run / "run.log").open("w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)


def registered_components(n, size, registered):
    """Exclude detached solution clusters from the released fragment's size."""
    i, j = np.asarray(registered, dtype=int).reshape(-1, 2).T
    adj = csr_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    _, labels = connected_components(adj, directed=False)
    counts = np.bincount(labels)
    largest = int(counts.max())
    if size == 0:
        return largest, 0, 0
    seeded = np.unique(labels[:size])
    recruits = np.isin(labels[size:], seeded).sum()
    return largest, int(counts[seeded].max()), int(recruits)


def analyze(args, source, job):
    pid, size, rep = job
    run = args.out / pid / str(size) / str(rep)
    check = json.loads((run / "final_check.json").read_text())
    np.testing.assert_allclose(
        check["chemistry_cached"], check["chemistry_recomputed"], atol=1e-7, rtol=1e-10
    )
    if not 0 <= check["memory_sum_relative_error"] < 1e-7:
        raise ValueError(f"memory drift {run}")
    traj = run / "trajectory.jsonl"
    ref = json.loads((source / pid / "reference.json").read_text())
    library = templates(ref)
    initial = [e for e in ref["edges"] if e[1] < size]
    native = relative(ref["poses"], initial)
    config = json.loads((run / "config.json").read_text())
    for key in ("cluster_probability", "gca_probability"):
        if config[key] != getattr(args, key):
            raise ValueError(f"unexpected {key} in {run}")
    progress = json.loads((run / "progress.jsonl").read_text().splitlines()[-1])
    moves = {k: v for k, v in progress.items() if k.startswith(("cluster_", "gca_"))}
    if not size and not (args.cluster_probability or args.gca_probability):
        pilot = source.parent / "repeat-local-1" / pid / "trajectory.jsonl"
        if not traj.read_bytes().startswith(pilot.read_bytes()):
            raise ValueError(f"seedless prefix mismatch {pid}")
    contacts = subprocess.check_output(
        [args.bin / "crystal-probe", "contacts", source / pid / "shape.json", traj]
    ).splitlines()
    frames = []
    with traj.open() as stream:
        for t, line, contact in zip(
            range(0, 101 if size else 1001, 10), stream, contacts, strict=True
        ):
            frame, data = json.loads(line), json.loads(contact)
            poses, edges = frame["poses"], data["edges"]
            if frame["sweep"] != t or data["sweep"] != t or len(poses) != 256:
                raise ValueError(f"incomplete trajectory {run}")
            x, r = relative(poses, edges)
            ok = matches(x[:, None, :], r[:, None, :], *library).any(axis=1)
            reg = [e for e, hit in zip(edges, ok, strict=True) if hit]
            largest, seeded, recruits = registered_components(len(poses), size, reg)
            present = set(map(tuple, edges))
            retained = sum(
                tuple(e) in present
                for e, hit in zip(
                    initial, matches(*relative(poses, initial), *native), strict=True
                )
                if hit
            )
            if not t and (sorted(edges) != sorted(initial) or seeded != size):
                raise ValueError(f"unexpected initial graph {run}: {seeded}, {edges}")
            pos, rot = arrays(poses)
            aggregate, multiplicity = order(pos, Rotation.from_matrix(rot), edges)
            frames.append(
                dict(
                    sweep=t,
                    contacts=len(edges),
                    aggregate=aggregate,
                    multiplicity=multiplicity,
                    registered_edges=len(reg),
                    retained=retained,
                    largest=largest,
                    seeded=seeded,
                    recruits=recruits,
                )
            )
    if progress["sweep"] != frames[-1]["sweep"]:
        raise ValueError(f"incomplete move counters {run}")
    return dict(pid=pid, size=size, replica=rep, frames=frames, moves=moves)


def summarize(rows):
    summary = {}
    for n in SIZES:
        runs = [r["frames"] for r in rows if r["size"] == n]
        final = np.array([f[-1]["seeded"] for f in runs])
        summary[str(n)] = dict(
            runs=len(runs),
            grown=int((final > n).sum()),
            unchanged=int((final == n).sum()),
            shrunk=int((final < n).sum()),
            dissolved=int((final == 1).sum()),
            mean_final=float(final.mean()),
            mean_edge_retention=float(
                np.mean([f[-1]["retained"] / f[0]["retained"] for f in runs])
            ),
            ever_grown=sum(any(x["seeded"] > n for x in f) for f in runs),
            ever_recruited=sum(any(x["recruits"] for x in f) for f in runs),
        )
    frames = [x for r in rows if not r["size"] for x in r["frames"] if x["sweep"]]
    summary["seedless"] = dict(
        frames=len(frames),
        max_aggregate=max(x["aggregate"] for x in frames),
        max_registered=max(x["largest"] for x in frames),
        registered_frames=sum(x["registered_edges"] > 0 for x in frames),
        repeat_frames=sum(x["multiplicity"] > 1 for x in frames),
    )
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("bin", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--target", help="Restrict the panel to one protein")
    ap.add_argument("--cluster-probability", type=float, default=0.0)
    ap.add_argument("--gca-probability", type=float, default=0.0)
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()
    if not (0 <= args.cluster_probability <= 1 and 0 <= args.gca_probability <= 1):
        ap.error("move probabilities must be between zero and one")
    if not args.analyze_only and args.out.exists():
        ap.error("choose a fresh output directory or use --analyze-only")
    mc = args.root / "mc"
    source = mc / "stability-2"
    ids = list(json.loads((mc / "repeat-local-1/summary.json").read_text())["runs"])
    if args.target:
        if args.target not in ids:
            ap.error(f"unknown target {args.target}")
        ids = [args.target]
    panel = json.loads((source / "panel.json").read_text())
    ids.sort(key=lambda p: -panel[p]["atoms"])
    jobs = [(p, 0, 1) for p in ids] + [
        (p, n, r) for p in ids for r in range(1, 4) for n in SIZES
    ]
    with ThreadPoolExecutor(args.jobs) as pool:
        if not args.analyze_only:
            prepare(source, args.out, ids)
            list(pool.map(lambda j: simulate(args, source, j), jobs))
        rows = list(pool.map(lambda j: analyze(args, source, j), jobs))
    summary = summarize(rows)
    (args.out / "summary.json").write_text(
        json.dumps(dict(summary=summary, rows=rows), allow_nan=False)
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
