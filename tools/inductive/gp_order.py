"""Reference-free repeat networks in solution, with released crystal controls."""

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from stability_analysis import graph, matches, relative, templates


def network(poses, edges, cell=None):
    """Keep contacts that recur in either direction in their own aggregate."""
    n, m = len(poses), len(edges)
    i, j = np.asarray(edges, dtype=int).reshape(-1, 2).T
    adj = csr_matrix((np.ones(m), (i, j)), shape=(n, n))
    _, labels = connected_components(adj, directed=False)
    result = dict(aggregate=int(np.bincount(labels).max()), contacts=m)
    directed = np.column_stack((np.r_[i, j], np.r_[j, i]))
    x, r = relative(poses, directed, cell)
    a, b = cKDTree(x).query_pairs(4, output_type="ndarray").T
    dist = np.linalg.norm(x[a] - x[b], axis=1)
    trace = (r[a] * r[b]).sum(axis=1)
    for name, radius, degrees in (("strict", 2, 10), ("loose", 4, 25)):
        near = (dist <= radius) & (trace >= 1 + 2 * np.cos(np.deg2rad(degrees)))
        # A nearly self-inverse interface is still only one physical edge.
        u, v = a[near] % m, b[near] % m
        same = (u != v) & (labels[i[u]] == labels[i[v]])
        ids = np.unique(np.r_[u[same], v[same]])
        repeated = directed[ids]
        result[name] = dict(
            edges=repeated.tolist(),
            largest=graph(n, repeated)[1] if len(ids) else 1,
            disconnected=bool(np.any((u != v) & ~same)),
        )
    return result


def frames(binary, shape, path, last):
    contacts = subprocess.check_output([binary, "contacts", shape, path]).splitlines()
    with path.open() as stream:
        for t, line, raw in zip(range(0, last + 1, 10), stream, contacts, strict=True):
            frame, data = json.loads(line), json.loads(raw)
            if frame["sweep"] != t or data["sweep"] != t or len(frame["poses"]) != 256:
                raise ValueError(f"incomplete trajectory: {path}")
            yield t, frame["poses"], data["edges"]


def analyze(job):
    args, pid, rep = job
    folder = args.out / pid / str(rep)
    shape = folder / "shape.json"
    binary = args.bin / "crystal-probe"
    reference = json.loads(
        (args.mc / "stability-2" / pid / "reference.json").read_text()
    )
    library = templates(reference)
    rows = []
    for t, poses, edges in frames(
        binary, shape, folder / "ml" / str(rep) / "trajectory.jsonl", 1000
    ):
        stats = network(poses, edges)
        x, r = relative(poses, edges)
        registered = matches(x[:, None, :], r[:, None, :], *library).any(axis=1)
        rows.append(dict(sweep=t, native=int(registered.sum()), **stats))
    controls = {}
    for start in ("native", "periodic"):
        path = (
            args.mc
            / "aeolotopic-1"
            / pid
            / str(rep)
            / "repeat"
            / start
            / "ml"
            / str(rep)
        )
        for t, poses, edges in frames(binary, shape, path / "trajectory.jsonl", 100):
            if t == 100:
                controls[start] = network(poses, edges)
    return dict(pid=pid, replica=rep, frames=rows, controls=controls)


def summarize(rows):
    frames = [f for row in rows for f in row["frames"][1:]]
    result = dict(
        runs=len(rows),
        frames=len(frames),
        peak_aggregate=max(f["aggregate"] for f in frames),
        native_frames=sum(f["native"] > 0 for f in frames),
        native_runs=sum(any(f["native"] for f in row["frames"][1:]) for row in rows),
    )
    for t in (100, 500, 1000):
        result[str(t)] = {
            k: np.mean([row["frames"][t // 10][k] for row in rows])
            for k in ("contacts", "aggregate")
        }
    for key in ("strict", "loose"):
        result[key] = dict(
            repeat_runs=sum(
                any(f[key]["edges"] for f in row["frames"][1:]) for row in rows
            ),
            repeat_frames=sum(bool(f[key]["edges"]) for f in frames),
            disconnected_frames=sum(f[key]["disconnected"] for f in frames),
            max_network=max(f[key]["largest"] for f in frames),
            max_repeated_edges=max(len(f[key]["edges"]) for f in frames),
        )
        for start in ("native", "periodic"):
            sizes = [row["controls"][start][key]["largest"] for row in rows]
            result[key][start] = dict(
                min=min(sizes), median=np.median(sizes), max=max(sizes)
            )
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mc", type=Path)
    ap.add_argument("bin", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    jobs = json.loads((args.out / "jobs.json").read_text())
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(analyze, [(args, p, r) for p, r in jobs]))
    summary = summarize(rows)
    (args.out / "order.json").write_text(
        json.dumps(dict(summary=summary, rows=rows), allow_nan=False)
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
