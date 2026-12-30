"""Cross repetition with cycle rank in contact-matched eight-body basin libraries."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from basin_competition import crystal_cut
from gp_order import frames, network
from quenched import load
from replica_entropy import N, descriptors, overlap
from reselection import MODELS, SWEEPS, effects, integrate, paired, pooled

EDGES = (7, 8, 9, 12)
PER_SOURCE = 4


def connected_sets(edges, rng):
    """Enumerate connected induced sets once, excluding earlier sibling roots."""
    adj = {}
    for i, j in edges:
        adj.setdefault(i, set()).add(j)
        adj.setdefault(j, set()).add(i)

    def visit(nodes, frontier, excluded, count):
        if len(nodes) == N:
            if count in EDGES:
                yield count, sorted(nodes)
            return
        for v in rng.permutation(sorted(frontier)):
            v = int(v)
            frontier.remove(v)
            total = count + len(adj[v] & nodes)
            if total + N - len(nodes) - 1 <= max(EDGES):
                yield from visit(
                    nodes | {v},
                    frontier | (adj[v] - nodes - excluded),
                    excluded.copy(),
                    total,
                )
            excluded.add(v)

    excluded = set()
    for v in rng.permutation(sorted(adj)):
        v = int(v)
        yield from visit({v}, adj[v] - excluded, excluded.copy(), 0)
        excluded.add(v)


def loop_length(links):
    """Strip leaves from a connected unicyclic graph."""
    vertices = set(range(N))
    while True:
        degree = Counter(v for edge in links if set(edge) <= vertices for v in edge)
        core = {v for v in vertices if degree[v] >= 2}
        if core == vertices:
            return len(core)
        vertices = core


def collect(job):
    args, pid, model = job
    rng = np.random.default_rng([int(pid, 36), 401])
    src = args.runs / pid / "solution" / model
    candidates = {e: [] for e in EDGES}
    for path in sorted((src / "ml").glob("*/trajectory.jsonl")):
        snapshots = [
            s
            for s in frames(
                args.bin / "crystal-probe", src / "shape.json", path, SWEEPS
            )
            if s[0] >= 300
        ]
        rng.shuffle(snapshots)
        for t, poses, edges in snapshots:
            taken = set()
            for k, (e, ids) in enumerate(connected_sets(edges, rng)):
                if k >= 3000:
                    break
                if e in taken or len(candidates[e]) >= 3 * PER_SOURCE:
                    continue
                part = [poses[i] for i in ids]
                links = [
                    (ids.index(i), ids.index(j))
                    for i, j in edges
                    if i in ids and j in ids
                ]
                if len(links) != e:
                    raise ValueError("incorrect induced edge count")
                if network(part, links)["strict"]["largest"] != 1:
                    continue
                candidates[e].append(
                    dict(
                        seed=path.parent.name, sweep=t, ids=ids, poses=part, links=links
                    )
                )
                taken.add(e)
            if all(len(c) >= 3 * PER_SOURCE for c in candidates.values()):
                break
    (args.out / pid / f"{model}.json").write_text(json.dumps(candidates))


def prepare(args, pid):
    folder = args.out / pid
    sources = [load(folder / f"{m}.json") for m in MODELS]
    bank = load(args.runs / pid / "crystals.json")
    counts = {}
    for e in EDGES:
        streams = [iter(src[str(e)]) for src in sources]
        features = []
        labels = []
        for i in range(PER_SOURCE * len(MODELS)):
            for row in streams[i % len(MODELS)]:
                f = descriptors(row["poses"])
                if any(overlap(f, g) == 1 for g in features):
                    continue
                features.append(f)
                labels.append(dict(model=MODELS[i % len(MODELS)], **row))
                break
            else:
                break
        n = len(labels) // len(MODELS) * len(MODELS)
        features = []
        cuts = []
        for i in range(n):
            points = crystal_cut(bank[i], N, None if e == 12 else e)
            f = descriptors(points)
            if any(overlap(f, g) == 1 for g in features):
                # Preserve a common P1 prefix and complete discovery triplets.
                n = i // len(MODELS) * len(MODELS)
                break
            features.append(f)
            cuts.append(points)
        counts[e] = n
        (folder / f"sources-{e}.json").write_text(json.dumps(labels[:n]))
        for i, row in enumerate(labels[:n]):
            (folder / f"crystal{e}-{i}.json").write_text(json.dumps(cuts[i]))
            (folder / f"aggregate{e}-{i}.json").write_text(json.dumps(row["poses"]))
    return counts


def paired_tree(ids, poses, edges):
    """Replace one degree-two cycle vertex by a leaf outside the cut."""
    adj = [set() for _ in poses]
    for i, j in edges:
        adj[i].add(j)
        adj[j].add(i)
    nodes = set(ids)
    for v in ids:
        if len(adj[v] & nodes) != 2:
            continue
        rest = nodes - {v}
        seen = set()
        todo = {min(rest)}
        while todo:
            u = todo.pop()
            seen.add(u)
            todo.update((adj[u] & rest) - seen)
        if seen != rest:
            continue
        for w in sorted(set.union(*(adj[u] for u in rest)) - nodes):
            if len(adj[w] & rest) != 1:
                continue
            new = sorted(rest | {w})
            part = [poses[i] for i in new]
            links = [
                (new.index(i), new.index(j)) for i, j in edges if i in new and j in new
            ]
            if len(links) == 7 and network(part, links)["strict"]["largest"] == 1:
                return new, part


def siblings(job):
    args, p = job
    folder = args.out / p
    rows = load(folder / "sources-8.json")
    snapshots = {}
    selected = {m: [] for m in MODELS}
    features = []
    for i, row in enumerate(rows):
        m, seed = row["model"], row["seed"]
        src = args.runs / p / "solution" / m
        if (m, seed) not in snapshots:
            snapshots[m, seed] = {
                t: (poses, edges)
                for t, poses, edges in frames(
                    args.bin / "crystal-probe",
                    src / "shape.json",
                    src / "ml" / seed / "trajectory.jsonl",
                    SWEEPS,
                )
            }
        poses, edges = snapshots[m, seed][row["sweep"]]
        if [poses[j] for j in row["ids"]] != row["poses"]:
            raise ValueError("source changed")
        tree = paired_tree(row["ids"], poses, edges)
        if tree is None:
            continue
        _, part = tree
        f = descriptors(part)
        if any(overlap(f, g) == 1 for g in features):
            continue
        features.append(f)
        selected[m].append(i)
        (folder / f"sibling-{i}.json").write_text(json.dumps(part))
    return [i for triplet in zip(*selected.values()) for i in triplet]


def score(args, counts):
    # Only evaluate strata with a matched cyclic comparison.
    jobs = [
        (args, p, f"{family}{e}", i, m, b)
        for p, c in counts.items()
        if c["8"]
        for e in EDGES
        for i in range(c[str(e)])
        for family in ("aggregate", "crystal")
        for m in MODELS
        for b in range(args.blocks)
    ]
    run_jobs(args, jobs, "weights.jsonl")


def run_jobs(args, jobs, file):
    with (
        (args.out / file).open("x") as stream,
        ThreadPoolExecutor(args.jobs) as pool,
    ):
        for row in pool.map(integrate, jobs):
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()


def contrast(z):
    # Protein, edge stratum, family, model, basin. Prefix sizes may vary
    # by protein, but never between ranks or between the two families.
    mass = logsumexp(z, axis=-1) / N
    shift = mass[..., 1:].mean(-1) - mass[..., 0]
    gain = shift[:, :, 1] - shift[:, :, 0]
    return dict(
        gain=paired(gain),
        interaction=paired(gain[:, 1:] - gain[:, :1]),
        aggregate=paired(shift[:, :, 0]),
        crystal=paired(shift[:, :, 1]),
    )


def analyze(args, counts, pairs=None):
    raw = {}
    for file in (
        ["weights.jsonl", "siblings.jsonl"] if pairs is not None else ["weights.jsonl"]
    ):
        with (args.out / file).open() as stream:
            for r in map(json.loads, stream):
                key = r["pid"], r["phase"], r["model"], r["index"], r["block"]
                if key in raw:
                    raise ValueError(f"duplicate block: {key}")
                raw[key] = r
    result = dict(counts=counts, min_ess=min(r["min_ess"] for r in raw.values()))
    for end in range(1, len(EDGES)):
        edges = EDGES[: end + 1]
        sizes = {p: min(c[str(e)] for e in edges) for p, c in counts.items()}
        if pairs is not None:
            if end > 1:
                break
            sizes = {p: len(indices) for p, indices in pairs.items()}
        ids = [p for p in sizes if sizes[p]]
        if not ids:
            continue
        z = np.full(
            (len(ids), len(edges), 2, len(MODELS), max(sizes.values()), args.blocks),
            -np.inf,
        )
        for j, p in enumerate(ids):
            for k, e in enumerate(edges):
                for f, family in enumerate(("aggregate", "crystal")):
                    for i in range(sizes[p]):
                        for b in range(args.blocks):
                            phase = f"{family}{e}"
                            idx = i
                            if pairs is not None and family == "aggregate":
                                idx = pairs[p][i]
                                if e == 7:
                                    phase = "sibling"
                            rows = [raw[p, phase, m, idx, b] for m in MODELS]
                            if not np.ptp([r["log_hard"] for r in rows]) < 1e-10:
                                raise ValueError("unpaired hard reference")
                            values = [r["log_z"] for r in rows]
                            if not np.isfinite(values).all():
                                raise ValueError("nonfinite log mass")
                            z[j, k, f, :, i, b] = values
        full = pooled(z)
        stats = contrast(full)
        stats.update(
            ids=ids,
            sizes=[sizes[p] for p in ids],
            edges=edges,
            loop_lengths=Counter(
                loop_length(row["links"])
                for p in ids
                for i, row in enumerate(load(args.out / p / "sources-8.json"))
                if (i in pairs[p] if pairs is not None else i < sizes[p])
            ),
            blocks=[
                contrast(block)["interaction"]["mean"]
                for block in np.moveaxis(z, -1, 0)
            ],
            common_size=contrast(full[..., : min(sizes[p] for p in ids)]),
        )
        # Compute the decomposition without padding (log probabilities must be finite).
        split = [effects(full[j, :, :, :, : sizes[p]]) for j, p in enumerate(ids)]
        for name in ("entropy", "fixed", "reweighting"):
            by_rank = np.array([s[name]["by_protein"] for s in split])
            stats[name] = paired(by_rank[:, 1:] - by_rank[:, :1])
        result[str(edges[-1])] = stats
    file = "summary.json" if pairs is None else "siblings-summary.json"
    (args.out / file).write_text(json.dumps(result, indent=2, allow_nan=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "runs", "bin", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument(
        "--stage",
        choices=("prepare", "score", "siblings", "analyze"),
        default="prepare",
    )
    args = ap.parse_args()
    settings = load(args.source / "settings.json")
    ids = settings["ids"]
    args.steps, args.particles, args.blocks = (
        settings[k] for k in ("steps", "particles", "blocks")
    )
    if args.stage == "prepare":
        args.out.mkdir(parents=True)
        for p in ids:
            (args.out / p).mkdir()
        with ProcessPoolExecutor(args.jobs) as pool:
            list(pool.map(collect, [(args, p, m) for p in ids for m in MODELS]))
        counts = {p: prepare(args, p) for p in ids}
        print(counts)
        (args.out / "counts.json").write_text(json.dumps(counts))
        return
    counts = load(args.out / "counts.json")
    if args.stage == "score":
        score(args, counts)
        return
    if args.stage == "siblings":
        with ProcessPoolExecutor(args.jobs) as pool:
            pairs = dict(
                zip(ids, pool.map(siblings, [(args, p) for p in ids]), strict=True)
            )
        print(pairs, flush=True)
        (args.out / "pairs.json").write_text(json.dumps(pairs))
        jobs = [
            (args, p, "sibling", i, m, b)
            for p, indices in pairs.items()
            for i in indices
            for m in MODELS
            for b in range(args.blocks)
        ]
        run_jobs(args, jobs, "siblings.jsonl")
        return
    analyze(args, counts)
    if (args.out / "pairs.json").exists():
        analyze(args, counts, load(args.out / "pairs.json"))


if __name__ == "__main__":
    main()
