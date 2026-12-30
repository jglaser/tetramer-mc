"""Calibrated atom-field susceptibility of the replicated tree and one-loop banks."""

import argparse
import gzip
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.special import logsumexp, softmax

from aeolotopic import dilute_poses
from cycle_replication import SEEDS, combine
from quenched import load
from replica_entropy import N
from reselection import MODELS
from stability_analysis import relative

EDGES = list(combinations(range(N), 2))
INDEX = {pair: i for i, pair in enumerate(EDGES)}
L = len(EDGES)
SAME = np.eye(L, dtype=bool)
DISJOINT = np.array([[not set(e).intersection(f) for f in EDGES] for e in EDGES])
ADJACENT = ~(SAME | DISJOINT)
FAMILIES = ("aggregate", "crystal")
AMPLITUDES = (0.25, 0.5, 1.0)


def libraries(args):
    for seed in SEEDS:
        folder = args.runs / str(seed) / "cycles"
        panel = load(folder / "summary.json")["8"]
        for p, n in zip(panel["ids"], panel["sizes"], strict=True):
            yield seed, p, n


def replay(job):
    args, seed, row = job
    p, phase, i, m, b = (row[k] for k in ("pid", "phase", "index", "model", "block"))
    ref = args.runs / str(seed) / "cycles" / p / f"{phase}-{i}.json"
    path = args.out / str(seed) / p / f"{phase}-{i}-{m}-{b}.json.gz"
    if path.exists():
        return
    data = json.loads(
        subprocess.check_output(
            [
                args.bin / "crystal-probe",
                "basin",
                args.source / p / m,
                ref,
                str(3021 + b),
                str(args.particles),
                str(args.steps),
                "--incidence",
            ]
        )
    )
    for k in ("log_z", "log_hard", "mean_energy"):
        np.testing.assert_allclose(data[k], row[k], rtol=1e-10, atol=1e-10)
    if len(data["incidence"]) != args.particles:
        raise ValueError("missing particles")
    temp = path.with_suffix(".tmp")
    temp.write_bytes(gzip.compress(json.dumps(data).encode(), compresslevel=1))
    temp.replace(path)


def sample(args):
    sizes = {(s, p): n for s, p, n in libraries(args)}
    for seed, p in sizes:
        (args.out / str(seed) / p).mkdir(parents=True, exist_ok=True)
    jobs = []
    for seed in SEEDS:
        with (args.runs / str(seed) / "cycles/weights.jsonl").open() as stream:
            for r in map(json.loads, stream):
                if (
                    r["phase"] in ("aggregate7", "aggregate8", "crystal7", "crystal8")
                    and r["index"] < sizes[seed, r["pid"]]
                ):
                    jobs.append((args, seed, r))
    if len(jobs) != sum(sizes.values()) * 4 * len(MODELS) * args.blocks:
        raise ValueError("incomplete reference blocks")
    jobs.sort(
        key=lambda j: (
            j[2]["model"] != "zero",
            -(args.source / j[2]["pid"] / "zero/shape.json").stat().st_size,
        )
    )
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(replay, jobs))


def features(atoms, n):
    # Both molecules use the same atom labels. Count duplicates before normalizing.
    indices = np.concatenate(atoms).astype(int)
    indptr = np.cumsum([0, *(len(a) for a in atoms)])
    h = csr_matrix((np.ones(len(indices)), indices, indptr), shape=(len(atoms), n))
    h.sum_duplicates()
    norms = np.sqrt(h.multiply(h).sum(axis=1).A1)
    if not (norms > 0).all():
        raise ValueError("empty contact")
    h.data /= np.repeat(norms, np.diff(h.indptr))
    return h


def calibration(args, p):
    src = args.source / p
    shape = load(src / "zero/shape.json")
    samples = load(args.source.parent / "aeolotopic-1/settings.json")["samples"]
    _, x, r = dilute_poses(shape, int(p, 36), samples)
    poses = [
        dict(position=t, orientation=q)
        for t, q in zip(
            x[: samples // 2].tolist(),
            r[: samples // 2].as_quat(scalar_first=True).tolist(),
            strict=True,
        )
    ]
    data = json.loads(
        subprocess.check_output(
            [
                args.bin / "endpoint-virial",
                src / "zero/shape.json",
                src / "zero/endpoint.json",
                "--score-poses",
                "--incidence",
                "--samples",
                "0",
                "--seed",
                "0",
                "--triples",
                "0",
            ],
            input=json.dumps(poses).encode(),
        )
    )
    kind, u = np.array(data["scores"]).T
    h = features(data["incidence"], len(shape["atoms"]))
    base = -u[kind == 1]
    result = {}
    fitted = []
    for m in MODELS:
        field = load(src / m / "endpoint.json").get("interface_field")
        weight = base + h @ np.array(field) if field else base
        offset = load(src / "library.json")["models"][m]["offset"]
        np.testing.assert_allclose(
            logsumexp(weight) - logsumexp(base), offset, atol=1e-9
        )
        result[m] = softmax(weight) @ h
        if field:
            fitted.append(field)
    # Fresh antithetic directions, never used to discover the competing cuts.
    z = np.random.default_rng([int(p, 36), 9071]).standard_normal((h.shape[1], 128))
    z = np.concatenate((z, -z), axis=1)

    def offsets(directions, amplitudes):
        projection = h @ directions
        return {
            s: logsumexp(base[:, None] + s * projection, axis=0) - logsumexp(base)
            for s in amplitudes
        }

    known = np.array(fitted).T
    return result, (z, offsets(z, AMPLITUDES)), (known, offsets(known, [1.0]))


def reweight(draws, z, offsets):
    """Reweight zero-field particles, monitoring conditional overlap within each basin."""
    log_z = np.array([d["log_z"] for d in draws])
    particles = [x for d in draws for x in d["incidence"]]
    counts = np.array([len(x) for x in particles])
    atoms = [a for x in particles for _, _, a in x]
    if not atoms:
        return {s: dict(change=0.0, poor=0.0) for s in offsets}
    n = len(particles)
    owners = np.repeat(np.arange(n), counts)
    total = csr_matrix(
        (np.ones(len(owners)), (owners, np.arange(len(owners)))), shape=(n, len(owners))
    ) @ features(atoms, len(z))
    projections = total @ z
    result = {}
    for s, c in offsets.items():
        a = (s * projections - counts[:, None] * c).reshape(len(draws), -1, len(c))
        log_ratio = logsumexp(a, axis=1) - np.log(a.shape[1])
        tilted = log_z[:, None] + log_ratio
        change = (logsumexp(tilted, axis=0) - logsumexp(log_z)) / N
        ess = np.exp(2 * logsumexp(a, axis=1) - logsumexp(2 * a, axis=1))
        poor = (softmax(tilted, axis=0) * (ess < 0.1 * a.shape[1])).sum(0)
        result[s] = dict(change=float(change.mean()), poor=float(poor.mean()))
    return result


def repeat_mask(refs):
    # Define motifs by the fixed reference transforms, not instantaneous scores.
    directed = EDGES + [(j, i) for i, j in EDGES]
    x, r = map(np.concatenate, zip(*(relative(ref, directed) for ref in refs)))
    i, j = cKDTree(x).query_pairs(2.0, output_type="ndarray").T
    keep = (r[i] * r[j]).sum(1) >= 1 + 2 * np.cos(np.deg2rad(10))

    def edge(a):
        return a // (2 * L) * L + a % L

    a, b = edge(i[keep]), edge(j[keep])
    mask = np.eye(len(refs) * L, dtype=bool)
    mask[a, b] = mask[b, a] = True
    return mask


def moments(particles, mu):
    """First moment per edge and second moment per ordered pair, absent edges zero."""
    rows = [
        (s, INDEX[i, j], atoms)
        for s, edges in enumerate(particles)
        for i, j, atoms in edges
    ]
    samples = len(particles)
    if not rows:
        return np.zeros((L, len(mu))), np.zeros((L, L)), 0.0
    s, e, atoms = zip(*rows)
    h = features(atoms, len(mu))
    present = np.zeros((samples, L))
    present[s, e] = 1.0
    projection = np.zeros_like(present)
    projection[s, e] = h @ mu
    idx = np.arange(len(rows))
    mean = (
        csr_matrix((np.ones(len(rows)), (e, idx)), shape=(L, len(rows))) @ h
    ).toarray() / samples
    mean -= present.mean(0)[:, None] * mu
    # Distinct atom columns for each particle keep the Gram product within draws.
    a, b = h.nonzero()
    packed = csr_matrix(
        (h.data, (np.asarray(e)[a], np.asarray(s)[a] * len(mu) + b)),
        shape=(L, samples * len(mu)),
    )
    cross = present.T @ projection
    second = (
        (packed @ packed.T).toarray()
        - cross
        - cross.T
        + (mu @ mu) * (present.T @ present)
    ) / samples
    return mean, second, present.sum() / samples


def response(weights, means, seconds, counts, mask, mu):
    """Average over uniform molecular relabelings without sampling permutations."""
    mean = np.concatenate([w * a for w, a in zip(weights, means, strict=True)])
    independent = mean @ mean.T
    raw = np.einsum("b,bij->ij", weights, seconds)
    products = means @ means.transpose(0, 2, 1)
    within = seconds - products
    diagonal = np.array(
        [mask[i * L : (i + 1) * L, i * L : (i + 1) * L] for i in range(len(weights))]
    )
    out = {}
    for name, kind in (("same", SAME), ("adjacent", ADJACENT), ("disjoint", DISJOINT)):
        fraction = kind.mean()
        out[name] = raw[kind].sum() - fraction * independent.sum()
        out["within_" + name] = weights @ within[:, kind].sum(1)
    out["repeat"] = (
        weights @ (seconds * diagonal)[:, DISJOINT].sum(1)
        - DISJOINT.mean() * independent[mask].sum()
    )
    out["within_repeat"] = weights @ (within * diagonal)[:, DISJOINT].sum(1)
    out["other"] = out["disjoint"] - out["repeat"]
    # If both independent draws occupy the same basin, their sites can be
    # aligned. This alternative removes label fluctuations of a rigid motif.
    for name, kind, matches in (
        ("same", SAME, products),
        ("adjacent", ADJACENT, products),
        ("disjoint", DISJOINT, products),
        ("repeat", DISJOINT, products * diagonal),
    ):
        correction = kind.mean() * matches.sum((1, 2)) - matches[:, kind].sum(1)
        out["aligned_" + name] = out[name] + weights**2 @ correction
    out["between"] = (
        weights @ np.square(means.sum(1)).sum(1) - np.square(mean.sum(0)).sum()
    )
    out["variance"] = raw.sum() - np.square(mean.sum(0)).sum()
    out["calibration"] = -(weights @ counts) * (1 - mu @ mu)
    out["net"] = out["variance"] + out["calibration"]
    for prefix, offset in (("", 0.0), ("aligned_", 0.0), ("within_", out["between"])):
        np.testing.assert_allclose(
            out["variance"],
            offset + sum(out[prefix + k] for k in ("same", "adjacent", "disjoint")),
            atol=1e-9,
        )
    return {key: float(value / (2 * N)) for key, value in out.items()}


def pool_moments(blocks):
    # Resampling blocks are numerical replicates of a basin, not extra basins.
    z, means, seconds, counts = [
        np.asarray(v) for v in zip(*sum(blocks, []), strict=True)
    ]
    z = z.reshape(len(blocks), -1)
    w = softmax(z, axis=0)

    def pool(x):
        return np.einsum("bi,bi...->i...", w, x.reshape(*w.shape, *x.shape[1:]))

    return softmax(logsumexp(z, axis=0)), pool(means), pool(seconds), pool(counts)


def measure(job):
    args, p, panels = job
    mus, fresh, known = calibration(args, p)
    rows = []
    for seed, n in panels:
        for family in FAMILIES:
            for e in (7, 8):
                phase = f"{family}{e}"
                refs = [
                    load(args.runs / str(seed) / "cycles" / p / f"{phase}-{i}.json")
                    for i in range(n)
                ]
                mask = repeat_mask(refs)
                masses = []
                baseline = []
                for m, mu in mus.items():
                    blocks = []
                    for b in range(args.blocks):
                        data = [
                            json.loads(
                                gzip.decompress(
                                    (
                                        args.out
                                        / str(seed)
                                        / p
                                        / f"{phase}-{i}-{m}-{b}.json.gz"
                                    ).read_bytes()
                                )
                            )
                            for i in range(n)
                        ]
                        blocks.append(
                            [(d["log_z"], *moments(d["incidence"], mu)) for d in data]
                        )
                        if m == "zero":
                            baseline.extend(data)
                    masses.append(logsumexp([r[0] for block in blocks for r in block]))
                    for b in range(args.blocks + 1):
                        selected = [blocks[b]] if b < args.blocks else blocks
                        values = response(*pool_moments(selected), mask, mu)
                        rows.append(
                            dict(
                                seed=seed,
                                pid=p,
                                family=family,
                                edges=e,
                                model=m,
                                block=b if b < args.blocks else "pooled",
                                values=values,
                                reweighted=reweight(baseline, *fresh)
                                if m == "zero" and b == args.blocks
                                else None,
                            )
                        )
                    if m == "zero":
                        control = rows[-1]
                prediction = reweight(baseline, *known)[1.0]["change"]
                observed = (np.mean(masses[1:]) - masses[0]) / N
                control["replay_error"] = prediction - observed
    return rows


def summarize(rows):
    index = {
        (r["seed"], r["pid"], r["family"], r["edges"], r["model"], r["block"]): r[
            "values"
        ]
        for r in rows
    }
    if len(index) != len(rows):
        raise ValueError("duplicate response")
    result = {}
    for block in sorted({r["block"] for r in rows}, key=str):
        for label, models in (("zero", MODELS[:1]), ("field", MODELS[1:])):
            banks = []
            for seed in SEEDS:
                bank = {}
                for p in sorted({r["pid"] for r in rows if r["seed"] == seed}):
                    bank[p] = {}
                    for k in rows[0]["values"]:
                        y = np.array(
                            [
                                [
                                    np.mean(
                                        [
                                            index[seed, p, f, e, m, block][k]
                                            for m in models
                                        ]
                                    )
                                    for e in (7, 8)
                                ]
                                for f in FAMILIES
                            ]
                        )
                        gap = y[1] - y[0]
                        bank[p][k] = dict(
                            tree=gap[0],
                            loop=gap[1],
                            interaction=gap[1] - gap[0],
                            crystal=y[1, 1],
                            aggregate=y[0, 1],
                        )
                banks.append(bank)
            result[f"{label}-{block}"] = {
                k: {
                    contrast: combine(
                        [{p: v[k][contrast] for p, v in bank.items()} for bank in banks]
                    )
                    for contrast in (
                        "tree",
                        "loop",
                        "interaction",
                        "crystal",
                        "aggregate",
                    )
                }
                for k in rows[0]["values"]
            }
    fresh = [r for r in rows if r["reweighted"] is not None]
    errors = np.array([r["replay_error"] for r in rows if "replay_error" in r])
    result["known_field_error"] = dict(
        mean=errors.mean(), rms=np.sqrt(np.mean(errors**2))
    )
    for s in AMPLITUDES:
        changes = {
            (r["seed"], r["pid"], r["family"], r["edges"]): r["reweighted"][s]["change"]
            for r in fresh
        }
        gaps = [
            {
                p: np.array(
                    [
                        changes[seed, p, "crystal", e]
                        - changes[seed, p, "aggregate", e]
                        for e in (7, 8)
                    ]
                )
                for p in {r["pid"] for r in fresh if r["seed"] == seed}
            }
            for seed in SEEDS
        ]
        result[f"fresh-{s}"] = {
            name: combine([{p: g[i] for p, g in bank.items()} for bank in gaps])
            for i, name in enumerate(("tree", "loop"))
        }
        result[f"fresh-{s}"]["interaction"] = combine(
            [{p: g[1] - g[0] for p, g in bank.items()} for bank in gaps]
        )
        result[f"fresh-{s}"]["poor_mass"] = np.max(
            [r["reweighted"][s]["poor"] for r in fresh]
        )
    return result


def analyze(args):
    panels = {}
    for seed, p, n in libraries(args):
        panels.setdefault(p, []).append((seed, n))
    with ProcessPoolExecutor(min(args.jobs, len(panels))) as pool:
        rows = sum(
            pool.map(measure, [(args, p, banks) for p, banks in panels.items()]), []
        )
    (args.out / "response.json").write_text(json.dumps(rows, allow_nan=False))
    (args.out / "summary.json").write_text(
        json.dumps(summarize(rows), indent=2, allow_nan=False)
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "runs", "bin", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--stage", choices=("sample", "analyze"), default="sample")
    args = ap.parse_args()
    settings = load(args.source / "settings.json")
    args.steps, args.particles, args.blocks = (
        settings[k] for k in ("steps", "particles", "blocks")
    )
    if args.stage == "sample":
        sample(args)
    else:
        analyze(args)


if __name__ == "__main__":
    main()
