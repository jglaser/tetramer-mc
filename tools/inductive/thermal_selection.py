"""Compare static and frozen-neighbor cell rankings on the same P1 packing bank."""

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.special import logsumexp
from scipy.stats import qmc

from endpoint_mc import atom_type
from interface_mixture import basis
from packing_selection import candidate_bank, release
from quenched import load
from relaxed_data import TYPES
from seeded_mc import arrays

MODELS = ("universal", "field")
RADIUS = 0.75
ANGLE = np.deg2rad(3)


def perturbations(seed, power):
    """Scrambled Sobol translation ball x Haar cap, with a narrow mixture component."""
    return transform(qmc.Sobol(7, scramble=True, seed=seed).random_base2(power))


def transform(u):

    def axis(a, b):
        z = 2 * a - 1
        s = np.sqrt(1 - z**2)
        return np.column_stack(
            (s * np.cos(2 * np.pi * b), s * np.sin(2 * np.pi * b), z)
        )

    scale = np.where(u[:, 6] < 0.25, 0.2, 1.0)
    radius = RADIUS * scale * np.cbrt(u[:, 0])
    t = radius[:, None] * axis(u[:, 1], u[:, 2])
    lo, hi = np.zeros(len(u)), ANGLE * scale
    target = u[:, 3] * (hi - np.sin(hi))
    for _ in range(40):
        angle = (lo + hi) / 2
        below = angle - np.sin(angle) < target
        lo, hi = np.where(below, angle, lo), np.where(below, hi, angle)
    rot = Rotation.from_rotvec(angle[:, None] * axis(u[:, 4], u[:, 5])).as_matrix()
    ratio = 0.2**3 * (0.2 * ANGLE - np.sin(0.2 * ANGLE)) / (ANGLE - np.sin(ANGLE))
    narrow = (radius <= RADIUS * 0.2) & (angle <= ANGLE * 0.2)
    return t, rot, -np.log(0.75 + 0.25 * narrow / ratio)


def pair_scores(types, models, i, j, dist2, radii):
    """Vectorize the production histogram and atom-incidence field over realizations."""
    n = len(dist2)
    out = np.zeros((n, len(models)))
    clash = (dist2 < (radii[i] + radii[j]) ** 2).any(axis=1)
    out[clash] = np.inf
    row, col = np.nonzero((dist2 <= 16) & ~clash[:, None])
    if not len(row):
        return out
    a, b = i[col], j[col]
    # Atom identities must be local to a sample for sharing and field normalization.
    width = len(types)
    _, left = np.unique(row * width + a, return_inverse=True)
    _, right = np.unique(row * width + b, return_inverse=True)
    shared = (np.bincount(left)[left] > 1) | (np.bincount(right)[right] > 1)
    low, high = np.minimum(types[a], types[b]), np.maximum(types[a], types[b])
    channel = (
        4 * (high * (high + 1) // 2 + low) + 2 * (dist2[row, col] > 12.25) + shared
    )
    ids, local = np.unique(row, return_inverse=True)
    channels = 2 * len(TYPES) * (len(TYPES) + 1)
    counts = np.bincount(local * channels + channel, minlength=len(ids) * channels)
    phi = basis(counts.reshape(len(ids), channels))
    atom, incidence = np.unique(
        np.r_[local * width + a, local * width + b], return_counts=True
    )
    sample = atom // width
    norm = np.sqrt(np.bincount(sample, incidence**2))
    for k, m in enumerate(models):
        e = -np.log1p(phi @ m["weights"]) - phi @ m["residual"] + m["offset"]
        if m["field"].size:
            e -= np.bincount(sample, incidence * m["field"][atom % width]) / norm
        out[ids, k] = e
    return out


def parameters(model):
    return dict(
        weights=np.ravel(model["interface_weights"]) - 1,
        residual=np.ravel(model["interface_residual"]),
        offset=model["interface_offset"],
        field=np.array(model.get("interface_field", [])),
    )


def cells(ref, xyz, radii, types, models, t, rot, *, exclude_partner=False):
    pos, orientation = arrays(ref["poses"])
    np.testing.assert_allclose(
        orientation, np.broadcast_to(orientation[0], orientation.shape)
    )
    # Group all directed displacements, including noncontacts that can move into range.
    shifts = (pos[None, :, :] - pos[:, None, :]) @ orientation[0]
    values, inv = np.unique(shifts.reshape(-1, 3).round(9), axis=0, return_inverse=True)
    inv = inv.reshape(len(pos), len(pos))
    tree = cKDTree(xyz)
    reach = 4 + RADIUS + 2 * np.linalg.norm(xyz, axis=1).max() * np.sin(ANGLE / 2)
    energy = np.zeros((len(t), len(models), len(pos)))
    if exclude_partner:
        clashes = np.zeros(energy.shape, dtype=int)
        partner = {}
    for k, shift in enumerate(values):
        if not shift.any() or np.any(np.abs(shift) > np.ptp(xyz, axis=0) + reach):
            continue
        fixed = xyz + shift
        pairs = tree.sparse_distance_matrix(
            cKDTree(fixed), reach, output_type="coo_matrix"
        )
        if not pairs.nnz:
            continue
        i, j = pairs.row, pairs.col
        dx = xyz[i] @ rot.transpose(0, 2, 1) + t[:, None, :] - fixed[j]
        dist2 = np.einsum("nka,nka->nk", dx, dx)
        e = pair_scores(types, models, i, j, dist2, radii)
        sites, neighbors = np.nonzero(inv == k)
        if exclude_partner:
            clashes[:, :, sites] += np.isinf(e)[:, :, None]
            for a, b in zip(sites, neighbors, strict=True):
                partner[a, b] = e
            e = np.where(np.isinf(e), 0, e)
        energy[:, :, sites] += e[:, :, None] / 2
    if exclude_partner:

        def external(a, b):
            e = partner[a, b]
            return np.where(
                clashes[:, :, a] > np.isinf(e),
                np.inf,
                energy[:, :, a] - np.where(np.isinf(e), 0, e) / 2,
            )

        return np.where(clashes, np.inf, energy), external
    return energy


def free_energy(energy, log_weight):
    logits = log_weight[:, None, None] - energy
    z = logsumexp(logits, axis=0)
    if not np.isfinite(z).all():
        raise ValueError("unsampled cell")
    score = (np.log(len(log_weight)) - z).sum(axis=1)
    ess = np.exp(2 * z - logsumexp(2 * logits, axis=0))
    return score, ess


def prepare(job):
    args, pid = job
    src = args.source / pid
    out = args.out / pid
    out.mkdir()
    ranks = load(src / "ranking.json")
    shape = load(src / "1/field_selected/shape.json")
    xyz = np.array([a["center"] for a in shape["atoms"]])
    radii = np.array([a["radius"] for a in shape["atoms"]])
    types = np.array(
        [TYPES.index(atom_type(res, name)) for res, _, name in shape["atom_names"]]
    )
    keys = [(r, m) for r in ("1", "2", "3") for m in MODELS]
    models = [
        parameters(load(src / r / f"{m}_selected/endpoint.json")) for r, m in keys
    ]
    static = np.array([ranks[r]["scores"][m] for r, m in keys])
    bank, _ = candidate_bank(shape, pid, static.shape[1])
    blocks = [perturbations(9127 + b, args.power) for b in range(2)]
    t, rot, logw = (np.concatenate(x) for x in zip(*blocks, strict=True))
    t = np.vstack((np.zeros(3), t))
    rot = np.concatenate((np.eye(3)[None], rot))
    scores, halves, sizes = [], [], []
    for idx, ref in enumerate(bank):
        e = cells(ref, xyz, radii, types, models, t, rot)
        np.testing.assert_allclose(
            e[0].sum(axis=1), static[:, idx], atol=1e-7, rtol=1e-10
        )
        f, ess = free_energy(e[1:], logw)
        scores.append(f)
        sizes.append(ess)
        halves.append(
            [
                free_energy(part, w)[0]
                for part, w in zip(np.split(e[1:], 2), np.split(logw, 2), strict=True)
            ]
        )
    for k, (rep, model) in enumerate(keys):
        score = np.array(scores)[:, k]
        idx = int(score.argmin())
        record = ranks[rep]
        record.setdefault("energy_choice", {})[model] = record["selected"][model]
        record["selected"][model] = idx
        record.setdefault("thermal", {})[model] = dict(
            scores=score.tolist(),
            blocks=np.array(halves)[:, :, k].T.tolist(),
            ess=sizes[idx][k].tolist(),
        )
        folder = out / rep / f"{model}_selected"
        folder.mkdir(parents=True)
        for name in ("shape.json", "endpoint.json"):
            shutil.copy(src / rep / folder.name / name, folder)
        ref = bank[idx]
        (folder / "reference.json").write_text(json.dumps(ref))
        (folder / "seed.json").write_text(
            json.dumps(dict(placed_free_poses=ref["poses"], initial_surface_gap=1.5))
        )
    (out / "ranking.json").write_text(json.dumps(ranks, allow_nan=False))
    print("ranked", pid, flush=True)


def summarize(source, out):
    def index(path):
        return {(r["pid"], r["rep"], r["arm"]): r for r in load(path / "results.json")}

    old, new = index(source), index(out)
    ids = sorted({p for p, _, _ in new})
    ranks = {p: load(out / p / "ranking.json") for p in ids}
    summary = {}
    for model in MODELS:
        pairs, changed, agreed, ess, scores = [], 0, 0, [], []
        for p in ids:
            for rep in (1, 2, 3):
                key = p, rep, f"{model}_selected"
                a, b = old[key], new[key]
                pairs.append((a, b))
                rank = ranks[p][str(rep)]["thermal"][model]
                winners = np.argmin(rank["blocks"], axis=1)
                agreed += int(winners[0] == winners[1])
                changed += int(a["index"] != b["index"])
                if a["index"] == b["index"] and a["frames"] != b["frames"]:
                    raise ValueError(f"identical winner did not replay: {key}")
                ess.extend(rank["ess"])
                scores.append([rank["scores"][r["index"]] / 32 for r in (a, b)])
        values = np.array(
            [[r["frames"][-1]["retention"] for r in pair] for pair in pairs]
        )
        delta = (values[:, 1] - values[:, 0]).reshape(len(ids), 3).mean(1)
        boot = np.random.default_rng(123).choice(delta, (10000, len(ids))).mean(1)
        summary[model] = dict(
            changed=changed,
            block_agreement=agreed,
            min_median_ess=np.quantile(ess, [0, 0.5]).tolist(),
            cell_per_body=np.mean(scores, axis=0).tolist(),
            pair_per_body=(
                np.mean([[r["pair"] for r in pair] for pair in pairs], axis=0) / 32
            ).tolist(),
            retention=values.mean(axis=0).tolist(),
            above_80=(values >= 0.8).sum(0).tolist(),
            largest=np.mean(
                [[r["frames"][-1]["largest"] for r in pair] for pair in pairs], axis=0
            ).tolist(),
            gain=delta.mean(),
            improved=int((delta > 0).sum()),
            ci95=np.quantile(boot, [0.025, 0.975]).tolist() if len(ids) > 1 else None,
            protein_gain=dict(zip(ids, delta, strict=True)),
        )
    text = json.dumps(summary, indent=2, allow_nan=False)
    (out / "summary.json").write_text(text)
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("bin", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--power", type=int, default=13)
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument(
        "--replay",
        type=Path,
        help="extend the same thermal choices and verify prefixes",
    )
    args = ap.parse_args()
    if args.analyze_only:
        summarize(args.source, args.out)
        return
    controls = load(args.source / "results.json")
    args.sweeps = controls[0]["frames"][-1]["sweep"]
    ids = sorted({r["pid"] for r in controls})
    args.out.mkdir()
    (args.out / "settings.json").write_text(
        json.dumps(
            dict(power=args.power, radius=RADIUS, angle=ANGLE, seeds=[9127, 9128])
        )
    )
    with ProcessPoolExecutor(args.jobs) as pool:
        if args.replay:
            for p in ids:
                shutil.copytree(
                    args.replay / p, args.out / p, ignore=shutil.ignore_patterns("ml")
                )
                for rep in ("1", "2", "3"):
                    for model in MODELS:
                        name = Path(p) / rep / f"{model}_selected/endpoint.json"
                        if load(args.source / name) != load(args.out / name):
                            raise ValueError(f"changed release Hamiltonian: {name}")
        else:
            list(pool.map(prepare, [(args, p) for p in ids]))
        jobs = [
            (args, p, r, f"{m}_selected")
            for p in ids
            for r in (1, 2, 3)
            for m in MODELS
        ]
        rows = list(pool.map(release, jobs))
    (args.out / "results.json").write_text(json.dumps(rows, allow_nan=False))
    summarize(args.source, args.out)


if __name__ == "__main__":
    main()
