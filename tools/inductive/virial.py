#!/usr/bin/env python3
"""Calibrate endpoint B2, fit a cross-family angular residual and measure B3."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.spatial import cKDTree

from endpoint_mc import export_model, load_monomer, run
from virial_core import mayer_energy, mayer_triangle, reduced_b2, reduced_b3, triplet


N_BINS = 8


def native_hist(path):
    """Recover both directions of each crystal operator around the reference COM."""
    with np.load(path) as d:
        xyz = d["X"].astype(float)
        center = xyz.mean(0)
        tree = cKDTree(xyz)
        arms = []
        for r, t in zip(d["nat_R"].astype(float), d["nat_t"].astype(float)):
            if tree.query(xyz @ r.T + t, distance_upper_bound=4.0)[0].min() > 4.0:
                continue
            v = r @ center + t - center
            for arm in (v, -r.T @ v):
                if not any(np.linalg.norm(arm - a) < 0.3 for a in arms):
                    arms.append(arm)
    if len(arms) < 2:
        return None
    u = np.array(arms) / np.linalg.norm(arms, axis=1)[:, None]
    cos = (u @ u.T)[np.triu_indices(len(u), 1)]
    h = np.histogram(cos.clip(-1, 1), N_BINS, (-1, 1))[0]
    return h / h.sum()


def sample(args, directory, seed, n, triples, orientation=False, pair_basis=False):
    output = subprocess.check_output(
        [
            args.bin / "endpoint-virial",
            directory / "shape.json",
            directory / "raw.json",
            "--seed",
            str(seed),
            "--samples",
            str(n),
            "--triples",
            str(triples),
            *(["--orientation"] if orientation else []),
            *(["--pair-basis"] if pair_basis else []),
        ]
    )
    return {k: np.asarray(v) for k, v in json.loads(output).items()}


def boltz(e, offset, cap):
    return np.exp(-np.clip(e + offset, -cap, cap))


def b2(bank, offset, cap):
    return reduced_b2(
        (boltz(bank["energies"], offset, cap) - 1).sum(), bank["counts"][:, 0].sum()
    )


def calibrate(bank, target, cap):
    e = bank["energies"]
    return brentq(
        lambda offset: b2(bank, offset, cap) - target, -cap - e.max(), cap - e.min()
    )


def wedge_weights(bank, offset, cap):
    # Condition on two contacts; include the third pair's hard core and Boltzmann weight.
    a, b, kind, c, cos, _, _ = bank["strata"][2].T
    weight = boltz(a, offset, cap) * boltz(b, offset, cap)
    weight *= np.where(kind == 0, 0.0, np.where(kind == 1, boltz(c, offset, cap), 1.0))
    return weight / weight.sum()


def wedge_reference(bank, offset, cap):
    h = np.histogram(
        bank["strata"][2, :, 4],
        N_BINS,
        (-1, 1),
        weights=wedge_weights(bank, offset, cap),
    )[0]
    return h / h.sum()


def learn(examples):
    # Equal cluster weight, one pseudocount per bin. Set the additive constant so
    # the reference mean Boltzmann multiplier for a single wedge is exactly one.
    native, ref = np.sum(examples, axis=0)
    w = np.log((ref + 1) / (native + 1))
    return w + np.log(ref @ np.exp(-w) / ref.sum())


def virials(bank, offset, cap, wedge, orientation=None, mayer_wedge=False):
    """Return B2/B2hard and B3/B2hard^2, including the irreducible triplet part."""
    counts = bank["counts"]
    ratios = counts[:, 1] / counts[:, 0]
    pair = correction = 0.0
    for (i, j), rows in zip(((0, 0), (0, 1), (1, 1)), bank["strata"], strict=True):
        a, b, kind, c, x, y, z = rows.T
        # The two central Mayer bonds are hard overlaps or contacts. The two
        # mixed strata are equivalent by exchange of the outer bodies.
        mass = (
            (ratios[0] if i else 1.0) * (ratios[1] if j else 1.0) * (2 if i != j else 1)
        )
        ab = boltz(a, offset, cap) if i else 0.0
        ac = boltz(b, offset, cap) if j else 0.0
        bc = np.where(kind == 0, 0.0, np.where(kind == 1, boltz(c, offset, cap), 1.0))
        pair += mass * np.mean(mayer_triangle(ab, ac, bc))
        if i and j:
            bins = np.clip(
                ((np.array([x, y, z]) + 1) * len(wedge) / 2).astype(int),
                0,
                len(wedge) - 1,
            )
            angles = wedge[bins]
            if orientation is not None:
                angles += (bank["features"] @ orientation).T
            if mayer_wedge:
                angles = mayer_energy(angles)
            # Sum over three choices of center. Closed triangles occur in all
            # three integrals; open wedges occur in just one.
            triangle = kind == 1
            u3 = np.where(triangle, angles.sum(0), angles[0])
            correction = mass * np.mean(
                triplet(ab, ac, bc, u3, np.where(triangle, 1.0, 3.0))
            )
    return np.array(
        [
            b2(bank, offset, cap),
            reduced_b3(pair),
            reduced_b3(correction),
            reduced_b3(pair + correction),
        ]
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("bin", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--targets", nargs="+", default=["4ZC3:2CMP", "7BAF:7BAE"])
    ap.add_argument("--target-b2", type=float, default=-1.5)
    ap.add_argument("--cap", type=float, default=5.0)
    ap.add_argument("--scale", type=float, default=10.0)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--bodies", type=int, default=32)
    ap.add_argument("--concentration", type=float, default=2800.0)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--sweeps", type=int, default=10000)
    ap.add_argument("--sample-every", type=int, default=500)
    args = ap.parse_args()
    if (
        args.blocks < 2
        or args.cap <= 0
        or args.sample_every <= 0
        or args.sweeps < args.sample_every
        or args.sweeps % args.sample_every
    ):
        ap.error("need positive cap, >=2 blocks and sweeps divisible by sample-every")
    args.binary = args.bin / "morph-mc"
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "args.json").write_text(json.dumps(vars(args), default=str))
    fit = json.loads((args.root / "condcontacts/pair_energy.json").read_text())
    table = {
        r["id"]: r for r in json.loads((args.root / "pdbforms/table.json").read_text())
    }
    assembly = json.loads((args.root / "data/assembly.json").read_text())
    npz = args.root / "data/poly/npz"
    index = {f"{r['polymer']}:{r['salt']}": r for r in fit["rows"]}
    pilots = [index[t] for t in args.targets]

    def prepare(folder, src, dst, fold, seed, samples, triples):
        folder.mkdir(parents=True)
        shape = load_monomer(npz / f"{src}.npz")
        raw = export_model(fit, fold, table[dst], args.scale)
        (folder / "shape.json").write_text(json.dumps(shape))
        (folder / "raw.json").write_text(json.dumps(raw))
        bank = sample(args, folder, seed, samples, triples)
        offset = calibrate(bank, args.target_b2, args.cap)
        return (
            shape,
            dict(raw, endpoint_offset=offset, endpoint_cap=args.cap),
            wedge_reference(bank, offset, args.cap),
        )

    def train(fold):
        selected = {}
        for r in fit["rows"]:
            if r["fold"] == fold or r["c30"] in {p["c30"] for p in pilots}:
                continue
            for pid in (r["polymer"], r["salt"]):
                if (
                    assembly.get(pid, {}).get("monomer")
                    and (npz / f"{pid}.npz").exists()
                ):
                    selected.setdefault(r["c30"], pid)

        def example(item):
            i, pid = item
            h = native_hist(npz / f"{pid}.npz")
            if h is None:
                return None
            _, _, ref = prepare(
                args.out / f"train-{fold}" / pid, pid, pid, fold, 2000 + i, 6000, 5000
            )
            return dict(id=pid, native=h.tolist(), reference=ref.tolist())

        examples = [v for v in pool.map(example, enumerate(selected.values())) if v]
        if not examples:
            raise ValueError(f"no training junctions for fold {fold}")
        wedge = learn([(e["native"], e["reference"]) for e in examples])
        (args.out / f"wedge-{fold}.json").write_text(
            json.dumps(dict(examples=examples, weights=wedge.tolist()))
        )
        print("fold", fold, len(examples), "training clusters", wedge, flush=True)
        return wedge

    with ThreadPoolExecutor(args.jobs) as pool:
        models = {f: train(f) for f in sorted({r["fold"] for r in pilots})}
        results = {}
        for r in pilots:
            a, b = r["polymer"], r["salt"]
            fold = r["fold"]
            wedge = models[fold]
            for src, dst in ((a, b), (b, a)):
                assert table[src]["c30"] == table[dst]["c30"] == r["c30"]
                assert (
                    table[src]["protein"] == table[dst]["protein"]
                    and table[src]["form"] != table[dst]["form"]
                )
                name = f"{src}-to-{dst}"
                folder = args.out / name
                _, model, _ = prepare(folder, src, dst, fold, 100, 50000, 2000)

                def block(i):
                    bank = sample(args, folder, 300 + i, 15000, 12000)
                    return virials(bank, model["endpoint_offset"], args.cap, wedge)

                v = np.array(list(pool.map(block, range(args.blocks))))
                entry = dict(
                    fold=fold,
                    offset=model["endpoint_offset"],
                    blocks=v.tolist(),
                    mean=v.mean(0).tolist(),
                    se=(v.std(0, ddof=1) / np.sqrt(len(v))).tolist(),
                )
                print(
                    name,
                    "B2*, B3pair*, deltaB3*, B3*",
                    entry["mean"],
                    "SE",
                    entry["se"],
                    flush=True,
                )
                results[name] = entry

        def simulate(job):
            name, label = job
            folder = args.out / name
            shape = json.loads((folder / "shape.json").read_text())
            model = json.loads((folder / "raw.json").read_text())
            model.update(endpoint_offset=results[name]["offset"], endpoint_cap=args.cap)
            if label == "coop":
                model["endpoint_wedge"] = models[results[name]["fold"]].tolist()
            return run(args, shape, model, folder / label)

        (args.out / "results.json").write_text(json.dumps(results, indent=2))
        jobs = [(name, label) for name in results for label in ("pair", "coop")]
        for (name, label), result in zip(jobs, pool.map(simulate, jobs)):
            results[name][label] = result
            print(name, label, result, flush=True)
        (args.out / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
