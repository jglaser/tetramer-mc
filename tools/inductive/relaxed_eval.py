#!/usr/bin/env python3
"""Matched holdout comparisons on connected lattices and fresh uniform contacts."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import gemmi
import numpy as np

import interface_mixture as mixture
import mayer
from generator_test import connectivity
from harvest_pdb import extract_monomer
from paired_rank import recipe
from thermo_data import assembly_counts, split
from thermo_fit import macro, model
from virial import sample


def bottleneck(ops, order, strength):
    chosen = []
    for i in np.argsort(-strength):
        chosen.append(ops[i])
        if connectivity(chosen, order)[1]:
            return strength[i]
    raise ValueError("disconnected test graph")


def compare(counts, decoys, a):
    native = mixture.basis(counts) @ a
    other = mixture.basis(decoys) @ a
    attraction = np.maximum(other, 0)
    if not attraction.any():
        raise ValueError("no attractive decoys")
    wins = (native[:, None] > other) + 0.5 * (native[:, None] == other)

    # Match within the same log2 contact-count bin. Omit unsupported interfaces.
    def extent(x):
        return np.minimum(5, np.floor(np.log2(x.sum(1))))

    same = extent(counts)[:, None] == extent(decoys)
    ok = same.any(1)
    matched = (wins * same).sum(1)[ok] / same.sum(1)[ok]
    return dict(
        auc=wins.mean(),
        matched_auc=matched.mean() if len(matched) else None,
        supported=ok.mean(),
        localization_volume=attraction.mean() ** 2 / np.mean(attraction**2),
        single_share=attraction[decoys.sum(1) == 1].sum() / attraction.sum(),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("bin", type=Path)
    ap.add_argument("panel", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    if args.out.exists():
        ap.error("choose a fresh output file")
    pairs, entries, _, held = split(args.root)
    panel = json.loads((args.panel / "panel.json").read_text())
    if (
        not panel["test"]
        or panel["held"] != sorted(held)
        or set(panel["records"]) != {k for k, r in entries.items() if r["c30"] in held}
    ):
        raise ValueError("not the held-out panel")
    fits = {
        name: json.loads((args.root / "mc" / name / "fit.json").read_text())
        for name in args.runs
    }
    types = panel["types"]
    first = next(iter(fits.values()))
    for f in fits.values():
        if (
            not f["mixture"]
            or f["types"] != types
            or f["held"] != sorted(held)
            or f["train"] != first["train"]
            or held.intersection(f["train"])
        ):
            raise ValueError("unmatched fits")
    rows = {}
    for pid, record in panel["records"].items():
        if record:
            with np.load(args.panel / f"{pid}.npz") as data:
                rows[pid] = data["counts"]
    test = [
        tuple(dict(r, n_pairs=rows[r["id"]].sum()) for r in pair)
        for pair in pairs
        if all(r["id"] in rows for r in pair)
    ]
    rank = mixture.rank_data(mayer.design(test, rows))
    groups = np.array([a["c30"] for a, b in test])

    def validate(item):
        i, pid = item
        st = gemmi.read_structure(str(args.root / f"condcontacts/cif/{pid}.cif.gz"))
        copies = assembly_counts(st)
        if not copies or any(n != 1 for n in copies):
            return None
        xyz, radii, names, _ = extract_monomer(st)
        xyz = xyz.astype(np.float32).astype(float)
        xyz -= xyz.mean(0)
        shape = dict(
            atoms=[
                dict(center=x.tolist(), radius=float(r))
                for x, r in zip(xyz, radii.astype(np.float32), strict=True)
            ],
            atom_names=names,
        )
        cond = np.array(recipe(entries[pid]))
        with TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "shape.json").write_text(json.dumps(shape))
            (path / "raw.json").write_text(
                json.dumps(
                    model(
                        types,
                        np.zeros(len(first["mined"])),
                        cond,
                        use_mayer=True,
                        use_mixture=True,
                    )
                )
            )
            bank = sample(args, path, 71000 + i, 30000, 0, pair_basis=True)
        ops = [gemmi.Op(s) for s in panel["records"][pid]["operations"]]
        result = {}
        for name, f in fits.items():
            a = mixture.coefficients(np.array(f["mined"]), cond)
            strength = np.log1p(mixture.basis(rows[pid]) @ a)
            threshold = bottleneck(
                ops, len(st.find_spacegroup().operations()), strength
            )
            result[name] = dict(
                **compare(rows[pid], bank["pair_counts"], a),
                threshold=threshold,
                attractive=float(threshold > 0),
            )
        return pid, result

    with ThreadPoolExecutor(args.jobs) as pool:
        records = dict(v for v in pool.map(validate, enumerate(rows)) if v)
    summary = {}
    vectors = {}
    for name, f in fits.items():
        d = mixture.scores(np.array(f["mined"]), rank)[0].reshape(-1, 2)
        metrics = dict(
            accuracy=macro(((d < 0) + 0.5 * (d == 0)).mean(1), groups),
            log_loss=macro(np.logaddexp(0, d).mean(1), groups),
        )
        for key in next(iter(records.values()))[name]:
            values = [
                (entries[pid]["c30"], r[name][key])
                for pid, r in records.items()
                if r[name][key] is not None
            ]
            labels, obs = zip(*values)
            metrics[key] = macro(np.array(obs), np.array(labels))
        vectors[name] = metrics
        summary[name] = dict(
            both_correct=int((d < 0).all(1).sum()),
            **{k: v.mean() for k, v in metrics.items()},
        )
        print(name, summary[name])
    differences = {}
    for name, f in fits.items():
        if not f.get("relaxed"):
            continue
        for base, b in fits.items():
            if b.get("relaxed") or b.get("importance_fit") != f.get("importance_fit"):
                continue
            intervals = {}
            for k, v in vectors[name].items():
                diff = v - vectors[base][k]
                draws = np.random.default_rng(123).choice(diff, (10000, len(diff)))
                intervals[k] = np.quantile(draws.mean(1), [0.025, 0.975]).tolist()
            differences[f"{name}-{base}"] = intervals
    args.out.write_text(
        json.dumps(
            dict(
                pairs=len(test),
                clusters=len(set(groups)),
                monomers=len(records),
                summary=summary,
                intervals=differences,
                records=records,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
