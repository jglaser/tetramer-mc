"""Replay the uniform-bank joint pilot without changing the production fit."""

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import interface_mixture as mixture
import joint_site
import mayer
import site_loss
from paired_rank import recipe
from relaxed_eval import compare
from thermo_data import cluster_weights, recipe_weights, split
from virial import N_BINS, sample


def load(path):
    return json.loads(path.read_text())


def replay(args):
    run = args.root / "mc/surface-joint-1"
    settings = load(run / "args.json")
    fit = load(run / "fit.json")
    prior = load(args.root / "mc/surface-split-1/fit.json")
    pairs, entries, _, held = split(args.root)
    panel = Path(settings["matched_panel"])
    source = Path(settings["reuse_banks"])
    original = load(source / "fit.json")
    # thermo_fit preserves cluster insertion order before relaxation filtering.
    ids = [p for group in original["train"].values() for p in group]
    seeds = {p: i for i, p in enumerate(ids)}
    records = load(panel / "panel.json")
    if (
        [p for p in ids if records["records"][p]] != fit["junction_ids"]
        or records["test"]
        or settings["importance_fit"]
        or fit["held"] != sorted(held)
        or fit["train"] != prior["train"]
        or fit["pair"] != prior["pair"]
        or any(entries[p]["c30"] in held for p in ids)
    ):
        raise ValueError("expected matched uniform training banks")
    pids = fit["junction_ids"]
    groups = [entries[p]["c30"] for p in pids]
    rows = {}
    for pid, info in records["records"].items():
        if info:
            with np.load(panel / f"{pid}.npz") as data:
                rows[pid] = data["counts"]
    train = [
        tuple(dict(r, n_pairs=rows[r["id"]].sum()) for r in pair)
        for pair in pairs
        if all(r["id"] in rows for r in pair)
    ]
    rank = mixture.rank_data(mayer.design(train, rows))
    weights = np.repeat(cluster_weights([a["c30"] for a, b in train]) / 2, 2)
    banks, conditions = [], []
    for pid in pids:
        entry = entries[pid]
        cond = np.asarray(recipe(entry))
        conditions.append(cond)
        alt = next(r for a, b in pairs for s, r in ((a, b), (b, a)) if s["id"] == pid)
        with np.load(source / "train" / pid / "interfaces.npz") as d:
            counts, excluded = d["counts"], float(d["excluded"])
        banks.extend(
            [
                (cond, counts, excluded, rows[pid]),
                (np.asarray(recipe(alt)), counts, excluded, []),
            ]
        )
    banks = mixture.bank_data(banks, masses=recipe_weights(groups, [2] * len(groups)))
    banks = mixture.mine_banks(np.array(fit["pair"]), banks)
    args.surface_sites = True
    args.site_samples = settings["site_samples"]
    args.out.mkdir(parents=True, exist_ok=True)

    def prepare(pid):
        folder = run / "train" / pid
        i = seeds[pid]
        with np.load(panel / f"{pid}.npz") as d:
            obs = np.column_stack((np.eye(N_BINS)[d["angles"]], d["patches"]))
        triples = []
        for seed in (11000 + i, 111000 + i):
            path = args.out / f"{pid}-{seed}.npz"
            if not path.exists():
                raw = sample(
                    args,
                    folder,
                    seed,
                    settings["samples"],
                    settings["triples"],
                    True,
                    True,
                )
                np.savez_compressed(
                    path,
                    **{
                        k: raw[k]
                        for k in (
                            "counts",
                            "pair_counts",
                            "triangle_indices",
                            "features",
                            "strata",
                        )
                    },
                )
            with np.load(path) as data:
                if seed == 11000 + i:
                    with np.load(source / "train" / pid / "interfaces.npz") as frozen:
                        counts = frozen["counts"]
                    np.testing.assert_array_equal(
                        data["pair_counts"][: len(counts)], counts
                    )
                triples.append(joint_site.triple_bank(data, obs))
        with TemporaryDirectory() as d:
            shutil.copy(folder / "shape.json", d)
            site = site_loss.bank(
                args,
                Path(d),
                pid,
                records["records"][pid],
                load(folder / "endpoint.json"),
                81000 + i,
                True,
            )
        return *triples, site

    with ThreadPoolExecutor(args.jobs) as pool:
        triples, fresh, sites = zip(*pool.map(prepare, pids), strict=True)
    return dict(
        prior=prior,
        fit=fit,
        settings=settings,
        pids=pids,
        rank=rank,
        weights=weights,
        banks=banks,
        conditions=conditions,
        triples=triples,
        fresh=fresh,
        sites=sites,
        masses=cluster_weights(groups),
    )


def decompose(d, pair, g):
    cfg = d["settings"]
    banks = d["banks"]
    remine = mixture.mine_banks(pair, banks)

    def pair_loss(b, mine):
        return mixture.loss(
            pair, d["rank"], d["weights"], b, mine, cfg["fixed_pooling"]
        )[0]

    ranking = pair_loss([], False)
    b2 = pair_loss(banks, False)
    total = pair_loss(banks, True)
    terms = dict(
        rank_regularized=ranking,
        b2=b2 - ranking,
        mining=total - b2,
        junction_ridge=0.025 * (g @ g),
        angular=0.0,
        b3=0.0,
        cohesion=0.0,
        specificity=0.0,
    )
    rows = []
    density = cfg["site_um"] * 6.02214076e-10
    for i, pid in enumerate(d["pids"]):
        mass = d["masses"][i]
        a = mixture.coefficients(pair, d["conditions"][i])
        angular, _, _, b3 = joint_site.angular_loss(a, g, d["triples"][i])
        fresh = joint_site.angular_loss(a, g, d["fresh"][i])[-1]
        penalty = 0.05 * max(abs(b3) - 1, 0) ** 2
        terms["b3"] += mass * penalty
        terms["angular"] += mass * (angular - penalty)
        site, _ = site_loss.reweight(d["sites"][i], a)
        terms["cohesion"] += (
            mass * site_loss.split_loss(g, site, density, cfg["site_weight"], 0.0)[0]
        )
        terms["specificity"] += (
            mass
            * site_loss.split_loss(g, site, density, 0.0, cfg["specificity_weight"])[0]
        )
        _, basis, _, positive, first, negative, _ = banks[2 * i]
        f = np.maximum(basis @ a, 0)
        width = len(a) // 6
        single = np.asarray(basis[:, :width].sum(1)).ravel() > 0
        covered = negative[:, :width].any(axis=0)
        missed = np.asarray(basis[:, :width] @ (~covered).astype(float)).ravel() > 0
        outer = np.asarray(basis[:, 2:width:4].sum(1)).ravel() > 0

        def fraction(x):
            return np.mean(x[:, :width].sum(1) > 0)

        rows.append(
            dict(
                pid=pid,
                recipe="salt" if d["conditions"][i][1] < 0 else "polymer",
                mass=mass,
                b3=b3,
                fresh=fresh,
                penalty=mass * penalty,
                b2=1 - first @ a,
                single_share=f[single].sum() / f.sum(),
                single_count=single.mean(),
                missed_share=f[missed].sum() / f.sum(),
                outer_fraction=float(f[outer].sum() / f[single].sum())
                if f[single].sum()
                else None,
                single_weight=f[single].sum(),
                other_weight=f[~single].sum(),
                positive=fraction(positive),
                frozen=fraction(negative),
                remined=fraction(remine[2 * i][5]),
            )
        )

    def mean(k):
        return sum(r["mass"] * r[k] for r in rows)

    return dict(
        terms=terms,
        total=sum(terms.values()),
        mining_rematched=pair_loss(remine, True) - b2,
        means={
            k: mean(k)
            for k in (
                "single_share",
                "single_count",
                "missed_share",
                "single_weight",
                "other_weight",
                "positive",
                "frozen",
                "remined",
                "b2",
            )
        },
        fresh_penalty=sum(
            r["mass"] * 0.05 * max(abs(r["fresh"]) - 1, 0) ** 2 for r in rows
        ),
        rows=rows,
    )


def diagnose(d, out):
    before, after = d["prior"], d["fit"]
    a, b = [np.asarray(f["mined"]) for f in (before, after)]
    g, h = [np.asarray(f["junction"]) for f in (before, after)]
    single = slice(0, len(a) // 6)
    swapped = a.copy()
    swapped[single] = b[single]
    restored = b.copy()
    restored[single] = a[single]

    def report(label, pair, junction):
        result = decompose(d, pair, junction)
        (out / f"{label}.json").write_text(
            json.dumps(result, allow_nan=False, indent=2)
        )
        print(label, result["total"], result["terms"], result["means"], flush=True)
        return result["total"]

    for name, key, pair, junction in (
        ("split", "initial", a, g),
        ("joint", "final", b, h),
    ):
        np.testing.assert_allclose(
            report(name, pair, junction), after["joint_refinement"][key], atol=1e-7
        )
    report("only_single", swapped, g)
    report("restore_single", restored, h)
    report("only_pair", b, g)
    report("only_junction", a, h)
    cfg = d["settings"]

    def loss(w):
        return mixture.loss(
            w, d["rank"], d["weights"], d["banks"], True, cfg["fixed_pooling"]
        )

    floor = np.hypot(g[-8:], 1e-5) @ [1, 1, 1, 1, 1, 1, 4, 1] + 1e-4
    params = np.r_[np.log(np.expm1(g[:-8] + 1 - floor)), g[-8:]]
    np.testing.assert_allclose(mayer.wedge_coefficients(params)[0], g)
    references = []
    for data, cond in zip(d["triples"], d["conditions"], strict=True):
        factors = np.r_[1 + data[0] @ mixture.coefficients(a, cond), 1.0, 0.0]
        references.append(factors[data[3]].prod(axis=0))
    for label, drop_b3, drop_sites, fixed_reference in (
        ("no_b3", True, False, False),
        ("no_sites", False, True, False),
        ("angular_only", True, True, False),
        ("b3_only", False, True, True),
        ("sites_only", True, False, True),
        ("fixed_reference", False, False, True),
    ):
        checkpoint = out / f"{label}.npz"
        if checkpoint.exists():
            with np.load(checkpoint) as saved:
                report(label, saved["pair"], saved["junction"])
            continue
        triples = d["triples"]
        if drop_b3:
            # Zero both B3 integration measures, retaining the angular reference.
            triples = [
                (x, i, 0 * m, j, t, c, o, 0 * k, obs)
                for x, i, m, j, t, c, o, k, obs in triples
            ]
        settings = (
            cfg["site_um"] * 6.02214076e-10,
            0.0 if drop_sites else cfg["site_weight"],
            0.0 if drop_sites else cfg["specificity_weight"],
        )
        pair, w, info = joint_site.refine(
            a,
            params,
            cfg["joint_steps"],
            loss,
            triples,
            d["masses"],
            d["sites"],
            d["conditions"],
            settings,
            references if fixed_reference else None,
        )
        junction = mayer.wedge_coefficients(w)[0]
        print(label, info, flush=True)
        np.savez(checkpoint, pair=pair, junction=junction)
        report(label, pair, junction)


def heldout(args):
    mc = args.root / "mc"
    panel = args.root / "data/relaxed-test-1"
    _, entries, _, held = split(args.root)
    valid = [p for p, r in load(panel / "panel.json")["records"].items() if r]
    original = load(mc / "surface-joint-ranking-1.json")["records"]
    models = {
        k: np.array(load(mc / k / "fit.json")["mined"])
        for k in ("geometry-B1", "surface-joint-1")
    }
    for label in (
        "no_b3",
        "no_sites",
        "angular_only",
        "b3_only",
        "sites_only",
        "fixed_reference",
    ):
        with np.load(args.out / f"{label}.npz") as saved:
            models[label] = saved["pair"]

    def score(pid):
        if entries[pid]["c30"] not in held:
            raise ValueError("expected held-out monomer")
        src = mc / "stability-2" / pid
        cond = np.array(recipe(entries[pid]))
        with np.load(panel / f"{pid}.npz") as data:
            counts = data["counts"]
        with TemporaryDirectory() as d:
            folder = Path(d)
            shutil.copy(src / "shape.json", folder)
            shutil.copy(src / "endpoint.json", folder / "raw.json")
            poses = sample(
                args, folder, 71000 + valid.index(pid), 30000, 0, pair_basis=True
            )
        result = {
            k: compare(counts, poses["pair_counts"], mixture.coefficients(w, cond))
            for k, w in models.items()
        }
        for k in original[pid]:
            for field in ("single_share", "auc"):
                np.testing.assert_allclose(result[k][field], original[pid][k][field])
        return pid, result

    with ThreadPoolExecutor(args.jobs) as pool:
        rows = dict(pool.map(score, original))
    summary = {}
    for cls in ("all", "salt", "polymer"):
        ids = [p for p in rows if cls == "all" or entries[p]["cls"] == cls]
        weights = cluster_weights([entries[p]["c30"] for p in ids])
        summary[cls] = {
            k: {
                field: weights @ np.array([rows[p][k][field] for p in ids])
                for field in ("single_share", "auc")
            }
            for k in models
        }
    (args.out / "heldout.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("bin", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    data = replay(args)
    diagnose(data, args.out)
    heldout(args)


if __name__ == "__main__":
    main()
