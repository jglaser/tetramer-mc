#!/usr/bin/env python3
"""Train a shared uncapped pair and junction model; never calibrate on test shapes."""

import argparse
import json
from functools import partial
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

import mayer
import interface_mixture as mixture
from importance_b2 import training_bank
from endpoint_mc import atom_type, load_monomer
from orientation import bins, observed
from pair_energy import extract, macro
from paired_rank import recipe
from thermo_data import TARGETS, cluster_weights, recipe_weights, split, weighted
from virial import N_BINS, sample, virials, wedge_weights
from virial_core import mayer_energy, reduced_b3


def solve(loss, start, bounds=None, *, maxiter=1500):
    fit = minimize(
        loss,
        start,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": maxiter},
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def pair_loss(w, rank, weights, banks, mine, bank_weights=None):
    # Last row is a shared, recipe-dependent body contact intercept.
    t = w.reshape(-1, 5)
    reg = np.full_like(t, 0.1)
    reg[-1] = 0.001
    delta = rank @ w
    value = weights @ np.logaddexp(0, delta) + 0.5 * (reg * t * t).sum()
    grad = ((weights * expit(delta)) @ rank).reshape(t.shape) + reg * t
    for mass, (cond, x, excluded, positive) in weighted(banks, bank_weights):
        energy = x @ (t @ cond)
        z = logsumexp(-energy)
        mean = np.exp(-energy - z) @ x
        # B2* = 1 + (n_contact - Z)/n_excluded. Penalize the log
        # partition ratio to B2*=-1.5, not a squared exponential tail.
        error = z - np.log(len(x) + 2.5 * excluded)
        value += mass * 0.5 * error**2
        g = -error * mean
        if mine and len(positive):
            # Re-mine the lowest-energy decoys at every optimizer step.
            k = min(32, len(x))
            idx = np.argpartition(energy, k - 1)[:k]
            gap = positive @ (t @ cond) - energy[idx, None]
            value += mass * 0.25 * np.logaddexp(0, gap).mean()
            p = expit(gap) / gap.size
            g += 0.25 * (p.sum(0) @ positive - p.sum(1) @ x[idx])
        grad += mass * np.outer(g, cond)
    return value, grad.ravel()


def junction_data(bank, offset, native, base=None, mayer_wedge=False):
    """Factor B3 into pair-only value plus weighted expm1 of junction energies."""
    if base is None:
        base = virials(bank, offset, np.inf, np.zeros(N_BINS))[1]
    a, b, kind, c, *cos = bank["strata"][2].T
    features = np.concatenate(
        [np.eye(N_BINS)[bins(np.array(cos).T)], bank["features"]], axis=2
    )
    triangle = kind == 1
    total = np.where(triangle[:, None], features.sum(1), features[:, 0])
    logp = -a - b - 2 * offset - np.where(triangle, c + offset, 0)
    logp[kind == 0] = -np.inf
    counts = bank["counts"]
    mass = np.prod(counts[:, 1] / counts[:, 0])
    coeff = reduced_b3(mass * np.exp(logp) * np.where(triangle, 1, 3) / len(a))
    obs = np.array([np.r_[np.eye(N_BINS)[i], f] for i, f in native])
    if mayer_wedge:
        return mayer.wedge_moments(
            features, triangle, coeff, obs, np.exp(logp - logsumexp(logp)), base
        )
    return obs.mean(0), features[:, 0], logp - logsumexp(logp), base, total, coeff


def junction_loss(w, examples, example_weights=None):
    value, grad = 0.025 * (w @ w), 0.05 * w
    for mass, (obs, x, logp, base, total, coeff) in weighted(examples, example_weights):
        logits = logp - x @ w
        z = logsumexp(logits)
        change = np.expm1(-total @ w)
        b3 = base + coeff @ change
        # Weak stability prior outside [-1, 1], not a measured B3 label.
        error = b3 - np.clip(b3, -1, 1)
        value += mass * (obs @ w + z + 0.05 * error**2)
        g = obs - np.exp(logits - z) @ x
        g -= 0.1 * error * ((coeff * (change + 1)) @ total)
        grad += mass * g
    return value, grad


def model(types, w, cond, junction=None, use_mayer=False, use_mixture=False):
    v = (
        np.zeros(2 * len(types) + 1)
        if use_mixture
        else np.r_[mayer.coefficients(w, cond), 0.0]
        if use_mayer
        else w.reshape(-1, 5) @ cond
    )
    weights = dict(zip(types, v[:-1].reshape(-1, 2).tolist(), strict=True))
    m = dict(endpoint_weights=weights, flags=[], weights=[0.0] * 7)
    if use_mayer:
        m["endpoint_mayer"] = True
    if use_mixture:
        m["interface_weights"] = np.exp(w.reshape(-1, 5) @ cond).reshape(6, -1).tolist()
    if junction is not None:
        m.update(
            endpoint_offset=v[-1],
            endpoint_wedge=junction[:N_BINS].tolist(),
            endpoint_orientation=junction[N_BINS:].tolist(),
        )
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("bin", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument(
        "--training-geometry",
        type=Path,
        help="use all eligible monomers from thermo_data.py, weighted by cluster",
    )
    ap.add_argument("--samples", type=int, default=30000)
    ap.add_argument("--triples", type=int, default=10000)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--site-samples", type=int, default=0)
    ap.add_argument(
        "--surface-sites",
        action="store_true",
        help="cut two-contact growth sites instead of bulk cavities",
    )
    ap.add_argument("--site-weight", type=float, default=0.01)
    ap.add_argument(
        "--specificity-weight",
        type=float,
        help="split surface loss into cohesion (--site-weight) and conditional specificity",
    )
    ap.add_argument("--site-um", type=float, default=2800.0)
    ap.add_argument(
        "--joint-steps",
        type=int,
        default=0,
        help="maximum joint pair/junction steps after the split surface fit",
    )
    ap.add_argument(
        "--mayer",
        action="store_true",
        help="learn nonnegative Mayer endpoints without a well",
    )
    ap.add_argument(
        "--no-intercept",
        action="store_true",
        help="fix all recipe coefficients of the molecular contact well at zero",
    )
    ap.add_argument(
        "--mayer-wedge",
        action="store_true",
        help="fit signed Mayer junctions with --mayer",
    )
    ap.add_argument(
        "--mixture",
        action="store_true",
        help="learn joint atom chemistry by extent, with signed Mayer junctions",
    )
    ap.add_argument(
        "--pool-chemistry",
        action="store_true",
        help="select chemical shrinkage within training clusters",
    )
    ap.add_argument(
        "--importance-fit",
        type=Path,
        help="freeze discovery and pooling from a matching training-only mixture fit.json",
    )
    ap.add_argument(
        "--fixed-pooling",
        type=float,
        help="reuse a training-selected chemistry penalty",
    )
    ap.add_argument(
        "--matched-panel",
        type=Path,
        help="restrict training to connected structures in relaxed_data.py output",
    )
    ap.add_argument(
        "--relaxed",
        action="store_true",
        help="use the matched panel's globally relaxed positives and rankings",
    )
    ap.add_argument(
        "--reuse-banks",
        type=Path,
        help="reuse pair draws from the original matched-panel fit",
    )
    args = ap.parse_args()
    if args.relaxed and not args.matched_panel:
        ap.error("--relaxed requires --matched-panel")
    if args.matched_panel and (
        not args.mixture or not args.training_geometry or args.pool_chemistry
    ):
        ap.error(
            "--matched-panel requires --mixture --training-geometry and fixed pooling"
        )
    if args.reuse_banks and not args.matched_panel:
        ap.error("--reuse-banks requires --matched-panel")
    if args.fixed_pooling is not None and (
        not args.mixture
        or args.importance_fit
        or args.pool_chemistry
        or not np.isfinite(args.fixed_pooling)
        or args.fixed_pooling < 0
    ):
        ap.error("--fixed-pooling requires a nonnegative value and --mixture alone")
    if args.importance_fit and (not args.mixture or args.pool_chemistry):
        ap.error("--importance-fit requires --mixture without --pool-chemistry")
    if args.pool_chemistry and not args.mixture:
        ap.error("--pool-chemistry requires --mixture")
    if args.mixture:
        args.mayer = args.mayer_wedge = True
    if args.mayer_wedge and not args.mayer:
        ap.error("--mayer-wedge requires --mayer")
    if min(args.samples, args.triples, args.jobs) <= 0 or args.blocks < 2:
        ap.error("use positive sizes and at least two independent blocks")
    if args.surface_sites and not args.site_samples:
        ap.error("--surface-sites requires --site-samples")
    if args.joint_steps < 0 or (args.joint_steps and args.specificity_weight is None):
        ap.error("joint refinement needs a split surface fit and positive steps")
    if args.specificity_weight is not None and (
        not args.surface_sites
        or not np.isfinite(args.specificity_weight)
        or args.specificity_weight < 0
    ):
        ap.error("--specificity-weight needs surface sites and a nonnegative weight")
    if args.site_samples and (
        not (args.mixture and args.relaxed and args.matched_panel)
        or args.site_samples < 0
        or not all(np.isfinite(x) and x > 0 for x in (args.site_weight, args.site_um))
    ):
        ap.error("site fitting needs a relaxed mixture and positive site settings")
    args.out.mkdir(parents=True)
    (args.out / "args.json").write_text(json.dumps(vars(args), default=str))
    contacts = args.root / "condcontacts"
    npz = args.root / "data/poly/npz"
    geometry = args.training_geometry
    train_npz = geometry / "npz" if geometry else npz
    assembly = json.loads(
        ((geometry or args.root / "data") / "assembly.json").read_text()
    )
    pairs, entries, groups, held = split(args.root)
    original_pairs = pairs
    train = ~np.isin(groups, list(held))
    auxiliary = {}
    if geometry and (geometry / "unpaired.json").exists():
        if not args.mixture or args.importance_fit or args.pool_chemistry:
            ap.error(
                "unpaired geometry requires uniform --mixture; use --fixed-pooling for shrinkage"
            )
        auxiliary = json.loads((geometry / "unpaired.json").read_text())
        test_proteins = {r["protein"] for r in entries.values() if r["c30"] in held}
        for pid, r in auxiliary.items():
            if (
                pid in entries
                or r["id"] != pid
                or not r["c30"]
                or r["c30"] in held
                or r["protein"] in test_proteins
                or r["cls"] not in ("polymer", "salt")
            ):
                raise ValueError(f"invalid unpaired training entry: {pid}")
    shapes = {**entries, **auxiliary}
    selected = {}
    for pid, r in shapes.items():
        group = r["c30"]
        if group in held:
            continue
        if geometry and assembly.get(pid, {}).get("c30") != group:
            raise ValueError(f"training geometry split mismatch for {pid}")
        if not assembly.get(pid, {}).get("monomer"):
            continue
        if geometry and assembly[pid]["status"] != "ok":
            continue
        if not (train_npz / f"{pid}.npz").exists():
            if geometry:
                raise FileNotFoundError(train_npz / f"{pid}.npz")
            continue
        if geometry or group not in selected:
            selected.setdefault(group, []).append(pid)
    if not selected:
        raise ValueError("no eligible training geometry")
    types = ["+", "-", "C", "N", "O", "P", "Se"]
    dim = 2 * len(types) + int(not args.mayer)
    seed_ids = {
        pid: i
        for i, pid in enumerate(
            sorted(
                (pid for members in selected.values() for pid in members),
                key=auxiliary.__contains__,
            )
        )
    }
    if args.mixture:
        dim = 2 * len(types) * (len(types) + 1)
        if args.importance_fit:
            prior = json.loads(args.importance_fit.read_text())
            panel = {
                k: v if isinstance(v, list) else [v] for k, v in prior["train"].items()
            }
            if (
                not prior["mixture"]
                or prior["types"] != types
                or panel != selected
                or prior["held"] != sorted(held)
            ):
                raise ValueError("importance fit must match training panel and holdout")
            discovery = np.array(prior["mined"])
            fixed_pooling = prior["pooling_cv"]["best_mixture"]
        if args.reuse_banks:
            cached = json.loads((args.reuse_banks / "args.json").read_text())
            old = json.loads((args.reuse_banks / "fit.json").read_text())
            if (
                not old["mixture"]
                or old["types"] != types
                or old["held"] != sorted(held)
                or old["train"] != selected
                or cached["samples"] != args.samples
                or cached.get("importance_fit")
                != (str(args.importance_fit) if args.importance_fit else None)
            ):
                raise ValueError("incompatible saved training banks")
        if args.matched_panel:
            panel = json.loads((args.matched_panel / "panel.json").read_text())
            if (
                panel["test"]
                or panel["types"] != types
                or panel["held"] != sorted(held)
                or set(panel["records"])
                != {pid for pid, r in entries.items() if r["c30"] not in held}
                or auxiliary
            ):
                raise ValueError("incompatible training relaxation panel")
            valid = {pid for pid, v in panel["records"].items() if v}
            selected = {
                k: [pid for pid in ids if pid in valid]
                for k, ids in selected.items()
                if valid.intersection(ids)
            }
            pairs = [
                (a, b)
                for a, b in pairs
                if a["c30"] in held or {a["id"], b["id"]} <= valid
            ]
            groups = np.array([a["c30"] for a, b in pairs])
            train = ~np.isin(groups, list(held))
            if not selected or not train.any():
                raise ValueError("empty matched panel")
        if args.relaxed:
            rows = mixture.interfaces(
                {k: v for k, v in entries.items() if v["c30"] in held}, contacts, types
            )
            for pid in valid:
                with np.load(args.matched_panel / f"{pid}.npz") as data:
                    rows[pid] = data["counts"]
            pairs = [
                (
                    dict(a, n_pairs=rows[a["id"]].sum()),
                    dict(b, n_pairs=rows[b["id"]].sum()),
                )
                if use
                else (a, b)
                for (a, b), use in zip(pairs, train, strict=True)
            ]
        else:
            rows = mixture.interfaces(entries, contacts, types)
    elif args.mayer:
        rows = mayer.interfaces(entries, contacts, types)
    else:
        hist = extract(pairs, contacts)

    def vector(r):
        row = np.zeros(dim)
        for (shell, a, b), count in hist[r["id"]].items():
            for atom in (a, b):
                row[2 * types.index(atom) + shell] += count
        row[-1] = r["neighbours"]
        return row

    # Treat the deposited lattice score as a noisy sum, not a two-state
    # binding free energy. This scale is used only in the observation model.
    rank = (
        None
        if args.mayer
        else np.array(
            [
                [
                    np.outer(vector(a) - vector(b), recipe(r)).ravel()
                    * sign
                    / np.sqrt(a["n_pairs"] + b["n_pairs"])
                    for sign, r in [(1, a), (-1, b)]
                ]
                for a, b in pairs
            ]
        )
    )
    _, idx, counts = np.unique(groups[train], return_inverse=True, return_counts=True)
    weights = np.repeat(0.5 / counts[idx] / len(counts), 2)
    start = np.zeros(dim * 5 * (6 if args.mixture else 1))

    def prepare(folder, src, dst, w, source_dir=train_npz):
        folder.mkdir(parents=True, exist_ok=True)
        shape = load_monomer(source_dir / f"{src}.npz")
        cond = np.array(recipe(shapes[dst]))
        (folder / "shape.json").write_text(json.dumps(shape))
        (folder / "raw.json").write_text(
            json.dumps(
                model(types, w, cond, use_mayer=args.mayer, use_mixture=args.mixture)
            )
        )
        return shape, cond

    def positives(pid, shape):
        if args.relaxed:
            with np.load(args.matched_panel / f"{pid}.npz") as data:
                return data["counts"], list(
                    zip(data["angles"], data["patches"], strict=True)
                )
        rows = []
        native = observed(train_npz / f"{pid}.npz", shape, rows)
        kinds = np.array(
            [2 * types.index(atom_type(r, a)) for r, _, a in shape["atom_names"]]
        )
        positive = np.zeros((len(rows), dim))
        for row, d in zip(positive, rows, strict=True):
            if args.mixture:
                row[:] = mixture.histogram(
                    d.row,
                    d.col,
                    kinds[d.row] // 2,
                    kinds[d.col] // 2,
                    (d.data > 3.5).astype(int),
                    len(types),
                )
                continue
            for atoms in (d.row, d.col):
                np.add.at(row, kinds[atoms] + (d.data > 3.5), 1)
            if not args.mayer:
                row[-1] = 1
        return positive, native

    def training(item):
        _, pid = item
        i = seed_ids[pid]
        folder = args.out / "train" / pid
        shape, cond = prepare(folder, pid, pid, start)
        positive, native = positives(pid, shape)
        if pid not in auxiliary:
            other = next(
                r
                for a, b in original_pairs
                for s, r in ((a, b), (b, a))
                if s["id"] == pid
            )
            alt = np.array(recipe(other))
        if args.reuse_banks:
            prior_dir = args.reuse_banks / "train" / pid
            if (folder / "shape.json").read_bytes() != (
                prior_dir / "shape.json"
            ).read_bytes():
                raise ValueError(f"cached shape mismatch for {pid}")
            with np.load(prior_dir / "interfaces.npz") as data:
                x, excluded = data["counts"], float(data["excluded"])
                extra = (data["importance"],) if args.importance_fit else ()
                return (
                    (cond, x, excluded, positive, *extra),
                    (alt, x, excluded, [], *extra),
                ), native
        if args.importance_fit:
            coeff = mixture.coefficients(discovery, np.stack([cond, alt])).T
            x, excluded, importance = training_bank(
                args.bin / "endpoint-virial", folder, coeff, 31000 + i, 2 * args.samples
            )
            np.savez_compressed(
                folder / "interfaces.npz",
                counts=x,
                excluded=excluded,
                importance=importance,
            )
            return (
                (cond, x, excluded, positive, importance),
                (alt, x, excluded, [], importance),
            ), native
        bank = sample(
            args,
            folder,
            11000 + i,
            args.samples,
            args.triples if args.mayer and not args.mixture else 0,
            pair_basis=True,
        )
        x = bank["pair_counts"][: len(bank["energies"])].astype(float)
        extra = ()
        if args.mixture:
            np.savez_compressed(
                folder / "interfaces.npz",
                counts=x.astype(int),
                excluded=bank["counts"][:, 0].sum(),
            )
        elif args.mayer:
            first, tensor = mayer.moments(bank)
            np.savez(folder / "moments.npz", first=first, tensor=tensor)
            extra = (first,)
        else:
            x = np.column_stack([x, np.ones(len(x))])
        excluded = bank["counts"][:, 0].sum()
        if pid in auxiliary:
            return ((cond, x, excluded, positive),), native
        return (
            (cond, x, excluded, positive, *extra),
            (alt, x, excluded, [], *extra),
        ), native

    def evaluate(w, extent_only=False):
        if args.mixture:
            d = mixture.scores(w, extent_test if extent_only else test_rank)[0].reshape(
                -1, 2
            )
        elif args.mayer:
            d = mayer.scores(w, test_rank)[0].reshape(-1, 2)
        else:
            d = rank[~train] @ w
        g = groups[~train]
        extra = {}
        if args.mixture:
            dn = np.array(
                [
                    pairs[i][0]["neighbours"] - pairs[i][1]["neighbours"]
                    for i in np.flatnonzero(~train)
                ]
            )
            favors_more = dn[:, None] * d * np.array([1, -1]) < 0
            extra = dict(
                reversals=int((d.prod(1) > 0).sum()),
                both_correct=int((d < 0).all(1).sum()),
                more_neighbors=favors_more[dn != 0].mean(),
            )
        return dict(
            accuracy=macro(((d < 0) + 0.5 * (d == 0)).mean(1), g).mean(),
            log_loss=macro(np.logaddexp(0, d).mean(1), g).mean(),
            **extra,
        )

    with ThreadPoolExecutor(args.jobs) as pool:
        # Append new structures so the original uniform draws retain their seeds.
        included = {pid for ids in selected.values() for pid in ids}
        items = list(enumerate(pid for pid in seed_ids if pid in included))
        paired, native = zip(*pool.map(training, items))
        shape_groups = [shapes[pid]["c30"] for _, pid in items]
        sizes = np.array([len(pair) for pair in paired])
        starts = np.cumsum(sizes) - sizes
        bank_groups = np.repeat(shape_groups, sizes)
        masses = recipe_weights(shape_groups, sizes)
        banks = [bank for pair in paired for bank in pair]
        print(
            "Ranking clusters:",
            len(counts),
            "geometry clusters:",
            len(selected),
            "structures:",
            len(items),
            "virial banks:",
            len(banks),
            flush=True,
        )
        if args.mayer:
            x, test_rank = (
                mayer.design([pairs[i] for i in np.flatnonzero(mask)], rows)
                for mask in (train, ~train)
            )
            loss = mayer.loss
            if args.mixture:
                pooling = (
                    fixed_pooling
                    if args.importance_fit
                    else (args.fixed_pooling or 0.0)
                )
                if args.pool_chemistry:
                    cv = mixture.select_pooling(
                        [pairs[i] for i in np.flatnonzero(train)],
                        rows,
                        banks,
                        bank_groups,
                        solve,
                        mayer.design,
                    )
                    pooling = cv["best_mixture"]
                    print("Training-only pooling CV:", cv, flush=True)
                extent_train, extent_test = (
                    mixture.rank_data(x, True),
                    mixture.rank_data(test_rank, True),
                )
                extent_banks = mixture.bank_data(banks, True, masses=masses)
                extent_pair = solve(
                    lambda w: mixture.loss(
                        w, extent_train, weights, extent_banks, False
                    ),
                    np.zeros(30),
                )
                extent_banks = mixture.mine_banks(extent_pair, extent_banks)
                extent = solve(
                    lambda w: mixture.loss(
                        w, extent_train, weights, extent_banks, True
                    ),
                    extent_pair,
                )
                x, test_rank = mixture.rank_data(x), mixture.rank_data(test_rank)
                banks = mixture.bank_data(banks, masses=masses)
                loss = partial(mixture.loss, pooling=pooling)
        else:
            x = rank[train].reshape(-1, len(start))
            loss = pair_loss
        bounds = None
        if args.no_intercept and not args.mayer:
            bounds = [(None, None)] * (len(start) - 5) + [(0, 0)] * 5
        control = solve(lambda w: loss(w, x, weights, [], False), start, bounds)
        if not args.mixture:
            loss = partial(loss, bank_weights=cluster_weights(bank_groups))
        pair = solve(lambda w: loss(w, x, weights, banks, False), start, bounds)
        if args.mixture:
            banks = mixture.mine_banks(pair, banks)
        mined = solve(lambda w: loss(w, x, weights, banks, True), pair, bounds)

        def triples(item):
            i, pid = item
            if not native[i]:
                return None
            folder = args.out / "train" / pid
            _, cond = prepare(folder, pid, pid, mined)
            v = mined.reshape(-1, 5) @ cond
            bank = sample(
                args,
                folder,
                11000 + seed_ids[pid],
                args.samples,
                args.triples,
                True,
                pair_basis=bool(args.importance_fit or args.joint_steps),
            )
            if args.mixture:
                _, x, _, _, first, _, _ = banks[starts[i]]
                if args.importance_fit:
                    # B3 uses independent uniform arms, not the discovery proposal.
                    x = mixture.basis(bank["pair_counts"][: len(bank["energies"])])
                    first = (
                        np.asarray(x.sum(axis=0)).ravel() / bank["counts"][:, 0].sum()
                    )
                a = mixture.coefficients(mined, cond)
                np.testing.assert_allclose(
                    bank["energies"], mayer_energy(x @ a), atol=1e-10
                )
                direct = virials(bank, 0.0, np.inf, np.zeros(N_BINS))
                np.testing.assert_allclose(direct[0], 1 - first @ a, atol=1e-10)
                example = junction_data(bank, 0.0, native[i], direct[1], True)
                if args.joint_steps:
                    import joint_site

                    return example, joint_site.triple_bank(bank, example[0])
                return example
            if args.mayer:
                a = mayer.coefficients(mined, cond)
                with np.load(folder / "moments.npz") as data:
                    b2, b3, _ = mayer.polynomial(data["first"], data["tensor"], a)
                np.testing.assert_allclose(
                    bank["energies"], mayer_energy(paired[i][0][1] @ a), atol=1e-10
                )
                np.testing.assert_allclose(
                    [b2, b3], virials(bank, 0, np.inf, np.zeros(N_BINS))[:2], atol=1e-9
                )
                return junction_data(bank, 0.0, native[i], b3, args.mayer_wedge)
            np.testing.assert_allclose(
                bank["energies"], paired[i][0][1][:, :-1] @ v[:-1], atol=1e-10
            )
            return junction_data(bank, v[-1], native[i])

        junctions = {
            pid: e
            for (_, pid), e in zip(items, pool.map(triples, items), strict=True)
            if e is not None
        }
        examples = list(junctions.values())
        if not examples:
            raise ValueError("no training junctions")
        if args.joint_steps:
            examples, dynamic = zip(*examples, strict=True)
        example_weights = cluster_weights([shapes[pid]["c30"] for pid in junctions])
        if args.mayer_wedge:
            params = solve(
                lambda w: mayer.wedge_loss(w, examples, example_weights),
                np.zeros(N_BINS + 8),
                maxiter=6000,
            )
            junction, _ = mayer.wedge_coefficients(params)
            if args.site_samples:
                import site_loss

                def sample_site(pid):
                    folder = args.out / "train" / pid
                    chem = model(
                        types,
                        mined,
                        np.array(recipe(shapes[pid])),
                        junction,
                        True,
                        True,
                    )
                    chem["endpoint_mayer_wedge"] = True
                    return site_loss.bank(
                        args,
                        folder,
                        pid,
                        panel["records"][pid],
                        chem,
                        81000 + seed_ids[pid],
                        pair_basis=bool(args.joint_steps),
                    )

                sites = list(pool.map(sample_site, junctions))
                density = args.site_um * 6.02214076e-10
                baseline = junction
                if args.joint_steps:
                    joint_banks = sites
                    sites = [b[0] for b in joint_banks]
                params = solve(
                    lambda w: site_loss.combined(
                        w,
                        examples,
                        example_weights,
                        sites,
                        density,
                        args.site_weight,
                        args.specificity_weight,
                    ),
                    params,
                    maxiter=6000,
                )
                junction, _ = mayer.wedge_coefficients(params)
                final_sites = sites
                if args.joint_steps:
                    import joint_site

                    conditions = [np.array(recipe(shapes[pid])) for pid in junctions]
                    mined, params, joint_report = joint_site.refine(
                        mined,
                        params,
                        args.joint_steps,
                        lambda w: loss(w, x, weights, banks, True),
                        dynamic,
                        example_weights,
                        joint_banks,
                        conditions,
                        (density, args.site_weight, args.specificity_weight),
                    )
                    junction, _ = mayer.wedge_coefficients(params)
                    final_sites = [
                        site_loss.reweight(b, mixture.coefficients(mined, cond))[0]
                        for b, cond in zip(joint_banks, conditions, strict=True)
                    ]
                    print("Joint refinement:", joint_report, flush=True)
                report = {
                    pid: {
                        label: site_loss.occupancy(g, site, density)[2]
                        for label, g, site in [
                            ("baseline", baseline, original),
                            ("fit", junction, final),
                        ]
                    }
                    for pid, original, final in zip(
                        junctions, sites, final_sites, strict=True
                    )
                }
                (args.out / "sites.json").write_text(
                    json.dumps(report, indent=2, allow_nan=False)
                )
        else:
            junction = solve(
                lambda w: junction_loss(w, examples, example_weights),
                np.zeros(N_BINS + 8),
            )
        fit = dict(
            mixture=args.mixture,
            mayer=args.mayer,
            mayer_wedge=args.mayer_wedge,
            types=types,
            train=selected if geometry else {k: ids[0] for k, ids in selected.items()},
            junction_ids=list(junctions),
            held=sorted(held),
            junctions=len(examples),
            pair=pair.tolist(),
            mined=mined.tolist(),
            junction=junction.tolist(),
            ranking=dict(
                control=evaluate(control), pair=evaluate(pair), mined=evaluate(mined)
            ),
        )
        if args.mixture:
            if args.joint_steps:
                fit["joint_refinement"] = joint_report
            if args.matched_panel:
                fit["relaxed"] = args.relaxed
                fit["training_pairs"] = int(train.sum())
            if auxiliary:
                fit["unpaired"] = [pid for _, pid in items if pid in auxiliary]
            if args.fixed_pooling is not None:
                fit["fixed_pooling"] = pooling
            if args.importance_fit:
                fit["importance_fit"] = str(args.importance_fit)
                fit["fixed_pooling"] = pooling
            if args.pool_chemistry:
                fit["pooling_cv"] = cv
            fit["extent_only"] = extent.tolist()
            fit["ranking"]["extent_only"] = evaluate(extent, True)
        (args.out / "fit.json").write_text(json.dumps(fit, indent=2))
        print(fit["ranking"], flush=True)
        results = {}
        for a, b in TARGETS:
            for src, dst in [(a, b), (b, a)]:
                name = f"{src}-to-{dst}"
                folder = args.out / name / "source"
                _, cond = prepare(folder, src, dst, mined, npz)
                m = model(types, mined, cond, junction, args.mayer, args.mixture)
                if args.mayer_wedge:
                    m["endpoint_mayer_wedge"] = True

                def validate(i):
                    bank = sample(
                        args,
                        folder,
                        21000 + i,
                        5 * args.samples,
                        3 * args.triples,
                        True,
                        pair_basis=args.mixture,
                    )
                    offset = m["endpoint_offset"]
                    v = virials(
                        bank,
                        offset,
                        np.inf,
                        junction[:N_BINS],
                        junction[N_BINS:],
                        args.mayer_wedge,
                    )
                    e = bank["energies"] + offset
                    p = np.exp(-e - logsumexp(-e))
                    q = wedge_weights(bank, offset, np.inf)
                    extra = {}
                    if args.mixture:
                        counts = bank["pair_counts"][: len(e)]
                        table = np.array(m["interface_weights"])
                        np.testing.assert_allclose(
                            e,
                            mayer_energy(mixture.basis(counts) @ (table.ravel() - 1)),
                            atol=1e-10,
                        )
                        extra["extent"] = mixture.diagnostics(counts, table)
                    return dict(
                        **extra,
                        virials=v.tolist(),
                        minimum=e.min(),
                        max_pair_share=p.max(),
                        pair_ess=1 / (p @ p),
                        wedge_ess=1 / (q @ q),
                    )

                blocks = list(pool.map(validate, range(args.blocks)))
                results[name] = dict(model=m, blocks=blocks, runs={"source": {}})
                print(name, np.mean([b["virials"] for b in blocks], axis=0), flush=True)
        (args.out / "results.json").write_text(
            json.dumps(results, indent=2, allow_nan=False)
        )


if __name__ == "__main__":
    main()
