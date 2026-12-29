"""Normalized joint chemistry by interface extent; no preferred size or sign."""

from collections import defaultdict

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit
from sklearn.model_selection import GroupKFold

from condition_contacts import one
from thermo_data import cluster_weights
from virial_core import interface_weight


def histogram(i, j, a, b, shell, ntypes):
    """A contact is shared if another edge uses either atom on the same body."""
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    shared = (np.bincount(i)[i] > 1) | (np.bincount(j)[j] > 1)
    index = 4 * (hi * (hi + 1) // 2 + lo) + 2 * shell + shared
    return np.bincount(index, minlength=2 * ntypes * (ntypes + 1))


def interfaces(entries, contacts, types):
    rows = {}
    for pid, r in entries.items():
        images = defaultdict(list)
        check = one((contacts / "cif" / f"{pid}.cif.gz", pid), joint=images)
        if (
            not check
            or check.get("n_pairs") != r["n_pairs"]
            or len(images) != r["neighbours"]
        ):
            raise ValueError(f"interface mismatch for {pid}")
        features = []
        for edges in images.values():
            i, j, a, b, shell = zip(*edges)
            features.append(
                histogram(
                    np.array(i),
                    np.array(j),
                    [types.index(t) for t in a],
                    [types.index(t) for t in b],
                    np.array(shell),
                    len(types),
                )
            )
        rows[pid] = np.array(features)
    return rows


def basis(counts, extent_only=False):
    """Sparse Mayer features. The omitted mass 1/(1+n) has unit weight."""
    n = counts.sum(1)
    if np.any(n <= 0):
        raise ValueError("empty interface")
    bins = np.minimum(np.floor(np.log2(n)).astype(int), 5)
    if extent_only:
        counts = n[:, None]
    i, k = np.nonzero(counts)
    width = counts.shape[1]
    return csr_matrix(
        (counts[i, k] / (1 + n[i]), (i, bins[i] * width + k)), shape=(len(n), 6 * width)
    )


def coefficients(w, cond):
    return np.expm1(cond @ w.reshape(-1, 5).T)


def rank_data(design, extent_only=False):
    cond, ids, signs, counts = design
    x = basis(counts, extent_only).tocoo()
    return cond, ids, signs, x.row, x.col, x.data


def scores(w, data):
    cond, ids, signs, row, col, mass = data
    recipe = cond[ids[row]]
    logw = (recipe * w.reshape(-1, 5)[col]).sum(1)
    z = 1 + np.bincount(row, mass * np.expm1(logw))
    delta = np.bincount(ids, -signs * np.log(z))
    return delta, mass * np.exp(logw) / z[row]


def loss(w, data, weights, banks, mine, pooling=0.0):
    cond, ids, signs, row, col, _ = data
    delta, responsibility = scores(w, data)
    # Scale ridge by basis width so tying all chemical channels gives the
    # same penalty as the independently fitted extent-only control.
    ridge = 0.001 * 30 / len(w)
    value = weights @ np.logaddexp(0, delta) + 0.5 * ridge * (w @ w)
    factor = -(weights * expit(delta))[ids[row]] * signs[row] * responsibility
    grad = ridge * w.reshape(-1, 5)
    if pooling:
        channels = w.reshape(6, -1, 5)
        deviation = (channels - channels.mean(1, keepdims=True)).reshape(-1, 5)
        value += 0.5 * pooling * np.sum(deviation**2)
        grad += pooling * deviation
    for j in range(5):
        grad[:, j] += np.bincount(col, factor * cond[ids[row], j], minlength=len(grad))
    for recipe, x, ratio, pos, first, negatives, mass in banks:
        a = coefficients(w, recipe)
        z = ratio + first @ a
        error = np.log(z / (ratio + 2.5))
        value += mass * 0.5 * error**2
        g = error * first / z
        if mine and pos is not None:
            fn, fp = negatives @ a, pos @ a
            gap = np.log1p(fn)[:, None] - np.log1p(fp)
            value += mass * 0.25 * np.logaddexp(0, gap).mean()
            p = expit(gap) / gap.size
            g += 0.25 * (
                negatives.T @ (p.sum(1) / (1 + fn)) - pos.T @ (p.sum(0) / (1 + fp))
            )
        grad += mass * np.outer(g * (1 + a), recipe)
    return value, grad.ravel()


def bank_data(banks, extent_only=False, groups=None, *, masses=None):
    result = []
    if masses is None:
        masses = cluster_weights(
            groups if groups is not None else np.arange(len(banks))
        )
    for mass, (recipe, counts, excluded, positives, *extra) in zip(
        masses, banks, strict=True
    ):
        x = basis(counts, extent_only)
        pos = basis(positives, extent_only).toarray() if len(positives) else None
        importance = extra[0] if extra else np.ones(len(counts))
        ratio = importance.sum() / excluded
        first = (x.T @ importance) / excluded
        result.append((recipe, x, ratio, pos, first, None, mass))
    return result


def mine_banks(w, banks):
    """Freeze the hard set for a smooth second optimization."""
    result = []
    for recipe, x, ratio, pos, first, _, mass in banks:
        negatives = None
        if pos is not None:
            f = x @ coefficients(w, recipe)
            negatives = x[np.argsort(-f, kind="stable")[:32]].toarray()
        result.append((recipe, x, ratio, pos, first, negatives, mass))
    return result


def select_pooling(pairs, rows, banks, bank_groups, solve, design):
    """Choose shrinkage toward each extent's channel mean, using training clusters only."""
    groups = np.array([a["c30"] for a, b in pairs])
    grid = (0.01, 0.001, 0.0001)
    scores_by_fold = []

    def subset(idx, tied=False):
        data = rank_data(design([pairs[i] for i in idx], rows), tied)
        keys, inverse, counts = np.unique(
            groups[idx], return_inverse=True, return_counts=True
        )
        weights = np.repeat(0.5 / counts[inverse] / len(keys), 2)
        set_keys = set(keys)
        selected = [i for i, k in enumerate(bank_groups) if k in set_keys]
        return (
            data,
            weights,
            bank_data(
                [banks[i] for i in selected], tied, np.asarray(bank_groups)[selected]
            ),
        )

    for tr, va in GroupKFold(3).split(pairs, groups=groups):
        d, wt, b = subset(tr, True)
        start = solve(lambda w: loss(w, d, wt, b, False), np.zeros(30))
        neg = mine_banks(start, b)
        tied = solve(lambda w: loss(w, d, wt, neg, True), start)
        d, wt, b = subset(tr)
        test, tw, tb = subset(va)
        width = b[0][1].shape[1] // 6

        def expand(w):
            return np.repeat(w.reshape(6, 5), width, axis=0).ravel()

        def score(w):
            return loss(w, test, tw, tb, False)[0] - 0.5 * 0.001 / width * (w @ w)

        result = [score(expand(tied))]
        start = expand(start)
        for strength in grid:
            pair = solve(lambda w: loss(w, d, wt, b, False, strength), start)
            neg = mine_banks(pair, b)
            fit = solve(lambda w: loss(w, d, wt, neg, True, strength), pair)
            result.append(score(fit))
        scores_by_fold.append(result)
    means = np.mean(scores_by_fold, axis=0)
    options = [None, *grid]
    return dict(
        options=options,
        folds=scores_by_fold,
        mean=means.tolist(),
        best_mixture=grid[np.argmin(means[1:])],
        extent_wins=bool(np.argmin(means) == 0),
    )


def diagnostics(counts, table):
    """Counterfactual equal-composition halves, not a physical cleavage energy."""
    n = counts.sum(1).astype(int)
    bins = np.minimum(np.floor(np.log2(n)).astype(int), 5)

    def energy(size):
        k = np.minimum(np.floor(np.log2(np.maximum(size, 1))).astype(int), 5)
        total = (counts * table[k]).sum(1) * size / n
        return -np.log(interface_weight(total, size))

    e = energy(n)
    attractive = np.maximum(0, np.expm1(-e))
    gap = e - energy(n // 2) - energy(n - n // 2)
    return dict(
        samples=np.bincount(bins, minlength=6).tolist(),
        energy_sum=np.bincount(bins, e, minlength=6).tolist(),
        attraction=np.bincount(bins, attractive, minlength=6).tolist(),
        split_preferred=int(((n >= 2) & (gap > 0)).sum()),
        splittable=int((n >= 2).sum()),
    )
