"""Nonnegative endpoint Mayer basis, with geometry-only virial moments."""

from collections import Counter, defaultdict

import numpy as np
from scipy.special import expit

from condition_contacts import one
from paired_rank import recipe
from thermo_data import weighted
from virial_core import mayer_energy, reduced_b2, reduced_b3


def coefficients(w, cond):
    # Scale softplus so the initial sum for a typical small interface is O(10).
    return 5 * np.logaddexp(0, cond @ w.reshape(-1, 5).T)


def interfaces(entries, contacts, types):
    result = {}
    for pid, r in entries.items():
        images = defaultdict(Counter)
        check = one((contacts / "cif" / f"{pid}.cif.gz", pid), interfaces=images)
        if (
            not check
            or check.get("n_pairs") != r["n_pairs"]
            or len(images) != r["neighbours"]
        ):
            raise ValueError(f"interface mismatch for {pid}")
        rows = np.zeros((len(images), 2 * len(types)))
        for row, counts in zip(rows, images.values(), strict=True):
            for (shell, a, b), n in counts.items():
                for t in (a, b):
                    row[2 * types.index(t) + shell] += n
        result[pid] = rows
    return result


def design(pairs, rows):
    ids, signs, features, conditions = [], [], [], []
    for a, b in pairs:
        for native, other in ((a, b), (b, a)):
            conditions.append(recipe(native))
            for sign, r in ((1, native), (-1, other)):
                x = rows[r["id"]]
                features.append(x)
                ids.extend([len(conditions) - 1] * len(x))
                signs.extend([sign / np.sqrt(a["n_pairs"] + b["n_pairs"])] * len(x))
    return np.array(conditions), np.array(ids), np.array(signs), np.vstack(features)


def scores(w, rank):
    cond, ids, signs, x = rank
    f = (x * coefficients(w, cond)[ids]).sum(1)
    return np.bincount(ids, signs * mayer_energy(f)), f


def moments(bank):
    """Reduced B2 vector and B3 pair tensor; coordinate zero is fixed at one."""
    counts = bank["counts"]
    x = bank["pair_counts"]
    first = x[: counts[:, 1].sum()].sum(0) / counts[:, 0].sum()
    # Rust codes -1 for overlap (f=-1), -2 for outside (f=0).
    basis = np.zeros((len(x) + 2, x.shape[1] + 1))
    basis[:-2, 1:] = x
    basis[-1, 0] = -1
    r, s = counts[:, 1] / counts[:, 0]
    tensor = np.zeros((basis.shape[1],) * 3)
    for ids, mass in zip(
        np.split(bank["triangle_indices"], 3), (1, 2 * s, r * s), strict=True
    ):
        a, b, c = (basis[i] for i in ids.T)
        ab = (a[:, :, None] * b[:, None, :]).reshape(len(a), -1)
        tensor += (ab.T @ c).reshape(tensor.shape) * (mass / len(ids))
    return first, reduced_b3(tensor)


def polynomial(first, tensor, coeff):
    u = np.r_[1.0, coeff]
    b3, grad = cubic(tensor, u)
    return reduced_b2(first @ coeff, 1), b3, grad[1:]


def cubic(tensor, u):
    b3 = u @ (tensor @ u) @ u
    grad = sum((np.moveaxis(tensor, i, 0) @ u) @ u for i in range(3))
    return b3, grad


def wedge_moments(features, triangle, coeff, obs, p, base):
    """One factor on an open wedge; three on a closed triangle. Pairs are frozen."""
    x = features[:, 0]
    a, b, c = features[triangle].transpose(1, 0, 2)
    ab = (a[:, :, None] * b[:, None, :]).reshape(len(a), x.shape[1] ** 2)
    tensor = (ab.T @ (coeff[triangle, None] * c)).reshape((x.shape[1],) * 3)
    linear = coeff[~triangle] @ x[~triangle]
    return obs, p @ x, base - coeff.sum(), linear, tensor


def wedge_coefficients(w):
    # Convert unconstrained parameters to signed Mayer coefficients. Each
    # orientation feature is bounded by one except skew, bounded by four.
    bounds = np.array([1, 1, 1, 1, 1, 1, 4, 1])
    norm = np.hypot(w[-8:], 1e-5)
    floor = bounds @ norm + 1e-4
    return np.r_[np.logaddexp(0, w[:-8]) + floor - 1, w[-8:]], bounds * w[-8:] / norm


def wedge_loss(w, examples, example_weights=None):
    g, deriv = wedge_coefficients(w)
    # A one-hot angle bin always contributes exactly one constant.
    u = g.copy()
    u[:-8] += 1
    value, grad = 0.025 * (g @ g), 0.05 * g
    for mass, (obs, mean, base, linear, tensor) in weighted(examples, example_weights):
        closed, dc = cubic(tensor, u)
        b3 = base + linear @ u + closed
        error = b3 - np.clip(b3, -1, 1)
        z = mean @ u
        observed = obs @ u
        value += mass * (np.log(z) - np.log(observed).mean() + 0.05 * error**2)
        grad += (
            mean / z - (obs / observed[:, None]).mean(0) + 0.1 * error * (linear + dc)
        ) * mass
    grad[-8:] += grad[:-8].sum() * deriv
    grad[:-8] *= expit(w[:-8])
    return value, grad


def loss(w, rank, weights, banks, mine, bank_weights=None):
    cond, ids, signs, x = rank
    delta, f = scores(w, rank)
    value = weights @ np.logaddexp(0, delta) + 0.0005 * (w @ w)
    factor = -(weights * expit(delta))[ids] * signs / (1 + f)
    grad = 0.001 * w.reshape(-1, 5)
    grad += (
        factor[:, None] * x * (5 * expit(cond @ w.reshape(-1, 5).T)[ids])
    ).T @ cond[ids]
    for mass, (recipe_vec, decoy, excluded, positive, first) in weighted(
        banks, bank_weights
    ):
        a = coefficients(w, recipe_vec)
        ratio = len(decoy) / excluded
        z = ratio + first @ a
        error = np.log(z / (ratio + 2.5))
        value += mass * 0.5 * error**2
        g = error * first / z
        if mine and len(positive):
            k = min(32, len(decoy))
            neg = decoy[np.argpartition(-(decoy @ a), k - 1)[:k]]
            fp, fn = positive @ a, neg @ a
            gap = mayer_energy(fp) - mayer_energy(fn)[:, None]
            value += mass * 0.25 * np.logaddexp(0, gap).mean()
            p = expit(gap) / gap.size
            g += 0.25 * ((p.sum(1) / (1 + fn)) @ neg - (p.sum(0) / (1 + fp)) @ positive)
        grad += (
            np.outer(g * 5 * expit(w.reshape(-1, 5) @ recipe_vec), recipe_vec) * mass
        )
    return value, grad.ravel()
