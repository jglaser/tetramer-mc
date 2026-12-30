"""Joint surface fit with pair-dependent angular reference and reduced B3."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

import interface_mixture as mixture
import mayer
import site_loss
from orientation import bins
from virial import N_BINS
from virial_core import reduced_b3


def triple_bank(bank, observed):
    basis = mixture.basis(bank["pair_counts"])
    r, s = bank["counts"][:, 1] / bank["counts"][:, 0]
    indices = bank["triangle_indices"].astype(np.int32)
    n = len(indices) // 3
    # The outside bond (-2) has zero Mayer function. The hard bond (-1)
    # contributes to the pair integral but not the angular reference.
    use = indices[:, 2] != -2
    pairs = indices[use].T.copy()
    mass = reduced_b3(np.repeat([1.0, 2 * s, r * s], n)[use] / n)
    valid = indices[-n:, 2] != -1
    arms = indices[-n:][valid].T.copy()
    closed = arms[2] >= 0
    features = np.concatenate(
        [
            np.eye(N_BINS)[bins(bank["strata"][2, valid, 4:])],
            bank["features"][valid],
        ],
        axis=2,
    )
    center = features[:, 0].copy()
    outer = features[closed, 1:].transpose(1, 0, 2).copy()
    coeff = reduced_b3(r * s * np.where(closed, 1.0, 3.0) / n)
    return basis, pairs, mass, arms, closed, center, outer, coeff, observed


def product_gradient(indices, values, scale):
    a, b, c = indices
    x, y, z = values[indices]
    # The last two entries are constant outside/overlap sentinels.
    size = len(values) - 2
    return sum(
        np.bincount(i, v, minlength=size + 2)[:size]
        for i, v in (
            (a % len(values), scale * y * z),
            (b % len(values), scale * x * z),
            (c % len(values), scale * x * y),
        )
    )


def angular_loss(coefficients, g, data, reference=None):
    basis, pairs, mass, arms, closed, center, outer, coeff, obs = data
    f = np.r_[basis @ coefficients, 0.0, -1.0]
    boltz = 1 + f
    a, b, c = f[pairs]
    pair_b3 = mass @ (a * b * c)
    a, b, c = boltz[arms]
    p = a * b * c
    u = 1 + center @ g
    v, w = 1 + outer @ g
    multiplier = u.copy()
    multiplier[closed] *= v * w
    correction = coeff * (multiplier - 1)
    b3 = pair_b3 + p @ correction
    error = b3 - np.clip(b3, -1, 1)
    slope = 0.1 * error
    observed = 1 + obs @ g
    # Diagnostic replay can fix just the angular reference, not B3.
    ref = p if reference is None else reference
    z = ref @ u
    loss = np.log(z / ref.sum()) - np.log(observed).mean() + 0.05 * error**2
    dp = slope * correction
    if reference is None:
        dp = u / z - 1 / p.sum() + dp
    df = product_gradient(arms, boltz, dp)
    if slope:
        df += product_gradient(pairs, f, slope * mass)
    du = slope * coeff * p
    extra = du[closed] * u[closed]
    du[closed] *= v * w
    dg = (ref / z + du) @ center - (obs / observed[:, None]).mean(0)
    dg += (extra * w) @ outer[0] + (extra * v) @ outer[1]
    return loss, basis.T @ df, dg, b3


def objective(
    pair,
    params,
    pair_loss,
    examples,
    weights,
    sites,
    conditions,
    settings,
    references=None,
):
    value, grad = pair_loss(pair)
    g, deriv = mayer.wedge_coefficients(params)
    value += 0.025 * (g @ g)
    dg = 0.05 * g
    if references is None:
        references = [None] * len(examples)
    for mass, data, bank, cond, reference in zip(
        weights, examples, sites, conditions, references, strict=True
    ):
        a = mixture.coefficients(pair, cond)
        angular, da, delta, _ = angular_loss(a, g, data, reference)
        site, factor = site_loss.reweight(bank, a)
        loss, ds, dlog = site_loss.split_gradients(g, site, *settings)
        _, rows, basis, _ = bank
        da += basis.T @ (dlog[rows] / factor)
        value += mass * (angular + loss)
        grad += mass * np.outer(da * (1 + a), cond).ravel()
        dg += mass * (delta + ds)
    dg[-8:] += dg[:-8].sum() * deriv
    dg[:-8] *= expit(params[:-8])
    return value, np.r_[grad, dg]


def refine(pair, params, steps, *args):
    start = np.r_[pair, params]
    # The pooled pair channels have much smaller curvature than the
    # shared angle bins and the constrained orientation coefficients.
    scale = np.r_[np.full(len(pair), 10.0), np.ones(N_BINS), np.full(8, 0.05)]

    def fun(step):
        w = start + scale * step
        loss, grad = objective(w[: len(pair)], w[len(pair) :], *args)
        return loss, grad * scale

    initial = fun(np.zeros_like(start))[0]
    fit = minimize(
        fun,
        np.zeros_like(start),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": steps},
    )
    if (
        (not fit.success and fit.nit != steps)
        or not np.isfinite(fit.fun)
        or fit.fun > initial
    ):
        raise RuntimeError(fit.message)
    w = start + scale * fit.x
    report = dict(
        initial=initial, final=fit.fun, iterations=fit.nit, converged=fit.success
    )
    return w[: len(pair)], w[len(pair) :], report
