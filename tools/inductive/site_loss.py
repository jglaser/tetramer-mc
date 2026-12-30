"""Frozen vacancy banks for the signed Mayer junction fit."""

import json
import subprocess
from itertools import product

import gemmi
import numpy as np
from scipy.special import expit, logsumexp

import mayer
import interface_mixture as mixture
from seeded_mc import pose
from thermo_data import weighted
from virial import N_BINS


def surface_cut(arms):
    """Keep the two deepest contacts behind a plane, away from near ties."""
    if len(arms) < 3:
        raise ValueError("need at least three neighbors for a surface cut")
    i = np.arange(256)
    z = 1 - (2 * i + 1) / len(i)
    theta = i * np.pi * (3 - np.sqrt(5))
    r = np.sqrt(1 - z * z)
    directions = np.column_stack((r * np.cos(theta), r * np.sin(theta), z))
    projected = np.sort(directions @ np.asarray(arms).T, axis=1)
    lower = np.maximum(0, projected[:, -3])
    gap = projected[:, -2] - lower
    best = np.argmax(gap)
    if gap[best] <= 1e-6:
        raise ValueError("no two-contact growth site")
    return directions[best], lower[best] + gap[best] / 2


def environment(info, group, radius, surface=False, repeat=False):
    cell = np.array(info["cell"])
    inv = np.linalg.inv(cell)
    center = np.array(info["center"])
    # Any possible contact within the 4 A translation ball, plus every
    # contacting arm on those neighbors (junctions centered off-site).
    reach = 2 * radius + 8
    span = reach * np.linalg.norm(inv, axis=1)
    ops = [gemmi.Op(s) for s in info["operations"]]
    sites = {gemmi.Op(): None}
    for op in group.operations():
        rot = cell @ (np.array(op.rot) / op.DEN) @ inv
        mid = inv @ (center - rot @ center) - np.array(op.tran) / op.DEN
        ranges = [
            range(int(np.ceil(x - s)), int(np.floor(x + s)) + 1)
            for x, s in zip(mid, span, strict=True)
        ]
        for shift in product(*ranges):
            if np.linalg.norm(cell @ (shift - mid)) <= reach:
                g = op.translated([op.DEN * x for x in shift])
                sites[g] = None
                for arm in ops:
                    h = g.combine(arm)
                    sites[h] = None
                    if repeat:
                        for last in ops:
                            sites[h.combine(last)] = None

    def transform(g):
        rot = cell @ (np.array(g.rot) / g.DEN) @ inv
        x = rot @ center + cell @ (np.array(g.tran) / g.DEN) - center
        return x, rot

    if surface:
        normal, depth = surface_cut([transform(op)[0] for op in ops])
    poses = []
    for g in sites:
        x, rot = transform(g)
        if surface and g != gemmi.Op() and x @ normal < depth:
            continue
        poses.append(pose(x, rot @ info["rotation"]))
    return poses


def bank(args, folder, pid, info, chem, seed, pair_basis=False):
    if pair_basis and chem.get("interface_field"):
        raise ValueError("type histograms cannot reconstruct atom-indexed fields")
    st = gemmi.read_structure(str(args.root / f"condcontacts/cif/{pid}.cif.gz"))
    shape = json.loads((folder / "shape.json").read_text())
    radius = max(np.linalg.norm(a["center"]) for a in shape["atoms"])
    repeat = chem.get("endpoint_repeat", 0.0)
    poses = environment(info, st.find_spacegroup(), radius, args.surface_sites, repeat)
    (folder / "poses.json").write_text(json.dumps(poses))
    (folder / "endpoint.json").write_text(json.dumps(chem))
    data = json.loads(
        subprocess.check_output(
            [
                args.bin / "crystal-probe",
                "site-bank",
                folder,
                str(args.site_samples),
                str(seed),
                *(["--pair-basis"] if pair_basis else []),
            ]
        )
    )
    degree = 2 if args.surface_sites else len(info["operations"])
    if data["degree"] != degree or not any(r[0] for r in data["rows"]):
        raise ValueError(f"{pid}: incomplete coordination or no registered samples")
    native, logw, wedges, energy = zip(*data["rows"], strict=True)
    ids = np.repeat(np.arange(len(native)), [len(w) for w in wedges])
    x = np.zeros((len(ids), N_BINS + 8))
    for i, (angle, features) in enumerate(w for row in wedges for w in row):
        x[i, angle] = 1
        x[i, N_BINS:] = features
    g = np.r_[chem["endpoint_wedge"], chem["endpoint_orientation"]]
    junction = -np.bincount(ids, np.log1p(x @ g), minlength=len(native))
    if repeat:
        feature = np.array(data["repeats"])
        np.testing.assert_allclose(junction - repeat * feature, energy, atol=1e-8)
        return np.array(native), np.array(logw) - junction, feature
    np.testing.assert_allclose(junction, energy, atol=1e-8)
    site = np.array(native), np.array(logw), ids, x
    if not pair_basis:
        return site
    rows, counts, pair_energy = zip(*data["interfaces"], strict=True)
    basis = mixture.basis(np.asarray(counts))
    original = np.asarray(chem["interface_weights"]).ravel() - 1
    expected = -np.log1p(basis @ original)
    expected += chem.get("interface_offset", 0.0)
    if chem.get("interface_residual"):
        expected -= basis @ np.ravel(chem["interface_residual"])
    np.testing.assert_allclose(expected, pair_energy, atol=1e-10)
    return site, np.asarray(rows), basis, np.asarray(pair_energy)


def reweight(bank, coeff):
    (native, logw, ids, x), rows, basis, energy = bank
    factor = 1 + basis @ coeff
    change = np.bincount(rows, np.log(factor) + energy, minlength=len(logw))
    return (native, logw + change, ids, x), factor


def pose_weights(g, site):
    native, logw, ids, x = site
    factor = 1 + x @ g
    logits = logw + np.bincount(ids, np.log(factor), minlength=len(logw))
    return native, logits, ids, x, factor


def split_gradients(g, site, density, cohesion, specificity):
    native, logits, ids, x, factor = pose_weights(g, site)
    registered = logsumexp(logits[native])
    odds = registered + np.log(density)
    loss = cohesion * np.logaddexp(0, -odds)
    slope = -cohesion * expit(-odds)
    grad = np.zeros_like(logits)
    # With no sampled alternatives only the cohesion term is supported.
    if not native.all():
        alt = logsumexp(logits[~native])
        gap = alt - registered
        loss += specificity * np.logaddexp(0, gap)
        penalty = specificity * expit(gap)
        slope -= penalty
        grad[~native] = penalty * np.exp(logits[~native] - alt)
    grad[native] = slope * np.exp(logits[native] - registered)
    return loss, (grad[ids] / factor) @ x, grad


def split_loss(g, site, density, cohesion, specificity):
    return split_gradients(g, site, density, cohesion, specificity)[:2]


def occupancy(g, site, density):
    native, logits, ids, x, factor = pose_weights(g, site)
    logits += np.log(density)
    z = np.logaddexp(0, logsumexp(logits))
    registered = logsumexp(logits[native])
    p = np.exp(logits - z)
    conditional = np.exp(logits[native] - registered)
    other = logits[~native]
    alt = logsumexp(other)
    stats = dict(
        native=np.exp(registered - z),
        log_native_odds=registered,
        empty=np.exp(-z),
        alternative=p[~native].sum(),
        ess=1 / (conditional @ conditional),
        alternative_hits=int((~native).sum()),
        alternative_ess=float(np.exp(2 * alt - logsumexp(2 * other)))
        if other.size
        else 0.0,
        log_selectivity=float(registered - alt) if other.size else None,
    )
    p[native] -= conditional
    return z - registered, (p[ids] / factor) @ x, stats


def combined(w, examples, weights, sites, density, strength, specificity=None):
    value, grad = mayer.wedge_loss(w, examples, weights)
    g, deriv = mayer.wedge_coefficients(w)
    dg = np.zeros_like(g)
    for mass, site in weighted(sites, weights):
        if specificity is None:
            loss, delta, _ = occupancy(g, site, density)
            loss *= strength
            delta *= strength
        else:
            loss, delta = split_loss(g, site, density, strength, specificity)
        value += mass * loss
        dg += mass * delta
    dg[-8:] += dg[:-8].sum() * deriv
    dg[:-8] *= expit(w[:-8])
    return value, grad + dg
