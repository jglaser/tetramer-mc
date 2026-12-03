#!/usr/bin/env python3
"""Leak audit of `chemistry-model-universal.json`.

The universal operator is W(g) = sum_s phi_s(g) Alpha_s over 31 per-structure anchors.
This script removes anchors (the structure's own, or its whole protein family), re-solves the
kernel interpolation for the remaining anchors, hydrates the monomer, and scores the native
crystal contacts with the runtime S_cos definition.

Usage: audit_anchor_knockout.py [--write-models OUT_DIR]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "chemistry_gap"))
from geom import REPO, load_shape, pose_pairs, s_cos_raw, shape_path  # noqa: E402
import types  # noqa: E402

sys.modules.setdefault("observe_growth", types.ModuleType("observe_growth"))  # only needed by the trainer's main()
import train_chemistry_model as tcm  # noqa: E402


def knockout(cm, drop):
    G = np.array(cm["universal_g_anchors"])
    Alpha = np.array(cm["universal_alpha"])
    sg = cm["universal_sigma_g"]
    K = np.exp(-0.5 * ((G[:, None] - G[None]) ** 2).sum(-1) / sg**2)
    W = np.einsum("ij,jkl->ikl", K, Alpha)  # per-anchor operators
    keep = [s for s in range(len(G)) if s not in drop]
    Kk = K[np.ix_(keep, keep)]
    Ak = np.einsum("ij,jkl->ikl", np.linalg.inv(Kk + 1e-10 * np.eye(len(keep))), W[keep])
    out = dict(cm)
    out["universal_g_anchors"] = G[keep].tolist()
    out["universal_alpha"] = np.round(Ak, 5).tolist()
    return out


def native_scores(tag, contacts, cm):
    X, R, _ = load_shape(shape_path(tag))
    h = tcm.hydrate_chemistry_model(cm, str(shape_path(tag)))
    U, V, A = np.array(h["cos_u"]), np.array(h["cos_v"]), np.array(h["cos_activity"])
    tree = cKDTree(X)
    out = []
    for c in contacts:
        if c["n_buried_crystal"] < 100:
            continue
        i, j, psi, _ = pose_pairs(X, R, tree, np.array(c["t_retracted"]), np.array(c["R_rel"]))
        out.append(s_cos_raw(i, j, psi, U, V, A, len(X)))
    n_spec = int(np.sum(np.abs(U[:, 1:]).sum(1) > 1e-6))  # atoms with a non-default embedding
    return np.array(out), n_spec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-models", default=None)
    args = ap.parse_args()
    cm = json.loads((REPO / "examples/polymorphs/chemistry-model-universal.json").read_text())
    lib = json.loads((REPO / "examples/polymorphs/polymorph-contact-library.json").read_text())
    polys = lib["polymorphs"]
    tags = ["tetragonal-1LYZ"] + [p["polymorph"] for p in polys]
    fam = {"tetragonal-1LYZ": "HEWL", **{p["polymorph"]: p["protein_family"] for p in polys}}
    rows = []
    print(f"{'structure':22s} {'split':8s} {'family':17s} {'S_full':>7s} {'S_-self':>8s} {'S_-family':>9s}  specific atoms full/-self/-family")
    for p in polys:
        tag = p["polymorph"]
        s = tags.index(tag)
        fam_idx = {k for k, t in enumerate(tags) if fam[t] == fam[tag]}
        cm_self, cm_fam = knockout(cm, {s}), knockout(cm, fam_idx)
        full, n0 = native_scores(tag, p["contacts"], cm)
        self_, n1 = native_scores(tag, p["contacts"], cm_self)
        famk, n2 = native_scores(tag, p["contacts"], cm_fam)
        rows.append(dict(tag=tag, split=p["split"], family=fam[tag], S_full=float(full.mean()),
                         S_minus_self=float(self_.mean()), S_minus_family=float(famk.mean()),
                         frac_pos_full=float((full > 0).mean()), frac_pos_minus_self=float((self_ > 0).mean()),
                         frac_pos_minus_family=float((famk > 0).mean())))
        print(f"{tag:22s} {p['split']:8s} {fam[tag]:17s} {full.mean():7.2f} {self_.mean():8.2f} {famk.mean():9.2f}  {n0}/{n1}/{n2}")
        if args.write_models:
            od = Path(args.write_models)
            od.mkdir(parents=True, exist_ok=True)
            (od / f"universal-minus-self-{tag}.json").write_text(json.dumps(cm_self))
    for split in ("train", "held_out"):
        r = [x for x in rows if x["split"] == split]
        print(f"{split}: mean native S  full {np.mean([x['S_full'] for x in r]):.2f}  "
              f"-self {np.mean([x['S_minus_self'] for x in r]):.2f}  -family {np.mean([x['S_minus_family'] for x in r]):.2f}")
    if args.write_models:
        (Path(args.write_models) / "audit.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
