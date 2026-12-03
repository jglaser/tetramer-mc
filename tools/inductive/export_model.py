#!/usr/bin/env python3
"""Export a trained inductive operator as a morph-mc chemistry model for one monomer.

The per-atom (cos_u, cos_v, cos_activity) are predicted from the monomer alone; every other
Hamiltonian term (flags, anion activities, weights) is taken from the generic part of
`chemistry-model-universal.json`. The per-structure anchor table is removed, so nothing in
the exported file was fitted to this structure's crystal contacts.

  export_model.py --model RUN/model.pt --tags all --out DIR [--scale 1.0]
"""
import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "chemistry_gap"))
sys.modules.setdefault("observe_growth", types.ModuleType("observe_growth"))
import train_chemistry_model as tcm  # noqa: E402
from dataset import featurise  # noqa: E402
from geom import REPO, load_shape, shape_path  # noqa: E402
from train import make_model  # noqa: E402


def predict(model, X, names, dev="cpu"):
    resname = [n[0] for n in names]
    atomname = [n[2] for n in names]
    t, cls, f, nrm = featurise(X, resname, atomname)
    s = dict(n=len(X), X=torch.tensor(X, dtype=torch.float32), types=torch.tensor(t), feat=torch.tensor(f),
             normals=torch.tensor(nrm))
    s = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in s.items()}
    with torch.no_grad():
        U, V, A = model(s)
    return U.cpu().numpy().astype(float), V.cpu().numpy().astype(float), A.cpu().numpy().astype(float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tags", default="all")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies activities (S scales as a^2)")
    a = ap.parse_args()
    ck = torch.load(a.model, weights_only=False)
    model = make_model(ck["model"])
    model.load_state_dict(ck["state"])
    model.eval()
    base = json.loads((REPO / "examples/polymorphs/chemistry-model-universal.json").read_text())
    lib = json.loads((REPO / "examples/polymorphs/polymorph-contact-library.json").read_text())
    tags = [p["polymorph"] for p in lib["polymorphs"]] if a.tags == "all" else a.tags.split(",")
    od = Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    for tag in tags:
        X, R, names = load_shape(shape_path(tag))
        cm = tcm.hydrate_chemistry_model(base, str(shape_path(tag)))  # flags + anion activities (monomer-only)
        U, V, A = predict(model, X, names)
        cm["cos_u"] = np.round(U, 6).tolist()
        cm["cos_v"] = np.round(V, 6).tolist()
        cm["cos_activity"] = np.round(np.clip(A * a.scale, 0.0, None), 6).tolist()
        for k in ("universal_g_anchors", "universal_alpha"):
            cm[k] = []
        (od / f"model-{tag}.json").write_text(json.dumps(cm))
        print("exported", tag, "atoms", len(X), "mean activity", round(float(A.mean()), 3))


if __name__ == "__main__":
    main()
