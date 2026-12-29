#!/usr/bin/env python3
"""Replace the per-interface offset by an atom-contact reward at matched B2."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from orientation_mc import ROOT
from virial import b2, boltz, sample, virials


def prepare(args, name, control):
    model = control["model"]
    weights = model["endpoint_weights"]
    seed = next(iter(control["runs"]))
    shape = (args.pilot / name / seed / "shape.json").read_bytes()
    folder = args.out / name
    folder.mkdir()

    def bank(label, w):
        path = folder / label
        path.mkdir()
        (path / "shape.json").write_bytes(shape)
        raw = dict(model, endpoint_weights=w, endpoint_offset=0, endpoint_cap=0)
        (path / "raw.json").write_text(json.dumps(raw))
        return path

    # Identical random poses; 1/2 per endpoint counts atom pairs exactly.
    original = bank("original", weights)
    counts = bank("counts", {k: [0.5, 0.5] for k in weights})
    base = sample(args, original, 1100, args.samples, 0)
    sizes = sample(args, counts, 1100, args.samples, 0)
    np.testing.assert_array_equal(base["counts"], sizes["counts"])
    n = sizes["energies"]
    e = base["energies"]
    target = b2(base, model["endpoint_offset"], model["endpoint_cap"])

    def residual(reward):
        return b2(dict(base, energies=e - reward * n), 0, args.cap) - target

    reward = brentq(residual, 0, 10)
    shifted = {k: [x - reward / 2 for x in v] for k, v in weights.items()}
    new = dict(
        model, endpoint_weights=shifted, endpoint_offset=0, endpoint_cap=args.cap
    )
    selected = bank("selective", shifted)
    check = sample(args, selected, 1100, args.samples, 0)
    np.testing.assert_allclose(check["energies"], e - reward * n, atol=1e-10)

    def diagnostics(m, energies):
        attraction = np.maximum(
            boltz(energies, m["endpoint_offset"], m["endpoint_cap"]) - 1, 0
        )
        return dict(
            single_share=attraction[n == 1].sum() / attraction.sum(),
            mean_contacts=np.average(n, weights=attraction),
            ess=attraction.sum() ** 2 / (attraction @ attraction),
        )

    def validate(path, m, i):
        v = sample(args, path, 1200 + i, args.samples // 4, args.triples, True)
        return virials(
            v,
            m["endpoint_offset"],
            m["endpoint_cap"],
            np.array(m["endpoint_wedge"]),
            np.array(m["endpoint_orientation"]),
        )

    blocks = np.array(
        [
            [validate(original, model, i), validate(selected, new, i)]
            for i in range(args.blocks)
        ]
    )
    mean = blocks.mean(0)
    se = blocks.std(0, ddof=1) / np.sqrt(args.blocks)
    print(
        name,
        "reward",
        reward,
        "control/selective B2, B3",
        mean[:, [0, 3]],
        "SE",
        se[:, [0, 3]],
        flush=True,
    )
    return dict(
        model=new,
        runs={"selective": {}},
        reward=reward,
        target=target,
        original=diagnostics(model, e),
        selective=diagnostics(new, check["energies"]),
        blocks=blocks.tolist(),
        mean=mean.tolist(),
        se=se.tolist(),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pilot", type=Path, default=ROOT / "mc/orientation-1")
    ap.add_argument("--bin", type=Path, default=ROOT / "target/release")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=400000)
    ap.add_argument("--triples", type=int, default=25000)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--cap", type=float, default=7.0)
    args = ap.parse_args()
    if args.blocks < 2 or args.samples < 4 or args.triples < 1 or args.cap <= 0:
        ap.error("need >=2 blocks, >=4 samples and positive triples and cap")
    controls = json.loads((args.pilot / "results.json").read_text())
    args.out.mkdir(parents=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = dict(
            zip(controls, pool.map(lambda k: prepare(args, k, controls[k]), controls))
        )
    (args.out / "results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
