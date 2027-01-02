"""Upper bounds on four-body solvent coupling for ideal P1 crystal squares."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from field_assembly import PACKS, geometry
from quenched import load
from seeded_mc import arrays


def lenses(x, radii, shift):
    """Cover a pair overlap by atomic ball intersections, allowing overcount."""
    y = x + shift
    pairs = cKDTree(x).sparse_distance_matrix(
        cKDTree(y), 2 * radii.max(), output_type="coo_matrix"
    )
    hit = pairs.data < radii[pairs.row] + radii[pairs.col]
    i, j, d = pairs.row[hit], pairs.col[hit], pairs.data[hit]
    a, b = radii[i], radii[j]
    volume = 4 * np.pi / 3 * np.minimum(a, b) ** 3
    cut = d > np.abs(a - b)
    h, s, t = d[cut], (a + b)[cut], (a - b)[cut]
    volume[cut] = np.pi * (s - h) ** 2 * (h**2 + 2 * h * s - 3 * t**2) / (12 * h)
    return [(x[i], a), (y[j], b)], volume


def coupling(cover, shift, lengths):
    balls, volume = cover
    if not volume.size:
        return 0.0, np.zeros(len(lengths) + 1)
    # Each lens is inside BOTH balls. Every ball-pair gap bounds the
    # corresponding lens-pair distance from below, so take the largest.
    gap = np.maximum.reduce(
        [cdist(x, y + shift) - a[:, None] - b for x, a in balls for y, b in balls]
    )
    if gap.min() <= 0:
        raise ValueError("no positive separation certified for this square")
    kernels = [np.exp(-gap / xi) / (8 * np.pi * xi**3) for xi in lengths]
    kernels.append(3 / (4 * np.pi * gap**3))
    return float(gap.min()), np.array([volume @ k @ volume for k in kernels])


def square(x, radii, u, v, lengths):
    if any(lenses(x, radii, d)[1].size for d in (u + v, u - v)):
        raise ValueError("diagonal overlap: pair-lens formula may not apply")
    d1, a = coupling(lenses(x, radii, u), v, lengths)
    d2, b = coupling(lenses(x, radii, v), u, lengths)
    return [d1, d2], a + b


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path, help="field-crossing-1/6IZY")
    args = ap.parse_args()
    atoms = load(args.root / "shape.json")["atoms"]
    x = np.array([a["center"] for a in atoms])
    radii = np.array([a["radius"] for a in atoms]) + 1.4
    lengths = [3, 6, 12]
    for model in PACKS:
        pos, rot = arrays(geometry(args.root, model)[0])
        steps = (pos[[1, 2, 4]] - pos[0]) @ rot[0]
        for i, j in combinations(range(3), 2):
            gaps, bounds = square(x, radii, steps[i], steps[j], lengths)
            print(
                json.dumps(
                    dict(
                        model=model,
                        plane="xyz"[i] + "xyz"[j],
                        gap_lower_A=gaps,
                        W4_over_g_upper_A3=dict(
                            zip([*lengths, "monotone"], bounds.tolist(), strict=True)
                        ),
                    )
                )
            )


if __name__ == "__main__":
    main()
