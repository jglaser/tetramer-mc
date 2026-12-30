"""Absolute Einstein-molecule and isobaric fluid references for periodic 6IZY."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.stats import t

from phase_screen import MODELS, PRESSURE
from quenched import load

KMAX = 1e5
SHIFT = 0.1
LEVER = 20.0


def quadrature(order, springs=False):
    x, w = leggauss(order)
    x, w = (x + 1) / 2, w / 2
    if not springs:
        return x, w
    span = np.log1p(KMAX / SHIFT)
    k = SHIFT * np.expm1(span * x)
    return k, w * span * (k + SHIFT)


def system(args, model, eps):
    folder = args.out / model / str(eps)
    folder.mkdir(parents=True, exist_ok=True)
    root = args.mc / "replica-entropy-1/6IZY"
    for name, source in [
        ("cell", args.cell or args.mc / "phase-screen-1/6IZY/bulk/0.0/zero/cell.json"),
        ("shape", root / "zero/shape.json"),
    ]:
        path = folder / f"{name}.json"
        if not path.exists():
            path.symlink_to(source.resolve())
    model_data = load(root / model / "endpoint.json")
    model_data["interface_offset"] -= eps
    (folder / "endpoint.json").write_text(json.dumps(model_data))
    return folder


def jobs(args):
    base = system(args, "zero", 0)
    n = len(load(base / "cell.json")["poses"])
    if args.stage == "reference":
        for seed in args.seeds:
            for i, k in enumerate(quadrature(args.order, True)[0]):
                yield (
                    base,
                    f"spring-{seed}-{i}",
                    seed * 1000 + i,
                    dict(springs=[k], burn=args.burn, samples=args.samples),
                )
            for j in range(1, n):
                yield (
                    base,
                    f"insert-{seed}-{j}",
                    seed * 1000 + 100 + j,
                    dict(
                        count=j,
                        pressure=PRESSURE,
                        insertions=32,
                        burn=args.burn,
                        samples=args.samples,
                    ),
                )
    else:
        nodes = quadrature(args.order)[0].tolist()
        for eps, model in product(args.eps, args.models):
            folder = system(args, model, eps)
            for seed, start in product(args.seeds, ("solid", "fluid")):
                schedule = dict(
                    coupling=[0.0, *nodes, 1.0, 1.0, 1.0, *reversed(nodes), 0.0],
                    burn=args.burn,
                    samples=args.samples,
                )
                if start == "fluid":
                    schedule.update(
                        count=n, pressure=PRESSURE, fine_volume=args.fine_volume
                    )
                yield folder, f"{start}-{seed}", seed, schedule


def simulate(args, job):
    folder, name, seed, schedule = job
    path = folder / f"{name}.json"
    path.write_text(json.dumps(schedule))
    cmd = [args.bin / "crystal-probe", "thermo", folder, path, str(seed)]
    with path.with_suffix(".tmp").open("w") as stream:
        subprocess.run(cmd, stdout=stream, check=True)
    path.with_suffix(".tmp").replace(path.with_suffix(".jsonl"))


def einstein(n, volume):
    # Translation of one anchor gives V. The remaining label permutations
    # cancel all but a factor 1/N of the Gibbs factorial on the P1 lattice.
    a = KMAX * LEVER**2
    rot = np.sqrt(np.pi / (2 * a)) * (-np.expm1(-1 / (2 * a))) / np.pi
    return -(
        np.log(volume / n) + 1.5 * (n - 1) * np.log(2 * np.pi / KMAX)
    ) / n - np.log(rot)


def hard_fluid(p, vmin, insert):
    # p integral from vmin to infinity, with the zero-to-one step analytic.
    if np.any(np.asarray(insert) <= 0):
        raise ValueError("no insertion overlap")
    return (p * vmin - np.log(vmin + 1 / p) - np.log(insert).sum()) / (len(insert) + 1)


def read(folder, name, values, n, samples):
    frames = [
        json.loads(line) for line in (folder / f"{name}.jsonl").read_text().splitlines()
    ]
    np.testing.assert_allclose([f["value"] for f in frames], values, rtol=1e-12)
    if any(f["n"] != n or len(f["samples"]) != samples for f in frames):
        raise ValueError(f"wrong molecule or sample count in {name}")
    return frames


def reference(root):
    config = load(root / "settings.json")
    folder = root / "zero/0"
    cell = load(folder / "cell.json")
    n = len(cell["poses"])
    volume = np.linalg.det(cell["matrix"])
    k, w = quadrature(config["order"], True)
    p = config.get("pressure", PRESSURE)
    blocks = []
    for seed in config["seeds"]:
        spring = [
            read(folder, f"spring-{seed}-{i}", [v], n, config["samples"])[0]
            for i, v in enumerate(k)
        ]
        insert = [
            read(folder, f"insert-{seed}-{i}", [0], i, config["samples"])[0]
            for i in range(1, n)
        ]

        def means(frames):
            return np.array([np.mean(np.array(f["samples"])[:, 0]) for f in frames])

        solid = einstein(n, volume) - w @ means(spring) + p * volume / n
        fluid = hard_fluid(p, insert[0]["vmin"], means(insert))
        blocks.append([solid, fluid, solid - fluid])
    return np.array(blocks)


def estimate(x):
    x = np.asarray(x)
    return dict(
        mean=x.mean(), half95=t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    )


def integrate(frames, weights):
    m = len(weights)
    mean = np.array([np.mean(f["samples"], axis=0) for f in frames])
    forward = weights @ mean[1 : m + 1, 0]
    reverse = weights @ mean[-2 : -m - 2 : -1, 0]
    return [
        forward,
        reverse,
        forward - reverse,
        mean[m + 3, 1],
        mean[m + 3, 2],
        sum(f["changes"] for f in frames[m + 1 : m + 4]),
    ]


def analyze(args):
    cfg = load(args.out / "settings.json")
    rc = load(args.reference / "settings.json")
    if cfg["stage"] != "couple" or rc["stage"] != "reference":
        raise ValueError("expected coupling data and hard reference")
    if cfg.get("pressure", PRESSURE) != rc.get("pressure", PRESSURE):
        raise ValueError("incompatible pressure")
    ref_cell = load(args.reference / "zero/0/cell.json")
    ref = reference(args.reference)
    nodes, w = quadrature(cfg["order"])
    path = [0.0, *nodes, 1.0, 1.0, 1.0, *reversed(nodes), 0.0]
    if len(cfg["seeds"]) != len(ref) or len(ref) < 2:
        raise ValueError(
            "need equal numbers of independent coupling and reference blocks"
        )
    summary = dict(
        hard={
            k: estimate(v)
            for k, v in zip(("solid", "fluid", "gap"), ref.T, strict=True)
        },
        grid={},
    )
    for eps in cfg["eps"]:
        baseline = None
        for model in sorted(cfg["models"], key=lambda m: m != "zero"):
            folder = args.out / model / str(eps)
            if load(folder / "cell.json") != ref_cell:
                raise ValueError("incompatible periodic reference")
            n = len(ref_cell["poses"])
            stats = {}
            paths = []
            for start in ("solid", "fluid"):
                data = np.array(
                    [
                        integrate(
                            read(folder, f"{start}-{seed}", path, n, cfg["samples"]), w
                        )
                        for seed in cfg["seeds"]
                    ]
                )
                stats[start] = {
                    k: estimate(v)
                    for k, v in zip(
                        ("up", "down", "loop", "volume", "degree", "volume_moves"),
                        data.T,
                        strict=True,
                    )
                }
                paths.append(data[:, :2])
            gap = ref[:, 2, None] + paths[0] - paths[1]
            stats["gap_loop"] = estimate(gap[:, 0] - gap[:, 1])
            if model == "zero":
                baseline = gap
            for i, direction in enumerate(("up", "down")):
                stats[f"gap_{direction}"] = estimate(gap[:, i])
                if baseline is not None and model != "zero":
                    stats[f"shift_{direction}"] = estimate(gap[:, i] - baseline[:, i])
            summary["grid"][f"{eps}/{model}"] = stats
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("mc", "bin", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("stage", choices=["reference", "couple", "analyze"])
    ap.add_argument("--reference", type=Path)
    ap.add_argument(
        "--cell", type=Path, help="Alternative P1 cell for the same monomer"
    )
    ap.add_argument(
        "--shared-fluid",
        type=Path,
        help="Reuse identical fluid jobs for another P1 packing",
    )
    ap.add_argument("--fine-volume", action="store_true")
    ap.add_argument("--jobs", type=int, default=32)
    ap.add_argument("--order", type=int, default=12)
    ap.add_argument("--burn", type=int, default=50)
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--seeds", type=int, nargs="+", default=[611, 612, 613, 614])
    ap.add_argument("--eps", type=float, nargs="+", default=[-4.0, 0.0, 4.0, 8.0])
    ap.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    args = ap.parse_args()
    if args.stage == "analyze":
        if args.reference is None:
            ap.error("analysis requires --reference")
        analyze(args)
        return
    if (
        min(args.order, args.samples, args.jobs) < 1
        or args.burn < 0
        or len(args.seeds) < 2
        or len(set(args.eps)) != len(args.eps)
        or len(set(args.models)) != len(args.models)
        or len(set(args.seeds)) != len(args.seeds)
    ):
        ap.error("invalid quadrature, sample count or duplicate seeds")
    args.pressure = PRESSURE
    if args.shared_fluid:
        cfg = load(args.shared_fluid / "settings.json")
        for k in (
            "stage",
            "order",
            "burn",
            "samples",
            "seeds",
            "eps",
            "models",
            "fine_volume",
            "pressure",
            "mc",
        ):
            if cfg[k] != (str(args.mc) if k == "mc" else getattr(args, k)):
                ap.error(f"shared fluid has different {k}")
        source = load(args.shared_fluid / "zero/0/cell.json")
        if not args.cell or len(source["poses"]) != len(load(args.cell)["poses"]):
            ap.error("shared fluid requires equal molecule count")
    args.out.mkdir(parents=True)
    (args.out / "settings.json").write_text(json.dumps(vars(args), default=str))
    work = list(jobs(args))
    if args.shared_fluid:
        for folder, name, _, _ in work:
            if name.startswith(("insert-", "fluid-")):
                path = folder / f"{name}.jsonl"
                path.symlink_to(
                    args.shared_fluid.resolve() / path.relative_to(args.out)
                )
        work = [job for job in work if not job[1].startswith(("insert-", "fluid-"))]
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(lambda job: simulate(args, job), work))


if __name__ == "__main__":
    main()
