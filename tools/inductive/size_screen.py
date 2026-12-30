"""Matched seed-size series using the held-out stability screen's frozen inputs."""

import argparse
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import product
from pathlib import Path

import gemmi
import numpy as np

from seeded_mc import lattice_fragment, pose
from relax_lattice import neighbors, relax
from stability_analysis import ARMS, TIMES, graph, measure, relative, templates
from stability_screen import simulate

IDS = ("4ZC3", "7BAF", "5T9Z", "9C3Q", "8ZIG", "7RAX")
SIZES = (32, 64, 128, 256)
CONTROLS = ("local", "periodic", "periodic-expanded")


def periodic_cell(source, row, group, scale):
    atoms = json.loads((source / "shape.json").read_text())["atoms"]
    reach = 2 * max(np.linalg.norm(a["center"]) + a["radius"] for a in atoms) + 6
    cell = np.array(row["cell"])
    if scale != 1:
        # Uniform dilation can push interlocking atom pairs closer together.
        center = scale * np.array(row["center"])
        xyz = np.array([a["center"] for a in atoms]) @ np.array(row["rotation"]).T
        radii = np.array([a["radius"] for a in atoms])
        if any(
            gap.min() < 0
            for _, _, gap in neighbors(group, scale * cell, center, xyz, radii)
        ):
            required = {
                min(s, gemmi.Op(s).inverse().triplet()) for s in row["operations"]
            }
            result = relax(
                group,
                scale * cell,
                xyz + center,
                radii + 0.025,
                lambda ops: required.issubset({op.triplet() for op in ops}),
            )
            if result is None:
                raise ValueError(f"could not clear expanded cell {source}")
            _, cell, info = result
            row = dict(
                row,
                center=info["center"],
                rotation=np.array(info["rotation"]) @ row["rotation"],
            )
            scale = 1.0
    inv = np.linalg.inv(cell)
    repeats = np.floor(2 * reach * np.linalg.norm(inv, axis=1)).astype(int) + 1
    matrix = scale * cell @ np.diag(repeats)
    poses = []
    for op in group.operations():
        r = cell @ (np.array(op.rot) / op.DEN) @ inv
        origin = (inv @ r @ row["center"] + np.array(op.tran) / op.DEN) % 1
        for shift in product(*(range(n) for n in repeats)):
            poses.append(pose(scale * cell @ (origin + shift), r @ row["rotation"]))
    return dict(
        poses=poses,
        matrix=matrix.tolist(),
        inverse=np.linalg.inv(matrix).tolist(),
        degree=len(row["operations"]),
    )


def prepare(args):
    panel = json.loads((args.root / "data/relaxed-test-1/panel.json").read_text())
    jobs = []
    for pid in IDS:
        source = args.root / "mc/stability-2" / pid
        row = panel["records"][pid]
        st = gemmi.read_structure(str(args.root / f"condcontacts/cif/{pid}.cif.gz"))
        group = st.find_spacegroup()
        for n in CONTROLS if args.bulk else SIZES:
            periodic = str(n).startswith("periodic")
            seed = (
                periodic_cell(
                    source, row, group, 1.0025 if n == "periodic-expanded" else 1.0
                )
                if periodic
                else lattice_fragment(
                    row,
                    np.array(row["rotation"]),
                    row["operations"],
                    group.xhm(),
                    256 if n == "local" else n,
                )
            )
            if n == 32 and json.loads(json.dumps(seed)) != json.loads(
                (source / "reference.json").read_text()
            ):
                raise ValueError(f"unmatched reference for {pid}")
            label = f"{pid}/{n}"
            folder = args.out / label
            folder.mkdir(parents=True, exist_ok=True)
            for name in ("shape.json", "endpoint.json"):
                (folder / name).write_bytes((source / name).read_bytes())
            if periodic:
                (folder / "cell.json").write_text(json.dumps(seed))
            else:
                (folder / "reference.json").write_text(json.dumps(seed))
                (folder / "seed.json").write_text(
                    json.dumps(
                        dict(placed_free_poses=seed["poses"], initial_surface_gap=1.5)
                    )
                )
            jobs.extend((label, i, arm) for i in range(1, 4) for arm in ARMS)
    return jobs


def run(args, job):
    label, rep, arm = job
    if not Path(label).name.startswith("periodic"):
        return simulate(args, job, bodies=512, local=args.bulk)
    folder = args.out / label
    out = folder / arm / str(rep)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "trajectory.jsonl"
    if path.exists():
        return
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        subprocess.run(
            [
                "nice",
                args.bin / "crystal-probe",
                "periodic",
                folder,
                arm,
                str(rep),
                "100",
            ],
            stdout=stream,
            check=True,
        )
    tmp.rename(path)
    print(label, rep, arm, 0, flush=True)


def analyze(job):
    binary, folder = job
    periodic = folder.name.startswith("periodic")

    def read(p):
        return json.loads(p.read_text())

    library = templates(read(folder.parent / "32/reference.json"))
    paths = [(arm, i, folder / arm / str(i)) for arm in ARMS for i in range(1, 4)]
    if periodic:
        cell = read(folder / "cell.json")
        with (folder / "hard/1/trajectory.jsonl").open() as traj:
            seed = dict(poses=cell["poses"], edges=json.loads(next(traj))["edges"])
    else:
        cell = None
        seed = read(folder / "reference.json")
        contacts = iter(
            subprocess.check_output(
                [
                    "nice",
                    binary,
                    "contacts",
                    folder / "shape.json",
                    *(p / "trajectory.jsonl" for _, _, p in paths),
                ]
            ).splitlines()
        )
    n = len(seed["poses"])
    native = relative(seed["poses"], seed["edges"], cell)
    degree, largest = graph(n, seed["edges"])
    interior = degree == len(library[0])
    if largest != n or (periodic and not interior.all()):
        raise ValueError(f"invalid graph {folder}")
    result = dict(
        n=n,
        initial=len(seed["edges"]),
        interior_count=int(interior.sum()),
        runs={k: [] for k in ARMS},
    )
    starts = {}
    for arm, rep, p in paths:
        frames = []
        if not periodic:
            check = read(p / "final_check.json")
            for key in ("chemistry", "well"):
                np.testing.assert_allclose(
                    check[key + "_cached"],
                    check[key + "_recomputed"],
                    atol=1e-7,
                    rtol=1e-10,
                )
            progress = json.loads((p / "progress.jsonl").read_text().splitlines()[-1])
            if bool(progress["dock_attempts"]) != (folder.name != "local"):
                raise ValueError(f"unexpected move mix {p}")
        with (p / "trajectory.jsonl").open() as traj:
            for t, line in zip(TIMES, traj, strict=True):
                f = json.loads(line)
                c = f if periodic else json.loads(next(contacts))
                if (
                    f["sweep"] != t
                    or c["sweep"] != t
                    or (not t and starts.setdefault(rep, f["poses"]) != f["poses"])
                ):
                    raise ValueError(f"unmatched run {p}")
                frame = measure(f["poses"], c["edges"], seed, native, library, cell)
                if not t and frame["kept"] != len(seed["edges"]):
                    raise ValueError(f"incorrect initial contacts {p}")
                fractions = np.array(frame.pop("degree")) / degree
                frame.update(
                    retention=frame["kept"] / len(seed["edges"]),
                    component=frame["largest"] / n,
                    interior=fractions[interior].mean() if interior.any() else None,
                )
                if periodic:
                    frame.update(
                        accepted=f["accepted"], energy_per_body=f["energy"] / n
                    )
                frames.append(frame)
        result["runs"][arm].append(frames)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("bin", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument(
        "--bulk",
        action="store_true",
        help="Compare periodic local moves to a 256-body fragment with local moves",
    )
    ap.add_argument("--analyze", action="store_true")
    args = ap.parse_args()
    if args.analyze:
        labels = [f"{pid}/{n}" for pid in IDS for n in (*SIZES, *CONTROLS)]
        with ProcessPoolExecutor(args.jobs) as pool:
            rows = pool.map(
                analyze,
                [(args.bin / "crystal-probe", args.out / label) for label in labels],
            )
            result = dict(zip(labels, rows, strict=True))
        (args.out / "results.json").write_text(json.dumps(result, allow_nan=False))
        return
    jobs = prepare(args)
    with ThreadPoolExecutor(args.jobs) as pool:
        failed = [
            j
            for j, status in zip(
                jobs,
                pool.map(lambda j: run(args, j), jobs),
                strict=True,
            )
            if status
        ]
    if failed:
        raise RuntimeError(f"failed: {failed}")


if __name__ == "__main__":
    main()
