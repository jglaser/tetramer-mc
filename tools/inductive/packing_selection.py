"""Select P1 packings under frozen GP realizations, then release without bias."""

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from aeolotopic import artificial
from gp_order import frames, network
from importance_b2 import score
from quenched import load
from seeded_mc import pose
from stability_analysis import measure, relative, templates
from stability_screen import simulate

ARMS = {
    "universal_random": ("universal", "random"),
    "universal_selected": ("universal", "universal"),
    "field_random": ("field", "random"),
    "field_other": ("field", "other"),
    "field_selected": ("field", "field"),
}


def fragment(lengths, rotation):
    """Same 32-site cut and same edge multiplicities for every packing."""
    cells = []
    for i, j, k in product(range(-1, 2), range(-1, 2), range(-1, 3)):
        if i and j and k == (-1 if i * j > 0 else 2):
            continue
        cells.append((i, j, k))
    cells.sort(key=lambda h: sum(abs(c) for c in h))
    cells = np.array(cells)
    positions = (cells - cells.mean(0)) * lengths
    edges = sorted(cKDTree(cells).query_pairs(1.01))
    return dict(poses=[pose(x, rotation) for x in positions], edges=edges, sites=[])


def candidate_bank(shape, pid, candidates):
    rng = np.random.default_rng([int(pid, 36), 74])
    bank = []
    for _ in range(candidates):
        lattice = artificial(shape, None, rng)
        q = lattice["poses"][0]["orientation"]
        rot = Rotation.from_quat(q, scalar_first=True).as_matrix()
        bank.append(fragment(lattice["lengths"], rot))
    return bank, rng


def prepare(job):
    args, pid = job
    src, out = args.source / pid, args.out / pid
    out.mkdir()
    shape = load(src / "1/universal/shape.json")
    bank, rng = candidate_bank(shape, pid, args.candidates)
    # One independent translation per axis; no diagonal contacts.
    axes = np.array([templates(ref)[0][:3] for ref in bank])
    # templates are in site order, so identify each axis by its body-frame vector.
    directions = relative(bank[0]["poses"], bank[0]["edges"])[0]
    if not np.allclose(axes[0] @ axes[0].T, np.diag((axes[0] ** 2).sum(1))):
        raise ValueError("expected orthogonal basis")
    multiplicity = (np.abs(directions @ axes[0].T) > 1e-5).sum(0)
    if multiplicity.sum() != len(directions):
        raise ValueError("invalid fragment")
    shifts = axes.reshape(-1, 3)
    rotations = Rotation.identity(len(shifts))

    def energies(folder):
        _, (kind, e) = score(args.bin / "endpoint-virial", folder, shifts, rotations)
        if not np.all(kind == 1):
            raise ValueError("expected contacting translations")
        return e.reshape(-1, 3) @ multiplicity

    records = {}
    for rep in (1, 2, 3):
        current = src / str(rep)
        field = load(current / "field/endpoint.json")
        universal = load(current / "universal/endpoint.json")
        if field.get("endpoint_repeat") or universal.get("endpoint_repeat"):
            raise ValueError("repeat energy enabled")
        np.testing.assert_array_equal(
            field["interface_residual"], universal["interface_residual"]
        )
        other = load(src / str(rep % 3 + 1) / "field/endpoint.json")
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            shutil.copy(current / "field/shape.json", folder)
            # Keep the universal draw, changing only the ranking field. The
            # constant contact offset cancels because all edge counts agree.
            (folder / "endpoint.json").write_text(
                json.dumps(dict(field, interface_field=other["interface_field"]))
            )
            scores = dict(
                universal=energies(current / "universal"),
                field=energies(current / "field"),
                other=energies(folder),
            )
        selected = {k: int(v.argmin()) for k, v in scores.items()}
        selected["random"] = int(rng.integers(len(bank)))
        records[str(rep)] = dict(
            selected=selected, scores={k: v.tolist() for k, v in scores.items()}
        )
        for arm, (model, selector) in ARMS.items():
            folder = out / str(rep) / arm
            folder.mkdir(parents=True)
            for name in ("shape.json", "endpoint.json"):
                shutil.copy(current / model / name, folder)
            ref = bank[selected[selector]]
            (folder / "reference.json").write_text(json.dumps(ref))
            (folder / "seed.json").write_text(
                json.dumps(
                    dict(placed_free_poses=ref["poses"], initial_surface_gap=1.5)
                )
            )
    (out / "ranking.json").write_text(json.dumps(records, allow_nan=False))


def release(job):
    args, pid, rep, arm = job
    name = f"{pid}/{rep}/{arm}"
    folder = args.out / name
    ref = load(folder / "reference.json")
    if simulate(args, (name, rep, "ml"), sweeps=args.sweeps):
        raise RuntimeError(name)
    run = folder / "ml" / str(rep)
    if args.replay:
        pilot = args.replay / name / "ml" / str(rep) / "trajectory.jsonl"
        with (run / "trajectory.jsonl").open("rb") as stream:
            if stream.read(pilot.stat().st_size) != pilot.read_bytes():
                raise ValueError(f"unmatched prefix: {name}")
    check = load(run / "final_check.json")
    np.testing.assert_allclose(
        check["chemistry_cached"], check["chemistry_recomputed"], atol=1e-7, rtol=1e-10
    )
    original = relative(ref["poses"], ref["edges"])
    library = templates(ref)
    obs = []
    for t, poses, edges in frames(
        args.bin / "crystal-probe",
        folder / "shape.json",
        run / "trajectory.jsonl",
        args.sweeps,
    ):
        if t == 0 and sorted(edges) != ref["edges"]:
            raise ValueError(f"unexpected initial graph {name}")
        stats = measure(poses, edges, ref, original, library)
        obs.append(
            dict(
                sweep=t,
                retention=stats["kept"] / len(ref["edges"]),
                largest=stats["largest"],
                repeated=network(poses, edges)["strict"]["largest"],
            )
        )
    rank = load(args.out / pid / "ranking.json")[str(rep)]
    model, selector = ARMS[arm]
    idx = rank["selected"][selector]
    with (run / "progress.jsonl").open() as stream:
        initial = json.loads(stream.readline())["chemistry"]
    return dict(
        pid=pid,
        rep=rep,
        arm=arm,
        index=idx,
        initial=initial,
        pair=rank["scores"][model][idx],
        frames=obs,
    )


def summarize(out):
    rows = load(out / "results.json")
    ids = sorted({r["pid"] for r in rows})
    by_key = {(r["pid"], r["rep"], r["arm"]): r for r in rows}
    summary = {}
    retention = {}
    for arm in ARMS:
        group = [by_key[p, r, arm] for p in ids for r in (1, 2, 3)]
        last = [row["frames"][-1] for row in group]
        retention[arm] = np.array([f["retention"] for f in last]).reshape(len(ids), 3)
        summary[arm] = dict(
            pair_per_body=np.mean([row["pair"] for row in group]) / 32,
            initial_per_body=np.mean([row["initial"] for row in group]) / 32,
            retention=retention[arm].mean(),
            largest=np.mean([f["largest"] for f in last]),
            repeated=np.mean([f["repeated"] for f in last]),
            above_80=sum(f["retention"] >= 0.8 for f in last),
        )
    for arm, ctrl in [
        ("universal_selected", "universal_random"),
        ("field_selected", "field_random"),
        ("field_selected", "field_other"),
    ]:
        delta = (retention[arm] - retention[ctrl]).mean(1)
        boot = np.random.default_rng(123).choice(delta, (10000, len(ids))).mean(1)
        summary[f"{arm}_minus_{ctrl}"] = dict(
            mean=delta.mean(),
            improved=int((delta > 0).sum()),
            ci95=np.quantile(boot, [0.025, 0.975]).tolist() if len(ids) > 1 else None,
        )
    text = json.dumps(summary, indent=2, allow_nan=False)
    (out / "summary.json").write_text(text)
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("bin", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--candidates", type=int, default=64)
    ap.add_argument("--sweeps", type=int, default=100)
    ap.add_argument("--ids", nargs="+")
    ap.add_argument(
        "--replay", type=Path, help="require matching shorter trajectory prefixes"
    )
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()
    if args.analyze_only:
        summarize(args.out)
        return
    if args.candidates < 2 or args.sweeps <= 0 or args.sweeps % 10:
        ap.error("use at least two candidates and a positive multiple of ten sweeps")
    ids = load(args.source / "settings.json")["ids"]
    if args.ids:
        if not set(args.ids) <= set(ids) or len(set(args.ids)) != len(args.ids):
            ap.error("expected distinct panel IDs")
        ids = args.ids
    ids.sort(key=lambda p: -(args.source / p / "1/universal/shape.json").stat().st_size)
    args.out.mkdir()
    with ProcessPoolExecutor(args.jobs) as pool:
        list(pool.map(prepare, [(args, p) for p in ids]))
        jobs = [(args, p, r, a) for p, r, a in product(ids, (1, 2, 3), ARMS)]
        rows = list(pool.map(release, jobs))
    (args.out / "results.json").write_text(json.dumps(rows, allow_nan=False))
    summarize(args.out)


if __name__ == "__main__":
    main()
