"""Matched released fragments on the connected, held-out monomer panel."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import gemmi
import numpy as np

from harvest_pdb import extract_monomer
from importance_b2 import directions, score, well_moment
from scipy.spatial.transform import Rotation
from orientation_mc import DOCK
from paired_rank import recipe
from seeded_mc import lattice_fragment
from thermo_data import assembly_counts, split
from thermo_fit import model

EPSILON = 0.0008125


def properties(args, pid):
    folder = args.out / pid
    path = folder / "properties.json"
    if path.exists():
        return
    row = json.loads(
        subprocess.check_output(
            ["nice", args.bin / "crystal-probe", "fragment", folder]
        )
    )
    atoms = json.loads((folder / "shape.json").read_text())["atoms"]
    radius = 2 * max(np.linalg.norm(a["center"]) + a["radius"] for a in atoms) + 6
    rng = np.random.default_rng(int(pid, 36))
    n = 60000
    t = directions(rng, n) * (radius * np.cbrt(rng.random(n)))[:, None]
    r, (kind, e, w) = score(
        args.bin / "endpoint-virial",
        folder,
        t,
        Rotation.random(n, random_state=rng),
        well_width=6,
    )
    np.testing.assert_allclose(r, radius)
    for arm, energy in [("ml", e), ("well", e - EPSILON * w)]:
        row[arm] = well_moment(kind, energy, np.ones(n))
        row[arm]["halves"] = [
            well_moment(k, x, np.ones(len(k)))["b2"]
            for k, x in zip(np.split(kind, 2), np.split(energy, 2), strict=True)
        ]
    path.write_text(json.dumps(row, allow_nan=False))
    print(pid, flush=True)


def prepare(args):
    _, entries, _, held = split(args.root)
    panel = json.loads((args.root / "data/relaxed-test-1/panel.json").read_text())
    fit = json.loads((args.root / "mc/geometry-B1/fit.json").read_text())
    if (
        not panel["test"]
        or panel["held"] != sorted(held)
        or fit["held"] != sorted(held)
        or held.intersection(fit["train"])
        or fit["types"] != panel["types"]
        or not fit["relaxed"]
    ):
        raise ValueError("mismatched panel or fit")
    records = {}
    for pid, info in panel["records"].items():
        if not info:
            continue
        entry = entries[pid]
        if entry["c30"] not in held:
            raise ValueError("training example in test panel")
        st = gemmi.read_structure(str(args.root / f"condcontacts/cif/{pid}.cif.gz"))
        copies = assembly_counts(st)
        if not copies or any(n != 1 for n in copies):
            continue
        xyz, radii, names, meta = extract_monomer(st)
        xyz = xyz.astype(np.float32).astype(float)
        xyz -= xyz.mean(0)
        shape = dict(
            atoms=[
                dict(center=x.tolist(), radius=float(r))
                for x, r in zip(xyz, radii.astype(np.float32), strict=True)
            ],
            atom_names=names,
        )
        group = st.find_spacegroup()
        seed = lattice_fragment(
            info, np.array(info["rotation"]), info["operations"], group.xhm(), 32
        )
        chem = model(
            fit["types"],
            np.array(fit["mined"]),
            np.array(recipe(entry)),
            np.array(fit["junction"]),
            fit["mayer"],
            fit["mixture"],
        )
        chem["endpoint_mayer_wedge"] = fit["mayer_wedge"]
        folder = args.out / pid
        folder.mkdir()
        for name, obj in [
            ("shape", shape),
            ("endpoint", chem),
            ("reference", seed),
            ("seed", dict(placed_free_poses=seed["poses"], initial_surface_gap=1.5)),
        ]:
            (folder / f"{name}.json").write_text(json.dumps(obj))
        records[pid] = dict(
            cluster=entry["c30"],
            atoms=len(xyz),
            residues=meta["n_res"],
            cell_per_body=np.linalg.det(info["cell"]) / len(group.operations()),
        )
    if set(records) != set(
        json.loads((args.root / "mc/geometry-eval-1.json").read_text())["records"]
    ):
        raise ValueError("holdout changed")
    (args.out / "panel.json").write_text(json.dumps(records, indent=2))
    return records


def simulate(args, job, *, bodies=256, local=False, sweeps=100):
    pid, replica, arm = job
    folder = args.out / pid
    out = folder / arm / str(replica)
    if (out / "final_check.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        "nice",
        args.bin / "morph-mc",
        "run",
        "--shape",
        folder / "shape.json",
        "--seed-config",
        folder / "seed.json",
        "--seed-count",
        "0",
        "--free-bodies",
        str(bodies),
        "--concentration-um",
        "2800",
        "--no-solvation",
        "--sweeps",
        str(sweeps),
        "--sample-every",
        "10",
        "--seed",
        str(replica),
        "--out",
        out,
        *(["--no-reinsertion", "--memory-refresh-per-sweep", "0"] if local else DOCK),
    ]
    if arm != "hard":
        cmd += ["--chemistry-model", folder / "endpoint.json"]
    if arm == "well":
        cmd += ["--epsilon", str(EPSILON), "--width", "6"]
    with (out / "run.log").open("w") as log:
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    print(pid, replica, arm, result.returncode, flush=True)
    return result.returncode


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("bin", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--ids", nargs="+")
    ap.add_argument("--properties", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    panel = args.out / "panel.json"
    records = json.loads(panel.read_text()) if panel.exists() else prepare(args)
    ids = args.ids or sorted(records, key=lambda pid: -records[pid]["atoms"])
    if args.properties:
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(lambda pid: properties(args, pid), ids))
        return
    jobs = [
        (pid, r, arm)
        for pid in ids
        for r in range(1, 4)
        for arm in ("hard", "ml", "well")
    ]
    with ThreadPoolExecutor(args.jobs) as pool:
        failures = [
            job
            for job, status in zip(
                jobs, pool.map(lambda j: simulate(args, j), jobs), strict=True
            )
            if status
        ]
    if failures:
        raise RuntimeError(f"failed: {failures}")


if __name__ == "__main__":
    main()
