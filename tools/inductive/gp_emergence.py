"""Extend calibrated universal GP solution starts without lattice information."""

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from stability_screen import simulate


def launch(args, job):
    pid, rep = job
    src = args.source / pid / str(rep) / "universal/solution"
    model = json.loads((src / "endpoint.json").read_text())
    if (
        not model.get("interface_residual")
        or "interface_offset" not in model
        or model.get("interface_field")
        or model.get("endpoint_repeat")
        or json.loads((src / "seed.json").read_text()) != {"initial_surface_gap": 1.5}
    ):
        raise ValueError(f"unexpected GP solution inputs: {src}")
    name = f"{pid}/{rep}"
    folder = args.out / name
    folder.mkdir(parents=True)
    for file in ("endpoint.json", "shape.json", "seed.json"):
        shutil.copy(src / file, folder)
    if simulate(args, (name, rep, "ml"), sweeps=1000):
        raise RuntimeError(job)
    run = folder / "ml" / str(rep)
    pilot = src / "ml" / str(rep) / "trajectory.jsonl"
    with (run / "trajectory.jsonl").open("rb") as stream:
        if stream.read(pilot.stat().st_size) != pilot.read_bytes():
            raise ValueError(f"100-sweep prefix changed: {job}")
    check = json.loads((run / "final_check.json").read_text())
    np.testing.assert_allclose(
        check["chemistry_cached"], check["chemistry_recomputed"], atol=1e-7, rtol=1e-10
    )
    if not 0 <= check["memory_sum_relative_error"] < 1e-7:
        raise ValueError(f"memory drift: {job}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("bin", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=12)
    args = ap.parse_args()
    ids = json.loads((args.source / "settings.json").read_text())["ids"]
    jobs = [(p, r) for p in ids for r in (1, 2, 3)]
    jobs.sort(
        key=lambda j: (
            -(args.source / j[0] / str(j[1]) / "universal/shape.json").stat().st_size
        )
    )
    args.out.mkdir()
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(lambda j: launch(args, j), jobs))
    (args.out / "jobs.json").write_text(json.dumps(jobs))


if __name__ == "__main__":
    main()
