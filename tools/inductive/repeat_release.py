"""Compare released repeat-model fragments to their matched B1 trajectories."""

import argparse
import json
import shutil
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from stability_analysis import matches, measure, relative, templates
from stability_screen import simulate


def final(binary, folder, path, seed):
    check = json.loads((path / "final_check.json").read_text())
    np.testing.assert_allclose(
        check["chemistry_cached"], check["chemistry_recomputed"], atol=1e-7, rtol=1e-10
    )
    traj = path / "trajectory.jsonl"
    frames = traj.read_text().splitlines()
    last = json.loads(frames[-1])
    contacts = subprocess.check_output(
        [binary, "contacts", folder / "shape.json", traj]
    ).splitlines()
    edges = json.loads(contacts[-1])["edges"]
    if last["sweep"] != 100:
        raise ValueError("incomplete trajectory")
    library = templates(seed)
    native = relative(seed["poses"], seed["edges"])
    stats = measure(last["poses"], edges, seed, native, library)
    n = len(seed["poses"])
    cross = [(i, j) for i, j in edges if i < n <= j]
    x, r = relative(last["poses"], cross)
    ok = matches(x[:, None, :], r[:, None, :], *library).any(axis=1)
    stats["attached"] = len({j for i, j in cross})
    hits = Counter(j for (_, j), hit in zip(cross, ok, strict=True) if hit)
    stats["registered"] = len(hits)
    stats["multi_registered"] = sum(count >= 2 for count in hits.values())
    return json.loads(frames[0])["poses"], stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("bin", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--clusters", type=int, default=12)
    ap.add_argument("--replica", type=int, choices=(1, 2, 3), default=1)
    args = ap.parse_args()
    source = args.root / "mc/stability-2"
    fit = json.loads((args.out / "fit.json").read_text())
    groups = {}
    for p, row in json.loads((source / "panel.json").read_text()).items():
        groups.setdefault(row["cluster"], []).append(p)
    rng = np.random.default_rng(123)
    ids = [
        str(rng.choice(groups[g]))
        for g in rng.choice(sorted(groups), args.clusters, replace=False)
    ]

    def run(pid):
        src = source / pid
        folder = args.out / f"replica-{args.replica}" / pid
        folder.mkdir(parents=True)
        for name in ("shape.json", "seed.json"):
            shutil.copy(src / name, folder)
        chem = json.loads((src / "endpoint.json").read_text())
        chem["endpoint_repeat"] = fit["endpoint_repeat"]
        (folder / "endpoint.json").write_text(json.dumps(chem))
        if simulate(settings, (pid, args.replica, "repeat")):
            raise RuntimeError(pid)
        seed = json.loads((src / "reference.json").read_text())
        probe = args.bin / "crystal-probe"
        start, base = final(probe, folder, src / "ml" / str(args.replica), seed)
        other, repeat = final(
            probe, folder, folder / "repeat" / str(args.replica), seed
        )
        if start != other:
            raise ValueError("unmatched starts")
        return dict(initial=len(seed["edges"]), baseline=base, fit=repeat)

    settings = argparse.Namespace(
        bin=args.bin, out=args.out / f"replica-{args.replica}"
    )
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = dict(zip(ids, pool.map(run, ids), strict=True))
    (settings.out / "release.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
