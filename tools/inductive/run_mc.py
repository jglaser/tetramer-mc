#!/usr/bin/env python3
"""Run / summarise seedless morph-mc nucleation with an arbitrary chemistry model per structure.

Uses the exact command line of `benchmark_polymorph_nucleation.py` (same sampler settings as
nuc-350..379); only the chemistry-model file differs.

  run_mc.py launch --preset heldout12 --model '/path/model-{tag}.json' --out-root DIR --sweeps 200000
  run_mc.py status --out-root DIR
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "chemistry_gap"))
import benchmark_polymorph_nucleation as bpn  # noqa: E402

BINARY = Path("/vast/xvg/crystal-inductive/target/release/morph-mc")


def targets_for(preset, tags):
    lib = json.loads((bpn.REPO_ROOT / "examples/polymorphs/polymorph-contact-library.json").read_text())
    by_shape = {Path(str(t["shape"])).name: t for t in bpn.BENCHMARK_TARGETS if "universal" in str(t["chemistry_model"])}
    out = []
    for p in lib["polymorphs"]:
        tag = p["polymorph"]
        if tags and tag not in tags:
            continue
        if not tags and preset == "heldout12" and p["split"] != "held_out":
            continue
        if not tags and preset == "train18" and p["split"] != "train":
            continue
        t = dict(by_shape[f"monomer-shape-{tag}.json"])
        t["tag"] = tag
        t["seed_config"] = f"examples/polymorphs/seeded-{tag}.json"
        out.append(t)
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    l = sub.add_parser("launch")
    l.add_argument("--preset", default="heldout12")
    l.add_argument("--tags", default="")
    l.add_argument("--model", required=True, help="chemistry model path; '{tag}' is substituted")
    l.add_argument("--out-root", required=True)
    l.add_argument("--sweeps", type=int, default=200000)
    l.add_argument("--seed", type=int, default=1)
    s = sub.add_parser("status")
    s.add_argument("--out-root", required=True)
    a = ap.parse_args()
    root = Path(a.out_root)
    if a.cmd == "launch":
        root.mkdir(parents=True, exist_ok=True)
        tags = [t for t in a.tags.split(",") if t]
        for t in targets_for(a.preset, tags):
            od = root / t["tag"]
            if od.exists():
                print("exists, skipping", od)
                continue
            od.mkdir()
            t["chemistry_model"] = a.model.format(tag=t["tag"])
            cmd = bpn.build_morph_mc_cmd(BINARY, bpn.REPO_ROOT, t, od, 256, 2800.0, a.sweeps, 50, a.seed)
            subprocess.Popen(["nice", *cmd], stdout=open(od / "run.log", "w"), stderr=subprocess.STDOUT,
                             start_new_session=True)
            print("launched", t["tag"])
        return
    rows = []
    for d in sorted(p for p in root.iterdir() if (p / "config.json").exists()):
        r = bpn.summarize_run(d)
        rows.append(r)
        print(json.dumps({k: v for k, v in r.items() if not isinstance(v, (list, dict)) or k in ("top_clusters",)}, default=str))
    (root / "status.json").write_text(json.dumps(rows, indent=1, default=str))


if __name__ == "__main__":
    main()
