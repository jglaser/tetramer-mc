#!/usr/bin/env python3
"""Build monomer training geometry offline from the ranking CIFs, never the test set."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from paired_rank import load_pairs

TARGETS = [("4ZC3", "2CMP"), ("7BAF", "7BAE")]


def split(root):
    pairs = load_pairs(root / "pdbforms/table.json", root / "condcontacts")
    entries = {r["id"]: r for pair in pairs for r in pair}
    groups = np.array([a["c30"] for a, b in pairs])
    _, test = next(GroupKFold(5).split(pairs, groups=groups))
    held = set(groups[test]) | {entries[p]["c30"] for pair in TARGETS for p in pair}
    return pairs, entries, groups, held


def auxiliary_entries(root, entries, held):
    """Additional observed recipes only; never infer competing forms."""
    paths = {}
    for directory in ("data/v1/cif", "data/poly/cif", "condcontacts/cif"):
        for path in (root / directory).glob("*.cif.gz"):
            paths[path.name.removesuffix(".cif.gz")] = path
    test_proteins = {r["protein"] for r in entries.values() if r["c30"] in held}
    table = json.loads((root / "pdbforms/table.json").read_text())
    return {
        r["id"]: (r, paths[r["id"]])
        for r in table
        if r["id"] in paths
        and r["id"] not in entries
        and r["c30"]
        and r["c30"] not in held
        and r["protein"] not in test_proteins
        and r["cls"] in ("polymer", "salt")
        and r["n_chain"] == 1
        and r["res"]
        and r["res"] <= 2.5
    }


def cluster_weights(groups):
    """Unit total mass, divided equally among clusters and then their observations."""
    keys, idx, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return 1.0 / (len(keys) * counts[idx])


def recipe_weights(groups, sizes):
    """Divide a structure's share of its cluster among its available recipes."""
    return np.repeat(cluster_weights(groups) / sizes, sizes)


def weighted(rows, weights):
    if weights is None:
        weights = np.full(len(rows), 1.0 / len(rows)) if len(rows) else []
    return zip(weights, rows, strict=True)


def assembly_counts(st):
    import gemmi

    polymer = {
        sub
        for entity in st.entities
        if entity.entity_type == gemmi.EntityType.Polymer
        for sub in entity.subchains
    }
    return [
        sum(
            len(polymer.intersection(g.subchains)) * len(g.operators)
            for g in a.generators
        )
        for a in st.assemblies
    ]


def prepare(item):
    import gemmi
    from harvest_pdb import process_one

    pid, group, cif, out, prior = item
    counts = assembly_counts(gemmi.read_structure(str(cif)))
    monomer = bool(counts) and all(n == 1 for n in counts)
    if prior is not None and monomer != prior["monomer"]:
        raise ValueError(f"{pid}: local assembly conflicts with assembly.json")
    status = "nonmonomer" if counts else "unknown assembly"
    if monomer:
        # Same quality and lattice-contact gates as the original harvest. No
        # docking decoys are needed: the trainer samples its own virial banks.
        _, status = process_one((pid, out, 0, 0, 0, 0), local_cif=cif)
        if status.startswith("error"):
            raise ValueError(f"{pid}: {status}")
    return pid, dict(
        c30=group, oligomeric_counts=counts, monomer=monomer, status=status
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument(
        "--include-unpaired",
        action="store_true",
        help="add local single-recipe monomers outside the ranking set",
    )
    args = ap.parse_args()
    _, entries, _, held = split(args.root)
    prior = json.loads((args.root / "data/assembly.json").read_text())
    tasks = [
        (
            pid,
            r["c30"],
            args.root / f"condcontacts/cif/{pid}.cif.gz",
            args.out,
            prior.get(pid),
        )
        for pid, r in entries.items()
        if r["c30"] not in held
    ]
    if args.include_unpaired:
        extra = auxiliary_entries(args.root, entries, held)
        tasks.extend(
            (pid, r["c30"], path, args.out, prior.get(pid))
            for pid, (r, path) in extra.items()
        )
    args.out.mkdir(parents=True)
    (args.out / "npz").mkdir()
    with ProcessPoolExecutor(args.jobs) as pool:
        records = dict(pool.map(prepare, tasks))
    (args.out / "assembly.json").write_text(json.dumps(records, indent=2))
    if args.include_unpaired:
        auxiliary = {
            pid: r for pid, (r, _) in extra.items() if records[pid]["status"] == "ok"
        }
        (args.out / "unpaired.json").write_text(json.dumps(auxiliary, indent=2))
        print("Additional single-recipe monomers:", len(auxiliary))
    print(Counter(r["status"].split("=")[0].split(" {")[0] for r in records.values()))
    print(
        "Eligible clusters:",
        len({r["c30"] for r in records.values() if r["status"] == "ok"}),
    )


if __name__ == "__main__":
    main()
