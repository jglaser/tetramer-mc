#!/usr/bin/env python3
"""Fetch biological-assembly annotations so that only solution monomers are kept.

One chain in the asymmetric unit (Z' = 1) does not imply a monomer: homo-oligomers often sit
on crystallographic axes, and their (large, hydrophobic) biological interfaces would be
mislabelled as crystal contacts.

  annotate_assembly.py IDS_JSON [IDS_JSON ...] --out assembly.json
Writes {pdb_id: {"oligomeric_counts": [...], "monomer": bool, "c30": id, "sg": ...}}.
"monomer" requires every annotated assembly to contain exactly one polymer chain.
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

UA = {"User-Agent": "crystal-contact-harvest/0.1", "Content-Type": "application/json"}
GQL = """query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id symmetry{space_group_name_H_M}
 rcsb_entry_info{resolution_combined}
 polymer_entities{rcsb_polymer_entity_group_membership{group_id aggregation_method similarity_cutoff}}
 assemblies{rcsb_assembly_info{polymer_entity_instance_count} pdbx_struct_assembly{details oligomeric_count}}}}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ids = set()
    for f in a.ids:
        d = json.loads(Path(f).read_text())
        d = d["ids"] if isinstance(d, dict) else d
        ids |= {x.split("_")[0] for x in d}
    ids = sorted(ids)
    out = {}
    for k in range(0, len(ids), 300):
        body = json.dumps({"query": GQL, "variables": {"ids": ids[k:k + 300]}}).encode()
        d = json.load(urllib.request.urlopen(urllib.request.Request("https://data.rcsb.org/graphql", data=body, headers=UA), timeout=300))
        for e in d["data"]["entries"] or []:
            counts = [x["rcsb_assembly_info"]["polymer_entity_instance_count"] for x in (e["assemblies"] or [])
                      if x.get("rcsb_assembly_info")]
            details = [(x.get("pdbx_struct_assembly") or {}).get("details") for x in (e["assemblies"] or [])]
            gm = (e["polymer_entities"] or [{}])[0].get("rcsb_polymer_entity_group_membership") or []
            cm = {int(m["similarity_cutoff"]): m["group_id"] for m in gm if m["aggregation_method"] == "sequence_identity"}
            out[e["rcsb_id"]] = dict(oligomeric_counts=counts, details=details, monomer=bool(counts) and all(c == 1 for c in counts),
                                     c30=cm.get(30), c100=cm.get(100), sg=(e["symmetry"] or {}).get("space_group_name_H_M"))
        print(f"{len(out)}/{len(ids)}", file=sys.stderr, flush=True)
    Path(a.out).write_text(json.dumps(out))
    print(sum(v["monomer"] for v in out.values()), "of", len(out), "entries are annotated solution monomers")


if __name__ == "__main__":
    main()
