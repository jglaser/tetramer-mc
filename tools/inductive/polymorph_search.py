#!/usr/bin/env python3
"""Find proteins that crystallise as a Z' = 1 monomer in two or more different crystal forms.

Same-sequence (100% identity cluster) entries with different space groups are the control
for lattice imprint: a rule of crystallisation must recognise form B's contacts when shown
the monomer taken from form A.

  polymorph_search.py OUT_JSON [--max-res 1.8] [--max-forms 3]
Writes {"groups": [{"cluster": id, "entries": [{"id", "sg", "res", "cell"}...]}], "ids": [...]}.
"""
import argparse
import json
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

UA = {"User-Agent": "crystal-contact-harvest/0.1", "Content-Type": "application/json"}


def search_all(max_res, min_len, max_len):
    def term(attr, op, val):
        return {"type": "terminal", "service": "text", "parameters": {"attribute": attr, "operator": op, "value": val}}

    q = {"query": {"type": "group", "logical_operator": "and", "nodes": [
        term("exptl.method", "exact_match", "X-RAY DIFFRACTION"),
        term("rcsb_entry_info.resolution_combined", "less_or_equal", max_res),
        term("rcsb_entry_info.deposited_polymer_entity_instance_count", "equals", 1),
        term("rcsb_entry_info.selected_polymer_entity_types", "exact_match", "Protein (only)"),
        term("entity_poly.rcsb_sample_sequence_length", "range",
             {"from": min_len, "to": max_len, "include_lower": True, "include_upper": True})]},
        "return_type": "entry", "request_options": {"return_all_hits": True}}
    req = urllib.request.Request("https://search.rcsb.org/rcsbsearch/v2/query", data=json.dumps(q).encode(), headers=UA)
    d = json.load(urllib.request.urlopen(req, timeout=300))
    return [r["identifier"] for r in d["result_set"]]


GQL = """query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id symmetry{space_group_name_H_M}
 cell{length_a length_b length_c angle_alpha angle_beta angle_gamma} rcsb_entry_info{resolution_combined}
 polymer_entities{rcsb_polymer_entity_group_membership{group_id aggregation_method similarity_cutoff}}}}"""


def annotate(ids):
    out = []
    for k in range(0, len(ids), 400):
        body = json.dumps({"query": GQL, "variables": {"ids": ids[k:k + 400]}}).encode()
        req = urllib.request.Request("https://data.rcsb.org/graphql", data=body, headers=UA)
        d = json.load(urllib.request.urlopen(req, timeout=300))
        for e in d["data"]["entries"] or []:
            try:
                cm = {int(m["similarity_cutoff"]): m["group_id"]
                      for m in e["polymer_entities"][0]["rcsb_polymer_entity_group_membership"]
                      if m["aggregation_method"] == "sequence_identity"}
                c = e["cell"]
                out.append(dict(id=e["rcsb_id"], sg=e["symmetry"]["space_group_name_H_M"],
                                res=e["rcsb_entry_info"]["resolution_combined"][0], c100=cm.get(100), c30=cm.get(30),
                                cell=[c["length_a"], c["length_b"], c["length_c"], c["angle_alpha"], c["angle_beta"], c["angle_gamma"]]))
            except Exception:
                continue
        print(f"annotated {len(out)}/{len(ids)}", file=sys.stderr, flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--max-res", type=float, default=1.8)
    ap.add_argument("--max-forms", type=int, default=3)
    a = ap.parse_args()
    ids = search_all(a.max_res, 50, 300)
    print(len(ids), "Z'=1 entries", file=sys.stderr)
    ann = annotate(ids)
    by = defaultdict(list)
    for e in ann:
        if e["c100"] is not None:
            by[e["c100"]].append(e)
    groups = []
    for cid, es in by.items():
        forms = {}
        for e in sorted(es, key=lambda x: x["res"]):
            forms.setdefault(e["sg"], e)  # best-resolution entry per space group
        if len(forms) >= 2:
            groups.append(dict(cluster=cid, c30=es[0]["c30"], n_entries=len(es),
                               entries=sorted(forms.values(), key=lambda x: x["res"])[: a.max_forms]))
    out_ids = [e["id"] for g in groups for e in g["entries"]]
    Path(a.out).write_text(json.dumps(dict(groups=groups, ids=out_ids, n_searched=len(ids))))
    print(f"{len(groups)} proteins with >= 2 crystal forms, {len(out_ids)} entries")


if __name__ == "__main__":
    main()
