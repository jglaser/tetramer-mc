#!/usr/bin/env python3
"""Crystal forms and crystallisation conditions across the PDB, grouped by protein.

  pdb_forms.py fetch OUT_DIR [--max-res 3.0]     # RCSB search + metadata for all X-ray entries with one protein entity
  pdb_forms.py table OUT_DIR                      # parse conditions, assign crystal forms -> OUT_DIR/table.json

Protein = 100% sequence-identity cluster. Crystal form = same space group and cell within
tolerance, per protein. Study = primary citation (PubMed id, else DOI, else title, else
deposition group, else the entry itself); entries of one study are not independent.
"""
import argparse
import json
import re
import sys
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

UA = {"User-Agent": "crystal-contact-harvest/0.1", "Content-Type": "application/json"}

GQL = """query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id
 symmetry{space_group_name_H_M Int_Tables_number}
 cell{length_a length_b length_c angle_alpha angle_beta angle_gamma Z_PDB}
 exptl_crystal{density_Matthews density_percent_sol}
 exptl_crystal_grow{pH pdbx_details method temp}
 rcsb_accession_info{deposit_date}
 pdbx_deposit_group{group_id}
 rcsb_primary_citation{pdbx_database_id_PubMed pdbx_database_id_DOI title year}
 rcsb_entry_info{resolution_combined molecular_weight deposited_polymer_entity_instance_count
   deposited_nonpolymer_entity_instance_count nonpolymer_entity_count deposited_modeled_polymer_monomer_count}
 polymer_entities{entity_poly{rcsb_sample_sequence_length} rcsb_polymer_entity{formula_weight}
   rcsb_polymer_entity_group_membership{group_id aggregation_method similarity_cutoff}}}}"""


def search(max_res):
    def term(attr, op, val):
        return {"type": "terminal", "service": "text", "parameters": {"attribute": attr, "operator": op, "value": val}}

    q = {"query": {"type": "group", "logical_operator": "and", "nodes": [
        term("exptl.method", "exact_match", "X-RAY DIFFRACTION"),
        term("rcsb_entry_info.resolution_combined", "less_or_equal", max_res),
        term("rcsb_entry_info.polymer_entity_count_protein", "equals", 1),
        term("rcsb_entry_info.selected_polymer_entity_types", "exact_match", "Protein (only)")]},
        "return_type": "entry", "request_options": {"return_all_hits": True}}
    req = urllib.request.Request("https://search.rcsb.org/rcsbsearch/v2/query", data=json.dumps(q).encode(), headers=UA)
    return [r["identifier"] for r in json.load(urllib.request.urlopen(req, timeout=600))["result_set"]]


def fetch_batch(ids):
    body = json.dumps({"query": GQL, "variables": {"ids": ids}}).encode()
    for attempt in range(4):
        try:
            req = urllib.request.Request("https://data.rcsb.org/graphql", data=body, headers=UA)
            return json.load(urllib.request.urlopen(req, timeout=300))["data"]["entries"] or []
        except Exception as e:  # transient network errors
            err = e
    print("batch failed:", err, file=sys.stderr)
    return []


def fetch(out, max_res):
    out.mkdir(parents=True, exist_ok=True)
    ids = search(max_res)
    print(len(ids), "entries", flush=True)
    batches = [ids[k:k + 200] for k in range(0, len(ids), 200)]
    n = 0
    with ThreadPoolExecutor(6) as ex, open(out / "entries.jsonl", "w") as f:
        for k, res in enumerate(ex.map(fetch_batch, batches)):
            for e in res:
                f.write(json.dumps(e) + "\n")
                n += 1
            if k % 50 == 0:
                print(f"{n}/{len(ids)}", flush=True)
    print("fetched", n)


# ---------------------------------------------------------------- condition parsing

NUM = r"(\d+(?:\.\d+)?)"
SALTS = {
    "ammonium sulfate": r"ammonium\s+sul[fp]h?ate|\(nh4\)2\s*so4|am\.?\s*sul[fp]h?ate|amso4|\bAS\b",
    "sodium chloride": r"sodium\s+chloride|\bnacl\b",
    "lithium sulfate": r"lithium\s+sul[fp]h?ate|li2so4",
    "magnesium sulfate": r"magnesium\s+sul[fp]h?ate|mgso4",
    "phosphate": r"phosphate|\bk2hpo4\b|\bkh2po4\b|\bnah2po4\b|\bna2hpo4\b",
    "citrate": r"citrate",
    "malonate": r"malonate",
    "formate": r"formate",
    "tartrate": r"tartrate",
    "acetate": r"ammonium\s+acetate|sodium\s+acetate|\bnaoac\b",
    "sodium/potassium/ammonium salt": r"ammonium\s+chloride|potassium\s+chloride|\bkcl\b|lithium\s+chloride|\blicl\b|sodium\s+sul[fp]h?ate|nitrate|thiocyanate",
}


def parse_conditions(details):
    """Largest PEG (molecular weight and percent), molar concentration of the main salts, MPD/alcohol."""
    d = dict(peg_mw=None, peg_pct=None, salt_M=0.0, salt=None, mpd_pct=None, parsed=False)
    if not details:
        return d
    t = details.replace(",", " ").replace(";", " ")
    tl = t.lower()
    d["parsed"] = True
    pegs = []
    for m in re.finditer(r"(?:peg|polyethylene\s*glycol|poly\s*ethylene\s*glycol)(?:[\s\-]*(?:mme|monomethyl\s*ether|dme))?[\s\-]*" + NUM + r"\s*(k)?", tl):
        mw = float(m.group(1)) * (1000 if m.group(2) or float(m.group(1)) < 50 else 1)
        before = tl[max(0, m.start() - 28):m.start()]
        after = tl[m.end():m.end() + 16]
        p = re.findall(NUM + r"\s*(?:-\s*" + NUM + r"\s*)?%", before)
        pct = None
        if p:
            lo, hi = p[-1]
            pct = (float(lo) + float(hi)) / 2 if hi else float(lo)
        else:
            q = re.match(r"\s*\(?\s*" + NUM + r"\s*%", after)
            if q:
                pct = float(q.group(1))
        if 100 <= mw <= 40000:
            pegs.append((mw, pct))
    if pegs:
        d["peg_mw"], d["peg_pct"] = max(pegs, key=lambda x: (x[1] or 0, x[0]))
    best = 0.0
    for name, pat in SALTS.items():
        for m in re.finditer(pat, tl):
            before = tl[max(0, m.start() - 24):m.start()]
            after = tl[m.end():m.end() + 14]
            c = None
            q = re.findall(NUM + r"\s*(mm|m)\b", before)
            if q:
                c = float(q[-1][0]) * (1e-3 if q[-1][1] == "mm" else 1)
            else:
                q = re.match(r"\s*\(?\s*" + NUM + r"\s*(mm|m)\b", after)
                if q:
                    c = float(q.group(1)) * (1e-3 if q.group(2) == "mm" else 1)
                else:
                    q = re.findall(NUM + r"\s*%\s*(?:sat|\(sat)", before + after)
                    if q and name == "ammonium sulfate":
                        c = float(q[-1]) / 100 * 4.1
            if c is not None and c <= 6 and c > best:
                best, d["salt"] = c, name
    d["salt_M"] = best
    m = re.search(NUM + r"\s*%\s*(?:\(?v/v\)?\s*)?(?:mpd|2-methyl-2[ ,\-]4-pentanediol|methyl\s*pentanediol|isopropanol|2-propanol|ethanol|tert-butanol|dioxane)", tl)
    if m:
        d["mpd_pct"] = float(m.group(1))
    return d


def precipitant_class(c):
    """Dominant precipitant: polymer (PEG >= 1000 at >= 8%), salt (>= 1 M), small PEG, organic, other."""
    peg = c["peg_mw"] is not None and (c["peg_pct"] or 0) >= 8
    if peg and c["peg_mw"] >= 1000 and c["salt_M"] < 1.0:
        return "polymer"
    if c["salt_M"] >= 1.0 and not (peg and c["peg_mw"] >= 1000):
        return "salt"
    if peg and c["peg_mw"] < 1000 and c["salt_M"] < 1.0:
        return "small PEG"
    if (c["mpd_pct"] or 0) >= 20 and c["salt_M"] < 1.0:
        return "organic"
    return "other"


# ---------------------------------------------------------------- crystal forms

def same_form(a, b, tol_len=0.04, tol_ang=3.0):
    if a["sg"] != b["sg"]:
        return False
    return (all(abs(x - y) <= tol_len * max(x, y) for x, y in zip(a["cell"][:3], b["cell"][:3]))
            and all(abs(x - y) <= tol_ang for x, y in zip(a["cell"][3:], b["cell"][3:])))


def assign_forms(entries):
    """Single-linkage clustering of one protein's entries into crystal forms."""
    parent = list(range(len(entries)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    by_sg = defaultdict(list)
    for i, e in enumerate(entries):
        by_sg[e["sg"]].append(i)
    for idx in by_sg.values():
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                if same_form(entries[idx[a]], entries[idx[b]]):
                    parent[find(idx[a])] = find(idx[b])
    roots = {}
    for i, e in enumerate(entries):
        e["form"] = roots.setdefault(find(i), len(roots))


def table(out):
    import gemmi
    zops = {}
    rows, skipped = [], defaultdict(int)
    for line in open(out / "entries.jsonl"):
        e = json.loads(line)
        try:
            pe = e["polymer_entities"]
            prot = [p for p in pe if p["entity_poly"]]
            cm = {int(m["similarity_cutoff"]): m["group_id"] for m in prot[0]["rcsb_polymer_entity_group_membership"]
                  if m["aggregation_method"] == "sequence_identity"}
            c = e["cell"]
            cell = [c["length_a"], c["length_b"], c["length_c"], c["angle_alpha"], c["angle_beta"], c["angle_gamma"]]
            sg = e["symmetry"]["space_group_name_H_M"]
            if sg not in zops:
                g = gemmi.find_spacegroup_by_name(sg)
                zops[sg] = len(g.operations()) if g else None
            if zops[sg] is None or cm.get(100) is None or min(cell[:3]) < 5:
                skipped["space group or cluster"] += 1
                continue
            info = e["rcsb_entry_info"]
            vol = gemmi.UnitCell(*cell).volume
            n_chain = info["deposited_polymer_entity_instance_count"]
            mw_chain = prot[0]["rcsb_polymer_entity"]["formula_weight"] * 1000.0     # kDa -> Da
            vm = vol / (zops[sg] * n_chain * mw_chain)                              # Matthews coefficient, A^3/Da
            if not 1.3 <= vm <= 6.0:
                skipped["Matthews coefficient out of range"] += 1
                continue
            grow = (e.get("exptl_crystal_grow") or [{}])[0] or {}
            cit = e.get("rcsb_primary_citation") or {}
            dg = (e.get("pdbx_deposit_group") or [{}])[0] or {}
            study = (cit.get("pdbx_database_id_PubMed") and f"pm{cit['pdbx_database_id_PubMed']}") or cit.get("pdbx_database_id_DOI") \
                or (cit.get("title") and cit["title"].lower() not in ("to be published", "") and "t:" + cit["title"].lower()[:80]) \
                or (dg.get("group_id") and "g:" + dg["group_id"]) or "e:" + e["rcsb_id"]
            cond = parse_conditions(grow.get("pdbx_details"))
            rows.append(dict(id=e["rcsb_id"], protein=cm[100], c30=cm.get(30), sg=sg, cell=cell, vm=vm, solvent=1 - 1.23 / vm,
                             n_chain=n_chain, n_res=prot[0]["entity_poly"]["rcsb_sample_sequence_length"],
                             res=(info.get("resolution_combined") or [None])[0], pH=grow.get("pH"), temp=grow.get("temp"),
                             method=grow.get("method"), study=study, year=(e.get("rcsb_accession_info") or {}).get("deposit_date", "")[:4],
                             n_lig=info.get("nonpolymer_entity_count") or 0, cls=precipitant_class(cond) if cond["parsed"] else None, **cond))
        except Exception:
            skipped["malformed"] += 1
    by = defaultdict(list)
    for r in rows:
        by[r["protein"]].append(r)
    for es in by.values():
        assign_forms(es)
    (out / "table.json").write_text(json.dumps(rows))
    print(f"{len(rows)} entries, {len(by)} proteins; skipped {dict(skipped)}")
    print("parsed conditions:", sum(r["parsed"] for r in rows), "classes:",
          {k: sum(r["cls"] == k for r in rows) for k in ("polymer", "salt", "small PEG", "organic", "other")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "table"])
    ap.add_argument("out")
    ap.add_argument("--max-res", type=float, default=3.0)
    a = ap.parse_args()
    if a.cmd == "fetch":
        fetch(Path(a.out), a.max_res)
    else:
        table(Path(a.out))


if __name__ == "__main__":
    main()
