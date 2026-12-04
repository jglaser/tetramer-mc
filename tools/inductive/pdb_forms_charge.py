#!/usr/bin/env python3
"""Electrostatic fingerprint: within one protein, does solvent content rise with the net
charge at the crystallisation pH, and is that screened in salt-grown forms?

  pdb_forms_charge.py fetch OUT_DIR      # sequences of proteins with >= 2 forms -> OUT_DIR/sequences.json
  pdb_forms_charge.py analyse OUT_DIR
"""
import json
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

UA = {"User-Agent": "crystal-contact-harvest/0.1", "Content-Type": "application/json"}
GQL = "query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id polymer_entities{entity_poly{pdbx_seq_one_letter_code_can rcsb_entity_polymer_type}}}}"
PKA = dict(D=(3.9, -1), E=(4.3, -1), H=(6.5, 1), K=(10.5, 1), R=(12.5, 1), Y=(10.1, -1), C=(8.3, -1))


def net_charge(seq, pH):
    c = Counter(seq)
    z = 1 / (1 + 10 ** (pH - 8.0)) - 1 / (1 + 10 ** (3.1 - pH))
    for aa, (pka, sign) in PKA.items():
        z += c.get(aa, 0) * (1 / (1 + 10 ** (pH - pka)) if sign > 0 else -1 / (1 + 10 ** (pka - pH)))
    return z


def fetch(out):
    rows = json.loads((out / "table.json").read_text())
    forms = defaultdict(set)
    rep = {}
    for r in rows:
        forms[r["protein"]].add(r["form"])
        rep.setdefault(r["protein"], r["id"])
    ids = [rep[p] for p, f in forms.items() if len(f) >= 2]
    seqs = {}
    for k in range(0, len(ids), 300):
        body = json.dumps({"query": GQL, "variables": {"ids": ids[k:k + 300]}}).encode()
        d = json.load(urllib.request.urlopen(urllib.request.Request("https://data.rcsb.org/graphql", data=body, headers=UA), timeout=300))
        for e in d["data"]["entries"] or []:
            for pe in e["polymer_entities"]:
                if pe["entity_poly"]["rcsb_entity_polymer_type"] == "Protein":
                    seqs[e["rcsb_id"]] = pe["entity_poly"]["pdbx_seq_one_letter_code_can"].replace("\n", "")
        print(f"{len(seqs)}/{len(ids)}", flush=True)
    inv = {v: k for k, v in rep.items()}
    (out / "sequences.json").write_text(json.dumps({str(inv[i]): s for i, s in seqs.items()}))


def analyse(out):
    rng = np.random.default_rng(0)
    rows = json.loads((out / "table.json").read_text())
    seqs = json.loads((out / "sequences.json").read_text())
    F = defaultdict(list)
    for r in rows:
        if r["cls"] and r["pH"] is not None and 3 <= r["pH"] <= 11 and str(r["protein"]) in seqs:
            F[(r["protein"], r["form"])].append(r)
    forms = defaultdict(list)
    for (p, f), es in F.items():
        st = {}
        for e in es:
            st.setdefault(e["study"], e["cls"])
        top, cnt = Counter(st.values()).most_common(1)[0]
        if cnt / len(st) < 0.75:
            continue
        pH = float(np.median([e["pH"] for e in es]))
        z = net_charge(seqs[str(p)], pH)
        n = len(seqs[str(p)])
        forms[p].append(dict(cls=top, solvent=float(np.mean([e["solvent"] for e in es])), z=z, absz=abs(z), dens=abs(z) / (n / 100.0),
                             pH=pH, n_chain=es[0]["n_chain"]))

    def slope(sel, key, label):
        xs, ys = [], []
        for p, fs in forms.items():
            ff = [f for f in fs if sel(f)]
            if len(ff) >= 2:
                x = np.array([f[key] for f in ff]); y = np.array([f["solvent"] for f in ff])
                if np.ptp(x) > 0:
                    xs.append(x - x.mean()); ys.append(y - y.mean())
        if len(xs) < 30:
            return None
        sl = lambda idx: float(sum((xs[i] * ys[i]).sum() for i in idx) / sum((xs[i] ** 2).sum() for i in idx))
        b = np.array([sl(rng.integers(0, len(xs), len(xs))) for _ in range(2000)])
        sd = float(np.sqrt(np.mean(np.concatenate(xs) ** 2)))
        print(f"  {label:44s} slope {sl(range(len(xs))):+.5f} [{np.percentile(b, 2.5):+.5f}, {np.percentile(b, 97.5):+.5f}]  ({len(xs)} proteins; within-protein s.d. of predictor {sd:.2f})")
        return b

    for key, lab in (("dens", "|net charge| per 100 residues"), ("absz", "|net charge| (e)"), ("pH", "pH")):
        print(f"within-protein slope of solvent fraction on {lab}:")
        bp = slope(lambda f: f["cls"] == "polymer", key, "polymer-grown forms (low ionic strength)")
        bs = slope(lambda f: f["cls"] == "salt", key, "salt-grown forms (>= 1 M)")
        slope(lambda f: f["cls"] in ("small PEG", "organic"), key, "small PEG / organic")
        if bp is not None and bs is not None:
            d = bp - bs[rng.permutation(len(bs))]
            print(f"  {'polymer minus salt':44s} {np.mean(d):+.5f} [{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]")


if __name__ == "__main__":
    (fetch if sys.argv[1] == "fetch" else analyse)(Path(sys.argv[2]))
