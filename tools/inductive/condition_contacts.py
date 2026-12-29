#!/usr/bin/env python3
"""How do crystallisation conditions shape crystal contacts? Same protein, polymer-grown
versus salt-grown crystal form (classes from pdb_forms.py), one chain in the asymmetric unit.

  condition_contacts.py select  FORMS_DIR OUT_DIR      # pick entries -> OUT_DIR/selection.json, ids.json
  (download with: harvest_pdb.py download --ids OUT_DIR/ids.json --out OUT_DIR)
  condition_contacts.py compute OUT_DIR [--jobs 32]    # per-entry contact statistics -> OUT_DIR/contacts.json
  condition_contacts.py analyse OUT_DIR                # paired comparison within protein
"""
import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

AA = "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split()
POS = {("LYS", "NZ"), ("ARG", "NE"), ("ARG", "NH1"), ("ARG", "NH2")}
NEG = {("ASP", "OD1"), ("ASP", "OD2"), ("GLU", "OE1"), ("GLU", "OE2")}
PKA = dict(ASP=(3.9, -1), GLU=(4.3, -1), HIS=(6.5, 1), LYS=(10.5, 1), ARG=(12.5, 1), TYR=(10.1, -1), CYS=(8.3, -1))


def net_charge(counts, pH):
    z = 1 / (1 + 10 ** (pH - 8.0)) - 1 / (1 + 10 ** (3.1 - pH))          # termini
    for res, (pka, sign) in PKA.items():
        n = counts.get(res, 0)
        z += n * (1 / (1 + 10 ** (pH - pka)) if sign > 0 else -1 / (1 + 10 ** (pka - pH)))
    return z


def select(forms_dir, out):
    rows = json.loads((Path(forms_dir) / "table.json").read_text())
    F = defaultdict(list)
    for r in rows:
        if r["cls"] and r["n_chain"] == 1 and r["res"] and r["res"] <= 2.5:
            F[(r["protein"], r["form"])].append(r)
    forms = defaultdict(list)
    for (p, f), es in F.items():
        st = {}
        for e in es:
            st.setdefault(e["study"], e["cls"])
        top, cnt = Counter(st.values()).most_common(1)[0]
        if cnt / len(st) >= 0.75 and top in ("polymer", "salt"):
            best = min(es, key=lambda e: (e["n_lig"], e["res"]))
            forms[p].append(dict(protein=p, cls=top, id=best["id"], res=best["res"], pH=best["pH"], solvent=best["solvent"],
                                 sg=best["sg"], salt_M=best["salt_M"], peg_pct=best["peg_pct"]))
    sel = []
    for p, fs in forms.items():
        a = sorted([f for f in fs if f["cls"] == "polymer"], key=lambda f: f["res"])[:2]
        b = sorted([f for f in fs if f["cls"] == "salt"], key=lambda f: f["res"])[:2]
        if a and b:
            sel += a + b
    out.mkdir(parents=True, exist_ok=True)
    (out / "selection.json").write_text(json.dumps(sel))
    (out / "ids.json").write_text(json.dumps(sorted({s["id"] for s in sel})))
    print(len({s["protein"] for s in sel}), "proteins,", len(sel), "entries")


def one(args, pair_counts=None, interfaces=None, joint=None):
    import gemmi
    path, pid = args
    try:
        st = gemmi.read_structure(str(path))
        st.setup_entities()
        st.remove_alternative_conformations()
        st.remove_hydrogens()
        st.remove_ligands_and_waters()
        st.remove_empty_chains()
        model = st[0]
        n_atoms = model.count_atom_sites()
        if n_atoms < 300:
            return None
        res_all = Counter(r.name for ch in model for r in ch if r.name in AA)
        ns = gemmi.NeighborSearch(model, st.cell, 5.0).populate(include_h=False)
        cs = gemmi.ContactSearch(4.0)
        cs.ignore = gemmi.ContactSearch.Ignore.SameAsu
        atoms, residues, images = set(), {}, set()
        pairs = Counter()
        for c in cs.find_contacts(ns):
            im = st.cell.find_nearest_pbc_image(c.partner1.atom.pos, c.partner2.atom.pos, c.image_idx)
            image = (c.image_idx, tuple(im.pbc_shift))
            images.add(image)
            kinds = []
            for cra in (c.partner1, c.partner2):
                key = (cra.chain.name, cra.residue.seqid.num, cra.residue.seqid.icode, cra.atom.name)
                atoms.add((key, cra.atom.element.name))
                residues[key[:3]] = cra.residue.name
                ra = (cra.residue.name, cra.atom.name)
                kinds.append("+" if ra in POS else "-" if ra in NEG else "C" if cra.atom.element.name in ("C", "S") else "P")
            if pair_counts is not None or interfaces is not None or joint is not None:
                types = [kind if kind != "P" else cra.atom.element.name
                         for kind, cra in zip(kinds, (c.partner1, c.partner2))]
                if joint is not None:
                    joint[image].append((c.partner1.atom.serial, c.partner2.atom.serial,
                                         *types, int(c.dist > 3.5)))
                key = (int(c.dist > 3.5), *sorted(types))
                if pair_counts is not None:
                    pair_counts[key] += 1
                if interfaces is not None:
                    interfaces[image][key] += 1
            k = "".join(sorted(kinds))
            pairs[k] += 1
            if k in ("PP", "+P", "-P", "+-") and c.dist <= 3.5:
                pairs["hb"] += 1
        el = Counter(e for _, e in atoms)
        res_con = Counter(v for v in residues.values() if v in AA)
        n_pairs = sum(v for k, v in pairs.items() if k != "hb")
        return dict(id=pid, n_atoms=n_atoms, n_res=sum(res_all.values()), contact_atoms=len(atoms), contact_res=len(residues),
                    neighbours=len(images), carbon=el.get("C", 0) + el.get("S", 0), n_pairs=n_pairs,
                    apolar_pairs=pairs["CC"], salt_bridges=pairs["+-"], like_charge=pairs["++"] + pairs["--"], hbonds=pairs["hb"],
                    res_all=dict(res_all), res_con=dict(res_con))
    except Exception as e:
        return dict(id=pid, error=str(e)[:80])


def compute(out, jobs):
    ids = json.loads((out / "ids.json").read_text())
    todo = [(out / "cif" / f"{i}.cif.gz", i) for i in ids if (out / "cif" / f"{i}.cif.gz").exists()]
    with ProcessPoolExecutor(jobs) as ex:
        res = [r for r in ex.map(one, todo, chunksize=8) if r]
    ok = [r for r in res if "error" not in r]
    (out / "contacts.json").write_text(json.dumps(ok))
    print(f"{len(ok)} of {len(ids)} entries computed; errors {len(res) - len(ok)}")


def analyse(out):
    rng = np.random.default_rng(0)
    sel = json.loads((out / "selection.json").read_text())
    con = {r["id"]: r for r in json.loads((out / "contacts.json").read_text())}
    byp = defaultdict(lambda: defaultdict(list))
    for s in sel:
        if s["id"] in con and con[s["id"]]["contact_atoms"] > 0:
            byp[s["protein"]][s["cls"]].append({**s, **con[s["id"]]})
    pairs = [(v["polymer"], v["salt"]) for v in byp.values() if v.get("polymer") and v.get("salt")]
    print(f"{len(pairs)} proteins with a polymer-grown and a salt-grown one-chain form\n")
    metrics = {
        "solvent fraction": lambda r: r["solvent"],
        "contact atoms per 100 atoms": lambda r: 100 * r["contact_atoms"] / r["n_atoms"],
        "contact residues per 100 residues": lambda r: 100 * r["contact_res"] / r["n_res"],
        "neighbouring molecules": lambda r: r["neighbours"],
        "atom pairs within 4 A per 100 atoms": lambda r: 100 * r["n_pairs"] / r["n_atoms"],
        "carbon/sulfur share of contact atoms": lambda r: r["carbon"] / r["contact_atoms"],
        "apolar-apolar share of contact pairs": lambda r: r["apolar_pairs"] / max(r["n_pairs"], 1),
        "salt bridges per 100 residues": lambda r: 100 * r["salt_bridges"] / r["n_res"],
        "like-charge pairs per 100 residues": lambda r: 100 * r["like_charge"] / r["n_res"],
        "polar pairs within 3.5 A per 100 residues": lambda r: 100 * r["hbonds"] / r["n_res"],
        "pH": lambda r: r["pH"] if r["pH"] is not None and 2 <= r["pH"] <= 12 else np.nan,
        "|net charge| at the crystallisation pH": lambda r: abs(net_charge(r["res_all"], r["pH"])) if r["pH"] is not None and 2 <= r["pH"] <= 12 else np.nan,
    }
    res = {}
    print(f"{'metric':46s} {'polymer':>9s} {'salt':>9s}   difference [95% CI]            proteins (+/-)")
    for name, f in metrics.items():
        a = np.array([np.nanmean([f(r) for r in p]) for p, _ in pairs])
        b = np.array([np.nanmean([f(r) for r in s]) for _, s in pairs])
        ok = ~np.isnan(a) & ~np.isnan(b)
        d = (a - b)[ok]
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        print(f"{name:46s} {a[ok].mean():9.3f} {b[ok].mean():9.3f}   {d.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]   {len(d)} (+{(d > 0).sum()}/-{(d < 0).sum()})")
        res[name] = dict(polymer=float(a[ok].mean()), salt=float(b[ok].mean()), diff=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n=int(len(d)))
    print("\nresidue types in contacts: share among contact residues relative to share in the protein (log2), polymer and salt, and difference")
    enr = {}
    for aa in AA:
        def lo(rs):
            c = sum(r["res_con"].get(aa, 0) for r in rs); ct = sum(sum(r["res_con"].values()) for r in rs)
            n = sum(r["res_all"].get(aa, 0) for r in rs); nt = sum(sum(r["res_all"].values()) for r in rs)
            return (c + 0.5) / (ct + 10), (n + 0.5) / (nt + 10)
        def stat(idx):
            cp, np_ = lo([r for i in idx for r in pairs[i][0]])
            cs_, ns_ = lo([r for i in idx for r in pairs[i][1]])
            return np.log2(cp / np_), np.log2(cs_ / ns_)
        p0, s0 = stat(range(len(pairs)))
        bs = np.array([np.subtract(*stat(rng.integers(0, len(pairs), len(pairs)))) for _ in range(300)])
        enr[aa] = (p0, s0, p0 - s0, np.percentile(bs, 2.5), np.percentile(bs, 97.5))
    for aa, v in sorted(enr.items(), key=lambda kv: kv[1][2]):
        flag = "*" if v[3] > 0 or v[4] < 0 else ""
        print(f"  {aa}  polymer {v[0]:+.2f}  salt {v[1]:+.2f}  difference {v[2]:+.3f} [{v[3]:+.3f}, {v[4]:+.3f}] {flag}")
    res["residues"] = {k: [float(x) for x in v] for k, v in enr.items()}
    (out / "analysis.json").write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "compute", "analyse"])
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--jobs", type=int, default=32)
    a = ap.parse_args()
    if a.cmd == "select":
        select(a.dirs[0], Path(a.dirs[1]))
    elif a.cmd == "compute":
        compute(Path(a.dirs[0]), a.jobs)
    else:
        analyse(Path(a.dirs[0]))


if __name__ == "__main__":
    main()
