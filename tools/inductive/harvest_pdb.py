#!/usr/bin/env python3
"""Harvest a sequence-non-redundant set of monomeric (Z' = 1) protein crystals from the PDB
and turn each into a leak-free crystal-contact discrimination problem.

For every entry:
  * the single protein chain, heavy atoms, raw deposited coordinates (no lattice-specific
    "repair" of the monomer),
  * every symmetry-mate contact pose (t, R) in the monomer frame,
  * hard decoys: random rigid surface-touching poses away from all native poses.
Native and decoy poses are treated identically: each is slid along the centre-of-mass axis to
the same minimum surface gap, then its atom-pair list (runtime definition) is stored.

  harvest_pdb.py search  --out ids.json [--max-res 1.6] [--identity 30]
  harvest_pdb.py process --ids ids.json --out DIR --jobs 64
"""
import argparse
import gzip
import json
import sys
import time
import traceback
import urllib.request
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from geom import min_gap, pose_inverse, pose_pairs, random_rotations, rot_angle_deg, touching_pose  # noqa: E402

VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "SE": 1.90}
AA = ["ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
      "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"]
N_HEAVY = dict(ALA=5, ARG=11, ASN=8, ASP=8, CYS=6, GLN=9, GLU=9, GLY=4, HIS=10, ILE=8,
               LEU=8, LYS=9, MET=8, PHE=11, PRO=7, SER=6, THR=7, TRP=14, TYR=12, VAL=7)
# Hard-sphere vdW radii overlap at real hydrogen-bond distances (N...O 2.8 A vs 3.07 A), so
# poses are allowed to approach to H-bond distance. psi saturates for g <= 0.7 A, so the score
# does not see the difference between a native and a decoy below that.
TARGET_GAP = -0.4      # decoys are slid in to this minimum gap
NATIVE_MIN_GAP = -0.6  # natives are retracted only if they clash harder than this
COFACTORS = {"SF4", "FES", "F3S", "HEM", "HEC", "FAD", "FMN", "NAD", "NAP", "NDP", "CLA", "BCL"}
UA = {"User-Agent": "crystal-contact-harvest/0.1"}


def rcsb_search(max_res, identity, min_len, max_len):
    def term(attr, op, val):
        return {"type": "terminal", "service": "text", "parameters": {"attribute": attr, "operator": op, "value": val}}

    q = {
        "query": {"type": "group", "logical_operator": "and", "nodes": [
            term("exptl.method", "exact_match", "X-RAY DIFFRACTION"),
            term("rcsb_entry_info.resolution_combined", "less_or_equal", max_res),
            term("rcsb_entry_info.deposited_polymer_entity_instance_count", "equals", 1),
            term("rcsb_entry_info.selected_polymer_entity_types", "exact_match", "Protein (only)"),
            term("entity_poly.rcsb_sample_sequence_length", "range",
                 {"from": min_len, "to": max_len, "include_lower": True, "include_upper": True}),
        ]},
        "return_type": "polymer_entity",
        "request_options": {
            "group_by": {"aggregation_method": "sequence_identity", "similarity_cutoff": identity,
                         "ranking_criteria_type": {"sort_by": "rcsb_entry_info.resolution_combined", "direction": "asc"}},
            "group_by_return_type": "representatives",
            "paginate": {"start": 0, "rows": 10000},
            "sort": [{"sort_by": "rcsb_entry_info.resolution_combined", "direction": "asc"}],
        },
    }
    out, start = [], 0
    while True:
        q["request_options"]["paginate"]["start"] = start
        req = urllib.request.Request("https://search.rcsb.org/rcsbsearch/v2/query", data=json.dumps(q).encode(),
                                     headers={"Content-Type": "application/json", **UA})
        d = json.load(urllib.request.urlopen(req, timeout=120))
        rs = d.get("result_set", [])
        out += [r["identifier"] for r in rs]
        total = d.get("group_count", d.get("total_count", 0))
        start += len(rs)
        if not rs or start >= total:
            break
    return out


def fetch_cif(pid, cif_dir):
    p = cif_dir / f"{pid}.cif.gz"
    if not p.exists() or p.stat().st_size == 0:
        req = urllib.request.Request(f"https://files.rcsb.org/download/{pid}.cif.gz", headers=UA)
        for attempt in range(4):
            try:
                p.write_bytes(urllib.request.urlopen(req, timeout=60).read())
                break
            except Exception:
                time.sleep(2.0 * (attempt + 1))
        else:
            raise RuntimeError("download failed")
    return p


def extract_monomer(st):
    import gemmi

    st.setup_entities()
    model = st[0]
    chains = [ch for ch in model if sum(1 for r in ch if r.name in N_HEAVY or r.name == "MSE") >= 20]
    if len(chains) != 1:
        raise ValueError(f"{len(chains)} protein chains")
    ch = chains[0]
    X, R, names = [], [], []
    n_res, n_expected, n_nonstd = 0, 0, 0
    for res in ch:
        name = "MET" if res.name == "MSE" else res.name
        if name not in N_HEAVY:
            if res.name != "HOH" and res.entity_type == gemmi.EntityType.Polymer:
                n_nonstd += 1
            continue
        seen = set()
        for at in res:
            el = at.element.name.upper()
            if el in ("H", "D") or at.altloc not in ("\x00", " ", "A", "1"):
                continue
            an = at.name.strip()
            if res.name == "MSE" and an == "SE":
                an, el = "SD", "S"
            if an in seen or an == "OXT":
                continue
            seen.add(an)
            X.append([at.pos.x, at.pos.y, at.pos.z])
            R.append(VDW.get(el, 1.70))
            names.append((name, int(res.seqid.num), an))
        n_res += 1
        n_expected += N_HEAVY[name]
    ligs = [r for c in model for r in c if r.name != "HOH" and r.name not in N_HEAVY and r.name != "MSE"]
    lig = max([0] + [sum(1 for a in r if a.element.name not in ("H", "D")) for r in ligs])
    if any(r.name in COFACTORS for r in ligs):
        lig = 999
    return np.array(X), np.array(R), names, dict(n_res=n_res, completeness=len(X) / max(n_expected, 1),
                                                  n_nonstd=n_nonstd, n_lig_atoms=lig, chain=ch.name)


def retract(X, R, tree, t, Rm, target=NATIVE_MIN_GAP):
    """Slide the partner outward along the COM axis until min gap >= target. Returns (t, shift)."""
    com = X.mean(0)
    comB = com @ Rm.T + t
    axis = comB - com
    n = np.linalg.norm(axis)
    if n < 1e-6:
        return None
    axis /= n
    if min_gap(X, R, tree, t, Rm) >= target:
        return t, 0.0
    lo, hi = 0.0, 6.0
    if min_gap(X, R, tree, t + hi * axis, Rm) < target:
        return None
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        if min_gap(X, R, tree, t + mid * axis, Rm) >= target:
            hi = mid
        else:
            lo = mid
    return t + hi * axis, hi


def small_rotation(rng, max_deg):
    ax = rng.normal(size=3)
    ax /= np.linalg.norm(ax)
    th = np.radians(max_deg) * rng.uniform(-1, 1)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def crystal_contacts(st, X, R, tree):
    cell = st.cell
    sg = st.find_spacegroup()
    if sg is None:
        raise ValueError("no space group")
    orth = np.array(cell.orth.mat.tolist())
    frac = np.array(cell.frac.mat.tolist())
    com = X.mean(0)
    max_r = float(np.linalg.norm(X - com, axis=1).max())
    cutoff = 2.0 * max_r + 8.0
    lens = np.array([cell.a, cell.b, cell.c])
    nmax = np.minimum(np.ceil(cutoff / lens).astype(int) + 1, 6)
    out = []
    for op_idx, op in enumerate(sg.operations()):
        rf = np.array(op.rot, dtype=float) / 24.0
        tf = np.array(op.tran, dtype=float) / 24.0
        Rc = orth @ rf @ frac
        for na in range(-nmax[0], nmax[0] + 1):
            for nb in range(-nmax[1], nmax[1] + 1):
                for nc in range(-nmax[2], nmax[2] + 1):
                    if op_idx == 0 and na == 0 and nb == 0 and nc == 0:
                        continue
                    tc = orth @ (tf + np.array([na, nb, nc], dtype=float))
                    d = float(np.linalg.norm(com @ Rc.T + tc - com))
                    if d > cutoff or d < 3.0:
                        continue
                    i, j, psi, g = pose_pairs(X, R, tree, tc, Rc)
                    if len(i) < 10:
                        continue
                    out.append((tc, Rc, int((g < 0).sum())))
    return out, sg.hm, cutoff


def dedupe_inverse(poses):
    keep = []
    for t, Rm, nov in poses:
        ti, Ri = pose_inverse(t, Rm)
        dup = False
        for tk, Rk, _ in keep:
            if (np.linalg.norm(t - tk) < 0.3 and rot_angle_deg(Rm, Rk) < 1.0) or \
               (np.linalg.norm(ti - tk) < 0.3 and rot_angle_deg(Ri, Rk) < 1.0):
                dup = True
                break
        if not dup:
            keep.append((t, Rm, nov))
    return keep


def process_one(args, *, local_cif=None):
    pid, out_dir, n_try, n_hard, n_rand, seed = args
    out = Path(out_dir) / "npz" / f"{pid}.npz"
    if out.exists():
        return pid, "cached"
    try:
        import gemmi
        from scipy.spatial import cKDTree

        cif = local_cif if local_cif is not None else fetch_cif(pid, Path(out_dir) / "cif")
        st = gemmi.read_structure(str(cif))
        X, R, names, info = extract_monomer(st)
        if not (300 <= len(X) <= 2600):
            return pid, f"skip n_atoms={len(X)}"
        if info["completeness"] < 0.97 or info["n_nonstd"] > 2 or info["n_lig_atoms"] > 20:
            return pid, f"skip quality {info}"
        tree = cKDTree(X)
        raw, sg_hm, _ = crystal_contacts(st, X, R, tree)
        raw = dedupe_inverse(raw)
        natives = []
        for t, Rm, nov in raw:
            r = retract(X, R, tree, t, Rm)
            if r is None:
                continue
            t2, shift = r
            i, j, psi, g = pose_pairs(X, R, tree, t2, Rm)
            if len(i) < 10:
                continue
            natives.append(dict(t=t2, R=Rm, t_crystal=t, shift=shift, n_overlap=nov, i=i, j=j, psi=psi, g=g))
        if not any(float(n["psi"].sum()) >= 60.0 for n in natives):
            return pid, "skip no substantial contact"
        nat_poses = [(n["t_crystal"], n["R"]) for n in natives]
        rng = np.random.default_rng(seed)
        rots = random_rotations(rng, n_try)
        dirs = rng.normal(size=(n_try, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        cand = []
        for k in range(n_try):
            res = touching_pose(X, R, tree, rots[k], dirs[k], target_gap=TARGET_GAP, tol=0.02)
            if res is None:
                continue
            t = res[0]
            ti, Ri = pose_inverse(t, rots[k])
            if any((np.linalg.norm(tt - tn) < 6.0 and rot_angle_deg(RR, Rn) < 35.0)
                   for tn, Rn in nat_poses for tt, RR in ((t, rots[k]), (ti, Ri))):
                continue
            i, j, psi, g = pose_pairs(X, R, tree, t, rots[k])
            cand.append(dict(t=t, R=rots[k], i=i, j=j, psi=psi, g=g, w=float(psi.sum())))
        cand.sort(key=lambda c: -c["w"])
        # Burial-maximising rigid-body refinement of the best candidates -> shape-complementary decoys.
        com = X.mean(0)
        for c in cand[: n_hard // 2]:
            for _ in range(25):
                dR = small_rotation(rng, 6.0)
                Rn = dR @ c["R"]
                d = (com @ c["R"].T + c["t"]) - com
                d = d / np.linalg.norm(d) + 0.08 * rng.normal(size=3)
                res = touching_pose(X, R, tree, Rn, d / np.linalg.norm(d), target_gap=TARGET_GAP, tol=0.02)
                if res is None:
                    continue
                i, j, psi, g = pose_pairs(X, R, tree, res[0], Rn)
                w = float(psi.sum())
                if w > c["w"]:
                    ti, Ri = pose_inverse(res[0], Rn)
                    if any((np.linalg.norm(tt - tn) < 6.0 and rot_angle_deg(RR, Rn_) < 35.0)
                           for tn, Rn_ in nat_poses for tt, RR in ((res[0], Rn), (ti, Ri))):
                        continue
                    c.update(t=res[0], R=Rn, i=i, j=j, psi=psi, g=g, w=w)
        cand.sort(key=lambda c: -c["w"])
        hard, rest = cand[:n_hard], cand[n_hard:]
        pick = rng.choice(len(rest), size=min(n_rand, len(rest)), replace=False) if rest else []
        decoys = hard + [rest[k] for k in pick]

        def pack(poses):
            off = np.cumsum([0] + [len(p["i"]) for p in poses]).astype(np.int64)
            cat = lambda k, dt: (np.concatenate([p[k] for p in poses]).astype(dt) if poses else np.zeros(0, dt))
            return dict(t=np.array([p["t"] for p in poses], dtype=np.float32).reshape(-1, 3),
                        R=np.array([p["R"] for p in poses], dtype=np.float32).reshape(-1, 3, 3),
                        off=off, i=cat("i", np.int16), j=cat("j", np.int16), psi=cat("psi", np.float16),
                        g=cat("g", np.float16))

        pn, pd = pack(natives), pack(decoys)
        cond = {}
        try:
            blk = gemmi.cif.read(str(cif)).sole_block()
            for key in ("_exptl_crystal_grow.pH", "_exptl_crystal_grow.pdbx_details", "_exptl_crystal_grow.temp",
                        "_exptl_crystal.density_percent_sol", "_exptl_crystal.density_Matthews"):
                v = blk.find_value(key)
                if v is None:
                    col = blk.find_values(key)
                    v = col[0] if len(col) else None
                cond[key.split(".")[-1]] = gemmi.cif.as_string(v) if v else ""
        except Exception:
            pass
        meta = dict(pdb_id=pid, space_group=sg_hm, resolution=float(st.resolution), n_atoms=len(X), **info,
                    cell=[st.cell.a, st.cell.b, st.cell.c, st.cell.alpha, st.cell.beta, st.cell.gamma],
                    n_native=len(natives), n_decoy=len(decoys), n_hard=len(hard), conditions=cond)
        np.savez_compressed(
            out, X=X.astype(np.float32), R=R.astype(np.float32),
            resname=np.array([n[0] for n in names]), resnum=np.array([n[1] for n in names], dtype=np.int32),
            atomname=np.array([n[2] for n in names]),
            nat_shift=np.array([n["shift"] for n in natives], dtype=np.float32),
            nat_overlap=np.array([n["n_overlap"] for n in natives], dtype=np.int32),
            **{f"nat_{k}": v for k, v in pn.items()}, **{f"dec_{k}": v for k, v in pd.items()},
            meta=json.dumps(meta))
        return pid, "ok"
    except Exception as e:  # noqa: BLE001
        return pid, f"error {type(e).__name__}: {e} | {traceback.format_exc(limit=1).splitlines()[-1]}"


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search")
    s.add_argument("--out", required=True)
    s.add_argument("--max-res", type=float, default=1.6)
    s.add_argument("--identity", type=int, default=30)
    s.add_argument("--min-len", type=int, default=50)
    s.add_argument("--max-len", type=int, default=300)
    dl = sub.add_parser("download")
    dl.add_argument("--ids", required=True)
    dl.add_argument("--out", required=True)
    dl.add_argument("--threads", type=int, default=6)
    p = sub.add_parser("process")
    p.add_argument("--ids", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--jobs", type=int, default=32)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--n-try", type=int, default=5000)
    p.add_argument("--n-hard", type=int, default=160)
    p.add_argument("--n-rand", type=int, default=40)
    a = ap.parse_args()
    if a.cmd == "search":
        ids = rcsb_search(a.max_res, a.identity, a.min_len, a.max_len)
        Path(a.out).write_text(json.dumps(ids))
        print(len(ids), "representative polymer entities; first:", ids[:5])
        return
    ids = [x.split("_")[0] for x in json.loads(Path(a.ids).read_text())]
    ids = list(dict.fromkeys(ids))
    if a.cmd == "download":
        from concurrent.futures import ThreadPoolExecutor

        cd = Path(a.out) / "cif"
        cd.mkdir(parents=True, exist_ok=True)

        def one(pid):
            try:
                fetch_cif(pid, cd)
                return 1
            except Exception:
                return 0

        with ThreadPoolExecutor(a.threads) as ex:
            print(sum(ex.map(one, ids)), "of", len(ids), "downloaded")
        return
    if a.limit:
        ids = ids[: a.limit]
    od = Path(a.out)
    (od / "npz").mkdir(parents=True, exist_ok=True)
    (od / "cif").mkdir(parents=True, exist_ok=True)
    jobs = [(pid, str(od), a.n_try, a.n_hard, a.n_rand, 1000 + k) for k, pid in enumerate(ids)]
    log = open(od / "process.log", "a")
    n_ok = 0
    with Pool(a.jobs, maxtasksperchild=20) as pool:
        for k, (pid, status) in enumerate(pool.imap_unordered(process_one, jobs, chunksize=1)):
            log.write(f"{pid}\t{status}\n")
            log.flush()
            n_ok += status in ("ok", "cached")
            if (k + 1) % 100 == 0:
                print(f"{k + 1}/{len(jobs)} done, {n_ok} ok", flush=True)
    print(f"finished: {n_ok}/{len(jobs)} ok")


if __name__ == "__main__":
    main()
