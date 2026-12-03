"""Featurise harvested crystals (see harvest_pdb.py) into per-structure tensors.

All per-atom inputs are SE(3)-invariant functions of the monomer alone: nothing here depends
on the crystal lattice, the PDB identifier, or the atom's sequence index.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

AA = ["ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
      "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"]
SIDE = dict(
    ALA="CB", ARG="CB CG CD NE CZ NH1 NH2", ASN="CB CG OD1 ND2", ASP="CB CG OD1 OD2", CYS="CB SG",
    GLN="CB CG CD OE1 NE2", GLU="CB CG CD OE1 OE2", GLY="", HIS="CB CG ND1 CD2 CE1 NE2",
    ILE="CB CG1 CG2 CD1", LEU="CB CG CD1 CD2", LYS="CB CG CD CE NZ", MET="CB CG SD CE",
    PHE="CB CG CD1 CD2 CE1 CE2 CZ", PRO="CB CG CD", SER="CB OG", THR="CB OG1 CG2",
    TRP="CB CG CD1 CD2 NE1 CE2 CE3 CZ2 CZ3 CH2", TYR="CB CG CD1 CD2 CE1 CE2 CZ OH", VAL="CB CG1 CG2",
)
ATOM_TYPES = ["UNK"] + [f"{r}:{a}" for r in AA for a in ["N", "CA", "C", "O"] + SIDE[r].split()]
TYPE_INDEX = {t: k for k, t in enumerate(ATOM_TYPES)}
N_TYPES = len(ATOM_TYPES)  # 168

CATION = {"LYS:NZ", "ARG:NE", "ARG:NH1", "ARG:NH2"}
ANION = {"ASP:OD1", "ASP:OD2", "GLU:OE1", "GLU:OE2"}
AROM_RES = {"PHE", "TYR", "TRP", "HIS"}


def chem_class(res, atom):
    """0 cation, 1 anion, 2 polar N, 3 polar O, 4 aromatic C, 5 aliphatic C, 6 sulfur."""
    key = f"{res}:{atom}"
    if key in CATION:
        return 0
    if key in ANION:
        return 1
    if atom[0] == "N":
        return 2
    if atom[0] == "O":
        return 3
    if atom[0] == "S":
        return 6
    if res in AROM_RES and atom not in ("CA", "C", "CB"):
        return 4
    return 5


N_FEAT = 8 + 14 + 2


def featurise(X, resname, atomname):
    n = len(X)
    tree = cKDTree(X)
    types = np.array([TYPE_INDEX.get(f"{r}:{a}", 0) for r, a in zip(resname, atomname)], dtype=np.int64)
    cls = np.array([chem_class(r, a) for r, a in zip(resname, atomname)], dtype=np.int64)
    onehot = np.eye(7)[cls]
    f = np.zeros((n, N_FEAT), dtype=np.float32)
    normals = np.zeros((n, 3), dtype=np.float32)
    com = X.mean(0)
    rg = float(np.sqrt(((X - com) ** 2).sum(1).mean()))
    for k, (rad, scale) in enumerate([(4.5, 20.0), (6.0, 40.0), (8.0, 80.0), (10.0, 150.0), (12.0, 250.0)]):
        nb = tree.query_ball_point(X, rad)
        f[:, k] = np.array([len(b) - 1 for b in nb]) / scale
        if rad in (8.0, 12.0):
            col = 5 if rad == 8.0 else 6
            for i, b in enumerate(nb):
                d = X[b] - X[i]
                nrm = np.linalg.norm(d, axis=1)
                m = nrm > 1e-6
                if m.any():
                    v = -(d[m] / nrm[m, None]).mean(0)
                    f[i, col] = np.linalg.norm(v)  # protrusion: 1 = fully one-sided neighbourhood
                    if rad == 12.0:
                        normals[i] = v / max(np.linalg.norm(v), 1e-6)
        if rad in (6.0, 10.0):
            base = 8 if rad == 6.0 else 15
            for i, b in enumerate(nb):
                f[i, base:base + 7] = onehot[b].sum(0) / (12.0 if rad == 6.0 else 40.0)
    f[:, 7] = np.linalg.norm(X - com, axis=1) / max(rg, 1e-6)
    f[:, 22] = np.log(n) / 7.0
    f[:, 23] = rg / 20.0
    return types, cls, f, normals


def load_structure(path):
    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    X = d["X"].astype(np.float64)
    types, cls, f, normals = featurise(X, d["resname"], d["atomname"])
    n = len(X)

    def poses(prefix):
        off = d[f"{prefix}_off"]
        npose = len(off) - 1
        pid = np.repeat(np.arange(npose), np.diff(off))
        psi = d[f"{prefix}_psi"].astype(np.float32)
        burial = np.bincount(pid, weights=psi, minlength=npose) if npose else np.zeros(0)
        return d[f"{prefix}_i"].astype(np.int64), d[f"{prefix}_j"].astype(np.int64), psi, pid, burial, npose

    ni, nj, npsi, npid, nbur, nn = poses("nat")
    di, dj, dpsi, dpid, dbur, nd = poses("dec")
    hard = np.zeros(nd, dtype=bool)
    hard[: meta["n_hard"]] = True
    return dict(
        pdb_id=meta["pdb_id"], meta=meta, n=n,
        X=torch.tensor(X, dtype=torch.float32), types=torch.tensor(types), cls=torch.tensor(cls),
        feat=torch.tensor(f), normals=torch.tensor(normals),
        resname=[str(r) for r in d["resname"]], atomname=[str(a) for a in d["atomname"]],
        resnum=d["resnum"].astype(np.int64),
        pi=torch.tensor(np.concatenate([ni, di])), pj=torch.tensor(np.concatenate([nj, dj])),
        psi=torch.tensor(np.concatenate([npsi, dpsi])), pose=torch.tensor(np.concatenate([npid, dpid + nn])),
        n_pose=nn + nd, is_native=torch.tensor(np.r_[np.ones(nn, bool), np.zeros(nd, bool)]),
        is_hard=torch.tensor(np.r_[np.zeros(nn, bool), hard]),
        burial=torch.tensor(np.r_[nbur, dbur], dtype=torch.float32),
    )


def split_of(pdb_id, test_ids=()):
    """Deterministic 80/10/10 split by entry. Entries are 30%-identity cluster representatives,
    so this is a split by sequence cluster."""
    if pdb_id in test_ids:
        return "test"
    h = int(hashlib.sha1(pdb_id.encode()).hexdigest(), 16) % 100
    return "train" if h < 80 else ("val" if h < 90 else "test")


def build_cache(npz_dir, out_path, jobs=32):
    from multiprocessing import Pool

    files = sorted(Path(npz_dir).glob("*.npz"))
    with Pool(jobs) as pool:
        data = pool.map(load_structure, [str(f) for f in files], chunksize=8)
    torch.save(data, out_path)
    return data


if __name__ == "__main__":
    import sys

    data = build_cache(sys.argv[1], sys.argv[2])
    print(len(data), "structures cached ->", sys.argv[2])
