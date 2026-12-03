#!/usr/bin/env python3
"""Generator-free tests of crystal-contact rules: which surface atoms form crystal contacts?

No decoy poses are involved. Positives are solvent-exposed atoms inside a real crystal contact,
negatives are exposed atoms of the same monomer that touch no neighbour in that lattice.

  where.py build   --npz DIR --assembly assembly.json --out cache.pt
  where.py train   --data cache.pt --model gnn --out RUN          (split by 30% sequence cluster)
  where.py cross   --poly polymorphs.json --npz POLY_DIR --assembly assembly.json --out OUT.json [--model RUN/model.pt ...]

`cross` is the imprint-free test. For a protein with crystal forms A and B it asks, using only
the monomer taken from form A:
    self  : AUROC for atoms in form A's own contacts   (side chains already adapted to them)
    cross : AUROC for atoms in form B's contacts
    new   : same, restricted to atoms that are NOT in form A's contacts
and reports the model-free patch reuse between forms against its chance expectation.
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dataset import N_FEAT, N_TYPES, featurise, split_of  # noqa: E402
from surface_reference import sasa  # noqa: E402
from train import GNN, EnvModel  # noqa: E402

MIN_BURIAL = 40.0
MIN_AREA = 2.0


def contact_atoms(d, n):
    y = np.zeros(n, bool)
    off = d["nat_off"]
    for k in range(len(off) - 1):
        sl = slice(off[k], off[k + 1])
        psi = d["nat_psi"][sl].astype(float)
        if psi.sum() < MIN_BURIAL:
            continue
        m = psi >= 0.5
        y[d["nat_i"][sl][m]] = True
        y[d["nat_j"][sl][m]] = True
    return y


def load_one(path):
    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    X = d["X"].astype(np.float64)
    t, cls, f, nrm = featurise(X, d["resname"], d["atomname"])
    area = d["sasa"].astype(float) if "sasa" in d.files else sasa(X, d["R"].astype(float))
    y = contact_atoms(d, len(X))
    return dict(pdb_id=meta["pdb_id"], n=len(X), X=torch.tensor(X, dtype=torch.float32), types=torch.tensor(t),
                cls=torch.tensor(cls), feat=torch.tensor(f), normals=torch.tensor(nrm),
                area=torch.tensor(area, dtype=torch.float32), y=torch.tensor(y),
                resnum=d["resnum"].astype(np.int64), resname=[str(r) for r in d["resname"]],
                atomname=[str(a) for a in d["atomname"]], sg=meta["space_group"])


class TypeLogit(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Embedding(N_TYPES, 1)
        nn.init.zeros_(self.w.weight)

    def forward(self, s):
        return self.w(s["types"]).squeeze(-1)


class EnvLogit(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = EnvModel()
        self.out = nn.Linear(128, 1)

    def forward(self, s):
        return self.out(self.body.net(torch.cat([self.body.emb(s["types"]), s["feat"]], -1))).squeeze(-1)


class GeomLogit(nn.Module):
    """Geometry only: local environment features without any atom/residue identity."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_FEAT + 1, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, s):
        return self.net(torch.cat([s["feat"], torch.log1p(s["area"])[:, None]], -1)).squeeze(-1)


class GnnLogit(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = GNN()
        self.out = nn.Linear(128, 1)

    def forward(self, s):
        return self.out(self.body.embed(s)).squeeze(-1)


class AreaOnly(nn.Module):
    def forward(self, s):
        return s["area"]


class Protrusion(nn.Module):
    def forward(self, s):
        return s["feat"][:, 6]


MODELS = dict(area=AreaOnly, protrusion=Protrusion, type=TypeLogit, geom=GeomLogit, env=EnvLogit, gnn=GnnLogit)


def auc_np(score, y):
    pos, neg = score[y], score[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.r_[pos, neg], kind="mergesort")
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def to_dev(s, dev):
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in s.items()}


@torch.no_grad()
def evaluate(model, data, dev):
    model.eval()
    out = []
    for s in data:
        sd = to_dev(s, dev)
        z = model(sd).float().cpu().numpy()
        surf = (s["area"] > MIN_AREA).numpy()
        out.append(auc_np(z[surf], s["y"].numpy()[surf]))
    out = np.array(out)
    out = out[np.isfinite(out)]
    return float(out.mean()), float(out.std() / np.sqrt(len(out))), len(out)


def cmd_build(a):
    asm = json.loads(Path(a.assembly).read_text())
    files = [str(f) for f in sorted(Path(a.npz).glob("*.npz")) if asm.get(f.stem, {}).get("monomer")]
    with Pool(a.jobs) as pool:
        data = pool.map(load_one, files, chunksize=4)
    for s in data:
        s["c30"] = asm[s["pdb_id"]]["c30"]
    torch.save(data, a.out)
    frac = np.mean([float(s["y"][s["area"] > MIN_AREA].float().mean()) for s in data])
    print(len(data), "monomer structures; mean fraction of exposed atoms in a crystal contact:", round(frac, 3))


def cmd_train(a):
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device(a.device)
    data = torch.load(a.data, weights_only=False)
    sp = {k: [s for s in data if split_of(f"c30:{s['c30']}") == k] for k in ("train", "val", "test")}
    print({k: len(v) for k, v in sp.items()}, flush=True)
    model = MODELS[a.model]().to(dev)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    params = list(model.parameters())
    hist = []
    if params:
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
        best = (-1.0, None)
        for ep in range(a.epochs):
            model.train()
            tot = 0.0
            order = rng.permutation(len(sp["train"]))
            for b in range(0, len(order), 8):
                opt.zero_grad()
                for k in order[b:b + 8]:
                    s = to_dev(sp["train"][k], dev)
                    if a.noise > 0:
                        s["X"] = s["X"] + a.noise * torch.randn_like(s["X"])
                    surf = s["area"] > MIN_AREA
                    l = F.binary_cross_entropy_with_logits(model(s)[surf], s["y"][surf].float())
                    (l / 8).backward()
                    tot += float(l)
                nn.utils.clip_grad_norm_(params, 5.0)
                opt.step()
            v = evaluate(model, sp["val"], dev)
            hist.append(dict(epoch=ep, loss=tot / len(order), val=v[0]))
            print(f"ep {ep:2d} loss {tot / len(order):.4f} val auroc {v[0]:.4f}", flush=True)
            if v[0] > best[0]:
                best = (v[0], {k: x.detach().cpu().clone() for k, x in model.state_dict().items()})
        model.load_state_dict(best[1])
        torch.save(dict(model=a.model, state=best[1]), out / "model.pt")
    res = {k: evaluate(model, sp[k] if k != "train" else sp[k][:200], dev) for k in ("train", "val", "test")}
    print(json.dumps(res))
    (out / "result.json").write_text(json.dumps(dict(model=a.model, result=res, history=hist, n_train=len(sp["train"]))))


def cmd_cross(a):
    from crossform import atom_map, kabsch

    dev = torch.device(a.device)
    asm = json.loads(Path(a.assembly).read_text())
    poly = json.loads(Path(a.poly).read_text())
    keep = set(a.only_split.split(",")) if a.only_split != "all" else {"train", "val", "test"}
    models = {n: MODELS[n]().to(dev) for n in ("area", "protrusion")}
    for m in a.model:
        ck = torch.load(m, weights_only=False)
        net = MODELS[ck["model"]]()
        net.load_state_dict(ck["state"])
        models[Path(m).parent.name] = net.to(dev).eval()
    rows = []
    for g in poly["groups"]:
        in_split = split_of(f"c30:{g['c30']}") in keep
        ents = [e for e in g["entries"] if (Path(a.npz) / f"{e['id']}.npz").exists() and asm.get(e["id"], {}).get("monomer")]
        if len(ents) < 2:
            continue
        S = {e["id"]: load_one(str(Path(a.npz) / f"{e['id']}.npz")) for e in ents}
        raw = {e["id"]: np.load(Path(a.npz) / f"{e['id']}.npz", allow_pickle=False) for e in ents}
        for A in S:
            sA = S[A]
            scores = {}
            if in_split:
                with torch.no_grad():
                    sd = to_dev(sA, dev)
                    scores = {n: net(sd).float().cpu().numpy() for n, net in models.items()}
            for B in S:
                if A == B:
                    continue
                ia, ib = atom_map(raw[A], raw[B])
                if len(ia) < 0.9 * min(sA["n"], S[B]["n"]):
                    continue
                XA, XB = sA["X"].numpy().astype(float), S[B]["X"].numpy().astype(float)
                ca = np.array([k for k, i in enumerate(ia) if sA["atomname"][i] == "CA"])
                Q, c = kabsch(XA[ia[ca]], XB[ib[ca]])
                rmsd = float(np.sqrt((((XB[ib] @ Q.T + c) - XA[ia]) ** 2).sum(1).mean()))
                if rmsd > a.max_rmsd:
                    continue
                yA = sA["y"].numpy()
                yB = np.zeros(sA["n"], bool)
                yB[ia] = S[B]["y"].numpy()[ib]
                common = np.zeros(sA["n"], bool)
                common[ia] = True
                surf = (sA["area"].numpy() > MIN_AREA) & common
                pa, pb = yA[surf].mean(), yB[surf].mean()
                both = (yA & yB)[surf].mean()
                # chance overlap if A- and B-contacts were independent *given* local geometry
                # (strata: protrusion quintile x exposed-area tertile)
                pr, ar = sA["feat"][:, 6].numpy()[surf], sA["area"].numpy()[surf]
                qs = np.searchsorted(np.quantile(pr, [0.2, 0.4, 0.6, 0.8]), pr) * 3 + \
                    np.searchsorted(np.quantile(ar, [1 / 3, 2 / 3]), ar)
                exp_geo = sum((qs == q).sum() * yA[surf][qs == q].mean() * yB[surf][qs == q].mean()
                              for q in np.unique(qs)) / surf.sum()
                row = dict(A=A, B=B, cluster=g["cluster"], rmsd=rmsd, in_split=in_split, fA=float(pa), fB=float(pb),
                           overlap=float(both), expected=float(pa * pb), expected_given_geometry=float(exp_geo),
                           jaccard=float(both / max((yA | yB)[surf].mean(), 1e-9)),
                           p_B_given_A=float(both / max(pa, 1e-9)))
                for n, z in scores.items():
                    row[f"{n}:self"] = auc_np(z[surf], yA[surf])
                    row[f"{n}:cross"] = auc_np(z[surf], yB[surf])
                    new = surf & ~yA
                    row[f"{n}:new"] = auc_np(z[new], yB[new])
                rows.append(row)
    R = lambda k, sel=None: np.array([r[k] for r in rows if (sel is None or r.get(sel)) and k in r and np.isfinite(r[k])])
    # one value per protein to avoid weighting proteins by their number of form pairs
    def per_cluster(k, need_split=False):
        by = {}
        for r in rows:
            if (need_split and not r["in_split"]) or k not in r or not np.isfinite(r[k]):
                continue
            by.setdefault(r["cluster"], []).append(r[k])
        v = np.array([np.mean(x) for x in by.values()])
        return [float(v.mean()), float(v.std() / np.sqrt(max(len(v), 1))), len(v)] if len(v) else None

    summ = dict(n_pairs=len(rows), n_proteins=len({r["cluster"] for r in rows}),
                frac_surface_in_contact=per_cluster("fA"), overlap_observed=per_cluster("overlap"),
                overlap_expected_if_independent=per_cluster("expected"),
                overlap_expected_given_geometry=per_cluster("expected_given_geometry"),
                p_atom_in_B_contact_given_in_A_contact=per_cluster("p_B_given_A"),
                p_atom_in_B_contact_overall=per_cluster("fB"), jaccard=per_cluster("jaccard"), rmsd=per_cluster("rmsd"))
    for n in models:
        for kind in ("self", "cross", "new"):
            summ[f"{n}:{kind}"] = per_cluster(f"{n}:{kind}", need_split=True)
    print(json.dumps(summ, indent=1))
    Path(a.out).write_text(json.dumps(dict(summary=summ, rows=rows), indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--npz", required=True)
    b.add_argument("--assembly", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--jobs", type=int, default=48)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
    t.add_argument("--model", default="gnn")
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--noise", type=float, default=0.0)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default="cuda:0")
    c = sub.add_parser("cross")
    c.add_argument("--poly", required=True)
    c.add_argument("--npz", required=True)
    c.add_argument("--assembly", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--model", action="append", default=[])
    c.add_argument("--only-split", default="val,test")
    c.add_argument("--max-rmsd", type=float, default=2.0)
    c.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    dict(build=cmd_build, train=cmd_train, cross=cmd_cross)[a.cmd](a)


if __name__ == "__main__":
    main()
