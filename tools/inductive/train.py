#!/usr/bin/env python3
"""Train and evaluate transferable surface-chemistry operators on the leak-free benchmark.

Every model maps a monomer to per-atom (u_i, v_i in S^7, a_i >= 0) and is scored with the
sampler's exact S_cos definition, so a trained model can be exported to `morph-mc` unchanged.

Model ladder (--model):
  burial : u = v = const, a = 1                      (shape complementarity only, no parameters)
  type   : (u, v, a) = table[residue:atom type]       (context-free chemistry)
  env    : MLP(type embedding, local environment)     (exposure, protrusion, nearby chemistry)
  gnn    : message passing over the 5 A atom graph    (learned environment)

Evaluation is on held-out sequence clusters only: per-structure AUROC of native crystal
contacts against decoys, AUROC against the burial-matched hard decoys, and top-1 success.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dataset import N_FEAT, N_TYPES, split_of  # noqa: E402

C0 = 0.25
D_EMB = 8
A_MAX = 2.35
MIN_NATIVE_BURIAL = 40.0


def s_cos(U, V, A, pi, pj, psi, pose, n_pose, n):
    """Batched runtime S_cos (raw) for all poses of one structure."""
    ai, aj = A[pi], A[pj]
    s = 0.5 * ((U[pi] * V[pj]).sum(-1) + (U[pj] * V[pi]).sum(-1))
    wj, wi = psi * aj, psi * ai
    ka, kb = pose * n + pi, pose * n + pj
    z = torch.zeros(n_pose * n, device=U.device, dtype=U.dtype)
    num_a = z.index_add(0, ka, wj * s)
    den_a = z.index_add(0, ka, wj)
    num_b = z.index_add(0, kb, wi * s)
    den_b = z.index_add(0, kb, wi)
    Ar = A.repeat(n_pose)
    tot = Ar * (num_a / (den_a + C0)) + Ar * (num_b / (den_b + C0))
    return 0.5 * tot.view(n_pose, n).sum(1)


class Head(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.u = nn.Linear(d_in, D_EMB)
        self.v = nn.Linear(d_in, D_EMB)
        self.a = nn.Linear(d_in, 1)

    def forward(self, h):
        return F.normalize(self.u(h), dim=-1), F.normalize(self.v(h), dim=-1), A_MAX * torch.sigmoid(self.a(h)).squeeze(-1)


class Burial(nn.Module):
    def forward(self, s):
        n = s["n"]
        e = torch.zeros(n, D_EMB, device=s["X"].device)
        e[:, 0] = 1.0
        return e, e, torch.ones(n, device=s["X"].device)


class TypeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.u = nn.Embedding(N_TYPES, D_EMB)
        self.v = nn.Embedding(N_TYPES, D_EMB)
        self.a = nn.Embedding(N_TYPES, 1)
        nn.init.zeros_(self.a.weight)

    def forward(self, s):
        t = s["types"]
        return F.normalize(self.u(t), dim=-1), F.normalize(self.v(t), dim=-1), A_MAX * torch.sigmoid(self.a(t)).squeeze(-1)


class EnvModel(nn.Module):
    def __init__(self, hidden=128, d_type=32, use_type=True):
        super().__init__()
        self.use_type = use_type
        self.emb = nn.Embedding(N_TYPES, d_type)
        self.net = nn.Sequential(nn.Linear(d_type + N_FEAT, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU())
        self.head = Head(hidden)

    def forward(self, s):
        e = self.emb(s["types"])
        if not self.use_type:
            e = torch.zeros_like(e)
        return self.head(self.net(torch.cat([e, s["feat"]], -1)))


class GNN(nn.Module):
    def __init__(self, hidden=128, d_type=32, layers=4, cutoff=5.0, n_rbf=16):
        super().__init__()
        self.cutoff, self.n_rbf = cutoff, n_rbf
        self.emb = nn.Embedding(N_TYPES, d_type)
        self.inp = nn.Linear(d_type + N_FEAT, hidden)
        self.msg = nn.ModuleList([nn.Sequential(nn.Linear(2 * hidden + n_rbf + 3, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
                                  for _ in range(layers)])
        self.upd = nn.ModuleList([nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
                                  for _ in range(layers)])
        self.norm = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.head = Head(hidden)

    def forward(self, s):
        return self.head(self.embed(s))

    def embed(self, s):
        X, nrm = s["X"], s["normals"]
        d = torch.cdist(X, X)
        src, dst = torch.nonzero((d < self.cutoff) & (d > 1e-3), as_tuple=True)
        dij = d[src, dst]
        mu = torch.linspace(1.0, self.cutoff, self.n_rbf, device=X.device)
        rbf = torch.exp(-((dij[:, None] - mu[None]) ** 2) / 0.18)
        r = (X[dst] - X[src]) / dij[:, None]
        geo = torch.stack([(nrm[src] * r).sum(-1), (nrm[dst] * r).sum(-1), (nrm[src] * nrm[dst]).sum(-1)], -1)
        h = F.silu(self.inp(torch.cat([self.emb(s["types"]), s["feat"]], -1)))
        deg = torch.zeros(len(X), device=X.device).index_add(0, src, torch.ones_like(dij)).clamp(min=1.0)[:, None]
        for msg, upd, norm in zip(self.msg, self.upd, self.norm):
            m = msg(torch.cat([h[src], h[dst], rbf, geo], -1))
            agg = torch.zeros_like(h).index_add(0, src, m) / deg
            h = norm(h + upd(torch.cat([h, agg], -1)))
        return h


class UnaryGNN(GNN):
    """Diagnostic: per-atom contact propensity w_i only, no pairing term (not exportable)."""
    unary = True

    def __init__(self, **kw):
        super().__init__(**kw)
        self.w = nn.Linear(self.head.u.in_features, 1)

    def forward(self, s):
        return self.w(self.embed(s)).squeeze(-1)


def s_unary(w, pi, pj, psi, pose, n_pose, n):
    """S = sum over contacting atoms of w_i * den_i / (den_i + C0), den_i = summed pair weight."""
    z = torch.zeros(n_pose * n, device=w.device, dtype=w.dtype)
    den_a = z.index_add(0, pose * n + pi, psi)
    den_b = z.index_add(0, pose * n + pj, psi)
    wr = w.repeat(n_pose)
    return 0.5 * (wr * den_a / (den_a + C0) + wr * den_b / (den_b + C0)).view(n_pose, n).sum(1)


def split_key(pdb_id, clusters):
    c = clusters.get(pdb_id)
    return f"c30:{c['c30']}" if c and c.get("c30") is not None else pdb_id


def make_model(name):
    return dict(burial=Burial, type=TypeModel, env=EnvModel, gnn=GNN, unary=UnaryGNN,
                envnotype=lambda: EnvModel(use_type=False))[name]()


def to_dev(s, dev):
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in s.items()}


def scores(model, s):
    if getattr(model, "unary", False):
        return s_unary(model(s), s["pi"], s["pj"], s["psi"], s["pose"], s["n_pose"], s["n"])
    U, V, A = model(s)
    return s_cos(U, V, A, s["pi"], s["pj"], s["psi"], s["pose"], s["n_pose"], s["n"])


def auroc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(((pos[:, None] > neg[None]).float() + 0.5 * (pos[:, None] == neg[None]).float()).mean())


def loss_fn(S, s, margin=1.0):
    nat = s["is_native"] & (s["burial"] >= MIN_NATIVE_BURIAL)
    dec = ~s["is_native"]
    if nat.sum() == 0 or dec.sum() == 0:
        return None
    sn, sd = S[nat], S[dec]
    rank = F.softplus(margin - (sn[:, None] - sd[None])).mean()
    cal = F.softplus(1.5 - sn).mean() + F.softplus(sd + 0.25).mean()
    return rank + 0.3 * cal


@torch.no_grad()
def evaluate(model, data, dev):
    model.eval()
    rows = []
    for s in data:
        s = to_dev(s, dev)
        S = scores(model, s)
        nat = s["is_native"] & (s["burial"] >= MIN_NATIVE_BURIAL)
        dec = ~s["is_native"]
        if nat.sum() == 0:
            continue
        # burial-matched: decoys burying at least as much as the smallest scored native
        matched = dec & (s["burial"] >= s["burial"][nat].min())
        cand = nat | dec
        top = torch.argmax(torch.where(cand, S, torch.full_like(S, -1e9)))
        rows.append(dict(pdb_id=s["pdb_id"], auc=auroc(S[nat], S[dec]), auc_hard=auroc(S[nat], S[s["is_hard"]]),
                         auc_matched=auroc(S[nat], S[matched]), top1=float(nat[top]),
                         n_nat=int(nat.sum()), chance_top1=float(nat.sum() / cand.sum())))
    agg = {k: float(np.nanmean([r[k] for r in rows])) for k in ("auc", "auc_hard", "auc_matched", "top1", "chance_top1")}
    agg["n"] = len(rows)
    return agg, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="gnn")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--n-train", type=int, default=0, help="subsample training structures (learning curve)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--exclude", default=None, help="json list of PDB ids forced into the test split")
    ap.add_argument("--clusters", default=None, help="json {pdb_id: {c30: id}}; split by 30%-identity cluster")
    ap.add_argument("--noise", type=float, default=0.0, help="coordinate jitter (A) applied to GNN inputs in training")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device(a.device)
    data = torch.load(a.data, weights_only=False)
    forced = set(json.loads(Path(a.exclude).read_text())) if a.exclude else set()
    clus = json.loads(Path(a.clusters).read_text()) if a.clusters else {}
    forced_keys = {split_key(p, clus) for p in forced}
    sp = {k: [s for s in data if split_of(split_key(s["pdb_id"], clus), forced_keys) == k] for k in ("train", "val", "test")}
    if a.n_train:
        sp["train"] = [sp["train"][k] for k in rng.permutation(len(sp["train"]))[: a.n_train]]
    print({k: len(v) for k, v in sp.items()}, flush=True)
    model = make_model(a.model).to(dev)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    params = list(model.parameters())
    hist, best = [], (-1.0, None)
    if params:
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
        steps = a.epochs * math.ceil(len(sp["train"]) / 8)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
        for ep in range(a.epochs):
            model.train()
            t0, tot, cnt = time.time(), 0.0, 0
            order = rng.permutation(len(sp["train"]))
            for b in range(0, len(order), 8):
                opt.zero_grad()
                acc = 0
                for k in order[b:b + 8]:
                    s = to_dev(sp["train"][k], dev)
                    if a.noise > 0:
                        s["X"] = s["X"] + a.noise * torch.randn_like(s["X"])
                    l = loss_fn(scores(model, s), s)
                    if l is not None:
                        (l / 8).backward()
                        tot += float(l)
                        cnt += 1
                        acc += 1
                if acc:
                    nn.utils.clip_grad_norm_(params, 5.0)
                    opt.step()
                sched.step()
            val, _ = evaluate(model, sp["val"], dev)
            hist.append(dict(epoch=ep, loss=tot / max(cnt, 1), **{f"val_{k}": v for k, v in val.items()}))
            print(f"ep {ep:3d} loss {tot / max(cnt, 1):.4f} val auc {val['auc']:.3f} hard {val['auc_hard']:.3f} "
                  f"matched {val['auc_matched']:.3f} top1 {val['top1']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
            if val["auc_matched"] > best[0]:
                best = (val["auc_matched"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        model.load_state_dict(best[1])
        torch.save(dict(model=a.model, state=best[1]), out / "model.pt")
    res = {}
    for k in ("train", "val", "test"):
        subset = sp[k] if k != "train" else sp[k][:300]
        res[k], rows = evaluate(model, subset, dev)
        if k == "test":
            (out / "test_rows.json").write_text(json.dumps(rows))
    print(json.dumps(res, indent=1))
    (out / "result.json").write_text(json.dumps(dict(args=vars(a), n_train=len(sp["train"]), result=res, history=hist), indent=1))


if __name__ == "__main__":
    main()
