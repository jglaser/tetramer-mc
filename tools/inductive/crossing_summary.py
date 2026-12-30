"""Paired thermal net gains and fixed-condition saturation test."""

import json
import sys
from pathlib import Path

import numpy as np

from field_crossing import LOW, MODELS, NODES, rows, winners
from packing_scaling import interval
from quenched import load


class Args:
    pass


def low_table(out):
    """-int_0^KSTOP <H> dK, trapezoid in log K plus the K<LOW[0] rectangle."""
    if not (out / "low.jsonl").exists():
        return {}
    h, t = {}, np.log(LOW)
    for r in rows(out / "low.jsonl"):
        a = h.setdefault((r["pid"], r["ham"]), np.zeros((2, len(LOW), 2)))
        a[int(r["displaced"]), r["j"]] = r["h"]
    # Halves of each window diagnose drift; report the second half.
    return {
        k: [-np.trapezoid(x[:, 1] * LOW, t) - x[0, 1] * LOW[0] for x in v]
        for k, v in h.items()
    }


def main():
    out = Path(sys.argv[1])
    args = Args()
    args.out = out
    win = winners(args)
    ids = sorted({p for p, _ in win})
    g = {}
    for r in rows(out / "final.jsonl"):
        g.setdefault((r["pid"], r["pack"], r["ham"]), []).append(r["g"])
    g = {k: np.array(v) for k, v in g.items()}
    low = low_table(out)
    comp = load(out / "competitor.json") if (out / "competitor.json").exists() else {}
    table, own, foreign, frozen, loops, lows = {}, [], [], [], [], []
    for p in ids:
        base = g[p, win[p, "B1"], "B1"]
        net = {}
        for i, f in enumerate(MODELS[1:]):
            other = MODELS[2 - i]
            a = g[p, win[p, f], f]
            net[f] = dict(
                mean=float(base.mean() - a.mean()),
                se=float(np.hypot(base.mean(1).std(ddof=1), a.mean(1).std(ddof=1)) / len(a) ** 0.5),
                frozen=float(base.mean() - g[p, win[p, "B1"], f].mean()),
                foreign=float(base.mean() - g[p, win[p, other], f].mean()),
                baseline_cost=float(g[p, win[p, f], "B1"].mean() - base.mean()),
                g=float(a.mean()),
            )
            if low:
                net[f]["low"] = [
                    float(low[p, "B1"][d] - low[p, f][d]) for d in (0, 1)
                ]
        info = load(out / p / "candidates.json")["static"]
        s = [min(r[h] for r in info[m]) for h, m in enumerate(MODELS)]
        table[p] = dict(g_B1=float(base.mean()), net=net, static=[s[0] - s[1], s[0] - s[2]])
        own.append([net[f]["mean"] for f in MODELS[1:]])
        foreign.append([net[f]["foreign"] for f in MODELS[1:]])
        frozen.append([net[f]["frozen"] for f in MODELS[1:]])
        loops += [float((v[:, 0] - v[:, 1]).mean()) for k, v in g.items() if k[0] == p]
        if low:
            lows.append([net[f]["low"] for f in MODELS[1:]])
        if p in comp:
            c = comp[p]
            hard = np.mean(c["hard"])
            fl = {
                h: [float(hard + np.mean([v[d] for v in c["couple"][h]])) for d in ("up", "down")]
                for h in MODELS
            }
            table[p]["fluid"] = fl
            table[p]["K"] = c["K"]
    own = np.array(own)
    result = dict(
        net=interval(own.mean(1)),
        static=interval([np.mean(t["static"]) for t in table.values()]),
        positive=[int((own > 0).sum()), int(own.size)],
        fixed_B1_packing=interval(np.mean(frozen, 1)),
        wrong_field_packing=interval(np.mean(foreign, 1)),
        loop=dict(mean=float(np.mean(loops)), rms=float(np.std(loops)), max=float(np.abs(loops).max())),
        proteins=table,
    )
    if low:
        result["low_correction"] = [interval(np.array(lows)[:, :, d].mean(1)) for d in (0, 1)]
    (out / "crossing.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "proteins"}, indent=1))
    for p, t in table.items():
        print(p, "gB1 %.2f" % t["g_B1"], " ".join(
            "%s net %.2f+-%.2f static %.2f fixed %.2f wrong %.2f low %s |" % (
                f, n["mean"], n["se"], t["static"][i], n["frozen"], n["foreign"], np.round(n.get("low", []), 2))
            for i, (f, n) in enumerate(t["net"].items())),
            "fluid", {k: np.round(v, 2).tolist() for k, v in t.get("fluid", {}).items()}, "lnK %.2f" % np.log(t["K"]) if "K" in t else "")


if __name__ == "__main__":
    main()
