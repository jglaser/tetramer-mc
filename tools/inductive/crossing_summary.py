"""Thermal net gain of field-selected crystals, against B1 and the associated fluid."""

import json
import sys
from pathlib import Path

import numpy as np

from field_crossing import LOW, MODELS, rows, solid_g, winners
from packing_scaling import interval
from quenched import load


class Args:
    pass


def low_table(out, win):
    h, t = {}, np.log(LOW)
    for r in rows(out / "low.jsonl"):
        if r["pack"] != win[r["pid"], r["ham"]]:
            raise ValueError("stale low-K packing: rerun low after pressure ranking")
        v = h.setdefault((r["pid"], r["ham"], r["seed"]), np.full((2, len(LOW)), np.nan))
        i, j = int(r["displaced"]), r["j"]
        if np.isfinite(v[i, j]):
            raise ValueError("duplicate low-K window")
        v[i, j] = np.mean(r["h"])
    table = {}
    for (p, m, _), v in h.items():
        if not np.isfinite(v).all():
            raise ValueError("incomplete low-K path")
        # -int_0^KSTOP <H> dK for one replica: [perfect start, loosened start].
        table.setdefault((p, m), []).append(
            [-np.trapezoid(x * LOW, t) - x[0] * LOW[0] for x in v]
        )
    return {k: np.mean(v, axis=0) for k, v in table.items()}


def main():
    out = Path(sys.argv[1])
    source = sys.argv[2] if len(sys.argv) > 2 else "final-split"
    args = Args()
    args.out = out
    win = winners(args)
    ids = sorted({p for p, _ in win})
    g = {}
    for r in rows(out / f"{source}.jsonl"):
        g.setdefault((r["pid"], r["pack"], r["ham"]), []).append(solid_g(out, r))
    se = {k: np.std(v, ddof=1) / len(v) ** 0.5 for k, v in g.items()}
    g = {k: np.mean(v) for k, v in g.items()}
    low = low_table(out, win)
    comp = load(out / "competitor.json")
    table = {}
    for p in ids:
        # Each Hamiltonian takes the best of the three candidate packings on
        # fresh seeds: neither side keeps a packing chosen on the ranking noise.
        packs = sorted({win[p, m] for m in MODELS})
        best = {m: min(g[p, i, m] for i in packs) for m in MODELS}
        own = {m: g[p, win[p, m], m] for m in MODELS}
        c = comp[p]
        hard = np.mean(c["hard"])
        fluid = {
            m: [hard + np.mean([v[d] for v in c["couple"][m]]) for d in ("up", "down")]
            for m in MODELS
        }
        table[p] = dict(
            solid=own,
            se={m: se[p, win[p, m], m] for m in MODELS},
            net=[own["B1"] - own[m] for m in MODELS[1:]],
            net_best=[best["B1"] - best[m] for m in MODELS[1:]],
            fixed=[own["B1"] - g[p, win[p, "B1"], m] for m in MODELS[1:]],
            wrong=[own["B1"] - g[p, win[p, MODELS[2 - i]], m] for i, m in enumerate(MODELS[1:])],
            cost=[g[p, win[p, m], "B1"] - own["B1"] for m in MODELS[1:]],
            low={m: low[p, m].tolist() for m in MODELS},
            fluid=fluid,
            fluid_shift=[
                [fluid[m][d] - fluid["B1"][d] for d in (0, 1)] for m in MODELS[1:]
            ],
            degree={m: float(np.mean([v["degree"][-1] for v in c["couple"][m]])) for m in MODELS},
        )
    t = table.values()

    def gaps(relaxed, branch):
        # Solid minus fluid. relaxed: None = K40 bound, 0/1 = perfect/loosened start.
        return np.array([
            [
                r["solid"][m] + (0 if relaxed is None else r["low"][m][relaxed])
                - r["fluid"][m][branch]
                for m in MODELS
            ]
            for r in t
        ])

    net = np.array([r["net"] for r in t])
    lowd = np.array([[[r["low"]["B1"][d] - r["low"][m][d] for d in (0, 1)] for m in MODELS[1:]] for r in t])
    result = dict(
        source=source,
        net_K40=interval(net.mean(1)),
        net_K40_positive=[int((net > 0).sum()), int(net.size)],
        net_K40_best_of_three=interval(np.mean([r["net_best"] for r in t], 1)),
        fixed_B1_packing=interval(np.mean([r["fixed"] for r in t], 1)),
        wrong_field_packing=interval(np.mean([r["wrong"] for r in t], 1)),
        B1_cost_of_field_packing=interval(np.mean([r["cost"] for r in t], 1)),
        low_correction_to_net=[interval(lowd[:, :, d].mean(1)) for d in (0, 1)],
        net_relaxed=[interval((net + lowd[:, :, d]).mean(1)) for d in (0, 1)],
        net_relaxed_positive=[int(((net + lowd[:, :, d]) > 0).sum()) for d in (0, 1)],
        net_no_field_credit=interval(
            (net + np.array([[r["low"]["B1"][1]] * 2 for r in t])).mean(1)
        ),
        fluid_shift=[interval(np.array([r["fluid_shift"] for r in t])[:, :, d].mean(1)) for d in (0, 1)],
        fluid_loop=interval([np.mean([r["fluid"][m][0] - r["fluid"][m][1] for m in MODELS]) for r in t]),
        gap={},
        proteins=table,
    )
    for relaxed, name in ((None, "K40 bound"), (0, "perfect start"), (1, "loosened start")):
        both = np.ones((len(ids), len(MODELS) - 1), dtype=bool)
        for b, branch in enumerate(("fluid up", "fluid down")):
            x = gaps(relaxed, b)
            crosses = (x[:, :1] > 0) & (x[:, 1:] < 0)
            both &= crosses
            result["gap"][f"{name} / {branch}"] = dict(
                mean=x.mean(0).tolist(),
                B1=interval(x[:, 0]),
                field=interval(x[:, 1:].mean(1)),
                improvement=interval(x[:, 0] - x[:, 1:].mean(1)),
                B1_positive=int((x[:, 0] > 0).sum()),
                field_negative=int((x[:, 1:] < 0).sum()),
                crossings=int(crosses.sum()),
            )
        result.setdefault("both_paths", {})[name] = [
            [ids[i], MODELS[j + 1]] for i, j in zip(*np.nonzero(both), strict=True)
        ]
    (out / f"crossing-{source}.json").write_text(json.dumps(result, indent=1, allow_nan=False))
    for k, v in result.items():
        if k == "both_paths":
            print(k, {a: len(b) for a, b in v.items()})
        elif k not in ("proteins", "gap"):
            print(k, json.dumps(v) if not isinstance(v, dict) else {a: np.round(b, 2).tolist() for a, b in v.items()})
    for k, v in result["gap"].items():
        print("gap", k, np.round(v["mean"], 2), "B1>0:", v["B1_positive"], "/12  field<0:", v["field_negative"], "/24  crossings:", v["crossings"], "/24")
    for p, r in table.items():
        print(p, "net", np.round(r["net"], 2), "best3", np.round(r["net_best"], 2), "se", np.round(list(r["se"].values()), 2), "fixed", np.round(r["fixed"], 2), "cost", np.round(r["cost"], 2))


if __name__ == "__main__":
    main()
