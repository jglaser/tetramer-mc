#!/usr/bin/env python3
"""Robustness of the polymer-versus-salt solvent-content difference (input: pdb_forms.py table).

  pdb_forms_robustness.py OUT_DIR
"""
import json, sys, numpy as np
from collections import defaultdict, Counter
rows = json.load(open(sys.argv[1] + '/table.json'))
rng = np.random.default_rng(1)


def contrast(rows, label, key=lambda r: (r['protein'], r['form'])):
    F = defaultdict(list)
    for r in rows:
        if r['cls']:
            F[key(r)].append(r)
    forms = defaultdict(list)
    for k, es in F.items():
        # one vote per study
        st = {}
        for e in es:
            st.setdefault(e['study'], e['cls'])
        top, cnt = Counter(st.values()).most_common(1)[0]
        if cnt / len(st) >= 0.75:
            forms[k[0]].append((top, np.mean([e['solvent'] for e in es]), np.mean([e['res'] or np.nan for e in es]), len(st)))
    d, dr = [], []
    for p, fs in forms.items():
        a = [f for f in fs if f[0] == 'polymer']; b = [f for f in fs if f[0] == 'salt']
        if a and b:
            d.append(np.mean([f[1] for f in a]) - np.mean([f[1] for f in b]))
            dr.append(np.nanmean([f[2] for f in a]) - np.nanmean([f[2] for f in b]))
    d = np.array(d)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]
    print(f"{label:62s} {d.mean():+.3f} [{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}]  proteins {len(d)}  denser-in-polymer {np.mean(d<0):.2f}  resolution diff {np.nanmean(dr):+.2f} A")


contrast(rows, 'all')
contrast([r for r in rows if r['res'] and r['res'] <= 2.0], 'resolution <= 2.0 A')
contrast([r for r in rows if r['n_lig'] == 0], 'no non-polymer ligands at all')
contrast([r for r in rows if r['n_chain'] == 1], 'one chain in the asymmetric unit')
contrast(rows, 'forms = space groups only', key=lambda r: (r['protein'], r['sg']))
contrast([r for r in rows if r['temp'] and 285 <= r['temp'] <= 300], 'grown at 285-300 K')
contrast([r for r in rows if r['year'] and r['year'] >= '2010'], 'deposited 2010 or later')
contrast([r for r in rows if r['year'] and r['year'] < '2010'], 'deposited before 2010')
contrast([r for r in rows if r['n_res'] < 150], 'chain shorter than 150 residues')
contrast([r for r in rows if r['n_res'] >= 300], 'chain of 300 residues or more')
# salt concentration dose-response within salt class; pH vs solvent
for lab, sel, x in (('salt molarity (salt class)', lambda r: r['cls'] == 'salt' and r['salt_M'] > 0, lambda r: r['salt_M']),
                    ('PEG percent (polymer class)', lambda r: r['cls'] == 'polymer' and r['peg_pct'], lambda r: r['peg_pct'])):
    by = defaultdict(list)
    for r in rows:
        if sel(r):
            by[(r['protein'])].append((r['form'], x(r), r['solvent']))
    xs, ys = [], []
    for p, es in by.items():
        f = defaultdict(list)
        for form, xv, s in es:
            f[form].append((xv, s))
        pts = np.array([[np.median([a for a, _ in v]), np.mean([b for _, b in v])] for v in f.values()])
        if len(pts) >= 2 and np.ptp(pts[:, 0]) > 0:
            xs.append(pts[:, 0] - pts[:, 0].mean()); ys.append(pts[:, 1] - pts[:, 1].mean())
    sl = lambda idx: float(sum((xs[i] * ys[i]).sum() for i in idx) / sum((xs[i] ** 2).sum() for i in idx))
    b = [sl(rng.integers(0, len(xs), len(xs))) for _ in range(1000)]
    print(f"within-protein slope of solvent fraction on {lab}: {sl(range(len(xs))):+.4f} [{np.percentile(b,2.5):+.4f}, {np.percentile(b,97.5):+.4f}] ({len(xs)} proteins)")
