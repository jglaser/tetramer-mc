# Quenched packing selection: large bank and fixed-condition crossing

Runs of 2026-12-30 on branch `quenched-demo`. Theory: `quenched-chemistry.tex`.
Outputs under `/vast/xvg/crystal-inductive/mc`: `packing-scaling-1` and
`field-crossing-pv-1` (pressure-corrected reranking of `field-crossing-1`).
Units are kT per molecule; intervals are 95% Student intervals over 12 proteins.

## Two statements the theory was missing

1. With the dilute pair weight held fixed by the offset c(sigma), the partition
   function of a loop-free aggregate factorises into pair integrals, so its field
   shift is exactly zero (neglecting non-bonded overlaps and junctions).
2. A P1 crystal with three contact classes gains S - 3c(sigma). For independent
   classes used once per molecule, E exp(gain) <= 1, so the expected best gain
   over K packings is at most ln K at any sigma. The cost grows as sigma^2 and
   the selection gain as sigma, so there is an optimum.

## Static bank (`packing_scaling.py`)

100,000 orthorhombic P1 packings and 10^7 fresh dilute poses per protein, scored
once with atom incidences; 16 fresh fields. Net gain = best B1 energy minus best
field energy, each minimised over the same bank.

| sigma | 0.5 | 1 | 1.5 | 2 | 2.5 | 3 |
|---|---|---|---|---|---|---|
| net, 10^5 packings | 0.21 +- 0.21 | 0.84 +- 0.34 | 1.40 +- 0.43 | 1.60 +- 0.51 | 1.36 +- 0.57 | 0.70 +- 0.61 |
| fraction positive | 0.61 | 0.84 | 0.91 | 0.90 | 0.78 | 0.66 |
| net, 64 packings | 0.03 | 0.01 | -0.33 | -1.16 | -2.51 | -4.33 |

Caveat found later: the generated lattices sit on a razor-thin energy minimum
(about 3 kT below the thermal value, lost within 0.003 A). Static and thermal
rankings of the top eight candidates correlate only at 0.41, so thermal
free energies, not static energies, must rank candidates.

## Thermal test at fixed conditions (`field_crossing.py`, `field_competitor.py`)

sigma = 2, cohesion +6, two fields per protein, same dilute pair weight and
pressure for all Hamiltonians. Each Hamiltonian ranks its own eight best
distinct static packings by a spring-bounded free energy (Einstein crystal at
K = 1e5, chemistry coupled there, released to K = 40); winners are re-run on
fresh seeds. A residual spring only raises the free energy, so the K = 40 value
is an upper bound on the crystal at equilibrium. Raw `g` in rank and final
rows is F/N. Both ranking and reporting add pV/N for each actual cell,
not a constant shift. This changed one of 36 winners (3P2W f1, packing
24051 to 47276). Its crossed final and low-spring windows were recomputed.

| Quantity | Value |
|---|---|
| Net gain of field crystal over B1 crystal, K = 40 | 2.51 +- 0.82 (23 of 24 positive) |
| Same, released to K -> 0 on the ordered branch | 2.32 +- 1.11 (21 of 24) |
| B1-chosen packing under the field, relative to B1 | -4.66 +- 1.52 |
| Other field's packing under the field | -8.40 +- 1.33 |
| B1 cost of the field-chosen packings | +2.59 +- 0.75 |
| Field shift of the associated fluid (up / down path) | +1.02 +- 0.29 / +1.34 +- 0.22 |

Crystal minus fluid, ordered-branch crystal:

| Fluid path | B1 | Field | Cases with B1 > 0 and field < 0 |
|---|---|---|---|
| decreasing coupling (favours the fluid) | +2.89 +- 0.59 | -0.77 +- 0.67 | 16 of 24 |
| increasing coupling | -0.29 +- 0.73 | -3.63 +- 0.65 | 12 of 24 |

Ten of 24 cross on both fluid paths with the ordered start. The paired
gap improvement is 3.34 +- 1.18 increasing and 3.66 +- 1.07 decreasing.
These are finite-time estimates, not equilibrium bounds.

## 6IZY fluid checks on `inductive-operator`

Hold the pressure-corrected ordered solid fixed. Entries are increasing /
decreasing coupling in the 32-body fluid. Each run uses four seeds.

| Measurement sweeps per window | B1 gap | f0 gap | f1 gap |
|---|---|---|---|
| 200, original | +1.53 / +4.69 | -4.01 / -1.42 | -2.33 / +0.88 |
| 200, volume cuts | +1.37 / +4.86 | -3.82 / -1.29 | -2.62 / +0.42 |
| 1200, fresh seeds | +3.55 / +6.02 | -1.77 / +0.48 | -0.43 / +1.91 |

The optional cut move changes volume while preserving Cartesian offsets
from a random fractional origin. It rejects offsets outside the new box;
only the log-volume proposal factor remains, not the affine N-body Jacobian.
It did not close the loop. Longer runs raised mean final coordination from
2.88 to 3.56 (B1) and 2.36 to 3.21 (f0). The longer B1 and f0 fluid loops
remain 2.48 +- 1.48 and 2.25 +- 0.60 (paired 95% intervals across seeds).
Thus the short-run 6IZY f0 crossing does not survive both longer paths.

## Limits

- The short fluid paths miss closure by 2.96 +- 0.18; they need not bracket equilibrium.
- Below K = 40, molecules scattered through the caps do not re-order in 450
  sweeps; ordered starts do not demonstrate equilibration across basins.
- Fixed cells, 27-100 molecules, 32-molecule fluid, orthorhombic P1 only, one
  cohesion and one amplitude. No nucleation or growth test.
- In the original panel before pressure reranking, sequential release/retighten
  cycles on the same fresh seeds give a net gain of
  2.54 +- 1.30 (22 of 24 positive) and agree with the warm-started windows over
  all 108 cases (difference -0.17, sd 0.88, correlation 0.98). They are
  noisier: 17 of 108 cycle loops exceed 1 and the largest is 14.9.

## Reproduce

```bash
mc=/vast/xvg/crystal-inductive/mc; bin=$mc/field-crossing-bin
python tools/inductive/packing_scaling.py $mc $bin $mc/packing-scaling-1 \
  --dilute-chunks 200 --lattice-chunks 1000 --lattices 100
python tools/inductive/packing_scaling.py $mc $bin $mc/packing-scaling-1 --analyze
fc() { python tools/inductive/field_crossing.py $mc $bin $mc/packing-scaling-1 $mc/field-crossing-1 "$@"; }
fc pick; fc rank
CRYSTAL_PROBE=$bin/crystal-probe modal deploy tools/inductive/modal_probe.py
export CRYSTAL_MODAL=1          # run windows on Modal; omit for local cores
fc final --split --jobs 50; fc low --replicas 3 --long 300 --jobs 600
python tools/inductive/field_competitor.py $mc $bin $mc/packing-scaling-1 \
  $mc/field-crossing-1 --samples 200 --seeds 41 42 43 44 --jobs 600
python tools/inductive/crossing_summary.py $mc/field-crossing-1 final-split
unset CRYSTAL_MODAL
for run in cut long; do
  out="$mc/field-fluid-6izy-$run-1"
  mkdir -p "$out/6IZY"
  cp "$mc/field-crossing-1/6IZY/"{shape,B1,f0,f1,cell-12297}.json "$out/6IZY/"
  opts=(--cut-volume --samples 200 --seeds 41 42 43 44)
  if [[ $run == long ]]; then opts=(--samples 1200 --seeds 51 52 53 54); fi
  python tools/inductive/field_competitor.py "$mc" target/release "$mc/packing-scaling-1" \
    "$out" --ids 6IZY --jobs 16 "${opts[@]}"
done
```

Use fresh output directories to regenerate. Build the cut-enabled probe with
`cargo build --release --bin crystal-probe`. Modal client venv:
`/vast/xvg/venvs/crystal-modal`.
