# Quenched packing selection: large bank and fixed-condition crossing

Runs of 2026-12-30 on branch `quenched-demo`. Theory: `quenched-chemistry.tex`.
Outputs: `/vast/xvg/crystal-inductive/mc/packing-scaling-1` and `field-crossing-1`.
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
is an upper bound on the crystal.

| Quantity | Value |
|---|---|
| Net gain of field crystal over B1 crystal, K = 40 | 2.50 +- 0.81 (23 of 24 positive) |
| Same, released to K -> 0 on the ordered branch | 2.32 +- 1.10 (21 of 24) |
| B1-chosen packing under the field, relative to B1 | -4.66 +- 1.52 |
| Other field's packing under the field | -8.48 +- 1.20 |
| B1 cost of the field-chosen packings | +2.75 +- 0.59 |
| Field shift of the associated fluid (up / down path) | +1.02 +- 0.29 / +1.34 +- 0.22 |

Crystal minus fluid, ordered-branch crystal:

| Fluid path | B1 | Field | Cases with B1 > 0 and field < 0 |
|---|---|---|---|
| decreasing coupling (favours the fluid) | +2.67 +- 0.56 | -0.99 +- 0.65 | 16 of 24 |
| increasing coupling | -0.50 +- 0.70 | -3.84 +- 0.63 | 8 of 24 |

## Limits

- The fluid paths miss closure by 2.96 +- 0.18; lag puts the truth between them.
- Below K = 40, molecules scattered through the caps do not re-order in 450
  sweeps; only the ordered branch is equilibrated.
- Fixed cells, 27-100 molecules, 32-molecule fluid, orthorhombic P1 only, one
  cohesion and one amplitude. No nucleation or growth test.
- Sequential release/retighten cycles on the same fresh seeds give a net gain of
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
```

Use a fresh output directory to regenerate. Modal client venv:
`/vast/xvg/venvs/crystal-modal`.

## Extended toy model and repeat content of aggregates

Write-up: `docs/quenched-toy.tex` (included from `quenched-chemistry.tex`).
Proofs: `formal/ReversibleSampling/RepeatToy.lean` (seven finite statements,
standard axioms only; checked with `lean` against the existing Mathlib build).

Exact chain toy (`tools/inductive/repeat_toy.py`, no sampling): an unconstrained
aggregate has zero field shift, a constrained one that does not repeat is
penalised, and one allowed to repeat gains the crystal's gain less its entropy.

Aggregates of 32 molecules at cohesion +6, 12 proteins, 8 runs each, 6000
sweeps (`tools/inductive/repeat_content.py`), kT per molecule, sigma = 2:

| Quantity | Value |
|---|---|
| Contacts per molecule, B1 / field-formed | 1.26 +- 0.06 / 1.12 +- 0.04 |
| Repeat content per contact, B1 / field-formed | -0.008 +- 0.018 / 0.48 +- 0.06 |
| Gain, frozen probabilities (lower bound) | -2.37 +- 0.12 |
| Gain, reweighted B1 structures (32 fields) | -1.42 +- 0.11 |
| Gain, field simulations of the fluid (earlier runs) | -1.18 +- 0.19 |
| Field term per contact: free pair / crystal / adapted aggregate | 1.84 / 1.85 / 0.64 |

All 24 simulated fluid shifts lie between the frozen bound and zero;
correlation of reweighted with simulated shifts is 0.67.

Limits: the aggregates are arrested, so repeat content and field use are lower
estimates of what an equilibrated aggregate reaches; the 4- and 6-molecule
cluster boxes had an edge of 188 A, about twice the molecular diameter (my
earlier note that it equalled the diameter was wrong).

```
python tools/inductive/repeat_toy.py
python tools/inductive/repeat_content.py $MC $BIN $MC/packing-scaling-1 $MC/repeat-content-1 --ids <12 ids> --sweeps 6000
python tools/inductive/repeat_content.py ... $MC/repeat-content-f0-1 --field 0   # and --field 1
```
