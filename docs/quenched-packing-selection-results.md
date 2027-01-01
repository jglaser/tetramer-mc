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

## Dilute monomer activity screen

Use the ordered branch to choose a test concentration, not to infer
equilibrium from the hysteretic fluid. For each fixed packing subtract the
original pV/N from its +6 estimate. Conditional on six contacts per molecule,
raising cohesion by d lowers F/N by 3d but raises the pair contact integral
only by a factor exp(d). Solve ln(rho1) = F/N - 3d + rho1 V/N for the
dilute root (rho1 in inverse cubic angstroms; ideal monomer pressure).
The pair diagnostic is K(+6) exp(d) rho1, not K times total concentration.

At +10, nine proteins have all three ordered low-spring window mean degrees
within 0.01 of six. Their mean log saturation ratio, B1 over field, is
2.71 +- 0.61 (95% Student across proteins, averaging fields first).
This is a selected subset and assumes unchanged packing and coordination.
For 6IZY all 13,500 measured final-stage samples per winner across the
warm and tight-start low windows have degree six at +6. The projected
monomer saturation concentrations are 50.4 pM (B1), 1.21 pM (f0) and
2.82 pM (f1). At 10 pM the pair diagnostic is 0.00031. On ten million
new poses the frozen f0 and f1 contact integrals divided by the B1 integral
are 0.994 and 0.972, respectively, without refitting the offsets.

These are extrapolations, not +10 sampling or measured total solubilities.
Small pair load does not exclude cyclic clusters, competing dense phases,
or new packings at higher cohesion. A field-favored ordered branch alone
does not prove that B1 lacks another favorable branch.

```bash
mc=/vast/xvg/crystal-inductive/mc
hold=$mc/solubility-holdout-1
python tools/inductive/packing_scaling.py "$mc" target/release "$hold" \
  --ids 6IZY --dilute-start 200 --dilute-chunks 200 --lattice-chunks 0 --jobs 12
python tools/inductive/solubility_screen.py "$mc/field-crossing-pv-1" \
  "$mc/packing-scaling-1" "$hold/screen-10.json" --holdout "$hold" --eps 10
```

## Direct 6IZY ordered branches at +10

`solid-validation-10` changes the pair offset by -4, keeping the fields
and dilute calibration fixed. Rerank each model's eight distinct candidates
at K=40 (seed 101, 80 measurement sweeps per node). Confirm **all eight B1**
and the leading two candidates per field on four fresh blocks: 100 sweeps
per tight node (111-114) and 300 per low node (121-124), with burn-in half
as long, starting from the ordered side. Pair the two seed series by index.
Use p equal to the ideal monomer density at 10 pM, not the old 2.8 mM.

| Model | Packing | K=40 gap | Released gap | Saturation pM (95% interval) |
|---|---:|---:|---:|---:|
| B1, rank winner | 20859 | +3.69 | +1.69 +- 0.08 | 54.09 (50.11-58.39) |
| B1, lowest after release | 56605 | +3.73 | +1.46 +- 0.26 | 42.91 (33.06-55.70) |
| f0 | 66033 | +0.93 | -1.87 +- 0.45 | 1.53 (0.98-2.41) |
| f1 | 21113 | +1.69 | -1.23 +- 0.30 | 2.92 (2.17-3.93) |

Gaps are solid minus ideal monomer in kT per molecule. The release changes
the B1 ordering, not its sign. All eight B1 means are positive (+1.46 to
+2.34); all four field means are negative (-1.87 to -1.08), also within
each measurement half. The interval from 3.93 to 20.84 pM uses the smaller
upper endpoint within each field and the smallest lower endpoint across B1.
It is a sensitivity screen, **not** a simultaneous confidence interval.
Intervals are pointwise Student intervals across four blocks, excluding
selection, finite-size and equilibration errors. Seven of twelve release
drifts exclude zero: the second halves lower the gaps by 0.12-0.32 overall.
The restrained estimates alone do not establish a crossing. Neither
competing dense aggregates nor untested polymorphs are excluded.

```bash
mc=/vast/xvg/crystal-inductive/mc
export CRYSTAL_MODAL=1  # omit to run locally with fewer jobs
sv() { python tools/inductive/solid_validation.py "$mc/field-crossing-pv-1" \
  target/release "$mc/solid-validation-10" "$@"; }
sv rank --jobs 8 && sv final --jobs 10 && sv low --jobs 144 && sv analyze
```

## Frozen-fragment attachment, 6IZY at +10 and 10 pM

Grow rectangular fragments by filling one plane at a time. The completed
sizes are 2, 4, 8, 12, 16, 24, 32, 48, 64. At each size n test insertion
of the last molecule into the frozen (n-1)-body parent, and separately
insertion of the first molecule of the next plane into the n-body parent.
Use packings 56605, 66033 and 21113, and two nested connected cuts from
earlier solution trajectories (seeds 3 and 93, sweep 970, no strict repeats).
These controls are not an equilibrium sample at +10. Cross every path with
all three Hamiltonians, without a repeat reward.

The production `site` integral measures one location, within 4 angstroms
and 25 degrees of its reference and retaining at least one original neighbor.
Compute -ln(rho1 K_site) with normalized Haar measure, counting invalid draws
as zero mass. Positive means unfavorable. The first screen used eight
blocks of 2,000 annealed importance draws per site (four intermediate steps).
For magnitudes require pooled effective sample size >= 50, largest weight
fraction <= 0.1 and half-block gaps within 1 kT. These are sampling diagnostics,
not confidence guarantees.

Of 27 own-model crystal layer starts, 24 pass this screen: median +19.85
(range +18.01 to +23.48). The corresponding single-contact disordered
controls give +21.18 (39 of 51 pass). **None** of the 63 crossed three-contact
crystal corners pass the magnitude screen. Longer annealing at 8, 48 and 64
also leaves highly variable weights. Selecting the most coordinated removable
site while keeping the parent connected gives a three-contact disordered
control at 48 and 64 in seed 93.

For a separate sign test use fresh seeds and eight blocks of 4,000 draws.
For an individual nonnegative importance weight x including rho1, the null
E[x] <= 1 implies E[product(1-b+b x)] <= 1 for independent draws and fixed
0 < b < 1. Average these products over b = 10^(-6), 10^(-5.5), ..., 10^(-1).
For each block of N draws, total S and effective sample size D, its log
product is bounded below by
`N log(1-b) + D log(1+b S/((1-b) D))`, by Jensen with weights x/S applied
to the convex function log(1+c x)/x. This needs only saved block statistics.
Reject above 27/0.05 on the product-mixture scale (Markov and Bonferroni).
The argument assumes the importance sampler targets the stated fixed-site
integral; it does not correct for missing physical states outside that site.

All 21 own-model crystal corners (8 through 64) pass the favorable sign
test, **including B1**. Both three-contact disordered sites also pass under
B1; neither is resolved under either field. Failure to reject is not evidence
of unfavorable binding. Coordination, not a particular critical size, separates
the tested steps. These conditional costs cannot be summed into a nucleation
barrier: the parent cannot relax, other attachment sites are not counted,
and a registered contact need not persist.

```bash
mc=/vast/xvg/crystal-inductive/mc
attach() { python tools/inductive/fragment_attachment.py "$mc" target/release/crystal-probe \
  "$mc/$1" --blocks 8 "${@:2}"; }
attach attachment-1 --samples 2000 --jobs 32
attach attachment-matched-1 --sizes 8 48 64 --most-connected --samples 2000 \
  --anneal 32 --seed 410000 --jobs 24
attach attachment-confirm-1 --confirm --samples 4000 --jobs 24
```

## Direct assembly at +10 (6IZY)

`field_assembly.py` releases each model's own selected packing into a vessel
of 96 mobile molecules, or starts all 96 dispersed. No pinned molecules or
repeat energy. Nonlocal repeat docking copies an observed contact onto a
neighbor, not a template from the selected cell. Compare FK probability 0
versus 0.2 with paired initial configurations and three seeds per model.
The concentrations here are **not** the 10 pM activity calculation.

At 100 uM over 300 sweeps, 31-body seeds with one missing corner reached
at most 34 registered bodies; no pair of newcomers closed a registered
square on a seed edge. At 1 mM over 1000 sweeps, starting instead with a
complete 2x2x2 cube, three of 18 runs formed such a square, none a full face.

At 300 uM over 3000 sweeps with more nonlocal repeat proposals, the final
sizes of the largest registered component touching the eight-body seed were:

| Model | FK off | FK 0.2 |
|---|---|---|
| B1 | 11, 12, 8 | 10, 23, 14 |
| f0 | 18, 8, 8 | 8, 8, 10 |
| f1 | 8, 11, 8 | 8, 11, 10 |

Two runs added a complete 2x2 face: four distinct newcomers with four
parallel outward contacts and both square rims intact (4 A / 25 degree
registration). In f0, seed 1 without FK, the same four molecules met this
criterion at all 133 saved frames from sweep 1680 through 3000. B1, seed 2
with FK, met it at 179 of 181 frames from 1200 onward, including the last.
Component size alone does not require all members to be part of a full layer.

None of the 18 matched dispersed runs at 300 uM showed even one registered
bond to its selected packing. Aggregates reached 49, but the largest connected
network of repeated contacts (2 A / 10 degrees, no lattice reference) reached
only five. This demonstrates seeded extension, not spontaneous nucleation.
Neither a field advantage nor an FK advantage is established. The protocols
change concentration, run length and proposal mix together; these Monte Carlo
sweeps do not measure physical growth rates.

```bash
mc=/vast/xvg/crystal-inductive/mc
assemble() { python tools/inductive/field_assembly.py "$mc/solid-validation-10/6IZY" \
  target/release "$mc/field-assembly-$1" "${@:2}"; }
assemble 1
assemble 2 --sizes 8 0 --um 1000 --sweeps 1000
assemble 3 --sizes 8 --um 300 --sweeps 3000 --dock 0.6 --repeat 0.9
assemble 4 --sizes 0 --um 300 --sweeps 3000 --dock 0.6 --repeat 0.9
```

## Crossed 6IZY releases at +6 and 1 uM

The +6 pressure-ranked winners are the same three packings used above.
The ordered-branch ideal monomer thresholds are 8.21 uM (B1), 0.197 uM
(f0) and 0.459 uM (f1). These are not thresholds for eight-body fragments.
Release each eight-body cube under every chemistry, keeping initial poses
matched across three seeds and two FK settings. At **1 uM total**, none of
54 registered seed components exceeded eight in saved frames. Six runs
recruited at least one molecule, but after 3000 sweeps 38 had no registered
seed bonds and the largest remaining seed component was four. No growth
advantage was resolved. This does not test a fixed monomer activity.

Repeating the crossed releases for 32 (4x4x2) and 64 (4x4x4) initial
molecules gives the following mean final registered component sizes touching
the seed. Each cell is **32 / 64**, six trajectories per size (three paired
starts, FK off/on). All seed molecules remain mobile.

| Starting packing | B1 chemistry | f0 chemistry | f1 chemistry |
|---|---:|---:|---:|
| B1 | 1.00 / 1.50 | 1.00 / 1.17 | 1.17 / 1.33 |
| f0 | 1.00 / 1.17 | 19.33 / 61.83 | 1.17 / 1.00 |
| f1 | 1.00 / 1.17 | 1.17 / 1.33 | 13.67 / 61.83 |

At size 64, all 12 field-matched runs ended with 59-64 registered molecules
and 123-140 of the original 144 registered edges. All other 42 runs ended
with at most three registered molecules in any seed-connected component.
Eleven of the 12 field-matched runs ended with at least one registered
recruit. None of the 108 larger-seed trajectories exceeded its initial size
in saved frames. This is field-specific persistence with exchange, not net
growth or a critical size. With 96 total molecules the initial unplaced
population falls from 88 to 64 to 32, and the seed aspect ratio also changes.

The independent ten-million-pose bank had only 18, 32 and 17 geometric
matches before overlap rejection. Instead estimate the numerator with eight
blocks of 5000 uniform draws per directed contact, including zero weight for
clashes and noncontacts. Multiply by the 4 A ball and 25 degree rotation
probability, and normalize by the held-out contact integral. Fractions of
dilute contact Boltzmann weight in parts per million:

| Packing | B1 | f0 | f1 |
|---|---:|---:|---:|
| B1 | 15.1 | 5.2 | 12.6 |
| f0 | 12.0 | 44.3 | 24.6 |
| f1 | 13.1 | 9.4 | 22.4 |

The f0 field enriches its selected packing about 3.7-fold relative to B1,
but the three axis contributions are 14.3, 0.35 and 29.6 ppm. Enrichment is
not uniform across the contacts needed for a 3D crystal. These are equilibrium
pair weights, not docking probabilities or rates.

```bash
mc=/vast/xvg/crystal-inductive/mc
python tools/inductive/registered_pairs.py "$mc" target/release/endpoint-virial
python tools/inductive/field_assembly.py "$mc/field-crossing-1/6IZY" target/release \
  "$mc/field-cross-6-1um" --cross --sizes 8 --um 1 --sweeps 3000 --dock 0.6 --repeat 0.9
python tools/inductive/field_assembly.py "$mc/field-crossing-1/6IZY" target/release \
  "$mc/field-cross-6-1um-large" --cross --sizes 32 64 --um 1 --sweeps 3000 --dock 0.6 --repeat 0.9
```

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
