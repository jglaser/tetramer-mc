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

## What failed to produce sustained 6IZY growth at +6

The following experiments on `inductive-operator` distinguish **seed survival**
from **layer growth**. Some trajectories gained molecules, but none completed
a registered 4x4 layer on an intact original face in the saved frames.

| Attempt | What we learned |
|---|---|
| More monomers, a preformed terrace and longer runs | Field-selected seeds often survived. Even the trajectory that reached 81 molecules had only 13 of 16 terrace sites occupied at that point. That run used driven replenishment, not an equilibrium reservoir. |
| Solvent-mediated cooperativity | Even the most permissive monotone Gaussian solvent bound requires a coupling of at least 37 A^-3 to match the four-path reward on an ideal square. The actual coupling is unknown. |
| Annealed internal phases | The clearest effect was reduced B1 dissolution, not faster growth under f0 or f1. Across 108 trajectories, varying the width changed bond exchange without producing a complete layer. |
| Two successive attachment estimates | The second site looked more favorable, but the fixed parents differed and rare samples dominated some estimates. These calculations did not establish a two-molecule free-energy barrier. |
| Joint repeat docking | Only 226 of 170,316 copied pairs passed geometric and support checks, and none were accepted. This tests the proposal, not whether cooperative attachment is thermodynamically favorable. |

These results leave two questions open: whether the closed fluid was
supersaturated for each packing, and whether the sampler could rearrange
the surface fast enough to observe growth. Neither persistent seeds nor
unsuccessful docking attempts resolve those questions.

## Larger reservoir: 6IZY seeded growth at +6

Release 64 mobile molecules in each model's own selected packing with 128
dispersed molecules. Six runs per cell (three starts, FK off/0.2). Entries
are mean final largest seed-connected registered size / mean concentration
of molecules with no atomic contact within 4 A over the last 100 frames.
Concentrations are in uM; this is a closed vessel, not fixed activity.

| Initial monomer | Total | B1 | f0 | f1 |
|---:|---:|---:|---:|---:|
| 1 | 1.5 | 4.83 / 1.29 | 62.33 / 0.95 | 62.83 / 0.93 |
| 2 | 3 | 33.17 / 2.16 | 63.50 / 1.80 | 64.00 / 1.78 |
| 4 | 6 | 52.67 / 3.28 | 63.83 / 3.21 | 63.67 / 3.16 |
| 8 | 12 | 62.17 / 4.88 | 64.00 / 5.61 | 64.00 / 5.24 |

Only two of 72 trajectories exceeded 64, both with FK off. At initial
4 uM, f1 start 3 reached 65 from sweep 1360 through 1620. At 8 uM, f0
start 2 held 65 from 2030 through 3000. Neither reached 66. No saved
frame had 16 distinct newcomers forming a complete registered 4x4 layer
on an intact original face. This strict test can miss layers after seed
exchange. Raising the monomer supply preserved seeds but did not produce
sustained growth. The remaining monomer concentrations for the fields
exceed the ordered-branch estimates, which are not measured solubilities.

```bash
mc=/vast/xvg/crystal-inductive/mc
for total in 1.5 3 6 12; do
  python tools/inductive/field_assembly.py "$mc/field-crossing-1/6IZY" target/release \
    "$mc/seed-growth-6-total-${total}um" --sizes 64 --bodies 192 --um "$total" \
    --sweeps 3000 --jobs 18 --dock 0.6 --repeat 0.9
done
```

## Terrace release at +6, 8 uM initial monomer, 12,000 sweeps

Keep the vessel and 128 dispersed molecules fixed. Add zero, one, a 2x2
corner island or a 2x4 half-layer to the +x face of the mobile 4x4x4 seed.
Each chemistry uses its own selected packing. Three starts with FK off
and on give six trajectories per cell. The flat control reproduces the
previous registered graphs through sweep 3000; these are not new replicas.
Mean registered seed-connected size at 3000 / 12000 sweeps:

| Start | B1 | f0 | f1 |
|---|---:|---:|---:|
| 64 | 62.17 / 59.83 | 64.00 / 64.00 | 64.00 / 62.83 |
| 65 | 62.83 / 62.00 | 64.00 / 63.83 | 64.00 / 63.67 |
| 68 | 62.33 / 61.67 | 68.33 / 68.17 | 66.83 / 65.00 |
| 72 | 66.50 / 65.17 | 70.83 / 72.17 | 72.83 / 72.67 |

Count terrace occupancy by distinct molecules outside the original cube
making registered +x bonds to its original +x face. This is a local proxy:
it can miss replaced anchors and does not require an intact lateral grid.
All 18 single starters ended with zero occupancy. For the 2x2 island,
2/6 B1, 2/6 f0 and 0/6 f1 ended above both initial size and occupancy.
For the half-layer the corresponding counts were 0/6, 1/6 and 3/6.
Only 2/12 field half-layers met both criteria at 3000 vs 4/12 at 12000.
The strongest f0 example (start 3, FK 0.2) was still at 72/8 at 6000,
then 77/13 at 9000 and 78/12 at 12000. No complete registered 4x4
layer in any saved frame. Mean contact-free concentration over the last
100 frames for half-layer starts fell to 2.21/2.88/2.36 uM (B1/f0/f1).
These finite, depleting runs show partial extension, not a growth rate
or an isolated effect of chemistry at fixed packing.

```bash
mc=/vast/xvg/crystal-inductive/mc
for n in 64 65 68 72; do
  python tools/inductive/field_assembly.py "$mc/field-crossing-1/6IZY" target/release \
    "$mc/terrace-6-8um-12k-$n" --sizes "$n" --bodies "$((128+n))" \
    --um "$(awk -v n="$n" 'BEGIN {print (128+n)/16}')" \
    --sweeps 12000 --jobs 18 --dock 0.6 --repeat 0.9
done
```

## Paired half-layer continuations through 50,000 sweeps

From each of the 18 mobile half-layer endpoints above, restart two arms
in 19 blocks of 2000 sweeps. Both reset docking memory and random streams
on the same schedule. In the feed arm only, before each block redistribute
all molecules in contact clusters lying wholly beyond 500 A from the vessel
center as separated monomers in the outer region. Keep isolated monomers
and every component touching the inner region. Use the same volume and 200
molecules. This driven protocol is neither grand canonical nor a measure
of equilibrium solubility. No block boundary changed the registered size
or terrace count directly.

Six paired starts per row. Mean seed-connected registered size and mean
contact-free concentration (uM, every tenth sweep after 12000, before
each subsequent refresh):

| Chemistry | 12k | 50k closed | 50k fed | Monomer closed / fed |
|---|---:|---:|---:|---:|
| B1 | 65.17 | 52.50 | 59.33 | 1.16 / 4.52 |
| f0 | 72.17 | 70.50 | 73.50 | 1.70 / 5.35 |
| f1 | 72.83 | 71.67 | 70.00 | 1.44 / 4.71 |

The feed improved f0 relative to closed in all six pairs, but did not
improve f1 on average. In each arm 3/12 field runs ended above both
72 molecules and eight terrace attachments; no B1 run did. Fed f0 start
3 without FK reached 81 at sweep 39800 with only 13 terrace attachments
and ended at 77 with 12. No trajectory completed a registered 4x4 layer
on an intact original face. A size of 80 alone is not layer completion.
The original-anchor criterion can miss reconstruction after exchange.

```bash
mc=/vast/xvg/crystal-inductive/mc
python tools/inductive/terrace_feed.py "$mc/terrace-6-8um-12k-72" target/release \
  "$mc/terrace-6-8um-50k"
```

## Can a correlated solvent reward repeated contacts?

Consider a Gaussian solvent field coupled linearly to the indicator `I`
of the **union** of protein exclusion regions (atomic radii plus 1.4 A).
Integrating it out adds `-g/2 integral I(x) C(|x-y|) I(y) dx dy` to beta F.
Take `C` normalized to unit spatial integral and `g` in inverse cubic
angstroms. This is a test model, not a fitted solvent. A linear coupling
to the **sum** of individual indicators instead gives only pair terms.

For each ideal 6IZY square ABCD in cyclic order, neither diagonal pair
overlaps. Thus `I = sum I_i - sum L_ij`, where `L_ij = I_i I_j` is an
edge overlap. In the alternating subset sum defining irreducible W4,
only products involving all four labels survive:

```
beta W4 = -g ( <L_AB,C L_CD> + <L_BC,C L_DA> )
```

This is attractive for nonnegative C, but it rewards proximity of overlap
regions, not equality of transforms. For example, rotating marked spheres
at fixed centers changes the repeat score without changing any lens.

Cover each overlap by the union of atomic ball intersections. For each
pair of lenses take the maximum of the four inter-ball surface gaps as
a lower bound d on separation. Sum `volume1 volume2 C(d)` over all lens
pairs, overcounting intersections for an upper bound. For any nonnegative
radially nonincreasing normalized C, `C(d) <= 3/(4 pi d^3)` by integrating
over the ball of radius d. Also evaluate `exp(-r/xi)/(8 pi xi^3)`.

Across xy, xz and yz: smallest certified gap (A) and largest upper bounds
on `|beta W4|/g` (cubic A), rounded outward. Columns can peak on different
planes.

| Packing | Gap | xi=3 A | xi=6 A | xi=12 A | Any monotone |
|---|---:|---:|---:|---:|---:|
| B1 | 41.19 | 2.52e-6 | 0.00112 | 0.0101 | 0.0589 |
| f0 | 22.51 | 2.97e-4 | 0.00498 | 0.0305 | 0.161 |
| f1 | 52.08 | 2.74e-7 | 0.000505 | 0.00821 | 0.0564 |

Each fully contacting ideal square has four three-edge paths up to
reversal, each scoring one. To reach even one path's 1.5 kT requires
g >= 9.3 A^-3 even with the most permissive bound; matching all four
requires at least 37 A^-3. The strength is not known. These bounds do
not constrain oscillatory density correlations, nonlinear response,
other solvent sources, fluctuations away from the ideal poses or
indirect selection by two- and three-body energies.

```
python tools/inductive/solvent_repeat.py /vast/xvg/crystal-inductive/mc/field-crossing-1/6IZY
```

## Local internal states: an exactly soluble loop mechanism

Give molecule i one thermal angle `theta_i` with normalized uniform
measure. It represents a hypothetical internal mode shared by that
molecule's patches. This sharing is the physical assumption: independent
angles at every contact would give no effect. For an oriented contact
i -> j let h_ij be the unit vector of atom counts on j minus counts on i
(same monomer indexing; count all atomic pairs within 4 A). A common,
quenched standard Gaussian vector z sets the preferred phase difference
`phi_ij = z.h_ij`, reversing sign upon edge reversal. This is a new
coupling, not the f0/f1 field used to generate the poses.

Multiply the B1 weight by a positive factor per contact:

```
K_w(theta_j - theta_i - phi_ij)
K_w(x) = sum over integer n of exp(-n^2 w^2/2) exp(i n x).
```

This is a wrapped normal of width w, normalized with respect to dtheta/2pi.
Integrating out any leaf gives one. Thus every tree is unchanged at
fixed protein poses, including a single new attachment to an existing
cluster. On a simple L-cycle, integration forces the same Fourier index
around the rim. The exact ratio and dimensionless stabilization are

```
Z_loop/Z_base = K_(sqrt(L) w)(sum phi_ij),     A = log(Z_loop/Z_base).
```

No lattice information enters. Circulating around a repeated square
gives h1, h2, -h1, -h2: zero mismatch for **every** z, hence maximal
gain by the positive Fourier coefficients. Repetition is sufficient,
not necessary. Triangles can also contribute, so B2 but not necessarily
B3 is preserved. The effect differs from the earlier four-body path
bonus: it cannot stabilize an open path. For an isolated chordless
square the gain is irreducibly four-body since all proper subgraphs
are forests. In a network the Fourier indices instead obey zero net
flow at every vertex; overlapping cycle gains must not simply be added.

For fixed geometry the mismatch variance is V = |sum h_ij|^2. The Jacobi
triple product and Gaussian characteristic function give, with t = Lw^2/2,

```
E_z A = sum_{n>=1} [ log(1-exp(-2nt))
                    + (-1)^(n+1) exp(-n^2 V/2)/(n sinh(nt)) ].
```

Use w = 0.5 rad as an illustration, not a fit. A perfect square gains
0.919 kT. Below are loop-weighted mean isolated gains from **all**
chordless four-cycles in final 6IZY frames, without registration filtering.
The sign control independently reverses the preferred shift on each
edge, averaging all choices up to a global reversal. This preserves
each edge's marginal distribution but randomizes the relative signs.

| Source | Loops | Mean V | Gain (kT) | Sign control |
|---|---:|---:|---:|---:|
| Half-layer B1 | 696 | 1.61 | +0.233 | -0.290 |
| Half-layer f0 | 731 | 0.83 | +0.531 | -0.230 |
| Half-layer f1 | 750 | 0.90 | +0.493 | -0.237 |
| Aggregate B1 | 12 | 4.07 | -0.432 | -0.424 |
| Aggregate f0 | 9 | 4.15 | -0.430 | -0.409 |
| Aggregate f1 | 10 | 4.30 | -0.457 | -0.417 |

Six 12k half-layer endpoints per chemistry (whole 200-body vessels)
versus eight 6k periodic aggregate endpoints (32 bodies, excluding winding
loops). These are different protocols, correlated loops, and few aggregate
examples. None sampled this new interaction. This tests compatibility,
not growth or equilibrium. Physical validation requires evidence for
transmission between distinct patches of one molecule and an estimate
of w. As a control, independent Gaussian phase noise of variance s^2 at
each end of a contact broadens w^2 to w^2 + 2s^2 by convolution; the
effect disappears in the independent-patch limit.

```
python tools/inductive/loop_response.py /vast/xvg/crystal-inductive/mc target/release/crystal-probe
```

## Mobile internal-phase pilot: 6IZY half-layer

Use `morph-mc run --phase-field-seed N` to add the preceding model (width
0.5 rad) to the existing endpoint chemistry. Zero signed incidence uses
zero shift. Initialize thermal angles uniformly and sweep them 1000 times
at the starting geometry, then once per positional sweep. Each angle is
proposed from one uniformly selected neighbor's wrapped normal, canceling
that factor in the Hastings ratio; free angles are uniform. Pose moves
include the change in all incident phase energies. FK and GCA are disabled.

For each base chemistry compare three archived FK-off half-layer starts
with the same initial poses under four new phase fields (4101-4104). All
200 molecules mobile, fixed volume, no feed, 12k sweeps, +6, 8 uM initial
monomer. Each entry is the mean endpoint without / with internal phases.

| Base | Registered size | Terrace occupancy | Original edges retained | New registered edges |
|---|---:|---:|---:|---:|
| B1 | 63.00 / 71.92 | 2.67 / 7.00 | 103.33 / 141.08 | 13.00 / 2.75 |
| f0 | 71.00 / 72.75 | 7.00 / 8.58 | 152.67 / 159.58 | 3.33 / 1.83 |
| f1 | 72.67 / 73.00 | 9.33 / 9.08 | 137.33 / 143.25 | 9.33 / 3.00 |

Initial size 72, terrace occupancy 8 and 162 original edges. New edges
are registered pairs absent at sweep zero, not necessarily new molecules.
With phases 0/12 B1, 3/12 f0 and 6/12 f1 ended above both initial size
and occupancy, versus 0/3, 0/3 and 2/3 without. No completed face.
Retention increased but exchange decreased. This does not distinguish
equilibrium stabilization from kinetic trapping; the three controls
per chemistry are reused, not twelve independent paired starts.

```bash
mc=/vast/xvg/crystal-inductive/mc
for field in 4101 4102 4103 4104; do
  python tools/inductive/field_assembly.py "$mc/field-crossing-1/6IZY" target/release \
    "$mc/phase-terrace-6-8um-12k-$field" --sizes 72 --bodies 200 --um 12.5 \
    --sweeps 12000 --jobs 9 --dock 0.6 --repeat 0.9 --phase-field-seed "$field"
done
```

## Phase-width scan and reversible terrace attachment, 6IZY +6

Repeat the preceding closed-vessel experiment with `--phase-width 0.75`
and `--phase-width 1`. These larger widths weaken the phase coupling.
Each row uses the same four phase fields and three positional starts per
base chemistry, no FK. All 72 new runs began with the same protein poses
as their controls. Entries are mean final registered size / mean final
terrace occupancy / runs ending above both 72 and 8 (out of 12).

| Width (rad) | B1 | f0 | f1 |
|---|---:|---:|---:|
| 0.50 | 71.92 / 7.00 / 0 | 72.75 / 8.58 / 3 | 73.00 / 9.08 / 6 |
| 0.75 | 69.50 / 6.42 / 1 | 71.92 / 8.00 / 1 | 73.08 / 8.67 / 4 |
| 1.00 | 70.17 / 6.58 / 1 | 72.58 / 8.33 / 3 | 72.83 / 8.67 / 4 |

No intact 4x4 face completion in any saved frame. New registered edges
at the endpoint averaged 2.75 / 3.58 / 6.17 for B1, 1.83 / 1.00 / 3.17
for f0 and 3.00 / 3.50 / 3.67 for f1 as width increased. More new bonds
at width 1 than at 0.5 did not yield consistently larger terraces.

**Conditional free energies.** Freeze the ideal 72-body half-layer and
integrate the next registered site (73, two contacts). Separately freeze
73 bodies including the new molecule at its ideal pose and integrate site
74 beside it (three contacts). These are different fixed parents, not a
joint two-molecule integral. Use the 4 A / 25 degree window and require at
least one original neighbor. For each pose p the extra Boltzmann factor is

```
E_parent [ integral dtheta/(2 pi) product_j K_w(theta_j - theta - phi_pj) ].
```

Sample the fully interacting parent angles independently of the incoming
pose sampler, starting with 1000 angle sweeps and advancing one sweep
per retained particle. Integrate the incoming angle by randomly shifted
32-point periodic quadrature (exact factor one for a single neighbor).
Thus the attachment estimate includes the ratio of phase partition
functions, not just a minimized energy. Parent angle mixing is assumed.

Initial annealed importance estimates often had very low ESS. The table
uses fresh population annealing: 16 blocks of 3000 proposal draws with
48 stages of systematic resampling and reversible pose moves. Carry
forward total mass at each stage; initial weights include 1/q and
invalid draws count as zero. Use independent blocks, not descendants, for
uncertainty. Share pose draws across widths and phase fields. Average
K over blocks before computing -log(rho K) at **8 uM ideal monomer**,
then average free energies across fields. This is not the late free
monomer concentration in the mobile runs.

| Site | Phase off | 0.50 | 0.75 | 1.00 |
|---|---:|---:|---:|---:|
| B1 73 | +1.27 | +0.86 | +0.98 | +1.10 |
| f0 73 | +2.77 | +2.03 | +2.29 | +2.48 |
| f1 73 | +1.64 | +1.08 | +1.25 | +1.42 |
| B1 74 | -8.17 | -9.14 | -8.86 | -8.59 |
| f0 74 | -6.32 | -7.30 | -6.96 | -6.71 |
| f1 74 | -9.33 | -10.97 | -10.50 | -10.04 |

All sampled population blocks gave positive attachment costs for 73
and negative for 74. **Do not interpret the decimals as precision.**
For f1 site 74 one block supplied up to 78% of the mass and half-block
estimates differed by up to 3.15 kT. The original non-resampled estimate
without phases was -6.38 there. Even f0 site 73 had a block supplying
30%. Missing rare states can change the estimates. The consistent sign
pattern suggests testing adjacent-pair attachment; it is not a measured
activation barrier, and the two rows cannot simply be added.

```bash
mc=/vast/xvg/crystal-inductive/mc
root=$mc/field-crossing-1/6IZY
for w in 0.75 1; do
  for field in 4101 4102 4103 4104; do
    python tools/inductive/field_assembly.py "$root" target/release \
      "$mc/phase-terrace-6-8um-12k-w$w-$field" --sizes 72 --bodies 200 \
      --um 12.5 --sweeps 12000 --jobs 9 --dock 0.6 --repeat 0.9 \
      --phase-field-seed "$field" --phase-width "$w"
  done
done
python tools/inductive/phase_site.py "$root" target/release/crystal-probe \
  "$mc/phase-site-6-1" --jobs 24
python tools/inductive/phase_site.py "$root" target/release/crystal-probe \
  "$mc/phase-site-6-smc-1" --jobs 24 --resample --blocks 16 --samples 3000 \
  --anneal 48 --seed 830000
```

## Joint terrace proposals: 6IZY +6

**No copied pair was accepted.** In 27 closed half-layer runs, only 226 of
170,316 copied pairs (0.13%) passed geometry and support checks; all 226
failed the joint Metropolis gate. The remaining single-body repeat attempts
accepted 30 of 509,235 copies. These are proposal counts, not independent
growth trials. Uniform two-body redraws are not counted as copies.

The move copies one observed spectator transform to both ends of an adjacent
contact, without using the target crystal or adding an energy term. See
`formal/README.md` for the joint density and proof scope. `pair_attempts`
counts all pair selections; `pair_draws`, `pair_valid` and `pair_accepted`
track the copied branch only.

Replace 25% of repeat attempts, keeping the number of attempted moves per
sweep fixed. Compare to the first 500 sweeps of the archived 12k controls,
checking identical starting poses. Six starts per base chemistry (three
seeds each at FK probability 0 and 0.2); three per chemistry with phase
field 4101, width 0.5, FK off. Means below are control / paired schedule.
New edges are registered pairs absent at sweep zero.

| Model | Registered size | Terrace occupancy | New edges | Valid / copied pairs |
|---|---:|---:|---:|---:|
| B1 | 67.50 / 69.33 | 4.83 / 6.67 | 5.50 / 2.50 | 66 / 36552 |
| f0 | 71.33 / 72.00 | 7.67 / 8.00 | 0 / 0 | 24 / 36650 |
| f1 | 72.00 / 72.00 | 8.00 / 8.00 | 1.33 / 0 | 59 / 36238 |
| B1 + phase | 71.67 / 72.00 | 8.00 / 8.00 | 0 / 1 | 35 / 20370 |
| f0 + phase | 72.00 / 72.00 | 8.00 / 8.00 | 0 / 0 | 14 / 20245 |
| f1 + phase | 73.67 / 72.00 | 9.67 / 8.00 | 4 / 0 | 28 / 20261 |

No complete registered layer in either schedule. Differences cannot be
credited to successful paired copies: the schedules also differ in uniform
redraws, single-body opportunities and random streams. This short pilot
diagnoses a proposal problem, not the equilibrium stability of a terrace.
In particular, a dispersed pair usually has only the uniform `u/V²` reverse
density, while the forward draw concentrates both molecules near a template.

```bash
mc=/vast/xvg/crystal-inductive/mc
python tools/inductive/field_assembly.py "$mc/field-crossing-1/6IZY" target/release \
  "$mc/pair-terrace-6-8um-500" --sizes 72 --bodies 200 --um 12.5 \
  --sweeps 500 --jobs 9 --dock 0.6 --repeat 0.9 --pair-fraction 0.25
# For the phase arm append --phase-field-seed 4101 and suffix the output with -4101.
```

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
