# Leak-free test of the universal chemistry model, and what actually transfers

Status 2026-12-03, branch `inductive-operator` (from `morphometric-solvation` @ 4b6fdb2).
Code: `tools/inductive/`. Data and runs: `/vast/xvg/crystal-inductive/`.
This note follows section 9 of `chemistry-gap-and-ml-handoff.md`.

## Summary

Sections 1-7: audit of the shipped model and the leak-free benchmark. Sections 8-12: tests of
rigid shape and entropy. Sections 13-14: tests on the whole PDB.

1. `chemistry-model-universal.json` does not generalise. It is a lookup table of
   per-structure embeddings fitted to each structure's own contacts (section 1).
2. Rigid monomers taken from a crystal carry that crystal's lattice in their side chains.
   A contact from another form of the same protein, rebuilt rigidly, keeps a median 39% of
   its interface (section 4).
3. What transfers across proteins and crystal forms at the atomic level is geometric:
   contacts form on protruding surface; atom identity adds about 0.01 AUROC (section 5).
4. Rigid shape with an entropy-like score does not select the crystal. At the pair level,
   overlap-maximising poses outrank 95% of true contacts at every shape resolution and
   depletant size (sections 9, 11). At the lattice level, denser packings than the observed
   one are common, and neither density, many-body depletion, cell-model free volume nor any
   combination of them picks it (sections 10, 12).
5. Rigid shape does explain the population: dense packing of real protein shapes prefers
   P 21 21 21 and P 21, as observed, and observed lattices are good but not optimal packings
   (section 10).
6. Water-scale many-body depletion ranks the observed lattice better than density does, but
   does not single it out: with searched packings allowed the same 0.6 A overlap as the
   deposited own-form lattice, 6.6% of them return more excluded volume at 1.4 A and 20% are
   denser (section 12).
7. Across the PDB, a protein's crystal forms do not saturate with the number of studies, and
   which form appears tracks the conditions (section 13).
8. Polymer-grown forms are denser than salt-grown forms of the same protein by 5 points of
   solvent content, with the dose response of an excluded polymer; salt-grown forms have
   more intimate, more apolar contacts, fewer salt bridges and more like-charge pairs
   (sections 13, 14). Net charge at the crystallisation pH has no detectable effect on
   density (section 13).

Working picture: rigid shape and entropy define a large, nearly degenerate family of
acceptable lattices; solution conditions choose the member, by lattice-scale compaction
under polymer and by atom-scale apolar contact under salt.

## 1. Audit of the universal model

`train_chemistry_model.py` trains `(cos_u, cos_v, cos_activity)` separately for every
structure on its own native contacts (`family_groups` covers all 30, both splits), then stores
each result as an anchor (`universal_g_anchors`, `universal_alpha`) keyed by a 19-number
monomer descriptor. The per-anchor basis has 358 columns with ridge 1e-7, and the descriptor
kernel (sigma 0.25) is inverted exactly, so a monomer retrieves its own embeddings. The only
quantity fitted on the training split alone is an activity correction clipped to +-0.009.

Anchor knockout (`audit_anchor_knockout.py`): mean raw `S_cos` of native contacts with
>= 100 buried pairs, over the 30 structures.

| model | train (18) | held-out (12) |
|---|---:|---:|
| shipped | +2.87 | +3.13 |
| own anchor removed | -2.35 | -2.39 |
| protein family removed | -1.21 | -1.26 |

For the five non-HEWL held-out families the kernel weight to any other anchor is 1e-21 to
1e-62; with the family removed no atom receives a learned embedding. The two held-out
structures that stay positive without their own anchor (3NIR +1.02, 7DER +0.97) each have a
second crystal of the same protein in the table (1EJG, 9RZL).

`morph-mc`, same settings as nuc-350..361, own anchor removed, 256 monomers
(`/vast/xvg/crystal-inductive/mc/knockout-self`): 1-7 contacts in every run after 66k-200k
sweeps (three runs complete at 200k), against 250-900 in the shipped runs.

Two further sources of in-sample information:
- `crystal_repair_coordinates` (`extract_pdb_benchmark.py`) moves each monomer's surface atoms
  until its own lattice fits with zero overlap at a 0.042 A gap. The runtime rewards tight
  packing (`n_tight`, `n_core`), which only the native lattice can reach.
- The split is not by protein: 6 of the 12 held-out structures are HEWL, 4 of them in the
  tetragonal form that is also in the training split.

The trainer currently cannot be imported: it loads `observe_growth.py`, which reads
`/home/xvg/.claude/jobs/e2574099/tmp/monomer_native_poses.json` (deleted).

## 2. Data

`harvest_pdb.py`, `annotate_assembly.py`, `polymorph_search.py`:

| set | selection | entries |
|---|---|---:|
| main | X-ray <= 1.6 A, one protein chain in the asymmetric unit, 50-300 residues, one representative per 30% sequence-identity cluster | 3,058 found, 2,340 processed |
| main, monomers | all annotated biological assemblies contain one chain | 1,745 |
| polymorphs | same sequence, >= 2 space groups, <= 1.8 A | 589 proteins / 1,313 entries found; 730 processed; 176 proteins with >= 2 usable monomeric forms |

Entries are dropped for cofactors, ligands above 20 heavy atoms, more than 2 non-standard
residues, or below 97% of expected heavy atoms. Coordinates are as deposited. Train,
validation and test are split by 30% cluster (1429 / 157 / 159 monomers).

## 3. Three artifacts found on the way

Each produced a plausible-looking result first.

| artifact | symptom | check |
|---|---|---|
| Homo-oligomers on crystallographic axes (25% of Z'=1 entries) | native "contacts" enriched in Phe/Met/Ile/Leu; sulfur-sulfur pairs +2.9 log2 odds | assembly annotation |
| Rigid decoys land on protruding charged groups | atom-type model reaches 0.71 AUROC against burial-matched decoys | `surface_reference.py`: natives are within +-0.18 log2 units of the accessible surface for every residue type; decoys are -0.2 to -0.33 for Phe/Ile/Leu/Val |
| Lattice imprint in coordinates | burial alone separates natives from area-anchored, burial-refined rigid decoys at 0.74 AUROC (48 monomers) | section 4 |

On a 949-structure snapshot (oligomers included, first-generation decoys) the pose-level
model ladder scored, against burial-matched decoys on unseen clusters: burial 0.56, atom type
0.71, environment MLP 0.83, GNN 0.86. These numbers reflect the artifacts above and are not a
measure of crystal-contact prediction. The pose-level ladder was not rerun on the full set.

## 4. Lattice imprint in the monomer conformation

`imprint.py`, 176 proteins. Each contact of form B is rebuilt from two rigid copies of the
form-A monomer superposed on B, then retracted along the centre-of-mass axis until no atom
pair overlaps by more than 0.6 A.

| contacts | n | clash-free as transplanted | median retraction | median burial retained |
|---|---:|---:|---:|---:|
| not present in form A | 1,383 | 24% | 1.2 A | 39% |
| same, C-alpha RMSD <= 0.5 A | 342 | 33% | 0.6 A | 52% |
| present in both forms | 209 | 57% | 0.0 A | 87% |

13% of contacts are shared between two forms of a protein. Median heavy-atom RMSD between
forms is 1.18 A (C-alpha 0.67 A).

## 5. What transfers: where contacts form

`where.py`. Task: among solvent-exposed atoms (> 2 A^2), which lie in a crystal contact
(40% do). No decoys. Test on 159 unseen sequence clusters; mean per-protein AUROC, standard
error 0.003-0.005.

| predictor | AUROC |
|---|---:|
| atom type only (168 residue:atom types) | 0.573 |
| exposed area | 0.585 |
| protrusion, one feature (asymmetry of the 12 A neighbourhood) | 0.665 |
| local geometry, no chemical identity (MLP) | 0.685 |
| geometry + atom type (MLP) | 0.695 |
| GNN on the 5 A atom graph | 0.706 |
| GNN, 0.5 A coordinate noise in training | 0.705 |

Cross-form test (39 proteins from validation/test clusters with >= 2 forms). The model sees
only the monomer from form A.

| predictor | A's own contacts | B's contacts | B's contacts among atoms not in A's |
|---|---:|---:|---:|
| protrusion | 0.682 | 0.678 | 0.689 |
| atom type | 0.567 | 0.564 | 0.565 |
| geometry MLP | 0.687 | 0.680 | 0.690 |
| GNN | 0.697 | 0.689 | 0.701 |

Scores are the same on a lattice the coordinates never saw, so this signal is not imprint.

Patch reuse between forms (176 proteins, 430 ordered pairs, exposed atoms):

| quantity | value |
|---|---:|
| P(atom in B's contacts) | 0.352 |
| P(atom in B's contacts given in A's contacts) | 0.525 |
| overlap observed | 0.190 |
| overlap expected, independent | 0.133 |
| overlap expected, independent within protrusion x area strata | 0.151 |

Protrusion and area account for about a third of the excess overlap. Shared contact poses
(13% of contacts) contribute to the rest; this was not separated.

## 6. Consequences for the campaign

- The 23/30 nucleation result is a fit, not a prediction. It shows the Hamiltonian form and
  sampler can hold a known lattice together once per-atom embeddings are fitted to it.
- A pairwise surface-chemistry operator is unlikely to be the missing piece. Contact
  composition is close to the surface average and atom identity barely helps locate contacts.
- Rigid crystal-conformation monomers overstate specificity. A predictive model needs either
  side-chain flexibility at interfaces or a scoring tolerant of 1 A misfit.
- Open and testable with the same data: whether lattice-level constraints (few contacts must
  generate a connected 3D lattice of a common space group at realistic solvent content)
  select the observed packing among alternatives built on protruding patches.

## 7. Reproduce

```
P=/vast/xvg/venvs/crystal-ml/bin/python; T=tools/inductive; D=/vast/xvg/crystal-inductive/data
$P $T/audit_anchor_knockout.py --write-models /vast/xvg/crystal-inductive/knockout
$P $T/run_mc.py launch --preset heldout12 --model '/vast/xvg/crystal-inductive/knockout/universal-minus-self-{tag}.json' --out-root /vast/xvg/crystal-inductive/mc/knockout-self
$P $T/harvest_pdb.py search --out $D/ids.json
$P $T/harvest_pdb.py download --ids $D/ids.json --out $D/v1
$P $T/harvest_pdb.py process --ids $D/ids.json --out $D/v1 --jobs 96
$P $T/polymorph_search.py $D/polymorphs.json          # then download/process into $D/poly
$P $T/annotate_assembly.py $D/ids.json $D/polymorphs.json --out $D/assembly.json
$P $T/where.py build --npz $D/v1/npz --assembly $D/assembly.json --out $D/v1/where.pt
bash $T/run_where.sh $D/v1/where.pt /vast/xvg/crystal-inductive/runs/where
$P $T/where.py cross --poly $D/polymorphs.json --npz $D/poly/npz --assembly $D/assembly.json --out $D/poly/cross.json --model /vast/xvg/crystal-inductive/runs/where/gnn/model.pt
$P $T/imprint.py --poly $D/polymorphs.json --npz $D/poly/npz --assembly $D/assembly.json --out $D/poly/imprint.json
```

Result files: `$D/poly/cross.json`, `$D/poly/imprint.json`, `$D/snapmono/surface_reference.json`,
`/vast/xvg/crystal-inductive/knockout/audit.json`, `/vast/xvg/crystal-inductive/runs/where/*/result.json`.
`export_model.py` writes a per-monomer chemistry model from a pose-level operator; it is
untested in `morph-mc` because no pose-level operator passed the controls in section 3.

## 8. Is rigid shape plus entropy predictive? First cross-form test

`crossform.py` with the parameter-free burial score (buried pair weight, the proxy for the
hard-sphere solvent entropy gain; `--npz $D/polymono/npz --only-split all`). 136 proteins,
285 ordered form pairs. Contacts are ranked against the rigid decoys of the same conformer.

| contacts scored on conformer A | AUROC vs rigid decoys | mean burial |
|---|---:|---:|
| form A's own contacts | 0.647 +- 0.011 | 175 |
| form B's contacts, transplanted | 0.425 +- 0.014 | 103 |

Of 1,105 form-B contacts not shared with form A, 523 were dropped because they needed more
than 2 A of retraction or kept less than 40 units of burial, so 0.425 is an upper estimate.
With an independent conformation, the true contacts of another lattice bury less than
the burial-refined rigid decoys (not less than unrefined random touches; see section 9). Limits: contact level, not lattice level; burial is a proxy and
omits the rotational/translational entropy of the bound basin; decoys come from a weak
burial optimiser, which favours natives in both rows.

## 9. Alpha-shape sweep: rigid shape at varying resolution

`alpha_shape_test.py`, `alpha_shape_summary.py`. Conformer A is replaced by its alpha-closed
solid (region a probe of radius alpha cannot enter; alpha = 0 is the van der Waals union),
stored as a signed-distance grid (0.8 A). Every pose is slid along the centre-of-mass axis to
touching and scored by buried surface within 2.8 A. No contact is dropped and nothing is
fitted. 173 proteins, 340 ordered form pairs, 1,255 own-form and 1,122 other-form contacts.
AUROC is the mean over proteins.

| alpha (A) | own form vs random touch | other form vs random touch | own form vs burial-optimised | other form vs burial-optimised |
|---:|---:|---:|---:|---:|
| 0 | 0.924 | 0.641 | 0.436 | 0.053 |
| 1.4 | 0.871 | 0.645 | 0.332 | 0.052 |
| 3 | 0.861 | 0.643 | 0.250 | 0.051 |
| 6 | 0.796 | 0.639 | 0.132 | 0.044 |
| 12 | 0.752 | 0.641 | 0.081 | 0.036 |

Standard errors 0.005-0.014. Mean buried surface at alpha = 0 (A^2-like units): own form
276, other form 122, random touch 85, burial-optimised 278.

- Other-form contacts beat random touches at 0.64, independent of alpha. The part of rigid
  shape that predicts an unseen lattice is already present in the near-convex solid;
  atomic surface detail adds nothing to it.
- The own-form advantage falls with alpha (0.92 to 0.75) but does not vanish. Alpha closing
  fills concavities and leaves protruding side chains intact, so it does not remove all of
  the imprint.
- Maximal burial is not the rule. Burial-optimised rigid poses bury more than twice what
  other-form contacts do and outrank 95% of them at every alpha; they also outrank most
  own-form contacts once detail is removed.
- Pairs with heavy-atom RMSD <= 0.8 A (33 proteins): other form vs random 0.70-0.72, vs
  burial-optimised 0.06-0.11. Same pattern.

Limits: pair level only, one pair of forms per protein, buried surface as the entropy proxy,
decoy optimiser is a short greedy search (stronger search would lower the last two columns).

```
$P $T/select_monomers.py $D/poly/npz $D/assembly.json $D/polymono/npz
$P $T/alpha_shape_test.py --poly $D/polymorphs.json --npz $D/polymono/npz --out $D/alpha/s0.json --max-groups 400 --shard 0/2
$P $T/alpha_shape_test.py --poly $D/polymorphs.json --npz $D/polymono/npz --out $D/alpha/s1.json --max-groups 400 --shard 1/2 --device cuda:1
$P $T/alpha_shape_summary.py $D/alpha/all.json $D/alpha/s0.json $D/alpha/s1.json
```

## 10. Lattice level: does dense packing of the rigid shape select the crystal?

`lattice_test.py`, `lattice_summary.py`, `run_lattice.sh`. The conformer of form A is replaced
by its alpha-closed solid. For 10 common space groups plus the groups of forms A and B, 1,024
random packings with one molecule per asymmetric unit are compressed by gradient descent on
log(cell volume) with an overlap penalty, then rescaled until the solids just touch. The
observed lattices go through the same code: "expanded" (uniform cell scaling until
overlap-free) and "relaxed" (same optimiser, one-tenth step size, started from the observed
lattice). "Own form" is the lattice the conformer came from; "other form" is form B's lattice
with conformer A superposed. 175 proteins, 345 conformers, about 3,580 searches per alpha.
Means over proteins; standard errors 0.002-0.03.

| | alpha 6, own | alpha 6, other | alpha 1.4, own | alpha 1.4, other |
|---|---:|---:|---:|---:|
| overlap of the solid in the deposited cell (A) | 2.6 | 3.3 | 0.6 | 1.9 |
| packing fraction, deposited cell | 0.643 | 0.640 | 0.526 | 0.528 |
| packing fraction, expanded | 0.461 | 0.422 | 0.419 | 0.359 |
| packing fraction, relaxed | 0.524 | 0.492 | 0.433 | 0.397 |
| observed contacts kept by relaxation | 0.62 | 0.53 | 0.75 | 0.59 |
| searched packings: median / best packing fraction | 0.55 / 0.72 | | 0.39 / 0.60 | |
| searched packings denser than deposited cell | 0.19 | 0.21 | 0.10 | 0.11 |
| searched packings denser than relaxed observed | 0.57 | 0.67 | 0.34 | 0.46 |
| searched packings with more buried surface than relaxed observed (same group) | 0.44 | 0.59 | 0.24 | 0.34 |
| observed lattice 3D-connected after expansion | 0.52 | 0.35 | 0.67 | 0.41 |
| searched packings 3D-connected | 0.87 | | 0.45 | |
| search reproduced the observed lattice (>= 75% of contacts) | 0.16 | 0.11 | 0.17 | 0.14 |
| when reproduced: searched packings denser than it | 0.31 | 0.28 | 0.37 | 0.37 |

Space group with the densest searched packing, per conformer:

| | alpha 6 | alpha 1.4 | observed (own form) |
|---|---:|---:|---:|
| P 21 21 21 | 58% | 53% | 29% |
| P 1 21 1 | 33% | 29% | 16% |
| P 1 | 4% | 12% | 3% |
| each of the other seven | <= 1% | <= 2% | 2-10% |
| densest group equals the observed group | 20-24% | 23% | (always P 21 21 21: 29%) |

- Density reproduces the population preference for P 21 21 21 and P 21 from shape alone, an
  extension of the Wukovitz-Yeates argument to real protein shapes. It carries no
  per-protein information: P(densest = P 21 21 21 | observed P 21 21 21) is 0.52-0.59, the
  same as the unconditional rate, and picking the densest group is worse than always
  answering P 21 21 21.
- Density does not select the lattice. Observed lattices are good packings but not the best:
  with the more faithful alpha 1.4 solid, the own-form lattice at its deposited cell is denser
  than 90% of searched packings, yet the best searched packing reaches 0.60 against 0.53.
  Where the search reproduced the observed lattice, 28-37% of searched packings were denser.
- The other-form lattice, the imprint-free case, is an ordinary local optimum: after
  relaxation 46-67% of searched packings are denser and it keeps 53-59% of its contacts.
- Buried surface per molecule does no better (24-59% of searched packings bury more).
- Connectivity (rank of the translation lattice generated by the contacts) is not selective
  at alpha 6, where 87% of searched packings are 3D-connected.

Limits. The search is 1,024 gradient descents per group and reproduces the observed lattice
in only 11-17% of cases, so "denser packings exist" is established but the true density
maximum is not. Uniform cell scaling is a crude way to remove overlap and penalises the
observed lattices (9-16% scale for 0.6-3.3 A of overlap); the deposited-cell row bounds the
effect from the other side. One molecule per asymmetric unit only. Packing fraction stands
in for entropy; free volume at fixed density was not computed. 88 (alpha 6) and 303
(alpha 1.4) degenerate P 1 cells with packing fraction above 0.85 were dropped.

"Flexicles" (Schoenhoefer and Glotzer, PNAS 2025) were considered as a coarse model and set
aside: they are vesicles filled with self-propelled rods, an active-matter system showing
motility-induced phase separation, with no equilibrium analogue here.

```
bash $T/run_lattice.sh $D $D/lattice/a6 6 6
bash $T/run_lattice.sh $D $D/lattice/a1p4 1.4 6
$P $T/lattice_summary.py $D/lattice/a6-result.json $D/lattice/a6/s[0-9]*.json
$P $T/lattice_summary.py $D/lattice/a1p4-result.json $D/lattice/a1p4/s[0-9]*.json
```

## 11. Pair test with a depletant-sized interaction range

An alpha-closed solid with probe radius alpha is the surface seen by a depletant of that
radius, so section 9 can be read as a depletant-size sweep, except that the interaction range
was fixed at 2.8 A. `alpha_shape_test.py --depletant` sets the range to 2*alpha. Same 173
proteins and contacts as section 9.

| alpha (A) | range (A) | own form vs random touch | other form vs random touch | own form vs burial-optimised | other form vs burial-optimised |
|---:|---:|---:|---:|---:|---:|
| 1.4 | 2.8 | 0.870 | 0.645 | 0.332 | 0.051 |
| 3 | 6 | 0.847 | 0.669 | 0.184 | 0.050 |
| 6 | 12 | 0.775 | 0.661 | 0.081 | 0.037 |
| 12 | 24 | 0.703 | 0.627 | 0.050 | 0.035 |

Matching the range to the depletant changes nothing: other-form contacts stay at 0.63-0.67
against random touches and below 95% of overlap-maximising poses at every size. The
solvent/depletant excluded-volume term alone does not select crystal contacts at any length
scale tested.

```
$P $T/alpha_shape_test.py --poly $D/polymorphs.json --npz $D/polymono/npz --out $D/alpha-dep/s0.json --max-groups 400 --shard 0/2 --alphas 1.4,3,6,12 --depletant
$P $T/alpha_shape_test.py --poly $D/polymorphs.json --npz $D/polymono/npz --out $D/alpha-dep/s1.json --max-groups 400 --shard 1/2 --alphas 1.4,3,6,12 --depletant --device cuda:1
$P $T/alpha_shape_summary.py $D/alpha-dep/all.json $D/alpha-dep/s0.json $D/alpha-dep/s1.json
```

## 12. Many-body depletion at the lattice level

Depletion is not pairwise: in a lattice the exclusion shells of several neighbours overlap,
and a large depletant is shut out of the crystal altogether. `lattice_test.py --radii`
measures, for each lattice and depletant radius r, the fraction of an isolated molecule's
excluded volume that the crystal returns to the depletant, from the depletant-accessible
volume of the whole cell (all multiple overlaps included). Shape: alpha 1.4 solid. 175
proteins, 345 conformers, 1,024 searched packings per group
(`$D/lattice/a1p4d`, `depletion_summary.py`).

| depletant radius (A) | 1.4 | 3 | 6 | 12 |
|---|---:|---:|---:|---:|
| correlation of gain with packing fraction, searched packings | 0.27 | 0.81 | 0.97 | 0.97 |
| own form, deposited cell: searched packings with larger gain | 1.8% | 1.4% | 6.6% | 9.5% |
| other form, deposited cell: searched packings with larger gain | 2.0% | 2.3% | 8.0% | 10.9% |
| own form, relaxed to hard contact: searched with larger gain | 31% | 24% | 30% | 33% |
| other form, relaxed to hard contact: searched with larger gain | 40% | 36% | 43% | 45% |
| group with the largest gain is the observed group (own / other) | 11% / 9% | 21% / 23% | 20% / 25% | 20% / 25% |

- For depletants of 6 A and above the many-body gain is packing fraction under another name
  (the depletant cannot enter the crystal), so section 10 already covers that regime.
- At water and small-cosolute scale (1.4-3 A) it is a different quantity, and there the
  observed lattices in their deposited cells are exceptional: fewer than 2.5% of searched
  packings return more excluded volume, for the own form and the other form alike.
- That advantage is not available to a rigid hard shape. The deposited lattices overlap the
  solid by 0.6 A (own form) and 1.9 A (other form); once pushed to hard contact they fall to
  the 24-40% range. So real lattices reach an unusually large solvent-entropy gain by sub-A
  to A-scale mutual adaptation of the surfaces.
- The comparison in the deposited cell is not yet fair to the searched packings, which were
  held at hard contact. `--soft` re-evaluates them at the overlap of the deposited own-form
  lattice; on one protein (lysozyme) the own-form lattice stays in the top 2% at 1.4 A and
  the top 10% at 3 A. The full-set control, with a four-times larger search and the
  cell-model free volume (`--fv-eps`), is running on the MI355X nodes of lux.

Free volume (`--fv-eps 0.02`): fraction of rigid moves of one molecule (translation up to
3 A, libration up to 10 degrees, neighbours fixed) that stay overlap-free after a 2% linear
expansion from contact. Among searched packings it falls with packing fraction and with the
number of contacts (correlation about -0.6 on lysozyme), so it opposes the depletion term as
expected. Full-set numbers pending.

Machines without the shared filesystem rebuild the inputs with
`tools/inductive/bootstrap_polymorph_data.sh DATA_DIR PYTHON JOBS` (manifests of PDB ids in
`tools/inductive/manifests/`; regeneration reproduces the stored coordinates and contacts).

**Equal-overlap control and larger search (lux, 4,096 starts per group, `--soft --fv-eps 0.02`).**
Searched packings compressed to the overlap of the deposited own-form lattice (0.58 A on
average), compared with that lattice in its deposited cell:

| depletant radius (A) | 1.4 | 3 | 6 | 12 |
|---|---:|---:|---:|---:|
| searched at hard contact with larger gain (the unfair comparison above) | 1.9% | 1.5% | 6.6% | 9.5% |
| searched at equal overlap with larger gain | 6.6% | 9.7% | 16.7% | 19.4% |
| own-form lattice beats every searched packing | 0.3% | 1.1% | 0.6% | 0.6% |

At equal overlap 19.6% of searched packings are denser than the deposited cell. So about
two thirds of the apparent advantage was the overlap. What remains is real: the own-form
lattice is in the top 7% by water-scale gain against the top 20% by density, i.e. the
water-scale term discriminates about three times better. It still does not identify the
lattice, and the own-form case includes the conformer's imprint, so 7% is a lower bound on
the competition a truly independent shape would face. The control was not run for the other
form, whose 1.9 A overlap is mismatch, not softness.

Free volume on the full set (accepted fraction of rigid moves after 2% expansion): relaxed
own-form lattice 0.15, other form 0.23, searched packings 0.37 (median); 79% and 69% of
searched packings have more free volume, and 19-21% beat the relaxed observed lattice on
both water-scale gain and free volume. Observed lattices are tightly caged, and no weighting
of depletion gain against free volume selects them at hard contact. The larger search
reproduces the own-form lattice for 24-28% of conformers (17% with 1,024 starts) and leaves
every ranking above unchanged within error.

## 13. Family, not member: three tests on the whole PDB

Hypothesis: rigid shape and entropy fix a large, nearly degenerate family of acceptable
lattices for a protein; the member that nucleates is chosen by weak, condition-dependent
terms. `pdb_forms.py`, `pdb_forms_analysis.py`, `pdb_forms_robustness.py`; data in
`/vast/xvg/crystal-inductive/pdbforms`. All X-ray entries at 3.0 A or better with one protein
entity: 144,888 entries, 56,598 proteins (100% sequence-identity clusters), 78,970 crystal
forms (same space group, cell within 4% and 3 degrees). A study is a primary citation.
Precipitant class from the free-text conditions (parsed for 139,564 entries): polymer = PEG
of 1,000 Da or more at 8% or more, salt = 1 M or more, small PEG, organic, other. Every
comparison is within one protein.

**Degeneracy.** Forms do not saturate with the number of independent studies.

| studies of the protein | proteins | forms seen | space groups seen | estimated total forms (Chao2) |
|---|---:|---:|---:|---:|
| 2 | 5,784 | 1.9 | 1.7 | 2.5 |
| 5-9 | 1,082 | 3.8 | 2.8 | 7.9 |
| 10-19 | 359 | 6.4 | 4.0 | 20 |
| 20-49 | 167 | 11.1 | 5.9 | 39 |
| 50 or more | 41 | 15.8 | 6.3 | 53 |

For the 208 proteins with 20 or more studies, m random studies find 1.2, 2.5, 4.6, 6.0 and
8.3 forms for m = 1, 3, 8, 12 and 20. About two thirds of all forms were reported by a
single study. Cell changes from ligands or dehydration inflate the form count; the
space-group column is the conservative version and does not saturate either.

**Conditions select.** Two crystals of one protein from different studies share a form:

| pairs | same form |
|---|---:|
| same precipitant class | 0.38 |
| different class | 0.14 |
| pH within 0.5 | 0.41 |
| pH differing by 1.5 or more | 0.19 |
| same class and pH within 0.5 | 0.45 |
| different class and pH differing by 1.5 or more | 0.12 |

(1,320, 1,654 and 492 proteins; all sign tests p < 1e-10.) Studies are not fully
independent because laboratories reuse published recipes; that reuse is itself evidence
that the recipe sets the form. Class alone is a weak predictor: the most common form among
other studies with the same class is right 46.5% of the time against 44.7% for the most
common form overall.

**Depletion fingerprint.** Forms grown from polymer are denser than forms of the same
protein grown from salt.

| solvent fraction, within protein | difference | proteins |
|---|---:|---:|
| polymer minus salt | -0.053 [-0.058, -0.048] | 1,678 (denser in polymer for 67%) |
| same number of chains in the asymmetric unit | -0.054 | 873 |
| resolution 2.0 A or better | -0.048 | 723 |
| no non-polymer ligands | -0.041 | 148 |
| forms defined by space group only | -0.058 | 1,357 |
| chain under 150 residues / 300 or more | -0.044 / -0.066 | 365 / 542 |
| polymer minus small PEG | -0.019 | 613 |
| small PEG minus salt | -0.041 | 226 |

- Dose response within the polymer class: -0.0020 [-0.0023, -0.0016] solvent fraction per
  percent PEG (3,662 proteins). No dependence on PEG molecular weight (+0.004 per decade,
  interval includes zero) and none on salt molarity within the salt class.
- The same form grown both ways has the same cell volume (-0.2%, 330 forms, not
  significant). The effect is selection among lattices, not compression of one lattice.
- This is what an excluded polymer does: its osmotic pressure rewards lattices with less
  volume per molecule, in proportion to concentration and, in the semidilute regime,
  independent of chain length, and more strongly for larger proteins. Salt enters the
  crystal and exerts no such pressure. The bias is worth roughly half a kT per molecule
  (assuming about 0.5 MPa for 20% PEG, a figure quoted from memory, and the observed 5,000
  A^3 volume difference for a 20 kDa protein): small, but enough to choose among
  near-degenerate lattices and multiplied by the size of a nucleus.

Not yet excluded: polymer and salt screens differ in pH and additives, which could
contribute; the parser assigns "other" to 28% of entries; reported conditions are often
incomplete.

**How strong is the polymer bias?** `pdb_forms_response.py`. If the forms of a protein were
drawn with weight exp(-Pi V / kT) per molecule on top of the spread seen among its salt-grown
forms, linear response would give a shift of -Pi Var(V) / kT. For the 339 proteins with two or
more salt-grown forms and a polymer-grown form (relative spread of volume per chain among
salt forms 19%, Pi about 0.7 MPa from an empirical PEG fit quoted from memory), that
prediction is -168,000 A^3 per chain against an observed -10,300 A^3: the observed shift is
6% [4%, 12%] of it. The polymer pressure is therefore a modest bias, not the dominant
selector. Either the polymer is far from fully excluded (chains enter solvent channels wider
than their blob size), or, more likely, the spread among forms reflects other
condition-dependent terms much larger than kT and is not a thermal ensemble. Both readings
agree with the hypothesis that conditions as a whole, not one entropic term, pick the member.

## 14. How conditions choose: contacts of polymer-grown and salt-grown forms

`condition_contacts.py` (data in `/vast/xvg/crystal-inductive/condcontacts`). 344 proteins
with a polymer-grown and a salt-grown form, each with one chain in the asymmetric unit and
resolution 2.5 A or better (844 structures). Crystal contacts are heavy-atom pairs within
4 A between symmetry mates. Differences are polymer minus salt within protein, 95% bootstrap
intervals.

| per protein | polymer | salt | difference |
|---|---:|---:|---:|
| solvent fraction | 0.457 | 0.518 | -0.062 [-0.074, -0.049] |
| neighbouring molecules | 5.03 | 4.81 | +0.22 [+0.02, +0.41] |
| contact atoms per 100 atoms | 8.48 | 9.30 | -0.82 [-1.23, -0.38] |
| atom pairs within 4 A per 100 atoms | 8.95 | 9.91 | -0.96 [-1.45, -0.46] |
| carbon/sulfur share of contact atoms | 0.590 | 0.604 | -0.014 [-0.019, -0.009] |
| apolar-apolar share of contact pairs | 0.241 | 0.259 | -0.018 [-0.026, -0.010] |
| salt bridges per 100 residues | 2.26 | 2.04 | +0.22 [-0.01, +0.45] |
| like-charge pairs per 100 residues | 0.86 | 1.06 | -0.20 [-0.38, -0.03] |

Residues over-represented in contacts of one class relative to the other (log2, intervals
excluding zero): Asp +0.15 and Lys +0.15 in polymer; Phe -0.22, Val -0.18, Ile -0.15,
Leu -0.09 (i.e. in salt). pH and net charge do not differ between the classes.

- Polymer-grown lattices are denser but touch less: more neighbours, fewer atoms in direct
  contact. The compaction acts at the scale of the lattice, not of the atomic interface, as
  expected from the pressure of an excluded polymer.
- Salt-grown lattices are looser but their contacts are more intimate and more apolar, with
  fewer salt bridges and more like-charge pairs: salting-out plus charge screening.
- So the two kinds of condition select lattices by different physics, and "geometric
  complementarity" means different things in each: lattice-scale packing under polymer,
  atom-scale apolar fit under salt.

**Link to the hard-shape search** (`lattice_by_condition.py`, alpha 1.4 run of section 12,
own-form lattices, conformers labelled by the condition class of their entry):

| fraction of searched packings that are | polymer-grown (112 proteins) | salt-grown (51) | difference |
|---|---:|---:|---:|
| denser than the relaxed observed lattice | 0.30 | 0.44 | -0.14 [-0.23, -0.05] |
| denser than the deposited cell | 0.09 | 0.14 | -0.05 [-0.12, +0.01] |
| larger 1.4 A depletion gain than deposited | 0.021 | 0.014 | +0.006 [-0.004, +0.016] |

Polymer-grown lattices sit nearer the dense end of the rigid-shape family than salt-grown
ones, as the depletion picture predicts; the water-scale gain does not depend on class.
This comparison is across proteins (ranks are normalised within each protein) and the
salt group is small.

**Net charge.** `pdb_forms_charge.py`. Within one protein, solvent fraction against the
absolute net charge per 100 residues at the crystallisation pH: slope +0.0009
[-0.0005, +0.0021] for polymer-grown forms (2,245 proteins), -0.0028 [-0.0069, +0.0011]
for salt-grown forms (481). The signs are those expected from screening, but neither
differs from zero and the largest effect allowed is about 0.3 points of solvent content
per unit of typical variation. Electrostatics shows up in which contacts form (salt
bridges, like-charge pairs), not in how dense the lattice is.

**Reading the condition back from the lattice.** `condition_readback.py`. Given the
polymer-grown and the salt-grown form of one protein in random order (495 pairs, 344
proteins, cross-validated by protein), a linear model says which is which with accuracy
0.67 from solvent content alone, 0.65 from the contact features without density, and 0.73
from both. The contact chemistry therefore carries information about the condition that is
independent of density.

## 15. Do the better searched lattices exist? Match against all known forms

`known_forms_match.py`, `lattice_test.py --save-cells` (lux, 4,096 starts per group, alpha
1.4, 346 conformers). The 175 test proteins have 2,132 known one-chain crystal forms in the
PDB (`manifests/known_forms.json`). A searched packing matches a known form if the space
group is the same and the cell has the same shape (axis lengths over the cube root of the
volume within 5%, angles within 4 degrees). "Other" forms were never used in any test here
(332 forms, 77 proteins). Decoys are known forms of unrelated proteins (21,362 tests).

| known form | share of all searched packings with its cell shape | share of the densest 10% | ratio |
|---|---:|---:|---:|
| own (339) | 0.43% | 0.50% | 1.2 |
| pair (339) | 0.44% | 0.53% | 1.2 |
| other, never used (332) | 0.35% | 0.62% +- 0.08% | 1.8 |
| decoy, other proteins | 0.32% | 0.24% +- 0.00% | 0.75 |

- Among the densest tenth of searched packings, the cell shapes of the protein's own known
  forms are 2.1 to 2.6 times as frequent as those of unrelated proteins; among all searched
  packings only 1.1 to 1.4 times. Dense packing moves toward the cells the protein really
  adopts and away from those it does not.
- When a known form is matched, 8% of searched packings are denser than the best match
  (11% for decoys) and 6-7% have a larger water-scale gain (7% for decoys).
- So some of the "better" lattices are real: the hard-shape family overlaps the set of
  lattices the protein assembles into, including forms not used to build the test.

Limits. Cell shape and space group are necessary, not sufficient: orientation and contacts
were not compared, and 87% of decoy cells are also matched by some packing. Part of the
enrichment may be generic (dense packings and real cells both have to be commensurate with
the molecule's dimensions). P 1 cells are compared without reduction. This run has one
more conformer than the two before it (346 against 345); not investigated.

## 16. Side-chain entropy frozen by a contact

`sidechain_entropy.py`, `sidechain_entropy_matched.py` (348 conformers, 175 proteins; 1,291
own-form contacts, 569 other-form contacts transferred onto the conformer, 55,680
burial-refined and 13,920 random rigid decoys). Estimate per pose: S = sum over residues of
s(type) * min(1, side-chain burial / 3), with s the number of side-chain dihedrals, or T*dS
of freezing in kcal/mol (Doig-Sternberg-style scale, values quoted from memory, unverified),
or dihedrals weighted by how unpacked the side chain is in the monomer. This is an upper
bound: it assumes every buried side chain freezes completely.

Size. An other-form contact (burial 104) would freeze 21 dihedrals, about 13 kcal/mol; an
own-form contact (burial 183) 28 dihedrals, about 18 kcal/mol. About 55% of burial is on
side-chain atoms and 25% on Lys/Arg/Glu/Gln/Met side chains, for every kind of pose.

Selection, at matched burial (decoys of the same conformer within 15%; real minus decoy):

| | own form | other form (imprint-free) |
|---|---:|---:|
| frozen dihedrals, vs burial-refined decoys | -2.6 [-3.4, -1.8] | -1.4 [-2.6, -0.1] |
| T*dS (kcal/mol), vs burial-refined decoys | -1.6 [-2.1, -1.1] | -0.9 [-1.6, -0.2] |
| decoys freezing more than the real contact | 0.59 | 0.55 |
| T*dS (kcal/mol), vs random touches | -1.1 [-1.8, -0.4] | -0.0 [-0.7, +0.6] |
| random touches freezing more | 0.59 | 0.50 |

- The cost is large in absolute terms but nearly proportional to burial, so it rescales
  burial and barely re-ranks poses.
- Real contacts freeze about 6% less than burial-refined decoys of the same size, and the
  same as random touches of the same size. Burial refinement drifts slightly onto flexible
  side chains; real contacts do not avoid them.
- Unmatched comparisons mislead: S per unit burial falls with interface size, so B - lambda*S
  at large lambda just ranks small interfaces first (other-form AUROC 0.26 -> 0.65 is this
  artifact; S per unit burial alone gives 0.45).

So this static estimate does not supply the missing term that suppresses large-interface
poses. Limit: it cannot see whether side chains really freeze; the direct measurement is
side-chain order (B-factors, missing atoms) at contacts versus the free surface.

## 17. Paired polymorph ranking on unseen sequence clusters

For two observed forms of one protein, score both under the polymer recipe, then
score both under the salt recipe. The target is the reported form for each recipe.
Unlike section 14's readback, the scorer gets one recipe at a time and need not
reverse its choice. This is a ranking test, not a measured free-energy difference.

`paired_rank.py` uses section 14's contacts, excluding representatives whose actual
class disagrees with the form label and proteins with ambiguous or missing 30%
clusters. 475 distinct-form pairs, 333 proteins, 301 sequence clusters. Five-fold
cross-validation by cluster; equal total weight per cluster in fitting and reporting.
The score is linear in lattice features times recipe features. Fit logistic regression
on score differences in both candidate orders with training-fold RMS scaling.
Intervals resample clusters of out-of-fold predictions 10,000 times without refitting.

| Lattice features | Conditions | Accuracy per recipe | Both recipes correct |
|---|---|---:|---:|
| All | None | 50.0% | 0.0% |
| Solvent fraction | Detailed | 65.7% | 65.7% |
| Geometry | Class | 69.8% | 69.8% |
| Geometry + chemistry | Class | 72.3% | 72.3% |
| Geometry | Detailed | 70.6% | 67.8% |
| Geometry + chemistry | Detailed | 71.1% | 64.6% |

Geometry adds neighbour count and contact-atom and contact-pair counts per atom to
solvent fraction. Chemistry adds carbon/sulfur and apolar-pair fractions, plus salt
bridges, like-charge pairs and short polar pairs per residue. Detailed adds PEG
percentage, salt molarity and pH to precipitant class (missing values: 0, 0, 7).

The detailed model beats density by 5.5 percentage points (paired 95% interval
+1.4 to +9.5), but chemistry over geometry adds only 0.6 (-2.4 to +3.5).
With class alone the chemistry gain is 2.5 (-0.8 to +5.8). Neither isolates a
reliable chemical advantage. The unconditioned score must average 50% by design.
With class alone the two targets are opposites, so this reduces to paired readback.
The benchmark uses deposited structures, not independent monomers or generated
lattices. It cannot show that a local Hamiltonian predicts nucleation, or that
the unobserved alternative cannot grow under the same conditions.

```
D=/vast/xvg/crystal-inductive
/vast/xvg/venvs/crystal-ml/bin/python tools/inductive/paired_rank.py \
  "$D/pdbforms/table.json" "$D/condcontacts" "$D/condcontacts/paired_rank.json"
```

The output includes the fold and signed margins for each pair (polymer, salt;
positive means the reported form ranked first).

## 18. Local atom-pair ranking without lattice descriptors

Same 475 pairs, 793 candidate structures, recipes, outer folds and cluster weighting as
section 17. No solvent fraction, cell parameters or neighbour counts enter the score.
Candidate poses are still required: these contact lists come from deposited crystals,
not a blind search. Each model sums contributions over inter-molecular heavy-atom
contacts in two shells (up to 3.5 A and above 3.5 through 4 A).

| Recipe-dependent contribution | Accuracy (95% cluster interval) | Both correct | Log loss |
|---|---:|---:|---:|
| Shell alone | 58.3% (53.5-63.0) | 51.7% | 0.672 |
| Shell + separate atom-type contributions | 64.5% (59.9-69.1) | 58.4% | 0.643 |
| Above + unordered type-pair interaction | 64.0% (59.4-68.6) | 56.4% | 0.661 |

Atom types add 6.2 percentage points (paired interval +1.8 to +10.7) over the
two-shell baseline. Specific pairing adds -0.5 (-4.3 to +3.3) over separate atom
terms. This supports a transferable change in which atoms touch, not necessarily
partner specificity. The distance control is coarse; types also encode atom size
and geometry. These differences are not estimates of the effect of solvent alone.

`pair_energy.py` selects L2 regularization by four-fold cluster-held-out log loss
inside each training fold. The output includes fold-specific dimensionless ranking
energies, not physical free energies. Each row of `energy` corresponds to a `keys`
entry (shell, type, type); dot it with `paired_rank.recipe` and sum over contacts.
Lower scores rank first. Types are charged sites (+/- as in `condition_contacts`),
C including S, and remaining elements by symbol. Endpoint models count both ends
once per contact, including repeated contacts to the same atom.

```
D=/vast/xvg/crystal-inductive
OPENBLAS_NUM_THREADS=1 /vast/xvg/venvs/crystal-ml/bin/python tools/inductive/pair_energy.py \
  "$D/pdbforms/table.json" "$D/condcontacts" "$D/condcontacts/pair_energy.json"
```

## 19. Seedless cross-form endpoint pilot

`endpoint_mc.py` exports the held-out fold's endpoint score for the target recipe.
Half the diagonal type-pair score gives each endpoint weight; the exporter checks
every off-diagonal sum. `morph-mc` assigns weights by residue and atom name at
startup. This mode uses hard cores and the two absolute-distance shells only.
The source NPZ supplies coordinates, radii and names, not its lattice or contacts.
For each pair (4ZC3, 2CMP) and (7BAF, 7BAE), use the first monomer under the
second recipe and vice versa. No seed, docking, repair, well or solvation.

32 bodies, 2800 uM, snapshots every 500 sweeps. Each condition has a matched
hard-only control. The conversion from ranking units to kT is unknown; 25 and
100 are sensitivity tests, not inferred temperatures.

| kT per ranking unit | Sweeps / seed | Mean contacting body pairs, range over four runs | Largest component, range of run maxima |
|---:|---:|---:|---:|
| 1 | 10000 / 1 | 0.10-0.40 | 2 |
| 25 | 25000 / 2 | 0.40-1.60 | 2-3 |
| 100 | 25000 / 2 | 12.18-20.72 | 5-8 |
| hard only | 25000 / 2 | 0.34-0.42 | 2-4 |

No sampled frame had two distinct contacting body pairs with matching relative
poses (within 2 A and 10 degrees, allowing inverse transforms). At 100, many
contacts persisted across snapshots but none repeated spatially: aggregation,
not evidence of lattice order. The two proteins and short trajectories do not
rule out nucleation elsewhere. Ranking two packed states does not calibrate
binding versus the dispersed state. The pilot independently rescores each
snapshot and compares it with the cached energy.

```
export CARGO_TARGET_DIR=/vast/xvg/crystal-inductive/target
cargo build --release --bin morph-mc
D=/vast/xvg/crystal-inductive
for scale in 1 25 100; do
  sweeps=25000; seed=2
  if [ "$scale" = 1 ]; then sweeps=10000; seed=1; fi
  /vast/xvg/venvs/crystal-ml/bin/python tools/inductive/endpoint_mc.py \
    "$D" "$D/target/release/morph-mc" "$D/mc/endpoint-$scale" \
    --targets 4ZC3:2CMP 7BAF:7BAE --scale "$scale" --sweeps "$sweeps" --seed "$seed"
done
```

Use fresh output directories for reruns. `summary.json` gives per-run maxima;
`contacts.json` in each run gives the frame-level counts.

## 20. Calibrating the pair virial and learning a three-body residual

`tools/inductive/virial.py` and `src/bin/endpoint-virial.rs`. Same four cross-form
directions as section 19. Use reduced B2 = B2/B2hard and reduced B3 = B3/B2hard^2,
where B2hard is half the orientation-averaged excluded volume of the actual shape.
The working B2 target (-1.5), 10x endpoint scale and cap (5 kT) are experimental
choices, not measured properties of these proteins.

For a contacting pair (at least one heavy-atom distance <=4 A), add one offset to
the summed endpoint energy, then clip to [-5,5] kT. The offset is solved separately
for each monomer and recipe against 100,000 uniform poses, without lattice labels.
No contact means zero energy. Offsets were -3.22 to -2.99 kT. Independent
`pair-binding --virial 100000` checks gave B2* between -1.58 and -1.46, with
0.97-2.65% of sampled attraction in the top ten poses, versus 98-100% at uncapped
100x in section 19. This fixes average association by construction, not prediction.

Each unordered pair of neighbours touching one monomer contributes a learned
energy in one of eight equal bins of the cosine between centre vectors. Fit the
log ratio of pair-only reference to observed angular frequencies (one pseudocount
per bin), shifting the energy so the reference mean single-wedge Boltzmann
multiplier is one. Each training cluster contributes once. Restore inverse
operators from the harvested crystal contacts. The reference uses random
non-overlapping triples weighted by all three pair Boltzmann factors, not an
amorphous bulk trajectory. Folds 0 and 2 use 40 and 36 training clusters
respectively; neither uses its test clusters or the pilot families for wedge fitting.
The learned angular table is shared across recipes within each fold.

| Source to recipe | B2* | Pair B3* | Change in B3* | Total B3* |
|---|---:|---:|---:|---:|
| 4ZC3 to 2CMP | -1.43 | 0.14 | -0.91 +/- 0.09 | -0.77 |
| 2CMP to 4ZC3 | -1.52 | 0.03 | -0.77 +/- 0.09 | -0.74 |
| 7BAF to 7BAE | -1.59 | -0.06 | -0.49 +/- 0.08 | -0.55 |
| 7BAE to 7BAF | -1.52 | 0.19 | -0.46 +/- 0.07 | -0.27 |

The table uses eight independent validation blocks, each with two pools of 15,000
uniform poses and 12,000 triples per stratum. Standard errors reflect sampling
only, not model uncertainty. Pair B3 integrates `-f12 f13 f23 / 3` with
`f = exp(-U) - 1`, stratifying the two central bonds by overlap or contact.
The correction integrates `-exp(-sum Uij) * (exp(-U3) - 1) / 3`. Sample two
contacting arms and sum over three possible centres, correcting triple counting
for closed triangles. The isolated pair sees no wedge. Hard-sphere check:
B2* = 1, B3* = 0.629 versus 5/8.

**No sustained order.** Two MC seeds (3, 4), 32 bodies, 2800 uM, 10,000 sweeps,
sample every 500. Pair-only and cooperative runs averaged 7.43 and 7.38 body
contacts; maximum clusters 11 and 13. Only one sampled frame had two copies
of a relative pose (7BAF to 7BAE, cooperative, seed 3, sweep 8000). Lowering
B3 with an angular term did not select a repeating lattice in these short runs.
The term cannot distinguish different rotations of neighbours at the same angle.

```
D=/vast/xvg/crystal-inductive
export CARGO_TARGET_DIR="$D/target" OPENBLAS_NUM_THREADS=1
cargo build --release --bin endpoint-virial --bin morph-mc --bin pair-binding
for seed in 3 4; do
  /vast/xvg/venvs/crystal-ml/bin/python tools/inductive/virial.py \
    "$D" "$D/target/release" "$D/mc/virial-pilot-$((seed-2))" --seed "$seed"
done
```

Use new output paths for reruns. `results.json` arrays follow the four numeric
columns above. The two runs reuse calibration and virial random streams; only
the MC seeds differ. Each trajectory is independently rescored in Python.

## 21. Orientation-dependent junctions at matched B2 and B3

`tools/inductive/orientation.py` extends section 20's angle-only model. Each
contact stores its centroid and the mean surface normals of both partners, in
the central monomer's frame. A chemical match scores opposite charges and C/S
pairs +1, like charges -1, otherwise 0, averaged over contacting atom pairs.
Eight symmetric features compare two patches: central and partner normal dot
products, their mixed dot product, joint normal dispersion, centroid proximity,
convergence, proximity-weighted normal mismatch and chemistry-weighted partner
alignment. Normal dispersion and proximity are local geometric proxies, not an
explicit solvent calculation. None requires principal axes or a target lattice.

Fit one L2-regularized linear energy per training fold, shared across proteins
and recipes. Within each center-angle bin, fit the exponential tilt of section
20's pair-weighted reference toward observed training junctions. Each cluster
has equal weight. Retract training arms to remove hard clashes before extracting
patches. Fold 0 used 1,109 matched junctions from 40 clusters; fold 2 used 1,201
from 36. The pilot uses only the source monomer and the other form's recipe.
As before, the deposited source conformation may retain its own lattice imprint.

The pair Hamiltonian is unchanged. To compare orientational selectivity at
similar overall attraction, add a single constant per wedge determined from
unlabeled random triples of each source shape under its recipe, matching the
angle-only B3. This calibration (offsets -0.60 to -0.46 kT) is not a universal
constant or a fit to the observed lattice. The eight learned coefficients are
never adjusted for a test protein. Independent validation blocks use common
random numbers for the oriented and angle-only models.

| Source to recipe | B2* | Oriented B3* | Change from angle-only B3* +/- SE |
|---|---:|---:|---:|
| 4ZC3 to 2CMP | -1.43 | -0.762 | +0.010 +/- 0.038 |
| 2CMP to 4ZC3 | -1.52 | -0.731 | +0.014 +/- 0.023 |
| 7BAF to 7BAE | -1.59 | -0.526 | +0.023 +/- 0.018 |
| 7BAE to 7BAF | -1.52 | -0.279 | -0.009 +/- 0.015 |

Same two MC seeds and settings as section 20: 7.43 mean contacts (angle-only
7.38), largest component 7 (angle-only 13). No sampled frame in the eight
oriented runs repeated a relative pose within 2 A and 10 degrees. No evidence
of improved order in this small pilot; this does not estimate a nucleation rate.

```
D=/vast/xvg/crystal-inductive
CARGO_TARGET_DIR="$D/target" cargo build --release --bin endpoint-virial --bin morph-mc
OPENBLAS_NUM_THREADS=1 /vast/xvg/venvs/crystal-ml/bin/python tools/inductive/orientation.py \
  "$D/mc/virial-pilot-2" "$D/mc/orientation-1"
```

Use an existing section 20 baseline and a fresh output directory. The fold JSON
files record training counts and weights. `results.json` includes calibration,
block estimates, paired B3 differences, model parameters and per-seed outcomes.

## 22. Matched-B2 interface size and docking experiment

Keep the section 21 orientation and wedge terms frozen. Replace the constant
body-pair offset by `-reward * n` for `n` atom pairs within 4 A (subtract half
the reward from each endpoint), raising the absolute pair cap from 5 to 7 kT.
Fit one scalar per source/recipe to the original B2 on the same unlabeled
random poses, not to a native motif. This tests preference for larger
interfaces, not a new chemical recognition model.

Calibration (`redistributed-2`) uses two pools of 2M draws. Six independent
validation blocks each use two pools of 500k and 50k triples per stratum.
Columns below are reduced virials; uncertainties are block standard errors.

| Source to recipe | Reward (kT) | Control B2 | Selective B2 | Selective B3 |
|---|---:|---:|---:|---:|
| 4ZC3 to 2CMP | 0.626 | -1.427 | -1.392 +/- 0.037 | 1.25 +/- 1.52 |
| 2CMP to 4ZC3 | 0.632 | -1.523 | -1.574 +/- 0.036 | 1.91 +/- 3.18 |
| 7BAF to 7BAE | 0.679 | -1.559 | -1.516 +/- 0.030 | -1.91 +/- 0.80 |
| 7BAE to 7BAF | 0.721 | -1.495 | -1.460 +/- 0.028 | -0.52 +/- 1.40 |

Single-atom-pair interfaces account for 42-47% of the positive Mayer weight
before redistribution and 1.7-2.1% after. B3 is not matched and the estimates
are noisy. A change in assembly need not be due to angular specificity alone.

Seed 1, 256 bodies, 2800 uM, 1M sweeps, samples every 500. The existing
`orientation-long-1` is the original local control. Use fresh output roots
to reproduce the other three arms. Build from the corrected sampler (ae36081
or later); do not reuse an older binary. Docking uses the monomer surface
prior and corrected Poisson memory, not crystallographic poses.

```bash
D=/vast/xvg/crystal-inductive/mc
P=/vast/xvg/venvs/crystal-ml/bin/python
M=tools/inductive/orientation_mc.py
export OPENBLAS_NUM_THREADS=1
cargo build --release --locked --bin morph-mc --bin endpoint-virial
$P tools/inductive/redistribute.py --bin "$PWD/target/release" \
  --samples 2000000 --triples 50000 --out "$D/redistributed-2"
$P "$M" launch --binary "$PWD/target/release/morph-mc" --dock --out-root "$D/orientation-dock-1"
$P "$M" launch --binary "$PWD/target/release/morph-mc" --pilot "$D/redistributed-2" --out-root "$D/selective-local-1"
$P "$M" launch --binary "$PWD/target/release/morph-mc" --pilot "$D/redistributed-2" --dock --out-root "$D/selective-dock-1"
for arm in orientation-long-1 orientation-dock-1 selective-local-1 selective-dock-1; do
  echo "$arm"
  $P "$M" status --out-root "$D/$arm"
done
```

## 23. Training-time virial constraints without clipping

`thermo_fit.py` fits one set of coefficients, not a scale or offset per test
protein. Hold out the first GroupKFold split and both pilot clusters (59 total).
The ranking data span 242 training clusters. For 40 with eligible monomer
coordinates, use one shape per cluster and both recipes of its observed pair
for B2. A first exploratory run (`thermo-1`) used 31 polymer and 9 salt
recipes and unnormalized lattice scores. After inspecting those results we
changed both recipe balance and score normalization; `thermo-2` is exploratory,
not an untouched test. The source conformations can still carry lattice imprint.

Fit two-shell endpoint weights and a body-contact intercept, each linear in
`recipe`. Divide lattice energy differences by the square root of the combined
atom-contact count for the ranking loss only. Penalize the squared log ratio
of the contact partition sum to that required for B2* = -1.5. Then re-fit
against the 32 lowest-energy poses per fixed training bank at each optimizer
step, contrasting retracted crystal interfaces under their observed recipe.
This mines random poses, not MC trajectories. Freeze pairs and fit angle bins
and orientation features by density ratio with a soft penalty outside
[-1, 1] for B3*. Both virial targets are priors, not measurements.
Inference uses no cap, added contact reward, or test-shape calibration.

```bash
D=/vast/xvg/crystal-inductive
P=/vast/xvg/venvs/crystal-ml/bin/python
export OPENBLAS_NUM_THREADS=1
cargo build --release --locked --bin endpoint-virial --bin morph-mc
$P tools/inductive/thermo_fit.py "$D" "$PWD/target/release" "$D/mc/thermo-2"
$P tools/inductive/orientation_mc.py launch --binary "$PWD/target/release/morph-mc" \
  --pilot "$D/mc/thermo-2" --out-root "$D/mc/thermo-dock-2" --dock --sweeps 5000 --wait
```

Use fresh output paths. `fit.json` records shared parameters and splits.
`results.json` contains recipe projections and four independent blocks per
direction (two pools of 150k draws and 30k triples per stratum per block).

| Source to recipe | B2* +/- SE | B3* +/- SE |
|---|---:|---:|
| 4ZC3 to 2CMP | -2.60 +/- 0.02 | 0.89 +/- 0.19 |
| 2CMP to 4ZC3 | -2.49 +/- 0.02 | 0.69 +/- 0.29 |
| 7BAF to 7BAE | -2.07 +/- 0.02 | 0.53 +/- 0.17 |
| 7BAE to 7BAF | -2.33 +/- 0.02 | 0.68 +/- 0.21 |

Cluster-mean ranking accuracy falls from 71.0% (ranking alone) to 62.0%
(B2 prior) to 58.7% (mining); these are pair scores, not full crystal
free energies. The learned intercept is -3.40 to -3.12 kT. Removing it
for diagnosis only on block 0 gives B2* of 0.97-1.00. Single atom-pair
interfaces carry 36.5-44.7% of positive Mayer weight with the intercept.
Thus training found a generic attraction, not strong evidence of specificity.
Across the four short runs, none of 2,945 sampled contacts matched a target
pose. This is a smoke run, not a nucleation-rate measurement.

## 24. Refit without the molecular contact well

Repeat section 23 with `--no-intercept` on `thermo_fit.py`, replacing
`thermo-2` with `thermo-no-intercept-1` and `thermo-dock-2` with
`thermo-no-intercept-dock-1`. This fixes all five body-contact coefficients
at zero throughout optimization, not just at export. The 4 A contact
criterion, two atom shells, training split, random banks and MC seeds are
unchanged. Refit the junction model against the new pair distribution.
Ranking accuracy is 66.7% (control), 56.3% (B2), 54.4% (mining).

| Transfer | B2* block range | Minimum random / MC pair energy (kT) | Max repeat |
|---|---:|---:|---:|
| 4ZC3 to 2CMP | -4.28 to -1.01 | -11.69 / -29.36 | 8 |
| 2CMP to 4ZC3 | -12.22 to -1.29 | -13.12 / -28.42 | 10 |
| 7BAF to 7BAE | +0.90 to +0.91 | -5.24 / -5.86 | 1 |
| 7BAE to 7BAF | +0.46 to +0.47 | -8.81 / -14.50 | 1 |

Do not interpret the first two virial estimates as converged. In one
2CMP-to-4ZC3 block a single pose carries 66% of contact Boltzmann weight;
B3* ranges from -63 to +27 across blocks. The 5,000-sweep runs find much
deeper interfaces than the random banks. None of 1,177 sampled contacts
matches either reference. At the final snapshot 10 of 13 contacts matching
the two most repeated motifs are isolated dimers, not a growing lattice.
The pair model can still reward a large interface additively; the junction
term cannot penalize an isolated dimer. These are exploratory diagnostics,
not a nucleation test or an unbiased MC estimate of B2.

## 25. Learn Mayer weights, not additive contact energies

`--mayer` replaces the energy sum by `f = x @ a`, where `x` counts both
atom endpoints by type and shell and `a = 5 softplus(W recipe)` is shared.
The factor 5 sets the initial coefficient scale, not a post-fit adjustment.
Hard overlaps have `f=-1`, noncontacts `f=0`. On allowed interfaces the
energy is `-log(1+f)` **once per molecular pair**, including in the ranking
loss, which now groups deposited contacts by crystal image. No offset, cap,
or calibration on a test protein. This first basis can only attract.

The Rust sampler probes the production shell kernel with unit coefficients.
Each `train/<id>/moments.npz` stores a reduced contact integral vector `I`
and a reduced triangle tensor `T`, including the hard core as coordinate 0.
For `u=(1,a)`, `B2*=1-I@a` and `B3_pair*=T[u,u,u]`. The polynomial
dependence on coefficients is exact; the geometric moments are numerical
estimates. Differentiate all three tensor slots since the two random pools
need not have equal stratum counts. The trainer checks against direct
reweighting on the same draws before fitting junctions.

`--mayer-wedge` also fits signed `g` on angle bins and oriented patches.
The angle-dependent baseline of `1+g` exceeds the sum of absolute feature
coefficients times their bounds (one except four for skew). Freeze pairs,
then precompute a linear correction for open wedges and a cubic for closed
triangles: the latter multiply three factors `1+g`, not `1+sum(g)`.
Lean proves the scalar weight, positivity given bounds, triangle product
and derivative identities, not the geometry, quadrature or optimizer.

```bash
D=/vast/xvg/crystal-inductive
P=/vast/xvg/venvs/crystal-ml/bin/python
export OPENBLAS_NUM_THREADS=1
cargo build --release --locked --bin endpoint-virial --bin morph-mc
$P tools/inductive/thermo_fit.py "$D" "$PWD/target/release" "$D/mc/mayer-3" \
  --mayer --mayer-wedge
$P tools/inductive/orientation_mc.py launch --binary "$PWD/target/release/morph-mc" \
  --pilot "$D/mc/mayer-3" --out-root "$D/mc/mayer-dock-3" --dock --sweeps 5000 --wait
$P tools/inductive/importance_b2.py target/release/endpoint-virial \
  "$D/mc/mayer-dock-3" "$D/mc/mayer-3/importance.json"
```

Use fresh paths. `mayer-2` omitted `--mayer-wedge` (same pairs, energy
junctions). `importance_b2.py` uses the trajectory only for discovery.
Freeze a mixture of uniform bounding ball (40%), observed COM contact shell
(30%) and local translation balls and Haar rotation caps around the 32
lowest-energy directed observations (30%, 0.5 A and 5 degrees). Score new
independent draws in Rust. Divide by the full mixture density, including
overlapping caps, for both contact and excluded integrals. Their ratio is
not exactly unbiased at finite sample size. No test poses enter training.

| Transfer | B2* +/- SE | Importance B2* | B3* +/- SE |
|---|---:|---:|---:|
| 4ZC3 to 2CMP | -2.44 +/- 0.04 | -2.50 | 0.48 +/- 0.17 |
| 2CMP to 4ZC3 | -2.37 +/- 0.02 | -2.29 | 0.56 +/- 0.27 |
| 7BAF to 7BAE | -2.17 +/- 0.02 | -2.12 | 0.33 +/- 0.30 |
| 7BAE to 7BAF | -2.20 +/- 0.02 | -2.24 | 0.45 +/- 0.35 |

Four blocks as in section 23; importance uses four blocks of 30k. Replaying
the 80 training conditions at seeds `41000+i` and `51000+i` versus `11000+i`
reduces median absolute B2* change from 1.13 (section 24) to 0.088. Median
training contact Boltzmann ESS rises from 6.8 to 772. The additive control
still has unstable importance estimates (2CMP to 4ZC3: -23.2 to -4.1).
The new model is more reproducible but misses the -1.5 prior and ranks at
50.8% after mining. The four full Mayer pilots have zero target and one
source-only contact in 2,960 observations, no repeated motif and a deepest
sampled pair of -5.55 kT. Stability alone is not interface specificity.

## 26. Positive chemistry-by-extent mixture

Use `--mixture` for signed pair Mayer weights and section 25's signed
junctions. For each molecular pair with n atom contacts, count unordered
atom-type pairs by shell and whether either atom participates in another
contact on that interface. This shared-atom indicator captures local contact
correlation, not directional bonding. Channel order is
`4*(hi*(hi+1)/2 + lo) + 2*shell + shared` with sorted type indices.
Each of six extent bins (1, 2-3, 4-7, 8-15, 16-31, 32+) has its own
recipe-dependent log factors. With channel counts x and factors h > 0,

```
exp(-U) = (1 + x @ h) / (1 + n)
f       = (x / (1 + n)) @ (h - 1)
```

The background is neutral. No monotonicity, smoothing across sizes,
fragmentation penalty or target for small-interface attraction. The B2
moment uses sparse features; with pairs frozen, evaluate the pair triangle
directly rather than materialize a 673-cubed tensor. The Lean identities
cover normalization and positivity given nonnegative totals. The host
assigns atom pairs to channels. Cross-check the training and simulation
energies on identical draws.

Fit an extent-only control by tying all chemical channels within each bin.
Both fits freeze the 32 strongest training decoys per shape after the B2
stage, before the final optimization. `--pool-chemistry` penalizes deviations
from each bin's mean coefficient, not differences between bins. Choose its
strength in three training-only cluster folds by ranking log loss plus the
B2 log-ratio loss. The unpooled pilot (`mixture-2`) overfit sparse channels:
the 40 training banks had just 44 poses with 16-31 contacts, none with 32+.
One held-out B2* block was -83.5. The pooled pilot (`mixture-3`) selected
0.001; mean validation loss 0.7024 versus 0.7044 for extent alone. As the
same test panel has informed development, these comparisons are exploratory.

```bash
D=/vast/xvg/crystal-inductive
P=/vast/xvg/venvs/crystal-ml/bin/python
export OPENBLAS_NUM_THREADS=1
cargo build --release --locked --bin endpoint-virial --bin morph-mc
$P tools/inductive/thermo_fit.py "$D" "$PWD/target/release" "$D/mc/mixture-3" \
  --mixture --pool-chemistry
$P tools/inductive/orientation_mc.py launch --binary "$PWD/target/release/morph-mc" \
  --pilot "$D/mc/mixture-3" --out-root "$D/mc/mixture-dock-3" --dock --sweeps 5000 --wait
$P tools/inductive/importance_b2.py target/release/endpoint-virial \
  "$D/mc/mixture-dock-3" "$D/mc/mixture-3/importance.json"
```

Use fresh output paths. On 97 pairs in 59 held-out clusters, both models
switched winners with recipe on 52 pairs. The mixture was correct under
both recipes on 34 pairs versus 33 for extent only. Cluster-mean accuracy
60.4% versus 58.7%; paired cluster bootstrap difference +1.6 percentage
points (95% interval -3.8 to +6.9). The mixture favored the more coordinated
form in 75.3% of unequal-neighbor comparisons, versus 98.8% in section 25.

| Transfer | Mean B2* | Dominant extent | Positive Mayer share | Split favored |
|---|---:|---|---:|---:|
| 4ZC3 to 2CMP | -3.11 | 2-3 | 99.3% | 30.8% |
| 2CMP to 4ZC3 | -2.55 | 1 | 83.3% | 72.3% |
| 7BAF to 7BAE | -4.04 | 2-3 | 97.1% | 29.5% |
| 7BAE to 7BAF | -2.41 | 1 | 82.3% | 73.7% |

`results.json` stores per-block `extent` counts, energy sums and positive
Mayer sums. Split preference compares an interface of size n >= 2 with
two hypothetical halves of the same composition, ignoring entropy; it is
not a measured fragmentation free energy. B3* remains noisy (e.g. -37.3
to +3.9 for 4ZC3 to 2CMP). No native contacts or repeated poses in 3,231
sampled contacts over four 5,000-sweep pilots. The evidence supports recipe
sensitivity but does not establish chemical specificity or nucleation rates.

### Expanded monomer geometry panel

`thermo_data.py` applies the ranking split before reading biological
assemblies from local CIFs. Of 633 training structures, 123 failed the
single-polymer-copy requirement, 91 fell outside 300-2600 heavy atoms,
and 175 failed quality filters. All 244 eligible structures (132 sequence
clusters) now contribute geometry, including all 40 original representatives.
Their processed geometries matched the originals. Divide virial and junction
weight equally across clusters, then equally within each cluster. The two
recipe banks per structure reuse the same poses. The ranking set is unchanged
(378 training pairs in 242 clusters; 97 test pairs in 59 clusters).

```bash
# With D, P and thread settings as above, use fresh output directories.
$P tools/inductive/thermo_data.py "$D" "$D/data/thermo-1"
$P tools/inductive/thermo_fit.py "$D" "$PWD/target/release" "$D/mc/mixture-expanded-1" \
  --mixture --pool-chemistry --training-geometry "$D/data/thermo-1"
$P tools/inductive/orientation_mc.py launch --binary "$PWD/target/release/morph-mc" \
  --pilot "$D/mc/mixture-expanded-1" --out-root "$D/mc/mixture-expanded-dock-1" \
  --dock --sweeps 5000 --wait
```

Training-only CV again selected 0.001 (loss 0.69636 vs 0.69840 tied).
The expanded mixture switched winners on 52 pairs and got both recipes
right on 37, versus 34 switches and 22 correct for expanded extent-only.
Cluster-mean accuracy was 61.7%, up 1.3 percentage points over the original
mixture (95% paired cluster bootstrap interval -5.3 to +7.6) and 5.0 over
expanded extent-only (-2.5 to +12.2; 50,000 resamples, seed 123).
Held-out log loss was slightly worse than the original (0.667 vs 0.665).
Preference for more neighbors fell from 75.3% to 71.1%.

| Transfer | Mean B2* (4-block range) | Total B3* range | Min pair / wedge ESS | Dominant extent (% positive Mayer mass) |
|---|---:|---:|---:|---:|
| 4ZC3 to 2CMP | -2.92 (-3.00 to -2.87) | -0.92 to 3.78 | 2737 / 154 | 1 (99.6%) |
| 2CMP to 4ZC3 | -2.51 (-2.56 to -2.46) | 0.51 to 2.50 | 2165 / 70 | 4-7 (71.0%) |
| 7BAF to 7BAE | -5.78 (-5.96 to -5.60) | -0.90 to 7.67 | 3830 / 89 | 1 (99.3%) |
| 7BAE to 7BAF | -2.41 (-2.46 to -2.28) | 0.33 to 4.19 | 2562 / 65 | 4-7 (71.2%) |

Of 301,720 sampled training interfaces, only 312 had 16-31 contacts
and one had 32+. More structures did not resolve sparse sampling of large
interfaces. Across 44 saved frames from the four pilots, one of 3,527
contact observations matched the target (2CMP to 4ZC3, final frame).
None matched the source or formed repeated poses. This isolated match
does not establish nucleation.

### Importance-sampled pair training

Keep the same 244 monomers, split, cluster weights and pooling (0.001).
Use the previous training fit only to guide discovery and fix pooling;
do not initialize the new fit from its coefficients. For each shape draw
12,000 uniform poses, then refine up to 16 anchors per objective: atom
contact count (a proxy for complementarity) and attraction under each
of the two recipes. Each search takes the best improving move among eight
perturbations for 12 rounds. Discovery uses no crystal poses.

Freeze the anchors. Draw 60,000 fresh poses per shape: 40% uniform ball,
30% radial shell and 30% local translation/rotation caps (0.25 A, 1 degree).
Use the full mixture density q including overlapping caps. Divide both
the contact mass and the first Mayer moment by the hard-core mass, each
computed with weights 1/q. This is a ratio estimator, not an exactly
unbiased finite-sample B2*. The 32 strongest decoys are still selected by
energy, not weighted by volume. B3 training retains the original uniform
arms. Discovery adds work beyond the matched integration sample count.

```bash
cargo build --release --locked --bin endpoint-virial --bin morph-mc
M="$D/mc"
$P tools/inductive/thermo_fit.py "$D" "$PWD/target/release" "$M/mixture-importance-2" \
  --mixture --training-geometry "$D/data/thermo-1" --jobs 6 \
  --importance-fit "$M/mixture-expanded-1/fit.json"
$P tools/inductive/orientation_mc.py launch --binary "$PWD/target/release/morph-mc" \
  --pilot "$M/mixture-importance-2" --out-root "$M/mixture-importance-dock-2" \
  --dock --sweeps 5000 --wait
$P tools/inductive/importance_b2.py target/release/endpoint-virial \
  "$M/mixture-importance-dock-2" "$M/mixture-importance-2/importance.json"
```

The first attempt hit the junction optimizer iteration limit. The second
reused the same frozen banks with a higher limit. Raw 16-31 contact counts
rose from 312 to 70,922; 32+ from 1 to 151 across 20 structures. But all
151 came from tiny proposal neighborhoods: mean estimated 32+ volume
relative to hard core was only 1.1e-16. This does not resolve the volume
outside those neighborhoods. Median contact ESS fell from 1,275 to 1,088.

For the two crossed controls, take the pair-stage coefficients from the
B2 column, mine the indicated candidate bank under those coefficients,
then refit with only the frozen negatives swapped. No junction refit is
needed for pair ranking.

| B2 bank | Decoy candidates | Test accuracy | Log loss | Both recipes correct / 97 |
|---|---|---:|---:|---:|
| Uniform | Uniform | 61.7% | 0.6672 | 37 |
| Uniform | Importance | 61.3% | 0.6718 | 30 |
| Importance | Uniform | 60.7% | 0.6715 | 35 |
| Importance | Importance | 56.5% | 0.6784 | 22 |

Before mining, accuracy was 59.7% uniform vs 59.5% importance. After
mining, the full change was -5.2 percentage points (paired cluster
bootstrap interval -10.3 to -0.1, same procedure as above). This single
bank comparison cannot separate sampling variance from a systematic effect.
The 2-3 contact bin supplied 83-96% of positive Mayer mass on all four
transfers. Mean uniform-validation B2* ranged from -3.38 to -2.82, versus
-5.78 to -2.41 previously. B3* remained noisy (4ZC3 to 2CMP: -6.39 to
2.62, minimum wedge ESS 4.6). No native contacts or repeated poses in
3,316 contact observations over 44 saved frames. Better discovery did
not translate into better ranking or detectable assembly in this pilot.

### Scaling uniform training beyond the paired panel

```bash
$P tools/inductive/thermo_data.py "$D" "$D/data/thermo-2" --include-unpaired --jobs 6
$P tools/inductive/thermo_fit.py "$D" "$PWD/target/release" "$D/mc/mixture-scale-1" \
  --training-geometry "$D/data/thermo-2" --mixture --fixed-pooling 0.001 --jobs 12
$P tools/inductive/orientation_mc.py launch --binary "$PWD/target/release/morph-mc" \
  --pilot "$D/mc/mixture-scale-1" --out-root "$D/mc/mixture-scale-dock-1" \
  --dock --sweeps 5000 --wait
```

Join local `data/v1/cif`, `data/poly/cif` and `condcontacts/cif` caches
to `pdbforms/table.json`. Require one chain, resolution at most 2.5 A,
polymer or salt recipe, known training-eligible sequence cluster and the
same monomer and quality checks. Exclude both held-out clusters and their
protein IDs. Added 1,320 monomers (942 polymer, 378 salt) with one observed
recipe each, bringing training to 1,564 structures in 1,288 clusters,
1,808 recipe banks and 1,564 junction examples. Divide B2 weight equally
among clusters, then structures, then available recipes. Only observed
recipes contribute native-vs-decoy comparisons, so the single-recipe
structures contribute more such comparisons per unit B2 weight. No new
paired rankings were inferred. All 244 original uniform banks matched
exactly. No sparsity penalty was applied.

On the same 59 held-out clusters, accuracy was 59.7% vs 61.7% for 244
structures (paired bootstrap difference -2.0 points, 95% interval -6.5 to
+2.3), and 53.3% for scaled extent-only. Log loss rose from 0.6672 to
0.6733; both recipes were correct for 29 rather than 37 of 97 pairs.
Before mining, both scales scored 59.7%. Only three of 2,011,220 sampled
training interfaces had 32+ contacts. Single-contact interfaces supplied
80.3-99.3% of the positive Mayer integral across the four transfers.
Mean B2* was -2.63, -2.51, -1.52 and -2.24 in the same order as the
expanded panel table. Across 44 saved frames, none of 2,788 contacts
matched either native form and no pose repeated. Scaling this auxiliary
data did not establish a gain; it does not test scaling paired recipe labels.

### Retrospective space-group generator test

```bash
export OPENBLAS_NUM_THREADS=1
runs=(mixture-3 mixture-expanded-1 mixture-scale-1 mixture-importance-2)
$P tools/inductive/generator_test.py "$D" "$D/mc/generators-deposited-3.json" "${runs[@]}"
$P tools/inductive/generator_test.py "$D" "$D/mc/generators-hard-3.json" "${runs[@]}" --hard
```

Use the simulation atom selection and enumerate whole interfaces within
4 A, including pure translations, identifying each operation with its
inverse. Do not reuse the ranking histogram's directional fragments.
Sort the contacts by pair strength `-beta U` under the observed recipe
(no junction term), then admit them in order. For each prefix traverse
the generated subgroup modulo conventional-cell translations. Unwrapped
cycle shifts give its integer translation lattice. Full connectivity of
the single general-position orbit requires reaching every cell image AND
translation rank 3 with index 1 (gcd of the 3x3 minors). Rank 3 alone
allows disconnected interpenetrating networks. Report the first score
reaching each milestone, or null if unreachable. Average prefix lengths
exactly over tie orders and, for the random control, all orders.

Of 160 held-out crystals, 129 were annotated monomers. Among these, 128
reached full connectivity at the deposited coordinates, where hard clashes
are ignored. `--hard` keeps molecular orientations and fractional centers
fixed and increases all cell lengths by a common factor until no hard
spheres overlap. This preserves group relations but is **not** packing
optimization. Median linear expansion was 6.9%. Only 60 monomers remained
fully connected; 12 reached rank 2 only, 38 rank 1 only and 19 rank 0.

Mean number of interfaces needed for full connectivity (lower is better),
averaged within clusters then across clusters, conditional on reachability:

| Ordering | Deposited (128, 50 clusters) | Hard (60, 36 clusters) |
|---|---:|---:|
| Random | 2.973 | 2.630 |
| Contacting atoms | 2.754 | 2.543 |
| Atom pairs | 2.789 | 2.553 |
| 40 | 2.803 | 2.744 |
| 244 | 2.811 | 2.611 |
| 1,564 | 2.793 | 2.664 |
| Importance | 2.794 | 2.632 |

All four beat random on deposited coordinates, but none beat contacting
atom count. On hard coordinates the paired 95% cluster bootstrap intervals
for improvement over random all include zero (10,000 draws, seed 123).
JSON includes all milestones, tied extent controls and individual scores.

For each MC transfer, align the actual source monomer to the target via
matched C-alpha atoms, then repeat the same test in the target cell.

| Transfer | Linear expansion | Remaining interfaces | Maximum rank |
|---|---:|---:|---:|
| 4ZC3 to 2CMP | 9.6% | 2 | 3 (connected) |
| 2CMP to 4ZC3 | 14.1% | 1 | 1 |
| 7BAF to 7BAE | 32.6% | 1 | 1 |
| 7BAE to 7BAF | 30.5% | 1 | 1 |

On 4ZC3 to 2CMP the full-connectivity bottleneck strengths in run order
were -0.41, -0.93, -0.88 and +0.94. Only the importance fit made both
interfaces attractive. Surviving transfer scores agree with Rust pair
evaluation. These results concern a single dilation path, not all feasible
packings or rates of nucleation. Test symmetry-preserving relaxation of
cell parameters and monomer placement before treating a missing generator
as a chemistry error. No symmetry information enters the MC Hamiltonian.

### Relaxing the cell and rigid pose under connectivity

```bash
OPENBLAS_NUM_THREADS=1 "$P" tools/inductive/generator_test.py "$D" \
  "$D/mc/generators-relaxed-2.json" "${runs[@]}" --relax
```

`--transfers-only` restricts this calculation to the four MC transfers.
`relax_lattice.py` projects symmetric Cartesian strains onto the invariant
subspace of the point group. With cell matrix H, center c, strain E and
translation t, the new cell and center are (I+E)H and (I+E)c+t. Rotate
the rigid molecule about its center. Minimize the squared norm of
(t, R theta, 2R E), with R the RMS atomic radius about the center and
theta the rotation vector. Limit displacement to 3 A, rotation to 12
degrees and Frobenius strain to 0.25. No chemistry enters this search.

First try steric clearance alone. If the surviving original operations
do not generate the whole group, enumerate inclusion-minimal generating
subsets. Require at least one original atom pair within 3.99 A per
selected operation. Add new clash constraints after each SLSQP solve,
re-enumerating periodic images in the new cell; accept only a clash-free,
fully connected solution. On failure try up to three additional starts
(16 for transfers, seed 42), then report the uniform expansion fallback
with `relaxation: null`. This is a local feasibility search, not a proof
of impossibility or a free-energy optimization.

123/129 held-out monomers yielded constrained solutions. Median center
shift was 0.195 A, rotation 0.84 degrees and volume increase 2.41%.
One additional crystal (4KVZ) connected under the fallback: total 124/129
vs 60/129 with only uniform expansion. On those 124 (49 clusters), mean
prefix length to full connectivity was 2.947 random, 2.732 contacting
atoms, 2.893 for the 40-structure model, 2.808 for 244, 2.824 for 1,564
and 2.825 for importance sampling. No fit beat contacting atom count.

All four transfers admitted connected solutions. Table entries in the last
four columns are full-connectivity bottleneck **strengths** (-beta U);
positive means an attractive generating set. These are pair scores only.

| Transfer | Volume change | Rotation | Target matches / contacts | 40 | 244 | 1,564 | Importance |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4ZC3 to 2CMP | +17.5% | 2.44 deg | 3/3 | 1.98 | 0.39 | 0.74 | 2.35 |
| 2CMP to 4ZC3 | +13.9% | 3.68 deg | 2/2 | 0.12 | -0.08 | 0.99 | 0.11 |
| 7BAF to 7BAE | +20.0% | 11.85 deg | 1/4 | 2.51 | 0.11 | 1.54 | 2.23 |
| 7BAE to 7BAF | +20.5% | 9.83 deg | 2/3 | 2.88 | 2.81 | 3.37 | 3.11 |

Rust scoring agreed on all transfer contacts and found no overlaps.
Three transfers remain fully connected using only contacts that match the
original MC target classifier (4 A, 25 degrees). For 7BAF to 7BAE the
matching subset has rank zero: preserving generating operations need not
preserve the exact binding poses. Feasibility alone says nothing about
competition with non-native contacts or stability of a growing nucleus.

### Matched refits with globally relaxed training crystals

Use the original 244-monomer pool shared by the two sampling methods.
Prepare training and evaluation separately. Use the float32 monomer
coordinates/radii used to hydrate MC shapes, promoted to double before
relaxation. Require a connected constrained solution (no dilation fallback).
Use all directed 4 A interfaces, including inverse neighbors but counting
an involution only once. Build junctions from every pair of simultaneous
arms. The relaxed ranking normalization uses the resulting atom-pair count.
The controls use the previous deposited ranking features and independent
arm retraction. This tests the whole geometry pipeline, not just the
optimizer: the relaxed inputs also correct fragmented contact labels.

```bash
D=/vast/xvg/crystal-inductive
M="$D/mc"
P=/vast/xvg/venvs/crystal-ml/bin/python
export OPENBLAS_NUM_THREADS=1
"$P" tools/inductive/relaxed_data.py "$D" "$D/data/relaxed-train-1" --jobs 10
"$P" tools/inductive/relaxed_data.py "$D" "$D/data/relaxed-test-1" --test --jobs 4
common=(--training-geometry "$D/data/thermo-1" --matched-panel "$D/data/relaxed-train-1" --mixture)
uniform=(--fixed-pooling .001 --reuse-banks "$M/mixture-expanded-1")
importance=(--importance-fit "$M/mixture-expanded-1/fit.json" --reuse-banks "$M/mixture-importance-2")
fit=("$P" tools/inductive/thermo_fit.py "$D" "$PWD/target/release")
"${fit[@]}" "$M/geometry-A1" "${common[@]}" "${uniform[@]}"
"${fit[@]}" "$M/geometry-B1" "${common[@]}" "${uniform[@]}" --relaxed
"${fit[@]}" "$M/geometry-C1" "${common[@]}" "${importance[@]}"
"${fit[@]}" "$M/geometry-D1" "${common[@]}" "${importance[@]}" --relaxed
"$P" tools/inductive/relaxed_eval.py "$D" "$PWD/target/release" \
  "$D/data/relaxed-test-1" "$M/geometry-eval-1.json" geometry-{A,B,C,D}1 --jobs 6
"$P" tools/inductive/generator_test.py "$D" "$M/geometry-generators-1.json" \
  geometry-{A,B,C,D}1 --relax --transfers-only
```

545/633 training structures relaxed, leaving 292 training pairs in 195
clusters. The geometry intersection was 227 monomers in 127 clusters,
454 recipe banks and 227 junction examples in every arm. Preserve the
original seed indices, alternate recipe metadata, frozen proposals and
0.001 pooling. Ranking is evaluated both on the original 97 test pairs
(59 clusters) and on 78 connected relaxed pairs (45 clusters).

| Arm | Deposited accuracy | Relaxed accuracy | Both recipes correct (relaxed) | Native AUC | Extent-matched AUC | Effective volume | Single-contact share |
|---|---:|---:|---:|---:|---:|---:|---:|
| A uniform, original | 58.5% | 46.9% | 19/78 | .596 | .462 | 34.8% | 45.1% |
| B uniform, relaxed | 62.2% | 63.8% | 38/78 | .770 | .537 | 15.3% | 3.6% |
| C importance, original | 58.7% | 47.1% | 24/78 | .543 | .480 | 32.3% | 52.3% |
| D importance, relaxed | 64.2% | 62.5% | 34/78 | .726 | .555 | 16.1% | 4.5% |

Relaxed accuracy gains B-A and D-C: +16.9 and +15.4 percentage points
(paired cluster bootstrap 95% intervals +6.0 to +27.7 and +5.2 to +25.9,
10,000 draws, seed 123). The deposited intervals both include zero.
Repeated use of this panel for model development makes these exploratory.
Native AUC compares relaxed contacts on 121 held-out biological monomers
against fresh uniform contacts (60,000 proposals per monomer, ties half).
Matching on the six extent bins covers 68.2% of native arms; three
monomers had no supported arms. Effective volume is mean(f+)^2/mean(f+^2)
over random contacts. Single-contact share is the fraction of positive
Mayer mass in the first bin. Average per structure then per cluster.

| Transfer | A strength | B strength | C strength | D strength | B2* A / B / C / D |
|---|---:|---:|---:|---:|---:|
| 4ZC3 to 2CMP | 2.13 | -0.22 | 2.22 | 0.06 | -2.85 / -2.94 / -2.77 / -3.33 |
| 2CMP to 4ZC3 | 0.06 | 3.80 | 0.12 | 2.76 | -2.55 / -2.59 / -2.63 / -2.60 |
| 7BAF to 7BAE | 2.78 | 1.22 | 3.03 | 0.90 | -3.97 / -12.88 / -3.98 / -4.14 |
| 7BAE to 7BAF | 3.36 | 4.00 | 3.21 | 2.92 | -2.39 / -2.43 / -2.41 / -2.41 |

Strength is the weakest pair score (-beta U) needed for full connectivity.
Across the held-out monomers, the cluster-mean fraction with fully attractive
networks fell from 91.8% to 89.2% (uniform) and 97.4% to 86.8% (importance).
On 7BAF to 7BAE, a separate check using `importance_b2.discover` on
`mixture-expanded-dock-1/7BAF-to-7BAE/1` and `estimate` with each fitted
model (six blocks of 60,000, seeds 81000-81005) confirmed B2* of -14.01
to -12.02 for B versus -4.48 to -4.04 for D. The 2-3 contact bin still
supplied over 99% of attraction for both relaxed fits on this transfer.
Total B3* is unresolved: minimum wedge ESS 1.02 for B and 1.19 for D.
Better discrimination is not evidence of crystal stability or nucleation.

### Seeded transfer pilot

```bash
export OPENBLAS_NUM_THREADS=1
"$P" tools/inductive/seeded_mc.py "$D" "$PWD/target/release/morph-mc" \
  "$M/geometry-generators-1.json" "$M/seeded-geometry-1" \
  geometry-D1 geometry-B1 geometry-A1 geometry-C1 --jobs 8
```

Use the relaxed target lattice only to initialize and score a 32-body
fragment, not as an input to the Hamiltonian. Release all 256 bodies or
pin the fragment and leave 224 mobile in the same volume (2.8 mM total).
One run per condition, RNG seed 1, 5,000 sweeps, sampling every 100.
For released fragments count original edges still in atomic contact
(4 A cutoff) within 4 A and 25 degrees of the initial relative pose.
For pinned fragments count distinct mobile bodies contacting the seed;
registration additionally requires matching an adjacent lattice site
within the same tolerances and contacting an expected seed neighbor.

| Transfer | Initial edges | Retained at 100, A/B/C/D | Mean attached to pinned seed, A/B/C/D |
|---|---:|---:|---:|
| 4ZC3 to 2CMP | 61 | 3/3/2/2 | 3.54/4.94/3.68/4.64 |
| 2CMP to 4ZC3 | 42 | 1/3/2/2 | 5.38/5.40/5.80/6.20 |
| 7BAF to 7BAE | 70 | 4/4/4/3 | 3.60/3.66/6.98/5.32 |
| 7BAE to 7BAF | 59 | 3/4/5/4 | 8.12/4.92/7.02/6.08 |

No original registered edge remained at sweep 5,000 in any released
run. No registered recruit appeared in any of the 800 post-initialization
pinned snapshots used for the means. These are correlated snapshots,
not independent trials. This tests finite fragments under docking and
reinsertion moves, not physical kinetics or bulk phase equilibrium.
