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
