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

### Local-move square-well ablation

```bash
cargo build --release --bin morph-mc --bin endpoint-virial
depths=(0 .0008125 .001625 .00325)
"$P" tools/inductive/seeded_mc.py "$D" "$PWD/target/release/morph-mc" \
  "$M/geometry-generators-1.json" "$M/well-local-1" geometry-B1 \
  --jobs 12 --sweeps 1000 --sample-every 50 --replicas 3 --well-scan "${depths[@]}"
"$P" tools/inductive/importance_b2.py "$PWD/target/release/endpoint-virial" \
  "$M/seeded-geometry-1/geometry-B1" "$M/well-local-b2-1.json" \
  --samples 60000 --blocks 4 --well-scan "${depths[@]}"
```

Release the same 32-body fragments with only tiny and medium local moves
(50:50). No memory, docking, uniform reinsertion, clusters or solvation.
Cross four well depths (6 A beyond atomic hard contact) with chemistry
off or frozen relaxed uniform fit B1. Three matched starts per transfer
(seeds 1-3), 96 trajectories total. Pool 696 original edges per condition.
Solution contacts count distinct pairs among the 224 initially unseeded
molecules within the 4 A atomic cutoff, averaged over 12 runs at sweep
1,000. They do not measure all interactions inside the broader well.

| Well depth (kT) | Retained at 1,000 without chemistry | With B1 | Solution contacts without / with B1 |
|---|---:|---:|---:|
| 0 | 0.0% | 73.1% | 0.42 / 5.08 |
| 0.0008125 | 1.0% | 79.7% | 0.92 / 7.00 |
| 0.001625 | 6.2% | 83.5% | 1.08 / 6.25 |
| 0.00325 | 26.3% | 85.1% | 2.17 / 9.42 |

For seed 1, B1 without a well had identical initial coordinates and model
to the previous pilot. At 100 and 1,000 sweeps it retained 223 and 157
of 232 edges locally versus 14 and 1 with the original move mix. The
comparison changes multiple moves together. Even hard shape alone retained
61.2% at 100 local sweeps across all seeds. Persistence is strongly
move-dependent and does not establish equilibrium stability.

| Transfer | B1 reduced B2 at zero / quarter / half / full historical well |
|---|---:|
| 4ZC3 to 2CMP | -3.07 / -4.82 / -7.58 / -20.21 |
| 2CMP to 4ZC3 | -2.55 / -4.86 / -9.27 / -41.02 |
| 7BAF to 7BAE | -12.71 / -19.00 / -29.32 / -80.46 |
| 7BAE to 7BAF | -2.48 / -4.78 / -9.23 / -41.86 |

Means of four independent blocks using a frozen proposal from the earlier
released pilot, with expanded uniform support and well counts even outside
the chemistry cutoff. At full depth a single draw contributed up to 22%
of a block's absolute Mayer mass; treat magnitudes as indicative. The
well alone gave mean reduced B2 between -0.10 and 0 at full depth.
Adding it to an already fitted model is not a residual refit.

### Which nonlocal proposal disrupts the fragment?

```bash
"$P" tools/inductive/seeded_mc.py "$D" "$PWD/target/release/morph-mc" \
  "$M/geometry-generators-1.json" "$M/move-scan-1" geometry-B1 \
  --move-scan --replicas 3 --jobs 12 --sweeps 1000 --sample-every 50
```

Same starts, B1, no well. Compare 72 released runs to the 12 local
controls above. Registered edges retained out of 696:

| Added moves or auxiliary state | 100 sweeps | 1,000 sweeps |
|---|---:|---:|
| None | 96.4% | 73.1% |
| Memory refresh only | 96.8% | 81.8% |
| Standalone reinsertion (5%), no memory | 76.3% | 62.6% |
| Memory + almost uniform docking | 73.7% | 63.9% |
| Memory + almost entirely guided docking | 46.1% | 27.0% |
| Memory + 50:50 docking | 4.5% | 0.3% |
| Original 50:50 docking plus standalone reinsertion | 5.3% | 0.4% |

Docking occurs on 25% of attempts when enabled; uniform mixture weights
are 1-1e-9, 1e-9 or 0.5. Standalone reinsertion is conditional on not
docking. All four seed-1 original-mix runs reproduce the pilot retention
traces at shared sample times.

A diagnostic replay of the original mix logged accepted nonlocal moves
of bodies 0-31 in the first 50 sweeps (`$M/move-trace-1`, temporary
instrumentation in `step` and `step_dock`, matching saved trajectories).
Of 331 seed molecules that jumped, 279 first jumped via uniform docking,
38 via guided docking and 14 via standalone reinsertion. Median uniform
docking jump: 246 A, energy increase 5.34 kT, log reverse/forward
proposal density ratio 21.40. The mixture can propose escape uniformly
while assigning high reverse density to a remembered pose. This
accelerates escape without implying a change to the target Hamiltonian.

### Crystal docking balance and exposed-site free energy

```bash
cargo build --release --bin crystal-probe
R="$M/move-scan-1/geometry-B1/both"
for i in 1 2 3; do
  target/release/crystal-probe balance "$R/seed-$i"
done
"$P" tools/inductive/site_free_energy.py target/release/crystal-probe \
  "$R/seed-1" "$M/site-31-1.json" --jobs 10
"$P" tools/inductive/site_free_energy.py target/release/crystal-probe \
  "$R/seed-1" "$M/site-31-ais-1.json" --jobs 12 --anneal 48 --samples 100000 --seed 97000
```

For every original seed molecule test a move to a distant hard-valid
position and its reverse at fixed memory. Reproduce initial memory from
the pilot RNG and compare it to the trajectory. Rebuild the reverse
state, recompute total chemistry and Poisson memory log density, and sum
the proposal density over all spectator anchors without spatial pruning.
Compare log target + log proposal + log acceptance in both directions.
Across 32 bodies x 4 transfers x 3 starts the maximum absolute difference
was 7.96e-13. This tests the single-body docking ratio for these states,
not the entire chain, refresh kernel or convergence.

For each B1 fragment remove body 31 (zero-based, on the convex hull of
centers in each case). Keep the other 31 bodies rigid, no solution
spectators, memory, well or solvation. Integrate the Boltzmann factor
relative to an isolated molecule over a 4 A translation ball and 25 degree
Haar cap around the original pose. Reject overlaps and require at least
one 4 A atomic contact with an original neighbor. Include all changes in
the learned pair and junction terms. The measure is d^3x times normalized
Haar probability, so the association volume K is in A^3. For an ideal
reservoir of number density rho, occupied/empty odds are rho K and
**detachment** free energy in kT is log(rho K). At 2.8 mM, equal odds
require K about 593,000 A^3.

| Transfer | Neighbors | Native insertion energy (kT) | Direct K | Direct detachment (kT) | Annealed detachment (kT) |
|---|---:|---:|---:|---:|---:|
| 4ZC3 to 2CMP | 2 | +3.83 | 7.23 | -11.31 | -11.35 |
| 2CMP to 4ZC3 | 2 | -10.20 | 55.24 | -9.28 | -9.27 |
| 7BAF to 7BAE | 3 | -4.23 | 32.99 | -9.80 | -9.64 |
| 7BAE to 7BAF | 3 | -13.47 | 4669 | -4.84 | -5.32 |

Eight independent blocks per estimator, 500,000 direct draws or 100,000
initial draws with 48 intermediate temperatures. The latter use symmetric
local moves within the registered basin. All blocks favor detachment,
but the two 7BA transfers have low effective sample sizes (28 and 13
direct, 9 and 41 annealed). Rare poses limit precision. Body 31 made a
nonlocal jump within 50 sweeps in all 12 original-mix replays. This
supports a rapid dissociation screen but does not calibrate a rate or
prove bulk instability. Check site refilling and more coordinated sites
before using retention to rank Hamiltonians.

### Held-out seed stability screen

```bash
cargo build --release --bin morph-mc --bin crystal-probe --bin endpoint-virial
export OPENBLAS_NUM_THREADS=1
S="$M/stability-2"
"$P" tools/inductive/stability_screen.py "$D" "$PWD/target/release" "$S" --jobs 24
"$P" tools/inductive/stability_screen.py "$D" "$PWD/target/release" "$S" --properties --jobs 10
"$P" tools/inductive/stability_analysis.py "$PWD/target/release/crystal-probe" "$S" --jobs 12
```

Use a fresh output directory; the screen skips completed jobs on restart.
`panel.json` identifies the same 121 held-out monomers (49 c30 clusters)
as `geometry-eval-1.json`. This time use each monomer's own relaxed form
and deposited recipe, not cross-form transfer. Release a 32-body fragment
into 224 solution molecules at 2.8 mM total. Initial solution placements
exclude atom surface gaps below 1.5 A instead of separating bounding
spheres, which can jam for elongated shapes. There are no initial
solution contacts at the 4 A center-distance cutoff; broader well
interactions can already be present. Match all initial poses across arms.
Use the original 50:50 memory docking mixture plus standalone reinsertion,
seeds 1-3, 100 sweeps sampled every 10. The third arm adds a 6 A well
at 0.0008125 kT per atom pair to frozen B1 without refitting.

`survival.json` per structure stores frame metrics and `summary.json`
reports averages over replicas, then structures within each cluster,
then clusters equally. The component uses only original edges still
registered (4 A, 25 degrees). Alternative contacts count all pairs in
the vessel with atomic contact but no matching relative pose among the
full set of directed lattice neighbors. They need not be aggregates.

| Arm | Retention at 10 / 50 / 100 | Largest component at 100 (of 32) | Alternative contacts at 100 | Structures retaining >=50% at 100 |
|---|---:|---:|---:|---:|
| Hard | 32.0 / 12.0 / 8.3% | 4.81 | 9.31 | 4 |
| B1 | 51.6 / 18.1 / 12.5% | 6.63 | 50.48 | 5 |
| B1 + quarter well | 65.0 / 33.5 / 24.9% | 10.19 | 56.16 | 17 |

At 100 sweeps the B1 gain over hard is 4.2 percentage points (paired
cluster bootstrap 95% interval 2.8-6.5); the well adds 12.4 points
(8.6-16.9), improving 98/121 structures and 42/49 clusters. The well also
adds 5.68 alternative contacts (4.61-6.76). Bootstrap: 10,000 draws,
seed 123. No arm averages even one additional lattice-like pair per
vessel at 100 sweeps. This is survival, not demonstrated regrowth.

| Initial neighbors | B1 removal cost (kT) | Additional well cost (kT) | Incident edge retention: hard / B1 / B1 + well |
|---|---:|---:|---:|
| 1-2 | 5.8 | 4.1 | 7.5 / 9.6 / 12.5% |
| 3-4 | 10.1 | 6.8 | 7.5 / 9.9 / 16.3% |
| 5+ | 16.1 | 11.2 | 7.2 / 12.2 / 27.6% |
| Full lattice coordination | 19.9 | 13.6 | 8.6 / 18.4 / 35.3% |
| Missing neighbors | 11.4 | 7.9 | 8.0 / 11.1 / 21.4% |

Removal costs are frozen seed energy differences, not free energies.
Average incident fractions per molecule first, omitting structures
without members of a bin. Even fully coordinated sites lose most edges.
The four earlier transfer proteins are the four smallest here (56-57
residues). Across clusters B1 retention correlates with residue count
(Spearman 0.72), hard atomic union volume fraction in the relaxed lattice
(-0.48), mean removal cost (0.23), and reduced B2 (0.38). Size also
correlates with hard-only retention (0.77); B1 docking acceptance drops
from 21.7% to 6.3% between smallest and largest residue tertiles.
Do not equate raw retention with equilibrium stability.

Median structure B2* shifts from -1.46 to -3.28 (60,000 common uniform
relative poses per structure including the outer well shell). These
are screening estimates; check block variation and rare-pose sensitivity
before interpreting individual values. 7RAX is the only structure above
50% mean retention with B1 but not hard: 6.3 / 53.8 / 96.7%, with
B2* -0.85 for B1 and -2.63 with the well. The other four high-retention
B1 structures (5K5M, 6IZY, 6B39, 3ARO) already pass under hard shape.

### Size series and a periodic mobility control

```bash
Z="$M/size-screen-1"
"$P" tools/inductive/size_screen.py "$D" "$PWD/target/release" "$Z" --jobs 24
"$P" tools/inductive/size_screen.py "$D" "$PWD/target/release" "$Z" --bulk --jobs 18
"$P" tools/inductive/size_screen.py "$D" "$PWD/target/release" "$Z" --analyze --jobs 12
```

Six deliberately selected cases from `stability-2`, not a population
estimate. Three starts per arm, 100 sweeps. Fix the vessel and total
population at 512 molecules and 2.8 mM, so the initial number outside
the seed decreases from 480 to 256. The size-32 arm thus differs from
the original 256-body screen. With enhanced moves, mean native-edge
retention across the six structures was:

| Seed | Initially fully coordinated | Hard | B1 | B1 + quarter well |
|---|---:|---:|---:|---:|
| 32 | 10.9% | 2.0% | 16.7% | 39.6% |
| 64 | 25.5% | 1.4% | 18.8% | 40.9% |
| 128 | 33.1% | 1.1% | 18.7% | 44.7% |
| 256 | 44.6% | 0.6% | 25.5% | 46.0% |

At 256, B1 / B1 + well retention was 97.0 / 99.1% for 7RAX,
29.7 / 88.9% for 9C3Q and 24.1 / 85.8% for 8ZIG. For 4ZC3, 7BAF
and 5T9Z both arms stayed below 1%. Larger fragments alone do not
rescue these failures. With only local moves at 256, even hard shape
retained 95.3% on average (B1 99.2%, B1 + well 99.3%).

`crystal-probe periodic` uses the same local move scales in a fixed
supercell at crystal density, without docking, memory, bath or wall.
Each cell height exceeds twice the interaction reach. All bodies move
independently; periodic copies interact through the same hard, endpoint,
junction and optional well kernels. Check initial lattice coordination
and final energy against a fresh rebuild. All arms retained 100%, but
only 11 of 214,200 hard-only proposals were accepted (4 each for the
other arms). A 0.25% linear expansion preserved the original coordination;
8ZIG and 7RAX needed additional clash relaxation with 0.05 A clearance
because dilation alone interlocked some atom pairs. With expansion,
hard-only acceptance was 493/207,000 and four structures never moved.
This is steric arrest, not evidence of equilibrium bulk stability.
`results.json` contains all 378 trajectories' sampled graph metrics.

### Contrastive vacancy pilot

```bash
export OPENBLAS_NUM_THREADS=1
"$P" tools/inductive/thermo_fit.py "$D" "$PWD/target/release" "$M/site-fit-1" \
  --training-geometry "$D/data/thermo-1" --matched-panel "$D/data/relaxed-train-1" \
  --mixture --fixed-pooling .001 --reuse-banks "$M/mixture-expanded-1" --relaxed \
  --site-samples 1200 --site-weight .01 --site-um 2800 --jobs 10
"$P" tools/inductive/site_eval.py "$D" "$PWD/target/release" "$M/site-fit-1" \
  "$M/site-eval-1.json" --site-samples 2400 --jobs 10
```

Opt in with `--site-samples`; zero keeps the original fit. Freeze the B1
pair fit (including ranking, mining and B2) and warm-start at its junction
optimum. Add a cluster-balanced term to the existing angular likelihood,
regularization and B3 penalty:
`-log[rho K_registered / (1 + rho K_registered + rho K_alternative)]`.
The unit term is the empty site. Use ideal solution number density in
inverse cubic angstroms, not a measured solubility or excess activity.

Remove one fully coordinated monomer per relaxed lattice. Enumerate all
possible contacts for center displacements up to 4 A and include their
own contacting neighbors. Draw translations and Haar rotations from
nested caps including all orientations; divide by the full mixture
density and **all** attempts, including clashes. Registered poses are
within 25 degrees and contact at least one native neighbor. Other
contacting poses in the ball are alternatives. This is a local contrast,
not a partition function for competing aggregates. Each insertion includes
wedges centered on the inserted body and on its neighbors. Reconstruct
the production energy before optimizing the signed Mayer factors.

The test uses two independent blocks per structure with paired poses
across models. Check registered effective sample size, block disagreement
and alternative hits: a zero count does not establish specificity. A frozen
cavity can inherit sub-angstrom clearances from lattice relaxation and
exclude almost all orientations. Its occupancy is not bulk coexistence.

`site-fit-1` used 227 structures in 127 training clusters. On the 121
held-out structures, average the two paired log-loss changes per structure
and then within each cluster. Mean improvement was 3.01 nats (95% cluster
bootstrap 2.53-3.50, 10,000 draws, seed 123), positive for 115/121
structures and 48/49 clusters. Pair coefficients were identical to B1.
Median absolute difference in the gain between blocks was below 0.001
nat, but median registered ESS was only 7 per test block (3 in training).
No alternative hits occurred in either split. Even the largest fitted
test-block occupancy estimate was only 0.0026. Thus this pilot mostly
rewards cohesion in a frozen cage. It cannot establish specificity or
absolute stability. The B3 penalty is soft: the already extreme mean
reduced B3 for 7BAF-to-7BAE shifted from -802 to -995. Do not promote
this fit on the vacancy metric alone.

### Two-contact growth sites

```bash
export OPENBLAS_NUM_THREADS=1
"$P" tools/inductive/thermo_fit.py "$D" "$PWD/target/release" "$M/surface-fit-1" \
  --training-geometry "$D/data/thermo-1" --matched-panel "$D/data/relaxed-train-1" \
  --mixture --fixed-pooling .001 --reuse-banks "$M/mixture-expanded-1" --relaxed \
  --surface-sites --site-samples 4800 --site-weight .01 --site-um 2800 --jobs 16
"$P" tools/inductive/site_eval.py "$D" "$PWD/target/release" "$M/surface-fit-1" \
  "$M/surface-eval-1.json" --site-samples 9600 --jobs 16
```

Choose one geometric half-space per crystal without using chemistry.
Of 256 equal-area spiral directions, take the largest gap between the
second deepest native neighbor and the deeper of the third neighbor
and the origin. Cut at the midpoint, applying the same plane to all
backing molecules. Verify exactly two contacts with the production
kernel. This represents an exposed growth site, not a predicted crystal
habit. The sampled registered basin still requires at least one of those
contacts, not necessarily both. The reservoir, remaining losses and
trial activity are unchanged.

`site_eval.py` reads the site type from the fit and compares it with
B1 on identical held-out poses. Report changes in log registered odds
against empty, log alternative odds against empty, and their difference
(log selectivity). Require alternative hits in both independent blocks
for the latter two comparisons. Average paired changes over blocks,
then structures within sequence clusters, then clusters. Bootstrap
clusters 10,000 times (seed 123). This interval measures between-cluster
variation, not bias from rare poses.

`surface-fit-1`: 215/227 training sites yielded alternatives, versus
zero in the bulk pilot. Of 121 held-out sites, 113 had alternatives in
both blocks. At weight 0.01 the following paired changes are small:

| Change vs B1 (natural log units) | Sites | Cluster mean (95% interval) |
|---|---:|---:|
| Registered vs empty | 121 | +0.0322 (0.0274, 0.0370) |
| Alternative vs empty | 113 | +0.0282 (0.0229, 0.0338) |
| Registered vs alternative | 113 | +0.0048 (0.0018, 0.0080) |

Median fitted empty probability across blocks was 99.75%. Median ESS
was about four in each bound basin, and the median absolute block
difference in selectivity gain was 0.0105, larger than the average
effect. Integrated alternative weight includes much greater orientational
volume; it is not a comparison of individual binding energies. Most
of the gain is shared cohesion, not discrimination. With the empty
state dominant, the occupancy loss gives alternatives little weight.

### Separating surface cohesion from specificity

Repeat the surface commands with output directory `surface-split-1`,
evaluation file `surface-split-eval-1.json` and the additional fit flag
`--specificity-weight .01`. Supplying this flag replaces the joint site
loss with `--site-weight` times `log(1 + 1/(rho K_registered))` plus
`--specificity-weight` times `log(1 + K_alternative/K_registered)`.
The second term is independent of concentration and a common shift of
all bound energies. Zero selects cohesion alone; omitting the flag keeps
the joint objective. The 12/227 training sites without sampled alternatives
contribute only cohesion. Keep the B1 pair coefficients, B3 penalty,
geometry, cluster weights, and sample seeds fixed.

With both coefficients 0.01, held-out mean gains vs B1 were 0.0431 in
log registered odds (121 sites), 0.0376 in log alternative odds and
0.0066 in log selectivity (113 sites with alternatives in both blocks).
Against the joint surface fit on the same draws, log selectivity improved
by 0.00181 (95% cluster bootstrap 0.00054 to 0.00316). The median absolute
block difference in this improvement was 0.00407. Both fits favored the
registered basin over all alternatives at only 5/113 sites by mean block
log odds. The split did not materially improve discrimination at these
weights; this is not a test of equilibrium growth.

### Joint refinement of surface chemistry and junctions

```bash
export OPENBLAS_NUM_THREADS=1
"$P" tools/inductive/thermo_fit.py "$D" "$PWD/target/release" "$M/surface-joint-1" \
  --training-geometry "$D/data/thermo-1" --matched-panel "$D/data/relaxed-train-1" \
  --mixture --fixed-pooling .001 --reuse-banks "$M/mixture-expanded-1" --relaxed \
  --surface-sites --site-samples 4800 --site-weight .01 --site-um 2800 \
  --specificity-weight .01 --joint-steps 100 --jobs 16
"$P" tools/inductive/site_eval.py "$D" "$PWD/target/release" "$M/surface-joint-1" \
  "$M/surface-joint-eval-1.json" --site-samples 9600 --jobs 16
"$P" tools/inductive/relaxed_eval.py "$D" "$PWD/target/release" \
  "$D/data/relaxed-test-1" "$M/surface-joint-ranking-1.json" \
  geometry-B1 surface-joint-1 --jobs 12
```

`--joint-steps` starts from the split fit, then updates all pair and
junction parameters in one L-BFGS optimization. Zero keeps the previous
sequential fit. Reuse the ranking, fixed mined negatives, chemical pooling,
regularizers and B2 penalty, plus the angular likelihood, soft B3 penalty
and both site losses. The angular reference now depends on pair chemistry;
recompute its normalization and the full B3 on the same sampled triples
at every step, including the pair-only integral and all three vertices
of closed triangles. `fit.json` records the iteration count and whether
the optimizer converged before the cap. The final pair and junction
coefficients are `mined` and `junction`; the intermediate sampling inputs
under `train/` are not the final model.

`crystal-probe site-bank --pair-basis` returns individual interface
histograms with their parent pose. Verify each pair energy against the
production kernel before reweighting. Site evaluation uses the same
held-out draws and each monomer's recipe for both fits; no crystal
information enters the exported monomer Hamiltonian.

`surface-joint-1` reached the 100-step cap without convergence (training
objective 2.471 to 0.916). Compare against `surface-split-1` on the same
two sample blocks, with the same cluster bootstrap as above. B1 scores
matched across both evaluations. Direct production rescoring with the
joint parameters on 4ZC3, 7RAX and 7BAE reproduced reweighted pair log
weights within 2e-14.

| Joint minus split, log units | Sites | Cluster mean (95% interval) |
|---|---:|---:|
| Registered vs empty | 121 | +0.590 (0.326, 0.863) |
| Alternative vs empty | 113 | +0.399 (0.124, 0.685) |
| Registered vs alternative | 113 | +0.175 (-0.135, 0.460) |

The median absolute block difference for selectivity gain was 0.920.
Only 3/113 sites favored registration over alternatives, versus 5/113
before. Median empty probability remained 99.52%. On the independent
relaxed ranking screen, accuracy fell from 63.8% to 60.2%, native AUC
from 0.770 to 0.681 and extent-matched AUC from 0.537 to 0.520. The
single-atom-pair share of positive Mayer weight in uniform contacts
rose from 3.6% to 48.6%. The soft virial penalties did not prevent
extreme transfer estimates: 7BAF-to-7BAE mean reduced B2 shifted from
-12.9 to -35.9 and B3 from -816 to -1165. This checkpoint improves
cohesion, not demonstrably selectivity; keep it experimental.

### Why the joint pilot moved attraction into one-atom-pair interfaces

```bash
OPENBLAS_NUM_THREADS=1 "$P" tools/inductive/joint_diagnostic.py \
  "$D" "$PWD/target/release" "$M/joint-audit-2" --jobs 16
```

Use a fresh directory except when resuming this exact experiment. The
diagnostic rebuilds the 227 training banks in original seed order, checks
the pair counts and both recorded objective values, and evaluates another
independent triple bank per protein (seed offset 100000). It also swaps
the first extent bin between the two fits and runs six matched 100-step
ablations from the split checkpoint. No production constraints changed.
The JSON reports score every checkpoint under the **full** objective,
even for omitted terms. `heldout.json` uses the original 121 test banks.

| Joint refinement variant | Held-out single share | Native AUC |
|---|---:|---:|
| Split start (B1 pairs) | 3.6% | .770 |
| Full | 48.6% | .681 |
| Without site terms | 48.9% | .664 |
| Without B3 | 44.6% | .658 |
| Fixed angular reference | 42.0% | .680 |
| Only B3 couples back to pairs | 38.7% | .678 |
| Only angular reference couples back | 35.9% | .636 |
| Only sites couple back | 30.0% | .729 |

All retain ranking, frozen mining, B2 and regularization. A fixed reference
uses the split pair Boltzmann weights in the angular normalization only,
not in the virials. These are finite optimization trajectories, not
converged optima or additive attributions.

* **The largest incentive was B3.** Its penalty fell 1.4150 to 0.0066,
  accounting for 91% of the net 1.5548 objective decrease. Site losses
  together fell only 0.0120. The five largest initial B3 contributions
  were salt examples. On fresh triples the penalty fell 3.054 to 0.177:
  a real reduction, but much less precise than the fitted bank suggests.
  The moving angular reference was a separate incentive: switching only
  the pair coefficients reduced angular loss from 0.0380 to -0.0661
  without changing any observed wedge score.
* **B2 constrained the total, not its allocation.** Swap just the split
  single-contact coefficients back into the joint checkpoint. B3 penalty
  stays low (0.0049), but B2 penalty jumps from 0.0205 to 1.0692.
  The reverse swap alone *worsens* the split objective (2.471 to 3.316).
  Single contacts compensated for attraction lost elsewhere.
* **The frozen negatives missed this route.** None of the 32 mined
  negatives for any of 96 salt training structures had just one atom
  pair. Re-ranking those same banks under the joint model gives 95%
  singles in the top 32 (training cluster weights restricted to salt).
  98.8% of the salt single-contact attraction is in the 3.5-4 A shell.
  On held-out salt structures the single share rose 0.36% to 88.0%
  and AUC fell .703 to .523. For polymer it rose 5.7% to 18.4% and
  AUC fell .819 to .796 (cluster-balanced within each recipe class).
  This identifies a blind spot, not proof that re-mining alone fixes it.

### Physical hard negatives vs chemical label controls

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
F="$M/negative-factorial-1"
"$P" tools/inductive/negative_factorial.py "$D" "$PWD/target/release" \
  "$M/joint-audit-2" "$F" --jobs 12
"$P" tools/inductive/factorial_eval.py "$D" "$PWD/target/release" "$F" --jobs 12
```

Reuse the joint replay banks and the original 100-step joint fit (A).
Run the same refinement from the split checkpoint with dynamic mining
(B), shuffled chemistry (C), or both (D). In B/D select the 32 strongest
physical negatives from each observed-recipe bank at **each function
evaluation**, including line searches. This changes which poses enter
the loss, not the sampled geometry. The top-32 objective is continuous
but piecewise smooth; ties follow the original stable order.

For C/D reconstruct all directed relaxed native contact graphs and
verify the original contact histograms. Permute exposed atom labels 32
times per monomer, consistently across all edges, partners and symmetry
copies. Keep coordinates, radii, contact multiplicity and shell unchanged.
Use the same 64-direction, 1.4 A probe SASA calculation as the surface
reference. Preserve composition within exposed area bins split at 5,
15 and 30 square angstroms, grouping C/N/O-sized radii (1.51-1.71 A)
and separating other radii. Leave zero-area atoms unchanged.
These are counterfactual labels, not realizable protein sequences.
Compare each native interface only to its own shuffles, with logistic
loss weight 0.125 (matching the observed half of the physical ranking
term). Never use shuffles in virials, site occupancy or MC. The pair
score is shared across the four objectives; no extent constraint is added.

Evaluate physical and matched-size decoy AUC, single-contact share,
recipe ranking, and native wins against independent shuffles (half
credit for ties). Average within sequence clusters before computing
factorial effects: dynamic = ((B-A)+(D-C))/2, shuffle = ((C-A)+(D-B))/2.
Bootstrap clusters 10,000 times, seed 123. Reuse both independent
surface-site blocks, checking A against the archived scores. These
intervals do not cover optimizer or training-shuffle variability.

All arms reached the 100-step cap. On 121 held-out monomers (49
clusters), plus the 78-pair relaxed recipe ranking screen:

| Arm | Physical AUC | Extent-matched AUC | Native vs shuffled | Single share | Recipe accuracy |
|---|---:|---:|---:|---:|---:|
| A frozen | .681 | .520 | .455 | 48.6% | 60.2% |
| B dynamic | .800 | .526 | .466 | 36.8% | 52.4% |
| C frozen + shuffled | .673 | .539 | .623 | 52.5% | 59.9% |
| D dynamic + shuffled | .799 | .552 | .614 | 38.4% | 53.2% |

Dynamic mining improved physical AUC by 0.122 (95% interval 0.106 to
0.140), but only 0.009 (-0.031 to 0.049) within extent bins. It lowered
single-contact attraction share by 42.1 points in salt and raised it by
9.0 points in polymer. Shuffling improved native vs shuffled win rate by
15.8 points (12.5 to 19.3), but not physical AUC (-0.005, -0.015 to
0.005). Thus discrimination against synthetic labels does not establish
physical selectivity. D vs A gained 0.722 in log registered odds against
empty (121 sites), but -0.010 (-0.237 to 0.224) in registered vs alternative
log odds (113 supported sites). Only 2/113 favored registration in D.
Do not interpret the higher physical AUC as evidence of stable growth.

### B1 + local four-body repetition (exploratory)

Freeze the original geometry-B1 chemistry and junctions. For each simple
contact path A-B-C-D, compare the relative transforms of AB and CD in the
monomers' frames, allowing either direction of CD. Use the larger Gaussian
similarity with squared distance equal to the mean squared displacement of
the two directed translations divided by (4 A)^2, plus
`4 sin^2(theta/2) / (15 degrees in radians)^2` for relative rotation.
Count the path and its reversal once. Subtract `endpoint_repeat` times
the sum of similarities from beta U. No target transform, unit cell, seed
identity or reference graph enters the sampler. The kernel is a geometric
prior, **not** learned chemistry. It also rewards non-native repeats.
It vanishes for fewer than four molecules, preserving B2, B3 and pair AUC.
It does not preserve the dense solution chemical potential.

An initial occupancy likelihood fit with a unit Gaussian prior on the
coefficient gave 8.61 kT per perfect repeat and a held-out log binding
gain of 127: near-irreversible binding is not a useful calibration.
Instead choose the coefficient giving zero median training-cluster mean
log odds of registered versus empty plus alternative at 2800 uM
(227 structures, one two-contact cut per structure, 2400 attempts).
This assumes a typical site is at coexistence with an ideal reservoir;
it is not a measured solubility. The resulting **1.500718115739508 kT**
is shared across proteins. Add this number as `endpoint_repeat` to a
geometry-B1 endpoint JSON to run `morph-mc`; omission disables the term.
The periodic probe does not support it.

```sh
root=/vast/xvg/crystal-inductive
out=$root/mc/repeat-site-2  # choose a new directory to reproduce
py=/vast/xvg/venvs/crystal-ml/bin/python
export OPENBLAS_NUM_THREADS=1
cargo build --release --bin crystal-probe --bin morph-mc
$py tools/inductive/repeat_site.py "$root" target/release "$out" --jobs 12
for i in 1 2 3; do
    $py tools/inductive/repeat_release.py "$root" target/release "$out" --replica "$i"
done
```

On the previously examined held-out panel (not a blind validation),
median two-block registered occupancy went from 0.000018 to 0.683.
Among 107/121 sites with alternatives sampled in both blocks, 85 vs 1
favored registration by mean log odds. Cluster-mean selectivity gain
was 14.31 (95% bootstrap interval 12.37 to 16.31). The median of the
two-block mean registered effective sample sizes was only 2.14; the
frozen, exact lattice is particularly favorable to repetition.

Release 32-body seeds in the existing 256-body docking protocol for
100 sweeps, one random protein from each of 12 random held-out clusters,
three matched starts each. Mean fraction of original registered edges
remaining rose from 15.9% to 97.2% (paired gain 81.4 percentage points,
cluster bootstrap 68.1 to 90.9). All 36 runs improved. At the last frame,
12 of 86 attached newcomers had at least two registered seed contacts
vs 0 of 299 for B1. Those 12 occurred in nine runs across six proteins.
These are final-frame counts, not independent binding events. The largest
retained seed component averaged 31.1/32, so this demonstrates short-time
stabilization and some recruitment, **not** sustained net growth. Test
non-native periodic seeds, reversibility and concentration dependence before
using the term as a crystallization predictor.

### Local repeat proposals without a repeat energy

`morph-mc run --dock-repeat-fraction f` replaces a constant fraction of
single-body docking steps with a separate MH kernel. It requires
`--dock-library` or `--memory-only`, positive `--dock-probability` and
zero/absent `endpoint_repeat`. The default is zero. The old repeat energy
is retained for reproducing the previous ablation, not used here.

Remove the selected body from the contact graph. For each directed path
A-B-C of distinct spectators at `--dock-library-gap`, put two world-frame
centers at C times A^-1 B and C times B^-1 A. Choose uniformly over this
multiset (no energy weighting or memory slots in this branch). Draw the
usual translation and rotation noise, mixed with the vessel uniform at
`--dock-uniform-weight`; use pure uniform if there are no centers. Sum all
centers including duplicates in both proposal densities. Do not resample
hard-invalid draws. The spectator paths are fixed in both directions, so
the same frozen-context MH gate applies, including the change in Poisson
mark weight when memory is active. Choosing the kernel independently of
state makes this a mixture of reversible steps, not a single proposal
whose density must also include the regular dock branch.

Matched seedless pilot (`/vast/xvg/crystal-inductive/mc/repeat-proposal-2`,
also replaying `repeat-proposal-1` with identical saved trajectories):
12 proteins from the release pilot, one start each, random placement
with only a 1.5 A surface gap, no crystal poses. Example from the worktree:

```sh
D=/vast/xvg/crystal-inductive/mc/repeat-seedless-2/baseline/4ABL
target/release/morph-mc run --shape "$D/shape.json" --seed-config "$D/seed.json" \
  --seed-count 0 --free-bodies 256 --concentration-um 2800 --no-solvation \
  --chemistry-model "$D/endpoint.json" --sweeps 100 --sample-every 10 --seed 1 \
  --dock-probability 0.25 --dock-repeat-fraction 0.5 --dock-uniform-weight 0.5 \
  --dock-sigma-translation 0.25 --dock-sigma-rotation-degrees 2.5 \
  --dock-library-gap 2.8 --dock-library-beta 0.15 --memory-only \
  --surface-prior-samples 64 --surface-prior-beta 0.3 --memory-lambda-N 32 \
  --memory-lambda-floor 1 --memory-lambda-prior 16 --memory-death 0.01 \
  --memory-sigma-translation 0.25 --memory-sigma-rotation-degrees 2.5 \
  --memory-floor-sigma 30 --memory-refresh-per-sweep 2 --out repeat-4ABL
```

Of 18,673 nonuniform repeat draws, 3,532 passed the wall and hard cores
and none were accepted. Over valid copies the mean log reverse/forward
proposal ratio was -24.75 and the mean log joint target ratio was -1.43.
The sum of acceptance probabilities was 0.0000315. No saved frame had a
repeated interface (2 A, 10 degrees) or a reference-matched edge (4 A,
25 degrees). This narrow global relocation is ineffective for discovering
repeats from solution. It does not measure the nucleation rate or show
whether a nucleus, once formed, would grow.

### Repeat-directed rearrangements inside an aggregate

Add `--dock-repeat-local` to the preceding command and choose a fresh
output directory. Only the repeat fraction changes kernel. Select uniformly
among directed simple contact paths A-B-C-D with D mobile, then choose AB
or BA with equal probability. If there is no path, stay put. Move D by a
Gaussian translation and left Cayley rotation with mean toward the selected
copy on C, capped at one joint standard deviation. Reject loss of C-D;
other contacts may change. There is no uniform branch in this kernel.

Pair each proposal with the same path and direction in reverse. For
standardized step `s`, drift `m` and eligible path count `N`, the log
proposal correction is
`log(N_old/N_new) + (|s-m_old|^2 - |-s-m_new|^2)/2`.
The Cayley Jacobian is even. `RepeatDock.path_balance` proves the resulting
per-label accepted-flow identity given these densities, with `path_log`
extracted from Lean. Rust supplies the graph counts and Gaussian residuals.

The matched 12-protein, 100-sweep pilot at
`/vast/xvg/crystal-inductive/mc/repeat-local-1/summary.json` selected this
kernel 38,734 times, found paths 32,443 times and had 21,113 valid draws
with reverse support. It accepted 3,747 (17.7% of valid draws; 11.5% of
path draws). The mean log proposal correction was -1.89, versus -24.75
for global copying. These are small rearrangements, not complete copies.
No saved frame showed a repeated interface or a reference-matched edge.
The largest connected aggregate (15 molecules, 4OPC) was not evidence of
crystal order. One short trajectory per protein cannot resolve a rate.

### Longer seedless runs and mobile fragment releases

```sh
root=/vast/xvg/crystal-inductive
python tools/inductive/nucleus_screen.py "$root" target/release \
    "$root/mc/nucleus-screen-1" --analyze-only
```

For new simulations omit `--analyze-only` and use a fresh output directory.
The same 12 B1 proteins use hard shape without solvation, 256 mobile bodies
total, 2,800 uM and aggregate-local repeats on half the dock steps. The
1,000-sweep seedless runs reproduce the pilot prefixes exactly. Across 1,200
post-initial snapshots (every 10 sweeps), no contact matched a reference
transform (4 A, 25 degrees). The largest aggregate reached 44 (5DLY).
The sole repeated pose (2 A, 10 degrees; 4MPA, sweep 450) matched edges
58-100 and 207-13 in **different** connected components.

Each release starts with a connected native fragment among the 256 bodies,
without pins. Measure the largest reference-matched component containing
any original member after 100 sweeps. Retention is the mean fraction of
original edges still contacting at their own reference transform.

| Start | Mean final | Smaller / same / larger (36 runs) | Reduced to singles | Edge retention |
|---:|---:|---:|---:|---:|
| 2 | 1.42 | 21 / 15 / 0 | 21 | 41.7% |
| 4 | 2.81 | 26 / 10 / 0 | 5 | 58.5% |
| 8 | 5.28 | 33 / 3 / 0 | 1 | 49.9% |
| 16 | 6.86 | 35 / 1 / 0 | 0 | 26.9% |
| 32 | 11.33 | 36 / 0 / 0 | 0 | 23.0% |

Final component sizes by replica (1/2/3):

| Protein | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| 6IZY | 2/2/2 | 4/4/3 | 7/7/7 | 11/14/16 | 30/31/27 |
| 4OPC | 1/2/2 | 4/3/4 | 7/7/8 | 8/13/7 | 21/22/13 |
| 4QHW | 1/1/1 | 3/1/3 | 6/7/7 | 11/8/9 | 18/19/13 |
| 4NZC | 1/1/2 | 1/1/1 | 5/2/5 | 8/5/6 | 14/7/14 |
| 8RSQ | 1/1/1 | 2/3/3 | 7/6/3 | 9/9/7 | 19/7/11 |
| 8P7F | 1/2/2 | 4/4/2 | 8/4/8 | 6/8/5 | 8/8/8 |
| 5DLY | 1/2/2 | 4/3/4 | 4/5/7 | 4/5/8 | 9/10/10 |
| 3P2W | 1/1/1 | 2/1/3 | 4/4/4 | 5/5/3 | 5/5/4 |
| 4ABL | 2/2/2 | 3/2/3 | 6/4/6 | 5/6/7 | 6/10/6 |
| 5IIZ | 2/2/1 | 2/4/3 | 4/5/3 | 7/5/2 | 5/6/9 |
| 2RCQ | 1/1/1 | 2/2/4 | 2/1/4 | 2/4/3 | 3/5/4 |
| 4MPA | 1/1/1 | 3/3/3 | 4/6/6 | 4/6/6 | 7/6/8 |

Only four releases ever had a solution body in a registered component
with an original member: 8RSQ (16, replica 1), 4ABL (32, replica 1)
and 2RCQ (32, replicas 2 and 3). Only 8RSQ had one at sweep 100.
No saved component containing an original member exceeded its starting
size. There is no observed growth crossover through 32, not a bound on
the critical size or a nucleation rate. Registration loss can reflect
distortion rather than physical separation. The finite runs do not
separate slow attachment from unfavorable equilibrium free energy.

### Quenched Gaussian chemistry pilot

See [the mathematical note](quenched-chemistry.tex) and
`formal/ReversibleSampling/Quenched.lean`. The new pair residual is a
single frozen table (`interface_residual`) per draw, not a random number
per contact or MC step. B1 junctions remain enabled. No repeat energy or
repeat proposal is used in the new arms.

```sh
root=/vast/xvg/crystal-inductive
cargo build --release --bin crystal-probe --bin morph-mc
OPENBLAS_NUM_THREADS=1 /vast/xvg/venvs/crystal-ml/bin/python \
  tools/inductive/quenched.py "$root" target/release "$root/mc/quenched-rerun" \
  --jobs 8 --release
```

Requires the existing geometry-B1, mixture-expanded-1, relaxed panels,
stability-2 and repeat-site-2 artifacts. Use a fresh output directory.
The pilot used `mc/quenched-1` for releases and `mc/quenched-diagnostic-1`
for the expanded site diagnostics; the fitted means, covariance factors
and draws agreed exactly. In `posterior.npz`, column `r-1` of
`mean[:,None] + factor @ noise` is the fixed draw for replica `r`.
The 672-channel fit used 227 structures from 127 training clusters and
54,400 comparisons (1,700 observed interfaces times 32 hard negatives,
not 54,400 independent observations).

Surface occupancy is the median over 121 previously examined held-out
structures (49 clusters) after averaging two 2,400-attempt blocks per
structure at 2,800 uM. B1 matched the stored repeat experiment on every
block. Releases use the same 12 proteins and three matched starts as the
repeat control, 32 mobile lattice members among 256 bodies for 100 sweeps.

| Arm | Registered occupancy | Original edges retained | Multiply registered / attached |
|---|---:|---:|---:|
| B1 | 1.804e-5 | 15.9% | 0/299 |
| B1 + posterior mean | 2.842e-6 | 18.6% | 0/227 |
| Quenched | 3.312e-6 | 15.5% | 0/195 |
| B1 + zero-mean posterior noise | 1.829e-5 | -- | -- |
| Annealed insertion only | 3.412e-6 | -- | -- |
| B1 + local four-body repeat | 0.683 | 97.2% | 12/86 |

No posterior draw exceeded 50% registration in any site block (256
draws shared across sites). The median across structures of block-mean
between-draw variance divided by total Bernoulli variance was 3.47e-7.
This small fraction partly reflects rare occupancy, not certainty in the
chemistry. For releases only three draws were used, one per start shared
across proteins. Their mean edge retentions were 15.8%, 16.5% and 14.4%.
The difference vs B1 was -0.33 percentage points (protein bootstrap
95% interval -2.59 to +1.74, conditional on those draws).

The learned mean **weakened binding** relative to empty by 0.80 log units
(shift -1.12 to -0.49), while registered vs alternative log odds changed
by +0.30 (-0.06 to +0.67; 107 structures with alternatives in both blocks).
These are equal-cluster means after averaging blocks; percentile intervals
resample clusters 10,000 times with NumPy seed 123. The contrastive fit
can penalize decoys without supplying the cohesion needed for growth.
This rules out a rescue in this pilot, not other kernels, physical
cooperativity or larger uncertainties. The next discriminating control is
to calibrate absolute association independently of the ranking loss,
then check solution aggregation alongside registration.

### Aeolotopic disorder at matched empirical pair weight

```sh
root=/vast/xvg/crystal-inductive
cargo build --release --bin endpoint-virial --bin morph-mc --bin crystal-probe
OPENBLAS_NUM_THREADS=1 /vast/xvg/venvs/crystal-ml/bin/python \
  tools/inductive/aeolotopic.py "$root" target/release "$root/mc/aeolotopic-1" \
  --analyze-only
```

To simulate, omit `--analyze-only` and choose a new output directory.
Requires `quenched-1`, `stability-2` and `repeat-site-2` above. For each
of the same three universal posterior draws, add an independent standard
normal field on the monomer atoms, frozen across copies and starts. The
dot product with the unit-normalized atom incidence vector gives the
interface correction. This tests a spatial prior, not a learned field.
`interface_field` is indexed by the exact atom order in `shape.json`.
See [the derivation](quenched-chemistry.tex) for normalization and the
contact offset. The repeat control has no pair contribution beyond B1.

Match the contact Boltzmann sum to B1 separately for each protein, draw
and GP arm on 60,000 uniform relative poses (random rotations and uniform
translations in the interaction ball). On another 60,000, median ratios
to B1 were 0.980 (universal) and 1.051 (field), ranges 0.856--1.579 and
0.795--1.720. Matching is exact on the fit sample only.

432 simulations: 12 proteins x 3 replicas x 4 arms x 3 starts. Same
100-sweep release protocol, matched initial poses across arms. Native
B1 and repeat trajectories reproduced the earlier controls byte for byte.
The artificial control uses a 32-body orthorhombic P1 fragment with one
monomer orientation, six translating neighbors at 3.75 A closest atom
distance and no native-matched edge. It is not coordination-matched to
the native crystal. Solution starts have no lattice poses.

| Arm | Native retention | Artificial retention | Solution contacts | Largest solution aggregate |
|---|---:|---:|---:|---:|
| B1 | 15.9% | 19.5% | 51.8 | 4.5 |
| Calibrated universal GP | 33.1% | 25.6% | 82.6 | 6.7 |
| Same GP + atom field, recalibrated | 28.6% | 25.7% | 76.3 | 6.0 |
| Local repeat | 97.2% | 93.5% | 51.8 | 4.5 |

These are final-frame means. Neither GP recruited a multiply registered
newcomer at the endpoint. Repeat recruited 12 on native and 6 on artificial
fragments. No seedless snapshot registered or repeated a contact.

The universal draw was unchanged from the 15.5% quenched pilot except
for the fitted constant (mean -1.80 kT per contact). Relative to B1 its
native retention improved 17.3 percentage points (95% interval 7.9 to
27.4). Adding the atom field to the calibrated GP changed native retention
by -4.5 points (-9.5 to +0.4), artificial retention by +0.2 (-2.9 to +2.7),
and seedless contacts by -6.4 (-9.4 to -3.4). The native-minus-artificial
contrast changed by -4.7 points (-11.4 to +1.6). Resample proteins after
averaging matched replicas, 10,000 draws, seed 123; intervals condition
on these universal draws. Restricting to the 25 pairs from 9 proteins
with both validation ratios within 20% of unity gives +11.3 points for
universal vs B1 and -3.2 for field vs universal. This sensitivity subset
is exploratory.

Thus increasing absolute cohesion helped retention but also favored
disordered contacts. Random surface heterogeneity did not add detectable
native stabilization. Strong retention of a deliberately non-native
lattice shows that the repeat term can stabilize periodicity without
identifying a native structure. None of these endpoints establishes
equilibrium stability or spontaneous growth.

### Seedless emergence and selection of the energy tail

```sh
export OPENBLAS_NUM_THREADS=1
py=/vast/xvg/venvs/crystal-ml/bin/python
mc=/vast/xvg/crystal-inductive/mc
out=$mc/gp-emergence-1
# For a fresh run only, choose a new out and run:
# $py tools/inductive/gp_emergence.py "$mc/aeolotopic-1" target/release "$out"
$py tools/inductive/gp_order.py "$mc" target/release "$out"
$py tools/inductive/gp_tail.py "$mc" target/release "$out"
```

Extend the calibrated universal GP arm, without atom field, pinned poses,
repeat energy or repeat proposal. All 36 random solution trajectories
(12 proteins, three draws paired with three MC starts, 256 bodies at
2,800 uM) reproduced their first 100 sweeps and continued to 1,000.
No reference poses enter the launch. The three realizations per protein
are not independent starts of one fixed Hamiltonian.

Inspect all contacts every ten sweeps. In a given aggregate, mark an edge
if another distinct edge has a similar relative transform in either
direction. Measure the largest component of the marked edges, without
requiring a particular lattice. A large component would be a candidate,
not proof of periodicity. Check native poses separately.

The mean largest aggregate grew from 6.7 at sweep 100 to 30.5 at 1,000,
peaking at 169 (8RSQ, draw 2). No in-aggregate repeat at 2 A/10 degrees
occurred in 3,600 post-initial frames. Two frames matched across separate
aggregates. At 4 A/25 degrees, 44 frames in nine trajectories had an
in-aggregate repeat but the largest marked component was three molecules.
Only seven frames had any native match, one edge each (5DLY draw 1,
4MPA draw 2). As a sensitivity check the strict detector recovered
networks of 28--34 and 26--32 bodies respectively from native and
artificial repeat-energy controls at sweep 100. No crystal was observed;
this does not exclude slower nucleation or more disordered lattices.

For each draw define the favorable tail by the fifth percentile of
production pair energy among contacts in the independent dilute validation
half. This is not the total energy including junctions. Across 27,690
observed pair episodes and 479,075 contact observations, average fractions
within runs then equally over replicas and proteins:

| Reference or observation | Tail fraction |
|---|---:|
| Uniform valid contacts including ties | 5.15% |
| Isolated pair, Boltzmann reweighted on the same bank | 35.28% |
| First saved contact of each episode | 9.54% |
| Entry classification weighted by observed episode length | 13.34% |
| All occupied contacts | 30.94% |
| Contacts after sweep 500 | 32.71% |

Thus +3.80 percentage points reflect episode-length weighting and
+17.61 points reflect net switching into the tail during observed
episodes. Both were positive for all 12 proteins. Of consecutive
non-tail to tail crossings by the same pair, 87.7% stayed within
4 A/25 degrees. For new tail vs other contacts, 90.7% vs 73.3% remained
in contact near the original pose ten sweeps later (exclude terminal
arrivals). Paired gain +17.4 points, 95% protein bootstrap +14.4 to
+20.5, seed 123, 10,000 draws. The saved-frame spacing obscures short
events; these are not physical rates. See the [episode identity](quenched-chemistry.tex).

### Does selecting a packing stabilize it after release?

```sh
export OPENBLAS_NUM_THREADS=1
py=/vast/xvg/venvs/crystal-ml/bin/python
mc=/vast/xvg/crystal-inductive/mc
out=$mc/packing-selection-1
$py tools/inductive/packing_selection.py "$mc/aeolotopic-1" target/release "$out" --analyze-only
```

For a fresh run omit `--analyze-only` and use a new output directory.
Generate 64 sterically valid orthorhombic P1 lattices per protein without
reference poses. All have three independent translations at closest
approach 3.75 A, no other contacting images, and the same 32-body cut
with 20, 20 and 23 edges along the three axes. Select the minimum sum
of **pair** energies for the cut, then release all molecules under the
full corresponding calibrated Hamiltonian including B1 junctions, without
repeat energy or repeat proposals. Random controls use the same candidate
bank. For the wrong-field control change only the atom field used to
rank candidates (cycle to the next draw), keeping the universal weights
and the actual release Hamiltonian unchanged. All cuts have the same
number of edges so constant offsets cannot affect ranking. In 10 of
36 comparisons the matching and wrong fields chose the same packing.

180 releases at 2,800 uM, 256 mobile molecules, 100 sweeps, 12 proteins
and three replica/draw pairs. The initial energy includes junctions;
retention counts original edges at their own relative pose (4 A/25 degrees).

| Release model | Selector | Initial kT/body in fragment | Retention | Largest retained component |
|---|---|---:|---:|---:|
| Universal GP | Random | -7.21 | 23.9% | 11.2 |
| Universal GP | Matching | -10.42 | 25.5% | 11.2 |
| GP + atom field | Random | -6.10 | 21.2% | 10.3 |
| GP + atom field | Wrong field | -9.20 | 25.4% | 11.2 |
| GP + atom field | Matching | -10.65 | 28.0% | 12.1 |

Matched versus random: universal +1.7 percentage points (95% interval
-1.2 to +5.1), atom field +6.8 (+1.7 to +12.6). Matching versus wrong
field: +2.6 points (+0.5 to +4.7), positive for 9/12 proteins. Intervals
resample proteins after averaging replica differences, 10,000 draws,
seed 123. They condition on this bank and these draws. The matched field
retained 74.7% at sweep 10, 39.9% at 50 and 28.0% at 100. Lower starting
energy and slower initial loss do not establish a stable phase.

Post-screen follow-up: only 6IZY retained at least 95% in each matched
field run. Extend its 15 trajectories using a fresh output directory
and `--ids 6IZY --sweeps 1000 --replay "$out"` instead of `--analyze-only`.
The results in `mc/packing-selection-6IZY-1` reproduced all 100-sweep
prefixes. Matched-field retention went from 96.8% at sweep 100 to 87.8%
at 500 and 67.7% at 1,000 (71.4/50.8/81.0%). At 1,000 the wrong field
gave 67.2% and random selection 49.2%. Universal-only selection gave
50.3% vs 51.3% random. No saved frame in these 15 runs showed a newcomer
with two registered contacts to the original fragment. This is one
post-selected protein, not an independent replication.

### Does a wider local basin predict survival?

Re-rank the same 64 P1 cuts per protein by the frozen-neighbor cell
integrals in `quenched-chemistry.tex`. This changes only the initial
packing, not the release Hamiltonian or proposal. The score integrates
half pair energies over 0.75 A and 3 degrees, not collective motion or
junctions. Two scrambled Sobol blocks of 8,192 poses each share samples
across candidates. Zero displacement reproduced the static pair sum for
every candidate and draw.

```sh
mc=/vast/xvg/crystal-inductive/mc
OPENBLAS_NUM_THREADS=1 python tools/inductive/thermal_selection.py \
  "$mc/packing-selection-1" target/release "$mc/thermal-selection-1" --analyze-only
```

Omit `--analyze-only` with a fresh output directory to regenerate.
Each entry below averages 12 proteins x three fixed draws, static to
cell selection, at sweep 100. Intervals use the paired protein bootstrap
above. The retained component uses original edges; the strict repeat
component is detected without the reference.

| Release | Retention | Gain (95% interval), points | Largest retained | Largest strict repeat |
|---|---:|---:|---:|---:|
| Universal GP | 25.5 to 28.5% | +2.95 (+0.66 to +5.42) | 11.2 to 12.6 | 9.5 to 11.3 |
| GP + atom field | 28.0 to 28.7% | +0.71 (-0.49 to +2.03) | 12.1 to 12.7 | 10.6 to 11.3 |

In table order, 27/36 and 28/36 choices changed. Unchanged choices
replayed byte-identically. Block winners agreed in 31/36 and 34/36;
median absolute block differences over all rankings were 0.016 and
0.016 kT/body (95th percentiles 0.059 and 0.063). Selected-site weight
ESS had medians 1,178 and 1,104, minima 39 and 48. Selecting on one
block and scoring on the other lowered the score relative to static
selection by 0.68 and 0.63 kT/body despite *higher* static pair energies
(+1.17 and +1.30 kT/body for pooled winners). These are quadrature
diagnostics, not errors on the physical free energy.

Only 6IZY reached 80% retention in either arm, all three draws under
both selectors. The universal GP gain appeared after the initial loss:
at sweep 10 cell selection retained 71.0% versus 73.3% for static
selection. The modest later benefit is not evidence that atom-specific
disorder is necessary or that a crystal grows.

For the same post-selected 6IZY, use `packing-selection-6IZY-1` as
source and `--replay "$mc/thermal-selection-1"` instead of `--analyze-only`.
All six runs in `thermal-selection-6IZY-1` reproduced their short prefixes.
Universal cell-selected retention fell from 90.5% at 100 to 75.7% at
500 and 69.8% at 1,000 sweeps (58.7/69.8/81.0%, versus 50.3% mean
for static selection). With the atom field it fell from 96.3% to
72.0% to 61.4% (57.1/61.9/65.1%, versus 67.7% static). The two blocks
agreed on the winner in **none** of the three universal draws and two
of three field draws. These outcomes describe the specific pooled
choices, not a converged optimum. Across 606 saved frames no bath
protein made even one contact matching the starting lattice templates
with an original fragment member. Remaining connected cores are
evidence of persistence, not growth or equilibrium stability.

### Does a packing benefit specifically from its own frozen chemistry?

`mc/collective-selection-1` reuses the 12 proteins and 64-candidate
P1 banks, **not** the previous atom fields. Fix universal GP draw 1.
For each protein, draw two independent standard normal atom fields A
and B (NumPy seeds `[int(pid,36),851,i]`, i=1,2). U has no atom field
but retains the GP draw. Refit each scalar contact offset against B1
on the original dilute fit bank, without reference to release outcomes.

For each of U, A and B, select the lowest joint dimer score from
`quenched-chemistry.tex`. Each original neighboring pair moves together
in a 12-dimensional pose integral with all other sites fixed. Use two
4,096-point Sobol blocks, seeds 1041 and 1042. This allows correlated
local motion, not arbitrary collective rearrangement. The score uses
pair energies only. At zero motion the fractional cover reproduced
the Rust static sum for all 2,304 rankings. For 768 displaced dimers
from 6IZY, 4MPA and 8RSQ, independent Rust evaluation of all 61
incident pairs reproduced finite energies and hard exclusions.

Cross all three choices with all three release Hamiltonians. Each
release has 32 fragment and 224 bath molecules, no lattice bias or
restraint, and the same MC seed (71). Check identical starting poses
across release models for each packing. Duplicate selections are
retained in the paired estimand, not counted as independent draws.
Primary endpoint: fraction of original registered edges at sweep
300. For packing selector i and release j, compare the matched mean
of AA and BB against the swapped mean of AB and BA. This cancels
additive packing and release effects. Compare separately against AU
and BU (same packings without disorder), UA and UB (same release
fields, universal selection) and UU (universal throughout). Bootstrap
proteins, not runs, using 10,000 draws and seed 123. The panel and
universal coefficients are reused; this is not a new protein holdout.

```sh
mc=/vast/xvg/crystal-inductive/mc
out="$mc/collective-selection-1"
export OPENBLAS_NUM_THREADS=1
python tools/inductive/collective_selection.py "$mc/aeolotopic-1" target/release "$out" --analyze-only
```

To regenerate, first omit `--analyze-only` with a fresh output path,
then use `--verify-choices` and finally `--analyze-only`. Verification
uses four independent 8,192-point blocks (seeds 2101-2104) to rescore
only the three released choices, never to select replacements.

**Results.** A and B chose different packings for all 12 proteins.
The two selection blocks agreed on 11/12 U, 12/12 A and 12/12 B
winners. On fresh points both fields preferred their own choice among
the three released packings in every protein, by a mean 1.49 kT/body
relative to swapping. Joint motion shifted the score by a median
-0.12 kT/body versus singletons but changed only 1/36 preferences among
these three choices. This is not a convergence guarantee: minimum
per-packing dimer ESS had median 4.8 (worst 1.4) at selection. On the
independent rescoring grid the corresponding median over all nine
combinations was 13.0 (worst 1.3). Dilute validation weight ratios
relative to B1 ranged from 0.83 to 1.66 despite fit-bank matching.

| Selection / release | Sweep 10 | 100 | 300 | Matched minus row at 300, percentage points (95% bootstrap) |
|---|---:|---:|---:|---:|
| Matched AA, BB | 71.9% | 30.9% | 18.45% | — |
| Swapped AB, BA | 61.8% | 26.1% | 16.20% | +2.25 (0.00 to +4.30) |
| Remove field AU, BU | 69.2% | 25.8% | 15.81% | +2.65 (+0.13 to +5.36) |
| Universal choice UA, UB | 67.5% | 27.7% | 17.20% | +1.26 (-2.45 to +5.69) |
| Universal throughout UU | 72.5% | 32.5% | 20.77% | -2.31 (-5.36 to +0.46) |

The primary crossover was positive for nine proteins, zero for one
and negative for two. Its lower interval endpoint is effectively zero.
The largest retained component averaged 8.79 bodies matched versus
8.04 swapped and 9.92 UU at sweep 300. No bath protein made two
simultaneous registered contacts to the starting fragment in any saved
frame across 108 releases. The fields select compatible packings and
slow early loss relative to a mismatch, but there is no demonstrated
advantage over optimizing without them, nor evidence of sustained growth.
This tests two fresh fields per protein with one common GP draw and
one MC seed, not the existence of quenched chemistry in real proteins.

### Crystal versus seedless aggregate: joint restricted free energies

`mc/basin-competition-1` uses the same U, A, B models and P1 choices as
the field crossover. For each protein and model run 256 free bodies
from solution (seed 93, 1,000 sweeps). Use the last saved frame with a
connected component of at least N bodies. In its largest component
start at maximum degree and add sites by most links into the cut, then
degree, breaking ties by index. This selects no energies or interface
orientations. All 36 runs yielded an eight-body cut; 15 yielded a
32-body cut. None of these cuts had a strict repeated edge. Use only
proteins with all three competitors at each size. These are finite-time
aggregates, not equilibrated amorphous phases.

Cross the three reference pairs with all three Hamiltonians. For each
reference integrate **all** molecules jointly in 0.75 A translation
balls and 3 degree Haar caps. Keep hard exclusion, pair chemistry and
all endpoint junctions, without repeat energy, solvation or bath.
`crystal-probe basin` estimates hard accessible mass by sequential
insertion (four trials per particle per site) and tempers chemistry
over 16 steps with resampling and a shuffled Metropolis sweep per step.
Use 128 particles, four independent blocks (seeds 1951-1954 shared
across conditions). Pool mass estimates before logging within each
realization. See `quenched-chemistry.tex` for the estimator and scope.

```sh
cargo build --release --bin crystal-probe --bin morph-mc
mc=/vast/xvg/crystal-inductive/mc
out="$mc/basin-competition-1"
basins() {
  OPENBLAS_NUM_THREADS=1 python tools/inductive/basin_competition.py \
    "$mc/collective-selection-1" target/release "$out" "$@"
}
basins --analyze-only
basins --analyze-only --match-contacts
basins --analyze-only --size 32
```

To regenerate use a fresh `out`, run `basins` for the seedless controls,
then replace `--analyze-only` with `--compare` in each command.

Define G = (F_aggregate - F_crystal)/N, positive for a lower local
crystal free energy. Units below are kT per molecule. Matched means
average AA and BB. Swap or remove the field on **both** structures
without changing the reference pair. UU instead chooses both structures
without atom disorder. Intervals resample proteins as in the crossover.

| Cut | Proteins | G, UU | G, matched | Matched minus swapped | Matched minus field removed | Matched minus UU |
|---|---:|---:|---:|---:|---:|---:|
| 8, full cube | 12 | 2.799 | 3.110 | 0.680 | 0.449 | 0.311 |
| 8, equal initial edge count | 12 | 0.684 | 0.636 | 0.216 | 0.181 | -0.048 |
| 32, full cut | 4 | 3.994 | 4.439 | 1.087 | 0.711 | 0.446 |

On the full cube, restoring the selecting field lowers the crystal
free energy by 0.649 and the aggregate free energy by 0.200. Their
difference is +0.449 (95% interval +0.250 to +0.659). But the cube
has 12 initial contacts versus 7-9 in solution. As a post hoc control
replace the cube by a connected eight-site cut of the **same** P1
packing with the aggregate's edge count and balanced axis counts.
The 432 aggregate block results replayed exactly. This changes the
shape of the cut too, not only the edge count; contacts can fluctuate
within the caps.

At equal initial counts the matched gap is positive for 11/12 proteins.
Its mean falls by 2.473 (2.349 to 2.601). The matching advantage over
swapping remains +0.216 (+0.017 to +0.418), but the gain over removing
the field is +0.181 (-0.004 to +0.378), and versus UU it is -0.048
(-0.312 to +0.251). The latter comparison on full cubes was +0.311
(-0.001 to +0.599). Applying the fields to the original U references
instead of selecting new structures changes G by -0.310 on full cubes
and -0.098 on contact-matched cuts. Thus chemistry and the choice of
packing interact; adding disorder alone is not a general stabilizer.

Only 4OPC, 4QHW, 6IZY and 8RSQ qualified for the complete 32-body
comparison. Their crystal cuts have 63 initial edges versus 31-35 for
aggregates. This selected subset is not evidence for size scaling.
Median between-block population SD of log mass per molecule was 0.060,
0.040 and 0.054 in table order; minimum incremental ESS was 36.8,
36.8 and 13.4 of 128. Two disjoint block halves gave matching-minus-
swapped estimates of 0.733/0.624, 0.250/0.186 and 0.975/1.067.
These are diagnostics, not guarantees against common sampling bias.

The periodic packings were selected from 64 candidates; the solution
competitor comes from one trajectory per field. Neither search covers
all basins. Comparing one labeled basin per structure omits the
configurational entropy of competing aggregates, bulk coexistence and
the cost of recruitment. Do not interpret G as a nucleation driving
force or a positive crossover as proof of crystallization.

### Coupled replicas on fixed basin libraries

`mc/replica-entropy-1` tests whether increasing the atom-field amplitude
reduces the **between-basin** entropy of aggregates more than that of
periodic packings. Hold the library fixed. Changing the candidates
at each amplitude would confound the search algorithm with the field
response. This measures reweighting of sampled states, not the number
of structures the search missed.

For each of the same twelve proteins:

1. Take 16 unranked, distinct P1 references from the geometry bank,
   using the seven-edge eight-site cut. For the other family grow 16
   connected, induced eight-site trees with no strict repeated edge.
   Sample shuffled frames at sweeps 300-1,000 of four **no-atom-field**
   trajectories (`gp-emergence-1` replicas 1-3 and `basin-competition-1`
   U seed 93). Randomize root and frontier, excluding repeated sets of
   body indices within a run. None of these choices uses the new fields.
2. Within each family, reject any candidate whose representative
   can match all eight poses of a retained candidate under the conservative
   cap bound in `quenched-chemistry.tex`. For every choice of anchors
   match sites one-to-one by relative position and orientation; Q is
   the largest matched fraction. This is invariant to global motion
   and molecule numbering. The largest cross-family Q was 1/8 for
   every protein. All 384 references had seven contacts in the Rust
   kernel; the count is not constrained during integration.
3. Hold universal GP draw 1 fixed and draw two fresh Gaussian fields
   (`[int(pid,36),912,i]`, i=1,2). Scale the **same** fields to sigma
   0, 0.5, 1 and 1.5. Match the integrated contact weight to U on the
   original dilute fit poses separately for each protein, field and
   amplitude. Direct Rust evaluation reproduced the intended fit
   offsets and validation ratios to within 4e-15. On independent poses
   ratios to U ranged from 0.86-1.09, 0.71-1.16 and 0.47-1.74 at the
   three nonzero strengths. Do not assume exact population B2 matching.
4. Run the full joint cap integral above with two blocks of 96 particles,
   16 steps, seeds 3021 and 3022, sharing the hard reference. Pool the
   two mass estimates before taking logs. Normalize each family's 16
   masses **within each field**. Average quenched observables over the
   two fields, then bootstrap paired protein changes (10,000 draws,
   seed 123). The 5,376 SMC blocks are not independent protein replicates.
5. Sum the 16 x 16 coupled weights exactly conditional on those masses
   and the representative Q matrix. The coupling is constant within
   each pair of caps. `summary.json` contains fixed-reference and
   symmetric log generating functions and mean overlaps at beta epsilon
   0, 1/8, 1/4, 1/2, 1, 2, 4. Q = 1 gives exact label matching; also
   report the fixed-reference cost for Q >= 3/4. Use natural logs.

```sh
mc=/vast/xvg/crystal-inductive/mc
OPENBLAS_NUM_THREADS=1 python tools/inductive/replica_entropy.py \
  "$mc" target/release "$mc/replica-entropy-1" --analyze-only
```

Omit `--analyze-only` with a fresh output directory to regenerate.
Inputs include `aeolotopic-1/settings.json`, `collective-selection-1/summary.json`,
`gp-emergence-1` and `basin-competition-1`; build `endpoint-virial`
and `crystal-probe` in release mode.

**Results (natural logs per molecule).** A = aggregate, C = crystal.
G is the log mass of C minus that of A per molecule, summing all 16
basins in each library. Entropic change is the change in sC - sA.
Positive changes favor the crystal. The last two columns are a
separate decomposition of the change in G: change at fixed baseline
occupancies plus the C-minus-A gain from reweighting, measured by
KL(baseline || new) / 8. See `quenched-chemistry.tex`.

| sigma | sA | sC | G | Change in G | Entropic change | Fixed | Reweighting |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.214 | 0.188 | -0.048 | 0 | 0 | 0 | 0 |
| 0.5 | 0.174 | 0.159 | -0.016 | 0.032 | 0.011 | -0.035 | 0.067 |
| 1 | 0.144 | 0.115 | 0.121 | 0.169 | -0.004 | -0.016 | 0.185 |
| 1.5 | 0.122 | 0.082 | 0.290 | 0.338 | -0.014 | 0.037 | 0.301 |

At sigma 1 the entropy contribution is -0.004 (95% paired interval
-0.046 to +0.043). For Q >= 3/4 the corresponding change in relative
high-overlap cost is -0.020 (-0.060 to +0.023). Neither supports
preferential loss of aggregate entropy. Separate SMC blocks give
+0.003 and -0.011 for the entropy contribution; disjoint eight-state
halves of the bank give -0.018 and +0.0002. The minimum incremental
ESS was 15.3 of 96; median between-block SD of log mass per molecule
was 0.027, 95th percentile 0.097. These checks do not rule out
finite-population bias, especially for the largest weights.

The gain in G at sigma 1 is +0.169 (+0.061 to +0.273). Holding
baseline occupancy fixed gives -0.016 (-0.121 to +0.109); relative
reweighting contributes +0.185 (+0.090 to +0.286). With beta epsilon
0.25, fixed-reference mean Q is 0.774 (A) and 0.818 (C); symmetric
coupling gives 0.832 and 0.904. Without coupling, exact state agreement
for two copies with the same versus different fields is 0.478 versus
0.229 (A), 0.553 versus 0.139 (C). This is field-specific selection,
not evidence for a sharp transition.

Restricting to the 18 fields from 11 proteins with independent dilute
ratios within 20% at every amplitude gives entropy and G changes of
-0.009 and +0.143 at sigma 1. The search does not include aggregates
formed under the new fields. The 16-state maximum entropy of 0.347
per molecule limits the comparison: this is neither a bulk complexity
estimate nor an equilibrium phase diagram.

### Reselection with field-adapted competitors and released crystals

```bash
mc=/vast/xvg/crystal-inductive/mc
for stage in solution crystal aggregate release analyze; do
  OPENBLAS_NUM_THREADS=1 python tools/inductive/reselection.py \
    "$mc/replica-entropy-1" target/release "$mc/reselection-1" \
    --stage "$stage" --jobs 12 || break
done
```

Use a fresh output directory for generation; rerun only `analyze` for
existing results. Requires `morph-mc` and `crystal-probe`. Keep the
original 16 references and SMC blocks. Extend the same geometric P1
bank and add eight disordered cuts from each of three discovery
Hamiltonians: universal GP (U), and the two calibrated sigma-1 fields
(A, B). Start 256 free monomers at 2800 uM without solvation, paired
across Hamiltonians (seed 314). Shuffle frames from sweeps 300 through
1000, alternating sources U/A/B. If a source runs out of distinct cuts,
generate another paired triplet. As before, take eight-body induced
trees without strict repeats and reject potential overlaps within each
family. Select cuts without inspecting their SMC scores. Reevaluate
each new reference under all three Hamiltonians, using two blocks of
96 particles and 16 tempering steps. The nested prefixes of length
28 and 40 add equal numbers from each discovery source.

Independently for U, A and B, maximize the pooled eight-body P1
partition estimate over 40 choices. Release the corresponding 32-body
fragment (63 initial contacts) with 224 solution monomers under each
Hamiltonian for 1000 sweeps without restraints, using seed 315. Replay
identical choices only once. Measure original edges in register
(4 Angstrom, 25 degrees), their largest connected component, the
largest component of strictly repeated contacts anywhere (2 Angstrom,
10 degrees), and simultaneous template matches to the original fragment
by a single newcomer. Sample every ten sweeps. Average fields and, for
the late window, frames 500 through 1000 before bootstrapping proteins.
The 12 proteins, not the correlated cuts, frames or fields, are the
resampling units. One release seed does not quantify kinetic variability.

**Results.** Seed 317 supplemented 2RCQ and 4MPA (five of 288 new
trees). At 40 states the field-induced change in relative crystal log
mass per molecule is +0.021 (95% paired interval -0.047 to +0.089),
versus +0.169 at 16. Separate SMC blocks give +0.018 and +0.016;
their crystal winners agree for 8/12 U, 10/12 A and 12/12 B. Minimum
incremental ESS among new integrations is 11.8 of 96. Agreement is not
a bound on population bias.

At fixed size (40 crystals, original 16 aggregates plus eight trees),
changing only the source of those eight trees gives +0.201 for U,
+0.172 for the opposite field and +0.003 for the matching field.
Scored alone, eight matching trees have +0.379 more log mass per
molecule than eight opposite-field trees (0.256 to 0.500). The
disordered competitor adapts too. This is not just a size effect.

In the 102 distinct releases, matched retention averages 13.3% over
sweeps 500-1000 versus 8.7% swapped and 11.1% all-U. The matched
minus all-U contrast is +2.2 percentage points (0.4 to 3.9) over
this exploratory window but +2.3 (-0.3 to 4.8) at sweep 1000.
At that endpoint the matched mean largest registered component is
6.6 of 32 and the largest strict repeat component averages 4.5.

Run `--stage confirm` after `release` for the post hoc 6IZY crossover
(seeds 320-323, same three choices). At 1000 sweeps the eight matched
runs retain 60-83% of edges and 26-32 connected original molecules.
The universal choice under the same fields retains 78.8% on average,
versus 72.0% matched. No two-contact recruitment occurred in either
batch. See `docs/quenched-chemistry.tex` for the full crossover matrix.

### Cycle rank and repeated interfaces

```bash
mc=/vast/xvg/crystal-inductive/mc
for stage in prepare score siblings analyze; do
  OPENBLAS_NUM_THREADS=1 python tools/inductive/cycle_selection.py \
    "$mc/replica-entropy-1" "$mc/reselection-1" target/release \
    "$mc/cycle-selection-2" --stage "$stage" --jobs 12 || break
done
```

Use a fresh destination for generation, or just `analyze` for existing
blocks. Use the solution trajectories above (314, plus 317 for 2RCQ
and 4MPA). Shuffle frames from sweep 300 onward. Search up to 3000
eligible connected induced sets per frame for eight-body cuts with
7, 8, 9 or 12 contacts. Take at most one per count per frame, up to
12 candidates per count and source, excluding strict repeats. Reject
potentially overlapping pose caps within each library. Keep up to four
per discovery Hamiltonian, balanced across U/A/B. Use an equal-length
prefix of the geometric P1 bank at each rank. The minimum supported
size across compared ranks sets both family sizes for each protein.
This bounded search need not find every possible cut.

`summary.json` compares the change in crystal-minus-aggregate log mass
per molecule on turning on the fields, relative to the same change for
trees. Use the previous SMC settings and bootstrap proteins, not cuts.
Nine proteins supported one loop, with 3-12 states per library.
The first-loop contrast was +0.191 (95% interval +0.078 to +0.321;
seven positive proteins). Separate blocks gave +0.160 and +0.211;
minimum incremental ESS was 8.3/96. The aggregate shift fell by 0.147
while the crystal shift rose by 0.044. The fixed-occupancy and
reweighting contributions to the contrast were +0.066 and +0.125.
The relative entropy contribution changed by -0.081, not a selective
loss of disordered entropy.

`siblings-summary.json` uses the same cyclic aggregates where a
nonrepeating tree can be made by replacing one degree-two cycle
vertex with an external leaf in the same frame. Rebalance by discovery
source. Across 60 pairs from eight proteins the contrast was +0.143
(+0.002 to +0.313; separate blocks +0.135 and +0.155). The four
proteins supporting two cycles (4QHW, 5DLY, 6IZY, 8RSQ) gave +0.022
and -0.111 for one and two cycles relative to trees. No rank-five
comparison was supported. The apparent first-loop effect depends on
the panel and library size; this is not evidence of monotonicity or
growth. See the manuscript for the distinction between observed loop
closure and compatibility of independently preferred interfaces.

### Fresh trajectory and packing banks for the cycle test

```bash
mc=/vast/xvg/crystal-inductive/mc
out="$mc/cycle-replication-1"
export OPENBLAS_NUM_THREADS=1
python tools/inductive/cycle_replication.py "$mc/replica-entropy-1" \
  "$mc/reselection-1" target/release "$out" --jobs 12
for seed in 404 405; do
  for stage in prepare score siblings analyze; do
    python tools/inductive/cycle_selection.py "$mc/replica-entropy-1" \
      "$out/$seed" target/release "$out/$seed/cycles" \
      --stage "$stage" --jobs 12 || break 2
  done
done
python tools/inductive/cycle_replication.py "$mc/replica-entropy-1" \
  "$mc/reselection-1" target/release "$out" --original "$mc/cycle-selection-2"
```

Generate in a fresh directory. The last command alone regenerates
`intervals.json` from completed summaries. Seeds 404 and 405 use P1
indices 12-23 and 24-35 respectively (zero-based, after the original
0-11). If the overlap test rejects a P1 cut, truncate to the last
complete triplet before it. Keep the original proteins, calibrated
fields, SMC settings and geometric selection rules. These are new
trajectory and packing samples, not independent proteins or new fields.

The primary replication estimate is the average first-loop contrast
over fresh banks within each supported protein, then over proteins.
For rank two, compute both the difference from trees and the increment
from rank one on the same eligible subset, with the same library
sizes. The shared-core control and the intersection of all three
panels are sensitivity analyses. Report pointwise 95% Student intervals
using the standard deviation of protein means divided by the square
root of the number of proteins. The bootstrap is also saved. Neither
method corrects selection on availability of cyclic fragments.

| Contrast (log mass per molecule) | Original, n | Fresh, n | Fresh 95% interval |
|---|---:|---:|---:|
| First loop minus tree | +0.191, 9 | +0.017, 10 | [-0.202, +0.236] |
| First loop minus sibling tree | +0.143, 8 | -0.003, 8 | [-0.140, +0.133] |
| Two loops minus tree | -0.111, 4 | +0.027, 5 | [-0.153, +0.207] |
| Two loops minus one loop, matched panel | -0.133, 4 | -0.092, 5 | [-0.254, +0.070] |

The fresh first-loop effects were +0.101 and -0.014 separately;
their RMS difference on eight shared proteins was 0.350. On the seven
proteins common to all three banks, the original +0.129 became -0.008.
The original and fresh banks combined give +0.109 [-0.095, +0.313]
over 11 proteins. Minimum incremental ESS was 4.5/96 among the 6552
new SMC blocks; the two block estimates in each fresh bank were
(+0.122, +0.069) and (-0.045, +0.033). Finite-particle bias remains
possible. The first-loop preference did not replicate; neither an
explicit repeat energy nor an assumption of periodicity enters the
solution simulations.

### Calibrated contact susceptibility

```bash
cargo build --release --bin crystal-probe --bin endpoint-virial
mc=/vast/xvg/crystal-inductive/mc
for stage in sample analyze; do
  OPENBLAS_NUM_THREADS=1 python tools/inductive/contact_response.py \
    "$mc/replica-entropy-1" "$mc/cycle-replication-1" target/release \
    "$mc/contact-response-1" --stage "$stage" --jobs 12 || break
done
```

Use a fresh destination if inputs change. `sample` replays the two
blocks of each matched seven- and eight-contact cut from seeds 404
and 405, verifying log mass, hard reference and mean energy against
the previous run. `--incidence` records both monomer atom indices for
each atom pair, preserving multiplicity. `analyze` reconstitutes the
dilute fit bank, checks its offsets, and builds `response.json` and
`summary.json`. The pooled summary uses all endpoint particles and
mass-weighted blocks. `zero` is the universal GP alone; `field` is
the mean of the two fixed sigma-one evaluations. `loop` and `tree`
are crystal minus aggregate; `interaction` is loop minus tree.

The `aligned_` terms align molecule labels within a common basin and
average over relative permutations between different basins. Unprefixed
edge terms randomize the product-of-means labels even within a basin;
`within_` terms instead compute connected covariances separately inside
each basin. `repeat` is a subset of `disjoint`, never an additional
contribution. `between` is the variance of conditional mean scores.
The sum of the three edge terms plus `calibration` equals `net`, with
the same total under either labeling convention. These are local
curvatures for fixed libraries, not field-integrated free energies.

Replayed 4752 blocks (96 particles each). At zero atom field the
one-loop net response difference was +0.229 [0.099, 0.359] across ten
proteins; separate blocks gave +0.231 and +0.231. Trees gave +0.131,
leaving a loop increment of +0.098 [-0.036, 0.231]. Between-packing
variation accounted for +0.219 of the +0.238 pre-calibration difference.
Aligned repeated disjoint pairs contributed +0.174 [0.125, 0.224],
but only -0.0003 [-0.0026, 0.0020] inside individual basins.

`fresh-*` reweights the same baseline particles with 128 independent
Gaussian directions and their negatives, recalibrating each one.
`poor_mass` is the maximum across protein/bank/family/rank of the
direction-averaged fraction of tilted mass on blocks whose conditional
importance ESS is below 10% of the particle count. At sigma 0.25, 0.5
and 1 this was 0%, 0.35% and 25.6%. On the two known unit fields,
reweighted minus directly integrated log mass changes averaged -0.008
per molecule (RMS 0.054). This overlap diagnostic does not account
for SMC genealogy. At sigma 0.25 the measured one-loop change +0.0144
agrees with the predicted +0.0143. No discovery runs used these
additional fields, so this does not supersede the field-adapted test.

### Periodic release and fluid controls

With `mc=/vast/xvg/crystal-inductive/mc`, after `reselection-1` and
`replica-entropy-1`, build `cargo build --release --bin crystal-probe`.
Use new output directories for generation; analysis reads existing runs.

```bash
phase() { python tools/inductive/phase_screen.py "$mc" target/release "$mc/$1" "${@:2}"; }
phase phase-screen-1
phase phase-hard-1 --hard
phase phase-weak-1 --ids 6IZY --eps -6 -4
phase phase-replication-1 --ids 6IZY --starts slab --eps -4 --seeds {521..528}
phase phase-match-1 --ids 6IZY --starts slab --models zero \
  --eps -3.6773238048368504 -4.52730433930466 --seeds {521..528}
for run in screen hard weak replication match; do phase "phase-$run-1" --analyze; done
```

The main design crosses three proteins, bulk/fluid/slab, three offsets
(-2, 0, +2 in kBT, positive favors contact), B1 and two calibrated
fields, and seeds 511-513. All arms use hard exclusion, no solvation,
no explicit repeat energy and no restraints. Hard-only retains the
geometric contact diagnostic. Starts use the B1 winner, not a native
structure or a winner chosen separately for each field. The slab has
twice the bulk box length along z, with extra molecules at a nominal
2.8 mM in the added volume. This is a closed box, not a reservoir.
The other starts allow volume, aspect and shear changes at the ideal
reference pressure. Uniform jumps aid exchange but are not physical time.

`results.json` contains observables every 25 sweeps through 500 and
second-half insertion statistics. `summary.json` gives endpoint means
and Student half-widths over seeds within each arm. For the manuscript
contrast, average the two fields, subtract B1 on paired starts, average
seeds, then use the three protein means as independent units. At zero
offset the changes in bulk/slab retention are -0.50 +/- 4.24 and
-0.31 +/- 6.84 percentage points (95%). B1 minus hard is +96.66
+/- 2.12 and +92.61 +/- 9.07 points. The latter intervals are descriptive,
not clipped to physical bounds. No registered slab recruitment was seen
in 81 main trajectories. The bulk accepted cell changes but no uniform
relocations in the main screen; strong initial-condition dependence
precludes a coexistence or spontaneous crystallization claim.

The exploratory weak scan put 6IZY near loss of register at -4. On fresh
seeds 521-528, B1 retained 45.1%, field 1 72.6%, field 2 35.3%. Paired
differences vs B1 were +27.5 [18.7, 36.3] and -9.8 [-17.7, -1.9] points.
For the matched controls, run `crystal-probe phase DIR 521 0` without
`--fill` on each -4 slab input. Bare energies for B1 and fields 1 and 2
are -10.05738, -50.71458, +56.38296. Match each field with B1 at
`-4 + (E_B1 - E_field)/126`; these offsets match only the initial bare
slab, not dilute binding. Solution poses were identical across the five
arms for each seed. Subtract matched B1 endpoint retention within seed
and use mean +/- 2.3646 SD/sqrt(8): +14.8 [5.6, 23.9] and +15.9
[11.2, 20.5] points. Seed 524 showed transient single registered contacts
in field 2 and in the stronger B1 control, none at 500 sweeps. This is
conditional survival, not evidence of net growth or preference over an
equally cohesive disordered aggregate.

### 6IZY: disordered competitor and cohesion–disorder scan

```bash
compete() { python tools/inductive/phase_competition.py "$mc" target/release "$mc/$1" "${@:2}"; }
compete phase-competition-2
compete phase-competition-2 --release --jobs 32
compete phase-random-2 --random-start
compete phase-random-2 --release --jobs 32
phase phase-map-1 --ids 6IZY --starts slab --eps -5 -4 -3 \
  --models zero 1-0.5 1-1.0 1-1.5 2-0.5 2-1.0 2-1.5 --seeds {531..538} --jobs 40
phase phase-map-1 --analyze
compete phase-map-1 --scan
```

The fixed box contains 45 slab and 19 initially unbound or randomly
placed molecules. Random sequential placement of all 64 failed at
this density. Instead, melt each filled slab for 2,000 hard sweeps
then assemble for 1,000 B1 sweeps at +2. Use seeds 531-538 for fill
and melt, seed +1000 for assembly and seed +2000 for all releases
in a pair. Compare the fraction of **all** starting contacts still
present in their original relative pose at sweep 500, not similarity
of the aggregate to a crystal. This includes solution contacts in the
slab box, unlike the earlier bare-slab analysis.

`equal_energy` is a paired difference of differences. For each field
at -4 use its full initial slab energy as the target for slab B1,
aggregate field and aggregate B1. For each control with M contacts
set epsilon to `-4 + (E(-4) - target)/M` and verify its initial energy.
Subtract matched B1 retention from field retention, then subtract
the aggregate contrast from the slab contrast within each seed.
`within_start` instead targets each start's own field energy at -4;
`common_offset` holds epsilon at -4 for all arms without energy matching.
Matching initial energy changes the Hamiltonian and cannot by itself
test thermodynamic preference under a single Hamiltonian.

The melt-derived aggregate has no strict repeated interfaces but
retains some positional memory. `--random-start` avoids that ancestry:
place 48 molecules in an empty box, then insert batches of four below
60 and single molecules thereafter, with 200 hard sweeps per successful
stage and 300 relaxation sweeps on a jammed attempt. After ten stages
switch to single insertions and 25 sweeps per stage until 64. Assemble and
release as above. The two comparisons reuse the same slab trajectories;
they are sensitivity checks, not 16 independent pairs.

The largest connected component initially contains 63-64 molecules
after melt and 64 after random packing. Neither aggregate preparation
has strict repeats. Mean normalized Bragg intensity at the slab modes
is 0.164 and 0.016 respectively. The largest absolute energy mismatch
across the four matched arms was below 2e-13 kBT. Endpoint estimates
below are in percentage points with paired 95% Student intervals over
eight seeds, without multiplicity correction.

| Contrast | Field 1 | Field 2 |
| --- | ---: | ---: |
| Slab gain over matched B1 | 17.6 [6.8, 28.4] | 13.5 [0.5, 26.6] |
| Slab minus melt aggregate gain, equal energy | 15.8 [4.9, 26.7] | 13.5 [0.5, 26.6] |
| Slab minus random aggregate gain, equal energy | 16.3 [6.2, 26.4] | 13.4 [0.4, 26.5] |
| Slab minus random aggregate gain, common offset | 23.8 [17.3, 30.3] | -13.1 [-22.8, -3.5] |

`time_course.json` shows why this is not a periodicity test in isolation:
at 100 sweeps the equal-energy random contrasts are +2.9 [-4.0, 9.7]
and +5.6 [-2.2, 13.4]. By 500 sweeps the random aggregates retain
0-1.5% of original contacts, leaving little room to discriminate.
The crystal also starts with more contacts (126-129 vs 95-106).

The 168-run slab scan uses the original filled-slab convention and
the calibrated fields from `replica-entropy-1`. `scan.json` reports
paired Student intervals across seeds. See the kinetic map in
`quenched-chemistry.tex`: retention increases with cohesion in every
column, but neither field shows a resolved intermediate maximum along
the disorder axis. A maximum of fixed-packing Boltzmann weight need
not indicate an equilibrium phase crossing.

### Absolute free-energy paths, 6IZY

Use the same `mc`, `phase-screen-1` and `replica-entropy-1` as above.
Rebuild `crystal-probe` in release mode. Output directories must be
new for sampling; `analyze` reads completed paths.

```bash
ti() { python tools/inductive/phase_free_energy.py "$mc" target/release "$mc/$1" "${@:2}"; }
ti thermo-ref-1 reference --jobs 34 --order 24 --burn 200 --samples 400
ti thermo-ref-2 reference --jobs 20 --order 36 --burn 800 --samples 2000 --seeds 621 622 623 624
ti thermo-coupling-1 couple --jobs 48 --order 10 --burn 30 --samples 50
ti thermo-coupling-2 couple --jobs 36 --eps 5 6 --order 10 --burn 40 --samples 60 --fine-volume --seeds 631 632 633 634
for run in 1 2; do ti "thermo-coupling-$run" analyze --reference "$mc/thermo-ref-2"; done
```

The hard Einstein-molecule branch uses independent Gauss-Legendre
windows in log(k+0.1); the hard isobaric reference uses 32 trial
insertions per recorded sweep for each occupancy 1-44. All 45
orientations fluctuate. The crystal keeps one center fixed and
retains 3 A / 10 degree caps at zero spring. The pressure-integrated
branch starts from random positions and uses isotropic log-volume
moves with widths 0.03 and 0.25, adding 0.0003 and 0.003 for the
refinement. The latter improves acceptance but need not mix volumes.

Each coupling path has a hard warm-up, ten increasing Gauss-Legendre
nodes, three full-strength windows, ten decreasing nodes, and a final
hard window. Only the interior quadrature nodes enter the integrals.
`summary.json` reports four-seed Student half-widths, up/down integrals
and their difference (`loop`) separately for each phase. The gap is
solid minus fluid, and `shift` is its paired field minus B1 change.
`volume_moves` counts accepted resizes over the three full windows;
`degree` and `volume` are means from the last of those windows.
The finite-volume conventions, reference normalization and caveats
are given in `quenched-chemistry.tex`.

Refining the hard references changed the estimated cost of localization
from 19.17 +/- 0.51 to 19.03 +/- 0.11 kBT per molecule. Chemistry
integration places a candidate crossing around +5 to +6 for B1; the
fields do not move it convincingly toward weaker cohesion. At +6 the
paired shifts for fields 1 and 2 were +0.87 +/- 1.18 and +0.06 +/- 1.46
on increasing coupling, +0.80 +/- 2.45 and +1.01 +/- 1.50 on decreasing
coupling. Positive shifts disfavor the crystal. Seed intervals exclude
systematic error: separate phase loops at +5 and +6 miss closure by
1.93-3.51 kBT per molecule despite 53-59 accepted fluid volume moves
on average over 300 full-strength sweeps. Do not fit coexistence lines
to these results. A direct field-switch calculation at fixed cohesion
would target the smaller differential effect, but must still demonstrate
mixing within each phase.

### Direct field exchange and an independent restraint cycle

The 6IZY panel freezes the three winners in `reselection-1/summary.json`
before any new trajectories. The B1, field 1 and field 2 winners are
indices 16, 33 and 20 (zero-based), tiled 3x4x5, 5x3x4 and 3x4x5.
Score every packing under every model, with one shared 60-body
disordered reference. Do not compare a 45-body fluid to a 48-body
crystal or give the field-selected lattice the B1 winner's free energy.

```bash
root="$mc/field-exchange-1"
ex() { python tools/inductive/field_exchange.py "$mc" target/release "$root" "$@"; }
ex --jobs 4 --seeds 711 712 --intervals 8 --preparation 120 --stride 1 --rounds 450
for pack in B1 field1 field2; do
  ref=(); base=()
  if [[ $pack != B1 ]]; then
    ref=(--shared-fluid "$root/B1-ref")
    base=(--shared-fluid "$root/B1-baseline")
  fi
  ti "field-exchange-1/$pack-ref" reference --cell "$root/$pack/cell.json" \
    --order 32 --burn 500 --samples 1200 --seeds 731 732 733 734 "${ref[@]}"
  ti "field-exchange-1/$pack-baseline" couple --cell "$root/$pack/cell.json" \
    --order 10 --burn 40 --samples 60 --fine-volume --eps 6 --models zero \
    --seeds 741 742 743 744 "${base[@]}"
done
ex --pinned --jobs 36 --seeds 751 752 753 754
ex --analyze --baseline --pinned
ex --pinned --refresh --jobs 36 --seeds 751 752 753 754
ex --analyze --baseline --pinned --refresh
```

`--jobs` counts whole ladders during exchange; each uses 17 workers
at eight intervals per arm. Reduce concurrency on smaller hosts.
Start from the perfect packing (random fill for the fluid), either
running B1 at full strength or spending half the preparation under hard
exclusion and ramping up the assigned Hamiltonian over the second half.
The latter uses the listed seed plus 100000. During production alternate
even and odd neighbor swaps of labels. Each row records walker ID, B1
energy, two **total** endpoint energy differences, volume per molecule,
coordination and accepted volume changes since the previous output.
The probe checks all three energies of every final walker using the
ordinary periodic kernel. No chemistry is added for template matching.

`switch.json` discards the first third, estimates adjacent log partition
ratios by Bennett's method and checks against trapezoidal integration.
It retains both preparation histories, first-to-second-half drift,
overlap, arm and full return counts, and both absolute integration
directions. A full return means one walker visits one end, the opposite
end and the original end. Local overlap is not evidence of a full
return, and even a full return need not change the contact network.
Only independent ladders, not samples, molecules or windows, count as
replicates. The two seeds per history give very uncertain intervals.

`--pinned` reverses the order of assembly of the solid Hamiltonian:
six Gauss-Legendre chemistry nodes at K=100000, then 24 log-spring
nodes down to zero, two unrestrained (still capped) windows, and
the reverse path. Each window has 20 burn and 40 measurement sweeps.
This supplies an independent solid free-energy difference without
assuming the untethered hard-to-attractive path is reversible. Check
both directions and both preparations before interpreting a crossing.
`solid_cycle` compares each restraint direction to each B1 coupling
direction **before** subtraction of the fluid. Pair the four independent
blocks by index; the two directions of a single trajectory are not
independent replicates. The `loop` sign is release minus retighten.

`--refresh` writes separate `pinned-refresh` runs and `switch-refresh.json`.
For K >= 0.25, half of the single-body proposals draw from the reference
spring instead of perturbing the current pose. The rotation-vector
Gaussian is thinned by the Haar Jacobian, and cap or hard-core violations
are self-loops. The proposal ratio cancels the spring Boltzmann ratio;
the chemistry energy change still enters acceptance. This changes
sampling, not the Hamiltonian. Neither a smaller loop nor the absence
of a statistical warning establishes equilibrium.
