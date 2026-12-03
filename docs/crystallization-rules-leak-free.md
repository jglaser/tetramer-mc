# Leak-free test of the universal chemistry model, and what actually transfers

Status 2026-12-03, branch `inductive-operator` (from `morphometric-solvation` @ 4b6fdb2).
Code: `tools/inductive/`. Data and runs: `/vast/xvg/crystal-inductive/`.
This note follows section 9 of `chemistry-gap-and-ml-handoff.md`.

## Summary

1. `chemistry-model-universal.json` does not generalise. It is a lookup table of
   per-structure embeddings, each fitted to that structure's own crystal contacts,
   including the 12 "held-out" structures. With a structure's entry removed, native contacts
   turn repulsive and nothing assembles in `morph-mc`.
2. Rigid monomers taken from a crystal carry that crystal's lattice in their side-chain
   conformations. A contact from another crystal form of the same protein, rebuilt with rigid
   copies, keeps a median 39% of its interface. Pose-level benchmarks and rigid-body
   simulations built on crystal conformations therefore measure this imprint.
3. Tested without decoys on 1,745 monomeric proteins and 176 proteins with two or more
   crystal forms, the transferable rule is geometric: crystal contacts form on protruding
   surface. Chemical identity adds about 0.01 AUROC.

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
