# Critique: direct B1 -> f0 fluid switch (6IZY)

Reply to a request from another session, 2026-12-30. Ideas only; nothing was run.
Inputs quoted by the requester: pressure-corrected f0 gaps -1.77 / +0.48 on the
two fluid paths; B1 +3.55 / +6.02.

## What the switch can and cannot decide
- The shift is already path-consistent: f0 minus B1 is -5.32 and -5.54. The
  ambiguity is the absolute fluid free energy, which sets the sign of the f0 gap.
- A fluid switch gives only Delta_fluid(f0 - B1). It tests the cancellation
  behind the shift, not stability.
- The crossing compares two different packings. A solid switch on one packing
  gives g(P_f, f0) - g(P_f, B1); the term g(P_f, B1) - g(P_B, B1) still needs
  Einstein references, which are clean at K >= 40 (108 cases: warm-started
  windows vs sequential cycles differ by -0.17, sd 0.88).

## What would falsify a misleading cancellation
- State dependence is expected. A monomeric fluid has shift ~0 (exactly 0 at
  pair level); the associated fluid has +1.0 to +1.3 (12 proteins, n = 32,
  cohesion +6). Different Delta from the two starts brackets the gap shift.
- Falsifiers: (a) the starts agree on Delta but their slow variables (volume per
  molecule, degree, cluster sizes, B1 energy) do not overlap at both endpoints;
  (b) the starts do not converge on slow variables in long runs; (c) the switch
  on states harvested from each coupling path disagrees with the difference of
  the coupling integrals on that path (1.02 +- 0.29 and 1.34 +- 0.22);
  (d) forward and reverse work histograms do not cross at the BAR estimate.
- Machinery checks that do not detect trapping: triangle closure
  B1 -> f0 -> f1 -> B1; linear-lambda vs sigma-scaling paths.
- Calibration: an offset error dc moves the gap by (3 - degree/2) dc. A two-body
  or very dilute switch must return 0. Check the held-out dilute ratio for f0.
- The generated perfect lattice is a razor-thin minimum (~3 kT, lost within
  0.003 A). Windows started there at full chemistry freeze; warm up first.

## Shorter decisive test
- At cohesion +6 and 2.8 mM the fluid is strongly associated (dimer K rho ~ 1e3),
  hence hysteretic. Use the monomeric solution: mu = ln(rho) + 2 B2 rho + ...,
  with B2 equal for B1 and f0 by construction.
- The claim becomes solubility: rho_sat ~ exp(g_solid). The field changes it by
  exp(-net gain) with no fluid simulation; 2.5 kT is about 12x lower solubility
  at matched B2.
- Needed: solid free energies only, at a state point where the solution is
  monomeric. The crystal moves by 3 per unit cohesion and the dimer by 1, so
  lower the concentration by ~e^-9 and raise cohesion. Verify monomeric: an
  associated start must dissolve and a dilute start must stay dilute. If
  aggregates persist there, the aggregate beats the crystal and the claim fails.
- Crystal versus aggregate at high concentration is then a separate, bracketed
  statement, or a second solubility from small-cluster (n = 2-8) free energies.

## Decision rule to fix in advance
Claim a sign only if both fluid starts converge on slow variables; otherwise
report the bracket. Use equal molecule numbers or state the ln(N)/N terms.
Count independent ladders as replicates.
