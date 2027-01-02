# Measurable-state balance and importance-weight proofs

This subproject proves that an acceptance rule with symmetric accepted flow,
completed by rejection at the current state, preserves its target. It also
constructs that symmetry for the usual Metropolis–Hastings rule, including
asymmetric proposals. The raw proposal is **not** required to preserve the
target. It also proves exact nonnegative importance-weight expectation and
conditional auxiliary-weight marginal identities, the concrete Poisson depletion
mean/variance, and the gained/lost-count acceptance gate. Physical states use
general measurable spaces; auxiliary counts live in the natural numbers.

## Proven statements

`ReversibleSampling/Quenched.lean` treats a chemistry realization as a
frozen component of the Markov state. See
[`quenched-chemistry.tex`](../docs/quenched-chemistry.tex) for the
partition-function tilt, variance decomposition, Gaussian repeat bonus
and the limits of the correspondence to the local repeat interaction.
`observed_loop` proves that pose-derived relative transforms telescope;
`repeated_plaquette` distinguishes the commutation constraint on two
independently chosen transforms reused on opposite edges.
`connected_response` expands the finite trace covariance of the total
score into connected edge correlations. It does not formalize Gaussian
integration by parts or assert a sign for a phase difference.

`ReversibleSampling/RepeatToy.lean` proves the finite statements behind the
extended repeat example in `quenched-chemistry.tex`. `annealed_bound` is the
Jensen bound of the field-averaged log partition function by each
configuration's field-averaged factor; `nonrepeating_nonpos` is its corollary
when every factor averages to one, and `distinct_mean` shows that independent
site fields give exactly that for configurations using distinct contact types.
`independent_exact`, `repeat_gain` and `frozen_lower` give the zero shift of
independent choices, the gain of a repeated contact and the frozen-probability
lower bound. `selection_cap` bounds the mean gain from choosing among finitely
many unit-mean packings by the log of their number. They do not cover
correlated contact types, the continuous model or any sampling.

`ReversibleSampling/Balance.lean` starts with any measurable kernel
`A(x,dy)` of mass at most one and defines

\[
 K(x,dy)=A(x,dy)+[1-A(x,X)]\delta_x(dy).
\]

`complete_markov` proves normalization. `complete_reversible` proves detailed
balance when `π(dx) A(x,dy)` is symmetric, using the fact that the rejection
flow lies on the diagonal. `complete_invariant` concludes `πK=π`.

`accept_reject_correct` specializes this construction to a Markov proposal
`Q` and jointly measurable acceptance `α` valued in `[0,1]`, with
`A(x,dy)=Q(x,dy) α(x,y)`. Symmetry is expressed by equality of accepted flows
between every pair of measurable sets. Neither countability nor a Euclidean
coordinate system is assumed. The target may be an unnormalized measure;
normalization is needed separately if it is to be called a probability law.

`ReversibleSampling/MetropolisHastings.lean` discharges the symmetry premise
for a concrete acceptance rule. It assumes an s-finite reference measure `μ`,
measurable finite nonnegative densities `p(x)` and `q(x,y)`, and a Markov
proposal satisfying `Q(x,dy)=q(x,y) μ(dy)`. Then

\[
 \alpha(x,y)=\min\left(1,
 \frac{p(y)q(y,x)}{p(x)q(x,y)}\right),\qquad
 p(x)q(x,y)\alpha(x,y)
 =\min\{p(x)q(x,y),p(y)q(y,x)\}.
\]

`mh_accepted_flow_symmetric` proves the resulting flow symmetry using
Tonelli's theorem, and `metropolis_hastings_correct` proves the completed
kernel Markov, reversible, and invariant for `μ.withDensity p`. Densities
may be zero, including hard exclusions. The zero-forward-density acceptance
uses Lean's extended-nonnegative-real division convention; it cannot change
accepted stationary flow. Infinite densities are excluded by explicit
hypotheses. Singular deterministic proposals are covered by the separate
involution result below, without pretending that a Dirac proposal has an
ordinary density with respect to the physical continuous reference measure.

`ReversibleSampling/Involution.lean` proves balance for a measurable map `T`
that is an involution (`T(T(x))=x`) and preserves a reference measure `μ`.
For finite measurable nonnegative `p`, its deterministic proposal and
acceptance are

\[
 Q(x,dy)=\delta_{T(x)}(dy),\qquad
 \alpha(x,T(x))=\min\{1,p(T(x))/p(x)\}.
\]

`deterministic_accepted_flow_density` identifies accepted flow from measurable
sets `S` to `B` as

\[
 \int_{S\cap T^{-1}(B)}\min\{p(x),p(T(x))\}\,\mu(dx).
\]

`involution_accepted_flow_symmetric` proves symmetry by changing variables
with `T`, using both involutivity and reference-measure preservation.
`involution_metropolis_correct` then proves the completed kernel Markov,
reversible, and invariant for `μ.withDensity p`. This theorem needs no
s-finiteness assumption and allows zero target density and fixed points of
the map.

The assumption `MeasurePreserving T μ μ` is explicit. An arbitrary invertible
map does not satisfy it automatically and need not have unit Jacobian. The
result applies on an augmented state space, but proving that our particular
Gaussian-coordinate, chart, or Poisson-cloud map is measurable, involutive,
and reference-measure-preserving remains separate work. It does not silently
absorb omitted Jacobian or auxiliary-law factors into the acceptance rule.

`ReversibleSampling/ImportanceSampling.lean` proves

\[
 \int \frac{f(x)}{g(x)}\,(\mu.withDensity\ g)(dx)
 =\int f(x)\,\mu(dx)
\]

for measurable `f,g : X → ℝ≥0∞`, assuming that, for `μ`-almost every `x`,
`f(x) ≠ 0` implies `g(x) ≠ 0` and `g(x) ≠ ∞`.
`importance_sampling_lintegral` needs neither s-finiteness nor normalization.
Zero target values and zero proposal values outside target support are allowed.
`normalized_importance_sampling` additionally assumes `∫g dμ = 1` and proves
that `μ.withDensity g` is a probability law with that exact expectation.
The equality is in the extended nonnegative reals; a finite target integral is
needed for a finite first moment. No finite variance or sampling convergence
follows. Applying this result to a geometric proposal still requires proving
its actual density, normalization, support, and any coordinate/Jacobian factors.

`unbiased_auxiliary_weight_marginal` assumes an s-finite base measure `μ`, a
normalized measurable auxiliary kernel `η`, and a jointly measurable
nonnegative weight `w(x,u)` satisfying `∫w(x,u) η(x,du) = f(x)` for `μ`-almost
every `x`. It proves

\[
 \bigl[(\mu(dx)\,\eta(x,du))\,w(x,u)\bigr].fst
 =\mu.withDensity\ f.
\]

This is the marginal identity for an unbiased nonnegative auxiliary weight.
Correct conditional mean is an explicit premise, not a proved property of a
particular Poisson or geometric estimator. Preserving this joint law remains
an obligation for any proposed transition, covered abstractly by the balance
results above. Strict positivity of the weight is unnecessary for this
marginal identity; nonnegativity is built into its type.

`randomized_importance_sampling` combines conditional averaging and importance
weighting: with the same normalized `g` and support condition, and
`E_η[w(x,U)] = f(x)` almost everywhere, it proves

\[
 \int \frac{w(x,u)}{g(x)}\,
       (\mu.withDensity\ g)(dx)\,\eta(x,du)
 =\int f(x)\,\mu(dx).
\]

For the intended positive Poisson estimator, take `w(x,u)=h(x) W̄(x,u)`
and `f(x)=h(x) exp[z C(x)]` after separately establishing the conditional
mean `E[W̄|x]=exp[z C(x)]`. For the nested cover mixture, the proposal is the
full marginal density `g(x)=Σ_i α_i 1_(C_i)(x)/V_i`; this complete sum belongs
in the denominator. These substitutions connect the two abstract steps.
The new Poisson specialization below proves the conditional-mean formula.
Geometric thinning into the declared count law, cover volumes, mixture
normalization, support, and floating-point implementation remain separate
obligations. The theorem proves an expectation identity and does not imply
convergence or accurate estimates from a finite sample.

## Concrete Poisson bridge

`ReversibleSampling/Poisson.lean` proves the generating-function identity
under mathlib's actual `poissonMeasure`, starting from the exponential series.
For finite nonnegative overlap volume `C`, activity `z`, and positive auxiliary
intensity `lam`, it proves

\[
K\sim\operatorname{Pois}(\lambda C),\qquad
E[(1+z/\lambda)^K]=e^{zC},
\]

\[
E[((1+z/\lambda)^K)^2]=e^{2zC+z^2C/\lambda},\qquad
\frac{E[W^2]}{E[W]^2}-1=e^{z^2C/\lambda}-1.
\]

Zero activity and zero overlap are included. The relative-variance statement
is expressed through the proved first and second moments. The concrete
`poisson_auxiliary_weight_marginal` and `poisson_importance_sampling` theorems
instantiate the previous abstract results with this count law and a
nonnegative finite base weight, including hard exclusions, physical region
indicators and coordinate factors. They require the auxiliary kernel to
actually generate `Pois(lam*C(x))`; they do not prove that a geometric
thinning implementation meets that requirement. There is no added
finite-variance claim for the overall pose-importance estimator.

`ReversibleSampling/CountGate.lean` marginalizes a normalized law on two
natural-number counts. Reversal swaps the old/new states and both counts.
It proves pointwise accepted-flow symmetry, then applies the existing
measurable-state theorem to obtain a rejection-completed Markov kernel that
is reversible and invariant. Zero target, proposal and count probabilities
are permitted; an impossible count pair contributes zero flow.

`ReversibleSampling/ConditionalPoisson.lean` specializes this construction.
Let `v(x,y)` be the gained overlap volume and `v(y,x)` the lost volume, with

\[
 C(y)-C(x)=v(x,y)-v(y,x).
\]

The theorem uses the exact forward count law

\[
G\sim\operatorname{Pois}(\lambda v(x,y)),\qquad
L\sim\operatorname{Pois}((\lambda+z)v(y,x)),
\]

with independent counts, and target density
`base(x)*exp(z*C(x))`. It proves that the implemented simplified acceptance

\[
\alpha(x,y;G,L)=\min\!\left\{1,
 \frac{\mathrm{base}(y)q(y,x)}{\mathrm{base}(x)q(x,y)}
 (1+z/\lambda)^{G-L}\right\}
\]

has symmetric accepted flow after averaging over the counts. The proof
first establishes a multiplication identity valid even for zero volumes,
then cancels the positive exponential factor only on nonzero count support.
It never divides by a changed-region volume or requires all count pairs to
have positive probability. The exponential normalization of the reversed
count law cancels the physical depletion ratio exactly. This is an auxiliary
MH construction, not insertion of independent noisy absolute weights into
an ordinary MH ratio.

`conditional_poisson_metropolis_correct` proves the completed kernel
Markov, reversible, and invariant. Its explicit hypotheses are a common
s-finite physical reference measure, measurable finite proposal/base
densities, a Markov proposal with that density, measurable finite gained
volumes, the gained-minus-lost identity, and `lam>0`. No pair-additive
approximation is assumed. An actual exclusion-union geometry must establish
the volume identity and the independent count laws through correct thinning.
The separate zero-activity theorem covers `lam=0` as well. Empty gained and
lost regions reduce to the ordinary base/proposal MH correction.

This density-based specialization does not by itself cover singular
deterministic proposals such as the `c=1` chart map or GCA. The existing
involution theorem remains the appropriate starting point for those maps;
its concrete Gaussian/chart measure-preservation specialization and a
singular-kernel Poisson-gate extension are separate work. These proofs do
not certify numerical geometry, RNGs, mixing, or finite-sample convergence.

Additional results establish:

- preservation of a specified physical marginal by an invariant joint kernel;
- the physical marginal of `π × ρ` when the auxiliary reservoir `ρ` is normalized;
- the physical marginal of `π(dx) η(x,dθ)` for any normalized, measurable,
  configuration-dependent auxiliary kernel, and its preservation by a joint
  invariant update;
- invariance under composition of two kernels preserving the same joint target.

The ordered composition need not itself be reversible. A projected physical
trajectory need not be Markov. An arbitrary online fit is not licensed by the
marginal theorem: its update must preserve the declared joint law. In particular,
retuning the defining conditional kernel `η` during the chain changes that law
and is not justified by this theorem. A variable component count can be part of
the auxiliary measurable space, but no particular reversible-jump birth/death
rule is verified here. No claim
of ergodicity, mixing speed, convergence from a chosen initialization, or
correctness of the Rust floating-point implementation follows from these
proofs. Connecting a specific transport, geometric Poisson thinning implementation,
or reversible-jump implementation to the hypotheses remains separate work.

## Internal-geometry subset rates and fixed-duration cluster phases

`ReversibleSampling/ClusterRates.lean` supplies a new **finite-state,
exact-arithmetic** bridge for the collective proposal. It leaves the earlier
general measurable-state theorems unchanged. It is not a formal discretization
of the continuous protein-pose problem or a proof of the Rust program.

For each fixed labelled subset `S`, let `K_S` be the complete physical
accepted/rejected kernel, already reversible for `π`. Its rate `a_S(x)` must
be unchanged on every transition of `K_S` carrying nonzero stationary flow.
A sufficient geometric construction is `a_S(x) = κ_S w(D_S(x))`, where
`D_S` consists only of internal relative geometry and the proposal moves all
members rigidly. The subset remains eligible after attachment to a larger
aggregate: membership is not redefined as the entire physical component.
The proofs establish

\[
R(x,y)=\sum_S a_S(x)K_S(x,y),\quad
\Lambda(x)=\sum_S a_S(x),\quad
\pi(x)R(x,y)=\pi(y)R(y,x).
\]

For a fixed positive finite global bound `M ≥ Λ(x)`, the uniformized kernel

\[
Q(x,y)=R(x,y)/M+[1-\Lambda(x)/M]\mathbf1_{x=y}
\]

is stochastic, reversible, and invariant. Its diagonal includes failed
physical proposals as well as clock thinning. Every power is invariant,
and every **state-independent normalized count mixture** is invariant.
In particular, a fixed algorithmic duration `t` gives

\[
P_t=\sum_{n\ge0}\Pr\{\mathrm{Pois}(Mt)=n\}Q^n,
\qquad \pi P_t=\pi.
\]

`internal_subset_phase_correct` combines these steps. Zero duration and
zero local total rate are covered by this uniformized construction.
`compose_invariant` proves that a phase of fixed algorithmic duration can
be composed with other invariant steps; the ordered hybrid need not be
reversible. A duration selected from CPU time, successful-move count, or
a configuration-dependent stopping criterion is not justified here.

`event_chain_rate_bias` proves a useful contrast: normalizing event selection
at the current state gives `J(x,y)=R(x,y)/Λ(x)`, whose reversible invariant
measure is `π(x)Λ(x)`, assuming positive finite `Λ`. Dropping residence times
therefore generally changes equilibrium. This event chain counts rejected
attempts; an accepted-jump-only chain has a different escape rate again.

A production implementation may skip uniformization null events using
exponential residence times of rate `Λ(x)`, select subsets with probabilities
`a_S(x)/Λ(x)`, and stop at fixed elapsed algorithmic time. Its equivalence to
the Poisson uniformization formula is a standard mathematical construction
but is **not formalized in this file**. Exact exponential races, refreshing
rates after accepted moves, preserving null-event time, and correct handling
of an overshooting final waiting time remain implementation obligations.
The general measurable-state extension below proves the same uniformization
and fixed-time mixture construction without a finite-state restriction.
Neither version establishes ergodicity, mixing efficiency, or physical assembly.

`ReversibleSampling/ClusterMeasureRates.lean` strengthens the rate and
uniformization bridge to **arbitrary measurable state spaces**, including
continuous poses and singular deterministic proposal kernels. For a finite
stationary measure `π` and a finite reversible kernel `K`, it first proves
that stationary pair flow `μ = π(dx)K(x,dy)` is invariant under swapping its
two coordinates. If `a` is measurable, uniformly bounded, and

\[
a(x)=a(y)\quad\text{for }\mu\text{-almost every }(x,y),
\]

then `K.withDensity (fun x _ => a x)` is reversible for the original `π`.
No common Lebesgue or pose-coordinate density is assumed. This covers
accepted subkernels and complete accepted/rejected fixed-subset kernels,
provided their balance and internal-rate invariance have been established.

`measurable_subset_uniformization_correct` adds finitely many such weighted
kernels with normalized rates `b_S = a_S/M` and `Σ_S b_S(x) ≤ 1`, then applies
the existing rejection-completion theorem. It proves that the resulting
continuous-state `Q` is Markov, reversible, and invariant.
`measurable_count_mixture_correct` proves invariance for any state-independent
PMF mixture of invariant Markov kernels; `measurable_poisson_phase_correct`
specializes this to the Poisson mixture of `Q`'s iterates. This directly
covers the fixed-duration uniformized phase on the intended continuous
state space. The earlier `invariant_hybrid` theorem then allows composition
with the other equilibrium kernels. These results do not require finite
physical state cardinality. The separate finite-state file retains the
explicit event-chain `πΛ` calculation and a convenient matrix reference.

The remaining scheduling gap is precisely the mathematical equivalence
between the optimized state-dependent exponential race used in production
and this uniformized Poisson-mixture definition, followed by its numerical
implementation. Neither equivalence nor random-clock floating-point
execution is claimed to be Lean-checked here.

Other implementation obligations are exact contact predicates and subset
enumeration, internal-rate invariance under the actual rigid transform,
fixed-subset proposal balance (including anchor selection, Jacobians, chart
restrictions, auxiliary laws and many-body depletion), finite bounded rates,
RNG laws, and floating-point execution. In particular, cancelling the subset
rate does not cancel the physical Metropolis correction.

## Bounded independent hard-conditioned draws

The focused module
[`ReversibleSampling/AuxiliaryOverlapThreshold.lean`](ReversibleSampling/AuxiliaryOverlapThreshold.lean)
adds fifteen scalar checks for ephemeral overlap guidance: its integer-threshold
law, normalization, auxiliary correction, accepted-flow identity and conditional
capped-mass identity. It is validated by the standalone
[`AuxiliaryOverlapThresholdAudit.lean`](AuxiliaryOverlapThresholdAudit.lean), with
the existing dependency pins and only the usual three audited axioms. See the
[design and limitations](../docs/auxiliary-overlap-threshold.md) and
[focused receipt](auxiliary-overlap-threshold-validation.json). The root library
entry is unchanged; the focused module is not a proof of the cloud generator,
geometric predicates, pose transformation or floating-point execution.

`ReversibleSampling/CappedIndependent.lean` checks the algebraic bridge used by
the optional independent redraw control. For success probability `z` and trial
cap `T`, the renewal factor `B_T` satisfies `z B_T + (1-z)^T = 1`, including
`z=0`. Candidate mass lies in `[0,1]` for a valid probability. The shared-factor
accepted-flow theorem proves that multiplying both directed proposal masses by
the same unknown `B_T` leaves the ordinary MH ratio sufficient. It also covers a
zero factor and applies to a previously balanced Poisson accepted flow.

The context includes the retained ordered anchor pool, fixed spectators and
catalogue. Its selection probabilities remain inside the directed masses;
they do not cancel in general. Normalization of the pose guide, independent
complete-mixture draws, identical hard-valid domains at both endpoints and the
exact stopping rule are implementation obligations. The existing rejection
completion theorem applies once accepted-flow symmetry and the row-mass bound
are supplied. This bridge does not formalize the Rust retry loop itself.

## Singular local proposals and the Poisson gate

`PairFlowPoisson.lean` removes the common proposal-density requirement for a
reference-symmetric kernel. Write `rho = μ ⊗ₘ Q` and explicitly assume
`rho.map Prod.swap = rho`. For measurable finite `p` and measurable acceptance,
`pair_flow_accepted_flow_symmetric` proves that

\[
p(x)\alpha(x,y)=p(y)\alpha(y,x)
\]

gives symmetric accepted flow relative to `μ.withDensity p`. This argument
integrates against the actual proposal pair measure; it never replaces a Dirac
coordinate with a six-dimensional density. The reference measure is **s-finite**,
which suffices for composition-product integration. Finiteness is not assumed.
The separate existing `reversible_pair_flow_swap` lemma assumes a finite
reference measure and cannot be applied unchanged to unrestricted Lebesgue ×
Haar measure.

`pair_flow_count_gate_correct` combines this bridge with the existing scalar
count identity, using the constant `q=1` only in that scalar expression.
`pair_flow_conditional_poisson_correct` then proves the completed gained/lost
Poisson kernel Markov, reversible and invariant, including zero changed volumes
and hard-zero base densities, for strictly positive `λ`. No assertion
`Q(x,dy)=μ(dy)` is introduced.

For guided SMC the intended substitution is
`base(x)=H(x) g(x)^(1-beta)` and activity `beta*z`, where `g=q_guide/J` is the
complete density in physical measure. Between valid poses the executable log
ratio is `(1-beta)*(log g(new)-log g(old)) + (gained-lost)*log1p(beta*z/λ)`.
At zero activity the guide correction still applies; at `beta=1` it vanishes.
Positive defensive support on the target domain and the correct physical
Jacobian remain obligations of the proposal implementation.

Translation-only and rotation-only local kernels are singular in full pose
space. Their reference symmetry follows mathematically from even Gaussian
translation increments, inverse-symmetric Cayley rotation increments and Haar
invariance, with state-independent mixture weights. **These concrete facts
have not been instantiated in Lean.** Neither have the mixture construction,
geometric rejection boundary, gained-minus-lost volume identity, exact Poisson
thinning, RNG independence or floating-point execution. The new theorem closes
the abstract singular-kernel gap, not the entire code-to-proof gap, and proves
neither SMC normalizer convergence nor mixing efficiency.

The focused check is `lake build ReversibleSampling.PairFlowPoisson` followed
by `lake env lean PairFlowAudit.lean`. Its four-theorem axiom and source receipt
is `pair-flow-poisson-validation.json`; prior validation receipts are retained.

## Pinned environment and reproducible check

- Lean `v4.24.0`, compiler commit
  `797c613eb9b6d4ec95db23e3e00af9ac6657f24b`.
- mathlib commit `f897ebcf72cd16f89ab4577d0c826cd14afaafc7`
  (release `v4.24.0`).
- Transitive revisions are recorded in `lake-manifest.json`.
- The local optional Elan installation is `v4.1.2`; its artifacts and the
  toolchain/cache are ignored by Git. No system toolchain was modified.

With an existing Lean/Elan installation, run from this directory:

```bash
MATHLIB_NO_CACHE_ON_UPDATE=1 lake update
lake exe cache get Mathlib.Probability.Kernel.Invariance Mathlib.Probability.Kernel.CompProdEqIff Mathlib.Probability.Distributions.Poisson Mathlib.MeasureTheory.Integral.Lebesgue.Countable
lake build
lake env lean Audit.lean
```

`lake update` checks out the pinned dependency; the cache request fetches
only the pinned dependency closure of the named modules. On this machine, the exact
verified local commands are:

```bash
cd /home/xvg/tetramer-mc/formal
ELAN_HOME="$PWD/.elan" .elan/bin/lake build
ELAN_HOME="$PWD/.elan" .elan/bin/lake env lean Audit.lean
```

`python3 check.py` runs both checks, verifies that every printed axiom list is
within the standard trusted set, and writes commands, outputs, and source
SHA-256 hashes to `validation.json`. That receipt records its checked theorem
count; focused additions retain separate receipts until the next full check.
`validation-before-poisson-20260921.json` preserves the preceding successful
19-theorem record. No physical campaign is rerun by this check.

The system CA bundle is `/etc/pki/tls/certs/ca-bundle.crt`. The cache downloader
on this host needed `CURL_CA_BUNDLE` set to that path. Download staging used
`MATHLIB_CACHE_DIR=/tmp/tetramer-formal-mathlib-cache` to limit home-directory
disk use; these settings affect downloads, not proof checking.

## Context-frozen proposals (contact-library docking)

`ReversibleSampling/FrozenContext.lean` covers Metropolis--Hastings updates of one block of the
state whose proposal depends on the rest of the state. The state is `Y × Z`: `Y` is the moved
block (the pose of one rigid body) and `Z` the context (the poses of all other bodies). The
proposal `frozenProposal κ` draws `y'` from `κ (y, z)` and copies `z`. The kernel `κ` has a
density `q z y` with respect to a reference measure `μ` on `Y`, and may depend on the context
`z` in any measurable way; it may be sub-Markov (lost mass is a rejection). The acceptance

\[
 \alpha((y,z),(y',z))=\min\left(1,\frac{p(y',z)\,q_z(y',y)}{p(y,z)\,q_z(y,y')}\right)
\]

uses the proposal density of the *same* context in both directions, which is legitimate because
the move leaves `z` unchanged. With s-finite `μ` on `Y` and `ν` on `Z`, measurable finite
densities `p` and `q`:

- `frozen_flow` writes the accepted flow from `s` to `t` as the iterated integral
  `∫ν dz ∫μ dy ∫μ dy' 1_s(y,z) 1_t(y',z) p(y,z) q_z(y,y') α`;
- `frozen_mh_accepted_flow_symmetric` proves the flow symmetric (Tonelli in the two moved-block
  variables at fixed context, and `min` symmetry);
- `frozen_metropolis_hastings_correct` concludes that the completed kernel is Markov,
  reversible and invariant for `(μ ⊗ ν).withDensity p`.

Composition lemmas cover the sampler's structure: `reversible_transport` carries reversibility
along a measurable relabelling `X ≃ᵐ Y × Z` (body `b` versus the others);
`reversible_const_weight` and `reversible_finset_sum` give reversibility of weighted finite
mixtures, and `random_scan_correct` concludes reversibility and, for a Markov mixture,
invariance of a random scan over bodies and move types.

Implementation correspondence (`src/morph_mc.rs`, `MorphMc::step_dock` with `library`): `z`
is the poses of the bodies other than the chosen body `b`; the library is the set of relative
poses of the current contacts between those bodies (`MorphMc::library(b)`), so `q_z` is the
uniform-plus-Gaussian mixture over library entries and anchors, a function of `z` alone. The
Lean result does not certify that the contact test, the library construction, the SE(3)
Gaussian/Haar density formula, floating-point arithmetic or the random draws are implemented
correctly. Those obligations are checked empirically by
`morph_mc::tests::library_docking_matches_local_moves` (three balls; local moves alone versus
local moves plus library docking agree in all distance histograms and in the contact
fraction), whose negative controls fail it: dropping the Hastings ratio moves the contact bin
from 0.560 to 0.623, and letting the library include the moved body's own contacts (so that
it is no longer a function of `z`) halves the mean contact number (1.85 to 0.88).

### Single-source memory and acceptance arithmetic

Edit `ReversibleSampling/MemoryCore.lean`, **not** `../src/memory_core.rs`.
Its generic definitions have two uses:

- `PoissonMemory.lean` instantiates them over the reals. `birth_mixture` and
  `memory_refresh_balance` use the shared intensity, and `memoryRate` uses the
  shared total. `slot_product` turns accumulated log differences into the
  product ratio. `core_acceptance` and `core_flow_balance` link the log-space
  acceptance rule to `memory_joint_flow_balance` for positive densities.
- The `F64` wrappers specialize the same definitions to `Float`. LeanFran emits
  the Rust module used for both memory-delta paths and the local, docking,
  FK and GCA accept/reject steps. Rust still supplies the energy and proposal
  changes, including any FK survival correction. It skips drawing a uniform
  variate for a nonnegative log ratio to preserve the existing random stream.

`ReversibleSampling/PhysicsCore.lean` supplies the other active kernels.
`PhysicsBalance.lean` proves the two-shell exchange symmetry, cap and bin
bounds, outer-neighbor exchange symmetry of the eight orientation features,
and the zero-weight wedge limit. It relates the log docking component to the
memory density **including the missing rotation-ball mass on docking draws**:
the sampler rejects those draws, whereas memory resamples them. It also
checks the mixture intervals, squared support radius, Haar factor, positive
floor and proposal weights, and FK/GCA bond complements. The host still
supplies variances, normalizers, the chi CDF, geometry and neighbor lists.
Legacy non-endpoint chemistry and the separate learned proposal are not
generated. A density identity is not a proof that a PRNG samples that law.

`EmitVirial.lean` evaluates the generic virial functions on symbolic arguments
to produce `tools/inductive/virial_core.py`. NumPy does the array arithmetic
without a Python loop per sample. `PhysicsBalance.lean` checks the B2 matching
criterion and the B3 Mayer and triplet identities. Stratum sampling, sample
averaging, orientation reweighting and solving for the offset remain host
operations; the identities do not establish estimator convergence.

Cargo builds the checked-in modules with the pinned `leanfran` crate; it does
not run Lean. For generation install **Lean 4.37.1** and **LeanFran 0.32.0**
on `PATH` or unpack the Linux x86-64 release archives into `.bootstrap/` and
`.bootstrap/leanfran/`, respectively, retaining their top-level directories.
The mathlib project still uses **Lean 4.24.0** via `lean-toolchain`. Keep its
`lake` on the proof path; the generator uses its own subprocess environment.

From the repository root:

```sh
python3 formal/generate_memory.py          # regenerate both Rust modules and NumPy
python3 formal/generate_memory.py --check  # byte comparison only
python3 formal/check.py --codegen          # comparison + proofs + hash receipt
cargo test --locked --test memory_core --test physics_core
```

The proof-only `check.py` invocation does not require LeanFran. The combined
check compiles the same source under both versions, not the same elaborated
term. It trusts both compilers, LeanFran's translation and runtime, the NumPy
emitter and the specialization to `f64`. It does not prove rounding bounds, PRNG behavior,
geometry, proposal-density evaluation, cache maintenance or Rust control flow.
The numerical oracle in `tests/memory_core.rs` compares accepted flows with
independently calculated densities; it is not a floating-point proof.

### Paired repeat docking

`--dock-repeat-pair-fraction` replaces a fraction of repeat attempts (default
zero) with one joint draw. Select an ordered pair of distinct mobile labels
uniformly, then remove them from the contact graph. Every directed simple
spectator path A-B-C-D contributes the same B-to-A transform applied at C and
D. With probability `u` draw both poses uniformly; otherwise choose one
path and draw independent Gaussian displacements about its two centers.
For `K` paths, vessel volume `V` and normalized Haar orientation measure,

```
q(p,r) = u/V² + (1-u)/K sum_i G(p | C_i) G(r | D_i).
```

`MemoryCore.pairDensity` generates the mixture arithmetic. `RepeatDock.pair_balance`
proves equality of accepted marked flows using `log q(old) - log q(new)`.
The ordered-pair probability cancels; the templates, including duplicates,
are unchanged in reverse. No paths, truncated draws, out-of-support origins
and hard violations give self-loops. Rust supplies geometry, Gaussian/Haar
densities and the full energy and mark deltas, including the changing mutual
contact. The theorem does not verify those host operations or mixing.

### Single-body repeat docking

`ReversibleSampling/RepeatDock.lean` specializes the marked balance proof to
`MorphMc::step_dock` with the four-body repeat residual. At fixed free-body
index, spectator poses and Poisson marks, let `q` be the **whole** proposal
mixture over anchors, slots and uniform draws, not the sampled component.
The mark list stays fixed, but its log weight
`M(x) = -Λ(x) + Σ_m log μ_x(m)` changes when contacts change. For valid poses
the generated gate uses

```
r = -ΔE + ΔM + log q(old) - log q(new)
α = min(1, exp(r))
```

`incident_delta` cancels every unchanged path outside the moved body's
incident set (absent paths score zero). `dock_balance` combines that identity
with the directed contact count and positive mark intensities. `gate_eq_mh`
and `hard_gate_eq_mh` identify the log gate and hard rejection with frozen
MH. `kernel_correct` proves the rejection-completed kernel Markov, reversible
and invariant under `1_valid exp(-E + M)` for a measurable target and
positive finite proposal density on the pose domain, with proposal mass at
most one. Truncated draws stay put. Uniform choice of a free body is a
constant mixture (`random_scan_correct`). A subsequent memory refresh
preserves the joint law; ordered composition need not itself be reversible.

The separate `--dock-repeat-local` kernel selects a directed four-body
contact path with a mobile endpoint. `RepeatDock.path_balance` pairs the
same path and copy direction across the move. It uses the generated
`path_log` for each Gaussian residual and the eligible path count at
that endpoint, not the frozen-mixture density. The proof assumes a common
factor for the equal direction probabilities, widths and opposite Cayley
Jacobians. The host rejects moves that destroy the selected path.

LeanFran exports `repeat_kernel`, `repeat_score`, `repeat_energy` and
`dock_log_ratio` alongside the existing `probability`. Rust supplies
relative-pose geometry, path enumeration, deltas, mixture log densities
and randomness. The proof assumes these inputs implement the stated laws;
it does not verify those loops or IEEE arithmetic. To compare the sparse
gate against full recomputation and a direct anchor sum on release starts:

```sh
cargo build --release --bin crystal-probe
target/release/crystal-probe balance /vast/xvg/crystal-inductive/mc/repeat-site-2/replica-1 --replica 1
```

### Finite memory as an auxiliary ensemble

The sampler's memory (`MemorySettings`, `MorphMc::with_memory`) is a Poisson point process
`M` of relative poses with configuration-dependent intensity

\[
 \mu_x(m)=\lambda_0F(m)+\lambda_{\mathrm{prior}}P(m)+\lambda\sum_e K(m;g_e),\qquad
 \Lambda(x)=\lambda_0+\lambda_{\mathrm{prior}}+\lambda N(x),
\]

a normalized floor `F` plus an optional fixed monomer surface-normal-opposed prior `P` plus
normalized kernels about the `N` current contact entries `g_e`. The
joint target is `π(x) e^{-Λ(x)} ∏_{m∈M} μ_x(m)`; for every `x` the memory factor is the
Poisson-process law, so the `x`-marginal is `π` (`conditional_auxiliary_marginal`).
(A first version used a fixed number of slots with the normalized conditional
`(1-u) N⁻¹ Σ_e K + u F`. It is exact as well, but every contact change rescales all slots, and
with no contacts the first contact costs `K ln(1/u)`, about 89 kT for `K = 128`, `u = 1/2`, so
seedless runs never formed a contact. The Poisson version couples a move only to the slots that
sit on changed contacts, plus `e^{-λ ΔN}`.)

- Physical moves of body `b` (local or docking) have context `z` = (other bodies, memory) and
  are frozen-context moves; the joint density contributes `e^{-λ(N'-N)} ∏_m μ_{x'}(m)/μ_x(m)`
  (where both $\lambda_0$ and $\lambda_{\mathrm{prior}}$ cancel out of $e^{-\Lambda(x')}/e^{-\Lambda(x)}$,
  proved in `PoissonMemory.memoryRate_exp_ratio` and `PoissonMemory.memory_joint_flow_balance`),
  and docking may propose from memory slots (including `--memory-only` and Boltzmann-weighted
  `--dock-library-beta`) because the slots and their cached monomer pair energies belong to
  the frozen context `z`.
- The refresh at fixed `x` is Poisson thinning (each slot dies with probability `δ`) and
  superposition (`Poisson(δΛ)` births from `μ_x/Λ`). `PoissonMemory.lean` proves
  `count_detailed_balance` and `memory_refresh_balance`. For each survivor count, group the
  old marks into kept and lost (`marks_group`); reversal exchanges lost and born. The
  joint density includes the common marks only once. `birth_mixture` identifies the draw
  law and `marked_weight` connects it to the physical-move weight above. `birth_law_necessary`
  shows that even empty-to-singleton balance fails pointwise if the birth density differs.

Memory slots are **not** physical placements. `MemorySettings::draw` must not filter
overlaps, shrink perturbations on retries, or retract marks. Physical moves still reject
overlaps. The rotation vector is sampled conditional on norm below π; `kernel` divides
by the corresponding chi-3 CDF and includes the exponential-map Haar Jacobian.
In contrast, docking rejects out-of-support proposals (rotation ≥ π or translation
offset > 10σ) as self-transitions, without resampling. `dock_reach` justifies searching
out to the largest component radius plus 10σ, not just the contact shell.

These are real-valued density identities for unordered slots, assuming normalized component
densities, independent draws and correct proposal evaluation. They do not verify Rust,
floating-point arithmetic, the Gaussian/Haar change of variables or general point-process
measure theory. Each update is reversible; a fixed sequence of updates preserves the joint
law but need not itself be reversible.

Empirical check: `morph_mc::tests::memory_keeps_marginal` (three balls, three independent chains
with and three without memory) agrees in all distance histograms and the contact number, with
smaller between-chain spread than the fixed-slot version; dropping the memory factor fails it
(contact bin 0.559 → 0.387). Memory remains kinetically "sticky" for remembered contacts (until
their slots die); this changes autocorrelations, not the stationary law.

Focused checks: `lake build ReversibleSampling.PoissonMemory` followed by
`lake env lean PoissonMemoryAudit.lean` (`poisson-memory-audit.txt`).

Focused check: `lake build ReversibleSampling.FrozenContext`, then
`lake env lean FrozenContextAudit.lean` (output in `frozen-context-audit.txt`: only `propext`,
`Classical.choice` and `Quot.sound`). Both `FrozenContext` and `PoissonMemory` are also
included in the root `Audit.lean` / `check.py` receipt.

### Fortuin--Kasteleyn rigid-cluster moves and surrogate-residual GCA

`ReversibleSampling/FkClusterMove.lean` proves the algebraic and measure-theoretic
foundations for collective cluster updates (`MorphMc::step_cluster` and `MorphMc::step_gca`
in `src/morph_mc.rs`) under the pairwise square-well + like-charge + SE(3) chemistry
surrogate plus many-body morphometric solvation and 3-body vertex surface-field residual:

- `attractive_add_repulsive`, `boltzmann_mul_fkCutSurvival`, and
  `boltzmann_mul_fkBetaCutSurvival` prove that for any boundary cut $B$ and FK inverse
  temperature $\beta_{\mathrm{fk}}$, the product of the pairwise Boltzmann weight
  $\exp(-E_{\mathrm{cut}})$ and the Fortuin--Kasteleyn cut survival probability
  $\prod_{e \in B} \exp(\beta_{\mathrm{fk}} \min(0, E_e))$ equals
  $\exp(-(E_{\mathrm{cut}} - \beta_{\mathrm{fk}}\min(0, E_{\mathrm{cut}})))$ (and collapses
  to $\exp(-E_{\mathrm{cut}}^+)$ at $\beta_{\mathrm{fk}}=1$, cancelling all attractive
  bond-breaking terms across the cut).
- `fk_boundary_flow_balance` and `fk_beta_boundary_flow_balance` prove exact detailed-balance
  flow symmetry $\pi(x) P_{\mathrm{cut}}(x) q(x,y) \alpha(x,y) = \pi(y) P_{\mathrm{cut}}(y) q(y,x) \alpha(y,x)$
  for any rigid-cluster proposal $q(x,y)$ (both asymmetric spectator-anchored cluster docking
  and symmetric local COM / reinsertion / half-turn involution moves).
- `gcaCutSurvival_ratio` and `gca_cross_flow_balance` prove the cross-energy GCA survival
  ratio identity $P_{\mathrm{gca}}(y,x)/P_{\mathrm{gca}}(x,y) = \exp(\beta_{\mathrm{fk}}(E_{\mathrm{cross}} - E_{\mathrm{old}}))$
  and exact pointwise detailed balance for `MorphMc::step_gca` with arbitrary multi-body
  residual $E_{\mathrm{res}}$ (3-body vertex surface-field junction + morphometric solvation +
  Poisson memory).
- `fk_surrogate_residual_correct` lifts any proposal kernel $K_{\mathrm{fk}}$ that is
  reversible for a pairwise FK surrogate measure $\mu_{\mathrm{fk}}$ (such as `HalfTurn` GCA
  or FK cluster transport) to a rejection-completed Markov kernel that is reversible and
  invariant for the full target $\mu_{\mathrm{fk}}.\mathrm{withDensity}(\exp(-E_{\mathrm{res}}))$.

Focused check: `lake build ReversibleSampling.FkClusterMove`, then
`lake env lean FkClusterMoveAudit.lean` (and included in the `Audit.lean` / `check.py` receipt).

## Concrete implementation obligations

`SelectionCorrection.lean` supplies the state-dependent selection bridge for
the [all-mobile flexible-pair design](../docs/flexible-surrogate-all-mobile-design.md).
If each completed component kernel is reversible for `π.withDensity p_i`,
choosing its label with probability `p_i(x)` gives a reversible selected flow
under `π`. A finite sum with `∑ i, p_i(x) = 1` is Markov and invariant under `π`.
Zero selection probabilities are included. Individual components need not
preserve `π`, and selection probabilities need not be equal at the endpoints.
The selection ratio must already be included in each component's correction;
this theorem does not authorize adding a second decision after a committed move.

The focused commands are `lake build ReversibleSampling.SelectionCorrection`
and `lake env lean -j1 SelectionCorrectionAudit.lean`. Both passed under the
existing dependency pins; `selection-correction-validation.json` binds the
two-theorem standard-axiom audit and source closure. Existing validation receipts
and the default import target are unchanged. Concrete selection implementation,
the surrogate-density substitution, geometry and executor remain obligations.

[`SelectedChart.lean`](ReversibleSampling/SelectedChart.lean) supplies eight
focused bridges for transport with context-adjusted charts and original-atlas
label selection. The prior-label factors cancel, but the selected original
component-density ratio must remain when transport charts differ. The checked
accepted-flow identity includes zero reverse mass; completion still explicitly
assumes integrated balance. The corresponding Rust utility and caller
obligations are described in [the selected-chart design](../docs/context-selected-transport.md).
The isolated compile and [`SelectedChartAudit.lean`](SelectedChartAudit.lean)
passed under the existing Lean 4.24.0 and mathlib pins, with only `propext`,
`Classical.choice` and `Quot.sound`. The focused receipt is
`results/selected-chart-lean-20261004/attempt02/receipt.json` from the repository
root. It leaves the default import target and earlier receipts unchanged.
No concrete floating-point map, geometry predicate or Poisson thinning law is
proved by these finite-density identities.

| Checked mathematical bridge | Rust implementation | Obligation still outside Lean |
|---|---|---|
| `poisson_depletion_mean`, second moment and relative variance | [`overlap_weight::sample_with_envelope`](../src/overlap_weight.rs) | Envelope coverage, disjoint volume accounting, exact overlap predicates and thinning must give the stated Poisson law. |
| `poisson_importance_sampling` | [`latent_region`](../src/latent_region.rs), [`conditional_ray`](../src/latent_region/conditional_ray.rs) | The implemented full proposal density must be normalized with complete support; the chart/Haar Jacobian and every unconditional zero must be correct. Two independent cloud weights are averaged in linear weight space. |
| `poisson_gate_term_correction`, `conditional_poisson_metropolis_correct` | [`depletion::sample_with_envelope`](../src/depletion.rs), physical acceptance in [`simulation`](../src/simulation.rs) | Lost points must have intensity λ+z and gained points λ, with the gained-minus-lost overlap-volume identity. The base/proposal correction must match the selected kernel. |
| Existing involution and completed-flow theorems | Frozen chart transport and [`spherical`](../src/spherical.rs) kernels | Concrete augmented maps, reference-measure preservation and singular-kernel auxiliary count laws require their own instantiation. The common-density count theorem does not establish this automatically. |

The singular local mutation bridge is `pair_flow_conditional_poisson_correct`,
with reference pair-flow symmetry as an explicit assumption. Its implementation
obligations include the Gaussian/Cayley/Haar argument and fixed mixture weights
described above, as well as the existing count-law obligations.

The gained and lost counts are independent because they are thinnings of a
Poisson process into disjoint gained/lost regions, assuming correct geometric
sampling. This geometric-to-count-law implication is an implementation
obligation here, not a hidden additional theorem. Every table row also requires
correct RNG behavior and floating-point execution. Executable reference tests
and independent numerical reconstruction support these obligations but do not
turn them into kernel-checked proofs of the Rust program.

## Trust boundary and sources

`IndexedImportance.lean` adds four finite-index, pointwise algebraic bridges for
the [retained-index guide](../docs/hard-free-line-index-estimator.md). The mean
identity recovers the target after summing the old-mixture responsibilities.
The two second-moment inequalities place the retained-index estimator between
the complete conditioned mixture and the old mixture when every branch density
increases on physical support. The intervening weighted-variance identity makes
the cost of keeping the index explicit. These theorems require positive branch
densities and do not prove geometric normalization, integral finiteness,
unbiased Poisson code, coverage or runtime efficiency.

`Audit.lean` prints transitive axiom dependencies for the main theorems. The
successful audit contains only the standard Lean axioms `propext`,
`Classical.choice`, and `Quot.sound`; no `sorryAx` or project-defined axiom
appears. Proof terms are checked by Lean's kernel. The trust boundary includes
the Lean implementation and the pinned dependency artifacts. Definitions use
classical/noncomputable mathematics; this is not an executable sampler.

The proof uses mathlib's definitions of
[`Kernel.IsReversible` and `Kernel.Invariant`](https://leanprover-community.github.io/mathlib4_docs/Mathlib/Probability/Kernel/Invariance.html),
[`Kernel.withDensity`](https://leanprover-community.github.io/mathlib4_docs/Mathlib/Probability/Kernel/WithDensity.html),
and its measure-theoretic Tonelli theorem. The version-pinned local sources
under `.lake/packages/mathlib/Mathlib/` are authoritative for this build;
the linked generated documentation may track a newer revision.
