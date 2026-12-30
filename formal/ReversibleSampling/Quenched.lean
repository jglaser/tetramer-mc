import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Tactic.Ring

namespace ReversibleSampling.Quenched

open ProbabilityTheory
open scoped NNReal

variable {W X E D : Type*} [Fintype W] [Fintype X] [Fintype E] [Fintype D]

-- Each model has its own partition function, even on a common pose bank.
noncomputable def predictive (p : W → ℝ) (b : W → X → ℝ) (x : X) : ℝ :=
  ∑ w, p w * (b w x / ∑ y, b w y)

theorem normalized (p : W → ℝ) (b : W → X → ℝ)
    (hp : ∑ w, p w = 1) (hz : ∀ w, (∑ y, b w y) ≠ 0) :
    ∑ x, predictive p b x = 1 := by
  unfold predictive
  rw [Finset.sum_comm]
  simp_rw [← Finset.mul_sum, ← Finset.sum_div, div_self (hz _), mul_one]
  exact hp

-- Normalizing after averaging weights instead tilts the disorder law by Z.
theorem annealed_tilt (p : W → ℝ) (b : W → X → ℝ)
    (hz : ∀ w, (∑ y, b w y) ≠ 0) (x : X) :
    (∑ w, p w * b w x) / (∑ w, p w * ∑ y, b w y) =
    predictive (fun w => p w * (∑ y, b w y) / (∑ u, p u * ∑ y, b u y)) b x := by
  unfold predictive
  rw [Finset.sum_div]
  refine Finset.sum_congr rfl fun w _ => ?_
  rw [div_mul_eq_mul_div, mul_assoc, mul_div_cancel₀ _ (hz w)]

-- Within-realization Bernoulli variance plus between-realization variance.
theorem total_variance (p q : W → ℝ) (hp : ∑ w, p w = 1)
    (m : ℝ) (hm : ∑ w, p w * q w = m) :
    (∑ w, p w * (q w * (1 - q w) + (q w - m)^2)) = m * (1 - m) := by
  calc
    _ = ∑ w, (p w * q w * (1 - 2*m) + p w * m^2) :=
      Finset.sum_congr rfl fun _ _ => by ring
    _ = _ := by rw [Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.sum_mul, hm, hp]; ring

-- The Markov state includes the frozen draw. No redrawing at each step.
omit [Fintype W] in
theorem joint_balance (p : W → ℝ) (b : W → X → ℝ) (k : W → X → X → ℝ)
    (h : ∀ w x y, b w x * k w x y = b w y * k w y x) (w : W) (x y : X) :
    p w * (b w x / ∑ z, b w z) * k w x y =
    p w * (b w y / ∑ z, b w z) * k w y x := by
  rw [mul_assoc, mul_assoc, div_mul_eq_mul_div, div_mul_eq_mul_div, h]

-- Whitened feature coordinates: variance is a sum over all ordered edge pairs.
theorem variance (f : E → D → ℝ) :
    ∑ d, (∑ e, f e d)^2 = ∑ e, ∑ g, ∑ d, f e d * f g d := by
  simp_rw [pow_two, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_comm

-- Sum the thermal fluctuations of centered edge scores, not raw repeats.
theorem connected_response (p : X → ℝ) (u : X → E → D → ℝ) :
    (∑ x, p x * ∑ d, (∑ e, u x e d)^2) -
      (∑ d, (∑ e, ∑ x, p x * u x e d)^2) =
    ∑ e, ∑ f, ((∑ x, p x * ∑ d, u x e d * u x f d) -
      ∑ d, (∑ x, p x * u x e d) * (∑ x, p x * u x f d)) := by
  simp_rw [variance, Finset.sum_sub_distrib, Finset.mul_sum]
  congr 1
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_comm

theorem gaussian_bonus (v : ℝ≥0) (n : ℕ) :
    Real.log (mgf id (gaussianReal 0 v) (n : ℝ)) = (v : ℝ) * (n : ℝ)^2 / 2 := by
  rw [mgf_id_gaussianReal, Real.log_exp, zero_mul, zero_add]

theorem repeat_excess (v : ℝ≥0) (n : ℕ) :
    Real.log (mgf id (gaussianReal 0 v) (n : ℝ)) -
      n * Real.log (mgf id (gaussianReal 0 v) (1 : ℝ)) =
    (v : ℝ) * n * ((n : ℝ) - 1) / 2 := by
  rw [gaussian_bonus, mgf_id_gaussianReal, Real.log_exp]
  ring

-- Unit marginal variance before matching the contact partition sum.
theorem field_norm (a : D → ℝ) (ha : 0 < ∑ i, (a i)^2) :
    ∑ i, (a i / Real.sqrt (∑ j, (a j)^2))^2 = 1 := by
  simp_rw [div_pow, Real.sq_sqrt ha.le]
  rw [← Finset.sum_div, div_self ha.ne']

theorem match_mass (u : E → ℝ) (target : ℝ) (ht : 0 < target)
    (hu : 0 < ∑ e, Real.exp (u e)) :
    ∑ e, Real.exp (u e - Real.log ((∑ g, Real.exp (u g)) / target)) = target := by
  simp_rw [Real.exp_sub, Real.exp_log (div_pos hu ht)]
  rw [← Finset.sum_div, div_div_eq_mul_div, mul_comm, mul_div_cancel_right₀ _ hu.ne']

-- Matched mass implies a nonpositive baseline-weighted mean log correction.
theorem mean_shift (p s : E → ℝ) (hp : ∀ e, 0 ≤ p e)
    (h : ∑ e, p e * Real.exp (s e) = ∑ e, p e) :
    ∑ e, p e * s e ≤ 0 := by
  have bound : ∑ e, p e * (s e + 1) ≤ ∑ e, p e * Real.exp (s e) :=
    Finset.sum_le_sum fun e _ => mul_le_mul_of_nonneg_left (Real.add_one_le_exp _) (hp e)
  simp_rw [mul_add, mul_one, Finset.sum_add_distrib, h] at bound
  exact (add_le_iff_nonpos_left).mp bound

-- Comparing two sets of poses by integrated Boltzmann weight per unit volume.
theorem tail_enrichment (a b : E → ℝ) (u : E → ℝ)
    (ha : ∀ i, 0 ≤ a i) (hb : ∀ i, 0 ≤ b i)
    (ordered : ∀ i j, 0 < a i → 0 < b j → u i ≤ u j) :
    (∑ i, a i) * (∑ j, b j * Real.exp (-u j)) ≤
    (∑ i, a i * Real.exp (-u i)) * (∑ j, b j) := by
  simp_rw [Finset.sum_mul, Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => ?_
  rcases (ha i).eq_or_lt with h | h
  · simp [← h]
  rcases (hb j).eq_or_lt with g | g
  · simp [← g]
  rw [← mul_assoc, mul_right_comm (a i) (Real.exp (-u i))]
  exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (neg_le_neg (ordered i j h g)))
    (mul_nonneg (ha i) (hb j))

-- l is episode length, a its entry indicator, y the count of tail frames.
theorem episode_decomposition (l a y : E → ℝ) (q : ℝ) :
    (∑ i, y i) - q * (∑ i, l i) =
      (∑ i, l i * (a i - q)) + (∑ i, (y i - l i * a i)) := by
  rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun _ _ => by ring

-- Selecting on a shared field can lower initial energy even for a zero-mean
-- field. This inequality is about energy, NOT retention after release.
omit [Fintype X] in
theorem selection_gain (u : W → X → ℝ) (pick : W → X)
    (best : ∀ w x, u w (pick w) ≤ u w x) (p : W → ℝ) (hp : ∀ w, 0 ≤ p w)
    (other : W → X) :
    ∑ w, p w * u w (pick w) ≤ ∑ w, p w * u w (other w) :=
  Finset.sum_le_sum fun w _ => mul_le_mul_of_nonneg_left (best w (other w)) (hp w)

-- Distinct interface classes with independent unit-variance residuals.
-- Repetition does not average away their contribution per edge.
theorem repeated_variance (n : E → ℝ) (k : ℝ) (hk : k ≠ 0) :
    (∑ i, (k * n i)^2) / (∑ i, k * n i)^2 =
      (∑ i, (n i)^2) / (∑ i, n i)^2 := by
  simp_rw [mul_pow, ← Finset.mul_sum]
  rw [mul_pow, mul_div_mul_left _ _ (pow_ne_zero 2 hk)]

-- One independent local cell per site. This is not a factorization of the
-- interacting crystal's partition function.
theorem cell_factorization (z : E → ℝ) (hz : ∀ i, 0 < z i) :
    -Real.log (∏ i, z i) = ∑ i, -Real.log (z i) := by
  rw [Real.log_prod Finset.univ z (fun i _ => (hz i).ne'), Finset.sum_neg_distrib]

-- Store each bond in one direction; assign half of it to each endpoint.
theorem cell_static (e : E → E → ℝ) :
    (∑ i, ∑ j, (e i j + e j i) / 2) = ∑ i, ∑ j, e i j := by
  have swap : (∑ i, ∑ j, e j i) = ∑ i, ∑ j, e i j := Finset.sum_comm
  simp_rw [← Finset.sum_div, Finset.sum_add_distrib, swap]
  ring

-- A broader constant-energy cell beats a deeper one above this volume ratio.
theorem basin_tradeoff (a b u v : ℝ) (ha : 0 < a) (hb : 0 < b) :
    -Real.log (a * Real.exp (-u)) < -Real.log (b * Real.exp (-v)) ↔
      u - v < Real.log (a / b) := by
  rw [Real.log_mul ha.ne' (Real.exp_pos _).ne', Real.log_mul hb.ne' (Real.exp_pos _).ne',
    Real.log_exp, Real.log_exp, Real.log_div ha.ne' hb.ne']
  constructor <;> intro h <;> linarith

-- The degree-weighted sum counts the two endpoint scores of each dimer.
-- At zero displacement their sum is the dimer score; the surface correction
-- then recovers the original energy even on an irregular cut.
theorem dimer_cover (site deg : E → ℝ) (pair : D → ℝ) (k : ℝ) (hk : k ≠ 0)
    (incidence : ∑ d, pair d = ∑ i, deg i * site i) :
    ((∑ d, pair d) + ∑ i, (k - deg i) * site i) / k = ∑ i, site i := by
  rw [incidence, ← Finset.sum_add_distrib, div_eq_iff hk, Finset.sum_mul]
  exact Finset.sum_congr rfl fun _ _ => by ring

-- Crossing both packings with both fields cancels additive packing and
-- field effects. The remaining interaction need not have a positive sign.
theorem crossed_interaction (a b u v aa ab ba bb : ℝ) :
    ((a + u + aa) + (b + v + bb) - (a + v + ab) - (b + u + ba)) / 2 =
      (aa + bb - ab - ba) / 2 := by ring

-- One population-tempering step: hard exclusions can have zero weight.
theorem basin_bridge (b u : X → ℝ) (t h : ℝ)
    (hz : (∑ x, b x * Real.exp (-t * u x)) ≠ 0) :
    (∑ x, (b x * Real.exp (-t * u x) / ∑ y, b y * Real.exp (-t * u y)) *
      Real.exp (-h * u x)) =
      (∑ x, b x * Real.exp (-(t + h) * u x)) / ∑ y, b y * Real.exp (-t * u y) := by
  apply (eq_div_iff hz).mpr
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun x _ => ?_
  rw [mul_right_comm, div_mul_cancel₀ _ hz, mul_assoc, ← Real.exp_add]
  congr 2
  ring

-- A field favors the crystal relative to the aggregate iff it multiplies
-- the restricted crystal partition function by the larger factor.
theorem basin_cycle (c a c' a' : ℝ) (hc : 0 < c) (ha : 0 < a)
    (hc' : 0 < c') (ha' : 0 < a') :
    Real.log (c / a) < Real.log (c' / a') ↔ a' / a < c' / c := by
  rw [Real.log_lt_log_iff (div_pos hc ha) (div_pos hc' ha'),
    div_lt_div_iff₀ ha ha', div_lt_div_iff₀ ha hc, mul_comm c a']

-- Even equal-volume disjoint basins incur a multiplicity correction.
theorem basin_multiplicity (c a m : ℝ) (hc : 0 < c) (ha : 0 < a) (hm : 0 < m) :
    Real.log (c / (m * a)) = Real.log (c / a) - Real.log m := by
  rw [Real.log_div hc.ne' (mul_pos hm ha).ne', Real.log_mul hm.ne' ha.ne',
      Real.log_div hc.ne' ha.ne']
  ring

-- Dimensionless free energy is the mean basin free energy minus Shannon
-- entropy, at a single fixed disorder realization.
theorem basin_entropy (z p : X → ℝ) (hz : ∀ i, 0 < z i)
    (ht : 0 < ∑ j, z j) (hp : ∀ i, p i = z i / ∑ j, z j) :
    (∑ i, p i * (-Real.log (z i))) - (-(∑ i, p i * Real.log (p i))) =
      -Real.log (∑ j, z j) := by
  have hsum : ∑ i, p i = 1 := by
    simp_rw [hp, ← Finset.sum_div, div_self ht.ne']
  rw [sub_neg_eq_add, ← Finset.sum_add_distrib]
  calc
    _ = ∑ i, p i * (-Real.log (∑ j, z j)) := by
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [hp i, Real.log_div (hz i).ne' ht.ne']
      ring
    _ = _ := by rw [← Finset.sum_mul, hsum, one_mul]

-- A reference held in basin i does not tilt its own probability.
theorem reference_replica [DecidableEq X] (p : X → ℝ) (hp : ∑ i, p i = 1)
    (i : X) (h : ℝ) :
    (∑ j, p j * Real.exp (if i = j then h else 0)) =
      1 + (Real.exp h - 1) * p i := by
  calc
    _ = ∑ j, (p j + if i = j then (Real.exp h - 1) * p j else 0) := by
      refine Finset.sum_congr rfl fun j _ => ?_
      by_cases he : i = j
      · rw [if_pos he, if_pos he]; ring
      · simp [he]
    _ = _ := by rw [Finset.sum_add_distrib, hp]; simp

theorem symmetric_replica [DecidableEq X] (p : X → ℝ) (hp : ∑ i, p i = 1)
    (h : ℝ) :
    (∑ i, p i * ∑ j, p j * Real.exp (if i = j then h else 0)) =
      1 + (Real.exp h - 1) * ∑ i, (p i)^2 := by
  simp_rw [reference_replica p hp, mul_add, mul_one, Finset.sum_add_distrib, hp]
  rw [Finset.mul_sum]
  exact congrArg (1 + ·) (Finset.sum_congr rfl fun i _ => by ring)

-- Use the original basin probabilities, not the new ones, to separate
-- a fixed-occupancy change in log mass from the gain due to reselection.
theorem redistribution (p a b : X → ℝ) (hp : ∑ i, p i = 1) (u v : ℝ) :
    v - u = (∑ i, p i * (b i - a i)) +
      ∑ i, p i * ((a i - u) - (b i - v)) := by
  rw [← Finset.sum_add_distrib]
  calc
    _ = ∑ i, p i * (v - u) := by rw [← Finset.sum_mul, hp, one_mul]
    _ = _ := Finset.sum_congr rfl fun i _ => by ring

theorem redistribution_nonneg (p q : X → ℝ) (hp : ∀ i, 0 < p i) (hq : ∀ i, 0 < q i)
    (mass : ∑ i, p i = ∑ i, q i) :
    0 ≤ ∑ i, p i * (Real.log (p i) - Real.log (q i)) := by
  have h : ∑ i, p i * Real.exp (Real.log (q i) - Real.log (p i)) = ∑ i, p i := by
    rw [mass]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Real.exp_sub, Real.exp_log (hq i), Real.exp_log (hp i), mul_div_cancel₀ _ (hp i).ne']
  have bound := mean_shift p (fun i => Real.log (q i) - Real.log (p i))
    (fun i => (hp i).le) h
  simp_rw [← neg_sub (Real.log (q _)) (Real.log (p _)), mul_neg, Finset.sum_neg_distrib]
  exact neg_nonneg.mpr bound

-- Relative transforms computed from actual poses always close, even in a glass.
theorem observed_loop {G : Type*} [Group G] (a b c d : G) :
    (a⁻¹ * b) * (b⁻¹ * c) * (c⁻¹ * d) * (d⁻¹ * a) = 1 := by
  simp [mul_assoc]

-- Requiring identical transforms on opposite sides is an additional constraint.
theorem repeated_plaquette {G : Type*} [Group G] (g h : G) :
    g * h * g⁻¹ * h⁻¹ = 1 ↔ g * h = h * g := by
  rw [mul_inv_eq_one, mul_inv_eq_iff_eq_mul]

-- N center-of-mass Jacobians and dV = V d(log V); orientations stay rigid.
theorem pressure_ratio (n : ℕ) (p v w u u' : ℝ) (hv : 0 < v) (hw : 0 < w) :
    Real.log (w ^ (n + 1) * Real.exp (-u' - p * w) /
              (v ^ (n + 1) * Real.exp (-u - p * v))) =
      u - u' - p * (w - v) + ((n : ℝ) + 1) * Real.log (w / v) := by
  rw [Real.log_div (mul_pos (pow_pos hw _) (Real.exp_pos _)).ne'
        (mul_pos (pow_pos hv _) (Real.exp_pos _)).ne',
      Real.log_mul (pow_pos hw _).ne' (Real.exp_pos _).ne',
      Real.log_mul (pow_pos hv _).ne' (Real.exp_pos _).ne',
      Real.log_pow, Real.log_pow, Real.log_exp, Real.log_exp,
      Real.log_div hw.ne' hv.ne', Nat.cast_add, Nat.cast_one]
  ring

-- Finite quadrature form: q includes the insertion pose measure, and the
-- trial Boltzmann factor a is zero on overlaps, not conditioned on success.
theorem insertion_ratio (b v : X → ℝ) (q a : X → D → ℝ) (n : ℕ)
    (hz : (∑ x, b x) ≠ 0) :
    (∑ x, (b x / ∑ y, b y) * (v x / ((n : ℝ) + 1)) *
      ∑ d, q x d * a x d) =
    (∑ x, b x * (v x / ((n : ℝ) + 1)) * ∑ d, q x d * a x d) / ∑ y, b y := by
  apply (eq_div_iff hz).mpr
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun x _ => ?_
  rw [mul_right_comm, mul_right_comm (b x / _), div_mul_cancel₀ _ hz]

end ReversibleSampling.Quenched
