import Mathlib.Analysis.MeanInequalitiesPow
import Mathlib.Analysis.MeanInequalities
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Tactic.Ring

/-!
Finite statements behind the extended repeat toy: fields `w` with law `p`,
configurations `x` of one phase with baseline weights `b`, and field factors
`F w x` multiplying those weights.
-/

namespace ReversibleSampling.RepeatToy

variable {W X E V : Type*} [Fintype W] [Fintype X] [Fintype E] [Fintype V]

-- The field-averaged log partition function is at most the log of the
-- baseline sum weighted by each configuration's field-averaged factor.
theorem annealed_bound (p : W → ℝ) (b : X → ℝ) (F : W → X → ℝ)
    (hp : ∀ w, 0 ≤ p w) (hp1 : ∑ w, p w = 1) (hZ : ∀ w, 0 < ∑ x, b x * F w x) :
    ∑ w, p w * Real.log (∑ x, b x * F w x) ≤
      Real.log (∑ x, b x * ∑ w, p w * F w x) := by
  have h := (strictConcaveOn_log_Ioi.concaveOn).le_map_sum (t := Finset.univ)
    (w := p) (p := fun w => ∑ x, b x * F w x) (fun w _ => hp w) hp1 (fun w _ => hZ w)
  simp only [smul_eq_mul] at h
  refine h.trans_eq ?_
  congr 1
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun w _ => by ring

-- If every configuration has field-averaged factor one, the field cannot
-- lower the phase's free energy on average.
theorem nonrepeating_nonpos (p : W → ℝ) (b : X → ℝ) (F : W → X → ℝ)
    (hp : ∀ w, 0 ≤ p w) (hp1 : ∑ w, p w = 1) (hZ : ∀ w, 0 < ∑ x, b x * F w x)
    (hm : ∀ x, ∑ w, p w * F w x = 1) :
    ∑ w, p w * (Real.log (∑ x, b x * F w x) - Real.log (∑ x, b x)) ≤ 0 := by
  have h := annealed_bound p b F hp hp1 hZ
  simp only [hm, mul_one] at h
  simp_rw [mul_sub]
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul, hp1, one_mul]
  linarith

-- Independent site fields: a configuration using a set of distinct contact
-- types once each has field-averaged factor one.
theorem distinct_mean [DecidableEq E] (q R : V → ℝ) (hq : ∑ v, q v = 1) (hR : ∑ v, q v * R v = 1)
    (s : Finset E) :
    ∑ w : E → V, (∏ e, q (w e)) * ∏ e ∈ s, R (w e) = 1 := by
  have h : ∀ w : E → V, (∏ e, q (w e)) * ∏ e ∈ s, R (w e) =
      ∏ e, (q (w e) * if e ∈ s then R (w e) else 1) := by
    intro w
    rw [Finset.prod_mul_distrib, Finset.prod_ite_mem, Finset.univ_inter]
  simp_rw [h]
  have := Finset.prod_univ_sum (fun _ : E => (Finset.univ : Finset V))
    (fun e v => q v * if e ∈ s then R v else 1)
  rw [Fintype.piFinset_univ] at this
  rw [← this]
  refine Finset.prod_eq_one fun e _ => ?_
  by_cases he : e ∈ s <;> simp [he, hR, hq]

-- Contacts chosen independently from a calibrated distribution: no shift.
theorem independent_exact (p R : E → ℝ) (r : ℕ) (h : ∑ e, p e * R e = 1) :
    ∑ f : Fin r → E, ∏ i, (p (f i) * R (f i)) = 1 := by
  classical
  have := Finset.prod_univ_sum (fun _ : Fin r => (Finset.univ : Finset E))
    (fun _ e => p e * R e)
  rw [Fintype.piFinset_univ] at this
  rw [← this]
  simp [h]

-- One contact repeated r times: the calibrated weight can only grow.
theorem repeat_gain (p R : E → ℝ) (r : ℕ) (hp : ∀ e, 0 ≤ p e) (hp1 : ∑ e, p e = 1)
    (hR : ∀ e, 0 ≤ R e) (h : ∑ e, p e * R e = 1) :
    1 ≤ ∑ e, p e * R e ^ r := by
  have := Real.pow_arith_mean_le_arith_mean_pow Finset.univ p R
    (fun e _ => hp e) hp1 (fun e _ => hR e) r
  rwa [h, one_pow] at this

-- Probabilities frozen at baseline: a lower bound on the gain of any phase.
theorem frozen_lower (π s : X → ℝ) (hπ : ∀ x, 0 ≤ π x) (hπ1 : ∑ x, π x = 1) :
    ∑ x, π x * s x ≤ Real.log (∑ x, π x * Real.exp (s x)) := by
  have h := (strictConcaveOn_log_Ioi.concaveOn).le_map_sum (t := Finset.univ)
    (w := π) (p := fun x => Real.exp (s x)) (fun x _ => hπ x) hπ1
    (fun x _ => Real.exp_pos _)
  simpa using h

-- Choosing the best of finitely many packings after seeing the field gains
-- at most the log of their number when each has field-averaged factor one.
theorem selection_cap [Nonempty X] (p : W → ℝ) (G : W → X → ℝ) (pick : W → X)
    (hp : ∀ w, 0 ≤ p w) (hp1 : ∑ w, p w = 1) (hG : ∀ w x, 0 < G w x)
    (hm : ∀ x, ∑ w, p w * G w x = 1) :
    ∑ w, p w * Real.log (G w (pick w)) ≤ Real.log (Fintype.card X) := by
  have hZ : ∀ w, 0 < ∑ x, (1 : ℝ) * G w x := fun w => by
    simpa using Finset.sum_pos (fun x _ => hG w x) Finset.univ_nonempty
  have h := annealed_bound p (fun _ : X => (1 : ℝ)) G hp hp1 hZ
  simp only [hm, one_mul, mul_one, Finset.sum_const, Finset.card_univ, nsmul_eq_mul] at h
  refine le_trans (Finset.sum_le_sum fun w _ => mul_le_mul_of_nonneg_left ?_ (hp w)) h
  exact Real.log_le_log (hG w _)
    (Finset.single_le_sum (fun x _ => (hG w x).le) (Finset.mem_univ (pick w)))

end ReversibleSampling.RepeatToy
