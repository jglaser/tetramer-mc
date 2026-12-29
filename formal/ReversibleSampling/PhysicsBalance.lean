import ReversibleSampling.FkClusterMove
import ReversibleSampling.PhysicsCore
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add

/-! Identities for the real interpretation of the generated scalar kernels.
Geometry, random draws, and continuous measure normalizations are inputs. -/

namespace ReversibleSampling.PhysicsCore

theorem interface_positive (total count : ℝ) (ht : 0 ≤ total) (hc : 0 ≤ count) :
    0 < interfaceWeight 1 total count := by
  unfold interfaceWeight
  positivity

theorem interface_mayer (total count : ℝ) (hc : 0 ≤ count) :
    interfaceWeight 1 total count - 1 = (total - count) / (1 + count) := by
  unfold interfaceWeight
  have h : 0 < 1 + count := by positivity
  field_simp
  ring

theorem mayer_weight (f : ℝ) (h : -1 < f) :
    0 < 1 + f ∧ Real.exp (-mayerEnergy Real.log 1 f) = 1 + f := by
  have hp : 0 < 1 + f := by linarith
  exact ⟨hp, by simp [mayerEnergy, Real.exp_log hp]⟩

theorem mayer_sum_valid {ι : Type} (s : Finset ι) (a x : ι → ℝ)
    (ha : ∀ i, 0 ≤ a i) (hx : ∀ i, 0 ≤ x i) :
    -1 < ∑ i ∈ s, a i * x i :=
  lt_of_lt_of_le (by norm_num : (-1 : ℝ) < 0)
    (Finset.sum_nonneg fun i _ => mul_nonneg (ha i) (hx i))

theorem mayer_signed_valid {ι : Type} (s : Finset ι) (a x bound : ι → ℝ) (base : ℝ)
    (hx : ∀ i, |x i| ≤ bound i)
    (hb : (∑ i ∈ s, |a i| * bound i) < 1 + base) :
    -1 < base + ∑ i ∈ s, a i * x i := by
  have h : (∑ i ∈ s, -(|a i| * bound i)) ≤ ∑ i ∈ s, a i * x i := by
    apply Finset.sum_le_sum
    intro i _
    have hi := mul_le_mul_of_nonneg_left (hx i) (abs_nonneg (a i))
    rw [← abs_mul] at hi
    exact le_trans (neg_le_neg hi) (neg_abs_le _)
  rw [Finset.sum_neg_distrib] at h
  linarith

theorem mayer_closed_wedge (a b c : ℝ) (ha : -1 < a) (hb : -1 < b) (hc : -1 < c) :
    Real.exp (-(mayerEnergy Real.log 1 a + mayerEnergy Real.log 1 b +
      mayerEnergy Real.log 1 c)) = (1+a)*(1+b)*(1+c) := by
  rw [neg_add, neg_add, Real.exp_add, Real.exp_add, (mayer_weight a ha).2,
      (mayer_weight b hb).2, (mayer_weight c hc).2]

theorem mayer_b2_gradient (s d v : ℝ) :
    HasDerivAt (fun t => reducedB2 1 (s + t*d) v) (-d/v) 0 := by
  have h : HasDerivAt (fun t => s + t*d) d 0 := by
    simpa using HasDerivAt.const_add s ((hasDerivAt_id' (0 : ℝ)).mul_const d)
  simpa [reducedB2, neg_div] using HasDerivAt.const_sub 1 (h.div_const v)

theorem mayer_triangle_cubic (a b c : ℝ) :
    mayerTriangle 1 (1+a) (1+b) (1+c) = a*b*c := by
  unfold mayerTriangle
  ring

theorem mayer_triangle_gradient (a b c x y z : ℝ) :
    HasDerivAt (fun t => (a+t*x)*(b+t*y)*(c+t*z)) (x*b*c + a*y*c + a*b*z) 0 := by
  have h (s d : ℝ) : HasDerivAt (fun t => s + t*d) d 0 := by
    simpa using HasDerivAt.const_add s ((hasDerivAt_id' (0 : ℝ)).mul_const d)
  simpa [Pi.mul_def, add_mul] using ((h a x).mul (h b y)).mul (h c z)

theorem atom_swap (r split a b c d : ℝ) :
    atomEnergy r split a b c d = atomEnergy r split c d a b := by
  unfold atomEnergy
  split <;> exact add_comm _ _

theorem cap_bounds (e offset cap : ℝ) (hc : 0 < cap) :
    -cap ≤ capped 0 e offset cap ∧ capped 0 e offset cap ≤ cap := by
  simp only [capped, if_pos hc]
  split_ifs <;> constructor <;> linarith

theorem bin_bounds (cos n : ℝ) (hl : -1 ≤ cos) (hu : cos ≤ 1) (hn : 0 ≤ n) :
    binPosition 1 (1/2) cos n ∈ Set.Icc (0 : ℝ) n := by
  unfold binPosition
  constructor <;> nlinarith

/-- Exchange of the outer bodies interchanges the mixed dot products, normal
norms and matching scores. Both factors of the facing dot product change sign.
The identity holds for every readout, in particular the trained `wedge`. -/
theorem junction_swap {β : Type} (nn pp np pn aa bb d2 facing skew ma mb : ℝ)
    (emit : ℝ → ℝ → ℝ → ℝ → ℝ → ℝ → ℝ → ℝ → β) :
    junction Real.exp Real.sqrt 1 (1/2) 128 nn pp np pn aa bb d2 facing skew ma mb emit =
    junction Real.exp Real.sqrt 1 (1/2) 128 nn pp pn np bb aa d2 facing skew mb ma emit := by
  unfold junction
  rw [add_comm np pn, mul_comm (1 - aa) (1 - bb), mul_comm ma mb]

theorem wedge_zero (base a b c d e f g h : ℝ) :
    wedge base 0 0 0 0 0 0 0 0 a b c d e f g h = base := by
  simp [wedge]

theorem mixture_intervals (u f p : ℝ) (hp : 0 ≤ p) :
    (mixtureBranch u f p = 0 ↔ u < f) ∧
    (mixtureBranch u f p = 1 ↔ f ≤ u ∧ u < f + p) ∧
    (mixtureBranch u f p = 2 ↔ f + p ≤ u) := by
  unfold mixtureBranch
  split_ifs <;> simp <;> grind

theorem support_radius (r st : ℝ) (hr : 0 ≤ r) (hs : 0 ≤ st) :
    inSupport (r*r) (translationLimit 10 st) = true ↔ r ≤ 10 * st := by
  simp only [inSupport, translationLimit, decide_eq_true_eq]
  constructor
  · intro h
    nlinarith
  · intro h
    exact mul_self_le_mul_self hr h

theorem haar_identity (θ : ℝ) (h : 0 < θ) :
    haar Real.sin 0 1 (1/2) θ = θ^2 / (2 * (1 - Real.cos θ)) := by
  rw [haar, if_neg (not_le.mpr h)]
  have hc : Real.cos θ = 1 - 2 * Real.sin (1/2 * θ) ^ 2 := by
    calc
      Real.cos θ = Real.cos (2 * (1/2 * θ)) := by congr 1; ring
      _ = _ := by
        rw [Real.cos_two_mul']
        linarith [Real.sin_sq_add_cos_sq (1/2 * θ)]
  rw [hc, div_mul_div_comm]
  ring

theorem floor_positive (c t2 vt : ℝ) (hc : 0 < c) :
    0 < floorDensity Real.exp c t2 vt := mul_pos hc (Real.exp_pos _)

theorem weight_positive (beta e : ℝ) : 0 < dockWeight Real.exp 0 25 beta e :=
  Real.exp_pos _

/-- Docking rejects out-of-support draws rather than conditioning them. Inside
support its component is the same Gaussian/Haar density as the mark, multiplied
by the rotation-ball mass and the probability of choosing that component. -/
theorem component_mark_ratio (u anchors total weight nt nr t2 θ vt vr jac mass : ℝ)
    (hu : u < 1) (ha : 0 < anchors) (ht : 0 < total) (hw : 0 < weight)
    (hj : 0 < jac) (hm : 0 < mass) :
    Real.exp (componentLog Real.log (mixtureLog Real.log 1 u anchors total)
      weight nt nr t2 θ (1/vt) (1/vr) jac) =
    (1 - u) / (anchors * total) * weight *
      markDensity Real.exp (Real.exp nt * Real.exp nr) t2 θ vt vr jac mass * mass := by
  unfold componentLog mixtureLog markDensity
  rw [show Real.log (1 - u) - Real.log (anchors * total) + Real.log weight + nt -
        t2 * (1 / vt) + nr - θ * θ * (1 / vr) + Real.log jac =
      (Real.log (1 - u) - Real.log (anchors * total)) + Real.log weight + nt + nr +
        (-t2 / vt - θ * θ / vr) + Real.log jac by ring]
  simp only [Real.exp_add, Real.exp_sub, Real.exp_log (sub_pos.mpr hu),
    Real.exp_log (mul_pos ha ht), Real.exp_log hw, Real.exp_log hj]
  field_simp

theorem b2_matching (s t excluded : ℝ) (h : 0 < excluded) :
    reducedB2 1 s excluded = reducedB2 1 t excluded ↔ s = t := by
  simp [reducedB2, div_left_inj' h.ne']

/-- An open third edge contributes no pair triangle; an excluded edge
suppresses the irreducible correction. -/
theorem missing_edge (ab ac u mult : ℝ) :
    mayerTriangle 1 ab ac 1 = 0 ∧
    triplet (fun x => Real.exp x - 1) ab ac 0 u mult = 0 := by
  simp [mayerTriangle, triplet]

/-- A single triangle's irreducible contribution replaces the product of
pair Boltzmann factors by the full three-body weight. -/
theorem triangle_reweight (ab ac bc u : ℝ) :
    mayerTriangle 1 ab ac bc + triplet (fun x => Real.exp x - 1) ab ac bc u 1 =
      ab * ac * bc * Real.exp (-u) - ab*ac - ac*bc - bc*ab + ab + ac + bc - 1 := by
  unfold mayerTriangle triplet
  ring

theorem b3_additive (pair correction : ℝ) :
    reducedB3 4 3 (pair + correction) = reducedB3 4 3 pair + reducedB3 4 3 correction := by
  unfold reducedB3
  ring

open FkClusterMove

theorem fk_bond_survival (β e : ℝ) (he : e < 0) :
    1 - bond Real.exp 1 β e = fkBetaCutSurvival β e := by
  simp [bond, fkBetaCutSurvival, attractivePart, min_eq_right he.le]

theorem gca_bond_survival (β old cross : ℝ) (he : 0 < cross - old) :
    1 - bond Real.exp 1 β (-(cross - old)) = gcaCutSurvival β old cross := by
  simp [bond, gcaCutSurvival, repulsivePart, max_eq_right he.le]
  ring

end ReversibleSampling.PhysicsCore
