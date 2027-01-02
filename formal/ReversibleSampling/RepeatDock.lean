import ReversibleSampling.PoissonMemory
import ReversibleSampling.PhysicsCore
import ReversibleSampling.FrozenContext

/-! One free body moves at fixed marks and spectator poses. Path indices are
unoriented simple four-body paths; absent edges give zero path score. -/
namespace ReversibleSampling.RepeatDock

open Finset PhysicsCore MemoryCore PoissonMemory

/-- One ordered mobile pair, with the same spectator templates in both directions.
Each template contributes a product, not two independently mixed marginals.
The common factor is the state-independent ordered-pair selection probability. -/
theorem pair_balance {I : Type*} (templates : Finset I)
    (a b c d : I → ℝ) (u volume common x y floor prior rate old new slots : ℝ)
    (n k : ℕ) (ho : 0 < old) (hn : 0 < new) (hs : Real.exp slots = new / old)
    (hu : 0 < u) (hu' : u ≤ 1) (hv : 0 < volume)
    (hab : ∀ i ∈ templates, 0 ≤ a i * b i) (hcd : ∀ i ∈ templates, 0 ≤ c i * d i) :
    let qf := pairDensity 1 u volume (templates.card : ℝ) (∑ i ∈ templates, a i * b i)
    let qr := pairDensity 1 u volume (templates.card : ℝ) (∑ i ∈ templates, c i * d i)
    Real.exp (-x) * Real.exp (-memoryRate floor prior rate n) * old * (common * qf) *
      probability Real.exp 0 1 (logRatio (y - x) (countDelta rate n k + slots)
        (Real.log qr - Real.log qf)) =
    Real.exp (-y) * Real.exp (-memoryRate floor prior rate k) * new * (common * qr) *
      probability Real.exp 0 1 (logRatio (x - y) (countDelta rate k n + -slots)
        (Real.log qf - Real.log qr)) := by
  intro qf qr
  have pos (s : ℝ) (h : 0 ≤ s) : 0 < pairDensity 1 u volume (templates.card : ℝ) s :=
    add_pos_of_pos_of_nonneg (div_pos hu (mul_pos hv hv))
      (mul_nonneg (sub_nonneg.mpr hu') (div_nonneg h (Nat.cast_nonneg _)))
  have hf : 0 < qf := pos _ (sum_nonneg hab)
  have hr : 0 < qr := pos _ (sum_nonneg hcd)
  linear_combination common * core_flow_balance x y floor prior rate old new slots qf qr n k ho hn hf hr hs

theorem kernel_swap (u v c angular : ℝ) :
    repeatKernel Real.exp 1 (1/2) 4 16 angular u v c =
    repeatKernel Real.exp 1 (1/2) 4 16 angular v u c := by
  unfold repeatKernel
  rw [add_comm u v]

theorem score_swap (a b : ℝ) : repeatScore a b = repeatScore b a := by
  unfold repeatScore
  split <;> split <;> linarith

/-- Moving one body can create or destroy paths. Include both in `paths`;
only paths containing the body need to be visited by the local update. -/
theorem incident_delta {P : Type*} (paths : Finset P) (touch : P → Prop)
    [DecidablePred touch] (old new : P → ℝ) (w : ℝ)
    (fixed : ∀ p ∈ paths, ¬touch p → new p = old p) :
    repeatEnergy w (∑ p ∈ paths with touch p, new p) -
      repeatEnergy w (∑ p ∈ paths with touch p, old p) =
    repeatEnergy w (∑ p ∈ paths, new p) - repeatEnergy w (∑ p ∈ paths, old p) := by
  have same : (∑ p ∈ paths with ¬touch p, new p) = ∑ p ∈ paths with ¬touch p, old p := by
    apply sum_congr rfl
    intro p hp
    exact fixed p (mem_filter.mp hp).1 (mem_filter.mp hp).2
  rw [← sum_filter_add_sum_filter_not paths touch new,
      ← sum_filter_add_sum_filter_not paths touch old, same]
  unfold repeatEnergy
  ring

/-- Accepted flow at a fixed free-body index. The common uniform index
probability cancels. `qf` and `qr` are the full mixture densities at the
new and old poses, not densities conditional on the sampled component.
`x,y` exclude the repeat energy; `chem` is the other chemistry delta. -/
theorem dock_balance {P I : Type*} (paths : Finset P) (touch : P → Prop)
    [DecidablePred touch] (old new : P → ℝ) (w : ℝ)
    (fixed : ∀ p ∈ paths, ¬touch p → new p = old p)
    (x y solv well like chem : ℝ) (de : solv + well + like + chem = y - x)
    (floor prior rate qf qr : ℝ) (n k : ℕ) (marks : Finset I) (a b : I → ℝ)
    (ha : ∀ i ∈ marks, 0 < a i) (hb : ∀ i ∈ marks, 0 < b i)
    (hf : 0 < qf) (hr : 0 < qr) :
    let X := x + repeatEnergy w (∑ p ∈ paths, old p)
    let Y := y + repeatEnergy w (∑ p ∈ paths, new p)
    let dr := repeatEnergy w (∑ p ∈ paths with touch p, new p) -
      repeatEnergy w (∑ p ∈ paths with touch p, old p)
    let dm := countDelta rate (n : ℝ) k + ∑ i ∈ marks, slotDelta Real.log (a i) (b i)
    let rev := countDelta rate (k : ℝ) n + ∑ i ∈ marks, slotDelta Real.log (b i) (a i)
    Real.exp (-X) * Real.exp (-memoryRate floor prior rate n) * (∏ i ∈ marks, a i) * qf *
      probability Real.exp 0 1 (dockLogRatio solv well like (chem + dr) dm
        (Real.log qr) (Real.log qf)) =
    Real.exp (-Y) * Real.exp (-memoryRate floor prior rate k) * (∏ i ∈ marks, b i) * qr *
      probability Real.exp 0 1 (dockLogRatio (-solv) (-well) (-like) (-chem - dr) rev
        (Real.log qf) (Real.log qr)) := by
  intro X Y dr dm rev
  have hd : solv + well + like + (chem + dr) = Y - X := by
    unfold dr X Y
    rw [incident_delta paths touch old new w fixed]
    linarith
  have hrde : -solv + -well + -like + (-chem - dr) = X - Y := by linarith
  have hs : (∑ i ∈ marks, slotDelta Real.log (b i) (a i)) =
      -(∑ i ∈ marks, slotDelta Real.log (a i) (b i)) := by
    rw [← sum_neg_distrib]
    apply sum_congr rfl
    intro i _
    exact (neg_sub _ _).symm
  unfold dockLogRatio rev dm
  rw [hd, hrde, hs]
  exact core_flow_balance X Y floor prior rate _ _ _ qf qr n k
    (prod_pos ha) (prod_pos hb) hf hr (slot_product marks a b ha hb)

/-- One labeled path and copy direction, paired with the same label in
reverse. `common` includes the direction probability, scale factors and
the equal Jacobians of opposite Cayley increments. -/
theorem path_balance (x y floor prior rate oldWeight newWeight slots common f r nx ny : ℝ)
    (n k : ℕ) (ho : 0 < oldWeight) (hn : 0 < newWeight)
    (hx : 0 < nx) (hy : 0 < ny) (hs : Real.exp slots = newWeight / oldWeight) :
    let qf := Real.exp (-f / 2) / nx
    let qr := Real.exp (-r / 2) / ny
    Real.exp (-x) * Real.exp (-memoryRate floor prior rate n) * oldWeight * (common * qf) *
      probability Real.exp 0 1 (dockLogRatio 0 0 0 (y - x) (countDelta rate n k + slots)
        (pathLog Real.log 2 r ny) (pathLog Real.log 2 f nx)) =
    Real.exp (-y) * Real.exp (-memoryRate floor prior rate k) * newWeight * (common * qr) *
      probability Real.exp 0 1 (dockLogRatio 0 0 0 (x - y) (countDelta rate k n - slots)
        (pathLog Real.log 2 f nx) (pathLog Real.log 2 r ny)) := by
  intro qf qr
  have hf : 0 < qf := div_pos (Real.exp_pos _) hx
  have hr : 0 < qr := div_pos (Real.exp_pos _) hy
  have h := congrArg (fun z : ℝ => common * z)
    (core_flow_balance x y floor prior rate oldWeight newWeight slots qf qr n k ho hn hf hr hs)
  have lf : Real.log qf = pathLog Real.log 2 f nx := by
    unfold qf
    rw [Real.log_div (Real.exp_pos _).ne' hx.ne', Real.log_exp]
    rfl
  have lr : Real.log qr = pathLog Real.log 2 r ny := by
    unfold qr
    rw [Real.log_div (Real.exp_pos _).ne' hy.ne', Real.log_exp]
    rfl
  rw [lf, lr] at h
  simp only [dockLogRatio, zero_add, sub_eq_add_neg] at h ⊢
  linear_combination h

open MeasureTheory ProbabilityTheory
open scoped ENNReal

variable {Y Z : Type*}

/-- Log target `-E + M` on hard-valid states. `L` is the log mixture
density at a pose given the frozen spectator/mark context. -/
noncomputable def gate (E M : Y × Z → ℝ) (L : Z → Y → ℝ) (x y : Y × Z) : ℝ≥0∞ :=
  ENNReal.ofReal (probability Real.exp 0 1
    (dockLogRatio 0 0 0 (E y - E x) (M y - M x) (L x.2 x.1) (L x.2 y.1)))

theorem gate_eq_mh (E M : Y × Z → ℝ) (L : Z → Y → ℝ) :
    gate E M L = frozenAcceptance (fun x => ENNReal.ofReal (Real.exp (-E x + M x)))
      (fun z _ y => ENNReal.ofReal (Real.exp (L z y))) := by
  funext x y
  unfold gate frozenAcceptance
  simp only [← ENNReal.ofReal_mul (Real.exp_pos _).le, ← Real.exp_add,
    ← ENNReal.ofReal_div_of_pos (Real.exp_pos _), ← Real.exp_sub]
  have h : -E y + M y + L x.2 x.1 - (-E x + M x + L x.2 y.1) =
      dockLogRatio 0 0 0 (E y - E x) (M y - M x) (L x.2 x.1) (L x.2 y.1) := by
    unfold dockLogRatio logRatio
    ring
  rw [h]
  unfold probability
  split
  · rw [ENNReal.ofReal_one, min_eq_left]
    exact ENNReal.one_le_ofReal.mpr (Real.one_le_exp_iff.mpr (by assumption))
  · rw [min_eq_right]
    exact ENNReal.ofReal_le_one.mpr (Real.exp_le_one_iff.mpr (le_of_not_ge (by assumption)))

noncomputable def target (valid : Y × Z → Bool) (E M : Y × Z → ℝ) (x : Y × Z) : ℝ≥0∞ :=
  if valid x then ENNReal.ofReal (Real.exp (-E x + M x)) else 0

/-- Invalid starting states are null under the target. Use the canonical MH
extension there; from valid states the host rejects every invalid draw. -/
noncomputable def hardGate (valid : Y × Z → Bool) (E M : Y × Z → ℝ) (L : Z → Y → ℝ)
    (x y : Y × Z) : ℝ≥0∞ :=
  if valid x then (if valid y then gate E M L x y else 0)
  else frozenAcceptance (target valid E M) (fun z _ t => ENNReal.ofReal (Real.exp (L z t))) x y

theorem hard_gate_eq_mh (valid : Y × Z → Bool) (E M : Y × Z → ℝ) (L : Z → Y → ℝ) :
    hardGate valid E M L =
      frozenAcceptance (target valid E M) (fun z _ t => ENNReal.ofReal (Real.exp (L z t))) := by
  funext x y
  cases hx : valid x <;> cases hy : valid y <;>
    simp [hardGate, hx, hy, gate_eq_mh, frozenAcceptance, target]

variable [MeasurableSpace Y] [MeasurableSpace Z]

/-- Out-of-support draws may be omitted from the proposal. `complete`
returns their mass and all hard and MH rejections to the original state. -/
theorem kernel_correct (μ : Measure Y) [SFinite μ] (ν : Measure Z) [SFinite ν]
    (κ : Kernel (Y × Z) Y) [IsSFiniteKernel κ]
    (valid : Y × Z → Bool) (E M : Y × Z → ℝ) (L : Z → Y → ℝ)
    (hp : Measurable (target valid E M))
    (hq : Measurable (fun w : Z × Y × Y => ENNReal.ofReal (Real.exp (L w.1 w.2.2))))
    (hκ : ∀ y z, κ (y, z) = μ.withDensity (fun t => ENNReal.ofReal (Real.exp (L z t))))
    (hmass : ∀ x, κ x Set.univ ≤ 1) :
    let K := complete ((frozenProposal κ).withDensity (hardGate valid E M L))
    let π := (μ.prod ν).withDensity (target valid E M)
    IsMarkovKernel K ∧ Kernel.IsReversible K π ∧ Kernel.Invariant K π := by
  rw [hard_gate_eq_mh]
  have finite : ∀ x, target valid E M x ≠ ⊤ := by
    intro x
    unfold target
    split <;> simp
  exact frozen_metropolis_hastings_correct μ ν κ _ (fun z _ y => ENNReal.ofReal (Real.exp (L z y)))
    hp hq finite (fun _ _ _ => ENNReal.ofReal_ne_top) hκ hmass

end ReversibleSampling.RepeatDock
