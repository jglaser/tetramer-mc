import Mathlib
import ReversibleSampling.MemoryCore

/-! Marked detailed balance of the Poisson-memory refresh.

The memory refresh keeps each of the `n` current slots independently with probability `1 - δ`
and adds `Poisson(δ Λ)` new slots. On counts this is the chain
`n → n'` with probability `Σ_k Binom(n, 1 - δ)(k) Poi(δ Λ)(n' - k)` (`k` kept slots). Each term
of this sum, weighted by the stationary `Poi(Λ)(n)`, is symmetric in `n` and `n'`, so the count
chain is reversible for `Poi(Λ)`. Below we lift this to the density of each marked history,
with kept slots represented once and discarded and newborn slots interchanged on reversal. -/

open Finset

namespace ReversibleSampling.PoissonMemory

/-- Poisson probability mass `e^{-a} a^n / n!`. -/
noncomputable def poi (a : ℝ) (n : ℕ) : ℝ := Real.exp (-a) * a ^ n / n.factorial

/-- Probability of keeping exactly `k` of `n` slots, each kept with probability `1 - δ`. -/
noncomputable def keep (δ : ℝ) (n k : ℕ) : ℝ := n.choose k * (1 - δ) ^ k * δ ^ (n - k)

/-- Count-level Poisson-memory intensity `Λ(x) = lam_floor + lam_prior + lam * N(x)`, including
the fixed monomer surface-prior rate `lam_prior`. -/
noncomputable def memoryRate (lam_floor lam_prior lam : ℝ) (entries : ℕ) : ℝ :=
  MemoryCore.total lam_floor lam_prior lam (entries : ℝ)

/-- Under a physical move changing the directed contact count from `entries` to `entries'`,
the ratio of Poisson-memory count normalization factors `exp(-Λ(x')) / exp(-Λ(x))` depends
only on the contact-count change `entries' - entries`; both `lam_floor` and `lam_prior` cancel
identically (`memory_delta` in `src/morph_mc.rs`). -/
theorem memoryRate_exp_ratio (lam_floor lam_prior lam : ℝ) (entries entries' : ℕ) :
    Real.exp (-memoryRate lam_floor lam_prior lam entries') /
        Real.exp (-memoryRate lam_floor lam_prior lam entries) =
      Real.exp (-lam * ((entries' : ℝ) - (entries : ℝ))) := by
  rw [← Real.exp_sub]
  congr 1
  unfold memoryRate MemoryCore.total
  ring

/-- Joint physical-plus-memory slot weight `π(x) * exp(-Λ(x)) * ∏_k μ_x(m_k)` times the
Metropolis acceptance with `dm = -lam * (N' - N) + ∑_k (log μ_{x'}(m_k) - log μ_x(m_k))` and
proposal density ratio `q_rev / q_fwd` (which may depend on the frozen memory slots `M`
and spectator contacts, as in `--memory-only` or Boltzmann-weighted library docking)
is symmetric under swapping `(x, q_fwd) ↔ (x', q_rev)`. -/
theorem memory_joint_flow_balance
    (e_x e_x' lam_floor lam_prior lam prod_mu_x prod_mu_x' q_fwd q_rev : ℝ)
    (entries entries' : ℕ)
    (hmu_x : 0 < prod_mu_x) (hmu_x' : 0 < prod_mu_x')
    (hq_fwd : 0 < q_fwd) (hq_rev : 0 < q_rev) :
    let w_x := Real.exp (-e_x) * Real.exp (-memoryRate lam_floor lam_prior lam entries) * prod_mu_x
    let w_x' := Real.exp (-e_x') * Real.exp (-memoryRate lam_floor lam_prior lam entries') * prod_mu_x'
    let dm_ratio := Real.exp (-lam * ((entries' : ℝ) - (entries : ℝ))) * (prod_mu_x' / prod_mu_x)
    let dm_ratio_rev := Real.exp (-lam * ((entries : ℝ) - (entries' : ℝ))) * (prod_mu_x / prod_mu_x')
    w_x * q_fwd * min 1 (Real.exp (-(e_x' - e_x)) * dm_ratio * (q_rev / q_fwd)) =
      w_x' * q_rev * min 1 (Real.exp (-(e_x - e_x')) * dm_ratio_rev * (q_fwd / q_rev)) := by
  intro w_x w_x' dm_ratio dm_ratio_rev
  have hwx : 0 < w_x := mul_pos (mul_pos (Real.exp_pos _) (Real.exp_pos _)) hmu_x
  have hwx' : 0 < w_x' := mul_pos (mul_pos (Real.exp_pos _) (Real.exp_pos _)) hmu_x'
  have hfx : 0 < w_x * q_fwd := mul_pos hwx hq_fwd
  have hfy : 0 < w_x' * q_rev := mul_pos hwx' hq_rev
  have hrat_fwd :
      Real.exp (-(e_x' - e_x)) * dm_ratio * (q_rev / q_fwd) = (w_x' * q_rev) / (w_x * q_fwd) := by
    dsimp [w_x, w_x', dm_ratio]
    have hexp_e : Real.exp (-(e_x' - e_x)) = Real.exp (-e_x') / Real.exp (-e_x) := by
      rw [← Real.exp_sub]
      congr 1
      ring
    have hexp_m := (memoryRate_exp_ratio lam_floor lam_prior lam entries entries').symm
    rw [hexp_e, hexp_m]
    have he1 : Real.exp (-e_x) ≠ 0 := ne_of_gt (Real.exp_pos _)
    have he2 : Real.exp (-memoryRate lam_floor lam_prior lam entries) ≠ 0 := ne_of_gt (Real.exp_pos _)
    have hm1 : prod_mu_x ≠ 0 := ne_of_gt hmu_x
    have hq1 : q_fwd ≠ 0 := ne_of_gt hq_fwd
    field_simp
  have hrat_rev :
      Real.exp (-(e_x - e_x')) * dm_ratio_rev * (q_fwd / q_rev) = (w_x * q_fwd) / (w_x' * q_rev) := by
    dsimp [w_x, w_x', dm_ratio_rev]
    have hexp_e : Real.exp (-(e_x - e_x')) = Real.exp (-e_x) / Real.exp (-e_x') := by
      rw [← Real.exp_sub]
      congr 1
      ring
    have hexp_m := (memoryRate_exp_ratio lam_floor lam_prior lam entries' entries).symm
    rw [hexp_e, hexp_m]
    have he1 : Real.exp (-e_x') ≠ 0 := ne_of_gt (Real.exp_pos _)
    have he2 : Real.exp (-memoryRate lam_floor lam_prior lam entries') ≠ 0 := ne_of_gt (Real.exp_pos _)
    have hm1 : prod_mu_x' ≠ 0 := ne_of_gt hmu_x'
    have hq1 : q_rev ≠ 0 := ne_of_gt hq_rev
    field_simp
  rw [hrat_fwd, hrat_rev]
  rw [mul_min_of_nonneg _ _ (le_of_lt hfx), mul_min_of_nonneg _ _ (le_of_lt hfy)]
  rw [mul_one, mul_one, mul_div_cancel₀ _ (ne_of_gt hfx),
    mul_div_cancel₀ _ (ne_of_gt hfy), min_comm]

/-- Exponentiating the accumulated Rust-style slot changes reconstructs the
product ratio, including empty memory and slots with unchanged intensity. -/
theorem slot_product {ι : Type*} (s : Finset ι) (old new : ι → ℝ)
    (ho : ∀ i ∈ s, 0 < old i) (hn : ∀ i ∈ s, 0 < new i) :
    Real.exp (∑ i ∈ s, MemoryCore.slotDelta Real.log (old i) (new i)) =
      (∏ i ∈ s, new i) / (∏ i ∈ s, old i) := by
  rw [Real.exp_sum, ← prod_div_distrib]
  apply prod_congr rfl
  intro i hi
  rw [MemoryCore.slotDelta, Real.exp_sub, Real.exp_log (hn i hi), Real.exp_log (ho i hi)]

theorem core_acceptance (de rate old new slots qf qr : ℝ) (hf : 0 < qf) (hr : 0 < qr) :
    MemoryCore.probability Real.exp 0 1
      (MemoryCore.logRatio de (MemoryCore.countDelta rate old new + slots)
        (Real.log qr - Real.log qf)) =
    min 1 (Real.exp (-de) * (Real.exp (-rate * (new - old)) * Real.exp slots) * (qr / qf)) := by
  have h (a : ℝ) : MemoryCore.probability Real.exp 0 1 a = min 1 (Real.exp a) := by
    unfold MemoryCore.probability
    split
    · exact (min_eq_left (Real.one_le_exp_iff.mpr ‹0 ≤ a›)).symm
    · exact (min_eq_right (Real.exp_le_one_iff.mpr (le_of_not_ge ‹¬0 ≤ a›))).symm
  rw [h, MemoryCore.logRatio, MemoryCore.countDelta, Real.exp_add, Real.exp_add,
    Real.exp_add, Real.exp_sub, Real.exp_log hr, Real.exp_log hf]

/-- The shared log-space kernel satisfies the joint balance theorem on positive
densities. `slots` is the sum from `slot_product`; reversal negates it. -/
theorem core_flow_balance (x y floor prior rate oldWeight newWeight slots qf qr : ℝ)
    (n k : ℕ) (ho : 0 < oldWeight) (hn : 0 < newWeight)
    (hf : 0 < qf) (hr : 0 < qr) (hs : Real.exp slots = newWeight / oldWeight) :
    Real.exp (-x) * Real.exp (-memoryRate floor prior rate n) * oldWeight * qf *
      MemoryCore.probability Real.exp 0 1
        (MemoryCore.logRatio (y - x) (MemoryCore.countDelta rate n k + slots)
          (Real.log qr - Real.log qf)) =
    Real.exp (-y) * Real.exp (-memoryRate floor prior rate k) * newWeight * qr *
      MemoryCore.probability Real.exp 0 1
        (MemoryCore.logRatio (x - y) (MemoryCore.countDelta rate k n + -slots)
          (Real.log qf - Real.log qr)) := by
  rw [core_acceptance _ _ _ _ _ _ _ hf hr, core_acceptance _ _ _ _ _ _ _ hr hf,
    Real.exp_neg slots, hs, inv_div]
  exact memory_joint_flow_balance x y floor prior rate oldWeight newWeight qf qr n k ho hn hf hr

/-- One term of the flow `n → n'` through `k` kept slots, in symmetric closed form. -/
theorem flow_term_closed_form (Λ δ : ℝ) {n n' k : ℕ} (hk : k ≤ n) (hk' : k ≤ n') :
    poi Λ n * (keep δ n k * poi (δ * Λ) (n' - k)) =
      Real.exp (-Λ) * Real.exp (-(δ * Λ)) * Λ ^ (n + n' - k) * (1 - δ) ^ k
        * δ ^ (n + n' - 2 * k) / (k.factorial * (n - k).factorial * (n' - k).factorial) := by
  have hfac : (n.choose k : ℝ) = n.factorial / (k.factorial * (n - k).factorial) := by
    rw [Nat.choose_eq_factorial_div_factorial hk, Nat.cast_div
      (Nat.factorial_mul_factorial_dvd_factorial hk) (by positivity)]
    push_cast; ring
  have e1 : n + n' - k = n + (n' - k) := by omega
  have e2 : n + n' - 2 * k = (n - k) + (n' - k) := by omega
  rw [e1, e2]
  simp only [poi, keep, hfac, pow_add, mul_pow]
  field_simp

/-- Termwise detailed balance: the flow `n → n'` through `k` kept slots equals the flow
`n' → n` through `k` kept slots. -/
theorem flow_term_symmetric (Λ δ : ℝ) {n n' k : ℕ} (hk : k ≤ n) (hk' : k ≤ n') :
    poi Λ n * (keep δ n k * poi (δ * Λ) (n' - k)) =
      poi Λ n' * (keep δ n' k * poi (δ * Λ) (n - k)) := by
  rw [flow_term_closed_form Λ δ hk hk', flow_term_closed_form Λ δ hk' hk,
    Nat.add_comm n n']
  ring

/-- Transition probability of the count chain. -/
noncomputable def countStep (Λ δ : ℝ) (n n' : ℕ) : ℝ :=
  ∑ k ∈ range (min n n' + 1), keep δ n k * poi (δ * Λ) (n' - k)

/-- Detailed balance of the count chain for `Poi(Λ)`. -/
theorem count_detailed_balance (Λ δ : ℝ) (n n' : ℕ) :
    poi Λ n * countStep Λ δ n n' = poi Λ n' * countStep Λ δ n' n := by
  simp only [countStep, mul_sum, min_comm n n']
  apply sum_congr rfl
  intro k hk
  have hk : k ≤ min n' n := Nat.lt_succ_iff.mp (mem_range.mp hk)
  exact (flow_term_symmetric Λ δ (le_of_le_of_eq (hk.trans (min_le_right _ _)) rfl)
    (hk.trans (min_le_left _ _)))

section Marks

variable {M : Type*}

/-- Density of independent marks, including repeated values with multiplicity. -/
noncomputable def marks (p : M → ℝ) (ms : List M) : ℝ := (ms.map p).prod

/-- Every choice of survivor indices has the same density after grouping by fate. -/
theorem marks_group (p : M → ℝ) {ms kept lost : List M} (h : ms.Perm (kept ++ lost)) :
    marks p ms = marks p kept * marks p lost := by
  unfold marks
  rw [(h.map p).prod_eq, List.map_append, List.prod_append]

/-- Selecting a component by its rate then drawing its mark gives the intensity divided
by the total rate. The last sum has one component per directed contact, including N = 0. -/
theorem birth_mixture (floorRate priorRate rate : ℝ) (F P : M → ℝ)
    (contacts : List (M → ℝ)) (m : M) :
    let Λ := memoryRate floorRate priorRate rate contacts.length
    floorRate / Λ * F m + priorRate / Λ * P m +
        (contacts.map (fun K => rate / Λ * K m)).sum =
      MemoryCore.intensity floorRate priorRate rate (F m) (P m)
        (contacts.map (fun K => K m)).sum / Λ := by
  intro Λ
  have h (ks : List (M → ℝ)) :
      (ks.map (fun K => rate / Λ * K m)).sum =
        rate / Λ * (ks.map (fun K => K m)).sum := by
    induction ks with
    | nil => simp
    | cons a ks ih => simp only [List.map_cons, List.sum_cons, ih, mul_add]
  rw [h, MemoryCore.intensity]
  ring

/-- The marked Poisson law is exactly the weight used by physical moves, relative to
the unordered configuration reference measure (the factorial cancels at fixed memory). -/
theorem marked_weight (Λ : ℝ) (hΛ : 0 < Λ) (μ : M → ℝ) (ms : List M) :
    poi Λ ms.length * marks (fun m => μ m / Λ) ms =
      Real.exp (-Λ) * marks μ ms / ms.length.factorial := by
  have h : marks (fun m => μ m / Λ) ms = marks μ ms / Λ ^ ms.length := by
    induction ms with
    | nil => simp [marks]
    | cons a ms ih =>
      simp only [marks, List.map_cons, List.prod_cons, List.length_cons, pow_succ] at *
      rw [ih]
      ring
  rw [h, poi]
  field_simp

/-- Joint density on a thinning history. Conditional on the counts the survivor subset
is uniform, so group the i.i.d. old marks into kept and discarded lists. The reference
measure uses one copy of the common marks (not two independent copies on a diagonal).
`birth` is kept separate from the stationary density `p` to expose the matching condition. -/
noncomputable def markedFlow (Λ δ : ℝ) (p birth : M → ℝ) (kept lost born : List M) : ℝ :=
  poi Λ (kept ++ lost).length * marks p (kept ++ lost) *
    (keep δ (kept ++ lost).length kept.length * poi (δ * Λ) born.length * marks birth born)

/-- Detailed balance pointwise in all three groups of marks, for any mark space.
Reversal swaps lost and born and leaves the common marks unchanged. -/
theorem marked_detailed_balance (Λ δ : ℝ) (p : M → ℝ) (kept lost born : List M) :
    markedFlow Λ δ p p kept lost born = markedFlow Λ δ p p kept born lost := by
  have h := flow_term_symmetric Λ δ
    (Nat.le_add_right kept.length lost.length) (Nat.le_add_right kept.length born.length)
  simp only [Nat.add_sub_cancel_left] at h
  simp only [markedFlow, List.length_append, marks, List.map_append, List.prod_append]
  linear_combination (kept.map p).prod * (lost.map p).prod * (born.map p).prod * h

/-- Instantiate the refresh with the sampler's floor/prior/directed-contact draw,
against the normalized intensity used in the physical-move weight. -/
theorem memory_refresh_balance (floorRate priorRate rate δ : ℝ) (F P : M → ℝ)
    (contacts : List (M → ℝ)) (kept lost born : List M) :
    let Λ := memoryRate floorRate priorRate rate contacts.length
    let p := fun m => MemoryCore.intensity floorRate priorRate rate (F m) (P m)
      (contacts.map (fun K => K m)).sum / Λ
    let draw := fun m => floorRate / Λ * F m + priorRate / Λ * P m +
      (contacts.map (fun K => rate / Λ * K m)).sum
    markedFlow Λ δ p draw kept lost born = markedFlow Λ δ p draw kept born lost := by
  intro Λ p draw
  have heq : draw = p := funext (birth_mixture floorRate priorRate rate F P contacts)
  rw [heq]
  exact marked_detailed_balance Λ δ p kept lost born

/-- The empty-to-singleton history already forces equality of the birth and target
mark densities. A clash filter applied only to births cannot preserve this balance. -/
theorem birth_law_necessary (Λ δ : ℝ) (hΛ : 0 < Λ) (hδ : 0 < δ) (p birth : M → ℝ)
    (balance : ∀ m, markedFlow Λ δ p birth [] [] [m] = markedFlow Λ δ p birth [] [m] []) :
    birth = p := by
  funext m
  have h := balance m
  have h' := marked_detailed_balance Λ δ p [] [] [m]
  simp [markedFlow, marks, poi, keep] at h h'
  have inner := mul_left_cancel₀ (Real.exp_pos (-Λ)).ne' (h.trans h'.symm)
  exact mul_left_cancel₀ (mul_pos (Real.exp_pos _) (mul_pos hδ hΛ)).ne' inner

end Marks

/-- In the anchor frame, no non-rejected translational component can lie outside
the search radius `max ‖centre‖ + cutoff`, even for a distant floor mark. -/
theorem dock_reach {V : Type*} [NormedAddCommGroup V] (t centre : V) (radius cutoff : ℝ)
    (hc : ‖centre‖ ≤ radius) (ht : ‖t - centre‖ ≤ cutoff) : ‖t‖ ≤ radius + cutoff := by
  calc
    ‖t‖ = ‖centre + (t - centre)‖ := by rw [add_sub_cancel]
    _ ≤ ‖centre‖ + ‖t - centre‖ := norm_add_le _ _
    _ ≤ radius + cutoff := add_le_add hc ht

end ReversibleSampling.PoissonMemory
