/-! Scalar kernels for the endpoint Hamiltonian and the marked docking proposal.
The host supplies geometry, Gaussian variates and the special-function constants. -/

namespace ReversibleSampling.PhysicsCore

@[inline] def repeatKernel {α : Type} [Add α] [Sub α] [Mul α] [Div α] [Neg α]
    (exp : α → α) (one half four variance angular u2 v2 cosine : α) : α :=
  exp (-half * ((u2 + v2) * half / variance + four * (one - cosine * cosine) / angular))

@[inline] def repeatScore {α : Type} [LE α] [DecidableLE α] (a b : α) : α :=
  if a ≤ b then b else a

@[inline] def repeatEnergy {α : Type} [Neg α] [Mul α] (weight score : α) : α :=
  -weight * score

@[inline] def mayerEnergy {α : Type} [Add α] [Neg α] (log : α → α) (one f : α) : α :=
  -log (one + f)

@[inline] def interfaceWeight {α : Type} [Add α] [Div α] (one total count : α) : α :=
  (one + total) / (one + count)

@[inline] def atomEnergy {α : Type} [Add α] [LE α] [DecidableLE α]
    (r2 split a0 a1 b0 b1 : α) : α :=
  if r2 ≤ split then a0 + b0 else a1 + b1

@[inline] def capped {α : Type} [Add α] [Neg α] [LT α] [DecidableLT α]
    (zero energy offset cap : α) : α :=
  let e := energy + offset
  if zero < cap then
    if e < -cap then -cap else if cap < e then cap else e
  else e

@[inline] def binPosition {α : Type} [Add α] [Mul α] (one half cos n : α) : α :=
  (cos + one) * half * n

-- A continuation lets the same feature map feed Rust's virial sampler and the MC energy.
@[inline] def junction {α β : Type} [Add α] [Sub α] [Mul α] [Div α] [Neg α]
    (exp sqrt : α → α) (one half scale : α)
    (nn pp np pn aa bb d2 facing skew ma mb : α)
    (emit : α → α → α → α → α → α → α → α → β) : β :=
  let near := exp (-d2 / scale)
  emit nn pp (half * (np + pn)) ((one - aa) * (one - bb)) near
    (half * facing / sqrt (one + d2)) (near * skew) (ma * mb * pp)

@[inline] def wedge {α : Type} [Add α] [Mul α] (base : α)
    (w0 w1 w2 w3 w4 w5 w6 w7 f0 f1 f2 f3 f4 f5 f6 f7 : α) : α :=
  base + (w0*f0 + w1*f1 + w2*f2 + w3*f3 + w4*f4 + w5*f5 + w6*f6 + w7*f7)

@[inline] def haar {α : Type} [Mul α] [Div α] [LE α] [DecidableLE α]
    (sin : α → α) (zero one half theta : α) : α :=
  if theta ≤ zero then one else
    let s := half * theta / sin (half * theta)
    s * s

@[inline] def floorDensity {α : Type} [Mul α] [Div α] [Neg α]
    (exp : α → α) (normalizer t2 twiceVariance : α) : α :=
  normalizer * exp (-t2 / twiceVariance)

@[inline] def markDensity {α : Type} [Mul α] [Div α] [Neg α] [Sub α]
    (exp : α → α) (normalizer t2 theta vt vr jac mass : α) : α :=
  normalizer * exp (-t2 / vt - theta * theta / vr) * jac / mass

@[inline] def mixtureLog {α : Type} [Sub α] [Mul α] (log : α → α)
    (one uniform anchors weightSum : α) : α :=
  log (one - uniform) - log (anchors * weightSum)

@[inline] def componentLog {α : Type} [Add α] [Sub α] [Mul α] (log : α → α)
    (base weight nt nr t2 theta it ir jac : α) : α :=
  base + log weight + nt - t2 * it + nr - theta * theta * ir + log jac

@[inline] def bond {α : Type} [Sub α] [Mul α] (exp : α → α) (one beta cut : α) : α :=
  one - exp (beta * cut)

@[inline] def dockWeight {α : Type} [Add α] [Mul α] [Neg α] [LT α] [DecidableLT α]
    (exp : α → α) (zero limit beta energy : α) : α :=
  exp (capped zero (-beta * energy) zero limit)

@[inline] def translationLimit {α : Type} [Mul α] (sigmas st : α) : α :=
  sigmas * st

@[inline] def inSupport {α : Type} [Mul α] [LE α] [DecidableLE α]
    (t2 limit : α) : Bool :=
  decide (t2 ≤ limit * limit)

@[inline] def mixtureBranch {α : Type} [Add α] [LT α] [DecidableLT α]
    (u floor prior : α) : UInt8 :=
  if u < floor then 0 else if u < floor + prior then 1 else 2

-- These expressions are instantiated over arrays by EmitVirial.lean, not
-- evaluated by a Python loop over the millions of samples in each bank.
def reducedB2 {α : Type} [Sub α] [Div α] (one mayerSum excluded : α) : α :=
  one - mayerSum / excluded

def mayerTriangle {α : Type} [Sub α] [Mul α] (one ab ac bc : α) : α :=
  (ab - one) * (ac - one) * (bc - one)

def triplet {α : Type} [Mul α] [Neg α] (expm1 : α → α) (ab ac bc u3 multiplicity : α) : α :=
  ab * ac * bc * expm1 (-u3) * multiplicity

def reducedB3 {α : Type} [Mul α] [Neg α] [Div α] (four three integral : α) : α :=
  -four * integral / three

namespace F64

private def zero := (0 : UInt64).toFloat
private def one := (1 : UInt64).toFloat
private def half := one / (2 : UInt64).toFloat

def atomEnergy (r2 a0 a1 b0 b1 : Float) : Float :=
  PhysicsCore.atomEnergy r2 ((49 : UInt64).toFloat / (4 : UInt64).toFloat) a0 a1 b0 b1

def capped (energy offset cap : Float) : Float := PhysicsCore.capped zero energy offset cap
def mayerEnergy (f : Float) : Float := PhysicsCore.mayerEnergy Float.log one f
def interfaceWeight (total count : Float) : Float := PhysicsCore.interfaceWeight one total count
def binPosition (cos n : Float) : Float := PhysicsCore.binPosition one half cos n

structure Features where
  nn : Float
  pp : Float
  cross : Float
  rough : Float
  near : Float
  facing : Float
  skew : Float
  matching : Float

def junction (nn pp np pn aa bb d2 facing skew ma mb : Float) : Features :=
  PhysicsCore.junction Float.exp Float.sqrt one half (128 : UInt64).toFloat
    nn pp np pn aa bb d2 facing skew ma mb Features.mk

def wedge (base w0 w1 w2 w3 w4 w5 w6 w7 f0 f1 f2 f3 f4 f5 f6 f7 : Float) : Float :=
  PhysicsCore.wedge base w0 w1 w2 w3 w4 w5 w6 w7 f0 f1 f2 f3 f4 f5 f6 f7

def haar (theta : Float) : Float :=
  PhysicsCore.haar Float.sin zero one half theta

def floorDensity (normalizer t2 twiceVariance : Float) : Float :=
  PhysicsCore.floorDensity Float.exp normalizer t2 twiceVariance

def markDensity (normalizer t2 theta vt vr mass : Float) : Float :=
  PhysicsCore.markDensity Float.exp normalizer t2 theta vt vr (haar theta) mass

def mixtureLog (uniform anchors weightSum : Float) : Float :=
  PhysicsCore.mixtureLog Float.log one uniform anchors weightSum

def componentLog (base weight nt nr t2 theta it ir : Float) : Float :=
  PhysicsCore.componentLog Float.log base weight nt nr t2 theta it ir (haar theta)

def bond (beta cut : Float) : Float := PhysicsCore.bond Float.exp one beta cut

def dockWeight (beta energy : Float) : Float :=
  PhysicsCore.dockWeight Float.exp zero (25 : UInt64).toFloat beta energy

def translationLimit (st : Float) : Float :=
  PhysicsCore.translationLimit (10 : UInt64).toFloat st

def inSupport (t2 limit : Float) : Bool := PhysicsCore.inSupport t2 limit

def mixtureBranch (u floor prior : Float) : UInt8 :=
  PhysicsCore.mixtureBranch u floor prior

def repeatKernel (u2 v2 cosine angular : Float) : Float :=
  PhysicsCore.repeatKernel Float.exp one half (4 : UInt64).toFloat (16 : UInt64).toFloat
    angular u2 v2 cosine

def repeatScore (a b : Float) : Float := PhysicsCore.repeatScore a b
def repeatEnergy (weight score : Float) : Float := PhysicsCore.repeatEnergy weight score

end F64
end ReversibleSampling.PhysicsCore
