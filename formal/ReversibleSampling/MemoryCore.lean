/-! Arithmetic shared by the real-valued balance proof and the Float Rust exports.
Keep this module independent of Mathlib so it can also be compiled by LeanFran. -/

namespace ReversibleSampling.MemoryCore

@[inline] def total {α : Type} [Add α] [Mul α] (floor prior rate entries : α) : α :=
  floor + prior + rate * entries

@[inline] def intensity {α : Type} [Add α] [Mul α]
    (floor prior rate floorDensity priorDensity contactSum : α) : α :=
  floor * floorDensity + prior * priorDensity + rate * contactSum

@[inline] def countDelta {α : Type} [Neg α] [Mul α] [Sub α] (rate old new : α) : α :=
  -rate * (new - old)

@[inline] def slotDelta {α : Type} [Sub α] (log : α → α) (old new : α) : α :=
  log new - log old

@[inline] def logRatio {α : Type} [Neg α] [Add α] (energy memory proposal : α) : α :=
  -energy + memory + proposal

@[inline] def dockLogRatio {α : Type} [Neg α] [Add α] [Sub α]
    (solv well like chemistry memory logOld logNew : α) : α :=
  logRatio (solv + well + like + chemistry) memory (logOld - logNew)

@[inline] def pairDensity {α : Type} [Mul α] [Add α] [Sub α] [Div α]
    (one u volume count jointSum : α) : α :=
  u / (volume * volume) + (one - u) * (jointSum / count)

@[inline] def pathLog {α : Type} [Neg α] [Sub α] [Div α] (log : α → α)
    (two residualSq paths : α) : α :=
  -residualSq / two - log paths

@[inline] def probability {α : Type} [LE α] [DecidableLE α]
    (exp : α → α) (zero one ratio : α) : α :=
  if zero ≤ ratio then one else exp ratio

namespace F64

def total (floor prior rate entries : Float) : Float :=
  MemoryCore.total floor prior rate entries

def intensity (floor prior rate floorDensity priorDensity contactSum : Float) : Float :=
  MemoryCore.intensity floor prior rate floorDensity priorDensity contactSum

def countDelta (rate old new : Float) : Float := MemoryCore.countDelta rate old new
def slotDelta (old new : Float) : Float := MemoryCore.slotDelta Float.log old new
def logRatio (energy memory proposal : Float) : Float := MemoryCore.logRatio energy memory proposal
def dockLogRatio (solv well like chemistry memory logOld logNew : Float) : Float :=
  MemoryCore.dockLogRatio solv well like chemistry memory logOld logNew
def pairDensity (u volume count jointSum : Float) : Float :=
  MemoryCore.pairDensity (1 : UInt64).toFloat u volume count jointSum
def pathLog (residualSq paths : Float) : Float :=
  MemoryCore.pathLog Float.log (2 : UInt64).toFloat residualSq paths
-- Avoid pulling arbitrary-precision Nat conversion into the generated hot path.
def probability (ratio : Float) : Float :=
  MemoryCore.probability Float.exp (0 : UInt64).toFloat (1 : UInt64).toFloat ratio

end F64
end ReversibleSampling.MemoryCore
