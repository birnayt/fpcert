import microscaling

/-!
# Shared Trusted Definitions — Target 2: `fp8_e4m3fn_vs_fnuz_and_reciprocal_scale`

Mirrors `vllm#74695` (`fp8_reciprocal_scale` zero-scale guard in `csrc/quantization/w8a8/fp8/common.cuh`),
FP8 reciprocal zero-scale guard, and NVIDIA `E4M3FN` × AMD `E4M3FNUZ` bit-level divergence.

**Scope note:** Bit-level divergence theorems (`0x80`, `0x7f`/`0xff`, factor-of-2, range `448` vs `240`)
are exhaustive over all 256 `BitVec 8` patterns. Reciprocal and clamp lemmas are over exact rational `Q`
(FP32 overflow of `1/scale` for subnormal/tiny FP32 scales and negative-scale conventions are outside `Q`).
-/

namespace KernelProofs.FP8ReciprocalAndDivergence

open Microscaling

/-- Exact rational model of `fp8_reciprocal_scale(scale)` from `vllm#74695`:
    returns `0` when `scale == 0`, and `1 / scale` otherwise. -/
def fp8ReciprocalScale (scale : Q) : Q :=
  if scale ≈ (0 : Q) then (0 : Q) else Q.inv scale

/-- Applying guarded reciprocal scale to an activation `x`. -/
def quantScaleApply (x scale : Q) : Q :=
  x * fp8ReciprocalScale scale

/-- Exact saturation clamp to NVIDIA `E4M3FN` finite range `[-448, +448]`. -/
def e4m3fnClamp (y : Q) : Q :=
  if y < Q.ofInt (-448) then Q.ofInt (-448)
  else if Q.ofNat 448 < y then Q.ofNat 448
  else y

/-- Exact saturation clamp to AMD `E4M3FNUZ` finite range `[-240, +240]`. -/
def e4m3fnuzClamp (y : Q) : Q :=
  if y < Q.ofInt (-240) then Q.ofInt (-240)
  else if Q.ofNat 240 < y then Q.ofNat 240
  else y

end KernelProofs.FP8ReciprocalAndDivergence
