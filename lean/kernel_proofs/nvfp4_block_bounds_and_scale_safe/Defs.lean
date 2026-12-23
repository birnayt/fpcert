import microscaling

/-!
# Shared Trusted Definitions — Target 1: `nvfp4_block_bounds_and_scale_safe`

Mirrors `vLLM` NVFP4 block quantization (`vllm#75198` scale safety + OCP NVFP4 16-elem block).
**Scope note:** Arithmetic over `Q` is exact rational arithmetic; `Option Q` models hardware/OCP
NaN propagation for `E4M3FN` NaN local scales (`0x7f`/`0xff`).
-/

namespace KernelProofs.NVFP4ScaleSafe

open Microscaling

/-- Exact IEEE-754 binary32 maximum finite value `(2 - 2^-23) * 2^127`. -/
def fp32Max : Q :=
  Q.ofNat 340282346638528859811704183484516925440

/-- Safe guarded reciprocal scale (`0` when `s ≤ 0`, `1/s` when `s > 0`). -/
def safeReciprocal (s : Q) : Q :=
  if (0 : Q) < s then Q.inv s else (0 : Q)

/-- Composed NVFP4 effective scale as `Option Q` (`none` iff `localScale` is `E4M3FN` NaN). -/
def composedScaleOpt (localScale : BitVec 8) (globalScale : Q) : Option Q :=
  match E4M3FN.decodeOpt localScale with
  | none => none
  | some s => some (s * globalScale)

/-- Maximum safe global scale so that `|E4M3FN.decode localScale * globalScale| ≤ fp32Max`
    holds for EVERY finite `E4M3FN` local scale (`≤ 448`). -/
def maxSafeGlobalScale : Q :=
  fp32Max / Q.ofNat 448

end KernelProofs.NVFP4ScaleSafe
