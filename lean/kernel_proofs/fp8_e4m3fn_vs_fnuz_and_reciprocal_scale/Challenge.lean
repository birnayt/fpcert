import microscaling
import kernel_proofs.fp8_e4m3fn_vs_fnuz_and_reciprocal_scale.Defs

/-!
# Challenge Specification — `fp8_e4m3fn_vs_fnuz_and_reciprocal_scale`

Immutable specification verifying NVIDIA `E4M3FN` × AMD `E4M3FNUZ` divergence across all
256 `BitVec 8` bit patterns and the `fp8_reciprocal_scale` zero-scale guard (`vllm#74695`).
-/

namespace KernelProofs.FP8ReciprocalAndDivergence

open Microscaling

theorem fp8_divergence_0x80_negzero_vs_nan :
    E4M3FN.isNaN 0x80#8 = false ∧
    E4M3FN.decode 0x80#8 ≈ (0 : Q) ∧
    E4M3FNUZ.isNaN 0x80#8 = true := by
  sorry

theorem fp8_divergence_0x7f_0xff_nan_vs_240 :
    E4M3FN.isNaN 0x7f#8 = true ∧
    E4M3FN.isNaN 0xff#8 = true ∧
    E4M3FNUZ.isNaN 0x7f#8 = false ∧
    E4M3FNUZ.isNaN 0xff#8 = false ∧
    E4M3FNUZ.decode 0x7f#8 ≈ Q.ofNat 240 ∧
    E4M3FNUZ.decode 0xff#8 ≈ Q.ofInt (-240) := by
  sorry

theorem fp8_divergence_factor_two_exhaustive :
    ∀ b : BitVec 8,
      E4M3FN.isNaN b = false →
      E4M3FNUZ.isNaN b = false →
      E4M3FN.decode b ≈ Q.ofNat 2 * E4M3FNUZ.decode b := by
  sorry

theorem fp8_divergence_range_gap_448_gt_240 :
    E4M3FN.isNaN 0x7e#8 = false ∧
    E4M3FN.decode 0x7e#8 ≈ Q.ofNat 448 ∧
    ∀ b : BitVec 8, E4M3FNUZ.isNaN b = false → (E4M3FNUZ.decode b).abs < E4M3FN.decode 0x7e#8 := by
  sorry

theorem fp8_reciprocal_scale_zero_guard_and_exact
    (x scale : Q) :
    (scale ≈ (0 : Q) →
      fp8ReciprocalScale scale ≈ (0 : Q) ∧
      e4m3fnClamp (quantScaleApply x scale) ≈ (0 : Q) ∧
      e4m3fnuzClamp (quantScaleApply x scale) ≈ (0 : Q)) ∧
    ((0 : Q) < scale →
      (0 : Q) < fp8ReciprocalScale scale ∧
      quantScaleApply x scale * scale ≈ x) := by
  sorry

end KernelProofs.FP8ReciprocalAndDivergence
