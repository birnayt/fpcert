import microscaling
import kernel_proofs.fp8_e4m3fn_vs_fnuz_and_reciprocal_scale.Defs

/-!
# Verified Solution — `fp8_e4m3fn_vs_fnuz_and_reciprocal_scale`

Zero `sorry`, zero `native_decide`, zero `Lean.ofReduceBool`.
-/

namespace KernelProofs.FP8ReciprocalAndDivergence

open Microscaling

-- DAG Node 1: Guarded reciprocal at any rational equivalent to 0 yields exact 0
theorem dag_reciprocal_at_zero (scale : Q) (h0 : scale ≈ (0 : Q)) :
    fp8ReciprocalScale scale ≈ (0 : Q) := by
  unfold fp8ReciprocalScale
  simp only [h0, ↓reduceIte]
  exact Q.eqv_refl 0

-- DAG Node 2: Applying guarded reciprocal at zero scale yields 0 for all x
theorem dag_quant_apply_zero_scale (x scale : Q) (h0 : scale ≈ (0 : Q)) :
    quantScaleApply x scale ≈ (0 : Q) := by
  unfold quantScaleApply
  exact Q.eqv_trans (Q.mul_congr (Q.eqv_refl x) (dag_reciprocal_at_zero scale h0)) (Q.mul_zero x)

-- DAG Node 3: Clamping any zero-equivalent value yields exact 0 in both E4M3FN and E4M3FNUZ
theorem dag_clamp_zero_both (y : Q) (hy : y ≈ (0 : Q)) :
    e4m3fnClamp y ≈ (0 : Q) ∧ e4m3fnuzClamp y ≈ (0 : Q) := by
  have hy0 : y.num = 0 := (Q.eqv_zero_iff y).mp hy
  have hd : (0 : Int) < y.denInt := Q.denInt_pos y
  constructor
  · unfold e4m3fnClamp
    have h1 : ¬(y < Q.ofInt (-448)) := by change ¬(y.num * 1 < (-448) * y.denInt); rw [hy0]; omega
    have h2 : ¬(Q.ofNat 448 < y) := by change ¬(448 * y.denInt < y.num * 1); rw [hy0]; omega
    simp only [h1, h2, ↓reduceIte]
    exact hy
  · unfold e4m3fnuzClamp
    have h1 : ¬(y < Q.ofInt (-240)) := by change ¬(y.num * 1 < (-240) * y.denInt); rw [hy0]; omega
    have h2 : ¬(Q.ofNat 240 < y) := by change ¬(240 * y.denInt < y.num * 1); rw [hy0]; omega
    simp only [h1, h2, ↓reduceIte]
    exact hy

-- DAG Node 4: For positive scale, reciprocal is strictly positive and exact inverse
theorem dag_reciprocal_pos_exact (x scale : Q) (hs : (0 : Q) < scale) :
    (0 : Q) < fp8ReciprocalScale scale ∧ quantScaleApply x scale * scale ≈ x := by
  have hne : ¬(scale ≈ (0 : Q)) := by
    rw [Q.eqv_zero_iff]
    rw [Q.zero_lt_iff] at hs
    exact Int.ne_of_gt hs
  unfold quantScaleApply
  unfold fp8ReciprocalScale
  simp only [hne, ↓reduceIte]
  constructor
  · exact Q.inv_pos hs
  · have h1 : (x * Q.inv scale) * scale ≈ x * (Q.inv scale * scale) := Q.mul_assoc x (Q.inv scale) scale
    have h2 : Q.inv scale * scale ≈ (1 : Q) := Q.eqv_trans (Q.mul_comm _ _) (Q.mul_inv_cancel hne)
    exact Q.eqv_trans h1 (Q.eqv_trans (Q.mul_congr (Q.eqv_refl x) h2) (Q.mul_one x))

-- =============================================================================
-- Challenge Theorems (exact signatures matching Challenge.lean)
-- =============================================================================

theorem fp8_divergence_0x80_negzero_vs_nan :
    E4M3FN.isNaN 0x80#8 = false ∧
    E4M3FN.decode 0x80#8 ≈ (0 : Q) ∧
    E4M3FNUZ.isNaN 0x80#8 = true :=
  FP8Divergence.bit_0x80_negzero_vs_nan

theorem fp8_divergence_0x7f_0xff_nan_vs_240 :
    E4M3FN.isNaN 0x7f#8 = true ∧
    E4M3FN.isNaN 0xff#8 = true ∧
    E4M3FNUZ.isNaN 0x7f#8 = false ∧
    E4M3FNUZ.isNaN 0xff#8 = false ∧
    E4M3FNUZ.decode 0x7f#8 ≈ Q.ofNat 240 ∧
    E4M3FNUZ.decode 0xff#8 ≈ Q.ofInt (-240) :=
  FP8Divergence.bit_0x7f_0xff_nan_vs_240

theorem fp8_divergence_factor_two_exhaustive :
    ∀ b : BitVec 8,
      E4M3FN.isNaN b = false →
      E4M3FNUZ.isNaN b = false →
      E4M3FN.decode b ≈ Q.ofNat 2 * E4M3FNUZ.decode b :=
  FP8Divergence.factor_two_all_common

theorem fp8_divergence_range_gap_448_gt_240 :
    E4M3FN.isNaN 0x7e#8 = false ∧
    E4M3FN.decode 0x7e#8 ≈ Q.ofNat 448 ∧
    ∀ b : BitVec 8, E4M3FNUZ.isNaN b = false → (E4M3FNUZ.decode b).abs < E4M3FN.decode 0x7e#8 :=
  ⟨FP8Divergence.range_gap_240_to_448.1, E4M3FN.max_patterns.1, FP8Divergence.range_gap_240_to_448.2⟩

theorem fp8_reciprocal_scale_zero_guard_and_exact
    (x scale : Q) :
    (scale ≈ (0 : Q) →
      fp8ReciprocalScale scale ≈ (0 : Q) ∧
      e4m3fnClamp (quantScaleApply x scale) ≈ (0 : Q) ∧
      e4m3fnuzClamp (quantScaleApply x scale) ≈ (0 : Q)) ∧
    ((0 : Q) < scale →
      (0 : Q) < fp8ReciprocalScale scale ∧
      quantScaleApply x scale * scale ≈ x) := by
  constructor
  · intro h0
    have hq := dag_quant_apply_zero_scale x scale h0
    have hc := dag_clamp_zero_both (quantScaleApply x scale) hq
    exact ⟨dag_reciprocal_at_zero scale h0, hc.1, hc.2⟩
  · intro hs
    exact dag_reciprocal_pos_exact x scale hs

end KernelProofs.FP8ReciprocalAndDivergence
