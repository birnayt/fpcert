import microscaling
import kernel_proofs.nvfp4_block_bounds_and_scale_safe.Defs

/-!
# Verified Solution — `nvfp4_block_bounds_and_scale_safe`

Zero `sorry`, zero `native_decide`, zero `Lean.ofReduceBool`.
-/

namespace KernelProofs.NVFP4ScaleSafe

open Microscaling

theorem dag_e4m3fn_abs_le_448 (b : BitVec 8) (hfin : E4M3FN.isNaN b = false) :
    (E4M3FN.decode b).abs ≤ Q.ofNat 448 :=
  E4M3FN.max_finite_448 b hfin

theorem dag_448_mul_maxSafeGlobalScale :
    Q.ofNat 448 * maxSafeGlobalScale ≈ fp32Max := by
  unfold maxSafeGlobalScale
  have h448 : (0 : Q) < Q.ofNat 448 := by decide
  exact Q.mul_div_cancel h448

theorem dag_product_le_fp32Max (localScale : BitVec 8) (globalScale : Q)
    (hfin : E4M3FN.isNaN localScale = false)
    (hglob : globalScale.abs ≤ maxSafeGlobalScale) :
    (E4M3FN.decode localScale * globalScale).abs ≤ fp32Max := by
  have hloc : (E4M3FN.decode localScale).abs ≤ Q.ofNat 448 := dag_e4m3fn_abs_le_448 localScale hfin
  have h1 : (E4M3FN.decode localScale).abs * globalScale.abs ≤ Q.ofNat 448 * globalScale.abs :=
    Q.mul_le_mul_of_nonneg_right hloc (Q.abs_nonneg globalScale)
  have h2 : Q.ofNat 448 * globalScale.abs ≤ Q.ofNat 448 * maxSafeGlobalScale :=
    Q.mul_le_mul_of_nonneg_left hglob (by decide)
  have h3 : (E4M3FN.decode localScale * globalScale).abs ≤ Q.ofNat 448 * maxSafeGlobalScale :=
    Q.le_of_eqv_of_le (Q.abs_mul _ _) (Q.le_trans h1 h2)
  exact Q.le_of_le_of_eqv h3 dag_448_mul_maxSafeGlobalScale

theorem dag_safeReciprocal_zero : safeReciprocal (0 : Q) ≈ (0 : Q) := by
  unfold safeReciprocal
  have h : ¬((0 : Q) < (0 : Q)) := by decide
  simp only [h, ↓reduceIte]
  exact Q.eqv_refl 0

theorem dag_safeReciprocal_pos_bound (s minScale : Q)
    (hmin : (0 : Q) < minScale) (hs : minScale ≤ s) :
    (0 : Q) < safeReciprocal s ∧ safeReciprocal s ≤ Q.inv minScale := by
  have hspos : (0 : Q) < s := Q.lt_of_lt_of_le hmin hs
  unfold safeReciprocal
  simp only [hspos, ↓reduceIte]
  exact ⟨Q.inv_pos hspos, Q.inv_le_inv_of_le hmin hs⟩

-- =============================================================================
-- Challenge Theorems (exact signatures matching Challenge.lean)
-- =============================================================================

theorem nvfp4_elem_quant_error_bounded
    (xs : Fin 16 → Q) (localScale : BitVec 8) (globalScale : Q)
    (hfin : E4M3FN.isNaN localScale = false)
    (hloc : (0 : Q) < E4M3FN.decode localScale)
    (hglob : (0 : Q) < globalScale)
    (hrange : ∀ i : Fin 16, (xs i).abs ≤ Q.ofNat 6 * (E4M3FN.decode localScale * globalScale)) :
    ∀ i : Fin 16,
      (NVFP4Block.dequantElem (NVFP4Block.quantize xs localScale globalScale) i - xs i).abs ≤
        E4M3FN.decode localScale * globalScale :=
  NVFP4Block.elem_error_bound xs localScale globalScale hfin hloc hglob hrange

theorem nvfp4_block_l1_error_bounded
    (xs : Fin 16 → Q) (localScale : BitVec 8) (globalScale : Q)
    (hfin : E4M3FN.isNaN localScale = false)
    (hloc : (0 : Q) < E4M3FN.decode localScale)
    (hglob : (0 : Q) < globalScale)
    (hrange : ∀ i : Fin 16, (xs i).abs ≤ Q.ofNat 6 * (E4M3FN.decode localScale * globalScale)) :
    Q.sumFin (fun i : Fin 16 =>
      (NVFP4Block.dequantElem (NVFP4Block.quantize xs localScale globalScale) i - xs i).abs) ≤
      Q.ofNat 16 * (E4M3FN.decode localScale * globalScale) :=
  NVFP4Block.block_l1_error_bound xs localScale globalScale hfin hloc hglob hrange

theorem nvfp4_zero_block_finite_zero_and_nan_propagates
    (xs : Fin 16 → Q) (localScale : BitVec 8) (globalScale : Q) :
    (E4M3FN.isNaN localScale = false →
      (∀ i : Fin 16, xs i ≈ (0 : Q)) →
      ∀ i : Fin 16,
        ∃ q : Q, NVFP4Block.dequantElemOpt (NVFP4Block.quantize xs localScale globalScale) i = some q ∧ q ≈ (0 : Q)) ∧
    (E4M3FN.isNaN localScale = true →
      ∀ i : Fin 16,
        NVFP4Block.dequantElemOpt (NVFP4Block.quantize xs localScale globalScale) i = none) := by
  constructor
  · intro hfin hz
    exact NVFP4Block.zero_block_exact xs localScale globalScale hfin hz
  · intro hnan
    exact NVFP4Block.nan_scale_propagates_nan (NVFP4Block.quantize xs localScale globalScale) hnan

theorem nvfp4_composed_scale_no_fp32_overflow
    (localScale : BitVec 8) (globalScale : Q)
    (hfin : E4M3FN.isNaN localScale = false)
    (hglob : globalScale.abs ≤ maxSafeGlobalScale) :
    ∃ eff : Q, composedScaleOpt localScale globalScale = some eff ∧ eff.abs ≤ fp32Max := by
  refine ⟨E4M3FN.decode localScale * globalScale, ?_, dag_product_le_fp32Max localScale globalScale hfin hglob⟩
  unfold composedScaleOpt E4M3FN.decodeOpt
  simp only [hfin, Bool.false_eq_true, ↓reduceIte]

theorem nvfp4_reciprocal_scale_safe_and_bounded
    (s minScale : Q) (hmin : (0 : Q) < minScale) (hs : minScale ≤ s) :
    safeReciprocal (0 : Q) ≈ (0 : Q) ∧
    (0 : Q) < safeReciprocal s ∧
    safeReciprocal s ≤ Q.inv minScale :=
  ⟨dag_safeReciprocal_zero, (dag_safeReciprocal_pos_bound s minScale hmin hs).1,
   (dag_safeReciprocal_pos_bound s minScale hmin hs).2⟩

end KernelProofs.NVFP4ScaleSafe
