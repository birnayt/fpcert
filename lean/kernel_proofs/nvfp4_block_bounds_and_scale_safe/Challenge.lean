import microscaling
import kernel_proofs.nvfp4_block_bounds_and_scale_safe.Defs

/-!
# Challenge Specification — `nvfp4_block_bounds_and_scale_safe`

Immutable specification mirroring `vllm#75198` and OCP NVFP4 block semantics (exact rational `Q`
with honest `Option Q` NaN propagation for `E4M3FN` NaN scales).
-/

namespace KernelProofs.NVFP4ScaleSafe

open Microscaling

theorem nvfp4_elem_quant_error_bounded
    (xs : Fin 16 → Q) (localScale : BitVec 8) (globalScale : Q)
    (hfin : E4M3FN.isNaN localScale = false)
    (hloc : (0 : Q) < E4M3FN.decode localScale)
    (hglob : (0 : Q) < globalScale)
    (hrange : ∀ i : Fin 16, (xs i).abs ≤ Q.ofNat 6 * (E4M3FN.decode localScale * globalScale)) :
    ∀ i : Fin 16,
      (NVFP4Block.dequantElem (NVFP4Block.quantize xs localScale globalScale) i - xs i).abs ≤
        E4M3FN.decode localScale * globalScale := by
  sorry

theorem nvfp4_block_l1_error_bounded
    (xs : Fin 16 → Q) (localScale : BitVec 8) (globalScale : Q)
    (hfin : E4M3FN.isNaN localScale = false)
    (hloc : (0 : Q) < E4M3FN.decode localScale)
    (hglob : (0 : Q) < globalScale)
    (hrange : ∀ i : Fin 16, (xs i).abs ≤ Q.ofNat 6 * (E4M3FN.decode localScale * globalScale)) :
    Q.sumFin (fun i : Fin 16 =>
      (NVFP4Block.dequantElem (NVFP4Block.quantize xs localScale globalScale) i - xs i).abs) ≤
      Q.ofNat 16 * (E4M3FN.decode localScale * globalScale) := by
  sorry

/-- All-zero block with a finite local scale (including `0x00`/`0x80` zero scale) dequantizes
    to `some 0`; a NaN local scale (`0x7f`/`0xff`) honestly propagates `none` (NaN). -/
theorem nvfp4_zero_block_finite_zero_and_nan_propagates
    (xs : Fin 16 → Q) (localScale : BitVec 8) (globalScale : Q) :
    (E4M3FN.isNaN localScale = false →
      (∀ i : Fin 16, xs i ≈ (0 : Q)) →
      ∀ i : Fin 16,
        ∃ q : Q, NVFP4Block.dequantElemOpt (NVFP4Block.quantize xs localScale globalScale) i = some q ∧ q ≈ (0 : Q)) ∧
    (E4M3FN.isNaN localScale = true →
      ∀ i : Fin 16,
        NVFP4Block.dequantElemOpt (NVFP4Block.quantize xs localScale globalScale) i = none) := by
  sorry

theorem nvfp4_composed_scale_no_fp32_overflow
    (localScale : BitVec 8) (globalScale : Q)
    (hfin : E4M3FN.isNaN localScale = false)
    (hglob : globalScale.abs ≤ maxSafeGlobalScale) :
    ∃ eff : Q, composedScaleOpt localScale globalScale = some eff ∧ eff.abs ≤ fp32Max := by
  sorry

theorem nvfp4_reciprocal_scale_safe_and_bounded
    (s minScale : Q) (hmin : (0 : Q) < minScale) (hs : minScale ≤ s) :
    safeReciprocal (0 : Q) ≈ (0 : Q) ∧
    (0 : Q) < safeReciprocal s ∧
    safeReciprocal s ≤ Q.inv minScale := by
  sorry

end KernelProofs.NVFP4ScaleSafe
