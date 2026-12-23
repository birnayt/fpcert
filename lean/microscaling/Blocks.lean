import microscaling.E2M1
import microscaling.FP8
import microscaling.E8M0

/-!
# Microscaling Block Formats: `NVFP4` (16-elem) and `MXFP4` (32-elem) (`microscaling.Blocks`)

Formalizes block-scaled FP4 quantization and dequantization under exact rational (`Q`) arithmetic
with honest `Option Q` NaN propagation matching OCP MX and NVIDIA NVFP4 hardware semantics:
- **`NVFP4Block`**: 16 `E2M1` elements + 1 `E4M3FN` local scale + 1 `Q` global scale.
  A NaN `E4M3FN` local scale (`0x7f` / `0xff`) propagates NaN (`none`) to all 16 elements.
- **`MXFP4Block`**: 32 `E2M1` elements + 1 `E8M0` power-of-two scale.
  A NaN `E8M0` scale (`0xff`) propagates NaN (`none`) to all 32 elements.

**Scope note:** Quantization error bounds hold over exact rational block scaling (`|x_i| ≤ 6*S`);
scale derivation / rounding of `amax / 6` into `E4M3FN` or `E8M0` is outside these bounds.
-/

namespace Microscaling

-- =============================================================================
-- Generic Scaled E2M1 Quantization Error Lemma
-- =============================================================================

/-- Core per-element error bound for any positive block scale `S > 0`:
    if `|x| ≤ 6 * S`, then `|S * E2M1.decode (E2M1.encodeRN (x / S)) - x| ≤ S`. -/
theorem scaled_e2m1_elem_error (S x : Q) (hS : (0 : Q) < S) (hx : x.abs ≤ Q.ofNat 6 * S) :
    (S * E2M1.decode (E2M1.encodeRN (x / S)) - x).abs ≤ S := by
  have hS0 : (0 : Q) ≤ S := Q.le_of_lt hS
  have hq : (x / S).abs ≤ Q.ofNat 6 := by
    rw [Q.abs_le_iff] at hx ⊢
    constructor
    · have hlo : Q.ofInt (-6) * S ≤ x := by
        have heq : Q.ofInt (-6) * S ≈ -(Q.ofNat 6 * S) := by
          change ((-6) * S.num) * ((1 * S.den : Nat) : Int) = (-(6 * S.num)) * ((1 * S.den : Nat) : Int)
          rw [Int.neg_mul]
        exact Q.le_of_eqv_of_le heq hx.1
      have hdiv := Q.le_div_of_mul_le hS hlo
      have hneg : -(Q.ofNat 6) ≈ Q.ofInt (-6) := by decide
      exact Q.le_of_eqv_of_le hneg hdiv
    · exact Q.div_le_of_le_mul hS hx.2
  have herr : (E2M1.decode (E2M1.encodeRN (x / S)) - (x / S)).abs ≤ (1 : Q) :=
    E2M1.quant_error_bound (x / S) hq
  have hmul : S * (E2M1.decode (E2M1.encodeRN (x / S)) - (x / S)).abs ≤ S :=
    Q.le_of_le_of_eqv (Q.mul_le_mul_of_nonneg_left herr hS0) (Q.mul_one S)
  have hx_cancel : S * (x / S) ≈ x := Q.mul_div_cancel hS
  have hsub : S * E2M1.decode (E2M1.encodeRN (x / S)) - x ≈
              S * E2M1.decode (E2M1.encodeRN (x / S)) - S * (x / S) :=
    Q.sub_congr (Q.eqv_refl _) (Q.eqv_symm hx_cancel)
  have hfac : (S * E2M1.decode (E2M1.encodeRN (x / S)) - x).abs ≈
              S * (E2M1.decode (E2M1.encodeRN (x / S)) - (x / S)).abs :=
    Q.eqv_trans (Q.abs_congr hsub) (Q.abs_sub_mul_factor S _ _ hS0)
  exact Q.le_of_eqv_of_le hfac hmul

private theorem encodeRN_zero_num (q : Q) (h0 : q.num = 0) : E2M1.encodeRN q = 0x0#4 := by
  unfold E2M1.encodeRN
  dsimp only
  have hnotlt : ¬(q < (0 : Q)) := by
    change ¬(q.num * 1 < 0 * q.denInt)
    rw [h0]; omega
  simp only [hnotlt, ↓reduceIte]
  unfold E2M1.encodeMagRN
  have hle : q.abs ≤ Q.mk' 1 4 := by
    change (q.num.natAbs : Int) * 4 ≤ 1 * q.denInt
    rw [h0]
    have hd := Q.denInt_pos q
    omega
  simp only [hle, ↓reduceIte]

-- =============================================================================
-- NVFP4 Block (16 × E2M1 + E4M3FN local scale + Q global scale)
-- =============================================================================

structure NVFP4Block where
  elems : Fin 16 → BitVec 4
  localScale : BitVec 8
  globalScale : Q

namespace NVFP4Block

/-- Effective block scale as `Option Q`: `none` (NaN) iff `localScale` is `E4M3FN` NaN
    (`0x7f` or `0xff`), matching hardware/OCP NaN propagation. -/
def effectiveScaleOpt (b : NVFP4Block) : Option Q :=
  match E4M3FN.decodeOpt b.localScale with
  | none => none
  | some s => some (s * b.globalScale)

/-- Dequantized element `i : Fin 16` as `Option Q` (`none` iff `localScale` is NaN). -/
def dequantElemOpt (b : NVFP4Block) (i : Fin 16) : Option Q :=
  match effectiveScaleOpt b with
  | none => none
  | some eff => some (eff * E2M1.decode (b.elems i))

/-- Finite-scale rational dequantization (meaningful when `E4M3FN.isNaN b.localScale = false`). -/
def dequantElem (b : NVFP4Block) (i : Fin 16) : Q :=
  (E4M3FN.decode b.localScale * b.globalScale) * E2M1.decode (b.elems i)

/-- Safe block quantizer for finite scales: encodes `0x0#4` when effective scale `≤ 0`
    (avoiding `0 / 0` on finite zero-scale blocks); preserves `localScale` so a NaN
    `localScale` still propagates NaN through `dequantElemOpt`. -/
def quantize (xs : Fin 16 → Q) (localScale : BitVec 8) (globalScale : Q) : NVFP4Block :=
  let eff := E4M3FN.decode localScale * globalScale
  { elems := fun i =>
      if E4M3FN.isNaN localScale then 0x0#4
      else if (0 : Q) < eff then E2M1.encodeRN (xs i / eff)
      else 0x0#4
  , localScale := localScale
  , globalScale := globalScale }

/-- Honest hardware/OCP NaN propagation: if `localScale` is NaN (`0x7f` or `0xff`),
    every dequantized element of the NVFP4 block is `none` (NaN). -/
theorem nan_scale_propagates_nan (b : NVFP4Block) (hnan : E4M3FN.isNaN b.localScale = true) :
    ∀ i : Fin 16, dequantElemOpt b i = none := by
  intro i
  unfold dequantElemOpt effectiveScaleOpt E4M3FN.decodeOpt
  simp only [hnan, ↓reduceIte]

/-- All-zero input block with a **finite** `E4M3FN` local scale (including `0x00`/`0x80` zero scale
    or positive finite scale) dequantizes to `some q` with `q ≈ 0` (zero `0/0` NaN). -/
theorem zero_block_exact (xs : Fin 16 → Q) (localScale : BitVec 8) (globalScale : Q)
    (hfin : E4M3FN.isNaN localScale = false)
    (hz : ∀ i, xs i ≈ (0 : Q)) :
    ∀ i : Fin 16,
      ∃ q : Q, dequantElemOpt (quantize xs localScale globalScale) i = some q ∧ q ≈ (0 : Q) := by
  intro i
  unfold dequantElemOpt effectiveScaleOpt E4M3FN.decodeOpt quantize
  dsimp only
  simp only [hfin, Bool.false_eq_true, ↓reduceIte]
  refine ⟨_, rfl, ?_⟩
  by_cases hpos : (0 : Q) < E4M3FN.decode localScale * globalScale
  · simp only [hpos, ↓reduceIte]
    have hxi : (xs i).num = 0 := (Q.eqv_zero_iff (xs i)).mp (hz i)
    have hdiv0 : (xs i / (E4M3FN.decode localScale * globalScale)).num = 0 := by
      change (xs i).num * (Q.inv _).num = 0
      rw [hxi, Int.zero_mul]
    rw [encodeRN_zero_num _ hdiv0]
    exact Q.eqv_trans (Q.mul_congr (Q.eqv_refl _) E2M1.zero_bits.1) (Q.mul_zero _)
  · simp only [hpos, ↓reduceIte]
    exact Q.eqv_trans (Q.mul_congr (Q.eqv_refl _) E2M1.zero_bits.1) (Q.mul_zero _)

/-- Per-element NVFP4 quantization error bound: for any finite positive `localScale` and
    `globalScale > 0`, if `|x_i| ≤ 6 * S`, then `|dequant_i - x_i| ≤ S`. -/
theorem elem_error_bound (xs : Fin 16 → Q) (localScale : BitVec 8) (globalScale : Q)
    (hfin : E4M3FN.isNaN localScale = false)
    (hloc : (0 : Q) < E4M3FN.decode localScale)
    (hglob : (0 : Q) < globalScale)
    (hrange : ∀ i : Fin 16, (xs i).abs ≤ Q.ofNat 6 * (E4M3FN.decode localScale * globalScale)) :
    ∀ i : Fin 16,
      (dequantElem (quantize xs localScale globalScale) i - xs i).abs ≤
        E4M3FN.decode localScale * globalScale := by
  intro i
  have hS : (0 : Q) < E4M3FN.decode localScale * globalScale := Q.mul_pos hloc hglob
  unfold dequantElem quantize
  dsimp only
  simp only [hfin, Bool.false_eq_true, ↓reduceIte, hS]
  exact scaled_e2m1_elem_error (E4M3FN.decode localScale * globalScale) (xs i) hS (hrange i)

/-- Block-level L1 quantization error bound for NVFP4 (16 elements): `∑ |dequant_i - x_i| ≤ 16 * S`. -/
theorem block_l1_error_bound (xs : Fin 16 → Q) (localScale : BitVec 8) (globalScale : Q)
    (hfin : E4M3FN.isNaN localScale = false)
    (hloc : (0 : Q) < E4M3FN.decode localScale)
    (hglob : (0 : Q) < globalScale)
    (hrange : ∀ i : Fin 16, (xs i).abs ≤ Q.ofNat 6 * (E4M3FN.decode localScale * globalScale)) :
    Q.sumFin (fun i : Fin 16 => (dequantElem (quantize xs localScale globalScale) i - xs i).abs) ≤
      Q.ofNat 16 * (E4M3FN.decode localScale * globalScale) := by
  have hpt := elem_error_bound xs localScale globalScale hfin hloc hglob hrange
  have hsum := Q.sumFin_le_sumFin _ (fun _ : Fin 16 => E4M3FN.decode localScale * globalScale) hpt
  exact Q.le_of_le_of_eqv hsum (Q.sumFin_const_eqv 16 (E4M3FN.decode localScale * globalScale))

end NVFP4Block

-- =============================================================================
-- MXFP4 Block (32 × E2M1 + E8M0 power-of-two scale)
-- =============================================================================

structure MXFP4Block where
  elems : Fin 32 → BitVec 4
  scale : BitVec 8

namespace MXFP4Block

/-- Dequantized element `i : Fin 32` as `Option Q` (`none` iff `E8M0` scale is `0xff` NaN). -/
def dequantElemOpt (b : MXFP4Block) (i : Fin 32) : Option Q :=
  match E8M0.decodeOpt b.scale with
  | none => none
  | some s => some (s * E2M1.decode (b.elems i))

/-- Finite-scale rational dequantization (meaningful when `E8M0.isNaN b.scale = false`). -/
def dequantElem (b : MXFP4Block) (i : Fin 32) : Q :=
  E8M0.decode b.scale * E2M1.decode (b.elems i)

/-- MXFP4 block quantizer; preserves `scale` so a NaN `0xff` scale propagates NaN through `dequantElemOpt`. -/
def quantize (xs : Fin 32 → Q) (scale : BitVec 8) : MXFP4Block :=
  { elems := fun i =>
      if E8M0.isNaN scale then 0x0#4
      else E2M1.encodeRN (xs i / E8M0.decode scale)
  , scale := scale }

/-- Honest OCP MX NaN propagation: if `E8M0` scale is `0xff` (NaN), every element is `none` (NaN). -/
theorem nan_scale_propagates_nan (b : MXFP4Block) (hnan : E8M0.isNaN b.scale = true) :
    ∀ i : Fin 32, dequantElemOpt b i = none := by
  intro i
  unfold dequantElemOpt E8M0.decodeOpt
  simp only [hnan, ↓reduceIte]

/-- All-zero MXFP4 input block with a **finite** `E8M0` scale (`scale ≠ 0xff`) dequantizes to
    `some q` with `q ≈ 0`. -/
theorem zero_block_exact (xs : Fin 32 → Q) (scale : BitVec 8)
    (hfin : E8M0.isNaN scale = false)
    (hz : ∀ i, xs i ≈ (0 : Q)) :
    ∀ i : Fin 32, ∃ q : Q, dequantElemOpt (quantize xs scale) i = some q ∧ q ≈ (0 : Q) := by
  intro i
  unfold dequantElemOpt E8M0.decodeOpt quantize
  dsimp only
  simp only [hfin, Bool.false_eq_true, ↓reduceIte]
  refine ⟨_, rfl, ?_⟩
  have hxi : (xs i).num = 0 := (Q.eqv_zero_iff (xs i)).mp (hz i)
  have hdiv0 : (xs i / E8M0.decode scale).num = 0 := by
    change (xs i).num * (Q.inv (E8M0.decode scale)).num = 0
    rw [hxi, Int.zero_mul]
  rw [encodeRN_zero_num _ hdiv0]
  exact Q.eqv_trans (Q.mul_congr (Q.eqv_refl _) E2M1.zero_bits.1) (Q.mul_zero _)

/-- Per-element MXFP4 quantization error bound: for any finite `E8M0` scale (`scale ≠ 0xff`),
    if `|x_i| ≤ 6 * S`, then `|dequant_i - x_i| ≤ S`. -/
theorem elem_error_bound (xs : Fin 32 → Q) (scale : BitVec 8)
    (hfin : E8M0.isNaN scale = false)
    (hrange : ∀ i : Fin 32, (xs i).abs ≤ Q.ofNat 6 * E8M0.decode scale) :
    ∀ i : Fin 32,
      (dequantElem (quantize xs scale) i - xs i).abs ≤ E8M0.decode scale := by
  intro i
  have hS : (0 : Q) < E8M0.decode scale := E8M0.strictly_positive scale hfin
  unfold dequantElem quantize
  dsimp only
  simp only [hfin, Bool.false_eq_true, ↓reduceIte]
  exact scaled_e2m1_elem_error (E8M0.decode scale) (xs i) hS (hrange i)

/-- Block-level L1 quantization error bound for MXFP4 (32 elements): `∑ |dequant_i - x_i| ≤ 32 * S`. -/
theorem block_l1_error_bound (xs : Fin 32 → Q) (scale : BitVec 8)
    (hfin : E8M0.isNaN scale = false)
    (hrange : ∀ i : Fin 32, (xs i).abs ≤ Q.ofNat 6 * E8M0.decode scale) :
    Q.sumFin (fun i : Fin 32 => (dequantElem (quantize xs scale) i - xs i).abs) ≤
      Q.ofNat 32 * E8M0.decode scale := by
  have hpt := elem_error_bound xs scale hfin hrange
  have hsum := Q.sumFin_le_sumFin _ (fun _ : Fin 32 => E8M0.decode scale) hpt
  exact Q.le_of_le_of_eqv hsum (Q.sumFin_const_eqv 32 (E8M0.decode scale))

end MXFP4Block
end Microscaling
