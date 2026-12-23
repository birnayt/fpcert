import microscaling
import kernel_proofs.onednn_v4_gelu_erf_algebraic_safe.Defs

/-!
# Challenge Specification — `onednn_v4_gelu_erf_algebraic_safe`

Immutable specification mirroring our V4 patch (`uxlfoundation/oneDNN#6896`):
1. Exact `BitVec 32` proof of `(sign >>> 1) ^ 0x40000000` across ALL `2^32` FP32 bit patterns.
2. Exact bit-to-rational bridge (`f32DecodeFinite (v4BaseBits s) ≈ 2` or `0`) and exact
   `v4SignedTexpBits` sign-transfer / magnitude-preservation theorem.
3. Exact rational equivalence between `geluV4 s u` and classic oneDNN FMA `geluClassicFma s u`.
4. Certified IEEE-754 binary32 RN-even separation witness at `u = 2^(-25)` showing classic
   `1 - fl(1 - u) = 0` (catastrophic cancellation) while V4 `0 - (-u) = 2^(-25) > 0`
   (and `0.5 * (-6) * u = -3 * 2^(-25) < 0`).
5. End-to-end `-0.0f` bitflow sign + exact-zero magnitude derivation from `v4BaseBits` and
   `v4SignedTexpBits`.
-/

namespace KernelProofs.OneDNNV4Gelu

open Microscaling

theorem v4_bitshift_trick_all_2pow32 :
    ∀ s : BitVec 32,
      v4BaseBits s = if s.getMsbD 0 then f32PosZeroBits else f32TwoBits := by
  sorry

theorem v4_signed_texp_and_base_decode :
    (∀ s : BitVec 32,
      f32DecodeFinite (v4BaseBits s) ≈ if s.getMsbD 0 then (0 : Q) else Q.ofNat 2) ∧
    (∀ (texp s : BitVec 32),
      texp.getMsbD 0 = false →
      (v4SignedTexpBits texp s).getMsbD 0 = s.getMsbD 0 ∧
      (v4SignedTexpBits texp s &&& f32MagMask) = (texp &&& f32MagMask)) := by
  sorry

theorem v4_algebraic_identity_exact :
    ∀ (s u : Q),
      geluV4 s u ≈ geluClassicFma s u := by
  sorry

theorem v4_negative_tail_fp32_separates_from_classic :
    let u := Q.pow2 (-25)
    let flOneMinusU := Q.ofInt 16777216 * Q.pow2 (-24)
    Q.isExactBinary32Normal u (-48) 8388608 ∧
    Q.isIEEE754Binary32RNEven ((1 : Q) - u) (-24) 16777216 ∧
    ((1 : Q) - flOneMinusU) ≈ (0 : Q) ∧
    ((0 : Q) - (-u)) ≈ u ∧
    (0 : Q) < ((0 : Q) - (-u)) ∧
    Q.isExactBinary32Normal (Q.ofNat 6) (-21) 12582912 ∧
    Q.isExactBinary32Normal (-(geluV4 (Q.ofInt (-6)) u)) (-47) 12582912 ∧
    geluV4 (Q.ofInt (-6)) u < (0 : Q) := by
  sorry

theorem v4_neg_zero_bitflow_preserves_neg_zero :
    ∀ (texp r : BitVec 32) (factorVal : Q),
      texp.getMsbD 0 = false →
      r.getMsbD 0 = false →
      let base := v4BaseBits f32NegZeroBits
      let signedTexp := v4SignedTexpBits texp f32NegZeroBits
      let fnmaddSign := v4NegatedProdSignBit signedTexp r
      base = f32PosZeroBits ∧
      f32DecodeFinite base ≈ (0 : Q) ∧
      signedTexp.getMsbD 0 = true ∧
      fnmaddSign = false ∧
      (f32MulSignBit f32HalfBits f32NegZeroBits ^^ fnmaddSign) = true ∧
      f32DecodeFinite f32HalfBits * f32DecodeFinite f32NegZeroBits * factorVal ≈ (0 : Q) := by
  sorry

end KernelProofs.OneDNNV4Gelu
