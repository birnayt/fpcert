import microscaling
import kernel_proofs.onednn_v4_gelu_erf_algebraic_safe.Defs

/-!
# Verified Solution — `onednn_v4_gelu_erf_algebraic_safe`

Zero `sorry`, zero `native_decide`, zero `bv_decide`, zero `Lean.ofReduceBool`.
-/

namespace KernelProofs.OneDNNV4Gelu

open Microscaling

-- DAG Node 1: Mask bit position of `0x80000000` shifted right by 1 (only bit 30 is true)
theorem dag_mask_shift_bit : ∀ i : Fin 32,
    f32SignMask.getLsbD (1 + i.val) = (i.val == 30) := by
  decide

-- DAG Node 2: Bit position of `+2.0f = 0x40000000` (only bit 30 is true)
theorem dag_two_bit : ∀ i : Fin 32,
    f32TwoBits.getLsbD i.val = (i.val == 30) := by
  decide

-- DAG Node 3: Bit position of `+0.0f = 0x00000000` (all bits false)
theorem dag_zero_bit : ∀ i : Fin 32,
    f32PosZeroBits.getLsbD i.val = false := by
  decide

-- DAG Node 4: Exact IEEE-754 binary32 decoding of `+2.0f`, `+0.0f`, `-0.0f`, and `0.5f`
theorem dag_f32_constants_decode :
    f32DecodeFinite f32TwoBits ≈ Q.ofNat 2 ∧
    f32DecodeFinite f32PosZeroBits ≈ (0 : Q) ∧
    f32DecodeFinite f32NegZeroBits ≈ (0 : Q) ∧
    f32DecodeFinite f32HalfBits ≈ Q.mk' 1 2 := by
  decide

-- DAG Node 5: Exact positive-branch algebraic identity `2 - u ≈ 1 + (1 - u)`
theorem dag_pos_branch_identity (u : Q) :
    (2 : Q) - u ≈ (1 : Q) + ((1 : Q) - u) := by
  change (2 * u.denInt - u.num * 1) * ((1 * (1 * u.den) : Nat) : Int) =
         (1 * ((1 * u.den : Nat) : Int) + (1 * u.denInt - u.num * 1) * 1) * ((1 * u.den : Nat) : Int)
  simp only [Nat.one_mul, Q.denInt]
  have h : 2 * u.denInt - u.num * 1 = 1 * u.denInt + (1 * u.denInt - u.num * 1) * 1 := by omega
  simpa [Q.denInt] using congrArg (· * (u.den : Int)) h

-- DAG Node 6: Exact negative-branch algebraic identity `0 - (-u) ≈ 1 + (-(1 - u))`
theorem dag_neg_branch_identity (u : Q) :
    (0 : Q) - (-u) ≈ (1 : Q) + (-((1 : Q) - u)) := by
  change (0 * u.denInt - (-u.num) * 1) * ((1 * (1 * u.den) : Nat) : Int) =
         (1 * ((1 * u.den : Nat) : Int) + (-(1 * u.denInt - u.num * 1)) * 1) * ((1 * u.den : Nat) : Int)
  simp only [Nat.one_mul, Q.denInt]
  have h : 0 * u.denInt - (-u.num) * 1 = 1 * u.denInt + (-(1 * u.denInt - u.num * 1)) * 1 := by omega
  simpa [Q.denInt] using congrArg (· * (u.den : Int)) h

-- DAG Node 7: Bitwise mask property for `v4SignedTexpBits`
theorem dag_sign_mask_msb_and_lower :
    f32SignMask.getLsbD 31 = true ∧
    (∀ i : Fin 32, (f32SignMask.getLsbD i.val && f32MagMask.getLsbD i.val) = false) := by
  decide

-- =============================================================================
-- Challenge Theorems (exact signatures matching Challenge.lean)
-- =============================================================================

theorem v4_bitshift_trick_all_2pow32 :
    ∀ s : BitVec 32,
      v4BaseBits s = if s.getMsbD 0 then f32PosZeroBits else f32TwoBits := by
  intro s
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  unfold v4BaseBits v4SignMask
  simp only [BitVec.getLsbD_xor, BitVec.getLsbD_ushiftRight, BitVec.getLsbD_and]
  have hm := dag_mask_shift_bit ⟨i, hi⟩
  have ht := dag_two_bit ⟨i, hi⟩
  have hz := dag_zero_bit ⟨i, hi⟩
  dsimp only at hm ht hz
  rw [hm, ht]
  by_cases h30 : i = 30
  · subst h30
    have hmsb : s.getLsbD (1 + 30) = s.getMsbD 0 := by
      simp [BitVec.getMsbD]
    rw [hmsb]
    cases hs : s.getMsbD 0 <;> simp [f32PosZeroBits, f32TwoBits]
  · have hne : (i == 30) = false := beq_false_of_ne h30
    rw [hne]
    cases hs : s.getMsbD 0 <;> simp [hz, ht, hne]

theorem v4_signed_texp_and_base_decode :
    (∀ s : BitVec 32,
      f32DecodeFinite (v4BaseBits s) ≈ if s.getMsbD 0 then (0 : Q) else Q.ofNat 2) ∧
    (∀ (texp s : BitVec 32),
      texp.getMsbD 0 = false →
      (v4SignedTexpBits texp s).getMsbD 0 = s.getMsbD 0 ∧
      (v4SignedTexpBits texp s &&& f32MagMask) = (texp &&& f32MagMask)) := by
  constructor
  · intro s
    rw [v4_bitshift_trick_all_2pow32 s]
    cases s.getMsbD 0
    · exact dag_f32_constants_decode.1
    · exact dag_f32_constants_decode.2.1
  · intro texp s htexp
    constructor
    · unfold v4SignedTexpBits v4SignMask
      simp only [BitVec.getMsbD, Nat.lt_of_lt_of_le (by decide : 0 < 32) (Nat.le_refl 32),
        decide_true, Bool.true_and, Nat.sub_zero, BitVec.getLsbD_xor, BitVec.getLsbD_and]
      have h31 : f32SignMask.getLsbD 31 = true := dag_sign_mask_msb_and_lower.1
      have ht31 : texp.getLsbD 31 = false := by
        simpa [BitVec.getMsbD] using htexp
      rw [h31, ht31]
      cases s.getLsbD 31 <;> rfl
    · apply BitVec.eq_of_getLsbD_eq
      intro i hi
      unfold v4SignedTexpBits v4SignMask
      simp only [BitVec.getLsbD_and, BitVec.getLsbD_xor]
      have hdisj := dag_sign_mask_msb_and_lower.2 ⟨i, hi⟩
      dsimp only at hdisj
      cases hsm : f32SignMask.getLsbD i <;> cases hmm : f32MagMask.getLsbD i <;>
        simp_all

theorem v4_algebraic_identity_exact :
    ∀ (s u : Q),
      geluV4 s u ≈ geluClassicFma s u := by
  intro s u
  unfold geluV4 geluClassicFma
  dsimp only
  have hfac : ∀ a : Q,
      Q.mk' 1 2 * s * ((1 : Q) + a) ≈ Q.mk' 1 2 * s + Q.mk' 1 2 * s * a := by
    intro a
    exact Q.eqv_trans (Q.mul_add_left (Q.mk' 1 2 * s) (1 : Q) a)
      (Q.add_congr (Q.mul_one _) (Q.eqv_refl _))
  by_cases hs : (0 : Q) ≤ s
  · simp only [hs, ↓reduceIte]
    exact Q.eqv_trans (Q.mul_congr (Q.eqv_refl _) (dag_pos_branch_identity u)) (hfac ((1 : Q) - u))
  · simp only [hs, ↓reduceIte]
    exact Q.eqv_trans (Q.mul_congr (Q.eqv_refl _) (dag_neg_branch_identity u)) (hfac (-((1 : Q) - u)))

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
  dsimp only [Q.isExactBinary32Normal, Q.isIEEE754Binary32RNEven, geluV4]
  decide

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
  intro texp r factorVal htexp hr
  dsimp only
  have hbase : v4BaseBits f32NegZeroBits = f32PosZeroBits := by
    simpa [f32NegZeroBits] using v4_bitshift_trick_all_2pow32 f32NegZeroBits
  have hsigned : (v4SignedTexpBits texp f32NegZeroBits).getMsbD 0 = true := by
    have h := (v4_signed_texp_and_base_decode.2 texp f32NegZeroBits htexp).1
    simpa [f32NegZeroBits] using h
  have hfnmadd : v4NegatedProdSignBit (v4SignedTexpBits texp f32NegZeroBits) r = false := by
    unfold v4NegatedProdSignBit f32MulSignBit
    rw [hsigned, hr]
    rfl
  refine ⟨hbase, ?_, hsigned, hfnmadd, ?_, ?_⟩
  · rw [hbase]
    exact dag_f32_constants_decode.2.1
  · rw [hfnmadd]
    decide
  · have hz : f32DecodeFinite f32HalfBits * f32DecodeFinite f32NegZeroBits ≈ (0 : Q) :=
      Q.eqv_trans (Q.mul_congr (Q.eqv_refl _) dag_f32_constants_decode.2.2.1) (Q.mul_zero _)
    exact Q.eqv_trans (Q.mul_congr hz (Q.eqv_refl factorVal)) (Q.zero_mul factorVal)

end KernelProofs.OneDNNV4Gelu
