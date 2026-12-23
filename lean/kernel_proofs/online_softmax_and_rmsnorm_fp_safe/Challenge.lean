import microscaling
import kernel_proofs.online_softmax_and_rmsnorm_fp_safe.Defs

/-!
# Challenge Specification — `online_softmax_and_rmsnorm_fp_safe`

Immutable specification verifying:
1. Online softmax rescaling factor `2^(m_old - m_new) ∈ (0, 1]` whenever `m_old ≤ m_new`.
2. Non-positive shifted integer exponents `x_i - m ≤ 0` give weights `∈ (0, 1]`.
3. Online merge preserves exact normalized ratio against combined unshifted weighted totals.
4. Guarded normalization returns `0` at `l = 0` and sums to `1` when `∑ w_i > 0`.
5. RMSNorm denominator `meanSq x + eps > 0` for all `x` and `eps > 0` (exact `Q`).
6. LayerNorm centered variance `E[(x - μ)²] ≥ 0` universally (exact `Q`).
7. Full end-to-end IEEE-754 binary32 normal binade + RN-even certification on `(4097.0f, 4097.5f)`
   proving every intermediate FP32 operation produces `fl(E[x²]) - fl(μ)² = -2 < 0` while exact
   `centeredVar = 1/16 > 0` (exact binary32).
-/

namespace KernelProofs.OnlineSoftmaxRMSNorm

open Microscaling

theorem online_softmax_rescale_in_unit_interval (m_old m_new : Int) (h : m_old ≤ m_new) :
    (0 : Q) < rescaleFactor m_old m_new ∧ rescaleFactor m_old m_new ≤ (1 : Q) := by
  sorry

theorem online_softmax_shifted_exp_no_overflow {n : Nat} (x : Fin n → Int) (m : Int)
    (hmax : ∀ i : Fin n, x i ≤ m) :
    ∀ i : Fin n,
      x i - m ≤ 0 ∧ (0 : Q) < Q.pow2 (x i - m) ∧ Q.pow2 (x i - m) ≤ (1 : Q) := by
  sorry

theorem online_softmax_merge_exact_equivalence
    (s1 s2 : OnlineState) (h1 : (0 : Q) < s1.l) (h2 : (0 : Q) < s2.l) :
    let merged := onlineMerge s1 s2
    (0 : Q) < merged.l ∧
    merged.o / merged.l ≈
      (Q.pow2 s1.m * s1.o + Q.pow2 s2.m * s2.o) / (Q.pow2 s1.m * s1.l + Q.pow2 s2.m * s2.l) := by
  sorry

theorem online_softmax_guarded_masked_row_safe {n : Nat}
    (w : Fin n → Q) (o : Q) :
    guardedNormalize o (0 : Q) ≈ (0 : Q) ∧
    ((0 : Q) < Q.sumFin w → Q.sumFin (fun i => guardedNormalize (w i) (Q.sumFin w)) ≈ (1 : Q)) := by
  sorry

theorem rmsnorm_denom_strictly_positive {n : Nat}
    (x : Fin (n + 1) → Q) (eps : Q) (heps : (0 : Q) < eps) :
    (0 : Q) < rmsDenom x eps := by
  sorry

theorem layernorm_centered_variance_nonneg {n : Nat} (x : Fin (n + 1) → Q) :
    (0 : Q) ≤ centeredVar x := by
  sorry

theorem layernorm_uncentered_fp32_negative_witness :
    let x0 : Q := Q.ofNat 4097
    let x1 : Q := Q.mk' 8195 2
    let v : Fin 2 → Q := fun i => if i.val == 0 then x0 else x1
    let mu : Q := meanVec v
    let flX0Sq : Q := Q.ofInt 8392704 * Q.pow2 1
    let flX1Sq : Q := Q.ofInt 8394753 * Q.pow2 1
    let flMuSq : Q := Q.ofInt 8393729 * Q.pow2 1
    let flSumSq : Q := Q.ofInt 8393728 * Q.pow2 2
    let flMeanSq : Q := flSumSq / Q.ofNat 2
    let flNaiveVar : Q := flMeanSq - flMuSq
    -- 1. Inputs, sum, and mean are exact IEEE-754 binary32 normals
    Q.isExactBinary32Normal x0 (-11) 8390656 ∧
    Q.isExactBinary32Normal x1 (-11) 8391680 ∧
    Q.isExactBinary32Normal (x0 + x1) (-10) 8391168 ∧
    Q.isExactBinary32Normal mu (-11) 8391168 ∧
    -- 2. Every rounded FP32 square and sum is certified in its exact normal binade
    Q.isIEEE754Binary32RNEven (x0 * x0) 1 8392704 ∧
    Q.isIEEE754Binary32RNEven (x1 * x1) 1 8394753 ∧
    Q.isIEEE754Binary32RNEven (mu * mu) 1 8393729 ∧
    Q.isIEEE754Binary32RNEven (flX0Sq + flX1Sq) 2 8393728 ∧
    -- 3. Division by 2 and Sterbenz subtraction are exact binary32 normals, yielding -2 < 0
    Q.isExactBinary32Normal flMeanSq 1 8393728 ∧
    Q.isExactBinary32Normal (-flNaiveVar) (-22) 8388608 ∧
    flNaiveVar < (0 : Q) ∧
    -- 4. Exact centered variance is exact binary32 normal 1/16 > 0
    Q.isExactBinary32Normal (centeredVar v) (-27) 8388608 ∧
    (0 : Q) < centeredVar v := by
  sorry

end KernelProofs.OnlineSoftmaxRMSNorm
