import microscaling
import kernel_proofs.online_softmax_and_rmsnorm_fp_safe.Defs

/-!
# Verified Solution — `online_softmax_and_rmsnorm_fp_safe`

Zero `sorry`, zero `native_decide`, zero `Lean.ofReduceBool`.
-/

namespace KernelProofs.OnlineSoftmaxRMSNorm

open Microscaling

-- DAG Node 1: Exact integer power-of-two multiplication law `pow2 (a + b) ≈ pow2 a * pow2 b`
private theorem pow2_nat_eq (k : Nat) : Q.pow2 (k : Int) = ⟨((2 ^ k : Nat) : Int), 1, Nat.zero_lt_one⟩ := by
  unfold Q.pow2
  have hge : (k : Int) ≥ 0 := by omega
  simp only [hge, ↓reduceIte, Int.toNat_natCast]

private theorem pow2_neg_nat_eq (k : Nat) (hk : 0 < k) :
    Q.pow2 (-(k : Int)) = ⟨1, 2 ^ k, Nat.pow_pos (by decide)⟩ := by
  unfold Q.pow2
  have hnotge : ¬(-(k : Int) ≥ 0) := by omega
  simp only [hnotge, ↓reduceIte, Int.neg_neg, Int.toNat_natCast]

private theorem nat_pow_split (a b : Nat) (h : b ≤ a) :
    2 ^ a = 2 ^ (a - b) * 2 ^ b := by
  have hadd : (a - b) + b = a := Nat.sub_add_cancel h
  rw [← Nat.pow_add, hadd]

theorem dag_pow2_add (a b : Int) : Q.pow2 (a + b) ≈ Q.pow2 a * Q.pow2 b := by
  by_cases ha : a ≥ 0
  · obtain ⟨na, rfl⟩ : ∃ na : Nat, a = na := ⟨a.toNat, by omega⟩
    by_cases hb : b ≥ 0
    · obtain ⟨nb, rfl⟩ : ∃ nb : Nat, b = nb := ⟨b.toNat, by omega⟩
      have hab : (na : Int) + (nb : Int) = ((na + nb : Nat) : Int) := by omega
      rw [hab, pow2_nat_eq, pow2_nat_eq, pow2_nat_eq]
      change ((2 ^ (na + nb) : Nat) : Int) * 1 = (((2 ^ na : Nat) : Int) * ((2 ^ nb : Nat) : Int)) * 1
      rw [Nat.pow_add, Int.natCast_mul]
    · obtain ⟨nb, rfl, hnb⟩ : ∃ nb : Nat, b = -(nb : Int) ∧ 0 < nb := ⟨(-b).toNat, by omega, by omega⟩
      by_cases hle : nb ≤ na
      · have hab : (na : Int) + -(nb : Int) = ((na - nb : Nat) : Int) := by omega
        rw [hab, pow2_nat_eq, pow2_nat_eq, pow2_neg_nat_eq nb hnb]
        change ((2 ^ (na - nb) : Nat) : Int) * ((1 * 2 ^ nb : Nat) : Int) =
               (((2 ^ na : Nat) : Int) * 1) * 1
        simp only [Nat.one_mul, Int.mul_one, ← Int.natCast_mul]
        rw [← nat_pow_split na nb hle]
      · have hab : (na : Int) + -(nb : Int) = -((nb - na : Nat) : Int) := by omega
        have hpos : 0 < nb - na := by omega
        rw [hab, pow2_neg_nat_eq (nb - na) hpos, pow2_nat_eq, pow2_neg_nat_eq nb hnb]
        change 1 * ((1 * 2 ^ nb : Nat) : Int) = (((2 ^ na : Nat) : Int) * 1) * ((2 ^ (nb - na) : Nat) : Int)
        simp only [Nat.one_mul, Int.one_mul, Int.mul_one, ← Int.natCast_mul]
        rw [Nat.mul_comm, ← nat_pow_split nb na (by omega)]
  · obtain ⟨na, rfl, hna⟩ : ∃ na : Nat, a = -(na : Int) ∧ 0 < na := ⟨(-a).toNat, by omega, by omega⟩
    by_cases hb : b ≥ 0
    · obtain ⟨nb, rfl⟩ : ∃ nb : Nat, b = nb := ⟨b.toNat, by omega⟩
      by_cases hle : na ≤ nb
      · have hab : -(na : Int) + (nb : Int) = ((nb - na : Nat) : Int) := by omega
        rw [hab, pow2_nat_eq, pow2_neg_nat_eq na hna, pow2_nat_eq]
        change ((2 ^ (nb - na) : Nat) : Int) * ((2 ^ na * 1 : Nat) : Int) =
               (1 * ((2 ^ nb : Nat) : Int)) * 1
        simp only [Nat.mul_one, Int.one_mul, Int.mul_one, ← Int.natCast_mul]
        rw [← nat_pow_split nb na hle]
      · have hab : -(na : Int) + (nb : Int) = -((na - nb : Nat) : Int) := by omega
        have hpos : 0 < na - nb := by omega
        rw [hab, pow2_neg_nat_eq (na - nb) hpos, pow2_neg_nat_eq na hna, pow2_nat_eq]
        change 1 * ((2 ^ na * 1 : Nat) : Int) = (1 * ((2 ^ nb : Nat) : Int)) * ((2 ^ (na - nb) : Nat) : Int)
        simp only [Nat.mul_one, Int.one_mul, ← Int.natCast_mul]
        rw [Nat.mul_comm, ← nat_pow_split na nb (by omega)]
    · obtain ⟨nb, rfl, hnb⟩ : ∃ nb : Nat, b = -(nb : Int) ∧ 0 < nb := ⟨(-b).toNat, by omega, by omega⟩
      have hab : -(na : Int) + -(nb : Int) = -((na + nb : Nat) : Int) := by omega
      have hpos : 0 < na + nb := by omega
      rw [hab, pow2_neg_nat_eq (na + nb) hpos, pow2_neg_nat_eq na hna, pow2_neg_nat_eq nb hnb]
      change 1 * ((2 ^ na * 2 ^ nb : Nat) : Int) = (1 * 1) * ((2 ^ (na + nb) : Nat) : Int)
      rw [Nat.pow_add]
      simp

-- DAG Node 2: Scaling both numerator and denominator by any positive constant `c > 0` preserves quotient
theorem dag_div_scale_invariant (num denom c : Q) (hd : (0 : Q) < denom) (hc : (0 : Q) < c) :
    (c * num) / (c * denom) ≈ num / denom := by
  have hcd : (0 : Q) < c * denom := Q.mul_pos hc hd
  have hne_d : ¬(denom ≈ (0 : Q)) := by
    rw [Q.eqv_zero_iff]; rw [Q.zero_lt_iff] at hd; exact Int.ne_of_gt hd
  have hne_cd : ¬(c * denom ≈ (0 : Q)) := by
    rw [Q.eqv_zero_iff]; rw [Q.zero_lt_iff] at hcd; exact Int.ne_of_gt hcd
  have hne_c : ¬(c ≈ (0 : Q)) := by
    rw [Q.eqv_zero_iff]; rw [Q.zero_lt_iff] at hc; exact Int.ne_of_gt hc
  have hinv_mul : Q.inv (c * denom) ≈ Q.inv c * Q.inv denom := by
    have hmul : (c * denom) * (Q.inv c * Q.inv denom) ≈ (1 : Q) := by
      have s1 : (c * denom) * (Q.inv c * Q.inv denom) ≈ (c * Q.inv c) * (denom * Q.inv denom) := by
        change ((c.num * denom.num) * ((Q.inv c).num * (Q.inv denom).num)) *
                 (((c.den * (Q.inv c).den) * (denom.den * (Q.inv denom).den) : Nat) : Int) =
               ((c.num * (Q.inv c).num) * (denom.num * (Q.inv denom).num)) *
                 (((c.den * denom.den) * ((Q.inv c).den * (Q.inv denom).den) : Nat) : Int)
        simp [Int.natCast_mul, Int.mul_assoc, Int.mul_left_comm]
      exact Q.eqv_trans s1 (Q.eqv_trans (Q.mul_congr (Q.mul_inv_cancel hne_c) (Q.mul_inv_cancel hne_d)) (Q.mul_one 1))
    have hleft : Q.inv (c * denom) ≈ Q.inv (c * denom) * ((c * denom) * (Q.inv c * Q.inv denom)) :=
      Q.eqv_symm (Q.eqv_trans (Q.mul_congr (Q.eqv_refl _) hmul) (Q.mul_one _))
    have hmid : Q.inv (c * denom) * ((c * denom) * (Q.inv c * Q.inv denom)) ≈
                (Q.inv (c * denom) * (c * denom)) * (Q.inv c * Q.inv denom) :=
      Q.eqv_symm (Q.mul_assoc _ _ _)
    have hcancel : Q.inv (c * denom) * (c * denom) ≈ (1 : Q) :=
      Q.eqv_trans (Q.mul_comm _ _) (Q.mul_inv_cancel hne_cd)
    exact Q.eqv_trans hleft (Q.eqv_trans hmid (Q.eqv_trans (Q.mul_congr hcancel (Q.eqv_refl _)) (Q.one_mul _)))
  change (c * num) * Q.inv (c * denom) ≈ num * Q.inv denom
  have h1 : (c * num) * Q.inv (c * denom) ≈ (c * num) * (Q.inv c * Q.inv denom) :=
    Q.mul_congr (Q.eqv_refl _) hinv_mul
  have h2 : (c * num) * (Q.inv c * Q.inv denom) ≈ (c * Q.inv c) * (num * Q.inv denom) := by
    change ((c.num * num.num) * ((Q.inv c).num * (Q.inv denom).num)) *
             (((c.den * (Q.inv c).den) * (num.den * (Q.inv denom).den) : Nat) : Int) =
           ((c.num * (Q.inv c).num) * (num.num * (Q.inv denom).num)) *
             (((c.den * num.den) * ((Q.inv c).den * (Q.inv denom).den) : Nat) : Int)
    simp [Int.natCast_mul, Int.mul_assoc, Int.mul_left_comm]
  exact Q.eqv_trans h1 (Q.eqv_trans h2 (Q.eqv_trans (Q.mul_congr (Q.mul_inv_cancel hne_c) (Q.eqv_refl _)) (Q.one_mul _)))

-- DAG Node 3: `meanSq x ≥ 0` for any non-empty vector
theorem dag_meanSq_nonneg {n : Nat} (x : Fin (n + 1) → Q) :
    (0 : Q) ≤ meanSq x := by
  unfold meanSq
  have hsum : (0 : Q) ≤ Q.sumFin (fun i => x i * x i) :=
    Q.sumFin_nonneg _ (fun i => Q.sq_nonneg (x i))
  have hpos : (0 : Q) < Q.ofNat (n + 1) := by
    rw [Q.zero_lt_iff]
    change (0 : Int) < ((n + 1 : Nat) : Int)
    omega
  exact Q.mul_nonneg hsum (Q.le_of_lt (Q.inv_pos hpos))

-- DAG Node 4: `centeredVar x ≥ 0` for any non-empty vector
theorem dag_centeredVar_nonneg {n : Nat} (x : Fin (n + 1) → Q) :
    (0 : Q) ≤ centeredVar x := by
  unfold centeredVar
  dsimp only
  have hsum : (0 : Q) ≤ Q.sumFin (fun i => (x i - meanVec x) * (x i - meanVec x)) :=
    Q.sumFin_nonneg _ (fun i => Q.sq_nonneg (x i - meanVec x))
  have hpos : (0 : Q) < Q.ofNat (n + 1) := by
    rw [Q.zero_lt_iff]
    change (0 : Int) < ((n + 1 : Nat) : Int)
    omega
  exact Q.mul_nonneg hsum (Q.le_of_lt (Q.inv_pos hpos))

-- DAG Node 5: End-to-end certified IEEE-754 binary32 RN-even counterexample `(4097.0f, 4097.5f)`
theorem dag_fp32_uncentered_negative_witness :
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
    Q.isExactBinary32Normal x0 (-11) 8390656 ∧
    Q.isExactBinary32Normal x1 (-11) 8391680 ∧
    Q.isExactBinary32Normal (x0 + x1) (-10) 8391168 ∧
    Q.isExactBinary32Normal mu (-11) 8391168 ∧
    Q.isIEEE754Binary32RNEven (x0 * x0) 1 8392704 ∧
    Q.isIEEE754Binary32RNEven (x1 * x1) 1 8394753 ∧
    Q.isIEEE754Binary32RNEven (mu * mu) 1 8393729 ∧
    Q.isIEEE754Binary32RNEven (flX0Sq + flX1Sq) 2 8393728 ∧
    Q.isExactBinary32Normal flMeanSq 1 8393728 ∧
    Q.isExactBinary32Normal (-flNaiveVar) (-22) 8388608 ∧
    flNaiveVar < (0 : Q) ∧
    Q.isExactBinary32Normal (centeredVar v) (-27) 8388608 ∧
    (0 : Q) < centeredVar v := by
  dsimp only [Q.isExactBinary32Normal, Q.isIEEE754Binary32RNEven]
  repeat (first | exact ⟨by decide, by decide⟩ | (constructor; decide))

-- =============================================================================
-- Challenge Theorems (exact signatures matching Challenge.lean)
-- =============================================================================

theorem online_softmax_rescale_in_unit_interval (m_old m_new : Int) (h : m_old ≤ m_new) :
    (0 : Q) < rescaleFactor m_old m_new ∧ rescaleFactor m_old m_new ≤ (1 : Q) := by
  unfold rescaleFactor
  constructor
  · exact Q.pow2_pos (m_old - m_new)
  · have hle : m_old - m_new ≤ 0 := by omega
    have h1 : Q.pow2 (m_old - m_new) ≤ Q.pow2 0 := Q.pow2_le_pow2_of_le hle
    have h0 : Q.pow2 0 ≈ (1 : Q) := by decide
    exact Q.le_of_le_of_eqv h1 h0

theorem online_softmax_shifted_exp_no_overflow {n : Nat} (x : Fin n → Int) (m : Int)
    (hmax : ∀ i : Fin n, x i ≤ m) :
    ∀ i : Fin n,
      x i - m ≤ 0 ∧ (0 : Q) < Q.pow2 (x i - m) ∧ Q.pow2 (x i - m) ≤ (1 : Q) := by
  intro i
  have hle : x i ≤ m := hmax i
  have hsub : x i - m ≤ 0 := by omega
  have hr := online_softmax_rescale_in_unit_interval (x i) m hle
  exact ⟨hsub, hr.1, hr.2⟩

theorem online_softmax_merge_exact_equivalence
    (s1 s2 : OnlineState) (h1 : (0 : Q) < s1.l) (h2 : (0 : Q) < s2.l) :
    let merged := onlineMerge s1 s2
    (0 : Q) < merged.l ∧
    merged.o / merged.l ≈
      (Q.pow2 s1.m * s1.o + Q.pow2 s2.m * s2.o) / (Q.pow2 s1.m * s1.l + Q.pow2 s2.m * s2.l) := by
  dsimp only [onlineMerge, rescaleFactor]
  let mNew := max s1.m s2.m
  have ha1 : (0 : Q) < Q.pow2 (s1.m - mNew) := Q.pow2_pos _
  have ha2 : (0 : Q) < Q.pow2 (s2.m - mNew) := Q.pow2_pos _
  have hl1 : (0 : Q) < Q.pow2 (s1.m - mNew) * s1.l := Q.mul_pos ha1 h1
  have hl2 : (0 : Q) < Q.pow2 (s2.m - mNew) * s2.l := Q.mul_pos ha2 h2
  have hlpos : (0 : Q) < Q.pow2 (s1.m - mNew) * s1.l + Q.pow2 (s2.m - mNew) * s2.l :=
    Q.add_pos_of_nonneg_of_pos (Q.le_of_lt hl1) hl2
  refine ⟨hlpos, ?_⟩
  have hc : (0 : Q) < Q.pow2 mNew := Q.pow2_pos mNew
  have hinv := dag_div_scale_invariant
    (Q.pow2 (s1.m - mNew) * s1.o + Q.pow2 (s2.m - mNew) * s2.o)
    (Q.pow2 (s1.m - mNew) * s1.l + Q.pow2 (s2.m - mNew) * s2.l)
    (Q.pow2 mNew) hlpos hc
  have hm1 : Q.pow2 mNew * Q.pow2 (s1.m - mNew) ≈ Q.pow2 s1.m := by
    have hsum : mNew + (s1.m - mNew) = s1.m := by omega
    have h := Q.eqv_symm (dag_pow2_add mNew (s1.m - mNew))
    rw [hsum] at h
    exact h
  have hm2 : Q.pow2 mNew * Q.pow2 (s2.m - mNew) ≈ Q.pow2 s2.m := by
    have hsum : mNew + (s2.m - mNew) = s2.m := by omega
    have h := Q.eqv_symm (dag_pow2_add mNew (s2.m - mNew))
    rw [hsum] at h
    exact h
  have hnum : Q.pow2 mNew * (Q.pow2 (s1.m - mNew) * s1.o + Q.pow2 (s2.m - mNew) * s2.o) ≈
              Q.pow2 s1.m * s1.o + Q.pow2 s2.m * s2.o := by
    have d1 := Q.mul_add_left (Q.pow2 mNew) (Q.pow2 (s1.m - mNew) * s1.o) (Q.pow2 (s2.m - mNew) * s2.o)
    have t1 := Q.eqv_trans (Q.eqv_symm (Q.mul_assoc _ _ _)) (Q.mul_congr hm1 (Q.eqv_refl s1.o))
    have t2 := Q.eqv_trans (Q.eqv_symm (Q.mul_assoc _ _ _)) (Q.mul_congr hm2 (Q.eqv_refl s2.o))
    exact Q.eqv_trans d1 (Q.add_congr t1 t2)
  have hden : Q.pow2 mNew * (Q.pow2 (s1.m - mNew) * s1.l + Q.pow2 (s2.m - mNew) * s2.l) ≈
              Q.pow2 s1.m * s1.l + Q.pow2 s2.m * s2.l := by
    have d1 := Q.mul_add_left (Q.pow2 mNew) (Q.pow2 (s1.m - mNew) * s1.l) (Q.pow2 (s2.m - mNew) * s2.l)
    have t1 := Q.eqv_trans (Q.eqv_symm (Q.mul_assoc _ _ _)) (Q.mul_congr hm1 (Q.eqv_refl s1.l))
    have t2 := Q.eqv_trans (Q.eqv_symm (Q.mul_assoc _ _ _)) (Q.mul_congr hm2 (Q.eqv_refl s2.l))
    exact Q.eqv_trans d1 (Q.add_congr t1 t2)
  have hden_pos : (0 : Q) < Q.pow2 s1.m * s1.l + Q.pow2 s2.m * s2.l :=
    Q.add_pos_of_nonneg_of_pos (Q.le_of_lt (Q.mul_pos (Q.pow2_pos _) h1)) (Q.mul_pos (Q.pow2_pos _) h2)
  have hinv_congr : Q.inv (Q.pow2 mNew * (Q.pow2 (s1.m - mNew) * s1.l + Q.pow2 (s2.m - mNew) * s2.l)) ≈
                    Q.inv (Q.pow2 s1.m * s1.l + Q.pow2 s2.m * s2.l) := by
    have hpos_l : (0 : Q) < Q.pow2 mNew * (Q.pow2 (s1.m - mNew) * s1.l + Q.pow2 (s2.m - mNew) * s2.l) :=
      Q.mul_pos hc hlpos
    have hle1 : Q.inv (Q.pow2 s1.m * s1.l + Q.pow2 s2.m * s2.l) ≤
                Q.inv (Q.pow2 mNew * (Q.pow2 (s1.m - mNew) * s1.l + Q.pow2 (s2.m - mNew) * s2.l)) :=
      Q.inv_le_inv_of_le hpos_l (Q.le_of_eqv hden)
    have hle2 : Q.inv (Q.pow2 mNew * (Q.pow2 (s1.m - mNew) * s1.l + Q.pow2 (s2.m - mNew) * s2.l)) ≤
                Q.inv (Q.pow2 s1.m * s1.l + Q.pow2 s2.m * s2.l) :=
      Q.inv_le_inv_of_le hden_pos (Q.le_of_eqv (Q.eqv_symm hden))
    exact Q.eqv_of_le_of_le hle2 hle1
  have hquot : (Q.pow2 mNew * (Q.pow2 (s1.m - mNew) * s1.o + Q.pow2 (s2.m - mNew) * s2.o)) /
               (Q.pow2 mNew * (Q.pow2 (s1.m - mNew) * s1.l + Q.pow2 (s2.m - mNew) * s2.l)) ≈
               (Q.pow2 s1.m * s1.o + Q.pow2 s2.m * s2.o) / (Q.pow2 s1.m * s1.l + Q.pow2 s2.m * s2.l) :=
    Q.mul_congr hnum hinv_congr
  exact Q.eqv_trans (Q.eqv_symm hinv) hquot

theorem online_softmax_guarded_masked_row_safe {n : Nat}
    (w : Fin n → Q) (o : Q) :
    guardedNormalize o (0 : Q) ≈ (0 : Q) ∧
    ((0 : Q) < Q.sumFin w → Q.sumFin (fun i => guardedNormalize (w i) (Q.sumFin w)) ≈ (1 : Q)) := by
  constructor
  · unfold guardedNormalize
    have h : ¬((0 : Q) < (0 : Q)) := by decide
    simp only [h, ↓reduceIte]
    exact Q.eqv_refl 0
  · intro hpos
    unfold guardedNormalize
    simp only [hpos, ↓reduceIte]
    exact Q.sumFin_div_self w hpos

theorem rmsnorm_denom_strictly_positive {n : Nat}
    (x : Fin (n + 1) → Q) (eps : Q) (heps : (0 : Q) < eps) :
    (0 : Q) < rmsDenom x eps := by
  unfold rmsDenom
  exact Q.add_pos_of_nonneg_of_pos (dag_meanSq_nonneg x) heps

theorem layernorm_centered_variance_nonneg {n : Nat} (x : Fin (n + 1) → Q) :
    (0 : Q) ≤ centeredVar x :=
  dag_centeredVar_nonneg x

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
    Q.isExactBinary32Normal x0 (-11) 8390656 ∧
    Q.isExactBinary32Normal x1 (-11) 8391680 ∧
    Q.isExactBinary32Normal (x0 + x1) (-10) 8391168 ∧
    Q.isExactBinary32Normal mu (-11) 8391168 ∧
    Q.isIEEE754Binary32RNEven (x0 * x0) 1 8392704 ∧
    Q.isIEEE754Binary32RNEven (x1 * x1) 1 8394753 ∧
    Q.isIEEE754Binary32RNEven (mu * mu) 1 8393729 ∧
    Q.isIEEE754Binary32RNEven (flX0Sq + flX1Sq) 2 8393728 ∧
    Q.isExactBinary32Normal flMeanSq 1 8393728 ∧
    Q.isExactBinary32Normal (-flNaiveVar) (-22) 8388608 ∧
    flNaiveVar < (0 : Q) ∧
    Q.isExactBinary32Normal (centeredVar v) (-27) 8388608 ∧
    (0 : Q) < centeredVar v :=
  dag_fp32_uncentered_negative_witness

end KernelProofs.OnlineSoftmaxRMSNorm
