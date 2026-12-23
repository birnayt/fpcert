import microscaling.Q

/-!
# OCP MX FP4 E2M1 (`microscaling.E2M1`)

Exact bit-level formalization of 4-bit floating point `E2M1` (1 sign bit, 2 exponent bits,
1 mantissa bit, bias 1, no Inf/NaN, finite values `±{0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}`).
All bit-pattern theorems use pure Lean 4 kernel `decide` (zero `native_decide`, zero `sorry`).
-/

namespace Microscaling
namespace E2M1

/-- Sign bit of an E2M1 4-bit pattern (`true` iff negative). -/
@[inline] def sign (b : BitVec 4) : Bool :=
  b.getMsbD 0

/-- 2-bit biased exponent (`0..3`). -/
@[inline] def expBits (b : BitVec 4) : Nat :=
  (b.toNat >>> 1) &&& 3

/-- 1-bit mantissa (`0..1`). -/
@[inline] def mantBit (b : BitVec 4) : Nat :=
  b.toNat &&& 1

/-- Exact magnitude multiplied by 2 (`∈ {0, 1, 2, 3, 4, 6, 8, 12}`). -/
def magTimes2 (b : BitVec 4) : Nat :=
  let e := expBits b
  let m := mantBit b
  if e == 0 then m else (2 + m) * (2 ^ (e - 1))

/-- Exact rational decoding of `E2M1` (`BitVec 4 → Q`, fixed denominator 2). -/
def decode (b : BitVec 4) : Q :=
  let mag : Int := (magTimes2 b : Int)
  ⟨if sign b then -mag else mag, 2, by decide⟩

/-- Magnitude encoding with IEEE round-to-nearest-ties-to-even and saturation to `6.0` (`0x7#4`). -/
def encodeMagRN (a : Q) : BitVec 4 :=
  if a ≤ Q.mk' 1 4 then 0x0#4          -- 0.0 (even)  vs 0.5 (odd),  tie 0.25 -> 0.0
  else if a < Q.mk' 3 4 then 0x1#4     -- 0.5 (odd)   vs 1.0 (even), tie 0.75 -> 1.0
  else if a ≤ Q.mk' 5 4 then 0x2#4     -- 1.0 (even)  vs 1.5 (odd),  tie 1.25 -> 1.0
  else if a < Q.mk' 7 4 then 0x3#4     -- 1.5 (odd)   vs 2.0 (even), tie 1.75 -> 2.0
  else if a ≤ Q.mk' 5 2 then 0x4#4     -- 2.0 (even)  vs 3.0 (odd),  tie 2.50 -> 2.0
  else if a < Q.mk' 7 2 then 0x5#4     -- 3.0 (odd)   vs 4.0 (even), tie 3.50 -> 4.0
  else if a ≤ Q.ofNat 5 then 0x6#4     -- 4.0 (even)  vs 6.0 (odd),  tie 5.00 -> 4.0
  else 0x7#4                            -- saturates to 6.0

/-- Signed round-to-nearest-even encoding to `E2M1` (saturating to `±6.0`). -/
def encodeRN (q : Q) : BitVec 4 :=
  let magCode := encodeMagRN q.abs
  if q < (0 : Q) then magCode ||| 0x8#4 else magCode

-- =============================================================================
-- Exhaustive 16-Pattern Bit-Level Theorems (Pure Kernel `decide`)
-- =============================================================================

/-- Every 4-bit E2M1 pattern is finite and bounded in magnitude by 6. -/
theorem all_finite_bounded : ∀ b : BitVec 4, (decode b).abs ≤ Q.ofNat 6 := by
  decide

/-- Flipping the sign bit negates the decoded rational value for all 16 bit patterns. -/
theorem sign_symmetry : ∀ b : BitVec 4, decode (b ^^^ 0x8#4) ≈ -(decode b) := by
  decide

/-- Both `+0.0` (`0x0`) and `-0.0` (`0x8`) decode to exact zero. -/
theorem zero_bits : decode 0x0#4 ≈ 0 ∧ decode 0x8#4 ≈ 0 := by
  decide

/-- Subnormal bit patterns `0x1` and `0x9` decode to `+0.5` and `-0.5`. -/
theorem subnormal_values : decode 0x1#4 ≈ Q.mk' 1 2 ∧ decode 0x9#4 ≈ Q.mk' (-1) 2 := by
  decide

/-- Maximum magnitude patterns `0x7` and `0xf` decode to `+6` and `-6`. -/
theorem max_values : decode 0x7#4 ≈ Q.ofNat 6 ∧ decode 0xf#4 ≈ Q.ofInt (-6) := by
  decide

/-- All 7 positive tie midpoints round to the exact even bit pattern (ties-to-even). -/
theorem tie_to_even_midpoints :
    encodeRN (Q.mk' 1 4) = 0x0#4 ∧
    encodeRN (Q.mk' 3 4) = 0x2#4 ∧
    encodeRN (Q.mk' 5 4) = 0x2#4 ∧
    encodeRN (Q.mk' 7 4) = 0x4#4 ∧
    encodeRN (Q.mk' 5 2) = 0x4#4 ∧
    encodeRN (Q.mk' 7 2) = 0x6#4 ∧
    encodeRN (Q.ofNat 5) = 0x6#4 := by
  decide

/-- Exact representable E2M1 values roundtrip without error across all 16 bit patterns. -/
theorem roundtrip_exact : ∀ b : BitVec 4, decode (encodeRN (decode b)) ≈ decode b := by
  decide

-- =============================================================================
-- Universal Rational Quantization Error & Saturation Theorems
-- =============================================================================

private theorem abs_sub_le_of_half_num (k : Int) (a : Q) (bnum : Int) (bden : Nat) (hb : 0 < bden)
    (hlo : (-bnum) * (2 * a.denInt) ≤ (k * a.denInt - a.num * 2) * (bden : Int))
    (hhi : (k * a.denInt - a.num * 2) * (bden : Int) ≤ bnum * (2 * a.denInt)) :
    (Q.mk' k 2 - a).abs ≤ Q.mk' bnum bden hb := by
  rw [Q.abs_le_iff]
  change (-bnum) * ((2 * a.den : Nat) : Int) ≤ (k * a.denInt - a.num * 2) * (bden : Int) ∧
         (k * a.denInt - a.num * 2) * (bden : Int) ≤ bnum * ((2 * a.den : Nat) : Int)
  simp only [Int.natCast_mul, Q.denInt] at hlo hhi ⊢
  exact ⟨hlo, hhi⟩

/-- Helper: nonnegative magnitude quantization error `|decode (encodeMagRN a) - a|` is at most `1`
    for `0 ≤ a ≤ 6`. -/
theorem encodeMagRN_error_bound (a : Q) (h0 : (0 : Q) ≤ a) (h6 : a ≤ Q.ofNat 6) :
    (decode (encodeMagRN a) - a).abs ≤ (1 : Q) := by
  unfold encodeMagRN
  have hda : (0 : Int) < a.denInt := Q.denInt_pos a
  rw [Q.zero_le_iff] at h0
  change a.num * 1 ≤ 6 * a.denInt at h6
  split
  · rename_i h1; change a.num * 4 ≤ 1 * a.denInt at h1
    exact abs_sub_le_of_half_num 0 a 1 1 Nat.zero_lt_one (by omega) (by omega)
  · split
    · rename_i h1 h2; change ¬(a.num * 4 ≤ 1 * a.denInt) at h1; change a.num * 4 < 3 * a.denInt at h2
      exact abs_sub_le_of_half_num 1 a 1 1 Nat.zero_lt_one (by omega) (by omega)
    · split
      · rename_i h1 h2 h3; change ¬(a.num * 4 < 3 * a.denInt) at h2; change a.num * 4 ≤ 5 * a.denInt at h3
        exact abs_sub_le_of_half_num 2 a 1 1 Nat.zero_lt_one (by omega) (by omega)
      · split
        · rename_i h1 h2 h3 h4; change ¬(a.num * 4 ≤ 5 * a.denInt) at h3; change a.num * 4 < 7 * a.denInt at h4
          exact abs_sub_le_of_half_num 3 a 1 1 Nat.zero_lt_one (by omega) (by omega)
        · split
          · rename_i h1 h2 h3 h4 h5; change ¬(a.num * 4 < 7 * a.denInt) at h4; change a.num * 2 ≤ 5 * a.denInt at h5
            exact abs_sub_le_of_half_num 4 a 1 1 Nat.zero_lt_one (by omega) (by omega)
          · split
            · rename_i h1 h2 h3 h4 h5 h6'; change ¬(a.num * 2 ≤ 5 * a.denInt) at h5; change a.num * 2 < 7 * a.denInt at h6'
              exact abs_sub_le_of_half_num 6 a 1 1 Nat.zero_lt_one (by omega) (by omega)
            · split
              · rename_i h1 h2 h3 h4 h5 h6' h7; change ¬(a.num * 2 < 7 * a.denInt) at h6'; change a.num * 1 ≤ 5 * a.denInt at h7
                exact abs_sub_le_of_half_num 8 a 1 1 Nat.zero_lt_one (by omega) (by omega)
              · rename_i h1 h2 h3 h4 h5 h6' h7; change ¬(a.num * 1 ≤ 5 * a.denInt) at h7
                exact abs_sub_le_of_half_num 12 a 1 1 Nat.zero_lt_one (by omega) (by omega)

/-- Tight binade error bound: for `0 ≤ a ≤ 2`, E2M1 rounding error is at most `1/4`. -/
theorem encodeMagRN_error_bound_binade2 (a : Q) (h0 : (0 : Q) ≤ a) (h2 : a ≤ Q.ofNat 2) :
    (decode (encodeMagRN a) - a).abs ≤ Q.mk' 1 4 := by
  unfold encodeMagRN
  have hda : (0 : Int) < a.denInt := Q.denInt_pos a
  rw [Q.zero_le_iff] at h0
  change a.num * 1 ≤ 2 * a.denInt at h2
  split
  · rename_i h1; change a.num * 4 ≤ 1 * a.denInt at h1
    exact abs_sub_le_of_half_num 0 a 1 4 (by decide) (by omega) (by omega)
  · split
    · rename_i h1 h2'; change ¬(a.num * 4 ≤ 1 * a.denInt) at h1; change a.num * 4 < 3 * a.denInt at h2'
      exact abs_sub_le_of_half_num 1 a 1 4 (by decide) (by omega) (by omega)
    · split
      · rename_i h1 h2' h3; change ¬(a.num * 4 < 3 * a.denInt) at h2'; change a.num * 4 ≤ 5 * a.denInt at h3
        exact abs_sub_le_of_half_num 2 a 1 4 (by decide) (by omega) (by omega)
      · split
        · rename_i h1 h2' h3 h4; change ¬(a.num * 4 ≤ 5 * a.denInt) at h3; change a.num * 4 < 7 * a.denInt at h4
          exact abs_sub_le_of_half_num 3 a 1 4 (by decide) (by omega) (by omega)
        · split
          · rename_i h1 h2' h3 h4 h5; change ¬(a.num * 4 < 7 * a.denInt) at h4
            exact abs_sub_le_of_half_num 4 a 1 4 (by decide) (by omega) (by omega)
          · rename_i h1 h2' h3 h4 h5; change ¬(a.num * 2 ≤ 5 * a.denInt) at h5; omega

private theorem decode_or_sign_neg (b : BitVec 4) (h : sign b = false) :
    decode (b ||| 0x8#4) ≈ -(decode b) := by
  revert b h
  decide

private theorem encodeMagRN_nonneg_sign (a : Q) : sign (encodeMagRN a) = false := by
  unfold encodeMagRN
  repeat (split; rfl)
  rfl

private theorem neg_sub_neg_eqv (x y : Q) : (-x) - (-y) ≈ -(x - y) := by
  change ((-x.num) * y.denInt - (-y.num) * x.denInt) * ((x.den * y.den : Nat) : Int) =
         (-(x.num * y.denInt - y.num * x.denInt)) * ((x.den * y.den : Nat) : Int)
  have h : (-x.num) * y.denInt - (-y.num) * x.denInt = -(x.num * y.denInt - y.num * x.denInt) := by
    rw [Int.neg_mul, Int.neg_mul]
    omega
  rw [h]

/-- Universal E2M1 quantization error bound for any rational `q` within `[-6, 6]`:
    `|decode (encodeRN q) - q| ≤ 1`. -/
theorem quant_error_bound (q : Q) (hq : q.abs ≤ Q.ofNat 6) :
    (decode (encodeRN q) - q).abs ≤ (1 : Q) := by
  unfold encodeRN
  dsimp only
  have hmag := encodeMagRN_error_bound q.abs (Q.abs_nonneg q) hq
  by_cases hneg : q < (0 : Q)
  · simp only [hneg, ↓reduceIte]
    have hs : sign (encodeMagRN q.abs) = false := encodeMagRN_nonneg_sign q.abs
    have hd : decode (encodeMagRN q.abs ||| 0x8#4) ≈ -(decode (encodeMagRN q.abs)) :=
      decode_or_sign_neg _ hs
    have hqn : q ≈ -q.abs := by
      change q.num * 1 < 0 * q.denInt at hneg
      have hlt : q.num < 0 := by omega
      change q.num * q.denInt = (-(q.num.natAbs : Int)) * q.denInt
      have hna : (q.num.natAbs : Int) = -q.num := Int.ofNat_natAbs_of_nonpos (Int.le_of_lt hlt)
      rw [hna, Int.neg_neg]
    have hdiff : decode (encodeMagRN q.abs ||| 0x8#4) - q ≈ -(decode (encodeMagRN q.abs) - q.abs) :=
      Q.eqv_trans (Q.sub_congr hd hqn) (neg_sub_neg_eqv _ _)
    have habs : (decode (encodeMagRN q.abs ||| 0x8#4) - q).abs ≈ (decode (encodeMagRN q.abs) - q.abs).abs := by
      have h := Q.abs_congr hdiff
      rw [Q.abs_neg] at h
      exact h
    exact Q.le_of_eqv_of_le habs hmag
  · simp only [hneg, ↓reduceIte]
    have hqp : q ≈ q.abs := by
      change ¬(q.num * 1 < 0 * q.denInt) at hneg
      have hge : 0 ≤ q.num := by omega
      change q.num * q.denInt = (q.num.natAbs : Int) * q.denInt
      rw [Int.natAbs_of_nonneg hge]
    have hdiff : decode (encodeMagRN q.abs) - q ≈ decode (encodeMagRN q.abs) - q.abs :=
      Q.sub_congr (Q.eqv_refl _) hqp
    exact Q.le_of_eqv_of_le (Q.abs_congr hdiff) hmag

/-- Saturation above `+6`: any `q ≥ 6` encodes to `0x7#4` (`+6.0`). -/
theorem saturate_above_six (q : Q) (h : Q.ofNat 6 ≤ q) : encodeRN q = 0x7#4 := by
  have hda : (0 : Int) < q.denInt := Q.denInt_pos q
  change 6 * q.denInt ≤ q.num * 1 at h
  have hnotneg : ¬(q < (0 : Q)) := by
    change ¬(q.num * 1 < 0 * q.denInt)
    omega
  have hqabs : q.abs.num = q.num := by
    change (q.num.natAbs : Int) = q.num
    exact Int.natAbs_of_nonneg (by omega)
  unfold encodeRN
  dsimp only
  simp only [hnotneg, ↓reduceIte]
  unfold encodeMagRN
  have h1 : ¬(q.abs ≤ Q.mk' 1 4) := by change ¬(q.abs.num * 4 ≤ 1 * q.denInt); rw [hqabs]; omega
  have h2 : ¬(q.abs < Q.mk' 3 4) := by change ¬(q.abs.num * 4 < 3 * q.denInt); rw [hqabs]; omega
  have h3 : ¬(q.abs ≤ Q.mk' 5 4) := by change ¬(q.abs.num * 4 ≤ 5 * q.denInt); rw [hqabs]; omega
  have h4 : ¬(q.abs < Q.mk' 7 4) := by change ¬(q.abs.num * 4 < 7 * q.denInt); rw [hqabs]; omega
  have h5 : ¬(q.abs ≤ Q.mk' 5 2) := by change ¬(q.abs.num * 2 ≤ 5 * q.denInt); rw [hqabs]; omega
  have h6 : ¬(q.abs < Q.mk' 7 2) := by change ¬(q.abs.num * 2 < 7 * q.denInt); rw [hqabs]; omega
  have h7 : ¬(q.abs ≤ Q.ofNat 5) := by change ¬(q.abs.num * 1 ≤ 5 * q.denInt); rw [hqabs]; omega
  simp only [h1, h2, h3, h4, h5, h6, h7, ↓reduceIte]

/-- Saturation below `-6`: any `q ≤ -6` encodes to `0xf#4` (`-6.0`). -/
theorem saturate_below_neg_six (q : Q) (h : q ≤ Q.ofInt (-6)) : encodeRN q = 0xf#4 := by
  have hda : (0 : Int) < q.denInt := Q.denInt_pos q
  change q.num * 1 ≤ (-6) * q.denInt at h
  have hneg : q < (0 : Q) := by
    change q.num * 1 < 0 * q.denInt
    omega
  have hqabs : q.abs.num = -q.num := by
    change (q.num.natAbs : Int) = -q.num
    exact Int.ofNat_natAbs_of_nonpos (by omega)
  unfold encodeRN
  dsimp only
  simp only [hneg, ↓reduceIte]
  unfold encodeMagRN
  have h1 : ¬(q.abs ≤ Q.mk' 1 4) := by change ¬(q.abs.num * 4 ≤ 1 * q.denInt); rw [hqabs]; omega
  have h2 : ¬(q.abs < Q.mk' 3 4) := by change ¬(q.abs.num * 4 < 3 * q.denInt); rw [hqabs]; omega
  have h3 : ¬(q.abs ≤ Q.mk' 5 4) := by change ¬(q.abs.num * 4 ≤ 5 * q.denInt); rw [hqabs]; omega
  have h4 : ¬(q.abs < Q.mk' 7 4) := by change ¬(q.abs.num * 4 < 7 * q.denInt); rw [hqabs]; omega
  have h5 : ¬(q.abs ≤ Q.mk' 5 2) := by change ¬(q.abs.num * 2 ≤ 5 * q.denInt); rw [hqabs]; omega
  have h6 : ¬(q.abs < Q.mk' 7 2) := by change ¬(q.abs.num * 2 < 7 * q.denInt); rw [hqabs]; omega
  have h7 : ¬(q.abs ≤ Q.ofNat 5) := by change ¬(q.abs.num * 1 ≤ 5 * q.denInt); rw [hqabs]; omega
  simp only [h1, h2, h3, h4, h5, h6, h7, ↓reduceIte]
  decide

end E2M1
end Microscaling
