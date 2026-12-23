import microscaling.Q

/-!
# FP8 Formats: NVIDIA `E4M3FN` vs AMD `E4M3FNUZ` (`microscaling.FP8`)

Exact bit-level formalization over all 256 `BitVec 8` patterns:
- **`E4M3FN`** (OCP / NVIDIA H100/B200): 1 sign, 4 exp (bias 7), 3 mantissa;
  NaN iff `0x7f` or `0xff`; no Inf; `-0.0` at `0x80`; max finite `±448` (`0x7e`/`0xfe`).
- **`E4M3FNUZ`** (AMD MI300X / ROCm): 1 sign, 4 exp (bias 8), 3 mantissa;
  NaN iff `0x80`; no Inf; no `-0.0`; max finite `±240` (`0x7f`/`0xff`).

All 256-pattern exhaustive theorems use pure Lean 4 kernel `decide` (zero `native_decide`).
-/

namespace Microscaling

-- =============================================================================
-- NVIDIA / OCP FP8 E4M3FN
-- =============================================================================

namespace E4M3FN

@[inline] def sign (b : BitVec 8) : Bool := b.getMsbD 0
@[inline] def expBits (b : BitVec 8) : Nat := (b.toNat >>> 3) &&& 15
@[inline] def mantBits (b : BitVec 8) : Nat := b.toNat &&& 7

/-- `E4M3FN` has NaN exclusively at `0x7f` and `0xff` (no Inf). -/
@[inline] def isNaN (b : BitVec 8) : Bool :=
  (b &&& 0x7f#8) == 0x7f#8

/-- Negative zero bit pattern (`0x80`). -/
@[inline] def isNegZero (b : BitVec 8) : Bool :=
  b == 0x80#8

/-- Exact magnitude scaled by `512 = 2^9`. -/
def magTimes512 (b : BitVec 8) : Nat :=
  let e := expBits b
  let m := mantBits b
  if e == 0 then m else (8 + m) * (2 ^ (e - 1))

/-- Exact rational decoding for finite `E4M3FN` patterns (fixed denominator 512). -/
def decode (b : BitVec 8) : Q :=
  let mag : Int := (magTimes512 b : Int)
  ⟨if sign b then -mag else mag, 512, by decide⟩

/-- Total option decoding (`none` iff `isNaN b`). -/
def decodeOpt (b : BitVec 8) : Option Q :=
  if isNaN b then none else some (decode b)

theorem nan_iff : ∀ b : BitVec 8, isNaN b = true ↔ (b = 0x7f#8 ∨ b = 0xff#8) := by
  decide

theorem max_finite_448 :
    ∀ b : BitVec 8, isNaN b = false → (decode b).abs ≤ Q.ofNat 448 := by
  decide

theorem max_patterns :
    decode 0x7e#8 ≈ Q.ofNat 448 ∧ decode 0xfe#8 ≈ Q.ofInt (-448) := by
  decide

theorem min_positive_subnormal :
    decode 0x01#8 ≈ Q.mk' 1 512 := by
  decide

theorem zero_patterns :
    isNaN 0x00#8 = false ∧ isNaN 0x80#8 = false ∧
    decode 0x00#8 ≈ 0 ∧ decode 0x80#8 ≈ 0 ∧ isNegZero 0x80#8 = true := by
  decide

theorem sign_symmetry :
    ∀ b : BitVec 8, isNaN b = false →
      isNaN (b ^^^ 0x80#8) = false ∧ decode (b ^^^ 0x80#8) ≈ -(decode b) := by
  decide

theorem positive_nonzero_gt_zero :
    ∀ b : BitVec 8, sign b = false → isNaN b = false → b ≠ 0x00#8 →
      (0 : Q) < decode b := by
  decide

end E4M3FN

-- =============================================================================
-- AMD / ROCm FP8 E4M3FNUZ
-- =============================================================================

namespace E4M3FNUZ

@[inline] def sign (b : BitVec 8) : Bool := b.getMsbD 0
@[inline] def expBits (b : BitVec 8) : Nat := (b.toNat >>> 3) &&& 15
@[inline] def mantBits (b : BitVec 8) : Nat := b.toNat &&& 7

/-- `E4M3FNUZ` uses the negative-zero bit pattern `0x80` as its sole NaN (no Inf, no `-0.0`). -/
@[inline] def isNaN (b : BitVec 8) : Bool :=
  b == 0x80#8

/-- Exact magnitude scaled by `1024 = 2^10`. -/
def magTimes1024 (b : BitVec 8) : Nat :=
  let e := expBits b
  let m := mantBits b
  if e == 0 then m else (8 + m) * (2 ^ (e - 1))

/-- Exact rational decoding for finite `E4M3FNUZ` patterns (fixed denominator 1024). -/
def decode (b : BitVec 8) : Q :=
  let mag : Int := (magTimes1024 b : Int)
  ⟨if sign b then -mag else mag, 1024, by decide⟩

/-- Total option decoding (`none` iff `isNaN b`). -/
def decodeOpt (b : BitVec 8) : Option Q :=
  if isNaN b then none else some (decode b)

theorem nan_iff : ∀ b : BitVec 8, isNaN b = true ↔ b = 0x80#8 := by
  decide

theorem max_finite_240 :
    ∀ b : BitVec 8, isNaN b = false → (decode b).abs ≤ Q.ofNat 240 := by
  decide

theorem max_patterns :
    decode 0x7f#8 ≈ Q.ofNat 240 ∧ decode 0xff#8 ≈ Q.ofInt (-240) := by
  decide

theorem min_positive_subnormal :
    decode 0x01#8 ≈ Q.mk' 1 1024 := by
  decide

/-- In `E4M3FNUZ`, zero is uniquely `0x00` (no negative zero exists). -/
theorem no_neg_zero :
    ∀ b : BitVec 8, isNaN b = false → (decode b ≈ 0 ↔ b = 0x00#8) := by
  decide

end E4M3FNUZ

-- =============================================================================
-- Exact NVIDIA (`E4M3FN`) × AMD (`E4M3FNUZ`) Divergence Lemmas
-- =============================================================================

namespace FP8Divergence

/-- Critical bit-pattern divergence at `0x80`: finite `-0.0` on NVIDIA `E4M3FN`,
    but `NaN` on AMD `E4M3FNUZ`. -/
theorem bit_0x80_negzero_vs_nan :
    E4M3FN.isNaN 0x80#8 = false ∧
    E4M3FN.decode 0x80#8 ≈ 0 ∧
    E4M3FNUZ.isNaN 0x80#8 = true := by
  decide

/-- Critical bit-pattern divergence at `0x7f` and `0xff`: `NaN` on NVIDIA `E4M3FN`,
    but finite `±240` on AMD `E4M3FNUZ`. -/
theorem bit_0x7f_0xff_nan_vs_240 :
    E4M3FN.isNaN 0x7f#8 = true ∧
    E4M3FN.isNaN 0xff#8 = true ∧
    E4M3FNUZ.isNaN 0x7f#8 = false ∧
    E4M3FNUZ.isNaN 0xff#8 = false ∧
    E4M3FNUZ.decode 0x7f#8 ≈ Q.ofNat 240 ∧
    E4M3FNUZ.decode 0xff#8 ≈ Q.ofInt (-240) := by
  decide

/-- Exact bias-shift divergence (factor 2×): for EVERY bit pattern that is finite in both
    formats (`b ∉ {0x7f, 0xff, 0x80}`), the NVIDIA `E4M3FN` value is identically `2 ×` the
    AMD `E4M3FNUZ` value. -/
theorem factor_two_all_common :
    ∀ b : BitVec 8,
      E4M3FN.isNaN b = false →
      E4M3FNUZ.isNaN b = false →
      E4M3FN.decode b ≈ Q.ofNat 2 * E4M3FNUZ.decode b := by
  decide

/-- Exact dynamic-range gap: NVIDIA `E4M3FN` represents values strictly above `240` (up to `448`,
    e.g. `0x79` = `256` through `0x7e` = `448`) that overflow/saturate every finite AMD `E4M3FNUZ`
    encoding. -/
theorem range_gap_240_to_448 :
    E4M3FN.isNaN 0x7e#8 = false ∧
    ∀ b : BitVec 8, E4M3FNUZ.isNaN b = false → (E4M3FNUZ.decode b).abs < E4M3FN.decode 0x7e#8 := by
  decide

/-- Exact subnormal underflow gap: AMD `E4M3FNUZ` represents `2^(-10) = 1/1024` (`0x01`),
    strictly smaller than NVIDIA `E4M3FN`'s smallest positive subnormal `2^(-9) = 1/512`. -/
theorem subnormal_gap_fnuz_smaller :
    (0 : Q) < E4M3FNUZ.decode 0x01#8 ∧
    E4M3FNUZ.decode 0x01#8 < E4M3FN.decode 0x01#8 := by
  decide

end FP8Divergence
end Microscaling
