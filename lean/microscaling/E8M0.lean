import microscaling.Q

/-!
# OCP MX Pure-Exponent Scale Format `E8M0` (`microscaling.E8M0`)

8-bit unsigned biased exponent (bias 127, no sign bit, no mantissa):
- `b = 0xff` (`255`) is `NaN`.
- Every `b ≠ 0xff` represents the exact strictly positive power of two `2^(b.toNat - 127)`
  ranging from `2^(-127)` (`0x00`) through `1 = 2^0` (`0x7f`) to `2^127` (`0xfe`).
-/

namespace Microscaling
namespace E8M0

/-- `E8M0` NaN occurs exclusively at `0xff` (`255`). -/
@[inline] def isNaN (b : BitVec 8) : Bool :=
  b == 0xff#8

/-- Signed unbiased exponent `b.toNat - 127 ∈ [-127, 127]` for finite codes. -/
@[inline] def exponent (b : BitVec 8) : Int :=
  (b.toNat : Int) - 127

/-- Exact rational power-of-two scale `2^(b.toNat - 127)`. -/
def decode (b : BitVec 8) : Q :=
  Q.pow2 (exponent b)

/-- Option-wrapped decoding (`none` iff `b = 0xff`). -/
def decodeOpt (b : BitVec 8) : Option Q :=
  if isNaN b then none else some (decode b)

theorem nan_iff : ∀ b : BitVec 8, isNaN b = true ↔ b = 0xff#8 := by
  decide

/-- Every non-NaN `E8M0` scale (including `0x00` = `2^(-127)`) is strictly positive:
    `E8M0` has NO zero encoding. -/
theorem strictly_positive (b : BitVec 8) (_h : isNaN b = false) : (0 : Q) < decode b :=
  Q.pow2_pos (exponent b)

/-- `E8M0` decoding is monotone in the unsigned 8-bit code. -/
theorem monotone (a b : BitVec 8) (h : a.toNat ≤ b.toNat) : decode a ≤ decode b := by
  unfold decode exponent
  apply Q.pow2_le_pow2_of_le
  omega

/-- Unit scale `0x7f` (`127`) decodes to exact `1`. -/
theorem unit_scale : isNaN 0x7f#8 = false ∧ decode 0x7f#8 ≈ (1 : Q) := by
  decide

/-- Finite `E8M0` scale exponents lie in `[-127, 127]`. -/
theorem finite_exponent_bounds (b : BitVec 8) (h : isNaN b = false) :
    (-127 : Int) ≤ exponent b ∧ exponent b ≤ 127 := by
  have hne : b ≠ 0xff#8 := by
    intro heq
    rw [heq] at h
    exact Bool.noConfusion h
  have hlt : b.toNat < 255 := by
    have h256 : b.toNat < 256 := b.isLt
    have hne255 : b.toNat ≠ 255 := by
      intro h255
      apply hne
      apply BitVec.eq_of_toNat_eq
      exact h255
    omega
  unfold exponent
  omega

/-- Every finite `E8M0` scale lies in `[2^(-127), 2^127]`. -/
theorem finite_scale_bounds (b : BitVec 8) (h : isNaN b = false) :
    decode 0x00#8 ≤ decode b ∧ decode b ≤ decode 0xfe#8 := by
  have ⟨hlo, hhi⟩ := finite_exponent_bounds b h
  constructor
  · unfold decode
    exact Q.pow2_le_pow2_of_le (by simpa [exponent] using hlo)
  · unfold decode
    exact Q.pow2_le_pow2_of_le (by simpa [exponent] using hhi)

end E8M0
end Microscaling
