import microscaling

/-!
# Shared Trusted Definitions — Target 3: `onednn_v4_gelu_erf_algebraic_safe`

Exact bit-level (`BitVec 32`) and algebraic (`Q` + certified IEEE-754 binary32 RN-even) model
of our oneDNN V4 patch (`experiments/pytorch_real_ab/patches/onednn_gelu_algebraic_v4.patch`,
`uxlfoundation/oneDNN#6896`):
- `sign = s &&& 0x80000000` (`uni_vandps`)
- `base = (sign >>> 1) ^^^ 0x40000000` (`uni_vpsrld(base, sign, 1)` + `uni_vxorps(base, base, +2.0f)`)
- `signed_texp = texp ^^^ sign` (`uni_vxorps`)
- `vfnmadd231ps(base, signed_texp, r)` computes `base - signed_texp * r`:
  - For `s ≥ 0`: `2.0 - r*t*exp(-x²)`
  - For `s < 0`: `0.0 - (-r*t*exp(-x²)) = +r*t*exp(-x²)`
- Final product: `0.5 * s * (base - signed_texp * r)`.

**Scope note:** ISA register-allocation / lowering differences (e.g. SSE4.1 2-operand clobber)
are outside this mathematical model and are verified empirically via `benchdnn --eltwise`/`--matmul`.
-/

namespace KernelProofs.OneDNNV4Gelu

open Microscaling

def f32SignMask : BitVec 32 := 0x80000000#32
def f32MagMask : BitVec 32 := 0x7fffffff#32
def f32HalfBits : BitVec 32 := 0x3f000000#32
def f32TwoBits : BitVec 32 := 0x40000000#32
def f32PosZeroBits : BitVec 32 := 0x00000000#32
def f32NegZeroBits : BitVec 32 := 0x80000000#32

/-- Exact rational decoding of any finite (non-Inf/NaN) IEEE-754 binary32 pattern. -/
def f32DecodeFinite (b : BitVec 32) : Q :=
  let s := b.getMsbD 0
  let e : Nat := (b.toNat >>> 23) &&& 255
  let m : Nat := b.toNat &&& 0x7fffff
  let mag : Q :=
    if e == 0 then Q.ofNat m * Q.pow2 (-149)
    else Q.ofNat (8388608 + m) * Q.pow2 ((e : Int) - 150)
  if s then -mag else mag

/-- `uni_vandps(sign, s, 0x80000000)` -/
@[inline] def v4SignMask (s : BitVec 32) : BitVec 32 :=
  s &&& f32SignMask

/-- `uni_vpsrld(base, sign, 1)` followed by `uni_vxorps(base, base, 0x40000000)` (`+2.0f`). -/
@[inline] def v4BaseBits (s : BitVec 32) : BitVec 32 :=
  (v4SignMask s >>> 1) ^^^ f32TwoBits

/-- `uni_vxorps(texp, texp, sign)` applying the sign bit of `s` to nonnegative `t * exp(-x²)`. -/
@[inline] def v4SignedTexpBits (texp s : BitVec 32) : BitVec 32 :=
  texp ^^^ v4SignMask s

/-- IEEE-754 multiplication sign bit (`a.sign ^^ b.sign`). -/
@[inline] def f32MulSignBit (a b : BitVec 32) : Bool :=
  a.getMsbD 0 ^^ b.getMsbD 0

/-- Sign bit of the negated product `-(signed_texp * r)` added to `base = +0.0f` in `vfnmadd231ps`
    when `s < 0` (including `s = -0.0f`): `!(signed_texp.sign ^^ r.sign)`. -/
@[inline] def v4NegatedProdSignBit (signedTexp r : BitVec 32) : Bool :=
  !(f32MulSignBit signedTexp r)

/-- Classic oneDNN `gelu_erf` FMA form: `0.5 * s + 0.5 * s * (sgn(s) * (1 - u))`
    where `sgn(s) = +1` for `0 ≤ s` and `-1` for `s < 0`. -/
def geluClassicFma (s u : Q) : Q :=
  let halfS := Q.mk' 1 2 * s
  let erfTerm := if (0 : Q) ≤ s then (1 : Q) - u else -((1 : Q) - u)
  halfS + halfS * erfTerm

/-- V4 algebraic `gelu_erf`: `0.5 * s * ((s ≥ 0 ? 2 : 0) - sgn(s) * u)`. -/
def geluV4 (s u : Q) : Q :=
  Q.mk' 1 2 * s * (if (0 : Q) ≤ s then (2 : Q) - u else (0 : Q) - (-u))

end KernelProofs.OneDNNV4Gelu
