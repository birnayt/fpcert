import Captured

namespace Quant

set_option maxHeartbeats 3000000
set_option maxRecDepth 8192

/-- Finite nonnegative binary32 values, expressed in units of 2^-149. -/
def units (w : Nat) : Nat :=
  let e := w / 8388608
  let f := w % 8388608
  if e == 0 then f else (8388608 + f) * 2^(e-1)

/-- FP16 witness. The two integers below are twice the exact first operand
    and the exact second operand. Round-to-nearest overflow starts at 65520. -/
def halfTwice (w : Nat) : Nat :=
  (1024 + w % 1024) * 2^(w / 1024) / 2^24

theorem witness_half :
    halfTwice 0x5eae = 855 ∧ halfTwice 0x5be0 = 504 ∧
    halfTwice 0x5eae * halfTwice 0x5be0 = 4 * 107730 ∧
    65520 ≤ 107730 ∧ min 65504 107730 = 65504 := by decide +kernel

/-- A pre-narrowing magnitude clamp keeps all finite magnitudes below the
    round-to-nearest overflow midpoint, for either format. -/
theorem clamp_safe (n : Nat) :
    min n 65504 < 65520 ∧ min n (255 * 2^120) < 511 * 2^119 := by
  exact ⟨Nat.lt_of_le_of_lt (Nat.min_le_right _ _) (by decide +kernel),
         Nat.lt_of_le_of_lt (Nat.min_le_right _ _) (by decide +kernel)⟩

/-- Nonnegative E4M3FN scale rounding at the boundary between codes 0 and 1.
    The adjacent values are 0 and 2^-9. Ties go to even, i.e. zero.
    For a block maximum n / d and global scale 1, the exact raw scale is n / (6d).
    This comparison omits the hardware approximate reciprocal. -/
def zeroScale (n d : Nat) : Bool := decide (n * 1024 ≤ 6 * d)

theorem e4_boundary (n d : Nat) : zeroScale n d = true ↔ n * 512 ≤ 3 * d := by
  unfold zeroScale
  rw [decide_eq_true_eq]
  have h : n * 1024 = n * 512 * 2 := by rw [Nat.mul_assoc]
  have k : 6 * d = 3 * d * 2 := by rw [Nat.mul_right_comm]
  rw [h, k, Nat.mul_le_mul_right_iff (by decide : 0 < 2)]

/-- A nonzero maximum need not imply a nonzero rounded scale. -/
theorem guard_gap :
    0 < (1 : Nat) ∧ zeroScale 1 1024 = true ∧ zeroScale 3 512 = true ∧
    zeroScale 97 16384 = false ∧ zeroScale 6 1 = false := by decide +kernel

/-- Signed and magnitude maxima for a block with fifteen zeros and -6. -/
theorem signed_max_gap :
    max (0 : Int) (-6) = 0 ∧ max 0 (Int.natAbs (-6)) = 6 := by decide +kernel


/-- Small decoder for the pinned clamp / narrow and final FP8 conversion slices.
    The group scale producer is external to this semantics. -/
inductive Mode where | raw | bounded deriving DecidableEq

def readV (s : List String) (ty limit : String) : Option Mode :=
  let t := " : tensor<16x128xf32>"
  let out := " : tensor<16x128x" ++ ty ++ ">"
  let prod := "%34 = arith.mulf %33, %27" ++ t
  let conv := ", rounding = rtne" ++ t ++ " -> tensor<16x128xf8E4M3FN>"
  if s.take 2 == ["%cst = arith.constant dense<4.480000e+02>" ++ t,
                    "%cst_0 = arith.constant dense<-4.480000e+02>" ++ t] &&
      (s.drop 4).take 3 == [prod, "%35 = arith.truncf %34" ++ t ++ " to tensor<16x128x" ++ ty ++ ">",
          "%36 = arith.extf %35" ++ out ++ " to tensor<16x128xf32>"] &&
      (s.drop 20).take 3 == ["%46 = tt.precise_divf %36, %45" ++ t,
          "%47 = arith.maxnumf %46, %cst_0" ++ t, "%48 = arith.minnumf %47, %cst" ++ t] &&
      s[28]? == some ("%54 = tt.fp_to_fp %48" ++ conv) then some .raw
  else if s.take 3 == ["%cst = arith.constant dense<-" ++ limit ++ ">" ++ t,
          "%cst_0 = arith.constant dense<4.480000e+02>" ++ t,
          "%cst_1 = arith.constant dense<-4.480000e+02>" ++ t] &&
      s[5]? == some ("%cst_4 = arith.constant dense<" ++ limit ++ ">" ++ t) &&
      (s.drop 6).take 5 == [prod, "%35 = arith.maximumf %34, %cst" ++ t,
          "%36 = arith.minimumf %35, %cst_4" ++ t,
          "%37 = arith.truncf %36" ++ t ++ " to tensor<16x128x" ++ ty ++ ">",
          "%38 = arith.extf %37" ++ out ++ " to tensor<16x128xf32>"] &&
      (s.drop 24).take 3 == ["%48 = tt.precise_divf %38, %47" ++ t,
          "%49 = arith.maximumf %48, %cst_1" ++ t, "%50 = arith.minimumf %49, %cst_0" ++ t] &&
      s[32]? == some ("%56 = tt.fp_to_fp %50" ++ conv) then some .bounded
  else none

def halfIR (s : List String) := readV s "f16" "6.550400e+04"
def bfIR (s : List String) := readV s "bf16" "3.38953139E+38"

theorem vllm_slice :
    halfIR vllm_base_fp16 = some .raw ∧ bfIR vllm_base_bf16 = some .raw ∧
    halfIR vllm_head_fp16 = some .bounded ∧ bfIR vllm_head_bf16 = some .bounded := by
  decide +kernel

structure Ops (α : Type) where
  mul : α → α → α
  clipInput : α → α
  narrowWiden : α → α
  divide : α → α → α
  clipNum : α → α
  clipPropagating : α → α
  encode : α → α

def lane {α : Type} (m : Ops α) (mode : Option Mode) (silu up scale : α) : Option α := do
  let op ← mode
  let p := m.mul silu up
  let y := match op with | .raw => p | .bounded => m.clipInput p
  let z := m.divide (m.narrowWiden y) scale
  return m.encode (match op with | .raw => m.clipNum z | .bounded => m.clipPropagating z)

theorem vllm_model {α : Type} (m : Ops α) (x y d : α) :
    lane m (halfIR vllm_base_fp16) x y d =
      some (m.encode (m.clipNum (m.divide (m.narrowWiden (m.mul x y)) d))) ∧
    lane m (bfIR vllm_head_bf16) x y d =
      some (m.encode (m.clipPropagating (m.divide (m.narrowWiden (m.clipInput (m.mul x y))) d))) := by
  rw [vllm_slice.1, vllm_slice.2.2.2]
  exact ⟨rfl, rfl⟩

/-- Distinguish the register feeding the raw maximum from the one
    reconstructed from the rounded scale. Require the exact branch target,
    zero initialization and reciprocal chain for each captured specialization. -/
inductive Guard where | unguarded | maximum | rounded deriving DecidableEq

def readGuard (ir : List String) (wide : Bool) (label : String) : Option Guard :=
  let p := if wide then "%p3" else "%p2"
  let mx := if wide then "%f29" else "%f15"
  let sc := if wide then "%f19" else "%f20"
  let target := "$L__BB" ++ label ++ "_4"
  let bf := label == "4" || label == "7"
  let pre := if wide then [
      "mov.f32 %f16, 0f40C00000;",
      "rcp.approx.ftz.f32 %f15, %f16;",
      "mul.f32 %f30, %f15, %f29;",
      "mul.f32 %f17, %f43, %f30;",
      "mov.f32 %f44, 0f00000000;",
      "{cvt.rn.satfinite.e4m3x2.f32 %rs2, %f44, %f17;}",
      "and.b16 %rs3, %rs2, 255;",
      "{cvt.rn.f16x2.e4m3x2 %r4, %rs3;}",
      "cvt.u16.u32 %rs4, %r4;",
      "{cvt.f32.f16 %f19, %rs4;}"] else if bf then [
      "mov.f32 %f17, 0f40C00000;",
      "rcp.approx.ftz.f32 %f16, %f17;",
      "mul.f32 %f22, %f15, %f16;",
      "mul.f32 %f18, %f43, %f22;",
      "mov.f32 %f44, 0f00000000;",
      "{cvt.rn.satfinite.e4m3x2.f32 %rs22, %f44, %f18;}",
      "and.b16 %rs23, %rs22, 255;",
      "{cvt.rn.f16x2.e4m3x2 %r30, %rs23;}",
      "cvt.u16.u32 %rs24, %r30;",
      "{cvt.f32.f16 %f20, %rs24;}"] else [
      "mov.f32 %f17, 0f40C00000;",
      "rcp.approx.ftz.f32 %f16, %f17;",
      "mul.f32 %f22, %f15, %f16;",
      "mul.f32 %f18, %f43, %f22;",
      "mov.f32 %f44, 0f00000000;",
      "{cvt.rn.satfinite.e4m3x2.f32 %rs14, %f44, %f18;}",
      "and.b16 %rs15, %rs14, 255;",
      "{cvt.rn.f16x2.e4m3x2 %r34, %rs15;}",
      "cvt.u16.u32 %rs16, %r34;",
      "{cvt.f32.f16 %f20, %rs16;}"]
  if ir == (if wide then [
      "mov.f32 %f5, 0f40C00000;",
      "rcp.approx.ftz.f32 %f4, %f5;",
      "mul.f32 %f38, %f4, %f37;",
      "mul.f32 %f6, %f39, %f38;",
      "mov.f32 %f7, 0f00000000;",
      "{cvt.rn.satfinite.e4m3x2.f32 %rs2, %f7, %f6;}",
      "and.b16 %rs3, %rs2, 255;",
      "{cvt.rn.f16x2.e4m3x2 %r4, %rs3;}",
      "cvt.u16.u32 %rs4, %r4;",
      "{cvt.f32.f16 %f8, %rs4;}",
      "rcp.approx.ftz.f32 %f9, %f39;",
      "mul.f32 %f12, %f8, %f9;",
      "rcp.approx.ftz.f32 %f11, %f12;"] else [
      "mov.f32 %f14, 0f40C00000;",
      "rcp.approx.ftz.f32 %f13, %f14;",
      "mul.f32 %f38, %f12, %f13;",
      "mul.f32 %f15, %f39, %f38;",
      "mov.f32 %f16, 0f00000000;",
      "{cvt.rn.satfinite.e4m3x2.f32 %rs14, %f16, %f15;}",
      "and.b16 %rs15, %rs14, 255;",
      "{cvt.rn.f16x2.e4m3x2 %r30, %rs15;}",
      "cvt.u16.u32 %rs16, %r30;",
      "{cvt.f32.f16 %f17, %rs16;}",
      "rcp.approx.ftz.f32 %f18, %f39;",
      "mul.f32 %f21, %f17, %f18;",
      "rcp.approx.ftz.f32 %f20, %f21;"]) then some .unguarded
  else if ir.take 10 == pre &&
      ir.drop 11 == ["@" ++ p ++ " bra " ++ target ++ ";",
          if wide then "rcp.approx.ftz.f32 %f31, %f43;" else "rcp.approx.ftz.f32 %f23, %f43;",
          if wide then "mul.f32 %f34, %f19, %f31;" else "mul.f32 %f26, %f20, %f23;",
          if wide then "rcp.approx.ftz.f32 %f44, %f34;" else "rcp.approx.ftz.f32 %f44, %f26;",
          target ++ ":"] then
    let pred := fun reg => some ("setp.eq.f32 " ++ p ++ ", " ++ reg ++ ", 0f00000000;")
    if ir[10]? == pred mx then some .maximum
    else if ir[10]? == pred sc then some .rounded
    else none
  else none

theorem trt_slice :
    readGuard base_fp16 false "0" = some .unguarded ∧
    readGuard base_bf16 false "1" = some .unguarded ∧
    readGuard base_fp32 true "2" = some .unguarded ∧
    readGuard head_fp16 false "3" = some .maximum ∧
    readGuard head_bf16 false "4" = some .maximum ∧
    readGuard head_fp32 true "5" = some .maximum ∧
    readGuard sf_fp16 false "6" = some .rounded ∧
    readGuard sf_bf16 false "7" = some .rounded ∧
    readGuard sf_fp32 true "8" = some .rounded := by decide +kernel

def takesRcp (g : Option Guard) (maxZero scaleZero : Bool) : Option Bool := do
  let op ← g
  return match op with
    | .unguarded => true
    | .maximum => !maxZero
    | .rounded => !scaleZero

theorem tiny_guard :
    takesRcp (readGuard head_fp16 false "3") false (zeroScale 1 1024) = some true ∧
    takesRcp (readGuard sf_fp16 false "6") false (zeroScale 1 1024) = some false := by
  rw [trt_slice.2.2.2.1, trt_slice.2.2.2.2.2.2.1]
  decide +kernel

/-- Five observations per row: first payload, scale bits, number of NaN
    dequantized neighbors, first dequantized bits and payload on NaN input. -/
theorem vllm_words :
    vllm_base_fp16_sample = [0xfe, 0x7f800000, 127, 0xff800000, 0xfe] ∧
    vllm_base_bf16_sample = vllm_base_fp16_sample ∧
    vllm_head_fp16_sample = [0x78, 0x43800000, 0, 0x47800000, 0x7f] ∧
    vllm_head_bf16_sample = [0x78, 0x7b800000, 0, 0x7f800000, 0x7f] := by decide +kernel

/-- The nonnegative E4M3FN code 0x78 has significand 1 and exponent 15-7.
    At scale 2^120 its exact reconstruction exceeds the largest finite FP32. -/
def e4normal (w : Nat) := (8 + w % 8) * 2^(w / 8) / 1024

theorem reconstruction :
    e4normal 0x78 = 256 ∧ units 0x7b800000 = 2^120 * 2^149 ∧
    e4normal 0x78 * units 0x7b800000 = 2^128 * 2^149 ∧
    units 0x7f7fffff < e4normal 0x78 * units 0x7b800000 := by decide +kernel

def sat : Nat := 0x7777777777777777

/-- Pairs of (scale byte, packed bytes in lane order) for blocks 0,1,3,4,5. -/
theorem trt_words :
    base_fp16_sample = [0,sat,0,sat,56,240,0,sat,1,80] ∧
    base_bf16_sample = base_fp16_sample ∧
    head_fp16_sample = [0,0,0,sat,56,240,0,sat,1,80] ∧
    head_bf16_sample = head_fp16_sample ∧
    sf_fp16_sample = [0,0,0,0,56,240,0,0,1,80] ∧
    sf_bf16_sample = sf_fp16_sample ∧
    head_fp32_sample = [0,0,0,sat,0,128,0,sat,1,80] ∧
    sf_fp32_sample = [0,0,0,0,0,128,0,0,1,80] := by decide +kernel

/-- Observations from a separate Triton probe. At -100 the first
    exponential is subnormal and the half-logit exponential is normal.
    At -250 both vanish. -/
theorem tail_words :
    tailZ[2]? = some 0x1b ∧ tailHalf[2]? = some 0x1b692bfc ∧
    0 < (0x1b : Nat) ∧ (0x1b : Nat) < 0x800000 ∧
    (0x800000 : Nat) ≤ 0x1b692bfc ∧ (0x1b692bfc : Nat) < 0x7f800000 ∧
    8 * units 0x1b692bfc < units 0x1e3ce508 ∧
    tailZ[3]? = some 0 ∧ tailHalf[3]? = some 0 := by decide +kernel

end Quant
