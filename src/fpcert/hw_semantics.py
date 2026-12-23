"""Versioned Silicon-Calibrated Hardware Semantics Table for GPU/CPU IR Verification (v3.0).

Every non-IEEE or hardware-specific behavior modeled by Stage A (Abstract Interpretation),
Stage B (Z3 SMT), and Stage C (Lean 4 certificate emission) is explicitly documented and
parameterized here with its empirical hardware provenance.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, Optional, Tuple


HW_SEMANTICS_VERSION = "3.0.0"

# Exact OCP MX FP4 E2M1 16-nibble decode table (sign bit = bit 3, exp = bits 2..1, mant = bit 0)
E2M1_TABLE: Tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)

# IEEE-754 & Microscaling format parameters
@dataclass(frozen=True)
class FormatSpec:
    name: str
    bits: int
    exp_bits: int
    mant_bits: int
    bias: int
    has_inf: bool
    has_neg_zero: bool
    nan_encodings: Tuple[int, ...]
    max_finite: float
    min_normal: float
    min_subnormal: float
    ulp_one: float


FORMAT_SPECS: Dict[str, FormatSpec] = {
    "f64": FormatSpec(
        name="f64", bits=64, exp_bits=11, mant_bits=52, bias=1023,
        has_inf=True, has_neg_zero=True, nan_encodings=(),
        max_finite=1.7976931348623157e308, min_normal=2.2250738585072014e-308,
        min_subnormal=5e-324, ulp_one=2.0**-52,
    ),
    "f32": FormatSpec(
        name="f32", bits=32, exp_bits=8, mant_bits=23, bias=127,
        has_inf=True, has_neg_zero=True, nan_encodings=(),
        max_finite=3.4028234663852886e38, min_normal=2.0**-126,
        min_subnormal=2.0**-149, ulp_one=2.0**-23,
    ),
    "f16": FormatSpec(
        name="f16", bits=16, exp_bits=5, mant_bits=10, bias=15,
        has_inf=True, has_neg_zero=True, nan_encodings=(),
        max_finite=65504.0, min_normal=2.0**-14,
        min_subnormal=2.0**-24, ulp_one=2.0**-10,
    ),
    "bf16": FormatSpec(
        name="bf16", bits=16, exp_bits=8, mant_bits=7, bias=127,
        has_inf=True, has_neg_zero=True, nan_encodings=(),
        max_finite=3.3895313892515355e38, min_normal=2.0**-126,
        min_subnormal=2.0**-133, ulp_one=2.0**-7,
    ),
    "fp8_e4m3fn": FormatSpec(
        name="fp8_e4m3fn", bits=8, exp_bits=4, mant_bits=3, bias=7,
        has_inf=False, has_neg_zero=True, nan_encodings=(0x7F, 0xFF),
        max_finite=448.0, min_normal=2.0**-6,
        min_subnormal=2.0**-9, ulp_one=2.0**-3,
    ),
    "fp8_e4m3fnuz": FormatSpec(
        name="fp8_e4m3fnuz", bits=8, exp_bits=4, mant_bits=3, bias=8,
        has_inf=False, has_neg_zero=False, nan_encodings=(0x80,),
        max_finite=240.0, min_normal=2.0**-7,
        min_subnormal=2.0**-10, ulp_one=2.0**-3,
    ),
    "fp8_e5m2": FormatSpec(
        name="fp8_e5m2", bits=8, exp_bits=5, mant_bits=2, bias=15,
        has_inf=True, has_neg_zero=True, nan_encodings=(0x7D, 0x7E, 0x7F, 0xFD, 0xFE, 0xFF),
        max_finite=57344.0, min_normal=2.0**-14,
        min_subnormal=2.0**-16, ulp_one=2.0**-2,
    ),
    "fp4_e2m1": FormatSpec(
        name="fp4_e2m1", bits=4, exp_bits=2, mant_bits=1, bias=1,
        has_inf=False, has_neg_zero=True, nan_encodings=(),
        max_finite=6.0, min_normal=1.0,
        min_subnormal=0.5, ulp_one=0.5,
    ),
    "e8m0": FormatSpec(
        name="e8m0", bits=8, exp_bits=8, mant_bits=0, bias=127,
        has_inf=False, has_neg_zero=False, nan_encodings=(0xFF,),
        max_finite=2.0**127, min_normal=2.0**-127,
        min_subnormal=2.0**-127, ulp_one=1.0,
    ),
}


@dataclass(frozen=True)
class SatFiniteQuirk:
    instruction: str
    target_format: str
    architectures: Tuple[str, ...]
    nan_nibble_or_byte: int
    nan_numeric_value: float
    pos_inf_value: float
    neg_inf_value: float
    provenance: str


# Silicon-calibrated satfinite conversion behaviors
SATFINITE_QUIRKS: Dict[str, SatFiniteQuirk] = {
    "cvt.rn.satfinite.e2m1x2.f32": SatFiniteQuirk(
        instruction="cvt.rn.satfinite.e2m1x2.f32",
        target_format="fp4_e2m1",
        architectures=("sm_100", "sm_100a", "sm_103a", "sm_120", "sm_120a"),
        nan_nibble_or_byte=0x7,  # packed pair = 0x77 (+6.0, +6.0)
        nan_numeric_value=6.0,
        pos_inf_value=6.0,
        neg_inf_value=-6.0,
        provenance="Empirically calibrated on NVIDIA GeForce RTX 5090 (sm_120a, CUDA 12.8): qNaN / 0*rcp(0) -> 0x77 (+6.0, +6.0).",
    ),
    "cvt.rn.satfinite.e4m3x2.f32": SatFiniteQuirk(
        instruction="cvt.rn.satfinite.e4m3x2.f32",
        target_format="fp8_e4m3fn",
        architectures=("sm_89", "sm_90", "sm_90a", "sm_100", "sm_100a", "sm_120", "sm_120a"),
        nan_nibble_or_byte=0x7F,
        nan_numeric_value=float("nan"),
        pos_inf_value=448.0,  # satfinite saturates +inf -> +448.0 (0x7e)
        neg_inf_value=-448.0,
        provenance="PTX ISA 8.x + Hopper H100 / Blackwell RTX 5090: satfinite saturates +-Inf to +-448.0 (0x7e/0xfe), NaN -> 0x7f.",
    ),
    "cvt.rn.satfinite.e4m3x2.f16x2": SatFiniteQuirk(
        instruction="cvt.rn.satfinite.e4m3x2.f16x2",
        target_format="fp8_e4m3fn",
        architectures=("sm_89", "sm_90", "sm_90a", "sm_100", "sm_100a", "sm_120", "sm_120a"),
        nan_nibble_or_byte=0x7F,
        nan_numeric_value=float("nan"),
        pos_inf_value=448.0,
        neg_inf_value=-448.0,
        provenance="PTX ISA 8.x: satfinite saturates +-Inf to +-448.0, NaN -> 0x7f.",
    ),
    "cvt.rn.satfinite.e5m2x2.f32": SatFiniteQuirk(
        instruction="cvt.rn.satfinite.e5m2x2.f32",
        target_format="fp8_e5m2",
        architectures=("sm_89", "sm_90", "sm_90a", "sm_100", "sm_100a", "sm_120", "sm_120a"),
        nan_nibble_or_byte=0x7F,
        nan_numeric_value=float("nan"),
        pos_inf_value=57344.0,
        neg_inf_value=-57344.0,
        provenance="PTX ISA 8.x: satfinite saturates +-Inf to +-57344.0, NaN -> 0x7f.",
    ),
    "cvt.rp.satfinite.ue8m0x2.f32": SatFiniteQuirk(
        instruction="cvt.rp.satfinite.ue8m0x2.f32",
        target_format="e8m0",
        architectures=("sm_100", "sm_100a", "sm_120", "sm_120a"),
        nan_nibble_or_byte=0xFF,
        nan_numeric_value=float("nan"),
        pos_inf_value=2.0**127,
        neg_inf_value=2.0**127,
        provenance="PTX ISA 8.7: UE8M0 satfinite clamps finite overflow to 0xfe (2^127), 0x00 encodes 2^-127 (FP32 subnormal!), NaN -> 0xff.",
    ),
}


@dataclass(frozen=True)
class ApproxOpSemantics:
    instruction: str
    flushes_subnormal_input: bool
    flushes_subnormal_output: bool
    zero_input_gives_inf: bool
    neg_input_gives_nan: bool
    max_rel_err_ulp: float
    notes: str


APPROX_OPS: Dict[str, ApproxOpSemantics] = {
    "rcp.approx.ftz.f32": ApproxOpSemantics(
        instruction="rcp.approx.ftz.f32",
        flushes_subnormal_input=True,
        flushes_subnormal_output=True,
        zero_input_gives_inf=True,
        neg_input_gives_nan=False,
        max_rel_err_ulp=1.0,
        notes="Flushes |x| < 2^-126 (including E8M0 0x00 = 2^-127) to +-0.0 -> +-inf.",
    ),
    "rcp.approx.f32": ApproxOpSemantics(
        instruction="rcp.approx.f32",
        flushes_subnormal_input=False,
        flushes_subnormal_output=False,
        zero_input_gives_inf=True,
        neg_input_gives_nan=False,
        max_rel_err_ulp=1.0,
        notes="Approx reciprocal without FTZ; rcp(+-0.0) = +-inf.",
    ),
    "div.approx.ftz.f32": ApproxOpSemantics(
        instruction="div.approx.ftz.f32",
        flushes_subnormal_input=True,
        flushes_subnormal_output=True,
        zero_input_gives_inf=True,
        neg_input_gives_nan=False,
        max_rel_err_ulp=2.0,
        notes="Flushes subnormal denominator |d| < 2^-126 to +-0.0; 0/0 -> NaN, finite/0 -> +-inf.",
    ),
    "rsqrt.approx.ftz.f32": ApproxOpSemantics(
        instruction="rsqrt.approx.ftz.f32",
        flushes_subnormal_input=True,
        flushes_subnormal_output=True,
        zero_input_gives_inf=True,
        neg_input_gives_nan=True,
        max_rel_err_ulp=1.0,
        notes="Flushes |x| < 2^-126 to +-0.0 -> +inf; x < 0 -> NaN.",
    ),
    "ex2.approx.ftz.f32": ApproxOpSemantics(
        instruction="ex2.approx.ftz.f32",
        flushes_subnormal_input=True,
        flushes_subnormal_output=True,
        zero_input_gives_inf=False,
        neg_input_gives_nan=False,
        max_rel_err_ulp=2.0,
        notes="Underflows to +0.0 for x < -126 (FTZ); overflows to +inf for x >= 128.",
    ),
    "lg2.approx.ftz.f32": ApproxOpSemantics(
        instruction="lg2.approx.ftz.f32",
        flushes_subnormal_input=True,
        flushes_subnormal_output=True,
        zero_input_gives_inf=True,
        neg_input_gives_nan=True,
        max_rel_err_ulp=2.0,
        notes="lg2(+-0.0) = -inf; lg2(x < 0) = NaN; subnormals flushed to 0 -> -inf.",
    ),
}

# Cross-backend FP8 divergence summary (NVIDIA E4M3FN vs AMD E4M3FNUZ)
FP8_BACKEND_DIVERGENCES: Dict[str, object] = {
    "nvidia_format": "fp8_e4m3fn",
    "amd_format": "fp8_e4m3fnuz",
    "bias_shift": 1,  # E4M3FN bias=7 vs E4M3FNUZ bias=8 (factor of 2x)
    "max_finite_nvidia": 448.0,
    "max_finite_amd": 240.0,
    "byte_0x80_nvidia": "-0.0 (finite)",
    "byte_0x80_amd": "NaN",
    "byte_0x7f_nvidia": "NaN",
    "byte_0x7f_amd": "+240.0 (finite)",
}

# Integer shift UB semantics across backends
SHIFT_UB_BACKENDS: FrozenSet[str] = frozenset({"ttir", "ttgir", "llvm", "amdgcn", "metal_air", "ptx"})


def lookup_satfinite_quirk(raw_inst: str, target_fmt: str = "") -> Optional[SatFiniteQuirk]:
    low = raw_inst.lower()
    for key, quirk in SATFINITE_QUIRKS.items():
        if key in low:
            return quirk
    if "satfinite" in low:
        if "e2m1" in low or target_fmt == "fp4_e2m1":
            return SATFINITE_QUIRKS["cvt.rn.satfinite.e2m1x2.f32"]
        if "e4m3" in low or target_fmt == "fp8_e4m3fn":
            return SATFINITE_QUIRKS["cvt.rn.satfinite.e4m3x2.f32"]
        if "e5m2" in low or target_fmt == "fp8_e5m2":
            return SATFINITE_QUIRKS["cvt.rn.satfinite.e5m2x2.f32"]
        if "ue8m0" in low or "e8m0" in low or target_fmt == "e8m0":
            return SATFINITE_QUIRKS["cvt.rp.satfinite.ue8m0x2.f32"]
    return None


def is_ftz_relevant(dtype: str) -> bool:
    return dtype in ("f32", "f16", "bf16")


def format_min_normal(dtype: str) -> float:
    spec = FORMAT_SPECS.get(dtype)
    return spec.min_normal if spec else 2.0**-126


def format_max_finite(dtype: str) -> float:
    spec = FORMAT_SPECS.get(dtype)
    return spec.max_finite if spec else 3.4028234663852886e38


def format_ulp_one(dtype: str) -> float:
    spec = FORMAT_SPECS.get(dtype)
    return spec.ulp_one if spec else 2.0**-23
