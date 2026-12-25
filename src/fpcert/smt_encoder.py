"""Stage B: Sound Bit-Exact Z3 SMT Verifier (`QF_FP` + `QF_BV`) + MPFR-400 Oracle (v3.0).

Translates any `NumFunction` cone into Z3 floating-point (`FPSort`) and bit-vector
(`BitVecSort`) formulas with silicon-calibrated semantics:
  - Per-sort exact IEEE-754 thresholds (`F16`, `BF16`, `F32`, `F64`) with sound transition windows
  - Explicit FTZ flushing (`|x| < min_normal -> +-0.0`) across arithmetic, FMA, LOG/LOG2, EXP/EXP2
  - Blackwell `sm_100a`/`sm_120a` `cvt.rn.satfinite.e2m1x2.f32(NaN) -> 0x7 (+6.0)`
  - NVIDIA `FP8 E4M3FN` (max 448, NaN 0x7f/0xff) vs AMD `E4M3FNUZ` (max 240, NaN 0x80)
  - Narrow-format legal code-point constraints (`E8M0` has no zero, `[2^-127, 2^127]`)
  - True IEEE-754 `BITCAST` (`fpToIEEEBV` / `fpBVToFP`), NaN-propagating `maximumf`/`minimumf`,
    signed vs unsigned integer `MIN`/`MAX`/`IDIV`, nondeterministic `PHI` over all incoming edges
  - Fail-closed handling of unmodeled / `UNKNOWN` ops (unconstrained Z3 vars -> `UNKNOWN`, never `0.0`)
  - Sound exact bit-blasted `fpDiv`/`fpSqrt` fallback whenever a relational abstraction model is spurious
  - Zero-trust concrete IEEE-754 (F16/BF16/F32/F64) + MPFR-400 replay for EVERY `SAT` witness,
    including `CROSS_BACKEND_EQUIVALENCE`!
"""
from __future__ import annotations

import concurrent.futures
import math
import struct
import time
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import gmpy2
import z3

from .hw_semantics import E2M1_TABLE, format_max_finite, format_min_normal, lookup_satfinite_quirk
from .numir import NumFunction, NumNode, NumOp, NumType, PathGuard


# ---------------------------------------------------------------------------
# Bit-Exact Concrete IEEE-754 (F16 / BF16 / F32 / F64) + Blackwell + MPFR-400
# ---------------------------------------------------------------------------

def _round_f32(x: float) -> float:
    if math.isnan(x) or math.isinf(x):
        return x
    try:
        return struct.unpack("<f", struct.pack("<f", float(x)))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def _round_f16(x: float) -> float:
    if math.isnan(x) or math.isinf(x):
        return x
    try:
        return struct.unpack("<e", struct.pack("<e", float(x)))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def _float_to_bf16_bits(x: float) -> int:
    if math.isnan(x):
        return 0x7FC0
    if math.isinf(x):
        return 0xFF80 if x < 0 else 0x7F80
    try:
        u32 = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    except OverflowError:
        return 0xFF80 if x < 0 else 0x7F80
    # IEEE round-to-nearest-ties-to-even from binary32 to bfloat16
    rounding_bias = 0x7FFF + ((u32 >> 16) & 1)
    return ((u32 + rounding_bias) >> 16) & 0xFFFF


def _round_bf16(x: float) -> float:
    bits16 = _float_to_bf16_bits(x)
    return struct.unpack("<f", struct.pack("<I", bits16 << 16))[0]


def _round_to_dtype(x: float, dt: NumType) -> float:
    if dt == NumType.F16:
        return _round_f16(x)
    if dt == NumType.BF16:
        return _round_bf16(x)
    if dt == NumType.F32:
        return _round_f32(x)
    if dt == NumType.FP8_E4M3FN:
        return _encode_fp8(x, NumType.FP8_E4M3FN)
    if dt == NumType.FP8_E4M3FNUZ:
        return _encode_fp8(x, NumType.FP8_E4M3FNUZ)
    if dt == NumType.FP4_E2M1:
        return _encode_e2m1_blackwell(x)[1]
    return float(x)


def float_to_hex(val: float, dtype: NumType = NumType.F32) -> str:
    if dtype == NumType.F64:
        bits = struct.unpack("<Q", struct.pack("<d", float(val)))[0]
        return f"0x{bits:016x}"
    if dtype == NumType.F16:
        try:
            bits = struct.unpack("<H", struct.pack("<e", float(val)))[0]
        except OverflowError:
            bits = 0x7C00 if val > 0 else 0xFC00
        return f"0x{bits:04x}"
    if dtype == NumType.BF16:
        bits = _float_to_bf16_bits(float(val))
        return f"0x{bits:04x}"
    try:
        bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    except OverflowError:
        bits = 0x7F800000 if val > 0 else 0xFF800000
    return f"0x{bits:08x}"


def hex_to_float(hex_str: str, dtype: NumType = NumType.F32) -> float:
    bits = int(hex_str, 16)
    if dtype == NumType.F64:
        return struct.unpack("<d", struct.pack("<Q", bits & 0xFFFFFFFFFFFFFFFF))[0]
    if dtype == NumType.F16:
        return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]
    if dtype == NumType.BF16:
        return struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def _ftz_val(x: float, dtype: NumType, ftz: bool) -> float:
    if not ftz or math.isnan(x) or math.isinf(x) or x == 0.0:
        return x
    if abs(x) < format_min_normal(dtype.value):
        return math.copysign(0.0, x)
    return x


def _sat_unit_val(x: float, sat: bool) -> float:
    """PTX `.sat` float clamp on add/sub/mul/fma/div/rcp/sqrt: clamps to [+0.0, +1.0], NaN -> +0.0."""
    if not sat:
        return x
    if math.isnan(x) or x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return x


def _gmpy2_rm(rounding: str) -> int:
    r = (rounding or "rn").lower()[:2]
    if r == "rp":
        return gmpy2.RoundUp
    if r == "rm":
        return gmpy2.RoundDown
    if r == "rz":
        return gmpy2.RoundToZero
    return gmpy2.RoundToNearest


def _gmpy2_ieee_ctx(dt: NumType, rounding: str = "rn") -> Any:
    """Return an exact IEEE-754 gmpy2 context for `dt` and rounding mode `rn`/`rp`/`rm`/`rz`."""
    rm = _gmpy2_rm(rounding)
    if dt == NumType.F16:
        return gmpy2.context(precision=11, emin=-23, emax=16, subnormalize=True, round=rm)
    if dt == NumType.BF16:
        return gmpy2.context(precision=8, emin=-132, emax=128, subnormalize=True, round=rm)
    if dt == NumType.F64:
        return gmpy2.context(precision=53, emin=-1073, emax=1024, subnormalize=True, round=rm)
    return gmpy2.context(precision=24, emin=-148, emax=128, subnormalize=True, round=rm)


def _ieee_round_mpfr(val: Any, dt: NumType, rounding: str = "rn") -> float:
    with _gmpy2_ieee_ctx(dt, rounding):
        res = gmpy2.mpfr(val)
    return float(res)


def _ieee_arith_concrete(
    op: NumOp,
    args: Sequence[float],
    dt: NumType,
    rounding: str = "rn",
    ftz: bool = False,
    sat: bool = False,
) -> float:
    """Bit-exact IEEE-754 concrete evaluator supporting rn/rp/rm/rz, FTZ, and PTX float `.sat`."""
    xs = [_ftz_val(float(v), dt, ftz) for v in args]
    with _gmpy2_ieee_ctx(dt, rounding):
        ms = [gmpy2.mpfr(v) for v in xs]
        if op == NumOp.ADD:
            res = ms[0] + ms[1]
        elif op == NumOp.SUB:
            res = ms[0] - ms[1]
        elif op == NumOp.MUL:
            res = ms[0] * ms[1]
        elif op == NumOp.FMA:
            res = gmpy2.fma(ms[0], ms[1], ms[2])
        elif op == NumOp.DIV:
            res = ms[0] / ms[1]
        elif op == NumOp.RCP:
            res = gmpy2.mpfr(1.0) / ms[0]
        elif op == NumOp.SQRT:
            res = gmpy2.sqrt(ms[0])
        elif op == NumOp.ROUND_INT:
            if math.isnan(xs[0]) or math.isinf(xs[0]):
                return _sat_unit_val(xs[0], sat)
            r = (rounding or "rn").lower()[:2]
            if r == "rm":
                res = gmpy2.rint_floor(ms[0])
            elif r == "rp":
                res = gmpy2.rint_ceil(ms[0])
            elif r == "rz":
                res = gmpy2.rint_trunc(ms[0])
            else:
                res = gmpy2.rint(ms[0])
        else:
            res = ms[0]
    out = _ftz_val(float(res), dt, ftz)
    return _sat_unit_val(out, sat)


def _testp_concrete(x: float, dt: NumType, kind: str) -> bool:
    if kind == "notanumber":
        return math.isnan(x)
    if kind == "number":
        return not math.isnan(x)
    if kind == "infinite":
        return math.isinf(x)
    if kind == "finite":
        return math.isfinite(x)
    if kind == "subnormal":
        return math.isfinite(x) and x != 0.0 and abs(x) < format_min_normal(dt.value)
    if kind == "normal":
        return math.isfinite(x) and (x == 0.0 or abs(x) >= format_min_normal(dt.value))
    return False


def _encode_e2m1_blackwell(x: float) -> Tuple[int, float]:
    """Silicon-calibrated Blackwell `cvt.rn.satfinite.e2m1x2.f32`: NaN -> 0x7 (+6.0)."""
    if math.isnan(x):
        return (0x7, 6.0)
    sign_bit = 0x8 if math.copysign(1.0, x) < 0 else 0x0
    ax = abs(x)
    if math.isinf(ax) or ax > 5.0:
        mag = 0x7
    elif ax <= 0.25:
        mag = 0x0
    elif ax < 0.75:
        mag = 0x1
    elif ax <= 1.25:
        mag = 0x2
    elif ax < 1.75:
        mag = 0x3
    elif ax <= 2.5:
        mag = 0x4
    elif ax < 3.5:
        mag = 0x5
    else:
        mag = 0x6
    code = sign_bit | mag
    return (code, E2M1_TABLE[code])


def _encode_fp8(x: float, fmt: NumType) -> float:
    """Concrete FP8 E4M3FN / E4M3FNUZ round-to-nearest-even with satfinite clamp."""
    if math.isnan(x):
        return math.nan
    is_fnuz = fmt == NumType.FP8_E4M3FNUZ
    mx = 240.0 if is_fnuz else 448.0
    min_sub = 2.0**-10 if is_fnuz else 2.0**-9
    if abs(x) > mx:
        return math.copysign(mx, x)
    if abs(x) < min_sub * 0.5:
        return 0.0 if is_fnuz else math.copysign(0.0, x)
    ax = abs(x)
    min_norm = 2.0**-7 if is_fnuz else 2.0**-6
    if ax < min_norm:
        q = round(ax / min_sub) * min_sub
    else:
        e = math.floor(math.log2(ax))
        step = 2.0 ** (e - 3)
        q = round(ax / step) * step
    q = min(q, mx)
    return -q if (math.copysign(1.0, x) < 0 and (q != 0.0 or not is_fnuz)) else q


_NARROW_FLOAT_TYPES = frozenset({
    NumType.FP8_E4M3FN,
    NumType.FP8_E4M3FNUZ,
    NumType.FP8_E5M2,
    NumType.FP4_E2M1,
    NumType.E8M0,
})


def _decode_narrow_bits_to_float(bits: int, dst_dt: NumType) -> float:
    """Exact IEEE/OCP bit-pattern decode for narrow FP8/E8M0/FP4 formats."""
    b = bits & 0xFF
    if dst_dt == NumType.FP4_E2M1:
        e2m1_lut = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
        return e2m1_lut[b & 0xF]
    if dst_dt == NumType.E8M0:
        return math.nan if b == 0xFF else float(2.0 ** (b - 127))
    if dst_dt == NumType.FP8_E4M3FN:
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        mant = b & 0x7
        if exp == 15 and mant == 7:
            return math.nan
        if exp == 0:
            return math.copysign(0.0, sign) if mant == 0 else sign * (mant / 8.0) * (2.0 ** -6)
        return sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    if dst_dt == NumType.FP8_E4M3FNUZ:
        if b == 0x80:
            return math.nan
        if b == 0x00:
            return 0.0
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        mant = b & 0x7
        if exp == 0:
            return sign * (mant / 8.0) * (2.0 ** -7)
        return sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 8))
    if dst_dt == NumType.FP8_E5M2:
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 2) & 0x1F
        mant = b & 0x3
        if exp == 31:
            return math.nan if mant != 0 else (math.inf if sign > 0 else -math.inf)
        if exp == 0:
            return math.copysign(0.0, sign) if mant == 0 else sign * (mant / 4.0) * (2.0 ** -14)
        return sign * (1.0 + mant / 4.0) * (2.0 ** (exp - 15))
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def _concrete_bitcast(val: Any, src_dt: NumType, dst_dt: NumType) -> Any:
    """Exact IEEE-754 / OCP bit-pattern reinterpretation for `BITCAST`."""
    if src_dt.is_float and dst_dt.is_int:
        fv = float(val)
        if src_dt == NumType.F64:
            u = struct.unpack("<Q", struct.pack("<d", fv))[0]
            bw = 64
        elif src_dt == NumType.F16:
            u = struct.unpack("<H", struct.pack("<e", fv))[0]
            bw = 16
        elif src_dt == NumType.BF16:
            u = _float_to_bf16_bits(fv)
            bw = 16
        else:
            u = struct.unpack("<I", struct.pack("<f", _round_f32(fv)))[0]
            bw = 32
        mask = (1 << min(bw, dst_dt.bitwidth)) - 1
        u &= mask
        # Interpret as signed two's complement for Python int representation
        sign_bit = 1 << (dst_dt.bitwidth - 1)
        return u - (1 << dst_dt.bitwidth) if (u & sign_bit) else u
    if src_dt.is_int and dst_dt.is_float:
        iv = _operand_bits_int(val, src_dt.bitwidth)
        if dst_dt in _NARROW_FLOAT_TYPES:
            return _decode_narrow_bits_to_float(iv, dst_dt)
        if dst_dt == NumType.F64:
            return struct.unpack("<d", struct.pack("<Q", iv & 0xFFFFFFFFFFFFFFFF))[0]
        if dst_dt == NumType.F16:
            return struct.unpack("<e", struct.pack("<H", iv & 0xFFFF))[0]
        if dst_dt == NumType.BF16:
            return struct.unpack("<f", struct.pack("<I", (iv & 0xFFFF) << 16))[0]
        return struct.unpack("<f", struct.pack("<I", iv & 0xFFFFFFFF))[0]
    return val


def _safe_int(val: Any, bw: int = 32) -> int:
    """Safely coerce concrete values to bw-bit signed Python int without OverflowError (GAP-03 / N1)."""
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, int):
        return _unsigned_to_signed(val, bw)
    if isinstance(val, float):
        if math.isfinite(val):
            return _unsigned_to_signed(int(val), bw)
        if bw >= 64:
            u = struct.unpack("<Q", struct.pack("<d", val))[0]
            return _unsigned_to_signed(u, bw)
        u = struct.unpack("<I", struct.pack("<f", _round_f32(val)))[0]
        return _unsigned_to_signed(u, bw)
    try:
        return _unsigned_to_signed(int(val), bw)
    except (OverflowError, ValueError, TypeError):
        return 0


def _operand_bits_int(val: Any, bw: int = 32) -> int:
    """Coerce an operand of a concrete integer/bitwise op matching Z3 `_to_bv` (`fpToIEEEBV` for floats)."""
    if isinstance(val, float):
        if bw >= 64:
            u = struct.unpack("<Q", struct.pack("<d", val))[0]
            return _unsigned_to_signed(u, bw)
        if bw == 16:
            try:
                u = struct.unpack("<H", struct.pack("<e", _round_f16(val)))[0]
            except OverflowError:
                u = 0x7C00 if val > 0 else 0xFC00
            return _unsigned_to_signed(u, bw)
        u = struct.unpack("<I", struct.pack("<f", _round_f32(val)))[0]
        return _unsigned_to_signed(u, bw)
    return _safe_int(val, bw)


def _fp_to_int_concrete(val: float, bw: int, unsigned: bool, rounding: str = "rz") -> int:
    """Exact PTX/IEEE saturating float-to-int conversion (P1): respects rounding mode, signedness, and NaN->0."""
    x = float(val)
    if math.isnan(x):
        return 0
    if math.isinf(x):
        if unsigned:
            return _unsigned_to_signed((1 << bw) - 1, bw) if x > 0 else 0
        return ((1 << (bw - 1)) - 1) if x > 0 else -(1 << (bw - 1))
    r = (rounding or "rz").lower()[:2]
    if r == "rm":
        iv = math.floor(x)
    elif r == "rp":
        iv = math.ceil(x)
    elif r == "rn":
        # IEEE round-to-nearest-even (Python's built-in round() is RNE!)
        iv = int(round(x))
    else:
        # rz: truncate toward zero
        iv = math.trunc(x)
    if unsigned:
        hi = (1 << bw) - 1
        if iv < 0:
            iv = 0
        elif iv > hi:
            iv = hi
        return _unsigned_to_signed(iv, bw)
    lo = -(1 << (bw - 1))
    hi = (1 << (bw - 1)) - 1
    if iv < lo:
        iv = lo
    elif iv > hi:
        iv = hi
    return iv


def _signed_to_unsigned(x: int, bw: int) -> int:
    return x & ((1 << bw) - 1)


def _unsigned_to_signed(u: int, bw: int) -> int:
    u &= (1 << bw) - 1
    sign_bit = 1 << (bw - 1)
    return u - (1 << bw) if (u & sign_bit) else u


def eval_concrete_ieee(
    fn: NumFunction,
    inputs: Dict[str, Any],
    phi_choices: Optional[Dict[str, int]] = None,
    cross_lane_vals: Optional[Dict[str, Any]] = None,
    uniform_k_lanes: Optional[int] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Execute a `NumFunction` concretely under bit-exact IEEE-754 + hardware quirks."""
    env: Dict[str, Any] = {}
    events: List[Dict[str, Any]] = []
    nmap = fn.node_map()
    p_choices = phi_choices or {}
    xl_vals = cross_lane_vals or {}

    for node in fn.nodes:
        active = True
        for g in node.path_preds:
            gv = env.get(g.pred_id)
            if gv is not None and bool(gv) != g.expected_truth:
                active = False
                break

        op = node.op
        dt = node.dtype
        ftz = node.flags.ftz or node.flags.denorms_disabled or fn.denorms_disabled

        if op == NumOp.CONST:
            env[node.id] = node.const_int if dt.is_int else (
                _round_to_dtype(node.const_val, dt) if node.const_val is not None else 0.0
            )
            continue
        if op in (NumOp.INPUT, NumOp.LOAD):
            raw = inputs.get(node.id, 0 if dt.is_int else 0.0)
            if dt.is_int:
                if isinstance(raw, float) and math.isfinite(raw):
                    env[node.id] = _unsigned_to_signed(int(raw), dt.bitwidth)
                else:
                    env[node.id] = _safe_int(raw, dt.bitwidth)
            else:
                env[node.id] = _round_to_dtype(float(raw), dt)
            continue

        def a(i: int) -> Any:
            return env.get(node.args[i], 0 if dt.is_int else 0.0)

        if op == NumOp.BITCAST and node.args:
            dst_dt = node.target_dtype or dt
            if len(node.args) > 1:
                arg_dts = [
                    (nmap[aid].dtype if aid in nmap else NumType.I8)
                    for aid in node.args
                ]
                if (
                    dst_dt.is_int
                    and all(adt not in _NARROW_FLOAT_TYPES for adt in arg_dts)
                    and sum(adt.bitwidth for adt in arg_dts) == dst_dt.bitwidth
                ):
                    acc = 0
                    shift = 0
                    for idx_a, adt in enumerate(arg_dts):
                        av = a(idx_a)
                        if adt == NumType.BF16 and isinstance(av, float):
                            lane_bits = _float_to_bf16_bits(av) & 0xFFFF
                        else:
                            lane_bits = _operand_bits_int(av, adt.bitwidth) & ((1 << adt.bitwidth) - 1)
                        acc |= lane_bits << shift
                        shift += adt.bitwidth
                    env[node.id] = _unsigned_to_signed(acc, dst_dt.bitwidth)
                else:
                    events.append({"kind": "UNMODELED_OP", "node_id": node.id, "op": "packed_bitcast"})
                    env[node.id] = 0
                continue
            src_n = nmap.get(node.args[0])
            src_dt = src_n.dtype if src_n is not None else NumType.F32
            if src_dt in _NARROW_FLOAT_TYPES and dst_dt.is_int:
                events.append({"kind": "UNMODELED_OP", "node_id": node.id, "op": "narrow_float_to_int_bitcast"})
                env[node.id] = 0
            else:
                env[node.id] = _concrete_bitcast(a(0), src_dt, dst_dt)
            continue
        if op in (NumOp.REDUCE_SUM, NumOp.REDUCE_MAX, NumOp.REDUCE_MIN, NumOp.SHFL) and node.args:
            if node.id in xl_vals:
                env[node.id] = xl_vals[node.id]
            elif op == NumOp.REDUCE_SUM and uniform_k_lanes is not None and uniform_k_lanes >= 2 and dt.is_float:
                sv = _ftz_val(float(a(0)), dt, ftz)
                acc = 0.0
                for _ in range(uniform_k_lanes):
                    acc = _ftz_val(_round_to_dtype(acc + sv, dt), dt, ftz)
                    if math.isinf(acc) or math.isnan(acc):
                        break
                env[node.id] = acc
            else:
                env[node.id] = a(0)
            continue
        if op in (NumOp.SPLAT, NumOp.STORE):
            sv = a(0) if node.args else 0.0
            if op == NumOp.STORE and dt.is_float and isinstance(sv, int):
                src_n = nmap.get(node.args[0]) if node.args else None
                src_dt = src_n.dtype if (src_n is not None and src_n.dtype.is_int) else (
                    NumType.I64 if dt == NumType.F64 else (NumType.I16 if dt in (NumType.F16, NumType.BF16) else NumType.I32)
                )
                sv = _concrete_bitcast(sv, src_dt, dt)
            env[node.id] = sv
            continue
        if op == NumOp.ABS:
            env[node.id] = abs(_safe_int(a(0), dt.bitwidth)) if dt.is_int else abs(float(a(0)))
            continue
        if op == NumOp.NEG:
            env[node.id] = -_safe_int(a(0), dt.bitwidth) if dt.is_int else -float(a(0))
            continue
        if op == NumOp.NOT:
            if dt == NumType.I1:
                env[node.id] = not bool(a(0))
            else:
                env[node.id] = _unsigned_to_signed(~_operand_bits_int(a(0), dt.bitwidth), dt.bitwidth)
            continue
        if op == NumOp.MIN:
            if dt.is_int:
                x, y = _safe_int(a(0), dt.bitwidth), _safe_int(a(1), dt.bitwidth)
                if node.flags.unsigned:
                    ux, uy = _signed_to_unsigned(x, dt.bitwidth), _signed_to_unsigned(y, dt.bitwidth)
                    env[node.id] = _unsigned_to_signed(min(ux, uy), dt.bitwidth)
                else:
                    env[node.id] = min(x, y)
            else:
                x, y = float(a(0)), float(a(1))
                if math.isnan(x) or math.isnan(y):
                    if node.flags.propagate_nan:
                        env[node.id] = math.nan
                    else:
                        out_v = y if math.isnan(x) else x
                        env[node.id] = out_v
                        if active and not math.isnan(out_v):
                            events.append({
                                "kind": "SILENT_SATURATION_CORRUPTION",
                                "node_id": node.id,
                                "pre_sat": "NaN",
                                "sat_value": out_v,
                                "reason": "minnum_swallowed_nan",
                            })
                else:
                    env[node.id] = min(x, y)
            continue
        if op == NumOp.MAX:
            if dt.is_int:
                x, y = _safe_int(a(0), dt.bitwidth), _safe_int(a(1), dt.bitwidth)
                if node.flags.unsigned:
                    ux, uy = _signed_to_unsigned(x, dt.bitwidth), _signed_to_unsigned(y, dt.bitwidth)
                    env[node.id] = _unsigned_to_signed(max(ux, uy), dt.bitwidth)
                else:
                    env[node.id] = max(x, y)
            else:
                x, y = float(a(0)), float(a(1))
                if math.isnan(x) or math.isnan(y):
                    if node.flags.propagate_nan:
                        env[node.id] = math.nan
                    else:
                        out_v = y if math.isnan(x) else x
                        env[node.id] = out_v
                        if active and not math.isnan(out_v):
                            events.append({
                                "kind": "SILENT_SATURATION_CORRUPTION",
                                "node_id": node.id,
                                "pre_sat": "NaN",
                                "sat_value": out_v,
                                "reason": "maxnum_swallowed_nan",
                            })
                else:
                    env[node.id] = max(x, y)
            continue
        if op in (NumOp.ADD, NumOp.SUB, NumOp.MUL):
            env[node.id] = _ieee_arith_concrete(
                op,
                (float(a(0)), float(a(1))),
                dt,
                rounding=node.flags.rounding,
                ftz=ftz,
                sat=node.flags.satfinite,
            )
            continue
        if op == NumOp.FMA:
            env[node.id] = _ieee_arith_concrete(
                op,
                (float(a(0)), float(a(1)), float(a(2))),
                dt,
                rounding=node.flags.rounding,
                ftz=ftz,
                sat=node.flags.satfinite,
            )
            continue
        if op == NumOp.RCP:
            x = _ftz_val(float(a(0)), dt, ftz)
            if active and x == 0.0:
                events.append({"kind": "ZERO_DIV_OR_RCP_INF", "node_id": node.id, "arg": x})
            env[node.id] = _ieee_arith_concrete(
                NumOp.RCP, (x,), dt, rounding=node.flags.rounding, ftz=ftz, sat=node.flags.satfinite
            )
            continue
        if op == NumOp.DIV:
            x, y = _ftz_val(float(a(0)), dt, ftz), _ftz_val(float(a(1)), dt, ftz)
            if active and y == 0.0:
                events.append({"kind": "ZERO_DIV_OR_RCP_INF", "node_id": node.id, "num": x, "den": y})
            env[node.id] = _ieee_arith_concrete(
                NumOp.DIV, (x, y), dt, rounding=node.flags.rounding, ftz=ftz, sat=node.flags.satfinite
            )
            continue
        if op == NumOp.EXP:
            x = _ftz_val(float(a(0)), dt, ftz)
            if math.isnan(x):
                env[node.id] = math.nan
            elif x > 710.0:
                env[node.id] = math.inf
            elif x < -750.0:
                env[node.id] = 0.0
            else:
                try:
                    env[node.id] = _ftz_val(_round_to_dtype(math.exp(x), dt), dt, ftz)
                except OverflowError:
                    env[node.id] = math.inf
            continue
        if op == NumOp.EXP2:
            x = _ftz_val(float(a(0)), dt, ftz)
            if math.isnan(x):
                env[node.id] = math.nan
            elif x > 1024.0:
                env[node.id] = math.inf
            elif x < -1080.0:
                env[node.id] = 0.0
            else:
                try:
                    env[node.id] = _ftz_val(_round_to_dtype(2.0 ** x, dt), dt, ftz)
                except OverflowError:
                    env[node.id] = math.inf
            continue
        if op == NumOp.LOG:
            x = _ftz_val(float(a(0)), dt, ftz)
            if math.isnan(x) or x < 0.0:
                env[node.id] = math.nan
            elif x == 0.0:
                env[node.id] = -math.inf
            else:
                env[node.id] = _ftz_val(_round_to_dtype(math.log(x), dt), dt, ftz)
            continue
        if op == NumOp.LOG2:
            x = _ftz_val(float(a(0)), dt, ftz)
            if math.isnan(x) or x < 0.0:
                env[node.id] = math.nan
            elif x == 0.0:
                env[node.id] = -math.inf
            else:
                env[node.id] = _ftz_val(_round_to_dtype(math.log2(x), dt), dt, ftz)
            continue
        if op == NumOp.LOG1P:
            x = _ftz_val(float(a(0)), dt, ftz)
            env[node.id] = math.nan if (math.isnan(x) or x < -1.0) else (-math.inf if x == -1.0 else _ftz_val(_round_to_dtype(math.log1p(x), dt), dt, ftz))
            continue
        if op == NumOp.SQRT:
            x = _ftz_val(float(a(0)), dt, ftz)
            env[node.id] = _ieee_arith_concrete(
                NumOp.SQRT, (x,), dt, rounding=node.flags.rounding, ftz=ftz, sat=node.flags.satfinite
            )
            continue
        if op == NumOp.ROUND_INT:
            env[node.id] = _ieee_arith_concrete(
                NumOp.ROUND_INT, (float(a(0)),), dt, rounding=node.flags.rounding, ftz=ftz, sat=node.flags.satfinite
            )
            continue
        if op == NumOp.TESTP:
            src_n = nmap.get(node.args[0]) if node.args else None
            src_dt = src_n.dtype if src_n is not None else NumType.F32
            kind = node.meta_dict().get("testp_kind", "finite")
            env[node.id] = _testp_concrete(float(a(0)), src_dt, kind)
            continue
        if op == NumOp.RSQRT:
            x = _ftz_val(float(a(0)), dt, ftz)
            if active and x == 0.0:
                events.append({"kind": "ZERO_DIV_OR_RCP_INF", "node_id": node.id, "arg": x})
            env[node.id] = math.nan if (math.isnan(x) or x < 0.0) else (math.inf if x == 0.0 else _ftz_val(_round_to_dtype(1.0 / math.sqrt(x), dt), dt, ftz))
            continue
        if op == NumOp.ERF:
            x = float(a(0))
            env[node.id] = math.nan if math.isnan(x) else _round_to_dtype(math.erf(x), dt)
            continue
        if op == NumOp.ERFC:
            x = float(a(0))
            env[node.id] = math.nan if math.isnan(x) else _round_to_dtype(math.erfc(x), dt)
            continue
        if op == NumOp.TANH:
            x = float(a(0))
            env[node.id] = math.nan if math.isnan(x) else _round_to_dtype(math.tanh(x), dt)
            continue
        if op == NumOp.SIN:
            x = float(a(0))
            env[node.id] = math.nan if (math.isnan(x) or math.isinf(x)) else _round_to_dtype(math.sin(x), dt)
            continue
        if op == NumOp.COS:
            x = float(a(0))
            env[node.id] = math.nan if (math.isnan(x) or math.isinf(x)) else _round_to_dtype(math.cos(x), dt)
            continue
        if op == NumOp.SIGMOID:
            x = float(a(0))
            if math.isnan(x):
                env[node.id] = math.nan
            elif x < -100.0:
                env[node.id] = 0.0
            elif x > 100.0:
                env[node.id] = 1.0
            else:
                env[node.id] = _round_to_dtype(1.0 / (1.0 + math.exp(-x)), dt)
            continue
        if op in (NumOp.CAST, NumOp.SAT_CAST):
            x = float(a(0))
            tgt = node.target_dtype or dt
            if tgt == NumType.FP4_E2M1:
                code, val = _encode_e2m1_blackwell(x)
                if active and math.isnan(x):
                    events.append({
                        "kind": "SILENT_SATURATION_CORRUPTION",
                        "node_id": node.id,
                        "pre_sat": "NaN",
                        "sat_code": hex(code),
                        "sat_value": val,
                    })
                env[node.id] = val
            elif tgt in (NumType.FP8_E4M3FN, NumType.FP8_E4M3FNUZ):
                env[node.id] = _encode_fp8(x, tgt)
            elif tgt.is_int:
                src_n = nmap.get(node.args[0]) if node.args else None
                if src_n is not None and src_n.dtype.is_int:
                    iv = _safe_int(a(0), src_n.dtype.bitwidth)
                    if node.flags.unsigned and src_n.dtype.bitwidth < tgt.bitwidth:
                        iv = _signed_to_unsigned(iv, src_n.dtype.bitwidth)
                    env[node.id] = _unsigned_to_signed(iv, tgt.bitwidth)
                else:
                    env[node.id] = _fp_to_int_concrete(
                        x, tgt.bitwidth, node.flags.unsigned, node.flags.rounding
                    )
            else:
                src_n = nmap.get(node.args[0]) if node.args else None
                if src_n is not None and src_n.dtype.is_int and node.flags.unsigned:
                    iv = _signed_to_unsigned(_safe_int(a(0), src_n.dtype.bitwidth), src_n.dtype.bitwidth)
                    out_f = _ieee_round_mpfr(gmpy2.mpfr(iv), tgt, node.flags.rounding)
                elif node.flags.rounding != "rn":
                    out_f = _ieee_round_mpfr(gmpy2.mpfr(x), tgt, node.flags.rounding)
                else:
                    out_f = _round_to_dtype(x, tgt)
                out_f = _ftz_val(out_f, tgt, ftz)
                is_ptx_unit_sat = (
                    fn.backend == "ptx"
                    and node.flags.satfinite
                    and ".sat." in node.raw_inst.lower()
                    and tgt in (NumType.F16, NumType.BF16, NumType.F32, NumType.F64)
                )
                env[node.id] = _sat_unit_val(out_f, is_ptx_unit_sat)
            continue
        if op in (NumOp.SHL, NumOp.LSHR, NumOp.ASHR):
            x, sh = _operand_bits_int(a(0), dt.bitwidth), _operand_bits_int(a(1), dt.bitwidth)
            bw = dt.bitwidth
            if fn.backend != "ptx" and active and (sh < 0 or sh >= bw):
                events.append({"kind": "SHIFT_UB", "node_id": node.id, "shift": sh, "bitwidth": bw})
                env[node.id] = 0
            elif sh < 0 or sh >= bw:
                # PTX clamps shifts >= bitwidth (defined hardware semantics, not UB)
                env[node.id] = 0 if op != NumOp.ASHR else (-1 if x < 0 else 0)
            else:
                mask = (1 << bw) - 1
                if op == NumOp.SHL:
                    env[node.id] = _unsigned_to_signed((x << sh) & mask, bw)
                elif op == NumOp.LSHR:
                    env[node.id] = _unsigned_to_signed((x & mask) >> sh, bw)
                else:
                    env[node.id] = x >> sh
            continue
        if op in (NumOp.IADD, NumOp.ISUB, NumOp.IMUL, NumOp.IDIV, NumOp.AND, NumOp.OR, NumOp.XOR):
            x, y = _operand_bits_int(a(0), dt.bitwidth), _operand_bits_int(a(1), dt.bitwidth)
            bw = dt.bitwidth
            if op == NumOp.IADD:
                env[node.id] = _unsigned_to_signed(x + y, bw)
            elif op == NumOp.ISUB:
                env[node.id] = _unsigned_to_signed(x - y, bw)
            elif op == NumOp.IMUL:
                env[node.id] = _unsigned_to_signed(x * y, bw)
            elif op == NumOp.IDIV:
                int_min = -(1 << (bw - 1))
                if y == 0 or (not node.flags.unsigned and x == int_min and y == -1):
                    if active:
                        events.append({"kind": "ZERO_DIV_OR_RCP_INF", "node_id": node.id, "num": x, "den": y})
                    env[node.id] = 0
                elif node.flags.unsigned:
                    env[node.id] = _unsigned_to_signed(_signed_to_unsigned(x, bw) // _signed_to_unsigned(y, bw), bw)
                else:
                    q = abs(x) // abs(y)
                    env[node.id] = -q if ((x < 0) != (y < 0)) else q
            elif op == NumOp.AND:
                env[node.id] = x & y
            elif op == NumOp.OR:
                env[node.id] = x | y
            else:
                env[node.id] = x ^ y
            continue
        if op in (NumOp.CMP_EQ, NumOp.CMP_NE, NumOp.CMP_LT, NumOp.CMP_LE, NumOp.CMP_GT, NumOp.CMP_GE, NumOp.CMP_UNO, NumOp.CMP_ORD):
            x, y = a(0), a(1)
            lhs_n = nmap.get(node.args[0]) if node.args else None
            if lhs_n is not None and lhs_n.dtype.is_int:
                bw = lhs_n.dtype.bitwidth
                xi, yi = _safe_int(x, bw), _safe_int(y, bw)
                if node.flags.unsigned:
                    xi = _signed_to_unsigned(xi, bw)
                    yi = _signed_to_unsigned(yi, bw)
                env[node.id] = {
                    NumOp.CMP_EQ: xi == yi,
                    NumOp.CMP_NE: xi != yi,
                    NumOp.CMP_LT: xi < yi,
                    NumOp.CMP_LE: xi <= yi,
                    NumOp.CMP_GT: xi > yi,
                    NumOp.CMP_GE: xi >= yi,
                    NumOp.CMP_UNO: False,
                    NumOp.CMP_ORD: True,
                }[op]
            else:
                fx, fy = float(x), float(y)
                is_uno = math.isnan(fx) or math.isnan(fy)
                if op == NumOp.CMP_UNO:
                    env[node.id] = is_uno
                elif op == NumOp.CMP_ORD:
                    env[node.id] = not is_uno
                elif is_uno:
                    # Explicit ordered/unordered semantics for ALL float comparisons (incl. PTX setp.ne vs setp.neu!)
                    env[node.id] = bool(node.flags.unordered)
                elif op == NumOp.CMP_EQ:
                    env[node.id] = (fx == fy)
                elif op == NumOp.CMP_NE:
                    env[node.id] = (fx != fy)
                elif op == NumOp.CMP_LT:
                    env[node.id] = (fx < fy)
                elif op == NumOp.CMP_LE:
                    env[node.id] = (fx <= fy)
                elif op == NumOp.CMP_GT:
                    env[node.id] = (fx > fy)
                else:
                    env[node.id] = (fx >= fy)
            continue
        if op == NumOp.SELECT and len(node.args) >= 3:
            env[node.id] = a(1) if bool(a(0)) else a(2)
            continue
        if op == NumOp.PHI and node.args:
            idx = p_choices.get(node.id, 0)
            idx = max(0, min(idx, len(node.args) - 1))
            env[node.id] = a(idx)
            continue
        # Truly unknown op: do not fabricate 0.0
        events.append({"kind": "UNMODELED_OP", "node_id": node.id, "op": op.value})
        env[node.id] = math.nan if dt.is_float else 0

    return env, events


def eval_mpfr200(
    fn: NumFunction,
    inputs: Dict[str, Any],
    phi_choices: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Evaluate a `NumFunction` at 400-bit MPFR precision via `gmpy2` as exact reference oracle."""
    p_choices = phi_choices or {}
    with gmpy2.context(precision=400):
        env: Dict[str, Any] = {}
        for node in fn.nodes:
            op = node.op
            dt = node.dtype
            if op == NumOp.CONST:
                env[node.id] = node.const_int if dt.is_int else gmpy2.mpfr(str(node.const_val if node.const_val is not None else 0.0))
                continue
            if op in (NumOp.INPUT, NumOp.LOAD):
                raw = inputs.get(node.id, 0 if dt.is_int else 0.0)
                env[node.id] = int(raw) if dt.is_int else gmpy2.mpfr(float(raw))
                continue

            def a(i: int) -> Any:
                return env.get(node.args[i], gmpy2.mpfr(0))

            if op in (NumOp.SPLAT, NumOp.SHFL, NumOp.REDUCE_MAX, NumOp.REDUCE_MIN, NumOp.REDUCE_SUM, NumOp.STORE):
                env[node.id] = a(0) if node.args else gmpy2.mpfr(0)
            elif op == NumOp.ABS:
                env[node.id] = abs(a(0))
            elif op == NumOp.NEG:
                env[node.id] = -a(0)
            elif op == NumOp.NOT:
                if dt == NumType.I1:
                    env[node.id] = not bool(a(0))
                else:
                    env[node.id] = _unsigned_to_signed(~_operand_bits_int(a(0), dt.bitwidth), dt.bitwidth)
            elif op == NumOp.ADD:
                env[node.id] = a(0) + a(1)
            elif op == NumOp.SUB:
                env[node.id] = a(0) - a(1)
            elif op == NumOp.MUL:
                env[node.id] = a(0) * a(1)
            elif op == NumOp.FMA:
                env[node.id] = a(0) * a(1) + a(2)
            elif op == NumOp.RCP:
                x = a(0)
                env[node.id] = gmpy2.mpfr("inf") if x == 0 else (gmpy2.mpfr(1) / x)
            elif op == NumOp.DIV:
                x, y = a(0), a(1)
                env[node.id] = gmpy2.mpfr("nan") if (x == 0 and y == 0) else (gmpy2.mpfr("inf") if y == 0 else x / y)
            elif op == NumOp.EXP:
                env[node.id] = gmpy2.exp(a(0))
            elif op == NumOp.EXP2:
                env[node.id] = gmpy2.exp2(a(0))
            elif op == NumOp.LOG:
                x = a(0)
                env[node.id] = gmpy2.mpfr("nan") if x < 0 else (gmpy2.mpfr("-inf") if x == 0 else gmpy2.log(x))
            elif op == NumOp.LOG2:
                x = a(0)
                env[node.id] = gmpy2.mpfr("nan") if x < 0 else (gmpy2.mpfr("-inf") if x == 0 else gmpy2.log2(x))
            elif op == NumOp.LOG1P:
                env[node.id] = gmpy2.log1p(a(0))
            elif op == NumOp.SQRT:
                x = a(0)
                env[node.id] = gmpy2.mpfr("nan") if x < 0 else gmpy2.sqrt(x)
            elif op == NumOp.ROUND_INT:
                x = a(0)
                if gmpy2.is_nan(x) or gmpy2.is_infinite(x):
                    env[node.id] = x
                else:
                    r = (node.flags.rounding or "rn").lower()[:2]
                    if r == "rm":
                        env[node.id] = gmpy2.rint_floor(x)
                    elif r == "rp":
                        env[node.id] = gmpy2.rint_ceil(x)
                    elif r == "rz":
                        env[node.id] = gmpy2.rint_trunc(x)
                    else:
                        env[node.id] = gmpy2.rint(x)
            elif op == NumOp.TESTP:
                kind = node.meta_dict().get("testp_kind", "finite")
                env[node.id] = _testp_concrete(float(a(0)), NumType.F64, kind)
            elif op == NumOp.RSQRT:
                x = a(0)
                env[node.id] = gmpy2.mpfr("nan") if x < 0 else (gmpy2.mpfr("inf") if x == 0 else gmpy2.mpfr(1) / gmpy2.sqrt(x))
            elif op == NumOp.ERF:
                env[node.id] = gmpy2.erf(a(0))
            elif op == NumOp.ERFC:
                env[node.id] = gmpy2.erfc(a(0))
            elif op == NumOp.TANH:
                env[node.id] = gmpy2.tanh(a(0))
            elif op == NumOp.SIN:
                env[node.id] = gmpy2.sin(a(0))
            elif op == NumOp.COS:
                env[node.id] = gmpy2.cos(a(0))
            elif op == NumOp.SIGMOID:
                env[node.id] = gmpy2.mpfr(1) / (gmpy2.mpfr(1) + gmpy2.exp(-a(0)))
            elif op in (NumOp.CAST, NumOp.SAT_CAST):
                env[node.id] = a(0)
            elif op == NumOp.SELECT and len(node.args) >= 3:
                env[node.id] = a(1) if bool(a(0)) else a(2)
            elif op == NumOp.PHI and node.args:
                idx = max(0, min(p_choices.get(node.id, 0), len(node.args) - 1))
                env[node.id] = a(idx)
            elif op in (NumOp.CMP_EQ, NumOp.CMP_NE, NumOp.CMP_LT, NumOp.CMP_LE, NumOp.CMP_GT, NumOp.CMP_GE):
                x, y = a(0), a(1)
                env[node.id] = {
                    NumOp.CMP_EQ: x == y, NumOp.CMP_NE: x != y,
                    NumOp.CMP_LT: x < y, NumOp.CMP_LE: x <= y,
                    NumOp.CMP_GT: x > y, NumOp.CMP_GE: x >= y,
                }[op]
            else:
                env[node.id] = gmpy2.mpfr("nan") if dt.is_float else 0
        return env


# ---------------------------------------------------------------------------
# Per-Sort Exact Sound Threshold Tables
# ---------------------------------------------------------------------------

def _safe_rcp_range(dt: NumType) -> Tuple[float, float, float, float]:
    """Return `(lo_in, hi_in, lo_out, hi_out)` guaranteed finite & normal in `dt`."""
    if dt == NumType.F16:
        return (2.0**-6, 2.0**6, 2.0**-7, 2.0**7)
    return (2.0**-60, 2.0**60, 2.0**-61, 2.0**61)


def _safe_sqrt_range(dt: NumType) -> Tuple[float, float, float, float]:
    if dt == NumType.F16:
        return (2.0**-12, 2.0**14, 2.0**-7, 2.0**8)
    return (2.0**-100, 2.0**100, 2.0**-51, 2.0**51)


def _exp_thresholds(op: NumOp, dt: NumType, ftz: bool, approx: bool = False) -> Tuple[float, float, float, float, float, float]:
    """Return exact representable `(underflow_x, small_lo, small_hi, overflow_lo, overflow_hi, eps_tie)` per `(op, dt, ftz, approx)`.

    Soundness contract (with sound transition windows on BOTH `small` and `overflow` boundaries):
      - `x < underflow_x` => `y == 0.0` (exact)
      - `underflow_x <= x <= small_lo` => `0 <= y <= eps_tie` (or `min_normal <= y <= eps_tie` for exact non-approx FTZ `EXP2`)
      - `small_lo < x < small_hi` => `0 <= y < +inf` (transition window straddling `ln(eps_tie)` or approx `log2(eps_tie)`!)
      - `small_hi <= x <= overflow_lo` => `eps_tie < y < +inf` (strictly finite and > eps_tie)
      - `overflow_lo < x < overflow_hi` => `y > eps_tie` (transition window: allows finite OR +inf!)
      - `x >= overflow_hi` => `y == +inf` (exact)
    """
    if op == NumOp.EXP:
        if dt == NumType.F16:
            return (-9.703125 if ftz else -17.34375, -7.640625, -7.609375, 11.0859375, 11.09375, 2.0**-11)
        if dt == NumType.BF16:
            return (-87.5 if ftz else -93.0, -5.59375, -5.5, 88.5, 89.0, 2.0**-8)
        if dt == NumType.F64:
            return (-708.39642 if ftz else -745.13322, -36.74, -36.73, 709.78271, 709.78272, 2.0**-53)
        # F32 (and narrow float formats modeled in F32): ln(2^-24) = -16.63553233...
        return (-87.33655 if ftz else -103.97208, -16.64, -16.63, 88.72283, 88.72285, 2.0**-24)
    # EXP2: exact integer boundaries for exact IEEE EXP2; widened transition window under `.approx` (ex2.approx)!
    if dt == NumType.F16:
        uf, sm, ov_lo, ov_hi, eps = (-14.0 if ftz else -25.0, -11.0, 15.9921875, 16.0, 2.0**-11)
        if approx:
            return (uf, -11.0625, -10.9375, 15.9375, ov_hi, eps)
        return (uf, sm, sm, ov_lo, ov_hi, eps)
    if dt == NumType.BF16:
        uf, sm, ov_lo, ov_hi, eps = (-126.0 if ftz else -134.0, -8.0, 127.5, 128.0, 2.0**-8)
        if approx:
            return (uf, -8.0625, -7.9375, 127.0, ov_hi, eps)
        return (uf, sm, sm, ov_lo, ov_hi, eps)
    if dt == NumType.F64:
        uf, sm, ov_lo, ov_hi, eps = (-1022.0 if ftz else -1075.0, -53.0, 1023.9999999, 1024.0, 2.0**-53)
        if approx:
            return (uf, -53.01, -52.99, 1023.99, ov_hi, eps)
        return (uf, sm, sm, ov_lo, ov_hi, eps)
    uf, sm, ov_lo, ov_hi, eps = (-126.0 if ftz else -150.0, -24.0, 127.99999, 128.0, 2.0**-24)
    if approx:
        return (uf, -24.01, -23.99, 127.99, ov_hi, eps)
    return (uf, sm, sm, ov_lo, ov_hi, eps)


def _erf_tanh_thresholds(op: NumOp, dt: NumType) -> Tuple[float, float]:
    """Return sound `(strict_interior, sat_exact)` per `(op, dt)` accounting for >=4-ulp libdevice/libm error:
      - `|x| <= strict_interior` => `-1 < y < 1` (strictly interior even under 2-ulp libdevice/libm error!)
      - `|x| >= sat_exact` => `y == +-1` (for non-approx; exact IEEE saturation in `dt`)
      - `strict_interior < |x| < sat_exact` => `-1 <= y <= 1` (sound transition window!)
    """
    if op == NumOp.ERF:
        if dt == NumType.BF16:
            return (1.5, 2.21875)   # erfc(1.5) ~ 0.0339 >> 4*2^-8; exact bf16 sat at 2.203125
        if dt == NumType.F16:
            return (2.0, 2.61)      # erfc(2.0) ~ 4.68e-3 >> 4*2^-11; exact f16 sat at 2.5957
        if dt == NumType.F64:
            return (5.5, 5.95)      # erfc(5.5) ~ 7.36e-15 >> 4*2^-53; exact f64 sat at ~5.9228
        return (3.5, 3.94)          # erfc(3.5) ~ 7.43e-7 = 12.5 ulp (safe for 2-ulp CUDA erff!)
    # TANH
    if dt == NumType.BF16:
        return (2.25, 3.50)         # 1-tanh(2.25) ~ 0.022 >> 4*2^-8; exact bf16 sat at 3.46875
    if dt == NumType.F16:
        return (3.25, 4.53)         # 1-tanh(3.25) ~ 3.0e-3 >> 4*2^-11; exact f16 sat at 4.5117
    if dt == NumType.F64:
        return (17.5, 19.10)        # 1-tanh(17.5) ~ 1.26e-15 >> 4*2^-53; exact f64 sat at ~19.07
    return (7.5, 9.04)              # 1-tanh(7.5) ~ 6.12e-7 = 10.3 ulp (safe for 2-ulp CUDA tanhf!)


# ---------------------------------------------------------------------------
# Z3 SMT Encoder (`QF_FP` + `QF_BV`)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SMTCheckResult:
    property_name: str
    function_name: str
    status: str  # SAT, UNSAT, UNKNOWN
    elapsed_ms: float
    severity: str  # P0_FINITE_NORMAL_INPUT, P1_EXTREME_FINITE_OR_SUBNORMAL, P2_CALLER_CONTRACT_VIOLATION, SAFE
    witness_inputs: Dict[str, Any] = field(default_factory=dict)
    witness_hex: Dict[str, str] = field(default_factory=dict)
    observed_output: Optional[Any] = None
    mpfr_reference: Optional[str] = None
    mpfr_rel_err: Optional[float] = None
    target_node_id: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "property_name": self.property_name,
            "function_name": self.function_name,
            "status": self.status,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "severity": self.severity,
            "witness_inputs": self.witness_inputs,
            "witness_hex": self.witness_hex,
            "observed_output": self.observed_output,
            "mpfr_reference": self.mpfr_reference,
            "mpfr_rel_err": self.mpfr_rel_err,
            "target_node_id": self.target_node_id,
            "details": self.details,
        }


def _z3_sort(dt: NumType) -> Any:
    if dt == NumType.F64:
        return z3.Float64()
    if dt == NumType.F32:
        return z3.Float32()
    if dt == NumType.F16:
        return z3.Float16()
    if dt == NumType.BF16:
        return z3.FPSort(8, 8)
    if dt in (NumType.FP8_E4M3FN, NumType.FP8_E4M3FNUZ, NumType.FP8_E5M2, NumType.FP4_E2M1, NumType.E8M0):
        return z3.Float32()
    if dt == NumType.I64:
        return z3.BitVecSort(64)
    if dt == NumType.I32:
        return z3.BitVecSort(32)
    if dt == NumType.I16:
        return z3.BitVecSort(16)
    if dt == NumType.I8:
        return z3.BitVecSort(8)
    if dt == NumType.I1:
        return z3.BoolSort()
    return z3.Float32()


def _z3_fp_ftz(expr: Any, dt: NumType, ftz: bool) -> Any:
    if not ftz or not dt.is_float or not z3.is_fp(expr):
        return expr
    s = expr.sort()
    min_norm = z3.FPVal(format_min_normal(dt.value), s)
    return z3.If(
        z3.And(z3.Not(z3.fpIsZero(expr)), z3.Not(z3.fpIsNaN(expr)), z3.fpLT(z3.fpAbs(expr), min_norm)),
        z3.If(z3.fpIsNegative(expr), z3.fpZero(s, True), z3.fpZero(s, False)),
        expr,
    )


def _z3_extract_fp_value(model: z3.ModelRef, var: Any, dt: NumType) -> Tuple[Any, str]:
    ev = model.eval(var, model_completion=True)
    if dt.is_int:
        if z3.is_bool(ev):
            iv = 1 if z3.is_true(ev) else 0
            return iv, hex(iv)
        iv = ev.as_signed_long() if hasattr(ev, "as_signed_long") else 0
        return iv, hex(iv & ((1 << dt.bitwidth) - 1))
    if z3.is_fp(ev):
        s = ev.sort()
        bv = model.eval(z3.fpToIEEEBV(ev), model_completion=True)
        bits = bv.as_long()
        if s == z3.Float64():
            fv = struct.unpack("<d", struct.pack("<Q", bits))[0]
            return fv, f"0x{bits:016x}"
        if s == z3.Float32():
            fv = struct.unpack("<f", struct.pack("<I", bits))[0]
            return fv, f"0x{bits:08x}"
        if s == z3.Float16():
            fv = struct.unpack("<e", struct.pack("<H", bits))[0]
            return fv, f"0x{bits:04x}"
        if dt == NumType.BF16:
            fv = struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]
            return fv, f"0x{bits & 0xFFFF:04x}"
    return 0.0, "0x00000000"


_STD_FLOAT_BIT_LOAD_TYPES = frozenset({NumType.F16, NumType.BF16, NumType.F32, NumType.F64})


def _infer_float_bit_load_types(fn: NumFunction) -> Dict[str, str]:
    """Infer exact standard IEEE float bit-layout for untyped integer LOADs (`b16`/`b32`/`b64`).

    Soundness contract (v3.2):
    - Applies ONLY to `NumOp.LOAD` nodes with integer bit-storage types `I16`, `I32`, or `I64`
      (never `NumOp.INPUT`, never `truncated_cone_input`).
    - NEVER constrains loads whose `BITCAST` target is a narrow packed float format
      (`FP8_E4M3FN`, `FP8_E4M3FNUZ`, `FP8_E5M2`, `FP4_E2M1`, `E8M0`).
    - NEVER constrains loads that have ANY pure integer arithmetic/bitwise/compare/cast user
      or appear as non-value operands (lane/delta/clamp/membermask of `SHFL`, shift amount of
      `LSHR`, or non-value operand of `STORE`).
    - NEVER constrains loads bitcast to conflicting float formats on the same bit range.
    - Supports two exact PTX/Triton patterns:
      1. Scalar bit-typed load (`I16 -> F16/BF16`, `I32 -> F32`, `I64 -> F64`), allowing
         passthrough value-only `SHFL`, value-only `STORE`, or non-narrow multi-arg `BITCAST`
         packs alongside the direct `BITCAST -> float` user(s).
      2. Packed 2-lane `mov` unpack from `LOAD I32` where EVERY user is `CAST(I16)` (low 16),
         `LSHR(node, 16) -> CAST(I16)` (high 16), or value-only `STORE`. Low and high halves
         are tracked INDEPENDENTLY (`f16_lo`, `f16_hi`, `bf16_lo`, `bf16_hi`, `f16x2`, `bf16x2`,
         `f16_lo+bf16_hi`, `bf16_lo+f16_hi`) so an unused/integer half is NEVER constrained!
    """
    nmap = fn.node_map()
    users_by_id: Dict[str, List[NumNode]] = {}
    for n in fn.nodes:
        for aid in n.args:
            users_by_id.setdefault(aid, []).append(n)

    def _is_value_only_shfl(u: NumNode, cur_id: str) -> bool:
        return bool(u.args) and u.args[0] == cur_id and (cur_id not in u.args[1:])

    def _is_value_only_store(u: NumNode, cur_id: str) -> bool:
        return len(u.args) == 1 and u.args[0] == cur_id

    def _is_pure_passthrough_pack(pack_node: NumNode) -> bool:
        """True iff a multi-arg integer BITCAST pack only feeds value-only STORE/SHFL."""
        if pack_node.op != NumOp.BITCAST or len(pack_node.args) <= 1 or not pack_node.dtype.is_int:
            return False
        for aid in pack_node.args:
            an = nmap.get(aid)
            if an is not None and an.dtype in _NARROW_FLOAT_TYPES:
                return False
        stack: List[Tuple[str, NumNode]] = [(pack_node.id, u) for u in users_by_id.get(pack_node.id, ())]
        seen: Set[Tuple[str, str]] = set()
        while stack:
            cur_id, cur = stack.pop()
            key = (cur_id, cur.id)
            if key in seen:
                continue
            seen.add(key)
            if cur.op == NumOp.STORE and _is_value_only_store(cur, cur_id):
                continue
            if cur.op == NumOp.SHFL and cur.dtype.is_int and _is_value_only_shfl(cur, cur_id):
                stack.extend((cur.id, nu) for nu in users_by_id.get(cur.id, ()))
                continue
            return False
        return True

    def _check_scalar_chain(root_id: str, start_users: List[NumNode], src_bw: int) -> Optional[str]:
        found_ft: Optional[NumType] = None
        stack: List[Tuple[str, NumNode]] = [(root_id, u) for u in start_users]
        seen: Set[Tuple[str, str]] = set()
        while stack:
            cur_id, u = stack.pop()
            key = (cur_id, u.id)
            if key in seen:
                continue
            seen.add(key)
            if u.op == NumOp.BITCAST:
                tgt = u.target_dtype or u.dtype
                if len(u.args) == 1 and u.args[0] == cur_id:
                    if tgt in _NARROW_FLOAT_TYPES:
                        return None
                    if tgt in _STD_FLOAT_BIT_LOAD_TYPES and tgt.bitwidth == src_bw:
                        if found_ft is not None and found_ft != tgt:
                            return None
                        found_ft = tgt
                        continue
                    return None
                if _is_pure_passthrough_pack(u):
                    continue
                return None
            if (
                u.op == NumOp.SHFL
                and u.dtype.is_int
                and u.dtype.bitwidth == src_bw
                and _is_value_only_shfl(u, cur_id)
            ):
                u_users = users_by_id.get(u.id, [])
                if not u_users:
                    return None
                stack.extend((u.id, nu) for nu in u_users)
                continue
            if u.op == NumOp.STORE and _is_value_only_store(u, cur_id):
                continue
            # Any other op or non-value operand position disqualifies scalar inference.
            return None
        return found_ft.value if found_ft is not None else None

    def _check_unpack_2x16(root_id: str, start_users: List[NumNode]) -> Optional[str]:
        """Match `LOAD I32` -> independent low `CAST(I16)` / high `LSHR(root, 16) -> CAST(I16)` -> `BITCAST(F16|BF16)`."""
        lo_ft: Optional[NumType] = None
        hi_ft: Optional[NumType] = None
        for u in start_users:
            if (
                u.op == NumOp.CAST
                and (u.target_dtype or u.dtype) == NumType.I16
                and len(u.args) == 1
                and u.args[0] == root_id
            ):
                cast_users = users_by_id.get(u.id, [])
                if not cast_users:
                    return None
                ft_str = _check_scalar_chain(u.id, cast_users, 16)
                if ft_str not in (NumType.F16.value, NumType.BF16.value):
                    return None
                ft = NumType(ft_str)
                if lo_ft is not None and lo_ft != ft:
                    return None
                lo_ft = ft
            elif (
                u.op == NumOp.LSHR
                and len(u.args) >= 2
                and u.args[0] == root_id
                and u.args[1] != root_id
            ):
                sh_n = nmap.get(u.args[1])
                if sh_n is None or sh_n.op != NumOp.CONST or sh_n.const_int != 16:
                    return None
                shr_users = users_by_id.get(u.id, [])
                if not shr_users:
                    return None
                for cu in shr_users:
                    if (
                        cu.op != NumOp.CAST
                        or (cu.target_dtype or cu.dtype) != NumType.I16
                        or len(cu.args) != 1
                        or cu.args[0] != u.id
                    ):
                        return None
                    cu_users = users_by_id.get(cu.id, [])
                    if not cu_users:
                        return None
                    ft_str = _check_scalar_chain(cu.id, cu_users, 16)
                    if ft_str not in (NumType.F16.value, NumType.BF16.value):
                        return None
                    ft = NumType(ft_str)
                    if hi_ft is not None and hi_ft != ft:
                        return None
                    hi_ft = ft
            elif u.op == NumOp.STORE and _is_value_only_store(u, root_id):
                continue
            else:
                return None

        if lo_ft is not None and hi_ft is not None:
            if lo_ft == hi_ft:
                return "f16x2" if lo_ft == NumType.F16 else "bf16x2"
            return f"{lo_ft.value}_lo+{hi_ft.value}_hi"
        if lo_ft is not None:
            return f"{lo_ft.value}_lo"
        if hi_ft is not None:
            return f"{hi_ft.value}_hi"
        return None

    inferred: Dict[str, str] = {}
    for node in fn.nodes:
        if node.op != NumOp.LOAD or node.flags.truncated_cone_input:
            continue
        if node.dtype not in (NumType.I16, NumType.I32, NumType.I64):
            continue
        direct_users = users_by_id.get(node.id, [])
        if not direct_users:
            continue
        tag = _check_scalar_chain(node.id, direct_users, node.dtype.bitwidth)
        if tag is None and node.dtype == NumType.I32:
            tag = _check_unpack_2x16(node.id, direct_users)
        if tag is not None:
            inferred[node.id] = tag
    return inferred


def _encode_function_to_z3(
    fn: NumFunction,
    solver: z3.Solver,
    prefix: str = "",
    shared_inputs: Optional[Dict[str, Any]] = None,
    assume_finite_inputs: bool = True,
    input_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    allow_neginf_inputs: Optional[Sequence[str]] = None,
    use_sound_div_sqrt_abstraction: bool = True,
    allow_raw_bit_nan: bool = False,
    _pre_slice_inferred_finite_loads: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Tuple[Any, NumType]], Dict[str, Any], Dict[str, Any]]:
    """Lower a `NumFunction` into Z3 expressions.

    Soundness invariant (B2): `_encode_function_to_z3` NEVER runs `_infer_float_bit_load_types`
    on its own — callers (like `verify_property_smt` or `verify_orig_vs_patched_ir`) must compute
    and pass `_pre_slice_inferred_finite_loads` on the UN-SLICED function so direct callers on
    sliced functions can never drop an integer user and over-constrain a load.

    Returns `(zenv, in_vars, guard_exprs, enc_meta)` where `enc_meta` contains:
      - `phi_vars`: mapping `phi_node_id -> list[z3.Bool]` for exact replay of PHI edge choices
      - `has_unmodeled_ops`: True if any `UNKNOWN` op was lowered to a fresh unconstrained variable
      - `has_truncated_inputs`: True if `extract_cone` truncated internal dependencies
      - `inferred_finite_bit_loads`: mapping `load_node_id -> inferred_float_layout` when applied
    """
    zenv: Dict[str, Any] = {}
    in_vars: Dict[str, Tuple[Any, NumType]] = {}
    guard_exprs: Dict[str, Any] = {}
    phi_vars: Dict[str, List[Any]] = {}
    cross_lane_vars: Dict[str, Tuple[Any, NumType, NumOp, str]] = {}
    unmodeled_node_ids: Set[str] = set()
    has_unmodeled_ops = False
    has_truncated_inputs = False
    rne = z3.RNE()
    bounds = input_bounds or {}
    neginf_set = set(allow_neginf_inputs or ())
    nmap = fn.node_map()
    if assume_finite_inputs and not allow_raw_bit_nan and _pre_slice_inferred_finite_loads:
        cand_inferred_loads = dict(_pre_slice_inferred_finite_loads)
    else:
        cand_inferred_loads = {}
    inferred_finite_bit_loads_applied: Dict[str, str] = {}

    def _z3_rm(rounding: str) -> Any:
        r = (rounding or "rn").lower()[:2]
        if r == "rp":
            return z3.RTP()
        if r == "rm":
            return z3.RTN()
        if r == "rz":
            return z3.RTZ()
        return rne

    def _z3_sat_unit(expr: Any, target_sort: Any, sat: bool) -> Any:
        if not sat:
            return expr
        z0 = z3.fpZero(target_sort, False)
        one = z3.FPVal(1.0, target_sort)
        return z3.If(
            z3.fpIsNaN(expr),
            z0,
            z3.If(z3.fpLEQ(expr, z0), z0, z3.If(z3.fpGT(expr, one), one, expr)),
        )

    def _to_fp(v: Any, target_sort: Any, unsigned: bool = False, rm: Optional[Any] = None) -> Any:
        rm_eff = rne if rm is None else rm
        if not z3.is_fp_sort(target_sort):
            target_sort = z3.Float32()
        if z3.is_fp(v):
            if v.sort() == target_sort:
                return v
            return z3.fpToFP(rm_eff, v, target_sort)
        if z3.is_bv(v):
            return z3.fpUnsignedToFP(rm_eff, v, target_sort) if unsigned else z3.fpSignedToFP(rm_eff, v, target_sort)
        if z3.is_bool(v):
            return z3.If(v, z3.FPVal(1.0, target_sort), z3.FPVal(0.0, target_sort))
        return z3.FPVal(0.0, target_sort)

    def _to_bv(v: Any, bw: int, unsigned: bool = False) -> Any:
        if z3.is_bv(v):
            cur = v.size()
            if cur == bw:
                return v
            return (z3.ZeroExt(bw - cur, v) if unsigned else z3.SignExt(bw - cur, v)) if cur < bw else z3.Extract(bw - 1, 0, v)
        if z3.is_bool(v):
            return z3.If(v, z3.BitVecVal(1, bw), z3.BitVecVal(0, bw))
        if z3.is_fp(v):
            # X3: non-CAST bitwise/integer consumption of a float register (e.g. PTX mov.b32)
            # reinterprets raw IEEE-754 bits rather than performing float-to-int value conversion!
            return _to_bv(z3.fpToIEEEBV(v), bw, unsigned=unsigned)
        return z3.BitVecVal(0, bw)

    def _fp_to_int_z3(v: Any, bw: int, unsigned: bool = False, rounding: str = "rz") -> Any:
        if not z3.is_fp(v):
            return _to_bv(v, bw, unsigned=unsigned)
        rm = {
            "rn": z3.RNE(),
            "rz": z3.RTZ(),
            "rm": z3.RTN(),
            "rp": z3.RTP(),
        }.get((rounding or "rz").lower()[:2], z3.RTZ())
        x_fp = z3.fpToFP(z3.RNE(), v, z3.Float32()) if v.sort() == z3.Float16() else v
        s_fp = x_fp.sort()
        xr = z3.fpRoundToIntegral(rm, x_fp)
        zero_bv = z3.BitVecVal(0, bw)
        if unsigned:
            max_u = z3.BitVecVal((1 << bw) - 1, bw)
            hi_bound = z3.FPVal(float(1 << bw), s_fp)
            return z3.If(
                z3.fpIsNaN(x_fp),
                zero_bv,
                z3.If(
                    z3.fpLT(xr, z3.FPVal(0.0, s_fp)),
                    zero_bv,
                    z3.If(
                        z3.fpGEQ(xr, hi_bound),
                        max_u,
                        z3.fpToUBV(rm, xr, z3.BitVecSort(bw)),
                    ),
                ),
            )
        min_s = z3.BitVecVal(-(1 << (bw - 1)), bw)
        max_s = z3.BitVecVal((1 << (bw - 1)) - 1, bw)
        lo_bound = z3.FPVal(float(-(1 << (bw - 1))), s_fp)
        hi_bound = z3.FPVal(float(1 << (bw - 1)), s_fp)
        return z3.If(
            z3.fpIsNaN(x_fp),
            zero_bv,
            z3.If(
                z3.fpLEQ(xr, lo_bound),
                min_s,
                z3.If(
                    z3.fpGEQ(xr, hi_bound),
                    max_s,
                    z3.fpToSBV(rm, xr, z3.BitVecSort(bw)),
                ),
            ),
        )

    for node in fn.nodes:
        if node.path_preds:
            g_list = []
            for g in node.path_preds:
                ge = zenv.get(g.pred_id)
                if ge is not None and z3.is_bool(ge):
                    g_list.append(ge if g.expected_truth else z3.Not(ge))
            guard_exprs[node.id] = z3.And(*g_list) if g_list else z3.BoolVal(True)
        else:
            guard_exprs[node.id] = z3.BoolVal(True)

        op = node.op
        dt = node.dtype
        sort = _z3_sort(dt)
        ftz = node.flags.ftz or node.flags.denorms_disabled or fn.denorms_disabled

        if op == NumOp.CONST:
            if dt == NumType.I1:
                zenv[node.id] = z3.BoolVal(bool(node.const_int))
            elif dt.is_int:
                zenv[node.id] = z3.BitVecVal(int(node.const_int or 0), dt.bitwidth)
            else:
                v = node.const_val if node.const_val is not None else 0.0
                if math.isnan(v):
                    zenv[node.id] = z3.fpNaN(sort)
                elif math.isinf(v):
                    zenv[node.id] = z3.fpPlusInfinity(sort) if v > 0 else z3.fpMinusInfinity(sort)
                else:
                    zenv[node.id] = z3.FPVal(float(v), sort)
            continue

        if op in (NumOp.INPUT, NumOp.LOAD):
            if node.flags.truncated_cone_input:
                has_truncated_inputs = True
            if shared_inputs and node.id in shared_inputs:
                var = shared_inputs[node.id]
            else:
                vname = f"{prefix}{node.id}"
                if dt == NumType.I1:
                    var = z3.Bool(vname)
                elif dt.is_int:
                    var = z3.BitVec(vname, dt.bitwidth)
                else:
                    var = z3.FP(vname, sort)
            zenv[node.id] = var
            in_vars[node.id] = (var, dt)

            if dt.is_float and z3.is_fp(var):
                # Exact narrow-format code-point constraints!
                if dt == NumType.E8M0 and not node.flags.truncated_cone_input:
                    # Exact 255 finite E8M0 code points: 2^-127 (0x00400000) or 2^(e-127) for 1 <= e <= 254
                    bv_e8 = z3.fpToIEEEBV(var)
                    sign_b = z3.Extract(31, 31, bv_e8)
                    exp_b = z3.Extract(30, 23, bv_e8)
                    mant_b = z3.Extract(22, 0, bv_e8)
                    solver.add(z3.Or(
                        bv_e8 == z3.BitVecVal(0x00400000, 32),
                        z3.And(
                            sign_b == z3.BitVecVal(0, 1),
                            mant_b == z3.BitVecVal(0, 23),
                            z3.UGE(exp_b, z3.BitVecVal(1, 8)),
                            z3.ULE(exp_b, z3.BitVecVal(254, 8)),
                        ),
                    ))
                elif dt == NumType.FP8_E4M3FN and not node.flags.truncated_cone_input:
                    solver.add(
                        z3.Not(z3.fpIsNaN(var)),
                        z3.Not(z3.fpIsInf(var)),
                        z3.fpGEQ(var, z3.FPVal(-448.0, sort)),
                        z3.fpLEQ(var, z3.FPVal(448.0, sort)),
                    )
                elif dt == NumType.FP8_E4M3FNUZ and not node.flags.truncated_cone_input:
                    solver.add(
                        z3.Not(z3.fpIsNaN(var)),
                        z3.Not(z3.fpIsInf(var)),
                        z3.fpGEQ(var, z3.FPVal(-240.0, sort)),
                        z3.fpLEQ(var, z3.FPVal(240.0, sort)),
                    )
                elif dt == NumType.FP4_E2M1 and not node.flags.truncated_cone_input:
                    e2m1_vals = (-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
                    solver.add(z3.Or(*[z3.fpEQ(var, z3.FPVal(v, sort)) for v in e2m1_vals]))

                if node.id in bounds:
                    lo, hi = bounds[node.id]
                    allow_ni = (node.id in neginf_set) or (math.isinf(lo) and lo < 0)
                    if allow_ni:
                        is_ni = z3.And(z3.fpIsInf(var), z3.fpIsNegative(var))
                        solver.add(z3.Not(z3.fpIsNaN(var)))
                        solver.add(z3.Not(z3.And(z3.fpIsInf(var), z3.Not(z3.fpIsNegative(var)))))
                        if math.isfinite(lo):
                            solver.add(z3.Implies(z3.Not(is_ni), z3.fpGEQ(var, z3.FPVal(lo, sort))))
                        if math.isfinite(hi):
                            solver.add(z3.Implies(z3.Not(is_ni), z3.fpLEQ(var, z3.FPVal(hi, sort))))
                    else:
                        solver.add(z3.Not(z3.fpIsNaN(var)), z3.Not(z3.fpIsInf(var)))
                        if math.isfinite(lo):
                            solver.add(z3.fpGEQ(var, z3.FPVal(lo, sort)))
                        if math.isfinite(hi):
                            solver.add(z3.fpLEQ(var, z3.FPVal(hi, sort)))
                elif assume_finite_inputs and not node.flags.truncated_cone_input:
                    if node.id in neginf_set:
                        solver.add(z3.Not(z3.fpIsNaN(var)))
                        solver.add(z3.Not(z3.And(z3.fpIsInf(var), z3.Not(z3.fpIsNegative(var)))))
                    else:
                        solver.add(z3.Not(z3.fpIsNaN(var)), z3.Not(z3.fpIsInf(var)))
            elif dt.is_int and z3.is_bv(var):
                md_b = node.meta_dict()
                eff_int_bounds: Optional[Tuple[float, float]] = bounds.get(node.id)
                if eff_int_bounds is None and "range_lo" in md_b and "range_hi" in md_b:
                    try:
                        eff_int_bounds = (float(int(md_b["range_lo"])), float(int(md_b["range_hi"])))
                    except ValueError:
                        eff_int_bounds = None
                if eff_int_bounds is not None:
                    lo_f, hi_f = eff_int_bounds
                    bw = var.size()
                    s_min = -(1 << (bw - 1))
                    s_max = (1 << (bw - 1)) - 1
                    u_max = (1 << bw) - 1
                    # Signless IR monotone union Or(S, U) over signed [s_min, s_max] and unsigned [0, u_max] (P5-1):
                    # widening [lo, hi] ALWAYS monotonically widens the encoded bitvector domain!
                    if math.isnan(lo_f) or math.isnan(hi_f) or lo_f > hi_f:
                        solver.add(z3.BoolVal(False))
                    else:
                        lo_int = int(math.ceil(lo_f)) if math.isfinite(lo_f) else (u_max + 1 if lo_f > 0 else None)
                        hi_int = int(math.floor(hi_f)) if math.isfinite(hi_f) else (s_min - 1 if hi_f < 0 else None)
                        if lo_int is not None and hi_int is not None and lo_int > hi_int:
                            solver.add(z3.BoolVal(False))
                        else:
                            # Signed intersection S = [lo, hi] ∩ [s_min, s_max]
                            s_lo = max(s_min, lo_int) if lo_int is not None else s_min
                            s_hi = min(s_max, hi_int) if hi_int is not None else s_max
                            s_cond: Optional[Any] = None
                            s_is_all = False
                            if s_lo <= s_hi:
                                if s_lo <= s_min and s_hi >= s_max:
                                    s_is_all = True
                                else:
                                    sp: List[Any] = []
                                    if s_lo > s_min:
                                        sp.append(var >= z3.BitVecVal(s_lo, bw))
                                    if s_hi < s_max:
                                        sp.append(var <= z3.BitVecVal(s_hi, bw))
                                    s_cond = z3.And(*sp) if len(sp) > 1 else sp[0]

                            # Unsigned intersection U = [lo, hi] ∩ [0, u_max]
                            u_lo = max(0, lo_int) if lo_int is not None else 0
                            u_hi = min(u_max, hi_int) if hi_int is not None else u_max
                            u_cond: Optional[Any] = None
                            u_is_all = False
                            if u_lo <= u_hi:
                                if u_lo <= 0 and u_hi >= u_max:
                                    u_is_all = True
                                else:
                                    up: List[Any] = []
                                    if u_lo > 0:
                                        up.append(z3.UGE(var, z3.BitVecVal(u_lo, bw)))
                                    if u_hi < u_max:
                                        up.append(z3.ULE(var, z3.BitVecVal(u_hi, bw)))
                                    u_cond = z3.And(*up) if len(up) > 1 else up[0]

                            if s_is_all or u_is_all:
                                pass  # Full BV domain is permitted
                            elif s_cond is None and u_cond is None:
                                solver.add(z3.BoolVal(False))
                            elif s_cond is not None and u_cond is not None:
                                solver.add(z3.Or(s_cond, u_cond))
                            else:
                                solver.add(s_cond if s_cond is not None else u_cond)
                elif (
                    assume_finite_inputs
                    and not allow_raw_bit_nan
                    and not node.flags.truncated_cone_input
                    and not (shared_inputs and node.id in shared_inputs)
                    and node.id in cand_inferred_loads
                    and z3.is_bv(var)
                ):
                    fl_tag = cand_inferred_loads[node.id]
                    bw = var.size()
                    allow_ni = node.id in neginf_set

                    def _bv_lane_ok(lane_bv: Any, exp_hi: int, exp_lo: int, exp_all_ones: int, neginf_bits: int) -> Any:
                        is_fin = z3.Extract(exp_hi, exp_lo, lane_bv) != z3.BitVecVal(exp_all_ones, exp_hi - exp_lo + 1)
                        if allow_ni:
                            return z3.Or(is_fin, lane_bv == z3.BitVecVal(neginf_bits, lane_bv.size()))
                        return is_fin

                    if fl_tag == NumType.F32.value and bw == 32:
                        solver.add(_bv_lane_ok(var, 30, 23, 0xFF, 0xFF800000))
                        inferred_finite_bit_loads_applied[node.id] = fl_tag
                    elif fl_tag == NumType.BF16.value and bw == 16:
                        solver.add(_bv_lane_ok(var, 14, 7, 0xFF, 0xFF80))
                        inferred_finite_bit_loads_applied[node.id] = fl_tag
                    elif fl_tag == NumType.F16.value and bw == 16:
                        solver.add(_bv_lane_ok(var, 14, 10, 0x1F, 0xFC00))
                        inferred_finite_bit_loads_applied[node.id] = fl_tag
                    elif fl_tag == NumType.F64.value and bw == 64:
                        solver.add(_bv_lane_ok(var, 62, 52, 0x7FF, 0xFFF0000000000000))
                        inferred_finite_bit_loads_applied[node.id] = fl_tag
                    elif fl_tag == "bf16x2" and bw == 32:
                        solver.add(
                            _bv_lane_ok(z3.Extract(15, 0, var), 14, 7, 0xFF, 0xFF80),
                            _bv_lane_ok(z3.Extract(31, 16, var), 14, 7, 0xFF, 0xFF80),
                        )
                        inferred_finite_bit_loads_applied[node.id] = fl_tag
                    elif fl_tag == "f16x2" and bw == 32:
                        solver.add(
                            _bv_lane_ok(z3.Extract(15, 0, var), 14, 10, 0x1F, 0xFC00),
                            _bv_lane_ok(z3.Extract(31, 16, var), 14, 10, 0x1F, 0xFC00),
                        )
                        inferred_finite_bit_loads_applied[node.id] = fl_tag
                    elif fl_tag == "bf16_lo" and bw == 32:
                        solver.add(_bv_lane_ok(z3.Extract(15, 0, var), 14, 7, 0xFF, 0xFF80))
                        inferred_finite_bit_loads_applied[node.id] = fl_tag
                    elif fl_tag == "bf16_hi" and bw == 32:
                        solver.add(_bv_lane_ok(z3.Extract(31, 16, var), 14, 7, 0xFF, 0xFF80))
                        inferred_finite_bit_loads_applied[node.id] = fl_tag
                    elif fl_tag == "f16_lo" and bw == 32:
                        solver.add(_bv_lane_ok(z3.Extract(15, 0, var), 14, 10, 0x1F, 0xFC00))
                        inferred_finite_bit_loads_applied[node.id] = fl_tag
                    elif fl_tag == "f16_hi" and bw == 32:
                        solver.add(_bv_lane_ok(z3.Extract(31, 16, var), 14, 10, 0x1F, 0xFC00))
                        inferred_finite_bit_loads_applied[node.id] = fl_tag
                    elif fl_tag == "f16_lo+bf16_hi" and bw == 32:
                        solver.add(
                            _bv_lane_ok(z3.Extract(15, 0, var), 14, 10, 0x1F, 0xFC00),
                            _bv_lane_ok(z3.Extract(31, 16, var), 14, 7, 0xFF, 0xFF80),
                        )
                        inferred_finite_bit_loads_applied[node.id] = fl_tag
                    elif fl_tag == "bf16_lo+f16_hi" and bw == 32:
                        solver.add(
                            _bv_lane_ok(z3.Extract(15, 0, var), 14, 7, 0xFF, 0xFF80),
                            _bv_lane_ok(z3.Extract(31, 16, var), 14, 10, 0x1F, 0xFC00),
                        )
                        inferred_finite_bit_loads_applied[node.id] = fl_tag
            continue

        def a(i: int) -> Any:
            return zenv[node.args[i]]

        if op == NumOp.BITCAST and node.args:
            tgt = node.target_dtype or dt
            if len(node.args) > 1:
                arg_dts = [
                    (nmap[aid].dtype if aid in nmap else NumType.I8)
                    for aid in node.args
                ]
                if (
                    tgt.is_int
                    and all(adt not in _NARROW_FLOAT_TYPES for adt in arg_dts)
                    and sum(adt.bitwidth for adt in arg_dts) == tgt.bitwidth
                ):
                    lane_bvs = []
                    pack_ok = True
                    for idx_a, adt in enumerate(arg_dts):
                        lv = a(idx_a)
                        if z3.is_fp(lv):
                            lsort = lv.sort()
                            eb_sb = (lsort.ebits(), lsort.sbits())
                            raw_bv = z3.fpToIEEEBV(lv)
                            # R5: `mov.b32 {h1, h2}` preserves arbitrary hardware NaN sign & payload
                            # (e.g. PTX 0x7FFF / 0x7FFFFFFF vs IEEE 0x7E00 / 0x7FC00000). Soundly
                            # over-approximate NaN lanes with a fresh BV constrained ONLY to valid NaN bits!
                            nan_bv = z3.BitVec(f"{prefix}{node.id}_nan_lane_{idx_a}", adt.bitwidth)
                            if adt == NumType.F16 and eb_sb == (5, 11):
                                solver.add(
                                    z3.Extract(14, 10, nan_bv) == z3.BitVecVal(0x1F, 5),
                                    z3.Extract(9, 0, nan_bv) != z3.BitVecVal(0, 10),
                                )
                                lbv = z3.If(z3.fpIsNaN(lv), nan_bv, raw_bv)
                            elif adt == NumType.BF16 and eb_sb == (8, 8):
                                solver.add(
                                    z3.Extract(14, 7, nan_bv) == z3.BitVecVal(0xFF, 8),
                                    z3.Extract(6, 0, nan_bv) != z3.BitVecVal(0, 7),
                                )
                                lbv = z3.If(z3.fpIsNaN(lv), nan_bv, raw_bv)
                            elif adt == NumType.BF16 and eb_sb == (8, 24):
                                solver.add(
                                    z3.Extract(14, 7, nan_bv) == z3.BitVecVal(0xFF, 8),
                                    z3.Extract(6, 0, nan_bv) != z3.BitVecVal(0, 7),
                                )
                                lbv = z3.If(z3.fpIsNaN(lv), nan_bv, z3.Extract(31, 16, raw_bv))
                            elif adt == NumType.F32 and eb_sb == (8, 24):
                                solver.add(
                                    z3.Extract(30, 23, nan_bv) == z3.BitVecVal(0xFF, 8),
                                    z3.Extract(22, 0, nan_bv) != z3.BitVecVal(0, 23),
                                )
                                lbv = z3.If(z3.fpIsNaN(lv), nan_bv, raw_bv)
                            elif adt == NumType.F64 and eb_sb == (11, 53):
                                solver.add(
                                    z3.Extract(62, 52, nan_bv) == z3.BitVecVal(0x7FF, 11),
                                    z3.Extract(51, 0, nan_bv) != z3.BitVecVal(0, 52),
                                )
                                lbv = z3.If(z3.fpIsNaN(lv), nan_bv, raw_bv)
                            else:
                                pack_ok = False
                                break
                        elif z3.is_bv(lv):
                            lbv = lv if lv.size() == adt.bitwidth else _to_bv(lv, adt.bitwidth)
                        else:
                            pack_ok = False
                            break
                        lane_bvs.append(lbv)
                    # PTX little-endian pack: args[0] is lowest bits, args[-1] is highest bits
                    if pack_ok and sum(b.size() for b in lane_bvs) == tgt.bitwidth:
                        zenv[node.id] = z3.Concat(*reversed(lane_bvs))
                    else:
                        has_unmodeled_ops = True
                        unmodeled_node_ids.add(node.id)
                        zenv[node.id] = z3.BitVec(f"{prefix}{node.id}_pack_unmodeled", tgt.bitwidth)
                else:
                    has_unmodeled_ops = True
                    unmodeled_node_ids.add(node.id)
                    zenv[node.id] = z3.BitVec(f"{prefix}{node.id}_pack_unmodeled", tgt.bitwidth) if tgt.is_int else z3.FP(f"{prefix}{node.id}_pack_unmodeled", _z3_sort(tgt))
                continue
            v = a(0)
            src_n = nmap.get(node.args[0])
            src_dt = src_n.dtype if src_n is not None else NumType.F32
            if src_dt in _NARROW_FLOAT_TYPES and tgt.is_int:
                # Reverse narrow float -> int bitcast: fail closed to fresh unconstrained BV (UNKNOWN)
                has_unmodeled_ops = True
                unmodeled_node_ids.add(node.id)
                zenv[node.id] = z3.BitVec(f"{prefix}{node.id}_narrow_bc_i", tgt.bitwidth)
            elif z3.is_bv(v) and tgt in _NARROW_FLOAT_TYPES:
                # Exact narrow-format bit decoding (never reinterpret byte as raw F32 bits!)
                b8 = _to_bv(v, 8)
                s32 = z3.Float32()
                if tgt == NumType.FP4_E2M1:
                    b4 = z3.Extract(3, 0, b8)
                    e2m1_lut = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
                    expr = z3.FPVal(e2m1_lut[15], s32)
                    for idx_c in range(14, -1, -1):
                        expr = z3.If(b4 == z3.BitVecVal(idx_c, 4), z3.FPVal(e2m1_lut[idx_c], s32), expr)
                    zenv[node.id] = expr
                elif tgt == NumType.E8M0:
                    expr = z3.If(
                        b8 == z3.BitVecVal(0xFF, 8),
                        z3.fpNaN(s32),
                        z3.If(
                            b8 == z3.BitVecVal(0x00, 8),
                            z3.FPVal(2.0**-127, s32),
                            z3.fpBVToFP(z3.Concat(z3.BitVecVal(0, 1), b8, z3.BitVecVal(0, 23)), s32),
                        ),
                    )
                    zenv[node.id] = expr
                elif tgt == NumType.FP8_E4M3FN:
                    y = z3.FP(f"{prefix}{node.id}_e4m3fn", s32)
                    is_neg = z3.Extract(7, 7, b8) == z3.BitVecVal(1, 1)
                    is_nan = z3.Or(b8 == z3.BitVecVal(0x7F, 8), b8 == z3.BitVecVal(0xFF, 8))
                    is_zero = z3.Or(b8 == z3.BitVecVal(0x00, 8), b8 == z3.BitVecVal(0x80, 8))
                    solver.add(z3.Implies(is_nan, z3.fpIsNaN(y)))
                    solver.add(z3.Implies(is_zero, z3.And(z3.fpIsZero(y), z3.fpIsNegative(y) == is_neg)))
                    solver.add(z3.Implies(
                        z3.And(z3.Not(is_nan), z3.Not(is_zero)),
                        z3.And(
                            z3.Not(z3.fpIsNaN(y)), z3.Not(z3.fpIsInf(y)), z3.Not(z3.fpIsZero(y)),
                            z3.fpIsNegative(y) == is_neg,
                            z3.fpGEQ(z3.fpAbs(y), z3.FPVal(2.0**-9, s32)),
                            z3.fpLEQ(z3.fpAbs(y), z3.FPVal(448.0, s32)),
                        ),
                    ))
                    zenv[node.id] = y
                elif tgt == NumType.FP8_E4M3FNUZ:
                    y = z3.FP(f"{prefix}{node.id}_e4m3fnuz", s32)
                    is_neg = z3.Extract(7, 7, b8) == z3.BitVecVal(1, 1)
                    is_nan = b8 == z3.BitVecVal(0x80, 8)
                    is_zero = b8 == z3.BitVecVal(0x00, 8)
                    solver.add(z3.Implies(is_nan, z3.fpIsNaN(y)))
                    solver.add(z3.Implies(is_zero, y == z3.fpZero(s32, False)))
                    solver.add(z3.Implies(
                        z3.And(z3.Not(is_nan), z3.Not(is_zero)),
                        z3.And(
                            z3.Not(z3.fpIsNaN(y)), z3.Not(z3.fpIsInf(y)), z3.Not(z3.fpIsZero(y)),
                            z3.fpIsNegative(y) == is_neg,
                            z3.fpGEQ(z3.fpAbs(y), z3.FPVal(2.0**-10, s32)),
                            z3.fpLEQ(z3.fpAbs(y), z3.FPVal(240.0, s32)),
                        ),
                    ))
                    zenv[node.id] = y
                else:  # FP8_E5M2
                    y = z3.FP(f"{prefix}{node.id}_e5m2", s32)
                    is_neg = z3.Extract(7, 7, b8) == z3.BitVecVal(1, 1)
                    exp5 = z3.Extract(6, 2, b8)
                    mant2 = z3.Extract(1, 0, b8)
                    is_nan = z3.And(exp5 == z3.BitVecVal(31, 5), mant2 != z3.BitVecVal(0, 2))
                    is_inf = z3.And(exp5 == z3.BitVecVal(31, 5), mant2 == z3.BitVecVal(0, 2))
                    is_zero = z3.And(exp5 == z3.BitVecVal(0, 5), mant2 == z3.BitVecVal(0, 2))
                    solver.add(z3.Implies(is_nan, z3.fpIsNaN(y)))
                    solver.add(z3.Implies(is_inf, z3.And(z3.fpIsInf(y), z3.fpIsNegative(y) == is_neg)))
                    solver.add(z3.Implies(is_zero, z3.And(z3.fpIsZero(y), z3.fpIsNegative(y) == is_neg)))
                    solver.add(z3.Implies(
                        z3.And(z3.Not(is_nan), z3.Not(is_inf), z3.Not(is_zero)),
                        z3.And(
                            z3.Not(z3.fpIsNaN(y)), z3.Not(z3.fpIsInf(y)), z3.Not(z3.fpIsZero(y)),
                            z3.fpIsNegative(y) == is_neg,
                            z3.fpGEQ(z3.fpAbs(y), z3.FPVal(2.0**-16, s32)),
                            z3.fpLEQ(z3.fpAbs(y), z3.FPVal(57344.0, s32)),
                        ),
                    ))
                    zenv[node.id] = y
            elif z3.is_fp(v) and tgt.is_int:
                bv = z3.fpToIEEEBV(v)
                zenv[node.id] = _to_bv(bv, tgt.bitwidth)
            elif z3.is_bv(v) and tgt.is_float:
                ts = _z3_sort(tgt)
                eb = ts.ebits()
                sb = ts.sbits()
                need_bits = eb + sb
                bv = _to_bv(v, need_bits)
                zenv[node.id] = z3.fpBVToFP(bv, ts)
            else:
                zenv[node.id] = v
            continue

        if op in (NumOp.REDUCE_SUM, NumOp.REDUCE_MAX, NumOp.REDUCE_MIN, NumOp.SHFL) and node.args:
            # Sound cross-lane over-approximation: independent fresh variable constrained ONLY
            # by solver-proved cross-lane invariants (never same-lane identity!).
            x = a(0)
            src_id = node.args[0]
            if dt.is_float:
                xf = _z3_fp_ftz(_to_fp(x, sort), dt, ftz)
                yv = z3.FP(f"{prefix}{node.id}_{op.value}", sort)
                zero_fp = z3.fpZero(sort, False)

                # Fail-closed solver queries over ALL valid lane inputs (never trust syntactic guesses!)
                # Include path guard ONLY when every predicate in `node.path_preds` is provably warp-uniform
                # (derived from CONST or REDUCE_MAX/REDUCE_MIN/REDUCE_SUM, never lane-local INPUT).
                def _is_warp_uniform(nid: str, depth: int = 0) -> bool:
                    if depth > 8:
                        return False
                    nd = nmap.get(nid)
                    if nd is None:
                        return False
                    if nd.op in (NumOp.CONST, NumOp.REDUCE_MAX, NumOp.REDUCE_MIN, NumOp.REDUCE_SUM):
                        return True
                    if nd.op in (NumOp.INPUT, NumOp.LOAD, NumOp.SHFL, NumOp.PHI, NumOp.UNKNOWN):
                        return False
                    return bool(nd.args) and all(_is_warp_uniform(aid, depth + 1) for aid in nd.args)

                uniform_guards = [
                    guard_exprs[node.id]
                ] if (node.path_preds and all(_is_warp_uniform(pg.pred_id) for pg in node.path_preds)) else []

                # Fast-path for trivial finite non-truncated ABS(input/load) (saves 4 Z3 calls!)
                src_node = nmap.get(src_id)
                trivial_finite_nonneg = False
                if (
                    assume_finite_inputs
                    and src_node is not None
                    and src_node.op == NumOp.ABS
                    and src_node.args
                ):
                    inner_n = nmap.get(src_node.args[0])
                    if (
                        inner_n is not None
                        and inner_n.op in (NumOp.INPUT, NumOp.LOAD)
                        and not inner_n.flags.truncated_cone_input
                        and inner_n.id not in neginf_set
                    ):
                        trivial_finite_nonneg = True

                cur_asserts = list(solver.assertions())

                def _proves_unsat(bad_cond: Any) -> bool:
                    st = z3.Solver()
                    st.set("rlimit", 10_000_000)
                    st.set("timeout", 10000)
                    st.set("random_seed", 42)
                    st.add(*cur_asserts)
                    for ug in uniform_guards:
                        st.add(ug)
                    st.add(bad_cond)
                    return st.check() == z3.unsat

                if trivial_finite_nonneg:
                    all_lanes_nonnan = True
                    all_lanes_no_posinf = True
                    all_lanes_no_neginf = True
                    all_lanes_nonneg = True
                elif op == NumOp.REDUCE_SUM:
                    # Single combined Z3 query for REDUCE_SUM: avoids 3 redundant nonlinear FP solves!
                    all_lanes_nonneg = _proves_unsat(z3.Or(z3.fpIsNaN(xf), z3.fpLT(xf, zero_fp)))
                    all_lanes_nonnan = all_lanes_nonneg
                    all_lanes_no_posinf = False
                    all_lanes_no_neginf = False
                    if not all_lanes_nonneg:
                        meta_d = dict(node.meta)
                        if isinstance(meta_d.get("lane_width"), int) and meta_d["lane_width"] > 0:
                            all_lanes_nonnan = _proves_unsat(z3.fpIsNaN(xf))
                else:
                    all_lanes_nonnan = _proves_unsat(z3.fpIsNaN(xf))
                    all_lanes_no_posinf = _proves_unsat(z3.And(z3.fpIsInf(xf), z3.Not(z3.fpIsNegative(xf))))
                    all_lanes_no_neginf = _proves_unsat(z3.And(z3.fpIsInf(xf), z3.fpIsNegative(xf)))
                    all_lanes_nonneg = all_lanes_nonnan and _proves_unsat(z3.fpLT(xf, zero_fp))

                if op == NumOp.SHFL:
                    if all_lanes_nonnan:
                        solver.add(z3.Not(z3.fpIsNaN(yv)))
                    if all_lanes_no_posinf:
                        solver.add(z3.Not(z3.And(z3.fpIsInf(yv), z3.Not(z3.fpIsNegative(yv)))))
                    if all_lanes_no_neginf:
                        solver.add(z3.Not(z3.And(z3.fpIsInf(yv), z3.fpIsNegative(yv))))
                    if all_lanes_nonneg:
                        solver.add(z3.fpGEQ(yv, zero_fp))
                elif op == NumOp.REDUCE_MAX:
                    solver.add(z3.Implies(z3.fpIsNaN(xf), z3.fpIsNaN(yv)))
                    if all_lanes_nonnan:
                        solver.add(z3.Not(z3.fpIsNaN(yv)))
                    if all_lanes_no_posinf:
                        solver.add(z3.Not(z3.And(z3.fpIsInf(yv), z3.Not(z3.fpIsNegative(yv)))))
                    if all_lanes_no_neginf:
                        solver.add(z3.Not(z3.And(z3.fpIsInf(yv), z3.fpIsNegative(yv))))
                    solver.add(z3.Implies(z3.And(z3.Not(z3.fpIsNaN(xf)), z3.Not(z3.fpIsNaN(yv))), z3.fpGEQ(yv, xf)))
                    if all_lanes_nonneg:
                        solver.add(z3.fpGEQ(yv, zero_fp))
                elif op == NumOp.REDUCE_MIN:
                    solver.add(z3.Implies(z3.fpIsNaN(xf), z3.fpIsNaN(yv)))
                    if all_lanes_nonnan:
                        solver.add(z3.Not(z3.fpIsNaN(yv)))
                    if all_lanes_no_posinf:
                        solver.add(z3.Not(z3.And(z3.fpIsInf(yv), z3.Not(z3.fpIsNegative(yv)))))
                    if all_lanes_no_neginf:
                        solver.add(z3.Not(z3.And(z3.fpIsInf(yv), z3.fpIsNegative(yv))))
                    solver.add(z3.Implies(z3.And(z3.Not(z3.fpIsNaN(xf)), z3.Not(z3.fpIsNaN(yv))), z3.fpLEQ(yv, xf)))
                    if all_lanes_nonneg:
                        solver.add(z3.fpGEQ(yv, zero_fp))
                else:  # REDUCE_SUM: arbitrary N-lane sum (may overflow to +-Inf, or cancel across lanes!)
                    solver.add(z3.Implies(z3.fpIsNaN(xf), z3.fpIsNaN(yv)))
                    if all_lanes_nonneg:
                        # Nonnegative non-NaN lanes can overflow to +Inf, NEVER produce (+Inf)+(-Inf)=NaN!
                        solver.add(z3.Not(z3.fpIsNaN(yv)))
                        solver.add(z3.fpGEQ(yv, zero_fp))
                        solver.add(z3.fpGEQ(yv, xf))
                    else:
                        meta_d = dict(node.meta)
                        lane_w = meta_d.get("lane_width")
                        if isinstance(lane_w, int) and lane_w > 0 and all_lanes_nonnan:
                            max_f = format_max_finite(dt.value)
                            safe_lane_max = max_f / (2.0 * float(lane_w))
                            if safe_lane_max > 0.0 and _proves_unsat(
                                z3.Or(z3.fpIsInf(xf), z3.fpGT(z3.fpAbs(xf), z3.FPVal(safe_lane_max, sort)))
                            ):
                                # Every partial sum of <= lane_w lanes is strictly < max_f (no +-Inf, no Inf-Inf NaN!)
                                solver.add(z3.Not(z3.fpIsNaN(yv)), z3.Not(z3.fpIsInf(yv)))
                # Propagate exact per-lane input_bounds onto SHFL / REDUCE_MAX / REDUCE_MIN (P3-1a + P4-3):
                # every lane satisfies the same input contract, preserving -Inf if src is in neginf_set!
                if op in (NumOp.SHFL, NumOp.REDUCE_MAX, NumOp.REDUCE_MIN) and src_node is not None:
                    if src_node.op in (NumOp.INPUT, NumOp.LOAD) and src_id in bounds:
                        b_lo, b_hi = bounds[src_id]
                        src_allow_ni = (src_id in neginf_set) or (math.isinf(b_lo) and b_lo < 0)
                        yv_finite_guard = (
                            z3.And(z3.Not(z3.fpIsNaN(yv)), z3.Not(z3.And(z3.fpIsInf(yv), z3.fpIsNegative(yv))))
                            if src_allow_ni
                            else z3.Not(z3.fpIsNaN(yv))
                        )
                        if math.isfinite(b_lo):
                            solver.add(z3.Implies(yv_finite_guard, z3.fpGEQ(yv, z3.FPVal(b_lo, sort))))
                        if math.isfinite(b_hi):
                            solver.add(z3.Implies(yv_finite_guard, z3.fpLEQ(yv, z3.FPVal(b_hi, sort))))
                    elif src_node.op == NumOp.ABS and src_node.args and src_node.args[0] in bounds:
                        in_id = src_node.args[0]
                        b_lo, b_hi = bounds[in_id]
                        in_allow_ni = (in_id in neginf_set) or (math.isinf(b_lo) and b_lo < 0)
                        if not in_allow_ni and math.isfinite(b_lo) and math.isfinite(b_hi):
                            abs_lo = 0.0 if (b_lo <= 0.0 <= b_hi) else min(abs(b_lo), abs(b_hi))
                            abs_hi = max(abs(b_lo), abs(b_hi))
                            solver.add(z3.Implies(
                                z3.Not(z3.fpIsNaN(yv)),
                                z3.And(z3.fpGEQ(yv, z3.FPVal(abs_lo, sort)), z3.fpLEQ(yv, z3.FPVal(abs_hi, sort))),
                            ))

                # N-4: SHFL is a raw bit move (never flushes subnormals), and PTX does not FTZ-flush F64 reductions.
                if ftz and op != NumOp.SHFL and dt != NumType.F64:
                    solver.add(z3.Not(z3.fpIsSubnormal(yv)))
                cross_lane_vars[node.id] = (yv, dt, op, src_id)
                zenv[node.id] = yv
            elif dt.is_int:
                yv = z3.BitVec(f"{prefix}{node.id}_{op.value}", dt.bitwidth)
                cross_lane_vars[node.id] = (yv, dt, op, src_id)
                zenv[node.id] = yv
            else:
                zenv[node.id] = x
            continue
        if op in (NumOp.SPLAT, NumOp.STORE):
            zenv[node.id] = a(0) if node.args else z3.FPVal(0.0, sort)
            continue
        if op == NumOp.ABS:
            if dt.is_int:
                xv = _to_bv(a(0), dt.bitwidth)
                zenv[node.id] = z3.If(xv < 0, -xv, xv)
            else:
                zenv[node.id] = z3.fpAbs(_to_fp(a(0), sort))
            continue
        if op == NumOp.NEG:
            if dt.is_int:
                zenv[node.id] = -_to_bv(a(0), dt.bitwidth)
            else:
                zenv[node.id] = z3.fpNeg(_to_fp(a(0), sort))
            continue
        if op == NumOp.NOT:
            v_not = a(0)
            if z3.is_bool(v_not):
                zenv[node.id] = z3.Not(v_not)
            elif z3.is_fp(v_not):
                zenv[node.id] = ~_to_bv(z3.fpToIEEEBV(v_not), dt.bitwidth)
            else:
                zenv[node.id] = ~_to_bv(v_not, dt.bitwidth)
            continue
        if op == NumOp.MIN:
            if dt.is_int:
                x, y = _to_bv(a(0), dt.bitwidth), _to_bv(a(1), dt.bitwidth)
                cmp = z3.ULT(x, y) if node.flags.unsigned else (x < y)
                zenv[node.id] = z3.If(cmp, x, y)
            else:
                x, y = _to_fp(a(0), sort), _to_fp(a(1), sort)
                if node.flags.propagate_nan:
                    zenv[node.id] = z3.If(z3.Or(z3.fpIsNaN(x), z3.fpIsNaN(y)), z3.fpNaN(sort), z3.fpMin(x, y))
                else:
                    zenv[node.id] = z3.fpMin(x, y)
            continue
        if op == NumOp.MAX:
            if dt.is_int:
                x, y = _to_bv(a(0), dt.bitwidth), _to_bv(a(1), dt.bitwidth)
                cmp = z3.UGT(x, y) if node.flags.unsigned else (x > y)
                zenv[node.id] = z3.If(cmp, x, y)
            else:
                x, y = _to_fp(a(0), sort), _to_fp(a(1), sort)
                if node.flags.propagate_nan:
                    zenv[node.id] = z3.If(z3.Or(z3.fpIsNaN(x), z3.fpIsNaN(y)), z3.fpNaN(sort), z3.fpMax(x, y))
                else:
                    zenv[node.id] = z3.fpMax(x, y)
            continue
        if op == NumOp.ADD:
            rm_n = _z3_rm(node.flags.rounding)
            x, y = _z3_fp_ftz(_to_fp(a(0), sort), dt, ftz), _z3_fp_ftz(_to_fp(a(1), sort), dt, ftz)
            zenv[node.id] = _z3_sat_unit(_z3_fp_ftz(z3.fpAdd(rm_n, x, y), dt, ftz), sort, node.flags.satfinite)
            continue
        if op == NumOp.SUB:
            rm_n = _z3_rm(node.flags.rounding)
            x, y = _z3_fp_ftz(_to_fp(a(0), sort), dt, ftz), _z3_fp_ftz(_to_fp(a(1), sort), dt, ftz)
            zenv[node.id] = _z3_sat_unit(_z3_fp_ftz(z3.fpSub(rm_n, x, y), dt, ftz), sort, node.flags.satfinite)
            continue
        if op == NumOp.MUL:
            rm_n = _z3_rm(node.flags.rounding)
            x, y = _z3_fp_ftz(_to_fp(a(0), sort), dt, ftz), _z3_fp_ftz(_to_fp(a(1), sort), dt, ftz)
            zenv[node.id] = _z3_sat_unit(_z3_fp_ftz(z3.fpMul(rm_n, x, y), dt, ftz), sort, node.flags.satfinite)
            continue
        if op == NumOp.FMA:
            rm_n = _z3_rm(node.flags.rounding)
            x = _z3_fp_ftz(_to_fp(a(0), sort), dt, ftz)
            y = _z3_fp_ftz(_to_fp(a(1), sort), dt, ftz)
            z = _z3_fp_ftz(_to_fp(a(2), sort), dt, ftz)
            zenv[node.id] = _z3_sat_unit(_z3_fp_ftz(z3.fpFMA(rm_n, x, y, z), dt, ftz), sort, node.flags.satfinite)
            continue
        if op == NumOp.ROUND_INT:
            rm_n = _z3_rm(node.flags.rounding)
            x = _z3_fp_ftz(_to_fp(a(0), sort), dt, ftz)
            zenv[node.id] = _z3_sat_unit(_z3_fp_ftz(z3.fpRoundToIntegral(rm_n, x), dt, ftz), sort, node.flags.satfinite)
            continue
        if op == NumOp.TESTP:
            src_n = nmap.get(node.args[0]) if node.args else None
            src_sort = _z3_sort(src_n.dtype) if (src_n is not None and src_n.dtype.is_float) else z3.Float32()
            x = _to_fp(a(0), src_sort)
            kind = node.meta_dict().get("testp_kind", "finite")
            if kind == "notanumber":
                zenv[node.id] = z3.fpIsNaN(x)
            elif kind == "number":
                zenv[node.id] = z3.Not(z3.fpIsNaN(x))
            elif kind == "infinite":
                zenv[node.id] = z3.fpIsInf(x)
            elif kind == "finite":
                zenv[node.id] = z3.And(z3.Not(z3.fpIsNaN(x)), z3.Not(z3.fpIsInf(x)))
            elif kind == "subnormal":
                zenv[node.id] = z3.fpIsSubnormal(x)
            elif kind == "normal":
                zenv[node.id] = z3.Or(z3.fpIsNormal(x), z3.fpIsZero(x))
            else:
                has_unmodeled_ops = True
                unmodeled_node_ids.add(node.id)
                zenv[node.id] = z3.Bool(f"{prefix}{node.id}_testp_unk")
            continue
        if op == NumOp.RCP:
            rm_n = _z3_rm(node.flags.rounding)
            need_exact_rcp = (node.flags.rounding != "rn") or node.flags.satfinite
            arg_n = nmap.get(node.args[0])
            if (
                not node.flags.approx
                and not need_exact_rcp
                and arg_n is not None
                and arg_n.op == NumOp.CONST
                and arg_n.const_val is not None
                and math.isfinite(arg_n.const_val)
                and arg_n.const_val != 0.0
            ):
                inv_c = _round_to_dtype(1.0 / arg_n.const_val, dt)
                zenv[node.id] = z3.FPVal(inv_c, sort)
            elif (use_sound_div_sqrt_abstraction or node.flags.approx) and not need_exact_rcp:
                x = _z3_fp_ftz(_to_fp(a(0), sort), dt, ftz)
                y = z3.FP(f"{prefix}{node.id}_rcp", sort)
                ax = z3.fpAbs(x)
                ay = z3.fpAbs(y)
                one_fp = z3.FPVal(1.0, sort)
                lo_s, hi_s, lo_r, hi_r = _safe_rcp_range(dt)
                solver.add(z3.Implies(z3.fpIsNaN(x), z3.fpIsNaN(y)))
                solver.add(z3.Implies(z3.fpIsZero(x), z3.And(z3.fpIsInf(y), z3.fpIsNegative(y) == z3.fpIsNegative(x))))
                solver.add(z3.Implies(z3.fpIsInf(x), z3.And(z3.fpIsZero(y), z3.fpIsNegative(y) == z3.fpIsNegative(x))))
                if not node.flags.approx:
                    solver.add(z3.Implies(z3.fpEQ(x, one_fp), y == one_fp))
                solver.add(z3.Implies(
                    z3.And(z3.Not(z3.fpIsNaN(x)), z3.Not(z3.fpIsZero(x)), z3.Not(z3.fpIsInf(x))),
                    z3.And(z3.Not(z3.fpIsNaN(y)), z3.fpIsNegative(y) == z3.fpIsNegative(x)),
                ))
                # Sound monotonicity/finiteness bounds (P3-3c + NB-3: dtype-aware approx slack so F16/BF16 don't round to 1.0!)
                rcp_ap_eps = (2.0**-6 if dt in (NumType.F16, NumType.BF16) else 2.0**-12) if node.flags.approx else 0.0
                one_hi_val = 1.0 + rcp_ap_eps
                solver.add(z3.Implies(
                    z3.And(z3.Not(z3.fpIsNaN(x)), z3.fpGEQ(ax, one_fp)),
                    z3.And(z3.Not(z3.fpIsNaN(y)), z3.Not(z3.fpIsInf(y)), z3.fpLEQ(ay, z3.FPVal(one_hi_val, sort))),
                ))
                solver.add(z3.Implies(
                    z3.And(z3.Not(z3.fpIsNaN(x)), z3.fpGEQ(ax, z3.FPVal(lo_s, sort))),
                    z3.And(z3.Not(z3.fpIsNaN(y)), z3.Not(z3.fpIsInf(y)), z3.fpLEQ(ay, z3.FPVal(hi_r, sort))),
                ))
                solver.add(z3.Implies(
                    z3.And(z3.Not(z3.fpIsNaN(x)), z3.Not(z3.fpIsZero(x)), z3.fpLEQ(ax, z3.FPVal(4096.0, sort))),
                    z3.fpGEQ(ay, z3.FPVal(2.0**-13, sort)),
                ))
                solver.add(z3.Implies(
                    z3.And(z3.Not(z3.fpIsNaN(x)), z3.fpGEQ(ax, z3.FPVal(lo_s, sort)), z3.fpLEQ(ax, z3.FPVal(hi_s, sort))),
                    z3.fpGEQ(ay, z3.FPVal(lo_r, sort)),
                ))
                if ftz and (dt != NumType.F64 or node.flags.approx):
                    solver.add(z3.Not(z3.fpIsSubnormal(y)))
                zenv[node.id] = y
            else:
                x = _z3_fp_ftz(_to_fp(a(0), sort), dt, ftz)
                zenv[node.id] = _z3_sat_unit(_z3_fp_ftz(z3.fpDiv(rm_n, z3.FPVal(1.0, sort), x), dt, ftz), sort, node.flags.satfinite)
            continue
        if op == NumOp.DIV:
            rm_n = _z3_rm(node.flags.rounding)
            need_exact_div = (node.flags.rounding != "rn") or node.flags.satfinite
            x, y = _z3_fp_ftz(_to_fp(a(0), sort), dt, ftz), _z3_fp_ftz(_to_fp(a(1), sort), dt, ftz)
            if (use_sound_div_sqrt_abstraction or node.flags.approx) and not need_exact_div:
                q = z3.FP(f"{prefix}{node.id}_div", sort)
                one_fp = z3.FPVal(1.0, sort)
                lo_s, hi_s, _, _ = _safe_rcp_range(dt)
                nan_cond = z3.Or(
                    z3.fpIsNaN(x), z3.fpIsNaN(y),
                    z3.And(z3.fpIsZero(x), z3.fpIsZero(y)),
                    z3.And(z3.fpIsInf(x), z3.fpIsInf(y)),
                )
                solver.add(z3.Implies(nan_cond, z3.fpIsNaN(q)))
                solver.add(z3.Implies(z3.Not(nan_cond), z3.And(
                    z3.Not(z3.fpIsNaN(q)),
                    z3.fpIsNegative(q) == (z3.fpIsNegative(x) != z3.fpIsNegative(y)),
                )))
                solver.add(z3.Implies(z3.And(z3.Not(nan_cond), z3.fpIsZero(y)), z3.fpIsInf(q)))
                solver.add(z3.Implies(z3.And(z3.Not(nan_cond), z3.fpIsZero(x)), z3.fpIsZero(q)))
                solver.add(z3.Implies(
                    z3.And(
                        z3.Not(nan_cond),
                        z3.Not(z3.fpIsInf(x)),
                        z3.fpGEQ(z3.fpAbs(y), z3.FPVal(lo_s, sort)),
                        z3.fpLEQ(z3.fpAbs(x), z3.FPVal(hi_s, sort)),
                    ),
                    z3.Not(z3.fpIsInf(q)),
                ))
                if not node.flags.approx:
                    solver.add(z3.Implies(z3.fpEQ(y, one_fp), q == x))
                zenv[node.id] = q
            else:
                zenv[node.id] = _z3_sat_unit(_z3_fp_ftz(z3.fpDiv(rm_n, x, y), dt, ftz), sort, node.flags.satfinite)
            continue
        if op == NumOp.SQRT:
            rm_n = _z3_rm(node.flags.rounding)
            need_exact_sqrt = (node.flags.rounding != "rn") or node.flags.satfinite
            x = _z3_fp_ftz(_to_fp(a(0), sort), dt, ftz)
            if (use_sound_div_sqrt_abstraction or node.flags.approx) and not need_exact_sqrt:
                y = z3.FP(f"{prefix}{node.id}_sqrt", sort)
                zero_fp = z3.fpZero(sort, False)
                lo_s, hi_s, lo_r, hi_r = _safe_sqrt_range(dt)
                solver.add(z3.Implies(z3.Or(z3.fpIsNaN(x), z3.fpLT(x, zero_fp)), z3.fpIsNaN(y)))
                solver.add(z3.Implies(z3.fpIsZero(x), z3.fpIsZero(y)))
                solver.add(z3.Implies(z3.And(z3.fpIsInf(x), z3.Not(z3.fpIsNegative(x))), z3.And(z3.fpIsInf(y), z3.Not(z3.fpIsNegative(y)))))
                solver.add(z3.Implies(
                    z3.And(z3.Not(z3.fpIsNaN(x)), z3.Not(z3.fpIsInf(x)), z3.fpGT(x, zero_fp)),
                    z3.And(z3.Not(z3.fpIsNaN(y)), z3.Not(z3.fpIsInf(y)), z3.fpGT(y, zero_fp)),
                ))
                solver.add(z3.Implies(
                    z3.And(z3.Not(z3.fpIsNaN(x)), z3.fpGEQ(x, z3.FPVal(lo_s, sort)), z3.fpLEQ(x, z3.FPVal(hi_s, sort))),
                    z3.And(z3.fpGEQ(y, z3.FPVal(lo_r, sort)), z3.fpLEQ(y, z3.FPVal(hi_r, sort))),
                ))
                zenv[node.id] = y
            else:
                zenv[node.id] = _z3_sat_unit(_z3_fp_ftz(z3.fpSqrt(rm_n, x), dt, ftz), sort, node.flags.satfinite)
            continue
        if op == NumOp.RSQRT:
            x = _z3_fp_ftz(_to_fp(a(0), sort), dt, ftz)
            if use_sound_div_sqrt_abstraction or node.flags.approx:
                y = z3.FP(f"{prefix}{node.id}_rsqrt", sort)
                zero_fp = z3.fpZero(sort, False)
                solver.add(z3.Implies(z3.Or(z3.fpIsNaN(x), z3.fpLT(x, zero_fp)), z3.fpIsNaN(y)))
                solver.add(z3.Implies(z3.fpIsZero(x), z3.And(z3.fpIsInf(y), z3.fpIsNegative(y) == z3.fpIsNegative(x))))
                solver.add(z3.Implies(
                    z3.And(z3.fpIsInf(x), z3.Not(z3.fpIsNegative(x))),
                    z3.And(z3.fpIsZero(y), z3.Not(z3.fpIsNegative(y))),
                ))
                solver.add(z3.Implies(
                    z3.And(z3.Not(z3.fpIsNaN(x)), z3.Not(z3.fpIsInf(x)), z3.fpGT(x, zero_fp)),
                    z3.And(z3.Not(z3.fpIsNaN(y)), z3.Not(z3.fpIsInf(y)), z3.fpGT(y, zero_fp)),
                ))
                zenv[node.id] = y
            else:
                zenv[node.id] = _z3_fp_ftz(z3.fpDiv(rne, z3.FPVal(1.0, sort), z3.fpSqrt(rne, x)), dt, ftz)
            continue

        # Sound per-sort IEEE-754 transcendental envelopes (with transition windows on BOTH small & overflow cuts!)
        if op in (NumOp.EXP, NumOp.EXP2):
            eff_ftz = ftz and dt != NumType.F64 and not (op == NumOp.EXP2 and dt == NumType.F16)
            x = _z3_fp_ftz(_to_fp(a(0), sort), dt, eff_ftz)
            y = z3.FP(f"{prefix}{node.id}_exp", sort)
            uf_x, sm_lo, sm_hi, ov_lo, ov_hi, eps_t = _exp_thresholds(op, dt, eff_ftz, approx=node.flags.approx)
            underflow_x = z3.FPVal(uf_x, sort)
            small_lo = z3.FPVal(sm_lo, sort)
            small_hi = z3.FPVal(sm_hi, sort)
            overflow_lo = z3.FPVal(ov_lo, sort)
            overflow_hi = z3.FPVal(ov_hi, sort)
            zero_fp = z3.fpZero(sort, False)
            one_fp = z3.FPVal(1.0, sort)
            eps_tie = z3.FPVal(eps_t, sort)
            solver.add(z3.Implies(z3.fpIsNaN(x), z3.fpIsNaN(y)))
            if not node.flags.approx:
                solver.add(z3.Implies(z3.fpIsZero(x), y == one_fp))
                solver.add(z3.Implies(z3.And(z3.Not(z3.fpIsNaN(x)), z3.fpLEQ(x, zero_fp)), z3.fpLEQ(y, one_fp)))
            else:
                exp_ap_eps = 2.0**-6 if dt in (NumType.F16, NumType.BF16) else 2.0**-10
                one_approx_hi = z3.FPVal(1.0 + exp_ap_eps, sort)
                solver.add(z3.Implies(z3.And(z3.Not(z3.fpIsNaN(x)), z3.fpLEQ(x, zero_fp)), z3.fpLEQ(y, one_approx_hi)))
            solver.add(z3.Implies(z3.And(z3.Not(z3.fpIsNaN(x)), z3.fpLT(x, underflow_x)), y == zero_fp))
            if eff_ftz and op == NumOp.EXP2 and not node.flags.approx:
                # For exact EXP2 under FTZ, underflow_x is the EXACT min-normal exponent (-14/-126/-1022):
                # x >= underflow_x guarantees 2^x >= min_normal (never subnormal, never flushed to 0!)
                min_norm_fp = z3.FPVal(format_min_normal(dt.value), sort)
                solver.add(z3.Implies(
                    z3.And(z3.fpGEQ(x, underflow_x), z3.fpLEQ(x, small_lo)),
                    z3.And(z3.Not(z3.fpIsNaN(y)), z3.fpGEQ(y, min_norm_fp), z3.fpLEQ(y, eps_tie)),
                ))
            else:
                solver.add(z3.Implies(
                    z3.And(z3.fpGEQ(x, underflow_x), z3.fpLEQ(x, small_lo)),
                    z3.And(z3.Not(z3.fpIsNaN(y)), z3.fpGEQ(y, zero_fp), z3.fpLEQ(y, eps_tie)),
                ))
            # Sound transition window (small_lo, small_hi): finite nonnegative, allows <= eps_tie OR > eps_tie!
            if sm_lo < sm_hi:
                solver.add(z3.Implies(
                    z3.And(z3.fpGT(x, small_lo), z3.fpLT(x, small_hi)),
                    z3.And(z3.Not(z3.fpIsNaN(y)), z3.Not(z3.fpIsInf(y)), z3.fpGEQ(y, zero_fp)),
                ))
                gt_small_cond = z3.fpGEQ(x, small_hi)
            else:
                gt_small_cond = z3.fpGT(x, small_hi)
            solver.add(z3.Implies(
                z3.And(gt_small_cond, z3.fpLEQ(x, overflow_lo)),
                z3.And(z3.Not(z3.fpIsNaN(y)), z3.Not(z3.fpIsInf(y)), z3.fpGT(y, eps_tie)),
            ))
            # Sound transition window (overflow_lo, overflow_hi): allows finite OR +Inf!
            solver.add(z3.Implies(
                z3.And(z3.fpGT(x, overflow_lo), z3.fpLT(x, overflow_hi)),
                z3.And(z3.Not(z3.fpIsNaN(y)), z3.Not(z3.fpIsNegative(y)), z3.fpGT(y, eps_tie)),
            ))
            if not node.flags.approx:
                solver.add(z3.Implies(z3.fpGEQ(x, overflow_hi), z3.And(z3.fpIsInf(y), z3.Not(z3.fpIsNegative(y)))))
            else:
                solver.add(z3.Implies(z3.fpGEQ(x, overflow_hi), z3.And(z3.Not(z3.fpIsNaN(y)), z3.Not(z3.fpIsNegative(y)), z3.fpGT(y, eps_tie))))
            if eff_ftz:
                solver.add(z3.Not(z3.fpIsSubnormal(y)))
            zenv[node.id] = y
            continue

        if op in (NumOp.LOG, NumOp.LOG2, NumOp.LOG1P):
            x = _z3_fp_ftz(_to_fp(a(0), sort), dt, ftz)
            y = z3.FP(f"{prefix}{node.id}_log", sort)
            zero_fp = z3.fpZero(sort, False)
            one_fp = z3.FPVal(1.0, sort)
            if op == NumOp.LOG1P:
                neg_one = z3.FPVal(-1.0, sort)
                solver.add(z3.Implies(z3.Or(z3.fpIsNaN(x), z3.fpLT(x, neg_one)), z3.fpIsNaN(y)))
                solver.add(z3.Implies(z3.fpEQ(x, neg_one), z3.And(z3.fpIsInf(y), z3.fpIsNegative(y))))
                solver.add(z3.Implies(z3.fpIsZero(x), z3.fpIsZero(y)))
                solver.add(z3.Implies(z3.And(z3.fpGT(x, zero_fp), z3.Not(z3.fpIsInf(x))), z3.And(z3.fpGT(y, zero_fp), z3.Not(z3.fpIsInf(y)))))
            else:
                two_fp = z3.FPVal(2.0, sort)
                solver.add(z3.Implies(z3.Or(z3.fpIsNaN(x), z3.fpLT(x, zero_fp)), z3.fpIsNaN(y)))
                solver.add(z3.Implies(z3.fpIsZero(x), z3.And(z3.fpIsInf(y), z3.fpIsNegative(y))))
                solver.add(z3.Implies(z3.fpEQ(x, one_fp), z3.fpIsZero(y)))
                solver.add(z3.Implies(z3.And(z3.fpGT(x, one_fp), z3.Not(z3.fpIsInf(x))), z3.And(z3.fpGT(y, zero_fp), z3.Not(z3.fpIsInf(y)))))
                solver.add(z3.Implies(z3.And(z3.fpGT(x, one_fp), z3.fpLEQ(x, two_fp)), z3.fpLEQ(y, one_fp)))
                solver.add(z3.Implies(z3.And(z3.fpGT(x, zero_fp), z3.fpLT(x, one_fp)), z3.And(z3.fpLT(y, zero_fp), z3.Not(z3.fpIsInf(y)))))
            zenv[node.id] = y
            continue

        if op in (NumOp.ERF, NumOp.TANH):
            x = _to_fp(a(0), sort)
            y = z3.FP(f"{prefix}{node.id}_{op.value}", sort)
            in_b, sat_b = _erf_tanh_thresholds(op, dt)
            # Under `.approx` (e.g. PTX `tanh.approx.f32`, rel error ~2^-11):
            # - strict interior widened conservatively to 1.0
            # - exact +-1 saturation is NOT forced (approx relative error permits 1 +- eps_approx!)
            # - outer range bound widened to |y| <= 1 + eps_approx!
            if node.flags.approx:
                in_b = min(in_b, 1.0)
            neg_sat = z3.FPVal(-sat_b, sort)
            pos_sat = z3.FPVal(sat_b, sort)
            neg_in = z3.FPVal(-in_b, sort)
            pos_in = z3.FPVal(in_b, sort)
            zero_fp = z3.fpZero(sort, False)
            neg_one = z3.FPVal(-1.0, sort)
            pos_one = z3.FPVal(1.0, sort)
            solver.add(z3.Implies(z3.fpIsNaN(x), z3.fpIsNaN(y)))
            solver.add(z3.Implies(z3.fpIsZero(x), z3.fpIsZero(y)))
            # Odd-function sign preservation (exact IEEE-754 invariant for erf and tanh)
            solver.add(z3.Implies(z3.fpGT(x, zero_fp), z3.fpGEQ(y, zero_fp)))
            solver.add(z3.Implies(z3.fpLT(x, zero_fp), z3.fpLEQ(y, zero_fp)))
            if not node.flags.approx:
                solver.add(z3.Implies(z3.And(z3.Not(z3.fpIsNaN(x)), z3.fpLEQ(x, neg_sat)), y == neg_one))
                solver.add(z3.Implies(z3.And(z3.Not(z3.fpIsNaN(x)), z3.fpGEQ(x, pos_sat)), y == pos_one))
            # Strictly interior region |x| <= in_b => -1 < y < 1
            solver.add(z3.Implies(
                z3.And(z3.fpGEQ(x, neg_in), z3.fpLEQ(x, pos_in)),
                z3.And(z3.Not(z3.fpIsNaN(y)), z3.fpGT(y, neg_one), z3.fpLT(y, pos_one)),
            ))
            # Outer range bound: [-1, 1] for exact/libm; [-(1+eps), 1+eps] under `.approx`
            if node.flags.approx:
                eps_ap = 2.0**-6 if dt in (NumType.F16, NumType.BF16) else 2.0**-9
                lo_out = z3.FPVal(-(1.0 + eps_ap), sort)
                hi_out = z3.FPVal(1.0 + eps_ap, sort)
            else:
                lo_out, hi_out = neg_one, pos_one
            solver.add(z3.Implies(
                z3.Not(z3.fpIsNaN(x)),
                z3.And(z3.Not(z3.fpIsNaN(y)), z3.fpGEQ(y, lo_out), z3.fpLEQ(y, hi_out)),
            ))
            zenv[node.id] = y
            continue

        if op == NumOp.ERFC:
            x = _to_fp(a(0), sort)
            y = z3.FP(f"{prefix}{node.id}_erfc", sort)
            zero_fp = z3.fpZero(sort, False)
            two_fp = z3.FPVal(2.0, sort)
            solver.add(z3.Implies(z3.fpIsNaN(x), z3.fpIsNaN(y)))
            solver.add(z3.Implies(
                z3.Not(z3.fpIsNaN(x)),
                z3.And(z3.Not(z3.fpIsNaN(y)), z3.Not(z3.fpIsInf(y)), z3.fpGEQ(y, zero_fp), z3.fpLEQ(y, two_fp)),
            ))
            zenv[node.id] = y
            continue

        if op in (NumOp.SIN, NumOp.COS):
            x = _to_fp(a(0), sort)
            y = z3.FP(f"{prefix}{node.id}_{op.value}", sort)
            neg_one = z3.FPVal(-1.0, sort)
            pos_one = z3.FPVal(1.0, sort)
            solver.add(z3.Implies(z3.Or(z3.fpIsNaN(x), z3.fpIsInf(x)), z3.fpIsNaN(y)))
            solver.add(z3.Implies(
                z3.And(z3.Not(z3.fpIsNaN(x)), z3.Not(z3.fpIsInf(x))),
                z3.And(z3.Not(z3.fpIsNaN(y)), z3.fpGEQ(y, neg_one), z3.fpLEQ(y, pos_one)),
            ))
            zenv[node.id] = y
            continue

        if op == NumOp.SIGMOID:
            x = _to_fp(a(0), sort)
            y = z3.FP(f"{prefix}{node.id}_sigmoid", sort)
            zero_fp = z3.fpZero(sort, False)
            half_fp = z3.FPVal(0.5, sort)
            one_fp = z3.FPVal(1.0, sort)
            solver.add(z3.Implies(z3.fpIsNaN(x), z3.fpIsNaN(y)))
            solver.add(z3.Implies(
                z3.Not(z3.fpIsNaN(x)),
                z3.And(z3.Not(z3.fpIsNaN(y)), z3.fpGEQ(y, zero_fp), z3.fpLEQ(y, one_fp)),
            ))
            solver.add(z3.Implies(z3.fpGEQ(x, zero_fp), z3.fpGEQ(y, half_fp)))
            zenv[node.id] = y
            continue

        if op in (NumOp.CAST, NumOp.SAT_CAST):
            x = _to_fp(a(0), z3.Float32())
            tgt = node.target_dtype or dt
            if tgt == NumType.FP4_E2M1:
                six = z3.FPVal(6.0, z3.Float32())
                neg_six = z3.FPVal(-6.0, z3.Float32())
                zenv[node.id] = z3.If(
                    z3.fpIsNaN(x),
                    six,
                    z3.If(z3.fpGT(x, six), six, z3.If(z3.fpLT(x, neg_six), neg_six, x)),
                )
            elif tgt in (NumType.FP8_E4M3FN, NumType.FP8_E4M3FNUZ):
                is_fnuz = tgt == NumType.FP8_E4M3FNUZ
                mx = z3.FPVal(240.0 if is_fnuz else 448.0, z3.Float32())
                neg_mx = z3.FPVal(-240.0 if is_fnuz else -448.0, z3.Float32())
                min_half_sub = z3.FPVal(2.0**-11 if is_fnuz else 2.0**-10, z3.Float32())
                zenv[node.id] = z3.If(
                    z3.fpIsNaN(x),
                    z3.fpNaN(z3.Float32()),
                    z3.If(
                        z3.fpGT(x, mx),
                        mx,
                        z3.If(
                            z3.fpLT(x, neg_mx),
                            neg_mx,
                            z3.If(
                                z3.fpLT(z3.fpAbs(x), min_half_sub),
                                z3.fpZero(z3.Float32(), False)
                                if is_fnuz
                                else z3.If(z3.fpIsNegative(x), z3.fpZero(z3.Float32(), True), z3.fpZero(z3.Float32(), False)),
                                x,
                            ),
                        ),
                    ),
                )
            elif tgt.is_float:
                ts = _z3_sort(tgt)
                cast_e = _to_fp(a(0), ts, unsigned=node.flags.unsigned, rm=_z3_rm(node.flags.rounding))
                cast_e = _z3_fp_ftz(cast_e, tgt, ftz)
                is_ptx_unit_sat = (
                    fn.backend == "ptx"
                    and node.flags.satfinite
                    and ".sat." in node.raw_inst.lower()
                    and tgt in (NumType.F16, NumType.BF16, NumType.F32, NumType.F64)
                )
                zenv[node.id] = _z3_sat_unit(cast_e, ts, is_ptx_unit_sat)
            else:
                zenv[node.id] = _fp_to_int_z3(a(0), tgt.bitwidth, unsigned=node.flags.unsigned, rounding=node.flags.rounding)
            continue

        if op in (NumOp.SHL, NumOp.LSHR, NumOp.ASHR):
            bw = dt.bitwidth
            x, sh = _to_bv(a(0), bw), _to_bv(a(1), bw)
            if op == NumOp.SHL:
                zenv[node.id] = x << sh
            elif op == NumOp.LSHR:
                zenv[node.id] = z3.LShR(x, sh)
            else:
                zenv[node.id] = x >> sh
            continue

        if op in (NumOp.IADD, NumOp.ISUB, NumOp.IMUL, NumOp.IDIV, NumOp.AND, NumOp.OR, NumOp.XOR):
            bw = dt.bitwidth
            x, y = _to_bv(a(0), bw), _to_bv(a(1), bw)
            if op == NumOp.IDIV:
                zenv[node.id] = z3.If(
                    y == z3.BitVecVal(0, bw),
                    z3.BitVecVal(0, bw),
                    z3.UDiv(x, y) if node.flags.unsigned else (x / y),
                )
            else:
                zenv[node.id] = {
                    NumOp.IADD: x + y, NumOp.ISUB: x - y, NumOp.IMUL: x * y,
                    NumOp.AND: x & y, NumOp.OR: x | y, NumOp.XOR: x ^ y,
                }[op]
            continue

        if op in (NumOp.CMP_EQ, NumOp.CMP_NE, NumOp.CMP_LT, NumOp.CMP_LE, NumOp.CMP_GT, NumOp.CMP_GE, NumOp.CMP_UNO, NumOp.CMP_ORD):
            lhs_n = nmap.get(node.args[0])
            cmp_is_int = lhs_n is not None and lhs_n.dtype.is_int
            if cmp_is_int:
                bw = lhs_n.dtype.bitwidth
                x, y = _to_bv(a(0), bw), _to_bv(a(1), bw)
                if node.flags.unsigned:
                    zenv[node.id] = {
                        NumOp.CMP_EQ: x == y, NumOp.CMP_NE: x != y,
                        NumOp.CMP_LT: z3.ULT(x, y), NumOp.CMP_LE: z3.ULE(x, y),
                        NumOp.CMP_GT: z3.UGT(x, y), NumOp.CMP_GE: z3.UGE(x, y),
                        NumOp.CMP_UNO: z3.BoolVal(False), NumOp.CMP_ORD: z3.BoolVal(True),
                    }[op]
                else:
                    zenv[node.id] = {
                        NumOp.CMP_EQ: x == y, NumOp.CMP_NE: x != y,
                        NumOp.CMP_LT: x < y, NumOp.CMP_LE: x <= y,
                        NumOp.CMP_GT: x > y, NumOp.CMP_GE: x >= y,
                        NumOp.CMP_UNO: z3.BoolVal(False), NumOp.CMP_ORD: z3.BoolVal(True),
                    }[op]
            else:
                s_cmp = a(0).sort() if z3.is_fp(a(0)) else z3.Float32()
                x, y = _to_fp(a(0), s_cmp), _to_fp(a(1), s_cmp)
                uno = z3.Or(z3.fpIsNaN(x), z3.fpIsNaN(y))
                if op == NumOp.CMP_UNO:
                    zenv[node.id] = uno
                elif op == NumOp.CMP_ORD:
                    zenv[node.id] = z3.Not(uno)
                elif node.flags.unordered:
                    zenv[node.id] = {
                        NumOp.CMP_EQ: z3.Or(uno, z3.fpEQ(x, y)),
                        NumOp.CMP_NE: z3.Not(z3.fpEQ(x, y)),
                        NumOp.CMP_LT: z3.Or(uno, z3.fpLT(x, y)),
                        NumOp.CMP_LE: z3.Or(uno, z3.fpLEQ(x, y)),
                        NumOp.CMP_GT: z3.Or(uno, z3.fpGT(x, y)),
                        NumOp.CMP_GE: z3.Or(uno, z3.fpGEQ(x, y)),
                    }[op]
                else:
                    # Explicit ordered float comparison (PTX setp.ne, LLVM fcmp one, Triton cmpf one):
                    # returns FALSE when either operand is NaN!
                    zenv[node.id] = {
                        NumOp.CMP_EQ: z3.fpEQ(x, y),
                        NumOp.CMP_NE: z3.And(z3.Not(uno), z3.Not(z3.fpEQ(x, y))),
                        NumOp.CMP_LT: z3.fpLT(x, y),
                        NumOp.CMP_LE: z3.fpLEQ(x, y),
                        NumOp.CMP_GT: z3.fpGT(x, y),
                        NumOp.CMP_GE: z3.fpGEQ(x, y),
                    }[op]
            continue

        if op == NumOp.SELECT and len(node.args) >= 3:
            c, t_e, f_e = a(0), a(1), a(2)
            c_bool = c if z3.is_bool(c) else (c != 0)
            if dt.is_float:
                t_e, f_e = _to_fp(t_e, sort), _to_fp(f_e, sort)
            elif dt == NumType.I1:
                t_e = t_e if z3.is_bool(t_e) else (t_e != 0)
                f_e = f_e if z3.is_bool(f_e) else (f_e != 0)
            elif dt.is_int:
                t_e, f_e = _to_bv(t_e, dt.bitwidth), _to_bv(f_e, dt.bitwidth)
            elif t_e.sort() != f_e.sort():
                t_e, f_e = _to_fp(t_e, z3.Float32()), _to_fp(f_e, z3.Float32())
            zenv[node.id] = z3.If(c_bool, t_e, f_e)
            continue

        if op == NumOp.PHI and node.args:
            # Sound nondeterministic choice over ALL incoming PHI operands!
            if len(node.args) == 1:
                zenv[node.id] = a(0)
            else:
                def _coerce_phi(val: Any) -> Any:
                    if dt.is_float:
                        return _to_fp(val, sort)
                    if dt == NumType.I1:
                        return val if z3.is_bool(val) else (val != 0)
                    if dt.is_int:
                        return _to_bv(val, dt.bitwidth)
                    return val

                expr = _coerce_phi(a(len(node.args) - 1))
                sels: List[Any] = []
                for idx in range(len(node.args) - 2, -1, -1):
                    sel = z3.Bool(f"{prefix}{node.id}_phi_{idx}")
                    sels.insert(0, sel)
                    expr = z3.If(sel, _coerce_phi(a(idx)), expr)
                phi_vars[node.id] = sels
                zenv[node.id] = expr
            continue

        # Sound fail-closed fallback for truly unmodeled / UNKNOWN ops: fresh unconstrained variable!
        has_unmodeled_ops = True
        unmodeled_node_ids.add(node.id)
        if dt == NumType.I1:
            zenv[node.id] = z3.Bool(f"{prefix}{node.id}_unmodeled")
        elif dt.is_int:
            zenv[node.id] = z3.BitVec(f"{prefix}{node.id}_unmodeled", dt.bitwidth)
        else:
            zenv[node.id] = z3.FP(f"{prefix}{node.id}_unmodeled", sort)

    # CUDA / PTX architectural relational invariants between paired hardware special registers
    # (e.g. 0 <= %tid.x < %ntid.x, 0 <= %ctaid.x < %nctaid.x), unless overridden by explicit bounds.
    if fn.backend == "ptx":
        sp_nodes: Dict[str, Tuple[str, Any]] = {}
        for nd in fn.nodes:
            if nd.op == NumOp.INPUT:
                sp_name = nd.meta_dict().get("ptx_special_reg")
                if sp_name and nd.id in zenv and z3.is_bv(zenv[nd.id]):
                    sp_nodes[sp_name] = (nd.id, zenv[nd.id])
        for idx_reg, dim_reg in (
            ("%tid.x", "%ntid.x"),
            ("%tid.y", "%ntid.y"),
            ("%tid.z", "%ntid.z"),
            ("%ctaid.x", "%nctaid.x"),
            ("%ctaid.y", "%nctaid.y"),
            ("%ctaid.z", "%nctaid.z"),
            ("%warpid", "%nwarpid"),
            ("%smid", "%nsmid"),
            ("%cluster_ctarank", "%cluster_nctarank"),
        ):
            if idx_reg in sp_nodes and dim_reg in sp_nodes:
                idx_id, idx_e = sp_nodes[idx_reg]
                dim_id, dim_e = sp_nodes[dim_reg]
                if idx_id not in bounds and dim_id not in bounds and idx_e.size() == dim_e.size():
                    solver.add(z3.ULT(idx_e, dim_e))

    enc_meta = {
        "phi_vars": phi_vars,
        "cross_lane_vars": cross_lane_vars,
        "unmodeled_node_ids": unmodeled_node_ids,
        "has_unmodeled_ops": has_unmodeled_ops,
        "has_truncated_inputs": has_truncated_inputs,
        "inferred_finite_bit_loads": inferred_finite_bit_loads_applied,
    }
    return zenv, in_vars, guard_exprs, enc_meta


def _extract_phi_choices(model: z3.ModelRef, phi_vars: Dict[str, List[Any]]) -> Dict[str, int]:
    choices: Dict[str, int] = {}
    for nid, sels in phi_vars.items():
        chosen = len(sels)  # default: last incoming operand
        for idx, sel in enumerate(sels):
            if z3.is_true(model.eval(sel, model_completion=True)):
                chosen = idx
                break
        choices[nid] = chosen
    return choices


def _min_positive_subnormal(dt: NumType) -> float:
    """Return the smallest positive nonzero subnormal (or representable magnitude) for `dt`."""
    if dt == NumType.F16:
        return 2.0**-24
    if dt == NumType.BF16:
        return 2.0**-133
    if dt == NumType.F64:
        return 2.0**-1074
    if dt == NumType.FP8_E4M3FN:
        return 2.0**-9
    if dt == NumType.FP8_E4M3FNUZ:
        return 2.0**-10
    if dt == NumType.FP8_E5M2:
        return 2.0**-16
    if dt == NumType.FP4_E2M1:
        return 0.5
    if dt == NumType.E8M0:
        return 2.0**-127
    return 2.0**-149  # F32 default


def _decode_raw_bit_float_lanes(raw_int: int, layout: str) -> List[float]:
    """Decode float lane value(s) from an integer bit-load witness according to its layout tag (N1)."""
    def _dec16(bits16: int, kind: str) -> float:
        b = bits16 & 0xFFFF
        if kind == "bf16":
            return struct.unpack("<f", struct.pack("<I", b << 16))[0]
        return struct.unpack("<e", struct.pack("<H", b))[0]

    if layout == "f32":
        return [struct.unpack("<f", struct.pack("<I", raw_int & 0xFFFFFFFF))[0]]
    if layout == "f64":
        return [struct.unpack("<d", struct.pack("<Q", raw_int & 0xFFFFFFFFFFFFFFFF))[0]]
    if layout == "bf16":
        return [_dec16(raw_int, "bf16")]
    if layout == "f16":
        return [_dec16(raw_int, "f16")]
    if layout == "bf16x2":
        return [_dec16(raw_int, "bf16"), _dec16(raw_int >> 16, "bf16")]
    if layout == "f16x2":
        return [_dec16(raw_int, "f16"), _dec16(raw_int >> 16, "f16")]
    if layout == "bf16_lo":
        return [_dec16(raw_int, "bf16")]
    if layout == "bf16_hi":
        return [_dec16(raw_int >> 16, "bf16")]
    if layout == "f16_lo":
        return [_dec16(raw_int, "f16")]
    if layout == "f16_hi":
        return [_dec16(raw_int >> 16, "f16")]
    if layout == "f16_lo+bf16_hi":
        return [_dec16(raw_int, "f16"), _dec16(raw_int >> 16, "bf16")]
    if layout == "bf16_lo+f16_hi":
        return [_dec16(raw_int, "bf16"), _dec16(raw_int >> 16, "f16")]
    return []


def classify_witness_severity(
    witness_inputs: Dict[str, Any],
    input_types: Dict[str, NumType],
    allow_neginf_inputs: Sequence[str] = (),
    raw_bit_layouts: Optional[Dict[str, str]] = None,
) -> str:
    """Classify a verified SAT witness into P0 / P1 / P2 automatically."""
    neginf_set = set(allow_neginf_inputs)
    layouts = raw_bit_layouts or {}
    has_extreme_or_sub = False
    has_allowed_neginf = False
    for nid, val in witness_inputs.items():
        dt = input_types.get(nid, NumType.F32)
        if dt.is_int:
            iv = int(val)
            if nid in layouts:
                for fv_lane in _decode_raw_bit_float_lanes(iv, layouts[nid]):
                    if math.isnan(fv_lane):
                        return "P2_CALLER_CONTRACT_VIOLATION"
                    if math.isinf(fv_lane):
                        if fv_lane < 0 and nid in neginf_set:
                            has_allowed_neginf = True
                            continue
                        return "P2_CALLER_CONTRACT_VIOLATION"
                    if fv_lane != 0.0 and (abs(fv_lane) < 1e-6 or abs(fv_lane) > 1e6):
                        has_extreme_or_sub = True
                continue
            if abs(iv) > 10000:
                has_extreme_or_sub = True
            continue
        fv = float(val)
        if math.isnan(fv):
            return "P2_CALLER_CONTRACT_VIOLATION"
        if math.isinf(fv):
            if fv < 0 and nid in neginf_set:
                has_allowed_neginf = True
                continue
            return "P2_CALLER_CONTRACT_VIOLATION"
        if fv != 0.0:
            if abs(fv) < 1e-6 or abs(fv) > 1e6:
                has_extreme_or_sub = True
    if has_extreme_or_sub:
        return "P1_EXTREME_FINITE_OR_SUBNORMAL"
    if has_allowed_neginf:
        return "P0_ALLOWED_NEGINF_MASK"
    return "P0_FINITE_NORMAL_INPUT"


def _build_goal_clauses(
    fn: NumFunction,
    property_name: str,
    zenv: Dict[str, Any],
    guard_exprs: Dict[str, Any],
    out_ids: Sequence[str],
) -> List[Tuple[str, Any]]:
    nmap = fn.node_map()
    goal_clauses: List[Tuple[str, Any]] = []

    if property_name == "NO_UNEXPECTED_NAN":
        for oid in out_ids:
            e = zenv.get(oid)
            nd = nmap.get(oid)
            if e is None:
                continue
            if z3.is_fp(e):
                goal_clauses.append((oid, z3.And(guard_exprs[oid], z3.fpIsNaN(e))))
            elif nd is not None and nd.dtype.is_float and z3.is_bv(e):
                e_fp = None
                if nd.dtype == NumType.F64 and e.size() == 64:
                    e_fp = z3.fpBVToFP(e, z3.Float64())
                elif nd.dtype == NumType.F32 and e.size() == 32:
                    e_fp = z3.fpBVToFP(e, z3.Float32())
                elif nd.dtype == NumType.F16 and e.size() == 16:
                    e_fp = z3.fpBVToFP(e, z3.Float16())
                elif nd.dtype == NumType.BF16 and e.size() == 16:
                    e_fp = z3.fpBVToFP(z3.Concat(e, z3.BitVecVal(0, 16)), z3.Float32())
                if e_fp is not None:
                    goal_clauses.append((oid, z3.And(guard_exprs[oid], z3.fpIsNaN(e_fp))))

    elif property_name == "NO_UNEXPECTED_INF":
        for oid in out_ids:
            e = zenv.get(oid)
            nd = nmap.get(oid)
            if e is None:
                continue
            if z3.is_fp(e):
                goal_clauses.append((oid, z3.And(guard_exprs[oid], z3.fpIsInf(e))))
            elif nd is not None and nd.dtype.is_float and z3.is_bv(e):
                e_fp = None
                if nd.dtype == NumType.F64 and e.size() == 64:
                    e_fp = z3.fpBVToFP(e, z3.Float64())
                elif nd.dtype == NumType.F32 and e.size() == 32:
                    e_fp = z3.fpBVToFP(e, z3.Float32())
                elif nd.dtype == NumType.F16 and e.size() == 16:
                    e_fp = z3.fpBVToFP(e, z3.Float16())
                elif nd.dtype == NumType.BF16 and e.size() == 16:
                    e_fp = z3.fpBVToFP(z3.Concat(e, z3.BitVecVal(0, 16)), z3.Float32())
                if e_fp is not None:
                    goal_clauses.append((oid, z3.And(guard_exprs[oid], z3.fpIsInf(e_fp))))

    elif property_name == "NO_SILENT_SATURATION_CORRUPTION":
        for node in fn.nodes:
            if node.op == NumOp.SAT_CAST or node.flags.satfinite:
                quirk = lookup_satfinite_quirk(node.raw_inst, (node.target_dtype or node.dtype).value)
                if quirk is not None and node.args and not math.isnan(quirk.nan_numeric_value):
                    pre = zenv.get(node.args[0])
                    post = zenv.get(node.id)
                    if pre is not None and z3.is_fp(pre) and post is not None and z3.is_fp(post):
                        goal_clauses.append((
                            node.id,
                            z3.And(guard_exprs[node.id], z3.fpIsNaN(pre), z3.Not(z3.fpIsNaN(post))),
                        ))
            # GAP-07: IEEE maxnum/minnum (`not propagate_nan`) silently converts intermediate NaN
            # (e.g. `div_rn(+inf, +inf)`) into a finite clamp bound (even sign-flipped `-448.0`)!
            elif node.op in (NumOp.MAX, NumOp.MIN) and not node.dtype.is_int and not node.flags.propagate_nan and len(node.args) >= 2:
                e0 = zenv.get(node.args[0])
                e1 = zenv.get(node.args[1])
                post = zenv.get(node.id)
                if e0 is not None and e1 is not None and post is not None and z3.is_fp(e0) and z3.is_fp(e1) and z3.is_fp(post):
                    swallowed = z3.Or(
                        z3.And(z3.fpIsNaN(e0), z3.Not(z3.fpIsNaN(e1))),
                        z3.And(z3.fpIsNaN(e1), z3.Not(z3.fpIsNaN(e0))),
                    )
                    goal_clauses.append((
                        node.id,
                        z3.And(guard_exprs[node.id], swallowed, z3.Not(z3.fpIsNaN(post))),
                    ))

    elif property_name == "NO_ZERO_DIV_OR_RCP_INF":
        out_set = set(out_ids)
        for node in fn.nodes:
            # Handle integer division UB (`y == 0` or signed `INT_MIN / -1`) — B-7!
            if node.op == NumOp.IDIV and len(node.args) >= 2:
                num_e = zenv.get(node.args[0])
                den_e = zenv.get(node.args[1])
                if den_e is None or not z3.is_bv(den_e):
                    continue
                bw = den_e.size()
                ub_cond = (den_e == z3.BitVecVal(0, bw))
                if not node.flags.unsigned and num_e is not None and z3.is_bv(num_e):
                    int_min_bv = z3.BitVecVal(-(1 << (bw - 1)), bw)
                    neg_one_bv = z3.BitVecVal(-1, bw)
                    ub_cond = z3.Or(ub_cond, z3.And(num_e == int_min_bv, den_e == neg_one_bv))
                if fn.backend != "ptx":
                    # P3-2: LLVM sdiv/udiv and Triton/MLIR arith.divsi/divui are immediate UB on y==0
                    # or signed INT_MIN/-1 regardless of any downstream `select`!
                    goal_clauses.append((node.id, z3.And(guard_exprs[node.id], ub_cond)))
                    continue
                users = [u for u in fn.nodes if node.id in u.args]
                has_unguarded_use = (node.id in out_set) or (len(users) == 0)
                for user in users:
                    if (
                        user.op == NumOp.SELECT
                        and len(user.args) >= 3
                        and user.args[0] != node.id
                        and ((user.args[1] == node.id) ^ (user.args[2] == node.id))
                    ):
                        c_e = zenv[user.args[0]]
                        c_bool = c_e if z3.is_bool(c_e) else (c_e != 0)
                        arm_cond = c_bool if user.args[1] == node.id else z3.Not(c_bool)
                        goal_clauses.append((node.id, z3.And(guard_exprs[user.id], arm_cond, ub_cond)))
                    else:
                        has_unguarded_use = True
                if has_unguarded_use:
                    goal_clauses.append((node.id, z3.And(guard_exprs[node.id], ub_cond)))
                continue

            den_id: Optional[str] = None
            if node.op in (NumOp.RCP, NumOp.RSQRT) and node.args:
                den_id = node.args[0]
            elif node.op == NumOp.DIV and len(node.args) >= 2:
                den_id = node.args[1]
            if den_id is None:
                continue
            den_e = zenv.get(den_id)
            ftz = node.flags.ftz or node.flags.denorms_disabled or fn.denorms_disabled
            if den_e is None or not z3.is_fp(den_e):
                continue
            den_ftz = _z3_fp_ftz(den_e, node.dtype, ftz)

            # Sound user analysis: EVERY use must be checked!
            # Note XOR `(args[1] == node.id) ^ (args[2] == node.id)`: if BOTH arms select `node.id`
            # (`select(c, r, r)`), it is ALWAYS selected regardless of `c` (unguarded, B-8)!
            users = [u for u in fn.nodes if node.id in u.args]
            has_unguarded_use = (node.id in out_set) or (len(users) == 0)
            for user in users:
                if (
                    user.op == NumOp.SELECT
                    and len(user.args) >= 3
                    and user.args[0] != node.id
                    and ((user.args[1] == node.id) ^ (user.args[2] == node.id))
                ):
                    c_e = zenv[user.args[0]]
                    c_bool = c_e if z3.is_bool(c_e) else (c_e != 0)
                    arm_cond = c_bool if user.args[1] == node.id else z3.Not(c_bool)
                    goal_clauses.append((node.id, z3.And(guard_exprs[user.id], arm_cond, z3.fpIsZero(den_ftz))))
                else:
                    has_unguarded_use = True
            if has_unguarded_use:
                goal_clauses.append((node.id, z3.And(guard_exprs[node.id], z3.fpIsZero(den_ftz))))

    elif property_name == "NO_SHIFT_UB":
        # PTX `shl`/`shr` hardware clamps shifts >= width (defined, not poison/UB).
        if fn.backend != "ptx":
            for node in fn.nodes:
                if node.op in (NumOp.SHL, NumOp.LSHR, NumOp.ASHR) and len(node.args) >= 2:
                    sh_e = zenv.get(node.args[1])
                    bw = node.dtype.bitwidth
                    if sh_e is not None and z3.is_bv(sh_e):
                        ub_cond = z3.Or(sh_e < z3.BitVecVal(0, sh_e.size()), sh_e >= z3.BitVecVal(bw, sh_e.size()))
                        goal_clauses.append((node.id, z3.And(guard_exprs[node.id], ub_cond)))

    elif property_name == "NO_CATASTROPHIC_CANCELLATION":
        def _feeds_log(start_id: str) -> bool:
            seen_u = {start_id}
            stk = [start_id]
            while stk:
                cur = stk.pop()
                for u in fn.nodes:
                    if cur in u.args:
                        if u.op in (NumOp.LOG, NumOp.LOG2):
                            return True
                        if u.op in (NumOp.CAST, NumOp.SPLAT, NumOp.SELECT, NumOp.PHI, NumOp.MAX, NumOp.MIN, NumOp.MUL) and u.id not in seen_u:
                            seen_u.add(u.id)
                            stk.append(u.id)
            return False

        for node in fn.nodes:
            if node.op in (NumOp.ADD, NumOp.SUB) and len(node.args) >= 2:
                n0, n1 = nmap.get(node.args[0]), nmap.get(node.args[1])
                if n0 is None or n1 is None:
                    continue
                e0, e1 = zenv.get(node.args[0]), zenv.get(node.args[1])
                res_e = zenv.get(node.id)
                if not (z3.is_fp(e0) and z3.is_fp(e1) and z3.is_fp(res_e)):
                    continue
                s = res_e.sort()
                # Pattern A: `1.0 +- erf(x)` or `1.0 +- tanh(x)` cancelling to 0.0
                if (n0.op == NumOp.CONST and n0.const_val == 1.0 and n1.op in (NumOp.ERF, NumOp.TANH)) or (
                    node.op == NumOp.ADD and n1.op == NumOp.CONST and n1.const_val == 1.0 and n0.op in (NumOp.ERF, NumOp.TANH)
                ):
                    goal_clauses.append((node.id, z3.And(guard_exprs[node.id], z3.fpIsZero(res_e))))
                # Pattern B: `log(1.0 + exp(x))` rounding to exact 1.0 while exp(x) > 0, UNLESS Kahan-guarded
                # GAP-04: require a downstream LOG/LOG2 consumer so `sigmoid = 1 / (1 + exp(-x))` is not a FP!
                elif node.op == NumOp.ADD and (
                    (n0.op == NumOp.CONST and n0.const_val == 1.0 and n1.op in (NumOp.EXP, NumOp.EXP2))
                    or (n1.op == NumOp.CONST and n1.const_val == 1.0 and n0.op in (NumOp.EXP, NumOp.EXP2))
                ) and _feeds_log(node.id):
                    # Strict Kahan guard check: CMP_EQ(u, CONST 1.0) feeding a SELECT!
                    kahan_cmps = [
                        u.id for u in fn.nodes
                        if u.op == NumOp.CMP_EQ and node.id in u.args and any(
                            nmap.get(aid) is not None and nmap[aid].op == NumOp.CONST and nmap[aid].const_val == 1.0
                            for aid in u.args if aid != node.id
                        )
                    ]
                    is_kahan_guarded = any(
                        sel.op == NumOp.SELECT and len(sel.args) >= 3 and sel.args[0] in kahan_cmps
                        for sel in fn.nodes
                    )
                    if not is_kahan_guarded:
                        exp_e = e1 if n1.op in (NumOp.EXP, NumOp.EXP2) else e0
                        goal_clauses.append((
                            node.id,
                            z3.And(
                                guard_exprs[node.id],
                                z3.fpEQ(res_e, z3.FPVal(1.0, s)),
                                z3.fpGT(exp_e, z3.fpZero(s, False)),
                            ),
                        ))
            # Pattern C (GAP-04 / N2): factored cancellation `fma(h, +-tanh/erf(u), h)` or `fma(-h, tanh/erf(u), h)` -> 0.0
            # Exact IEEE-754 identity: for finite h != 0, tanh/erf == -1.0 (or +1.0 for negated form) => fma == 0.0.
            elif node.op == NumOp.FMA and len(node.args) >= 3:
                a0_id, a1_id, a2_id = node.args[0], node.args[1], node.args[2]
                n0, n1 = nmap.get(a0_id), nmap.get(a1_id)
                e0, e1, c_e = zenv.get(a0_id), zenv.get(a1_id), zenv.get(a2_id)
                if n0 is None or n1 is None or c_e is None or not z3.is_fp(c_e):
                    continue

                def _match_fma_cancel(h_id: str, h_nd: NumNode, t_id: str, t_nd: NumNode) -> Optional[Tuple[Any, float]]:
                    # Direct `fma(h, tanh(u), h)` -> cancel at tanh == -1.0
                    if h_id == a2_id and t_nd.op in (NumOp.TANH, NumOp.ERF):
                        te = zenv.get(t_id)
                        return (te, -1.0) if (te is not None and z3.is_fp(te)) else None
                    # `fma(h, neg(tanh(u)), h)` -> cancel at tanh == +1.0
                    if h_id == a2_id and t_nd.op == NumOp.NEG and t_nd.args:
                        inner = nmap.get(t_nd.args[0])
                        if inner is not None and inner.op in (NumOp.TANH, NumOp.ERF):
                            te = zenv.get(inner.id)
                            return (te, 1.0) if (te is not None and z3.is_fp(te)) else None
                    # `fma(neg(h), tanh(u), h)` -> cancel at tanh == +1.0
                    if h_nd.op == NumOp.NEG and h_nd.args and h_nd.args[0] == a2_id and t_nd.op in (NumOp.TANH, NumOp.ERF):
                        te = zenv.get(t_id)
                        return (te, 1.0) if (te is not None and z3.is_fp(te)) else None
                    return None

                matched_c = _match_fma_cancel(a0_id, n0, a1_id, n1) or _match_fma_cancel(a1_id, n1, a0_id, n0)
                if matched_c is not None:
                    t_e, target_v = matched_c
                    s = t_e.sort()
                    goal_clauses.append((
                        node.id,
                        z3.And(
                            guard_exprs[node.id],
                            z3.fpEQ(t_e, z3.FPVal(target_v, s)),
                            z3.Not(z3.fpIsZero(c_e)),
                        ),
                    ))
    else:
        raise ValueError(f"Unknown SMT property: {property_name!r}")

    return goal_clauses


def _backward_cone_ids(fn: NumFunction, roots: Sequence[str]) -> Set[str]:
    """Compute exact backward data-flow (`args`) and control-flow (`path_preds`) closure."""
    nmap = fn.node_map()
    visited: Set[str] = set()
    stack: List[str] = [r for r in roots if r in nmap]
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        nd = nmap.get(cur)
        if nd is None:
            continue
        for aid in nd.args:
            if aid not in visited:
                stack.append(aid)
        for pg in nd.path_preds:
            if pg.pred_id not in visited:
                stack.append(pg.pred_id)
    return visited


def slice_function_to_roots(
    fn: NumFunction,
    roots: Sequence[str],
    keep_outputs: Optional[Sequence[str]] = None,
) -> NumFunction:
    """Return a sound sub-function containing only the exact backward cone of `roots` (GAP-02)."""
    cone = _backward_cone_ids(fn, roots)
    if len(cone) >= len(fn.nodes):
        return fn
    sub_nodes = tuple(n for n in fn.nodes if n.id in cone)
    sub_inputs = tuple(i for i in fn.inputs if i in cone)
    cand_outs = keep_outputs if keep_outputs is not None else fn.outputs
    # Preserve ONLY original function outputs inside `cone`; NEVER promote intermediate ops
    # (like a guarded `div_1`) into `outputs`, which would falsely mark them unguarded!
    sub_outputs = tuple(o for o in cand_outs if o in cone)
    return NumFunction(
        name=fn.name,
        backend=fn.backend,
        target_arch=fn.target_arch,
        nodes=sub_nodes,
        inputs=sub_inputs,
        outputs=sub_outputs,
        denorms_disabled=fn.denorms_disabled,
        source_file=fn.source_file,
        ir_sha256=fn.ir_sha256,
        is_sliced=True,
    )


def _forward_data_reachable(
    fn: NumFunction,
    start_id: str,
    data_adj: Optional[Dict[str, List[str]]] = None,
) -> Set[str]:
    """Compute forward DATA-FLOW reachability (`args` edges ONLY — excludes `path_preds` control edges, R3)."""
    if data_adj is None:
        data_adj = {}
        for fn_n in fn.nodes:
            for aid in fn_n.args:
                data_adj.setdefault(aid, []).append(fn_n.id)
    vis: Set[str] = set()
    stk: List[str] = [start_id]
    while stk:
        cur = stk.pop()
        if cur in vis:
            continue
        vis.add(cur)
        for nxt in data_adj.get(cur, ()):
            if nxt not in vis:
                stk.append(nxt)
    return vis


def _confirm_cancellation_concrete(
    fn: NumFunction,
    nmap: Dict[str, NumNode],
    c_env: Dict[str, Any],
    m_env: Dict[str, Any],
    target_id: str,
    out_ids: Sequence[str],
    cancel_rel_tol: float,
    data_adj: Optional[Dict[str, List[str]]] = None,
) -> Tuple[bool, str, Any, Optional[str], Optional[float]]:
    """R3/B5: Shared target-attributed, finite, non-underflow, data-flow cancellation confirmation.

    Used by BOTH `smt_encoder._verify_model` and `witness_minimizer._still_violates` so minimization
    can never drift onto an unrelated error, NaN, +-Inf, FTZ flush, or gradual-underflow subnormal.
    """
    default_oid = out_ids[0] if out_ids else target_id
    t_nd = nmap.get(target_id)
    t_ieee = c_env.get(target_id)
    t_mpfr = m_env.get(target_id)
    if (
        t_nd is None
        or not t_nd.dtype.is_float
        or not (isinstance(t_ieee, float) and math.isfinite(t_ieee))
        or t_mpfr is None
        or gmpy2.is_nan(t_mpfr)
        or gmpy2.is_infinite(t_mpfr)
    ):
        return False, default_oid, c_env.get(default_oid), None, None

    vis_data = _forward_data_reachable(fn, target_id, data_adj=data_adj)

    # Detect Pattern B (`1.0 + exp/exp2` feeding `LOG`/`LOG2`)
    exp_arg_id: Optional[str] = None
    if t_nd.op == NumOp.ADD and len(t_nd.args) >= 2:
        an0, an1 = nmap.get(t_nd.args[0]), nmap.get(t_nd.args[1])
        if an0 is not None and an1 is not None:
            if an0.op == NumOp.CONST and an0.const_val == 1.0 and an1.op in (NumOp.EXP, NumOp.EXP2):
                exp_arg_id = t_nd.args[1]
            elif an1.op == NumOp.CONST and an1.const_val == 1.0 and an0.op in (NumOp.EXP, NumOp.EXP2):
                exp_arg_id = t_nd.args[0]

    target_cancelled = False
    if exp_arg_id is not None:
        exp_ieee = c_env.get(exp_arg_id)
        if (
            t_ieee == 1.0
            and t_mpfr > 1
            and isinstance(exp_ieee, float)
            and math.isfinite(exp_ieee)
            and 0.0 <= exp_ieee <= 2.0**-10
        ):
            for nid_lg in vis_data:
                lg_nd = nmap.get(nid_lg)
                if lg_nd is None or lg_nd.op not in (NumOp.LOG, NumOp.LOG2):
                    continue
                lg_ieee = c_env.get(nid_lg)
                lg_mpfr = m_env.get(nid_lg)
                if (
                    isinstance(lg_ieee, float)
                    and math.isfinite(lg_ieee)
                    and lg_mpfr is not None
                    and not gmpy2.is_nan(lg_mpfr)
                    and not gmpy2.is_infinite(lg_mpfr)
                    and abs(lg_mpfr) >= format_min_normal(lg_nd.dtype.value)
                ):
                    if abs(gmpy2.mpfr(lg_ieee) - lg_mpfr) / abs(lg_mpfr) > cancel_rel_tol:
                        target_cancelled = True
                        break
    else:
        # Pattern A (`1 +- erf/tanh`) or Pattern C (`fma(h, +-tanh/erf, h)`):
        # Require explicit opposite-sign cancellation signature AND normal exact magnitude `>= min_normal`!
        a_eff: Optional[float] = None
        b_eff: Optional[float] = None
        if t_nd.op == NumOp.ADD and len(t_nd.args) >= 2:
            v0, v1 = c_env.get(t_nd.args[0]), c_env.get(t_nd.args[1])
            if isinstance(v0, (int, float)) and isinstance(v1, (int, float)):
                a_eff, b_eff = float(v0), float(v1)
        elif t_nd.op == NumOp.SUB and len(t_nd.args) >= 2:
            v0, v1 = c_env.get(t_nd.args[0]), c_env.get(t_nd.args[1])
            if isinstance(v0, (int, float)) and isinstance(v1, (int, float)):
                a_eff, b_eff = float(v0), -float(v1)
        elif t_nd.op == NumOp.FMA and len(t_nd.args) >= 3:
            v0, v1, v2 = c_env.get(t_nd.args[0]), c_env.get(t_nd.args[1]), c_env.get(t_nd.args[2])
            if isinstance(v0, (int, float)) and isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
                a_eff, b_eff = float(v0) * float(v1), float(v2)

        opp_sign_cancel = (
            a_eff is not None
            and b_eff is not None
            and math.isfinite(a_eff)
            and math.isfinite(b_eff)
            and ((a_eff > 0.0 and b_eff < 0.0) or (a_eff < 0.0 and b_eff > 0.0))
            and abs(t_ieee) <= 0.25 * max(abs(a_eff), abs(b_eff))
        )
        if (
            opp_sign_cancel
            and abs(t_mpfr) >= format_min_normal(t_nd.dtype.value)
            and abs(gmpy2.mpfr(t_ieee) - t_mpfr) / abs(t_mpfr) > cancel_rel_tol
        ):
            target_cancelled = True

    if not target_cancelled:
        return False, default_oid, c_env.get(default_oid), None, None

    cand_obs_ids = [o for o in out_ids if o in vis_data] if out_ids else [target_id]
    for cand_oid in cand_obs_ids:
        cand_nd = nmap.get(cand_oid)
        if cand_nd is not None and not cand_nd.dtype.is_float:
            continue
        c_obs = c_env.get(cand_oid)
        m_out = m_env.get(cand_oid)
        if not (isinstance(c_obs, float) and math.isfinite(c_obs)):
            continue
        if m_out is None or gmpy2.is_nan(m_out) or gmpy2.is_infinite(m_out):
            continue
        cand_dt = cand_nd.dtype if cand_nd is not None else NumType.F32
        # R3: Require exact output magnitude >= min_normal(dtype) so neither FTZ flush nor
        # gradual-underflow subnormal precision loss can ever masquerade as cancellation!
        if abs(m_out) < format_min_normal(cand_dt.value):
            continue
        rel_mp = abs(gmpy2.mpfr(c_obs) - m_out) / abs(m_out)
        if rel_mp > cancel_rel_tol:
            rel_f = float(rel_mp)
            return True, cand_oid, c_obs, f"{m_out:.12g}", (rel_f if math.isfinite(rel_f) else 1e300)

    return False, default_oid, c_env.get(default_oid), None, None


def _collect_property_target_groups(
    fn: NumFunction,
    property_name: str,
    out_ids: Sequence[str],
) -> List[Tuple[str, List[str]]]:
    """Return `(primary_target_id, required_roots)` groups for sound cone slicing (GAP-02)."""
    nmap = fn.node_map()
    groups: List[Tuple[str, List[str]]] = []

    if property_name in ("NO_UNEXPECTED_NAN", "NO_UNEXPECTED_INF"):
        for oid in out_ids:
            nd = nmap.get(oid)
            if nd is not None and nd.dtype.is_float:
                groups.append((oid, [oid]))
    elif property_name == "NO_SILENT_SATURATION_CORRUPTION":
        for nd in fn.nodes:
            if nd.op == NumOp.SAT_CAST or nd.flags.satfinite:
                groups.append((nd.id, [nd.id]))
            elif nd.op in (NumOp.MAX, NumOp.MIN) and not nd.dtype.is_int and not nd.flags.propagate_nan and len(nd.args) >= 2:
                groups.append((nd.id, [nd.id]))
    elif property_name == "NO_ZERO_DIV_OR_RCP_INF":
        for nd in fn.nodes:
            if nd.op in (NumOp.IDIV, NumOp.RCP, NumOp.RSQRT, NumOp.DIV):
                # Sound user preservation: include EVERY direct user of `nd.id` (both SELECT guards
                # AND any unguarded side users like `mul(div_1, x)`!) so partial-select guards are exact.
                rts = [nd.id]
                for u in fn.nodes:
                    if nd.id in u.args:
                        rts.append(u.id)
                groups.append((nd.id, rts))
    elif property_name == "NO_SHIFT_UB":
        if fn.backend != "ptx":
            for nd in fn.nodes:
                if nd.op in (NumOp.SHL, NumOp.LSHR, NumOp.ASHR) and len(nd.args) >= 2:
                    groups.append((nd.id, [nd.id]))
    elif property_name == "NO_CATASTROPHIC_CANCELLATION":
        def _is_tanh_or_erf(nid: str) -> bool:
            n = nmap.get(nid)
            if n is None:
                return False
            if n.op in (NumOp.TANH, NumOp.ERF):
                return True
            if n.op == NumOp.NEG and n.args:
                inner = nmap.get(n.args[0])
                return inner is not None and inner.op in (NumOp.TANH, NumOp.ERF)
            return False

        def _is_same_or_neg(nid: str, ref_id: str) -> bool:
            if nid == ref_id:
                return True
            n = nmap.get(nid)
            return n is not None and n.op == NumOp.NEG and bool(n.args) and n.args[0] == ref_id

        data_adj: Dict[str, List[str]] = {}
        for fn_n in fn.nodes:
            for aid in fn_n.args:
                data_adj.setdefault(aid, []).append(fn_n.id)

        for nd in fn.nodes:
            matched = False
            if nd.op in (NumOp.ADD, NumOp.SUB) and len(nd.args) >= 2:
                n0, n1 = nmap.get(nd.args[0]), nmap.get(nd.args[1])
                if n0 is not None and n1 is not None:
                    if (n0.op == NumOp.CONST and n0.const_val == 1.0 and n1.op in (NumOp.ERF, NumOp.TANH, NumOp.EXP, NumOp.EXP2)) or (
                        nd.op == NumOp.ADD and n1.op == NumOp.CONST and n1.const_val == 1.0 and n0.op in (NumOp.ERF, NumOp.TANH, NumOp.EXP, NumOp.EXP2)
                    ):
                        matched = True
            elif nd.op == NumOp.FMA and len(nd.args) >= 3:
                if (
                    (_is_same_or_neg(nd.args[0], nd.args[2]) and _is_tanh_or_erf(nd.args[1]))
                    or (_is_same_or_neg(nd.args[1], nd.args[2]) and _is_tanh_or_erf(nd.args[0]))
                ):
                    matched = True
            if matched:
                # Soundly include ONLY outputs data-reachable from `nd.id` (R3: `args` edges only)
                # so per-target cone slicing never pulls unrelated outputs from large multi-output kernels.
                f_vis = _forward_data_reachable(fn, nd.id, data_adj=data_adj)
                reach_outs = [o for o in out_ids if o in f_vis]
                rts = [nd.id] + reach_outs
                for u in fn.nodes:
                    if u.op == NumOp.CMP_EQ and nd.id in u.args:
                        rts.append(u.id)
                        for s in fn.nodes:
                            if s.op == NumOp.SELECT and u.id in s.args:
                                rts.append(s.id)
                    if nd.id in u.args and u.op in (NumOp.LOG, NumOp.LOG2):
                        rts.append(u.id)
                groups.append((nd.id, rts))
    return groups


def verify_property_smt(
    fn: NumFunction,
    property_name: str,
    timeout_ms: int = 10000,
    input_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    allow_neginf_inputs: Optional[Sequence[str]] = None,
    cancel_rel_tol: float = 1e-2,
    use_sound_div_sqrt_abstraction: bool = True,
    allow_raw_bit_nan: bool = False,
    _allow_per_target_split: bool = True,
    _explicit_out_ids: Optional[Tuple[str, ...]] = None,
    _pre_slice_unknown_ids: Optional[Set[str]] = None,
    _target_node_ids: Optional[Set[str]] = None,
    _pre_slice_inferred_finite_loads: Optional[Dict[str, str]] = None,
    _pre_slice_raw_bit_layouts: Optional[Dict[str, str]] = None,
) -> SMTCheckResult:
    """Check one formal numerical safety property on `fn` via Z3 QF_FP/QF_BV + MPFR-400."""
    t0 = time.perf_counter()
    orig_node_count = len(fn.nodes)
    pre_unknown_ids: Set[str] = (
        set(_pre_slice_unknown_ids)
        if _pre_slice_unknown_ids is not None
        else {n.id for n in fn.nodes if n.op == NumOp.UNKNOWN}
    )
    # Soundness (B2): infer untyped b16/b32/b64 float-bit loads ONLY on UN-SLICED functions!
    # If `fn.is_sliced` is True (e.g. caller ran `extract_cone` or `slice_function_to_roots` first)
    # and no explicit `_pre_slice_inferred_finite_loads` was passed, refuse auto-inference (`{}`)!
    raw_bit_layouts_for_sev: Dict[str, str] = (
        dict(_pre_slice_raw_bit_layouts)
        if _pre_slice_raw_bit_layouts is not None
        else ({} if fn.is_sliced else _infer_float_bit_load_types(fn))
    )
    pre_inferred_finite_loads: Dict[str, str] = (
        dict(_pre_slice_inferred_finite_loads)
        if _pre_slice_inferred_finite_loads is not None
        else ({} if (allow_raw_bit_nan or fn.is_sliced) else dict(raw_bit_layouts_for_sev))
    )
    if _explicit_out_ids is not None:
        # B3: inside a sliced sub-call, NEVER fall back to [fn.nodes[-1].id] when no original output
        # lies in this cone (promoting a guarded intermediate op into outputs causes spurious SAT!).
        orig_out_ids = list(_explicit_out_ids)
    else:
        orig_out_ids = list(fn.outputs) if fn.outputs else ([fn.nodes[-1].id] if fn.nodes else [])
    if not fn.nodes or (not orig_out_ids and property_name == "NO_UNEXPECTED_NAN"):
        return SMTCheckResult(
            property_name=property_name, function_name=fn.name, status="UNSAT",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0, severity="SAFE",
        )

    # GAP-02: Sound backward cone slicing BEFORE Z3 encoding!
    # Preserves 100% of data-flow and control-flow predecessors of all targets for `property_name`,
    # pruning dead pointer/address arithmetic outside every target's cone.
    target_groups = _collect_property_target_groups(fn, property_name, orig_out_ids)
    # R2: For NO_UNEXPECTED_NAN enforce in code that EVERY float output is covered by a target group!
    if property_name in ("NO_UNEXPECTED_NAN", "NO_UNEXPECTED_INF"):
        nmap_pre = fn.node_map()
        covered_nans = {tid for tid, _ in target_groups}
        for oid in orig_out_ids:
            nd_o = nmap_pre.get(oid)
            if nd_o is not None and nd_o.dtype.is_float and oid not in covered_nans:
                target_groups.append((oid, [oid]))
                covered_nans.add(oid)
    fn_work = fn
    if target_groups:
        # For NO_CATASTROPHIC_CANCELLATION keep downstream LOG nodes reachable from ADD/SUB so _feeds_log is exact.
        union_roots: List[str] = []
        seen_r: Set[str] = set()
        for _, rts in target_groups:
            for r in rts:
                if r not in seen_r:
                    seen_r.add(r)
                    union_roots.append(r)
        if property_name == "NO_CATASTROPHIC_CANCELLATION":
            for nd in fn.nodes:
                if nd.op in (NumOp.LOG, NumOp.LOG2) and nd.id not in seen_r:
                    seen_r.add(nd.id)
                    union_roots.append(nd.id)
        fn_work = slice_function_to_roots(fn, union_roots, keep_outputs=orig_out_ids)

    work_ids = {n.id for n in fn_work.nodes}
    out_of_cone_unmodeled = sorted(pre_unknown_ids - work_ids)

    # GAP-02b: On large functions (>90 nodes) with multiple distinct targets, solve each target's
    # own minimal backward cone independently so one giant Z3 bit-blast never stalls all targets!
    # Soundness (R2): SAT is concretely verified; UNSAT is declared ONLY if EVERY target cone returns
    # UNSAT (and for NO_UNEXPECTED_NAN every float output is explicitly in `target_groups`!).
    if (
        _allow_per_target_split
        and property_name in (
            "NO_ZERO_DIV_OR_RCP_INF",
            "NO_SILENT_SATURATION_CORRUPTION",
            "NO_SHIFT_UB",
            "NO_UNEXPECTED_NAN",
            "NO_UNEXPECTED_INF",
            "NO_CATASTROPHIC_CANCELLATION",
        )
        and len(fn_work.nodes) > 90
        and len(target_groups) > 1
    ):
        per_cone_timeout = max(1500, int(timeout_ms) // min(len(target_groups), 6))
        any_unknown = False
        unknown_targets: List[str] = []
        agg_inferred_loads: Dict[str, str] = {}
        for tid, rts in target_groups:
            if (time.perf_counter() - t0) * 1000.0 > float(timeout_ms) * 1.25:
                any_unknown = True
                unknown_targets.append(tid)
                break
            sub_fn = slice_function_to_roots(fn_work, rts, keep_outputs=orig_out_ids)
            if len(sub_fn.nodes) >= len(fn_work.nodes):
                # Cannot reduce further; fall through to unified solve below.
                any_unknown = True
                break
            sub_ids = {n.id for n in sub_fn.nodes}
            sub_explicit_outs = tuple(o for o in orig_out_ids if o in sub_ids)
            sub_res = verify_property_smt(
                sub_fn,
                property_name=property_name,
                timeout_ms=per_cone_timeout,
                input_bounds=input_bounds,
                allow_neginf_inputs=allow_neginf_inputs,
                cancel_rel_tol=cancel_rel_tol,
                use_sound_div_sqrt_abstraction=use_sound_div_sqrt_abstraction,
                allow_raw_bit_nan=allow_raw_bit_nan,
                _allow_per_target_split=False,
                _explicit_out_ids=sub_explicit_outs,
                _pre_slice_unknown_ids=pre_unknown_ids,
                _target_node_ids={tid},
                _pre_slice_inferred_finite_loads=pre_inferred_finite_loads,
                _pre_slice_raw_bit_layouts=raw_bit_layouts_for_sev,
            )
            if sub_res.details and sub_res.details.get("inferred_finite_bit_loads"):
                agg_inferred_loads.update(sub_res.details["inferred_finite_bit_loads"])
            if sub_res.status == "SAT":
                new_details = dict(sub_res.details or {})
                new_details["cone_sliced_from_nodes"] = orig_node_count
                new_details["cone_sliced_to_nodes"] = len(sub_fn.nodes)
                if out_of_cone_unmodeled:
                    new_details["out_of_cone_unmodeled_nodes"] = out_of_cone_unmodeled[:32]
                return replace(
                    sub_res,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    details=new_details,
                )
            if sub_res.status != "UNSAT":
                any_unknown = True
                unknown_targets.append(tid)
        if not any_unknown:
            det: Dict[str, Any] = {
                "scope": "PER_TARGET_CONE_SMT",
                "cone_sliced_from_nodes": orig_node_count,
                "targets_proved_unsat": len(target_groups),
                "allow_raw_bit_nan": allow_raw_bit_nan,
            }
            if agg_inferred_loads:
                det["inferred_finite_bit_loads"] = agg_inferred_loads
            if out_of_cone_unmodeled:
                det["out_of_cone_unmodeled_nodes"] = out_of_cone_unmodeled[:32]
            return SMTCheckResult(
                property_name=property_name,
                function_name=fn.name,
                status="UNSAT",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                severity="SAFE",
                details=det,
            )
        if unknown_targets:
            det_u: Dict[str, Any] = {
                "scope": "PER_TARGET_CONE_SMT",
                "cone_sliced_from_nodes": orig_node_count,
                "unknown_targets": unknown_targets[:16],
                "allow_raw_bit_nan": allow_raw_bit_nan,
            }
            if agg_inferred_loads:
                det_u["inferred_finite_bit_loads"] = agg_inferred_loads
            if out_of_cone_unmodeled:
                det_u["out_of_cone_unmodeled_nodes"] = out_of_cone_unmodeled[:32]
            return SMTCheckResult(
                property_name=property_name,
                function_name=fn.name,
                status="UNKNOWN",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                severity="P2_CALLER_CONTRACT_VIOLATION",
                details=det_u,
            )

    fn = fn_work
    solver = z3.Solver()
    solver.set("timeout", int(timeout_ms))

    zenv, in_vars, guard_exprs, enc_meta = _encode_function_to_z3(
        fn,
        solver,
        assume_finite_inputs=True,
        input_bounds=input_bounds,
        allow_neginf_inputs=allow_neginf_inputs,
        use_sound_div_sqrt_abstraction=use_sound_div_sqrt_abstraction,
        allow_raw_bit_nan=allow_raw_bit_nan,
        _pre_slice_inferred_finite_loads=pre_inferred_finite_loads,
    )

    fn_node_ids = {n.id for n in fn.nodes}
    out_ids = [oid for oid in orig_out_ids if oid in fn_node_ids]
    if not fn.nodes:
        return SMTCheckResult(
            property_name=property_name, function_name=fn.name, status="UNSAT",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0, severity="SAFE",
        )

    goal_clauses = _build_goal_clauses(fn, property_name, zenv, guard_exprs, out_ids)
    if _target_node_ids is not None:
        goal_clauses = [(tid, cl) for (tid, cl) in goal_clauses if tid in _target_node_ids]
    scope_note = (
        "SYNTACTIC_PATTERNS_1_PM_ERF_TANH_EXP"
        if property_name == "NO_CATASTROPHIC_CANCELLATION"
        else ("PTX_SHIFT_CLAMPED_DEFINED" if (property_name == "NO_SHIFT_UB" and fn.backend == "ptx") else "FULL_CONE_SMT")
    )

    nmap_fn = fn.node_map()
    unmodeled_ids: Set[str] = set(enc_meta.get("unmodeled_node_ids") or ()) | (pre_unknown_ids - fn_node_ids)
    if property_name in ("NO_UNEXPECTED_NAN", "NO_UNEXPECTED_INF"):
        covered_goal_ids = {tid for (tid, _) in goal_clauses}
        for oid in out_ids:
            if _target_node_ids is not None and oid not in _target_node_ids:
                continue
            nd = nmap_fn.get(oid)
            if nd is not None and nd.dtype.is_float and oid not in covered_goal_ids:
                # Width-mismatched BV or narrow float without NaN/Inf check: fail closed unless FP4_E2M1 (no NaN/Inf encoding)
                if nd.dtype != NumType.FP4_E2M1:
                    unmodeled_ids.add(oid)

    def _backward_cone(roots: Sequence[str]) -> Set[str]:
        visited: Set[str] = set()
        stack: List[str] = [r for r in roots if r in nmap_fn]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            nd = nmap_fn.get(cur)
            if nd is None:
                continue
            for aid in nd.args:
                if aid not in visited:
                    stack.append(aid)
            for pg in nd.path_preds:
                if pg.pred_id not in visited:
                    stack.append(pg.pred_id)
        return visited

    data_adj_fn: Dict[str, List[str]] = {}
    for fn_n in fn.nodes:
        for aid in fn_n.args:
            data_adj_fn.setdefault(aid, []).append(fn_n.id)

    def _target_cone(target_id: str) -> Set[str]:
        roots = [target_id]
        if property_name == "NO_ZERO_DIV_OR_RCP_INF":
            for u in fn.nodes:
                if u.op == NumOp.SELECT and target_id in u.args:
                    roots.append(u.id)
        elif property_name == "NO_CATASTROPHIC_CANCELLATION":
            roots.extend(out_ids)
        return _backward_cone(roots)

    if not goal_clauses:
        # When no goal clauses exist (e.g. an integer-output kernel checked for NO_UNEXPECTED_NAN),
        # still fail closed on any unmodeled op except pure FP4_E2M1 store-packing bitcasts
        # (FP4_E2M1 has no NaN encoding).
        blocking_unmodeled = [
            nid for nid in unmodeled_ids
            if not (
                property_name == "NO_UNEXPECTED_NAN"
                and nid in nmap_fn
                and nmap_fn[nid].op == NumOp.BITCAST
                and nmap_fn[nid].args
                and nmap_fn.get(nmap_fn[nid].args[0]) is not None
                and nmap_fn[nmap_fn[nid].args[0]].dtype == NumType.FP4_E2M1
            )
        ]
        if blocking_unmodeled:
            return SMTCheckResult(
                property_name=property_name, function_name=fn.name, status="UNKNOWN",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0, severity="P2_CALLER_CONTRACT_VIOLATION",
                details={"reason": "unmodeled_ops_present", "unmodeled_nodes": sorted(blocking_unmodeled), "scope": scope_note},
            )
        return SMTCheckResult(
            property_name=property_name, function_name=fn.name, status="UNSAT",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0, severity="SAFE",
            details={"scope": scope_note},
        )

    all_goal_cone: Set[str] = set()
    for tid, _ in goal_clauses:
        all_goal_cone.update(_target_cone(tid))
    unmodeled_in_goal_cone = sorted(unmodeled_ids & all_goal_cone)
    out_of_cone_unmodeled = sorted(unmodeled_ids - all_goal_cone)
    bounds_map = input_bounds or {}
    neginf_allowed = set(allow_neginf_inputs or ())
    _e2m1_set = frozenset((0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0, 6.0, -6.0))

    def _peer_val_satisfies_contract(val: float, in_nid: str, dt_in: NumType) -> bool:
        if math.isnan(val):
            return False
        if math.isinf(val):
            return val < 0 and in_nid in neginf_allowed
        if dt_in == NumType.E8M0:
            if not (2.0**-127 <= val <= 2.0**127):
                return False
            if math.frexp(val)[0] != 0.5:
                return False
        elif dt_in == NumType.FP4_E2M1:
            if val not in _e2m1_set:
                return False
        elif dt_in == NumType.FP8_E4M3FN and abs(val) > 448.0:
            return False
        elif dt_in == NumType.FP8_E4M3FNUZ and abs(val) > 240.0:
            return False
        if in_nid in bounds_map:
            lo, hi = bounds_map[in_nid]
            if not (lo <= val <= hi):
                return False
        return True

    def _verify_model(model: z3.ModelRef, target_id: str) -> Optional[SMTCheckResult]:
        t_cone = _target_cone(target_id)
        if unmodeled_ids & t_cone:
            return None
        w_in: Dict[str, Any] = {}
        w_hex: Dict[str, str] = {}
        in_types: Dict[str, NumType] = {}
        for nid, (var, dt) in in_vars.items():
            val, hstr = _z3_extract_fp_value(model, var, dt)
            w_in[nid] = val
            w_hex[nid] = hstr
            in_types[nid] = dt
        p_choices = _extract_phi_choices(model, enc_meta["phi_vars"])

        # Candidate concrete cross-lane realizations `(uniform_k_lanes, xl_map, peer_inputs)`:
        # 1. Single-lane identity `(1, {}, {})`.
        # 2. Topological N-lane equal-input replay `(k, {}, {})` directly inside `eval_concrete_ieee` (P3-1b)!
        # 3. Contract-verified peer-lane witness `(None, peer_cand, peer_inputs)` for SHFL/REDUCE_MAX/MIN (P3-1a)!
        replay_candidates: List[Tuple[Optional[int], Dict[str, Any], Dict[str, Any]]] = [(1, {}, {})]
        xl_vars = enc_meta.get("cross_lane_vars") or {}
        if xl_vars:
            if any(xop == NumOp.REDUCE_SUM and xdt.is_float for _, xdt, xop, _ in xl_vars.values()):
                for k_lanes in (2, 4, 8, 16, 64, 256, 1024):
                    replay_candidates.append((k_lanes, {}, {}))

            base_env, _ = eval_concrete_ieee(fn, w_in, phi_choices=p_choices)
            # P4-2: Only allow single-node peer-lane replay when the target cone contains AT MOST ONE
            # cross-lane node — guaranteeing that [lane0=w_in, lane1=w_in[src:=peer]] is jointly realizable
            # across every node in the cone (never mixing peer MAX with 1-lane SUM!).
            xl_in_cone = [xnid for xnid in xl_vars if xnid in t_cone]
            peer_cand: Dict[str, Any] = {}
            peer_inputs: Dict[str, Any] = {}
            if len(xl_in_cone) == 1:
                xnid = xl_in_cone[0]
                xvar, xdt, xop, xsrc = xl_vars[xnid]
                if xop in (NumOp.SHFL, NumOp.REDUCE_MAX, NumOp.REDUCE_MIN) and xdt.is_float:
                    src_node = nmap_fn.get(xsrc)
                    if src_node is not None:
                        xv_raw, _ = _z3_extract_fp_value(model, xvar, xdt)
                        xv = float(xv_raw)
                        sv = float(base_env.get(xsrc, 0.0))
                        order_ok = True
                        if xop == NumOp.REDUCE_MAX and not (math.isnan(sv) or xv >= sv):
                            order_ok = False
                        if xop == NumOp.REDUCE_MIN and not (math.isnan(sv) or xv <= sv):
                            order_ok = False
                        if order_ok:
                            if src_node.op in (NumOp.INPUT, NumOp.LOAD):
                                if _peer_val_satisfies_contract(xv, src_node.id, src_node.dtype):
                                    peer_cand[xnid] = xv
                                    peer_inputs[xnid] = {"source_input": src_node.id, "peer_value": xv}
                            elif src_node.op == NumOp.ABS and src_node.args:
                                inner_n = nmap_fn.get(src_node.args[0])
                                if inner_n is not None and inner_n.op in (NumOp.INPUT, NumOp.LOAD) and xv >= 0.0:
                                    if _peer_val_satisfies_contract(xv, inner_n.id, inner_n.dtype):
                                        peer_cand[xnid] = xv
                                        peer_inputs[xnid] = {"source_input": inner_n.id, "peer_value": xv}
                                    elif _peer_val_satisfies_contract(-xv, inner_n.id, inner_n.dtype):
                                        peer_cand[xnid] = xv
                                        peer_inputs[xnid] = {"source_input": inner_n.id, "peer_value": -xv}
            if peer_cand:
                replay_candidates.append((2, peer_cand, peer_inputs))

        c_env: Dict[str, Any] = {}
        c_events: List[Dict[str, Any]] = []
        obs: Any = None
        mpfr_ref_str: Optional[str] = None
        mpfr_rel: Optional[float] = None
        confirmed = False
        used_xl: Dict[str, Any] = {}
        used_k: Optional[int] = None
        used_peer_inputs: Dict[str, Any] = {}

        for k_lanes, xl_map, p_in_map in replay_candidates:
            c_env, c_events = eval_concrete_ieee(
                fn,
                w_in,
                phi_choices=p_choices,
                cross_lane_vals=xl_map,
                uniform_k_lanes=(k_lanes if (k_lanes is not None and k_lanes >= 2 and not xl_map) else None),
            )
            if any(e["kind"] == "UNMODELED_OP" and e.get("node_id") in t_cone for e in c_events):
                continue
            obs_id = (
                target_id
                if (property_name in ("NO_UNEXPECTED_NAN", "NO_UNEXPECTED_INF", "NO_SILENT_SATURATION_CORRUPTION") or not out_ids)
                else out_ids[0]
            )
            obs = c_env.get(obs_id)
            mpfr_ref_str = None
            mpfr_rel = None
            if property_name == "NO_UNEXPECTED_NAN":
                confirmed = isinstance(obs, float) and math.isnan(obs)
            elif property_name == "NO_UNEXPECTED_INF":
                confirmed = isinstance(obs, float) and math.isinf(obs)
            elif property_name == "NO_SILENT_SATURATION_CORRUPTION":
                confirmed = any(
                    e["kind"] == "SILENT_SATURATION_CORRUPTION" and e.get("node_id") == target_id
                    for e in c_events
                )
            elif property_name == "NO_ZERO_DIV_OR_RCP_INF":
                confirmed = any(
                    e["kind"] == "ZERO_DIV_OR_RCP_INF" and e.get("node_id") == target_id
                    for e in c_events
                )
            elif property_name == "NO_SHIFT_UB":
                confirmed = any(
                    e["kind"] == "SHIFT_UB" and e.get("node_id") == target_id
                    for e in c_events
                )
            elif property_name == "NO_CATASTROPHIC_CANCELLATION":
                has_narrow_quant = any(
                    n.op in (NumOp.CAST, NumOp.SAT_CAST)
                    and (n.target_dtype in (NumType.FP4_E2M1, NumType.FP8_E4M3FN, NumType.FP8_E4M3FNUZ, NumType.E8M0))
                    for n in fn.nodes
                )
                if not has_narrow_quant:
                    m_env = eval_mpfr200(fn, w_in, phi_choices=p_choices)
                    confirmed, obs_id, obs, mpfr_ref_str, mpfr_rel = _confirm_cancellation_concrete(
                        fn=fn,
                        nmap=nmap_fn,
                        c_env=c_env,
                        m_env=m_env,
                        target_id=target_id,
                        out_ids=out_ids,
                        cancel_rel_tol=cancel_rel_tol,
                        data_adj=data_adj_fn,
                    )
            if confirmed:
                used_xl = xl_map
                used_k = k_lanes
                used_peer_inputs = p_in_map
                break

        if not confirmed:
            return None
        sev = classify_witness_severity(
            w_in,
            in_types,
            allow_neginf_inputs or (),
            raw_bit_layouts=raw_bit_layouts_for_sev,
        )
        inferred_applied = dict(enc_meta.get("inferred_finite_bit_loads") or {})
        det: Dict[str, Any] = {
            "concrete_events": c_events,
            "phi_choices": p_choices,
            "scope": scope_note,
            "allow_raw_bit_nan": allow_raw_bit_nan,
        }
        if property_name in ("NO_CATASTROPHIC_CANCELLATION", "NO_UNEXPECTED_NAN", "NO_UNEXPECTED_INF", "NO_SILENT_SATURATION_CORRUPTION"):
            det["observed_output_node_id"] = obs_id
        if inferred_applied:
            det["inferred_finite_bit_loads"] = inferred_applied
        if xl_vars and used_k is not None:
            det["assumed_lanes"] = used_k
        if used_xl:
            det["cross_lane_vals"] = used_xl
        if used_peer_inputs:
            det["peer_lane_inputs"] = used_peer_inputs
        if out_of_cone_unmodeled:
            det["out_of_cone_unmodeled_nodes"] = out_of_cone_unmodeled
        int_readings: Dict[str, str] = {}
        for nid, val in w_in.items():
            dt_i = in_types.get(nid)
            if dt_i is not None and dt_i.is_int and nid in bounds_map:
                lo_b, hi_b = bounds_map[nid]
                s_val = int(val)
                u_val = _signed_to_unsigned(s_val, dt_i.bitwidth)
                in_s = lo_b <= s_val <= hi_b
                in_u = lo_b <= u_val <= hi_b
                if in_s and in_u:
                    int_readings[nid] = "both"
                elif in_u:
                    int_readings[nid] = "unsigned"
                elif in_s:
                    int_readings[nid] = "signed"
        if int_readings:
            det["int_bounds_reading"] = int_readings
        return SMTCheckResult(
            property_name=property_name,
            function_name=fn.name,
            status="SAT",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            severity=sev,
            witness_inputs=w_in,
            witness_hex=w_hex,
            observed_output=str(obs),
            mpfr_reference=mpfr_ref_str,
            mpfr_rel_err=mpfr_rel,
            target_node_id=target_id,
            details=det,
        )

    probe_constraints: List[Any] = []
    if property_name == "NO_SILENT_SATURATION_CORRUPTION":
        # Probe the FP16 overflow corner before solving an unconstrained product.
        # This is a SAT hint only. The original bounds stay in base_assertions,
        # and a miss or a failed concrete replay always falls through.
        for nid, (var, dt) in in_vars.items():
            if dt == NumType.F16 and z3.is_fp(var) and nid not in (input_bounds or {}):
                probe_constraints.append(var == z3.FPVal(format_max_finite(dt.value), var.sort()))
    if property_name == "NO_CATASTROPHIC_CANCELLATION":
        for nid, (var, dt) in in_vars.items():
            if dt.is_float and z3.is_fp(var) and nid not in (input_bounds or {}):
                s = var.sort()
                probe_constraints.append(z3.fpGEQ(var, z3.FPVal(-32.0, s)))
                probe_constraints.append(z3.fpLEQ(var, z3.FPVal(32.0, s)))
        # Fast SAT probe hint: nudge tanh arguments past the exact saturation threshold
        # (never used for UNSAT; falls back to unconstrained solve if probe is UNSAT).
        for nd in fn.nodes:
            if nd.op == NumOp.TANH and nd.args:
                arg_e = zenv.get(nd.args[0])
                if arg_e is not None and z3.is_fp(arg_e):
                    _, hi_th = _erf_tanh_thresholds(nd.op, nd.dtype)
                    probe_constraints.append(z3.fpGEQ(z3.fpAbs(arg_e), z3.FPVal(hi_th, arg_e.sort())))

    # Optional 1-lane specialization probe (N=1 is a valid concrete execution; NEVER used to claim UNSAT!)
    single_lane_probe: List[Any] = []
    for _xnid, (xvar, _xdt, _xop, xsrc) in (enc_meta.get("cross_lane_vars") or {}).items():
        se = zenv.get(xsrc)
        if se is not None and xvar.sort() == se.sort():
            single_lane_probe.append(xvar == se)

    base_assertions = list(solver.assertions())

    # P4-1 Precondition vacuity guard: if `base_assertions` alone are UNSAT (e.g. empty/contradictory
    # `input_bounds`), NEVER emit vacuous UNSAT — fail closed to UNKNOWN!
    if base_assertions and input_bounds:
        sc_vac = z3.Solver()
        sc_vac.set("timeout", min(timeout_ms, 1500))
        sc_vac.set("random_seed", 42)
        sc_vac.add(*base_assertions)
        if sc_vac.check() == z3.unsat:
            return SMTCheckResult(
                property_name=property_name,
                function_name=fn.name,
                status="UNKNOWN",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                severity="P2_CALLER_CONTRACT_VIOLATION",
                details={"reason": "vacuous_preconditions_unsat", "scope": scope_note},
            )

    def _run_clause(extra_constraints: Sequence[Any], t_ms: int) -> Tuple[Any, Optional[z3.ModelRef]]:
        # Solvers in the default context share AST state across earlier queries.
        # Isolate cross-lane saturation checks so the unrestricted bit-blast
        # does not depend on allocation history from a single-lane probe.
        isolate = bool(single_lane_probe) and property_name == "NO_SILENT_SATURATION_CORRUPTION"
        ctx = z3.Context() if isolate else None
        sc = z3.Solver(ctx=ctx)
        sc.set("timeout", int(t_ms))
        sc.set("random_seed", 42)
        constraints = [*base_assertions, *extra_constraints]
        if ctx is not None:
            constraints = [c.translate(ctx) for c in constraints]
        sc.add(*constraints)
        r = sc.check()
        if r != z3.sat:
            return r, None
        model = sc.model()
        # Concrete replay and CEGAR blocking use the original input symbols.
        return r, model.translate(solver.ctx) if ctx is not None else model

    def _model_blocking_clause(model: z3.ModelRef) -> Optional[Any]:
        diffs: List[Any] = []
        for nid, (var, _dt) in in_vars.items():
            ev = model.eval(var, model_completion=True)
            diffs.append(var != ev)
        for sels in enc_meta["phi_vars"].values():
            for sel in sels:
                ev = model.eval(sel, model_completion=True)
                diffs.append(sel != ev)
        return z3.Or(*diffs) if diffs else None

    any_unknown = False
    spurious_abstract = False
    for target_id, clause in goal_clauses:
        if single_lane_probe:
            s_res, s_mod = _run_clause([clause, *single_lane_probe, *probe_constraints], min(timeout_ms, 1500))
            if s_res == z3.sat and s_mod is not None:
                hit = _verify_model(s_mod, target_id)
                if hit is not None:
                    return hit

        if property_name == "NO_CATASTROPHIC_CANCELLATION":
            # Sound SAT-only probes (NEVER used for UNSAT):
            # 1) Keep non-ancestor float inputs (e.g. `x3` multiplier in `gelu_and_mul`) away from 0.0
            #    and bound ERF ancestors inside [-11, 11] so the exact MPFR output stays normal.
            # 2) If non-ancestor float inputs feed EXP/EXP2 (e.g. `A_log` in `exp(-exp(A_log)*softplus(x))`),
            #    try a moderate positive exponent [15, 22] so outer `exp(-...)` exposes the softplus zeroing
            #    with a normal finite MPFR reference value (no underflow).
            anc_t = _backward_cone([target_id])
            has_erf_anc = any(
                (nd_a := nmap_fn.get(aid)) is not None and nd_a.op == NumOp.ERF
                for aid in anc_t
            )
            other_fp = [
                (nid, var)
                for nid, (var, dt) in in_vars.items()
                if dt.is_float and z3.is_fp(var) and nid not in anc_t and nid not in (input_bounds or {})
            ]
            if other_fp or has_erf_anc:
                p_nz: List[Any] = list(probe_constraints)
                if has_erf_anc:
                    for nid, (var, dt) in in_vars.items():
                        if dt.is_float and z3.is_fp(var) and nid in anc_t and nid not in (input_bounds or {}):
                            s = var.sort()
                            p_nz.append(z3.fpGEQ(var, z3.FPVal(-11.0, s)))
                            p_nz.append(z3.fpLEQ(var, z3.FPVal(11.0, s)))
                for _nid, var in other_fp:
                    s = var.sort()
                    p_nz.append(z3.fpGEQ(z3.fpAbs(var), z3.FPVal(1.0, s)))
                    p_nz.append(z3.fpLEQ(z3.fpAbs(var), z3.FPVal(8.0, s)))
                p1_res, p1_mod = _run_clause([clause, *p_nz], min(timeout_ms, 2000))
                if p1_res == z3.sat and p1_mod is not None:
                    hit = _verify_model(p1_mod, target_id)
                    if hit is not None:
                        return hit

                exp_anc_ids: Set[str] = set()
                for fn_n in fn.nodes:
                    if fn_n.op in (NumOp.EXP, NumOp.EXP2) and fn_n.id not in anc_t:
                        exp_anc_ids |= _backward_cone([fn_n.id])
                exp_other_fp = [(nid, var) for nid, var in other_fp if nid in exp_anc_ids]
                if exp_other_fp:
                    p_exp: List[Any] = list(probe_constraints)
                    for nid, (var, dt) in in_vars.items():
                        if dt.is_float and z3.is_fp(var) and nid in anc_t and nid not in (input_bounds or {}):
                            s = var.sort()
                            p_exp.append(z3.fpGEQ(var, z3.FPVal(-20.0, s)))
                            p_exp.append(z3.fpLEQ(var, z3.FPVal(20.0, s)))
                    for nid, var in other_fp:
                        s = var.sort()
                        if nid in exp_anc_ids:
                            p_exp.append(z3.fpGEQ(var, z3.FPVal(18.0, s)))
                            p_exp.append(z3.fpLEQ(var, z3.FPVal(24.0, s)))
                        else:
                            p_exp.append(z3.fpGEQ(z3.fpAbs(var), z3.FPVal(1.0, s)))
                            p_exp.append(z3.fpLEQ(z3.fpAbs(var), z3.FPVal(8.0, s)))
                    p2_res, p2_mod = _run_clause([clause, *p_exp], min(timeout_ms, 2000))
                    if p2_res == z3.sat and p2_mod is not None:
                        hit = _verify_model(p2_mod, target_id)
                        if hit is not None:
                            return hit

        if probe_constraints:
            p_res, p_mod = _run_clause([clause, *probe_constraints], min(timeout_ms, 2500))
            if p_res == z3.sat and p_mod is not None:
                hit = _verify_model(p_mod, target_id)
                if hit is not None:
                    return hit

        res, mod = _run_clause([clause], timeout_ms)
        if res == z3.sat and mod is not None:
            hit = _verify_model(mod, target_id)
            if hit is not None:
                return hit
            # Bounded CEGAR refinement: block spurious abstract witness and retry up to 3 times.
            # Soundness invariant: after adding any blocking clause we NEVER return UNSAT —
            # only a concrete-confirmed SAT or UNKNOWN!
            blocks: List[Any] = []
            cur_mod = mod
            for _ in range(3):
                blk = _model_blocking_clause(cur_mod)
                if blk is None:
                    break
                blocks.append(blk)
                r2, m2 = _run_clause([clause, *blocks], min(timeout_ms, 2500))
                if r2 == z3.sat and m2 is not None:
                    hit2 = _verify_model(m2, target_id)
                    if hit2 is not None:
                        return hit2
                    cur_mod = m2
                else:
                    break
            spurious_abstract = True
            any_unknown = True
        elif res == z3.unknown:
            any_unknown = True

    # Real exact bit-blasted fpDiv/fpSqrt fallback when relational abstraction produced a spurious model!
    if spurious_abstract and use_sound_div_sqrt_abstraction and not unmodeled_in_goal_cone:
        has_div_sqrt = any(n.op in (NumOp.RCP, NumOp.DIV, NumOp.SQRT, NumOp.RSQRT) for n in fn.nodes)
        if has_div_sqrt:
            return verify_property_smt(
                fn,
                property_name=property_name,
                timeout_ms=timeout_ms,
                input_bounds=input_bounds,
                allow_neginf_inputs=allow_neginf_inputs,
                cancel_rel_tol=cancel_rel_tol,
                use_sound_div_sqrt_abstraction=False,
                allow_raw_bit_nan=allow_raw_bit_nan,
                _allow_per_target_split=False,
                _explicit_out_ids=tuple(orig_out_ids),
                _pre_slice_unknown_ids=pre_unknown_ids,
                _target_node_ids=_target_node_ids,
                _pre_slice_inferred_finite_loads=pre_inferred_finite_loads,
                _pre_slice_raw_bit_layouts=raw_bit_layouts_for_sev,
            )

    inferred_applied_final = dict(enc_meta.get("inferred_finite_bit_loads") or {})
    if unmodeled_in_goal_cone:
        det_unm: Dict[str, Any] = {
            "reason": "unmodeled_ops_present",
            "unmodeled_nodes": unmodeled_in_goal_cone,
            "scope": scope_note,
            "allow_raw_bit_nan": allow_raw_bit_nan,
        }
        if inferred_applied_final:
            det_unm["inferred_finite_bit_loads"] = inferred_applied_final
        return SMTCheckResult(
            property_name=property_name,
            function_name=fn.name,
            status="UNKNOWN",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            severity="P2_CALLER_CONTRACT_VIOLATION",
            details=det_unm,
        )

    # Defense-in-depth vacuous PathGuard check: before claiming UNSAT, verify every non-trivial
    # path guard protecting a goal clause is satisfiable under `base_assertions`.
    if not any_unknown:
        checked_guards: Set[int] = set()
        for tid, _ in goal_clauses:
            ge = guard_exprs.get(tid)
            if ge is None or z3.is_true(ge):
                continue
            ge_key = ge.get_id()
            if ge_key in checked_guards:
                continue
            checked_guards.add(ge_key)
            sc_g = z3.Solver()
            sc_g.set("timeout", min(timeout_ms, 1500))
            sc_g.set("random_seed", 42)
            sc_g.add(*base_assertions, ge)
            if sc_g.check() == z3.unsat:
                det_vg: Dict[str, Any] = {
                    "reason": "vacuous_path_guard",
                    "vacuous_target": tid,
                    "scope": scope_note,
                    "allow_raw_bit_nan": allow_raw_bit_nan,
                }
                if inferred_applied_final:
                    det_vg["inferred_finite_bit_loads"] = inferred_applied_final
                return SMTCheckResult(
                    property_name=property_name,
                    function_name=fn.name,
                    status="UNKNOWN",
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    severity="P2_CALLER_CONTRACT_VIOLATION",
                    details=det_vg,
                )

    final_det: Dict[str, Any] = {
        "scope": scope_note,
        "allow_raw_bit_nan": allow_raw_bit_nan,
    }
    if inferred_applied_final:
        final_det["inferred_finite_bit_loads"] = inferred_applied_final
    if out_of_cone_unmodeled:
        final_det["out_of_cone_unmodeled_nodes"] = out_of_cone_unmodeled
    return SMTCheckResult(
        property_name=property_name,
        function_name=fn.name,
        status="UNKNOWN" if any_unknown else "UNSAT",
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        severity="SAFE" if not any_unknown else "P2_CALLER_CONTRACT_VIOLATION",
        details=final_det,
    )


def verify_cross_backend_equivalence(
    fn_a: NumFunction,
    fn_b: NumFunction,
    abs_tol: float = 1e-4,
    timeout_ms: int = 5000,
    input_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
) -> SMTCheckResult:
    """Property 6 (`CROSS_BACKEND_EQUIVALENCE`): find a concrete-verified input where two functions diverge."""
    t0 = time.perf_counter()
    if fn_a.canonical_sha256() == fn_b.canonical_sha256():
        return SMTCheckResult(
            property_name="CROSS_BACKEND_EQUIVALENCE",
            function_name=f"{fn_a.name} vs {fn_b.name}",
            status="UNSAT",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            severity="SAFE",
            details={"reason": "identical_canonical_ir"},
        )

    solver = z3.Solver()
    solver.set("timeout", int(timeout_ms))
    solver.set("random_seed", 42)

    zenv_a, in_a, _, meta_a = _encode_function_to_z3(
        fn_a, solver, prefix="a_", assume_finite_inputs=True, input_bounds=input_bounds
    )
    shared: Dict[str, Any] = {}
    a_in_list = list(in_a.items())
    b_in_nodes = [n for n in fn_b.nodes if n.op in (NumOp.INPUT, NumOp.LOAD)]
    for idx, b_node in enumerate(b_in_nodes):
        if idx < len(a_in_list):
            shared[b_node.id] = a_in_list[idx][1][0]

    zenv_b, _, _, meta_b = _encode_function_to_z3(
        fn_b, solver, prefix="b_", shared_inputs=shared, assume_finite_inputs=True
    )

    out_a = zenv_a[fn_a.outputs[0] if fn_a.outputs else fn_a.nodes[-1].id]
    out_b = zenv_b[fn_b.outputs[0] if fn_b.outputs else fn_b.nodes[-1].id]

    def _diverge_for(tol: float) -> Any:
        if z3.is_fp(out_a) and z3.is_fp(out_b):
            s = out_a.sort()
            ob_s = out_b if out_b.sort() == s else z3.fpToFP(z3.RNE(), out_b, s)
            return z3.Or(
                z3.fpIsNaN(out_a) != z3.fpIsNaN(ob_s),
                z3.fpIsInf(out_a) != z3.fpIsInf(ob_s),
                z3.And(
                    z3.Not(z3.fpIsNaN(out_a)),
                    z3.Not(z3.fpIsNaN(ob_s)),
                    z3.fpGT(z3.fpAbs(z3.fpSub(z3.RNE(), out_a, ob_s)), z3.FPVal(tol, s)),
                ),
            )
        return out_a != out_b

    def _check_eq_model(m: z3.ModelRef) -> Optional[SMTCheckResult]:
        w_in, w_hex, in_types = {}, {}, {}
        for nid, (var, dt) in in_a.items():
            val, hstr = _z3_extract_fp_value(m, var, dt)
            w_in[nid] = val
            w_hex[nid] = hstr
            in_types[nid] = dt
        p_a = _extract_phi_choices(m, meta_a["phi_vars"])
        p_b = _extract_phi_choices(m, meta_b["phi_vars"])
        env_a, ev_a = eval_concrete_ieee(fn_a, w_in, phi_choices=p_a)
        w_in_b = {b_node.id: w_in[a_in_list[i][0]] for i, b_node in enumerate(b_in_nodes) if i < len(a_in_list)}
        env_b, ev_b = eval_concrete_ieee(fn_b, w_in_b, phi_choices=p_b)
        oa = env_a.get(fn_a.outputs[0] if fn_a.outputs else fn_a.nodes[-1].id)
        ob = env_b.get(fn_b.outputs[0] if fn_b.outputs else fn_b.nodes[-1].id)

        unmodeled = any(e["kind"] == "UNMODELED_OP" for e in ev_a + ev_b)
        if unmodeled:
            return None
        actually_diverges = False
        if isinstance(oa, float) and isinstance(ob, float):
            if math.isnan(oa) != math.isnan(ob):
                actually_diverges = True
            elif math.isinf(oa) != math.isinf(ob):
                actually_diverges = True
            elif math.isinf(oa) and math.isinf(ob):
                actually_diverges = (oa > 0) != (ob > 0)
            elif not math.isnan(oa) and not math.isnan(ob):
                actually_diverges = abs(oa - ob) > abs_tol
        else:
            actually_diverges = (oa != ob)

        if actually_diverges:
            return SMTCheckResult(
                property_name="CROSS_BACKEND_EQUIVALENCE",
                function_name=f"{fn_a.name} vs {fn_b.name}",
                status="SAT",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                severity=classify_witness_severity(w_in, in_types),
                witness_inputs=w_in,
                witness_hex=w_hex,
                observed_output={"backend_a": str(oa), "backend_b": str(ob)},
                details={"backend_a": fn_a.backend, "backend_b": fn_b.backend, "abs_tol": abs_tol},
            )
        return None

    base_eq = list(solver.assertions())
    # Fast coarse probe first when abs_tol < 16.0 (avoids rounding-tie spurious models like FP8 240.5 -> 240)
    if z3.is_fp(out_a) and z3.is_fp(out_b) and abs_tol < 16.0:
        sp = z3.Solver()
        sp.set("timeout", min(timeout_ms, 1500))
        sp.set("random_seed", 42)
        sp.add(*base_eq, _diverge_for(16.0))
        if sp.check() == z3.sat:
            hit = _check_eq_model(sp.model())
            if hit is not None:
                return hit

    solver.add(_diverge_for(abs_tol))
    res = solver.check()
    if res == z3.sat:
        cur_m = solver.model()
        hit = _check_eq_model(cur_m)
        if hit is not None:
            return hit
        # Bounded CEGAR retry (never returns UNSAT after adding blocking clauses!)
        for _ in range(3):
            diffs = [var != cur_m.eval(var, model_completion=True) for _nid, (var, _dt) in in_a.items()]
            if not diffs:
                break
            solver.add(z3.Or(*diffs))
            if solver.check() == z3.sat:
                cur_m = solver.model()
                hit2 = _check_eq_model(cur_m)
                if hit2 is not None:
                    return hit2
            else:
                break
        return SMTCheckResult(
            property_name="CROSS_BACKEND_EQUIVALENCE",
            function_name=f"{fn_a.name} vs {fn_b.name}",
            status="UNKNOWN",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            severity="P2_CALLER_CONTRACT_VIOLATION",
            details={"reason": "concrete_replay_agreed_spurious_envelope_model"},
        )

    if meta_a["has_unmodeled_ops"] or meta_b["has_unmodeled_ops"]:
        return SMTCheckResult(
            property_name="CROSS_BACKEND_EQUIVALENCE",
            function_name=f"{fn_a.name} vs {fn_b.name}",
            status="UNKNOWN",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            severity="P2_CALLER_CONTRACT_VIOLATION",
            details={"reason": "unmodeled_ops_present"},
        )

    return SMTCheckResult(
        property_name="CROSS_BACKEND_EQUIVALENCE",
        function_name=f"{fn_a.name} vs {fn_b.name}",
        status="UNSAT" if res == z3.unsat else "UNKNOWN",
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        severity="SAFE" if res == z3.unsat else "P2_CALLER_CONTRACT_VIOLATION",
    )


ALL_SAFETY_PROPERTIES: Tuple[str, ...] = (
    "NO_UNEXPECTED_NAN",
    "NO_SILENT_SATURATION_CORRUPTION",
    "NO_ZERO_DIV_OR_RCP_INF",
    "NO_SHIFT_UB",
    "NO_CATASTROPHIC_CANCELLATION",
)
OPTIONAL_SAFETY_PROPERTIES: Tuple[str, ...] = (
    "NO_UNEXPECTED_INF",
)
ALL_KNOWN_SAFETY_PROPERTIES: Tuple[str, ...] = ALL_SAFETY_PROPERTIES + OPTIONAL_SAFETY_PROPERTIES


def verify_function_all_properties(
    fn: NumFunction,
    properties: Sequence[str] = ALL_SAFETY_PROPERTIES,
    timeout_ms: int = 5000,
    input_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    allow_neginf_inputs: Optional[Sequence[str]] = None,
    allow_raw_bit_nan: bool = False,
) -> List[SMTCheckResult]:
    return [
        verify_property_smt(
            fn,
            prop,
            timeout_ms=timeout_ms,
            input_bounds=input_bounds,
            allow_neginf_inputs=allow_neginf_inputs,
            allow_raw_bit_nan=allow_raw_bit_nan,
        )
        for prop in properties
    ]


def _worker_verify(args: Tuple[NumFunction, Sequence[str], int]) -> Tuple[str, List[SMTCheckResult]]:
    fn, props, timeout_ms = args
    return fn.name, verify_function_all_properties(fn, properties=props, timeout_ms=timeout_ms)


def verify_functions_parallel(
    functions: Sequence[NumFunction],
    properties: Sequence[str] = ALL_SAFETY_PROPERTIES,
    timeout_ms: int = 5000,
    max_workers: Optional[int] = None,
) -> Dict[str, List[SMTCheckResult]]:
    """Run Stage B Z3 verification in parallel across CPU cores (`multiprocessing`)."""
    if len(functions) <= 1 or (max_workers is not None and max_workers <= 1):
        return {fn.name: verify_function_all_properties(fn, properties, timeout_ms) for fn in functions}
    out: Dict[str, List[SMTCheckResult]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as ex:
        tasks = [(fn, tuple(properties), timeout_ms) for fn in functions]
        for fname, res_list in ex.map(_worker_verify, tasks):
            out[fname] = res_list
    return out
