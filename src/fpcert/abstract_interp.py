"""Stage A: Fast Abstract Interpretation over NumIR (< 50 ms / kernel) (v3.0).

Product abstract domain:
  - Extended real interval `[lo, hi]`
  - 9-bit IEEE-754 special-value bitmask `{+0, -0, +sub, -sub, +fin, -fin, +inf, -inf, NaN}`
  - FTZ (flush-to-zero) tracking for subnormals (`|x| < min_normal`)
  - Exact integer interval `[ilo, ihi]` for shift-UB detection (`shift < 0 || shift >= bitwidth`)
  - Control-flow guard & `SELECT` predicate refinement (`setp`/`selp`/`cmpf`/`@%p bra`)
  - Symbolic zero-provenance propagation (`zero_sources`) so canonical guards like
    `vecMax != 0.0f ? rcp(scale) : 0.0f` accurately eliminate all-zero-block alarms
    without masking genuinely unguarded zero divisions.

Stage A is designed as a fast, high-recall triage filter feeding suspicious cones
into Stage B (bit-exact Z3 QF_FP + QF_BV + MPFR-200).
"""
from __future__ import annotations

from fractions import Fraction
import math
import time
from dataclasses import dataclass, field
from enum import IntFlag
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from .hw_semantics import (
    format_max_finite,
    format_min_normal,
    format_ulp_one,
    lookup_satfinite_quirk,
)
from .numir import NumFunction, NumNode, NumOp, NumType, PathGuard


class SpecFlags(IntFlag):
    NONE = 0
    POS_ZERO = 1 << 0
    NEG_ZERO = 1 << 1
    POS_SUB = 1 << 2
    NEG_SUB = 1 << 3
    POS_FIN = 1 << 4
    NEG_FIN = 1 << 5
    POS_INF = 1 << 6
    NEG_INF = 1 << 7
    NAN = 1 << 8

    ZERO = POS_ZERO | NEG_ZERO
    SUB = POS_SUB | NEG_SUB
    FIN = POS_FIN | NEG_FIN
    INF = POS_INF | NEG_INF
    POS = POS_SUB | POS_FIN | POS_INF
    NEG = NEG_SUB | NEG_FIN | NEG_INF
    ALL_FINITE = ZERO | SUB | FIN
    ALL_NONNEG_FINITE = POS_ZERO | POS_SUB | POS_FIN
    ALL = ZERO | SUB | FIN | INF | NAN


@dataclass(frozen=True)
class AbsVal:
    dtype: NumType
    specs: SpecFlags
    lo: float = -math.inf
    hi: float = math.inf
    ilo: Optional[int] = None
    ihi: Optional[int] = None
    # Node IDs that vanish iff this value vanishes (under finite non-underflow arithmetic)
    zero_sources: FrozenSet[str] = field(default_factory=frozenset)
    # True if zero can ONLY arise from narrow-format (FP8/E8M0) underflow, not from all-zero input
    zero_only_from_narrow_underflow: bool = False
    # True if this value came from an exp/softplus tail that can underflow to 0 on realistic negative inputs
    from_exp_underflow: bool = False
    # True if value represents an erf/tanh/sigmoid output bounded in [-1, 1]
    bounded_unit_tail: bool = False
    # True if +-Inf can only arise from finite magnitude overflow (not rcp/div by zero)
    inf_from_finite_overflow: bool = False

    @property
    def may_be_zero(self) -> bool:
        return bool(self.specs & SpecFlags.ZERO)

    @property
    def may_be_subnormal(self) -> bool:
        return bool(self.specs & SpecFlags.SUB)

    @property
    def may_be_inf(self) -> bool:
        return bool(self.specs & SpecFlags.INF)

    @property
    def may_be_nan(self) -> bool:
        return bool(self.specs & SpecFlags.NAN)

    @property
    def may_be_neg(self) -> bool:
        return bool(self.specs & (SpecFlags.NEG_SUB | SpecFlags.NEG_FIN | SpecFlags.NEG_INF))

    @property
    def may_be_pos(self) -> bool:
        return bool(self.specs & (SpecFlags.POS_SUB | SpecFlags.POS_FIN | SpecFlags.POS_INF))

    @property
    def is_exact_zero(self) -> bool:
        return self.specs != SpecFlags.NONE and (self.specs & ~SpecFlags.ZERO) == SpecFlags.NONE

    @property
    def is_strictly_positive_finite(self) -> bool:
        return (
            not self.may_be_zero
            and not self.may_be_neg
            and not self.may_be_nan
            and not self.may_be_inf
            and self.lo > 0.0
        )


@dataclass(frozen=True)
class HazardFinding:
    hazard_kind: str  # UNEXPECTED_NAN, SILENT_SATURATION_CORRUPTION, ZERO_DIV_OR_RCP_INF, SHIFT_UB, CATASTROPHIC_CANCELLATION, MASKED_REDUCTION_NAN
    severity_hint: str  # P0_FINITE_NORMAL_INPUT, P1_EXTREME_FINITE_OR_SUBNORMAL, P2_CALLER_CONTRACT_VIOLATION
    node_id: str
    function_name: str
    source_line: int
    raw_inst: str
    summary: str
    details: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "hazard_kind": self.hazard_kind,
            "severity_hint": self.severity_hint,
            "node_id": self.node_id,
            "function_name": self.function_name,
            "source_line": self.source_line,
            "raw_inst": self.raw_inst,
            "summary": self.summary,
            "details": self.details,
        }


@dataclass(frozen=True)
class StageAResult:
    function_name: str
    backend: str
    target_arch: str
    elapsed_ms: float
    node_count: int
    hazards: Tuple[HazardFinding, ...]
    suspicious_roots: Tuple[str, ...]
    status: str  # SAFE_STAGE_A, SUSPECT_CONES_FOUND, or UNMODELED_OPS_PRESENT
    unmodeled_nodes: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, object]:
        out: Dict[str, object] = {
            "function_name": self.function_name,
            "backend": self.backend,
            "target_arch": self.target_arch,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "node_count": self.node_count,
            "status": self.status,
            "hazard_count": len(self.hazards),
            "suspicious_roots": list(self.suspicious_roots),
            "hazards": [h.to_dict() for h in self.hazards],
        }
        if self.unmodeled_nodes:
            out["unmodeled_nodes"] = list(self.unmodeled_nodes)
        return out


def _round_fraction_ieee(val: Fraction, dtype: NumType, rounding: str = "rn") -> float:
    """Zero-dependency exact IEEE-754 rounding of a Fraction for Stage A singleton folding."""
    if val == 0:
        return 0.0
    neg = val < 0
    aval = -val if neg else val
    fmt_params = {
        NumType.F16: (11, -14, 15),
        NumType.BF16: (8, -126, 127),
        NumType.F32: (24, -126, 127),
        NumType.F64: (53, -1022, 1023),
    }
    prec, emin, emax = fmt_params.get(dtype, (24, -126, 127))
    # Find floor(log2(aval)) exactly via bit_length
    num, den = aval.numerator, aval.denominator
    e = num.bit_length() - den.bit_length()
    if (num << max(0, -e)) < (den << max(0, e)):
        e -= 1
    if e > emax:
        # Overflow: rn/inf-directed -> inf; toward-zero / opposite -> max_finite
        r = (rounding or "rn").lower()[:2]
        if r == "rz" or (r == "rm" and not neg) or (r == "rp" and neg):
            mf = format_max_finite(dtype.value)
            return -mf if neg else mf
        return -math.inf if neg else math.inf
    ulp_exp = max(e, emin) - (prec - 1)
    if ulp_exp >= 0:
        scaled = aval / Fraction(1 << ulp_exp)
    else:
        scaled = aval * Fraction(1 << (-ulp_exp))
    q_floor = scaled.numerator // scaled.denominator
    rem = scaled - q_floor
    r = (rounding or "rn").lower()[:2]
    if rem == 0:
        q = q_floor
    elif r == "rp":
        q = q_floor if neg else (q_floor + 1)
    elif r == "rm":
        q = (q_floor + 1) if neg else q_floor
    elif r == "rz":
        q = q_floor
    else:  # rn (ties-to-even)
        if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and (q_floor & 1) == 1):
            q = q_floor + 1
        else:
            q = q_floor
    res_frac = (Fraction(q) * Fraction(1 << ulp_exp)) if ulp_exp >= 0 else (Fraction(q) / Fraction(1 << (-ulp_exp)))
    res_f = float(res_frac)
    if res_f > format_max_finite(dtype.value):
        return -math.inf if neg else math.inf
    return -res_f if neg else res_f


def _clamp_ptx_sat_absval(av: AbsVal, sat: bool) -> AbsVal:
    if not sat:
        return av
    if av.may_be_nan and not (av.specs & (SpecFlags.ALL_FINITE | SpecFlags.INF)):
        return AbsVal(dtype=av.dtype, specs=SpecFlags.POS_ZERO, lo=0.0, hi=0.0)
    lo = 0.0 if (math.isnan(av.lo) or av.lo < 0.0) else min(1.0, av.lo)
    hi = 0.0 if (math.isnan(av.hi) or av.hi < 0.0) else min(1.0, av.hi)
    if av.may_be_nan:
        lo = 0.0
    sp = SpecFlags.NONE
    if lo == 0.0:
        sp |= SpecFlags.POS_ZERO
    if hi > 0.0:
        sp |= SpecFlags.POS_FIN
    return AbsVal(dtype=av.dtype, specs=sp or SpecFlags.POS_ZERO, lo=lo, hi=hi)


def _absval_from_const(val: Optional[float], ival: Optional[int], dtype: NumType) -> AbsVal:
    if dtype.is_int:
        v = ival if ival is not None else (int(val) if val is not None and math.isfinite(val) else 0)
        specs = SpecFlags.POS_ZERO if v == 0 else (SpecFlags.POS_FIN if v > 0 else SpecFlags.NEG_FIN)
        return AbsVal(dtype=dtype, specs=specs, lo=float(v), hi=float(v), ilo=v, ihi=v)
    if val is None:
        return _absval_input_finite(dtype, "")
    if math.isnan(val):
        return AbsVal(dtype=dtype, specs=SpecFlags.NAN, lo=math.nan, hi=math.nan)
    if math.isinf(val):
        sp = SpecFlags.POS_INF if val > 0 else SpecFlags.NEG_INF
        return AbsVal(dtype=dtype, specs=sp, lo=val, hi=val)
    if val == 0.0:
        sp = SpecFlags.NEG_ZERO if math.copysign(1.0, val) < 0 else SpecFlags.POS_ZERO
        return AbsVal(dtype=dtype, specs=sp, lo=0.0, hi=0.0)
    min_norm = format_min_normal(dtype.value)
    if abs(val) < min_norm:
        sp = SpecFlags.POS_SUB if val > 0 else SpecFlags.NEG_SUB
    else:
        sp = SpecFlags.POS_FIN if val > 0 else SpecFlags.NEG_FIN
    return AbsVal(dtype=dtype, specs=sp, lo=val, hi=val)


def _absval_input_finite(dtype: NumType, node_id: str, include_specials: bool = False) -> AbsVal:
    """Default abstract value for kernel inputs: finite values within format bounds."""
    if dtype.is_int:
        bw = dtype.bitwidth
        if bw == 1:
            return AbsVal(dtype=dtype, specs=SpecFlags.POS_ZERO | SpecFlags.POS_FIN, lo=0.0, hi=1.0, ilo=0, ihi=1)
        lo_i = -(1 << (bw - 1))
        hi_i = (1 << (bw - 1)) - 1
        return AbsVal(
            dtype=dtype,
            specs=SpecFlags.ALL_FINITE,
            lo=float(lo_i),
            hi=float(hi_i),
            ilo=lo_i,
            ihi=hi_i,
            zero_sources=frozenset({node_id}) if node_id else frozenset(),
        )
    mx = format_max_finite(dtype.value)
    specs = SpecFlags.ALL if include_specials else SpecFlags.ALL_FINITE
    return AbsVal(
        dtype=dtype,
        specs=specs,
        lo=-mx if not include_specials else -math.inf,
        hi=mx if not include_specials else math.inf,
        zero_sources=frozenset({node_id}) if node_id else frozenset(),
    )


def _apply_ftz(v: AbsVal, ftz: bool) -> AbsVal:
    if not ftz or not v.dtype.is_float:
        return v
    sp = v.specs
    if sp & SpecFlags.POS_SUB:
        sp = (sp & ~SpecFlags.POS_SUB) | SpecFlags.POS_ZERO
    if sp & SpecFlags.NEG_SUB:
        sp = (sp & ~SpecFlags.NEG_SUB) | SpecFlags.NEG_ZERO
    return AbsVal(
        dtype=v.dtype,
        specs=sp,
        lo=v.lo,
        hi=v.hi,
        ilo=v.ilo,
        ihi=v.ihi,
        zero_sources=v.zero_sources,
        zero_only_from_narrow_underflow=v.zero_only_from_narrow_underflow,
        from_exp_underflow=v.from_exp_underflow,
        bounded_unit_tail=v.bounded_unit_tail,
    )


def _join(a: AbsVal, b: AbsVal, dtype: Optional[NumType] = None) -> AbsVal:
    dt = dtype or a.dtype
    sp = a.specs | b.specs
    lo = min(a.lo, b.lo) if not (math.isnan(a.lo) or math.isnan(b.lo)) else -math.inf
    hi = max(a.hi, b.hi) if not (math.isnan(a.hi) or math.isnan(b.hi)) else math.inf
    ilo = min(a.ilo, b.ilo) if (a.ilo is not None and b.ilo is not None) else None
    ihi = max(a.ihi, b.ihi) if (a.ihi is not None and b.ihi is not None) else None
    return AbsVal(
        dtype=dt,
        specs=sp,
        lo=lo,
        hi=hi,
        ilo=ilo,
        ihi=ihi,
        zero_sources=a.zero_sources | b.zero_sources,
        zero_only_from_narrow_underflow=(a.zero_only_from_narrow_underflow and b.zero_only_from_narrow_underflow),
        from_exp_underflow=(a.from_exp_underflow or b.from_exp_underflow),
        bounded_unit_tail=(a.bounded_unit_tail or b.bounded_unit_tail),
    )


def _refine_env_for_guard(
    env: Dict[str, AbsVal],
    nmap: Dict[str, NumNode],
    guard: PathGuard,
) -> Dict[str, AbsVal]:
    """Refine abstract environment using a predicate `pred_id == expected_truth`."""
    pred_node = nmap.get(guard.pred_id)
    if pred_node is None:
        return env
    # Handle NOT(inner)
    if pred_node.op == NumOp.NOT and pred_node.args:
        return _refine_env_for_guard(
            env, nmap, PathGuard(pred_id=pred_node.args[0], expected_truth=(not guard.expected_truth))
        )
    if len(pred_node.args) < 2:
        return env

    a_id, b_id = pred_node.args[0], pred_node.args[1]
    a_val = env.get(a_id)
    b_val = env.get(b_id)
    if a_val is None or b_val is None:
        return env

    op = pred_node.op
    truth = guard.expected_truth

    # Normalize effective comparison when guard is negated
    neg_map = {
        NumOp.CMP_EQ: NumOp.CMP_NE,
        NumOp.CMP_NE: NumOp.CMP_EQ,
        NumOp.CMP_LT: NumOp.CMP_GE,
        NumOp.CMP_LE: NumOp.CMP_GT,
        NumOp.CMP_GT: NumOp.CMP_LE,
        NumOp.CMP_GE: NumOp.CMP_LT,
    }
    eff_op = op if truth else neg_map.get(op, op)

    new_env = dict(env)

    def _strip_zero(target_id: str, keep_positive_only: bool = False) -> None:
        tv = new_env.get(target_id)
        if tv is None:
            return
        sp = tv.specs & ~SpecFlags.ZERO
        if keep_positive_only:
            sp = sp & ~(SpecFlags.NEG_SUB | SpecFlags.NEG_FIN | SpecFlags.NEG_INF)
        # Under FTZ / denorms_disabled, subnormals compare equal to 0.0, so x != 0 or x > 0 excludes subnormals!
        if pred_node.flags.ftz or pred_node.flags.denorms_disabled:
            sp &= ~SpecFlags.SUB
        min_nz = format_min_normal(tv.dtype.value)
        tn = nmap.get(target_id)
        if tn is not None and tn.op == NumOp.CAST and tn.args:
            src_n = nmap.get(tn.args[0])
            if src_n is not None and src_n.dtype.is_float and src_n.dtype.bitwidth < tv.dtype.bitwidth:
                min_nz = max(min_nz, format_min_normal(src_n.dtype.value) * format_ulp_one(src_n.dtype.value))
        new_lo = max(tv.lo, min_nz) if keep_positive_only else tv.lo
        new_env[target_id] = AbsVal(
            dtype=tv.dtype,
            specs=sp,
            lo=new_lo,
            hi=tv.hi,
            ilo=(max(tv.ilo, 1) if keep_positive_only and tv.ilo is not None else tv.ilo),
            ihi=tv.ihi,
            zero_sources=frozenset(),
            zero_only_from_narrow_underflow=False,
            from_exp_underflow=False,
            bounded_unit_tail=tv.bounded_unit_tail,
        )
        # Also propagate non-zero refinement to any node whose zero_sources is a subset of {target_id}
        # (e.g., SFValue = SFScale * vecMax / 6 after checking vecMax != 0.0)
        for nid, nv in list(new_env.items()):
            if nid == target_id or not nv.zero_sources:
                continue
            if target_id in nv.zero_sources and len(nv.zero_sources) == 1:
                if nv.zero_only_from_narrow_underflow:
                    # Narrowing (e.g. FP8 E4M3) could still underflow on tiny positive inputs,
                    # but zero from all-zero input is eliminated!
                    new_env[nid] = AbsVal(
                        dtype=nv.dtype,
                        specs=nv.specs & ~SpecFlags.ZERO,
                        lo=nv.lo,
                        hi=nv.hi,
                        ilo=nv.ilo,
                        ihi=nv.ihi,
                        zero_sources=frozenset(),
                        zero_only_from_narrow_underflow=True,
                        from_exp_underflow=nv.from_exp_underflow,
                        bounded_unit_tail=nv.bounded_unit_tail,
                    )
                else:
                    new_env[nid] = AbsVal(
                        dtype=nv.dtype,
                        specs=nv.specs & ~SpecFlags.ZERO,
                        lo=nv.lo,
                        hi=nv.hi,
                        ilo=nv.ilo,
                        ihi=nv.ihi,
                        zero_sources=frozenset(),
                        zero_only_from_narrow_underflow=False,
                        from_exp_underflow=False,
                        bounded_unit_tail=nv.bounded_unit_tail,
                    )

    # Case 1: comparison against zero (`a != 0`, `a > 0`, `0 != a`, `0 < a`)
    if b_val.is_exact_zero and eff_op in (NumOp.CMP_NE, NumOp.CMP_GT, NumOp.CMP_EQ):
        if eff_op == NumOp.CMP_NE:
            _strip_zero(a_id, keep_positive_only=(not a_val.may_be_neg))
        elif eff_op == NumOp.CMP_GT:
            _strip_zero(a_id, keep_positive_only=True)
        elif eff_op == NumOp.CMP_EQ:
            new_env[a_id] = AbsVal(dtype=a_val.dtype, specs=SpecFlags.POS_ZERO, lo=0.0, hi=0.0, ilo=0, ihi=0)
        return new_env
    if a_val.is_exact_zero and eff_op in (NumOp.CMP_NE, NumOp.CMP_LT, NumOp.CMP_EQ):
        if eff_op == NumOp.CMP_NE:
            _strip_zero(b_id, keep_positive_only=(not b_val.may_be_neg))
        elif eff_op == NumOp.CMP_LT:
            _strip_zero(b_id, keep_positive_only=True)
        elif eff_op == NumOp.CMP_EQ:
            new_env[b_id] = AbsVal(dtype=b_val.dtype, specs=SpecFlags.POS_ZERO, lo=0.0, hi=0.0, ilo=0, ihi=0)
        return new_env

    # Case 2: comparison against +-inf (`a != -inf`, `a != +inf`, `a > -inf`, `a < +inf`, and symmetric forms)
    def _strip_inf(target_id: str, target_val: AbsVal, is_neg_inf: bool) -> Dict[str, AbsVal]:
        inf_flag = SpecFlags.NEG_INF if is_neg_inf else SpecFlags.POS_INF
        sp = target_val.specs & ~inf_flag
        new_lo = -format_max_finite(target_val.dtype.value) if (is_neg_inf and math.isinf(target_val.lo)) else target_val.lo
        new_hi = format_max_finite(target_val.dtype.value) if ((not is_neg_inf) and math.isinf(target_val.hi)) else target_val.hi
        new_env[target_id] = AbsVal(
            dtype=target_val.dtype, specs=sp, lo=new_lo, hi=new_hi,
            ilo=target_val.ilo, ihi=target_val.ihi, zero_sources=target_val.zero_sources,
        )
        return new_env

    if math.isinf(b_val.lo) and b_val.lo == b_val.hi:
        if eff_op == NumOp.CMP_NE or (b_val.lo < 0 and eff_op == NumOp.CMP_GT) or (b_val.lo > 0 and eff_op == NumOp.CMP_LT):
            return _strip_inf(a_id, a_val, is_neg_inf=(b_val.lo < 0))
    if math.isinf(a_val.lo) and a_val.lo == a_val.hi:
        if eff_op == NumOp.CMP_NE or (a_val.lo < 0 and eff_op == NumOp.CMP_LT) or (a_val.lo > 0 and eff_op == NumOp.CMP_GT):
            return _strip_inf(b_id, b_val, is_neg_inf=(a_val.lo < 0))

    # Case 3: constant bound comparison (`a < c`, `a <= c`, `a >= c`, `a > c`, `a != c`)
    if b_val.lo == b_val.hi and math.isfinite(b_val.lo):
        c = b_val.lo
        ci = b_val.ilo
        if eff_op == NumOp.CMP_NE:
            # If `a != c`, any `sub(a, c)` or `sub(c, a)` in env cannot be zero!
            for nid, nv in list(new_env.items()):
                sn = nmap.get(nid)
                if sn is not None and sn.op == NumOp.SUB and len(sn.args) >= 2:
                    s0, s1 = sn.args[0], sn.args[1]
                    v0, v1 = new_env.get(s0), new_env.get(s1)
                    if (s0 == a_id and v1 is not None and v1.lo == v1.hi == c) or (
                        s1 == a_id and v0 is not None and v0.lo == v0.hi == c
                    ):
                        new_env[nid] = AbsVal(
                            dtype=nv.dtype,
                            specs=nv.specs & ~SpecFlags.ZERO,
                            lo=nv.lo,
                            hi=nv.hi,
                            ilo=nv.ilo,
                            ihi=nv.ihi,
                        )
        elif eff_op in (NumOp.CMP_LT, NumOp.CMP_LE):
            sp = a_val.specs & ~SpecFlags.POS_INF
            if c < 0:
                sp &= ~(SpecFlags.POS_FIN | SpecFlags.POS_SUB | SpecFlags.ZERO)
            elif c == 0 and eff_op == NumOp.CMP_LT:
                sp &= ~(SpecFlags.POS_FIN | SpecFlags.POS_SUB | SpecFlags.ZERO)
            new_ihi = (ci - 1 if eff_op == NumOp.CMP_LT else ci) if ci is not None else a_val.ihi
            if a_val.ihi is not None and new_ihi is not None:
                new_ihi = min(a_val.ihi, new_ihi)
            new_env[a_id] = AbsVal(
                dtype=a_val.dtype, specs=sp, lo=a_val.lo, hi=min(a_val.hi, c),
                ilo=a_val.ilo, ihi=new_ihi, zero_sources=a_val.zero_sources,
            )
        elif eff_op in (NumOp.CMP_GT, NumOp.CMP_GE):
            sp = a_val.specs & ~SpecFlags.NEG_INF
            if c > 0:
                sp &= ~(SpecFlags.NEG_FIN | SpecFlags.NEG_SUB | SpecFlags.ZERO)
            elif c == 0 and eff_op == NumOp.CMP_GT:
                sp &= ~(SpecFlags.NEG_FIN | SpecFlags.NEG_SUB | SpecFlags.ZERO)
            new_ilo = (ci + 1 if eff_op == NumOp.CMP_GT else ci) if ci is not None else a_val.ilo
            if a_val.ilo is not None and new_ilo is not None:
                new_ilo = max(a_val.ilo, new_ilo)
            new_env[a_id] = AbsVal(
                dtype=a_val.dtype, specs=sp, lo=max(a_val.lo, c), hi=a_val.hi,
                ilo=new_ilo, ihi=a_val.ihi, zero_sources=a_val.zero_sources,
            )

    return new_env


_NARROW_CAST_DEST_TYPES = frozenset({
    NumType.FP4_E2M1,
    NumType.FP8_E4M3FN,
    NumType.FP8_E4M3FNUZ,
    NumType.FP8_E5M2,
    NumType.E8M0,
    NumType.F16,
    NumType.BF16,
    NumType.I8,
})


def _narrow_cast_ancestors(fn: NumFunction) -> Set[str]:
    """Return all node IDs in `fn` that flow (data-flow) into a genuine narrowing downcast (FP8/FP4/E8M0/I8/F16/BF16)."""
    nmap = fn.node_map()
    roots: List[str] = []
    for n in fn.nodes:
        if n.op not in (NumOp.CAST, NumOp.SAT_CAST):
            continue
        dst_dt = n.target_dtype or n.dtype
        if dst_dt not in _NARROW_CAST_DEST_TYPES:
            continue
        if dst_dt in (NumType.F16, NumType.BF16) and n.args:
            src_n = nmap.get(n.args[0])
            if src_n is not None and src_n.dtype.bitwidth <= dst_dt.bitwidth:
                continue
        roots.append(n.id)
    visited: Set[str] = set()
    stack = list(roots)
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        nd = nmap.get(cur)
        if nd is not None:
            for aid in nd.args:
                if aid not in visited:
                    stack.append(aid)
    return visited


def _eval_node(
    node: NumNode,
    env: Dict[str, AbsVal],
    nmap: Dict[str, NumNode],
    fn: NumFunction,
    hazards: List[HazardFinding],
    assume_finite_inputs: bool = True,
    narrow_cast_ancestors: Optional[Set[str]] = None,
) -> AbsVal:
    # Apply dominating path guards before evaluating this node
    local_env = env
    for g in node.path_preds:
        local_env = _refine_env_for_guard(local_env, nmap, g)

    ftz = node.flags.ftz or node.flags.denorms_disabled or fn.denorms_disabled

    def arg(i: int) -> AbsVal:
        aid = node.args[i]
        return local_env.get(aid, _absval_input_finite(node.dtype, aid))

    op = node.op

    if op == NumOp.CONST:
        return _absval_from_const(node.const_val, node.const_int, node.dtype)

    if op in (NumOp.INPUT, NumOp.LOAD):
        # Respect explicit range hints in metadata if present (e.g. masked attention scores with -inf
        # or Triton `tt.make_range` bounded integer intervals).
        md = node.meta_dict()
        inc_spec = (not assume_finite_inputs) or (md.get("may_be_neginf") == "true")
        av = _absval_input_finite(node.dtype, node.id, include_specials=False)
        if node.dtype.is_int and "range_lo" in md and "range_hi" in md:
            try:
                rlo, rhi = int(md["range_lo"]), int(md["range_hi"])
                sp = SpecFlags.NONE
                if rhi > 0:
                    sp |= SpecFlags.POS_FIN
                if rlo < 0:
                    sp |= SpecFlags.NEG_FIN
                if rlo <= 0 <= rhi:
                    sp |= SpecFlags.POS_ZERO
                av = AbsVal(
                    dtype=node.dtype, specs=sp, lo=float(rlo), hi=float(rhi),
                    zero_sources=frozenset({node.id}) if (rlo <= 0 <= rhi) else frozenset(),
                )
            except ValueError:
                pass
        if md.get("may_be_neginf") == "true":
            av = AbsVal(
                dtype=av.dtype,
                specs=av.specs | SpecFlags.NEG_INF,
                lo=-math.inf,
                hi=av.hi,
                zero_sources=av.zero_sources,
            )
        elif inc_spec:
            av = _absval_input_finite(node.dtype, node.id, include_specials=True)
        return av

    if op in (NumOp.SPLAT, NumOp.SHFL, NumOp.BITCAST):
        if not node.args:
            return _absval_input_finite(node.dtype, node.id)
        if len(node.args) == 1:
            a0 = arg(0)
            return AbsVal(
                dtype=node.dtype, specs=a0.specs, lo=a0.lo, hi=a0.hi,
                ilo=a0.ilo, ihi=a0.ihi, zero_sources=a0.zero_sources,
                zero_only_from_narrow_underflow=a0.zero_only_from_narrow_underflow,
                from_exp_underflow=a0.from_exp_underflow,
                bounded_unit_tail=a0.bounded_unit_tail,
            )
        acc = arg(0)
        for i in range(1, len(node.args)):
            acc = _join(acc, arg(i), node.dtype)
        return acc

    if op == NumOp.ABS:
        a = arg(0)
        sp = SpecFlags.NONE
        if a.may_be_zero:
            sp |= SpecFlags.POS_ZERO
        if a.may_be_subnormal:
            sp |= SpecFlags.POS_SUB
        if a.specs & SpecFlags.FIN:
            sp |= SpecFlags.POS_FIN
        if a.may_be_inf:
            sp |= SpecFlags.POS_INF
        if a.may_be_nan:
            sp |= SpecFlags.NAN
        hi = max(abs(a.lo), abs(a.hi))
        lo = 0.0 if (a.lo <= 0.0 <= a.hi) else min(abs(a.lo), abs(a.hi))
        return AbsVal(
            dtype=node.dtype, specs=sp, lo=lo, hi=hi,
            zero_sources=a.zero_sources | frozenset({node.id}),
        )

    if op == NumOp.NEG:
        a = arg(0)
        sp = SpecFlags.NONE
        if a.specs & SpecFlags.POS_ZERO:
            sp |= SpecFlags.NEG_ZERO
        if a.specs & SpecFlags.NEG_ZERO:
            sp |= SpecFlags.POS_ZERO
        if a.specs & SpecFlags.POS_SUB:
            sp |= SpecFlags.NEG_SUB
        if a.specs & SpecFlags.NEG_SUB:
            sp |= SpecFlags.POS_SUB
        if a.specs & SpecFlags.POS_FIN:
            sp |= SpecFlags.NEG_FIN
        if a.specs & SpecFlags.NEG_FIN:
            sp |= SpecFlags.POS_FIN
        if a.specs & SpecFlags.POS_INF:
            sp |= SpecFlags.NEG_INF
        if a.specs & SpecFlags.NEG_INF:
            sp |= SpecFlags.POS_INF
        if a.may_be_nan:
            sp |= SpecFlags.NAN
        return AbsVal(
            dtype=node.dtype, specs=sp, lo=-a.hi, hi=-a.lo,
            ilo=(-a.ihi if a.ihi is not None else None),
            ihi=(-a.ilo if a.ilo is not None else None),
            zero_sources=a.zero_sources,
            bounded_unit_tail=a.bounded_unit_tail,
        )

    if op in (NumOp.MIN, NumOp.MAX):
        a, b = arg(0), arg(1)
        # Require at least one operand to be a finite CONST clamp bound (looking through NEG/SPLAT/CAST)
        # so attention row-max `tl.maximum(m_i, m_ij)` is never flooded as saturation corruption!
        def _is_finite_const_bound(nid: str, depth: int = 0) -> bool:
            if depth > 4:
                return False
            nd_b = nmap.get(nid)
            if nd_b is None:
                return False
            if nd_b.op == NumOp.CONST:
                return nd_b.const_val is not None and math.isfinite(nd_b.const_val)
            if nd_b.op in (NumOp.NEG, NumOp.SPLAT, NumOp.CAST) and nd_b.args:
                return _is_finite_const_bound(nd_b.args[0], depth + 1)
            return False

        has_const_bound = (
            (len(node.args) >= 1 and _is_finite_const_bound(node.args[0]))
            or (len(node.args) >= 2 and _is_finite_const_bound(node.args[1]))
        )
        if (
            not node.dtype.is_int
            and not node.flags.propagate_nan
            and has_const_bound
            and (a.may_be_nan or b.may_be_nan)
            and narrow_cast_ancestors is not None
            and node.id in narrow_cast_ancestors
        ):
            hazards.append(HazardFinding(
                hazard_kind="SILENT_SATURATION_CORRUPTION",
                severity_hint=(
                    "P1_EXTREME_FINITE_OR_SUBNORMAL"
                    if (a.zero_only_from_narrow_underflow and b.zero_only_from_narrow_underflow)
                    else "P0_FINITE_NORMAL_INPUT"
                ),
                node_id=node.id,
                function_name=fn.name,
                source_line=node.source_line,
                raw_inst=node.raw_inst,
                summary=(
                    f"Non-NaN-propagating `{op.value}` (`maxnum`/`minnum`) clamp feeding sub-8-bit "
                    f"quantization cast may silently swallow intermediate NaN into a finite clamp bound."
                ),
                details={"op": op.value, "args": list(node.args), "propagate_nan": False},
            ))
        if op == NumOp.MAX:
            lo = max(a.lo, b.lo)
            hi = max(a.hi, b.hi)
            ilo = max(a.ilo, b.ilo) if (a.ilo is not None and b.ilo is not None) else None
            ihi = max(a.ihi, b.ihi) if (a.ihi is not None and b.ihi is not None) else None
            sp = a.specs | b.specs
            if lo > 0.0:
                sp &= ~(SpecFlags.ZERO | SpecFlags.NEG_SUB | SpecFlags.NEG_FIN | SpecFlags.NEG_INF)
            zs = a.zero_sources & b.zero_sources
            if a.lo >= 0 and b.lo >= 0 and lo == 0.0:
                zs = frozenset({node.id})
            return AbsVal(dtype=node.dtype, specs=sp, lo=lo, hi=hi, ilo=ilo, ihi=ihi, zero_sources=zs)
        else:
            lo = min(a.lo, b.lo)
            hi = min(a.hi, b.hi)
            ilo = min(a.ilo, b.ilo) if (a.ilo is not None and b.ilo is not None) else None
            ihi = min(a.ihi, b.ihi) if (a.ihi is not None and b.ihi is not None) else None
            return AbsVal(dtype=node.dtype, specs=a.specs | b.specs, lo=lo, hi=hi, ilo=ilo, ihi=ihi)

    if op in (NumOp.REDUCE_MAX, NumOp.REDUCE_MIN):
        a = arg(0)
        return AbsVal(
            dtype=node.dtype, specs=a.specs, lo=a.lo, hi=a.hi,
            zero_sources=a.zero_sources | frozenset({node.id}),
        )

    if op == NumOp.REDUCE_SUM:
        a = arg(0)
        return AbsVal(
            dtype=node.dtype, specs=a.specs, lo=a.lo, hi=a.hi,
            zero_sources=a.zero_sources | frozenset({node.id}),
            from_exp_underflow=a.from_exp_underflow,
        )

    if op == NumOp.RCP:
        a = _apply_ftz(arg(0), ftz)
        sp = SpecFlags.NONE
        if a.may_be_nan:
            sp |= SpecFlags.NAN
        if a.may_be_zero:
            sp |= SpecFlags.POS_INF if (a.specs & SpecFlags.POS_ZERO) else SpecFlags.NONE
            sp |= SpecFlags.NEG_INF if (a.specs & SpecFlags.NEG_ZERO) else SpecFlags.NONE
            if sp & SpecFlags.INF == SpecFlags.NONE:
                sp |= SpecFlags.POS_INF
            hazards.append(HazardFinding(
                hazard_kind="ZERO_DIV_OR_RCP_INF",
                severity_hint=(
                    "P1_EXTREME_FINITE_OR_SUBNORMAL"
                    if a.zero_only_from_narrow_underflow
                    else "P0_FINITE_NORMAL_INPUT"
                ),
                node_id=node.id,
                function_name=fn.name,
                source_line=node.source_line,
                raw_inst=node.raw_inst,
                summary="Unguarded reciprocal (rcp) may receive 0.0 (or FTZ-flushed subnormal), producing +-Inf.",
                details={"ftz": ftz, "arg_id": node.args[0], "arg_specs": int(a.specs)},
            ))
        if a.specs & (SpecFlags.POS_SUB | SpecFlags.POS_FIN):
            sp |= SpecFlags.POS_FIN
        if a.specs & (SpecFlags.NEG_SUB | SpecFlags.NEG_FIN):
            sp |= SpecFlags.NEG_FIN
        if a.specs & SpecFlags.POS_INF:
            sp |= SpecFlags.POS_ZERO
        if a.specs & SpecFlags.NEG_INF:
            sp |= SpecFlags.NEG_ZERO
        lo, hi = -math.inf, math.inf
        if a.lo > 0.0 and math.isfinite(a.lo) and math.isfinite(a.hi):
            lo, hi = 1.0 / a.hi, 1.0 / a.lo
        elif a.hi < 0.0 and math.isfinite(a.lo) and math.isfinite(a.hi):
            lo, hi = 1.0 / a.hi, 1.0 / a.lo
        return AbsVal(
            dtype=node.dtype,
            specs=sp,
            lo=lo,
            hi=hi,
            zero_only_from_narrow_underflow=a.zero_only_from_narrow_underflow,
        )

    if op == NumOp.DIV:
        a = _apply_ftz(arg(0), ftz)
        b = _apply_ftz(arg(1), ftz)
        sp = SpecFlags.NONE
        if a.may_be_nan or b.may_be_nan:
            sp |= SpecFlags.NAN
        if b.may_be_zero:
            if a.may_be_zero:
                sp |= SpecFlags.NAN
                hazards.append(HazardFinding(
                    hazard_kind="UNEXPECTED_NAN",
                    severity_hint="P0_FINITE_NORMAL_INPUT",
                    node_id=node.id,
                    function_name=fn.name,
                    source_line=node.source_line,
                    raw_inst=node.raw_inst,
                    summary="Division may evaluate 0.0 / 0.0 -> NaN (unguarded zero denominator).",
                    details={
                        "num_id": node.args[0],
                        "den_id": node.args[1],
                        "den_from_exp_underflow": b.from_exp_underflow,
                        "ftz": ftz,
                    },
                ))
            else:
                sp |= SpecFlags.INF
                hazards.append(HazardFinding(
                    hazard_kind="ZERO_DIV_OR_RCP_INF",
                    severity_hint="P0_FINITE_NORMAL_INPUT",
                    node_id=node.id,
                    function_name=fn.name,
                    source_line=node.source_line,
                    raw_inst=node.raw_inst,
                    summary="Division may divide non-zero value by 0.0 -> +-Inf.",
                    details={"num_id": node.args[0], "den_id": node.args[1], "ftz": ftz},
                ))
        if a.may_be_inf and b.may_be_inf:
            sp |= SpecFlags.NAN
        if a.specs & SpecFlags.ALL_FINITE and b.specs & (SpecFlags.FIN | SpecFlags.SUB):
            sp |= SpecFlags.ALL_FINITE
            if not a.may_be_neg and not b.may_be_neg:
                sp &= ~(SpecFlags.NEG_FIN | SpecFlags.NEG_SUB | SpecFlags.NEG_ZERO)
        lo_d, hi_d = -math.inf, math.inf
        if not a.may_be_neg and not b.may_be_neg:
            lo_d = 0.0
        return AbsVal(dtype=node.dtype, specs=sp, lo=lo_d, hi=hi_d)

    if op == NumOp.MUL:
        a = _apply_ftz(arg(0), ftz)
        b = _apply_ftz(arg(1), ftz)
        sp = SpecFlags.NONE
        if a.may_be_nan or b.may_be_nan:
            sp |= SpecFlags.NAN
        # 0 * Inf -> NaN!
        if (a.may_be_zero and b.may_be_inf) or (b.may_be_zero and a.may_be_inf):
            sp |= SpecFlags.NAN
            narrow_only = (
                (b.may_be_inf and b.zero_only_from_narrow_underflow)
                or (a.may_be_inf and a.zero_only_from_narrow_underflow)
            )
            hazards.append(HazardFinding(
                hazard_kind="UNEXPECTED_NAN",
                severity_hint="P1_EXTREME_FINITE_OR_SUBNORMAL" if narrow_only else "P0_FINITE_NORMAL_INPUT",
                node_id=node.id,
                function_name=fn.name,
                source_line=node.source_line,
                raw_inst=node.raw_inst,
                summary="Multiplication may evaluate 0.0 * +-Inf -> NaN.",
                details={"lhs": node.args[0], "rhs": node.args[1], "narrow_underflow_only": narrow_only},
            ))
        if a.may_be_zero or b.may_be_zero:
            sp |= SpecFlags.POS_ZERO
            if a.may_be_neg or b.may_be_neg:
                sp |= SpecFlags.NEG_ZERO
        if (a.specs & (SpecFlags.FIN | SpecFlags.SUB)) and (b.specs & (SpecFlags.FIN | SpecFlags.SUB)):
            if a.may_be_pos and b.may_be_pos:
                sp |= SpecFlags.POS_FIN | SpecFlags.POS_SUB
            if a.may_be_neg and b.may_be_neg:
                sp |= SpecFlags.POS_FIN | SpecFlags.POS_SUB
            if (a.may_be_pos and b.may_be_neg) or (a.may_be_neg and b.may_be_pos):
                sp |= SpecFlags.NEG_FIN | SpecFlags.NEG_SUB
        if (a.may_be_inf and b.specs & (SpecFlags.FIN | SpecFlags.SUB | SpecFlags.INF)) or (
            b.may_be_inf and a.specs & (SpecFlags.FIN | SpecFlags.SUB | SpecFlags.INF)
        ):
            if (a.may_be_pos and b.may_be_pos) or (a.may_be_neg and b.may_be_neg):
                sp |= SpecFlags.POS_INF
            if (a.may_be_pos and b.may_be_neg) or (a.may_be_neg and b.may_be_pos):
                sp |= SpecFlags.NEG_INF

        # Track zero_sources when multiplying by a non-zero finite constant/scale
        zs: FrozenSet[str] = frozenset()
        if not b.may_be_zero and not b.may_be_inf and a.zero_sources:
            zs = a.zero_sources
        elif not a.may_be_zero and not a.may_be_inf and b.zero_sources:
            zs = b.zero_sources
        elif a.zero_sources and b.zero_sources:
            zs = a.zero_sources | b.zero_sources

        # Interval product when both finite; detect IEEE overflow to +-Inf and exact singleton rounding/PTX .sat!
        is_ptx_sat = (fn.backend == "ptx" and node.flags.satfinite and node.dtype.is_float)
        had_inf_in = a.may_be_inf or b.may_be_inf
        overflowed_inf = False
        lo, hi = -math.inf, math.inf
        if all(math.isfinite(x) for x in (a.lo, a.hi, b.lo, b.hi)):
            if a.lo == a.hi and b.lo == b.hi and node.dtype.is_float:
                exact_p = _round_fraction_ieee(Fraction(a.lo) * Fraction(b.lo), node.dtype, node.flags.rounding)
                if ftz and abs(exact_p) < format_min_normal(node.dtype.value):
                    exact_p = 0.0
                av_s = _absval_from_const(exact_p, None, node.dtype)
                return _clamp_ptx_sat_absval(av_s, is_ptx_sat)
            prods = (a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi)
            lo, hi = min(prods), max(prods)
            if node.dtype.is_float:
                max_fin = format_max_finite(node.dtype.value)
                if hi > max_fin:
                    sp |= SpecFlags.POS_INF
                    hi = math.inf
                    overflowed_inf = True
                if lo < -max_fin:
                    sp |= SpecFlags.NEG_INF
                    lo = -math.inf
                    overflowed_inf = True
            min_norm = format_min_normal(node.dtype.value)
            if lo >= min_norm:
                sp &= ~SpecFlags.SUB
            elif hi <= -min_norm:
                sp &= ~SpecFlags.SUB
        else:
            if (not a.may_be_neg and not b.may_be_neg) or (not a.may_be_pos and not b.may_be_pos):
                lo = 0.0
            if (not a.may_be_pos and not b.may_be_neg) or (not a.may_be_neg and not b.may_be_pos):
                hi = 0.0
                if (a.hi == -math.inf and b.lo > 0.0) or (b.hi == -math.inf and a.lo > 0.0):
                    hi = -math.inf
                elif (a.lo == math.inf and b.hi < 0.0) or (b.lo == math.inf and a.hi < 0.0):
                    hi = -math.inf
        # Also if multiplying a positive finite value without SUB by another positive normal (no SUB)
        if not a.may_be_subnormal and not b.may_be_subnormal and not a.may_be_zero and not b.may_be_zero:
            if a.lo >= 1.0 or b.lo >= 1.0 or (a.lo > 0 and b.lo > 0 and a.lo * b.lo >= format_min_normal(node.dtype.value)):
                sp &= ~SpecFlags.SUB
        only_ovf_inf = (
            (overflowed_inf and not had_inf_in)
            or (
                had_inf_in
                and (not a.may_be_inf or a.inf_from_finite_overflow)
                and (not b.may_be_inf or b.inf_from_finite_overflow)
            )
        )
        av_mul = AbsVal(
            dtype=node.dtype, specs=sp, lo=lo, hi=hi,
            zero_sources=zs,
            zero_only_from_narrow_underflow=(a.zero_only_from_narrow_underflow or b.zero_only_from_narrow_underflow),
            inf_from_finite_overflow=only_ovf_inf,
        )
        return _clamp_ptx_sat_absval(av_mul, is_ptx_sat)

    if op in (NumOp.ADD, NumOp.SUB):
        a = _apply_ftz(arg(0), ftz)
        b = _apply_ftz(arg(1), ftz)
        b_eff = b
        if op == NumOp.SUB:
            b_eff = _eval_node(
                NumNode(id="_tmp_neg", op=NumOp.NEG, dtype=b.dtype, args=(node.args[1],)),
                local_env, nmap, fn, [], assume_finite_inputs,
            )
        sp = SpecFlags.NONE
        if a.may_be_nan or b_eff.may_be_nan:
            sp |= SpecFlags.NAN
        # (+inf) + (-inf) -> NaN! (e.g. online softmax `score - max_score` when both are `-inf`!)
        if ((a.specs & SpecFlags.POS_INF) and (b_eff.specs & SpecFlags.NEG_INF)) or (
            (a.specs & SpecFlags.NEG_INF) and (b_eff.specs & SpecFlags.POS_INF)
        ):
            sp |= SpecFlags.NAN
            hazards.append(HazardFinding(
                hazard_kind="MASKED_REDUCTION_NAN",
                severity_hint="P0_FINITE_NORMAL_INPUT",
                node_id=node.id,
                function_name=fn.name,
                source_line=node.source_line,
                raw_inst=node.raw_inst,
                summary="Addition/subtraction may evaluate (+Inf) + (-Inf) or (-Inf) - (-Inf) -> NaN.",
                details={"lhs": node.args[0], "rhs": node.args[1]},
            ))
        # Catastrophic cancellation detection
        a_is_one = (a.lo == 1.0 and a.hi == 1.0)
        b_is_one = (b_eff.lo == 1.0 and b_eff.hi == 1.0)
        if (a_is_one and b_eff.bounded_unit_tail and b_eff.lo <= -0.99) or (
            b_is_one and a.bounded_unit_tail and a.lo <= -0.99
        ):
            hazards.append(HazardFinding(
                hazard_kind="CATASTROPHIC_CANCELLATION",
                severity_hint="P0_FINITE_NORMAL_INPUT",
                node_id=node.id,
                function_name=fn.name,
                source_line=node.source_line,
                raw_inst=node.raw_inst,
                summary="Catastrophic cancellation in `1.0 + bounded_tail` (approaches 1 + (-1) -> 0.0 in negative tail).",
                details={"lhs": node.args[0], "rhs": node.args[1]},
            ))
        if (a_is_one and b_eff.from_exp_underflow) or (b_is_one and a.from_exp_underflow):
            # GAP-04: `1.0 + exp(x)` only suffers destructive cancellation (100% rel err) when fed into
            # `log(1 + exp(x))` (softplus/logsumexp -> log(1.0) = 0.0), NOT in `sigmoid = 1 / (1 + exp(-x))`!
            _feeds_log = False
            _seen_u = {node.id}
            _stk = [node.id]
            while _stk and not _feeds_log:
                _cur = _stk.pop()
                for _u in fn.nodes:
                    if _cur in _u.args:
                        if _u.op in (NumOp.LOG, NumOp.LOG2):
                            _feeds_log = True
                            break
                        if _u.op in (NumOp.CAST, NumOp.SPLAT, NumOp.SELECT, NumOp.PHI, NumOp.MAX, NumOp.MIN) and _u.id not in _seen_u:
                            _seen_u.add(_u.id)
                            _stk.append(_u.id)
            if _feeds_log:
                hazards.append(HazardFinding(
                    hazard_kind="CATASTROPHIC_CANCELLATION",
                    severity_hint="P0_FINITE_NORMAL_INPUT",
                    node_id=node.id,
                    function_name=fn.name,
                    source_line=node.source_line,
                    raw_inst=node.raw_inst,
                    summary="Precision collapse in `log(1.0 + exp(x))` when exp(x) < ulp(1)/2 (rounds to exact 1.0 -> log(1.0) = 0.0).",
                    details={"lhs": node.args[0], "rhs": node.args[1]},
                ))

        is_ptx_sat = (fn.backend == "ptx" and node.flags.satfinite and node.dtype.is_float)
        if (
            a.lo == a.hi
            and b_eff.lo == b_eff.hi
            and math.isfinite(a.lo)
            and math.isfinite(b_eff.lo)
            and node.dtype.is_float
            and not a.may_be_nan
            and not b_eff.may_be_nan
        ):
            exact_s = _round_fraction_ieee(Fraction(a.lo) + Fraction(b_eff.lo), node.dtype, node.flags.rounding)
            if ftz and abs(exact_s) < format_min_normal(node.dtype.value):
                exact_s = 0.0
            return _clamp_ptx_sat_absval(_absval_from_const(exact_s, None, node.dtype), is_ptx_sat)

        if math.isfinite(a.lo) and math.isfinite(b_eff.lo):
            lo = a.lo + b_eff.lo
        elif (a.lo == math.inf and b_eff.lo > -math.inf) or (b_eff.lo == math.inf and a.lo > -math.inf):
            lo = math.inf
        else:
            lo = -math.inf

        if math.isfinite(a.hi) and math.isfinite(b_eff.hi):
            hi = a.hi + b_eff.hi
        elif (a.hi == -math.inf and b_eff.hi < math.inf) or (b_eff.hi == -math.inf and a.hi < math.inf):
            hi = -math.inf
        else:
            hi = math.inf

        if node.dtype.is_float:
            max_fin = format_max_finite(node.dtype.value)
            if hi > max_fin:
                sp |= SpecFlags.POS_INF
                hi = math.inf
            if lo < -max_fin:
                sp |= SpecFlags.NEG_INF
                lo = -math.inf

        # Exact softmax / online-max invariant: `x - reduce_max(x) <= 0.0` and `x - max(x, y) <= 0.0` whenever not NaN!
        if op == NumOp.SUB and len(node.args) >= 2:
            rhs_node = nmap.get(node.args[1])
            if rhs_node is not None and (
                (rhs_node.op == NumOp.REDUCE_MAX and rhs_node.args and rhs_node.args[0] == node.args[0])
                or (rhs_node.op == NumOp.MAX and node.args[0] in rhs_node.args)
            ):
                hi = min(hi, 0.0)
        if hi > 0:
            sp |= SpecFlags.POS_FIN
        if lo < 0:
            sp |= SpecFlags.NEG_FIN
        if lo <= 0.0 <= hi:
            sp |= SpecFlags.POS_ZERO
        if a.specs & SpecFlags.POS_INF or b_eff.specs & SpecFlags.POS_INF:
            if hi > 0:
                sp |= SpecFlags.POS_INF
        if a.specs & SpecFlags.NEG_INF or b_eff.specs & SpecFlags.NEG_INF:
            sp |= SpecFlags.NEG_INF
        # Strictly positive addition (e.g. `sum + 1e-20` or `var + eps`) strips zero and negatives!
        if lo > 0.0 and not (sp & SpecFlags.NAN):
            sp &= ~(SpecFlags.ZERO | SpecFlags.NEG_SUB | SpecFlags.NEG_FIN | SpecFlags.NEG_INF)
        elif lo >= 0.0 and not (sp & SpecFlags.NAN):
            sp &= ~(SpecFlags.NEG_SUB | SpecFlags.NEG_FIN | SpecFlags.NEG_INF)
        av_add = AbsVal(
            dtype=node.dtype,
            specs=sp,
            lo=lo,
            hi=hi,
            from_exp_underflow=(a_is_one and b_eff.from_exp_underflow) or (b_is_one and a.from_exp_underflow),
        )
        return _clamp_ptx_sat_absval(av_add, is_ptx_sat)

    if op == NumOp.FMA:
        a, b, c = arg(0), arg(1), arg(2)
        sp = SpecFlags.ALL_FINITE
        if a.may_be_nan or b.may_be_nan or c.may_be_nan:
            sp |= SpecFlags.NAN
        if (a.may_be_zero and b.may_be_inf) or (b.may_be_zero and a.may_be_inf):
            sp |= SpecFlags.NAN
            hazards.append(HazardFinding(
                hazard_kind="UNEXPECTED_NAN",
                severity_hint="P0_FINITE_NORMAL_INPUT",
                node_id=node.id,
                function_name=fn.name,
                source_line=node.source_line,
                raw_inst=node.raw_inst,
                summary="FMA may evaluate 0.0 * Inf + c -> NaN.",
                details={"args": list(node.args)},
            ))
        # GAP-04 / N2: Detect factored cancellation `fma(h, +-tanh/erf, h)` and `fma(-h, tanh/erf, h)` -> 0.0
        if len(node.args) >= 3:
            a0_id, a1_id, a2_id = node.args[0], node.args[1], node.args[2]
            nmap_ai = fn.node_map()
            n0_ai, n1_ai = nmap_ai.get(a0_id), nmap_ai.get(a1_id)
            a0_is_neg_a2 = n0_ai is not None and n0_ai.op == NumOp.NEG and bool(n0_ai.args) and n0_ai.args[0] == a2_id
            a1_is_neg_a2 = n1_ai is not None and n1_ai.op == NumOp.NEG and bool(n1_ai.args) and n1_ai.args[0] == a2_id
            if (
                (a0_id == a2_id and b.bounded_unit_tail and b.lo <= -0.99)
                or (a1_id == a2_id and a.bounded_unit_tail and a.lo <= -0.99)
                or (a0_is_neg_a2 and b.bounded_unit_tail and b.hi >= 0.99)
                or (a1_is_neg_a2 and a.bounded_unit_tail and a.hi >= 0.99)
            ):
                hazards.append(HazardFinding(
                    hazard_kind="CATASTROPHIC_CANCELLATION",
                    severity_hint="P0_FINITE_NORMAL_INPUT",
                    node_id=node.id,
                    function_name=fn.name,
                    source_line=node.source_line,
                    raw_inst=node.raw_inst,
                    summary="Factored catastrophic cancellation in `fma(+-h, +-bounded_unit_tail, h)` = `h * (1 +- tanh/erf)` -> 0.0.",
                    details={"args": list(node.args)},
                ))
        return AbsVal(dtype=node.dtype, specs=sp)

    if op in (NumOp.EXP, NumOp.EXP2):
        a = arg(0)
        sp = SpecFlags.POS_FIN | SpecFlags.POS_SUB | SpecFlags.POS_ZERO
        if a.may_be_nan:
            sp |= SpecFlags.NAN
        if a.hi > 88.72:
            sp |= SpecFlags.POS_INF
        lo = 0.0
        hi = math.inf if a.hi > 88.72 else (math.exp(a.hi) if op == NumOp.EXP else (2.0 ** a.hi))
        can_underflow = (a.lo < -15.0)
        return AbsVal(
            dtype=node.dtype,
            specs=sp,
            lo=lo,
            hi=hi,
            from_exp_underflow=can_underflow,
        )

    if op in (NumOp.LOG, NumOp.LOG2):
        a = arg(0)
        if a.lo >= 1.0 and not a.may_be_nan:
            sp = SpecFlags.POS_ZERO | SpecFlags.POS_FIN
            if a.may_be_inf:
                sp |= SpecFlags.POS_INF
            lo = 0.0
        else:
            sp = SpecFlags.FIN | SpecFlags.POS_ZERO
            if a.may_be_nan or a.may_be_neg:
                sp |= SpecFlags.NAN
                if a.may_be_neg:
                    hazards.append(HazardFinding(
                        hazard_kind="UNEXPECTED_NAN",
                        severity_hint="P0_FINITE_NORMAL_INPUT",
                        node_id=node.id,
                        function_name=fn.name,
                        source_line=node.source_line,
                        raw_inst=node.raw_inst,
                        summary=f"Unguarded {op.value} may receive negative input -> NaN.",
                        details={"arg_id": node.args[0]},
                    ))
            if a.may_be_zero:
                sp |= SpecFlags.NEG_INF
            lo = 0.0 if a.lo >= 1.0 else -math.inf
        hi = math.inf
        return AbsVal(
            dtype=node.dtype,
            specs=sp,
            lo=lo,
            hi=hi,
            from_exp_underflow=a.from_exp_underflow,
        )

    if op == NumOp.LOG1P:
        a = arg(0)
        sp = SpecFlags.POS_ZERO | SpecFlags.POS_FIN | SpecFlags.POS_SUB
        if a.may_be_nan or a.lo < -1.0:
            sp |= SpecFlags.NAN
            if a.lo < -1.0:
                hazards.append(HazardFinding(
                    hazard_kind="UNEXPECTED_NAN",
                    severity_hint="P0_FINITE_NORMAL_INPUT",
                    node_id=node.id,
                    function_name=fn.name,
                    source_line=node.source_line,
                    raw_inst=node.raw_inst,
                    summary="Unguarded log1p may receive input < -1.0 -> NaN.",
                    details={"arg_id": node.args[0]},
                ))
        return AbsVal(dtype=node.dtype, specs=sp, lo=0.0 if a.lo >= 0.0 else -math.inf, hi=math.inf)

    if op in (NumOp.SQRT, NumOp.RSQRT):
        a = arg(0)
        sp = SpecFlags.POS_ZERO | SpecFlags.POS_SUB | SpecFlags.POS_FIN
        if a.may_be_nan or a.may_be_neg:
            sp |= SpecFlags.NAN
            if a.may_be_neg:
                hazards.append(HazardFinding(
                    hazard_kind="UNEXPECTED_NAN",
                    severity_hint="P0_FINITE_NORMAL_INPUT",
                    node_id=node.id,
                    function_name=fn.name,
                    source_line=node.source_line,
                    raw_inst=node.raw_inst,
                    summary=f"Unguarded {op.value} may receive negative input -> NaN.",
                    details={"arg_id": node.args[0]},
                ))
        if op == NumOp.RSQRT:
            a_ftz = _apply_ftz(a, ftz)
            if a_ftz.may_be_zero:
                sp |= SpecFlags.POS_INF
                hazards.append(HazardFinding(
                    hazard_kind="ZERO_DIV_OR_RCP_INF",
                    severity_hint="P0_FINITE_NORMAL_INPUT",
                    node_id=node.id,
                    function_name=fn.name,
                    source_line=node.source_line,
                    raw_inst=node.raw_inst,
                    summary="Unguarded rsqrt may receive 0.0 -> +Inf.",
                    details={"arg_id": node.args[0], "ftz": ftz},
                ))
        return AbsVal(
            dtype=node.dtype,
            specs=sp,
            lo=0.0,
            hi=math.inf,
            from_exp_underflow=a.from_exp_underflow,
        )

    if op in (NumOp.ERF, NumOp.TANH):
        a = arg(0)
        sp = SpecFlags.ALL_FINITE
        if a.may_be_nan:
            sp |= SpecFlags.NAN
        return AbsVal(
            dtype=node.dtype, specs=sp, lo=-1.0, hi=1.0, bounded_unit_tail=True,
        )

    if op == NumOp.ERFC:
        a = arg(0)
        sp = SpecFlags.ALL_NONNEG_FINITE
        if a.may_be_nan:
            sp |= SpecFlags.NAN
        return AbsVal(dtype=node.dtype, specs=sp, lo=0.0, hi=2.0, bounded_unit_tail=False)

    if op in (NumOp.CAST, NumOp.SAT_CAST):
        a = arg(0)
        target = node.target_dtype or node.dtype
        # Check silicon-calibrated satfinite corruption: NaN -> finite max (e.g., Blackwell E2M1 0x77 = +6.0!)
        if op == NumOp.SAT_CAST or node.flags.satfinite:
            quirk = lookup_satfinite_quirk(node.raw_inst, target.value)
            if quirk is not None:
                if a.may_be_nan and not math.isnan(quirk.nan_numeric_value):
                    hazards.append(HazardFinding(
                        hazard_kind="SILENT_SATURATION_CORRUPTION",
                        severity_hint=(
                            "P1_EXTREME_FINITE_OR_SUBNORMAL"
                            if a.zero_only_from_narrow_underflow
                            else "P0_FINITE_NORMAL_INPUT"
                        ),
                        node_id=node.id,
                        function_name=fn.name,
                        source_line=node.source_line,
                        raw_inst=node.raw_inst,
                        summary=(
                            f"{quirk.instruction} may receive NaN and silently emit finite "
                            f"{quirk.nan_numeric_value} (code {hex(quirk.nan_nibble_or_byte)}) on Blackwell."
                        ),
                        details={
                            "instruction": quirk.instruction,
                            "nan_output_code": hex(quirk.nan_nibble_or_byte),
                            "nan_numeric_value": quirk.nan_numeric_value,
                            "narrow_underflow_only": a.zero_only_from_narrow_underflow,
                            "provenance": quirk.provenance,
                        },
                    ))
                elif a.may_be_inf and not a.inf_from_finite_overflow and quirk.target_format in ("fp8_e4m3fn", "fp4_e2m1"):
                    hazards.append(HazardFinding(
                        hazard_kind="SILENT_SATURATION_CORRUPTION",
                        severity_hint=(
                            "P1_EXTREME_FINITE_OR_SUBNORMAL"
                            if a.zero_only_from_narrow_underflow
                            else "P0_FINITE_NORMAL_INPUT"
                        ),
                        node_id=node.id,
                        function_name=fn.name,
                        source_line=node.source_line,
                        raw_inst=node.raw_inst,
                        summary=(
                            f"{quirk.instruction} may receive +-Inf and silently saturate to "
                            f"+-{quirk.pos_inf_value}."
                        ),
                        details={
                            "instruction": quirk.instruction,
                            "pos_inf_value": quirk.pos_inf_value,
                            "narrow_underflow_only": a.zero_only_from_narrow_underflow,
                        },
                    ))
        # Narrowing cast to FP8 E4M3FN / E8M0 can underflow small positives to 0.0;
        # Widening cast (e.g. FP8/FP4/F16 -> F32/F64) promotes source subnormals to target normals!
        sp = a.specs
        zero_narrow = a.zero_only_from_narrow_underflow
        if target in (NumType.FP8_E4M3FN, NumType.FP8_E4M3FNUZ):
            if a.specs & (SpecFlags.POS_SUB | SpecFlags.POS_FIN):
                sp |= SpecFlags.POS_ZERO
                if not a.may_be_zero:
                    zero_narrow = True
        elif target.is_float and a.dtype.is_float and target.bitwidth > a.dtype.bitwidth:
            if format_min_normal(target.value) <= format_min_normal(a.dtype.value) * format_ulp_one(a.dtype.value):
                if sp & SpecFlags.POS_SUB:
                    sp = (sp & ~SpecFlags.POS_SUB) | SpecFlags.POS_FIN
                if sp & SpecFlags.NEG_SUB:
                    sp = (sp & ~SpecFlags.NEG_SUB) | SpecFlags.NEG_FIN
        mx = format_max_finite(target.value) if target.is_float else math.inf
        is_unsat_ieee_float = (
            op == NumOp.CAST
            and not node.flags.satfinite
            and target in (NumType.F16, NumType.BF16, NumType.F32, NumType.F64, NumType.FP8_E5M2)
        )
        out_lo = a.lo
        out_hi = a.hi
        overflowed_cast = False
        if is_unsat_ieee_float and math.isfinite(mx):
            if a.hi > mx:
                sp |= SpecFlags.POS_INF
                out_hi = math.inf
                overflowed_cast = True
            if a.lo < -mx:
                sp |= SpecFlags.NEG_INF
                out_lo = -math.inf
                overflowed_cast = True
        elif math.isfinite(mx):
            out_lo = max(-mx, a.lo)
            out_hi = min(mx, a.hi)
        only_ovf_inf = (
            (overflowed_cast and not a.may_be_inf)
            or (a.may_be_inf and a.inf_from_finite_overflow)
        )
        return AbsVal(
            dtype=target,
            specs=sp,
            lo=out_lo,
            hi=out_hi,
            zero_sources=a.zero_sources,
            zero_only_from_narrow_underflow=zero_narrow,
            inf_from_finite_overflow=only_ovf_inf,
        )

    if op in (NumOp.SHL, NumOp.LSHR, NumOp.ASHR):
        a, sh = arg(0), arg(1)
        bw = node.dtype.bitwidth
        sh_lo = sh.ilo if sh.ilo is not None else -(1 << 31)
        sh_hi = sh.ihi if sh.ihi is not None else (1 << 31) - 1
        if sh_lo < 0 or sh_hi >= bw:
            hazards.append(HazardFinding(
                hazard_kind="SHIFT_UB",
                severity_hint="P0_FINITE_NORMAL_INPUT",
                node_id=node.id,
                function_name=fn.name,
                source_line=node.source_line,
                raw_inst=node.raw_inst,
                summary=f"Integer shift `{op.value}` may have shift amount outside [0, {bw - 1}] (interval [{sh_lo}, {sh_hi}]) -> LLVM/Triton poison/UB.",
                details={"bitwidth": bw, "shift_lo": sh_lo, "shift_hi": sh_hi, "shift_arg": node.args[1]},
            ))
        return _absval_input_finite(node.dtype, node.id)

    if op in (NumOp.IADD, NumOp.ISUB, NumOp.IMUL, NumOp.AND, NumOp.OR, NumOp.XOR):
        a, b = arg(0), arg(1)
        if a.ilo is not None and a.ihi is not None and b.ilo is not None and b.ihi is not None:
            if op == NumOp.IADD:
                lo_i, hi_i = a.ilo + b.ilo, a.ihi + b.ihi
            elif op == NumOp.ISUB:
                lo_i, hi_i = a.ilo - b.ihi, a.ihi - b.ilo
            elif op == NumOp.IMUL:
                ps = (a.ilo * b.ilo, a.ilo * b.ihi, a.ihi * b.ilo, a.ihi * b.ihi)
                lo_i, hi_i = min(ps), max(ps)
            elif op == NumOp.AND and b.ilo == b.ihi and b.ilo >= 0:
                lo_i, hi_i = 0, b.ilo
            else:
                return _absval_input_finite(node.dtype, node.id)
            return AbsVal(
                dtype=node.dtype,
                specs=SpecFlags.ALL_FINITE,
                lo=float(lo_i),
                hi=float(hi_i),
                ilo=lo_i,
                ihi=hi_i,
            )
        return _absval_input_finite(node.dtype, node.id)

    if op == NumOp.SELECT and len(node.args) >= 3:
        cond_id, t_id, f_id = node.args[0], node.args[1], node.args[2]
        t_env = _refine_env_for_guard(local_env, nmap, PathGuard(pred_id=cond_id, expected_truth=True))
        f_env = _refine_env_for_guard(local_env, nmap, PathGuard(pred_id=cond_id, expected_truth=False))

        def _reeval_slice(root_bid: str, benv: Dict[str, AbsVal], max_hops: int = 256) -> Tuple[AbsVal, List[str]]:
            if root_bid not in nmap:
                return benv.get(root_bid, _absval_input_finite(node.dtype, root_bid)), []
            seen = set()
            stack = [root_bid]
            while stack and len(seen) < max_hops:
                cur = stack.pop()
                if cur in seen or cur not in nmap:
                    continue
                cn = nmap[cur]
                if cn.op in (NumOp.INPUT, NumOp.LOAD, NumOp.CONST):
                    continue
                seen.add(cur)
                for a in cn.args:
                    if a in nmap and a not in seen and a != cond_id:
                        stack.append(a)
            topo = [n.id for n in fn.nodes if n.id in seen]
            pred_node = nmap.get(cond_id)
            direct_guarded = set(pred_node.args) if pred_node is not None else set()
            for g in node.path_preds:
                gn = nmap.get(g.pred_id)
                if gn is not None:
                    direct_guarded.update(gn.args)
            sub_env = dict(benv)
            branch_hazards: List[HazardFinding] = []
            for nid in topo:
                sub_node = nmap[nid]
                if nid in benv and (
                    nid in direct_guarded
                    or (sub_node.op == NumOp.SUB and not benv[nid].may_be_zero and local_env.get(nid, benv[nid]).may_be_zero)
                ):
                    sub_env[nid] = benv[nid]
                    continue
                sub_env[nid] = _eval_node(
                    sub_node, sub_env, nmap, fn, branch_hazards, assume_finite_inputs=assume_finite_inputs
                )
            return sub_env.get(root_bid, benv.get(root_bid, _absval_input_finite(node.dtype, root_bid))), topo

        t_val, t_topo = _reeval_slice(t_id, t_env)
        f_val, f_topo = _reeval_slice(f_id, f_env)

        def _is_shielded_by_select(nid: str, arm_id: str, arm_set: Set[str]) -> bool:
            """Return True iff every forward path from `nid` exits `arm_set` ONLY via `arm_id -> node.id`."""
            if t_id == f_id:
                return False
            consumers_of: Dict[str, List[str]] = {}
            for cn in fn.nodes:
                for a in cn.args:
                    consumers_of.setdefault(a, []).append(cn.id)
            stack = [nid]
            visited: Set[str] = {nid}
            reached_select = False
            while stack:
                cur = stack.pop()
                for dst in consumers_of.get(cur, ()):
                    if dst == node.id:
                        if cur != arm_id or cur == cond_id:
                            return False
                        reached_select = True
                        continue
                    if dst not in arm_set:
                        return False
                    if dst not in visited:
                        visited.add(dst)
                        stack.append(dst)
            return reached_select

        def _reconcile_arm(arm_id: str, arm_val: AbsVal, arm_topo: List[str]) -> None:
            arm_set = set(arm_topo) | {arm_id}
            if not arm_val.may_be_inf and not arm_val.may_be_nan:
                hazards[:] = [
                    h for h in hazards
                    if not (
                        h.node_id in arm_set
                        and h.hazard_kind in ("ZERO_DIV_OR_RCP_INF", "UNEXPECTED_NAN", "MASKED_REDUCTION_NAN")
                        and _is_shielded_by_select(h.node_id, arm_id, arm_set)
                    )
                ]
            elif arm_val.zero_only_from_narrow_underflow:
                updated: List[HazardFinding] = []
                for h in hazards:
                    if h.node_id in arm_set and h.hazard_kind in ("ZERO_DIV_OR_RCP_INF", "UNEXPECTED_NAN"):
                        updated.append(HazardFinding(
                            hazard_kind=h.hazard_kind,
                            severity_hint="P1_EXTREME_FINITE_OR_SUBNORMAL",
                            node_id=h.node_id,
                            function_name=h.function_name,
                            source_line=h.source_line,
                            raw_inst=h.raw_inst,
                            summary=h.summary,
                            details={**h.details, "narrow_underflow_only": True},
                        ))
                    else:
                        updated.append(h)
                hazards[:] = updated

        _reconcile_arm(t_id, t_val, t_topo)
        _reconcile_arm(f_id, f_val, f_topo)

        joined = _join(t_val, f_val, node.dtype)
        # Preserve narrow-only provenance if the only arm that can produce Inf/NaN is narrow-only
        narrow_inf = (
            (t_val.may_be_inf or t_val.may_be_nan) and t_val.zero_only_from_narrow_underflow
            and not (f_val.may_be_inf or f_val.may_be_nan)
        ) or (
            (f_val.may_be_inf or f_val.may_be_nan) and f_val.zero_only_from_narrow_underflow
            and not (t_val.may_be_inf or t_val.may_be_nan)
        )
        if narrow_inf:
            joined = AbsVal(
                dtype=joined.dtype,
                specs=joined.specs,
                lo=joined.lo,
                hi=joined.hi,
                ilo=joined.ilo,
                ihi=joined.ihi,
                zero_sources=joined.zero_sources,
                zero_only_from_narrow_underflow=True,
                from_exp_underflow=joined.from_exp_underflow,
                bounded_unit_tail=joined.bounded_unit_tail,
            )
        return joined

    if op == NumOp.PHI and node.args:
        acc = arg(0)
        for i in range(1, len(node.args)):
            acc = _join(acc, arg(i), node.dtype)
        return acc

    if op == NumOp.ROUND_INT and node.args:
        a = _apply_ftz(arg(0), ftz)
        sp = a.specs & ~SpecFlags.SUB
        if a.may_be_subnormal or (a.lo <= 0.0 <= a.hi):
            sp |= SpecFlags.POS_ZERO
        lo_r = math.floor(a.lo) if math.isfinite(a.lo) else a.lo
        hi_r = math.ceil(a.hi) if math.isfinite(a.hi) else a.hi
        av_r = AbsVal(dtype=node.dtype, specs=sp, lo=lo_r, hi=hi_r)
        return _clamp_ptx_sat_absval(av_r, fn.backend == "ptx" and node.flags.satfinite)

    if op in (
        NumOp.CMP_EQ, NumOp.CMP_NE, NumOp.CMP_LT, NumOp.CMP_LE,
        NumOp.CMP_GT, NumOp.CMP_GE, NumOp.CMP_UNO, NumOp.CMP_ORD,
        NumOp.TESTP, NumOp.NOT,
    ):
        return AbsVal(dtype=NumType.I1, specs=SpecFlags.POS_ZERO | SpecFlags.POS_FIN, lo=0.0, hi=1.0, ilo=0, ihi=1)

    if op == NumOp.STORE and node.args:
        return arg(0)

    return _absval_input_finite(node.dtype, node.id)


def run_stage_a(
    fn: NumFunction,
    assume_finite_inputs: bool = True,
    input_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
) -> StageAResult:
    """Execute Stage A abstract interpretation over a `NumFunction` in < 50 ms.

    `input_bounds`: optional mapping `node_id -> (lo, hi)` (e.g. `{"ld_2": (1.0, 100.0)}`
    for a known-positive per-tensor scale parameter).
    """
    t0 = time.perf_counter()
    nmap = fn.node_map()
    narrow_anc = _narrow_cast_ancestors(fn)
    env: Dict[str, AbsVal] = {}
    hazards: List[HazardFinding] = []
    bounds = input_bounds or {}

    for node in fn.nodes:
        if node.id in bounds and node.op in (NumOp.INPUT, NumOp.LOAD):
            lo, hi = bounds[node.id]
            sp = SpecFlags.NONE
            if hi > 0:
                sp |= SpecFlags.POS_FIN
                if lo <= 0:
                    sp |= SpecFlags.POS_SUB
            if lo < 0:
                sp |= SpecFlags.NEG_FIN
                if hi >= 0:
                    sp |= SpecFlags.NEG_SUB
            if lo <= 0.0 <= hi:
                sp |= SpecFlags.POS_ZERO
            if math.isinf(lo) and lo < 0:
                sp |= SpecFlags.NEG_INF
            if math.isinf(hi) and hi > 0:
                sp |= SpecFlags.POS_INF
            env[node.id] = AbsVal(
                dtype=node.dtype,
                specs=sp,
                lo=lo,
                hi=hi,
                zero_sources=frozenset({node.id}) if (lo <= 0.0 <= hi) else frozenset(),
            )
            continue
        av = _eval_node(
            node,
            env,
            nmap,
            fn,
            hazards,
            assume_finite_inputs=assume_finite_inputs,
            narrow_cast_ancestors=narrow_anc,
        )
        env[node.id] = av

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    roots = tuple(dict.fromkeys(h.node_id for h in hazards))

    # Fail-closed Stage A completeness check: never report SAFE_STAGE_A when an output
    # backward cone depends on an unmodeled NumOp.UNKNOWN producer!
    out_roots = list(fn.outputs) if fn.outputs else ([fn.nodes[-1].id] if fn.nodes else [])
    out_cone: Set[str] = set()
    stk = list(out_roots)
    while stk:
        cur = stk.pop()
        if cur in out_cone or cur not in nmap:
            continue
        out_cone.add(cur)
        nd = nmap[cur]
        for aid in nd.args:
            if aid not in out_cone:
                stk.append(aid)
        for pg in nd.path_preds:
            if pg.pred_id not in out_cone:
                stk.append(pg.pred_id)
    unmodeled_in_out_cone = tuple(
        n.id for n in fn.nodes if n.op == NumOp.UNKNOWN and n.id in out_cone
    )

    if hazards:
        status = "SUSPECT_CONES_FOUND"
    elif unmodeled_in_out_cone:
        status = "UNMODELED_OPS_PRESENT"
    else:
        status = "SAFE_STAGE_A"
    return StageAResult(
        function_name=fn.name,
        backend=fn.backend,
        target_arch=fn.target_arch,
        elapsed_ms=elapsed_ms,
        node_count=len(fn.nodes),
        hazards=tuple(hazards),
        suspicious_roots=roots,
        status=status,
        unmodeled_nodes=unmodeled_in_out_cone,
    )
