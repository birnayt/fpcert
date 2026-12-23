"""Objective PTX / `ptxas -v` register-pressure analysis for `verify-ir` and PR pack gating.

Encodes the empirical upstream lesson from `ml-explore/mlx#5216`:
  - Adding live register state inside hot GPU attention/GEMM inner loops risks occupancy
    drops and register spills in production even when short microbenchmarks look faster.
  - Patches that increase register usage in attention/GEMM kernels or introduce any new
    register spill stores (`spill_stores_delta > 0`) MUST raise `REGISTER_PRESSURE_RISK`
    for mandatory human review before opening an upstream PR.

Zero external solver dependencies (`re`, `typing` only) so both `gpu_ir_verifier` and
lightweight core callers can import it cleanly without `z3`.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple


_RE_ENTRY_OR_FUNC = re.compile(
    r"^\s*(?:\.(?:visible|weak|extern)\s+)*(?:\.entry|\.func)\s+(?:\([^)]*\)\s+)?([A-Za-z0-9_.$]+)\s*(?:\(|$)"
)
_RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_REG_ANY_DECL = re.compile(r"\.reg\s+\.([a-z0-9]+)\s+([^;]+);")

# Standard `ptxas -v` stderr patterns:
#   ptxas info    : Compiling entry function 'kernel_name' for 'sm_90a'
#   ptxas info    : Used 64 registers, 0 bytes cmem[0]
#   ptxas info    : 16 bytes stack frame, 32 bytes spill stores, 32 bytes spill loads
_RE_PTXAS_ENTRY = re.compile(
    r"Compiling\s+(?:entry\s+)?function\s+['\"]([^'\"]+)['\"]", re.IGNORECASE
)
_RE_PTXAS_USED_REGS = re.compile(
    r"Used\s+(\d+)\s+registers\b", re.IGNORECASE
)
_RE_PTXAS_STACK_FRAME = re.compile(
    r"(\d+)\s+bytes\s+stack\s+frame\b", re.IGNORECASE
)
_RE_PTXAS_SPILL_STORES = re.compile(
    r"(\d+)\s+bytes\s+spill\s+stores\b", re.IGNORECASE
)
_RE_PTXAS_SPILL_LOADS = re.compile(
    r"(\d+)\s+bytes\s+spill\s+loads\b", re.IGNORECASE
)

# Hot inner-loop kernel patterns (Attention / GEMM / MMA / MoE / Tiled Matmul — B7(d))
_RE_HOT_ATTN_OR_GEMM = re.compile(
    r"(?:^|[^a-z0-9])("
    r"attn|attention|sdpa|fmha|flash_?attn|flash_?fwd|flash_?bwd|paged_?attn|paged_?kv|"
    r"mla|steel_?attention|prefill|fwd_kernel|bwd_kernel|fused_?moe|"
    r"gemm|sgemm|hgemm|dgemm|bgemm|igemm|matmul|scaled_?mm|cutlass_?mm|"
    r"wgmma|hmma|xmma|wmma|tcgen05|mma|bmm|"
    r"fp8_?mm|fp4_?mm|int8_?mm|linear_?fwd|linear_?bwd"
    r")(?:[^a-z0-9]|$)",
    re.IGNORECASE,
)


def is_hot_attention_or_gemm_kernel(
    function_name: Optional[str] = None,
    source_hint: Optional[str] = None,
    kernel_category: Optional[str] = None,
) -> bool:
    """Return True if kernel metadata indicates a hot attention, GEMM/MMA, or fused MoE kernel."""
    if kernel_category:
        cat = kernel_category.strip().lower()
        if cat in (
            "attention", "attn", "gemm", "matmul", "mma", "sdpa", "mla",
            "attention_gemm", "fmha", "moe", "fused_moe", "paged_kv",
        ):
            return True
    for text in (function_name or "", source_hint or ""):
        if not text:
            continue
        # Normalize both `UpperCamel` (`GEMMKernel` -> `gemm_kernel`) and `lowerCamel` (`cutlassGemm` -> `cutlass_gemm`)
        spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", text)
        spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", spaced).lower()
        if _RE_HOT_ATTN_OR_GEMM.search(spaced):
            return True
        # R4.2: Handle Itanium C++ mangled names (e.g. `_ZN7cutlass6KernelINS_4gemm6kernel13GemmUniversal...`,
        # `_Z28flash_fwd_kernel...`) where length digits sit directly adjacent to identifier tokens!
        if text.startswith("_Z") or re.search(r"[0-9][a-zA-Z]", text):
            mangled_split = re.sub(r"(?:^|(?<=[^a-z]))\d+(?=[a-z])", "_", spaced)
            mangled_split = re.sub(r"(?<=[a-z])\d+(?=[a-z_]|$)", "_", mangled_split)
            if _RE_HOT_ATTN_OR_GEMM.search(mangled_split):
                return True
    return False


def _strip_ptx_comments(ptx_text: str) -> str:
    no_block = _RE_BLOCK_COMMENT.sub("", ptx_text)
    return "\n".join(line.split("//", 1)[0] for line in no_block.splitlines())


def _extract_ptx_function_body(ptx_text: str, function_name: Optional[str] = None) -> Optional[str]:
    """Return the PTX body lines for `function_name`, or `None` if `function_name` is specified and NOT found (B7(b))."""
    if not ptx_text:
        return None
    cleaned = _strip_ptx_comments(ptx_text)
    if not function_name:
        return cleaned

    lines = cleaned.splitlines()
    for idx, line in enumerate(lines):
        m = _RE_ENTRY_OR_FUNC.match(line)
        if m and m.group(1) == function_name:
            body_lines: List[str] = []
            depth = 0
            started = False
            for j in range(idx, len(lines)):
                ln = lines[j]
                if not started and ";" in ln and "{" not in ln:
                    # Prototype declaration (e.g. `.extern .func foo(...);`) has no body — skip and keep scanning!
                    break
                opens = ln.count("{")
                closes = ln.count("}")
                if opens > 0:
                    started = True
                if started:
                    body_lines.append(ln)
                depth += opens - closes
                if started and depth <= 0:
                    break
            if started:
                return "\n".join(body_lines)
    return None


def parse_ptx_declared_registers(
    ptx_text: str,
    function_name: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Count declared PTX virtual registers (`.reg .f32/.b32/.pred ...`) in a PTX kernel.

    Returns `None` (fail closed) if `function_name` was requested and not found in `ptx_text`.
    """
    body = _extract_ptx_function_body(ptx_text, function_name=function_name)
    if body is None:
        return None
    by_type: Dict[str, int] = {}
    for m in _RE_REG_ANY_DECL.finditer(body):
        rtype = f".{m.group(1).lower()}"
        decls = [tok.strip() for tok in m.group(2).split(",") if tok.strip()]
        total_stmt = 0
        for d in decls:
            m_cnt = re.search(r"<(\d+)>\s*$", d)
            total_stmt += int(m_cnt.group(1)) if m_cnt else 1
        by_type[rtype] = by_type.get(rtype, 0) + total_stmt

    pred_regs = by_type.get(".pred", 0)
    total_regs = sum(by_type.values())
    return {
        "total_declared_registers": total_regs,
        "non_pred_registers": total_regs - pred_regs,
        "pred_registers": pred_regs,
        "by_type": dict(sorted(by_type.items())),
    }


def parse_ptxas_v_output(
    ptxas_output: str,
    function_name: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Parse `ptxas -v` output for `used_regs`, `stack_frame_bytes`, `spill_stores_bytes`, `spill_loads_bytes`.

    Fail-closed lookup (B7(b)): when `function_name` is specified and named sections are present,
    requires an EXACT function name match (never substring match like `"attn" in "attn_bwd"`,
    never silently falling back to another function's section).
    """
    if not ptxas_output or not ptxas_output.strip():
        return None

    sections: List[Tuple[Optional[str], List[str]]] = []
    cur_name: Optional[str] = None
    cur_lines: List[str] = []
    for line in ptxas_output.splitlines():
        me = _RE_PTXAS_ENTRY.search(line)
        if me:
            if cur_lines:
                sections.append((cur_name, cur_lines))
            cur_name = me.group(1)
            cur_lines = [line]
        else:
            cur_lines.append(line)
    if cur_lines:
        sections.append((cur_name, cur_lines))

    named_sections = [(sname, slines) for sname, slines in sections if sname is not None]
    chosen_lines: Optional[List[str]] = None
    if function_name:
        if named_sections:
            for sname, slines in named_sections:
                if sname == function_name:
                    chosen_lines = slines
                    break
            if chosen_lines is None:
                return None
        else:
            # Single unnamed ptxas snippet without `Compiling function '...'` header
            for _, slines in sections:
                if any(_RE_PTXAS_USED_REGS.search(ln) for ln in slines):
                    chosen_lines = slines
                    break
    else:
        for _, slines in sections:
            if any(_RE_PTXAS_USED_REGS.search(ln) for ln in slines):
                chosen_lines = slines
                break
    if chosen_lines is None:
        return None

    # N4: Also collect any pre-header unnamed `Function properties for <callee>` blocks
    preheader_callee_lines: List[str] = []
    if named_sections:
        for sname, slines in sections:
            if sname is None:
                in_pre_fp = False
                for ln in slines:
                    mfp = re.search(r"Function\s+properties\s+for\s+(['\"]?)([^\s'\"]+)\1", ln, re.IGNORECASE)
                    if mfp:
                        fp_name = mfp.group(2).rstrip(":,")
                        in_pre_fp = bool(not function_name or fp_name != function_name)
                        if in_pre_fp:
                            preheader_callee_lines.append(ln)
                        continue
                    if in_pre_fp:
                        if ln.startswith((" ", "\t")) or not re.match(r"^\s*ptxas\s+info\b", ln, re.IGNORECASE):
                            preheader_callee_lines.append(ln)
                        else:
                            in_pre_fp = False

    # Skip nested non-inlined `.func` callee `Function properties for <other>` blocks
    # while keeping the entry function's own `Function properties for <fn>` and `Used N registers` lines,
    # AND surface `callee_spills_present` (Nit #1) if any skipped callee reports spills/stack frame > 0.
    entry_lines: List[str] = []
    foreign_callee_lines: List[str] = list(preheader_callee_lines)
    in_foreign_callee = False
    for ln in chosen_lines:
        mfp = re.search(r"Function\s+properties\s+for\s+(['\"]?)([^\s'\"]+)\1", ln, re.IGNORECASE)
        if mfp:
            fp_name = mfp.group(2).rstrip(":,")
            if function_name and fp_name != function_name:
                in_foreign_callee = True
                foreign_callee_lines.append(ln)
                continue
            in_foreign_callee = False
            entry_lines.append(ln)
            continue
        if in_foreign_callee:
            if ln.startswith((" ", "\t")) or not re.match(r"^\s*ptxas\s+info\b", ln, re.IGNORECASE):
                foreign_callee_lines.append(ln)
                continue
            in_foreign_callee = False
        entry_lines.append(ln)
    text = "\n".join(entry_lines)
    m_regs = _RE_PTXAS_USED_REGS.search(text)
    if not m_regs:
        return None
    m_sf = _RE_PTXAS_STACK_FRAME.search(text)
    m_ss = _RE_PTXAS_SPILL_STORES.search(text)
    m_sl = _RE_PTXAS_SPILL_LOADS.search(text)
    res: Dict[str, Any] = {
        "used_regs": int(m_regs.group(1)),
        "stack_frame_bytes": int(m_sf.group(1)) if m_sf else 0,
        "spill_stores_bytes": int(m_ss.group(1)) if m_ss else 0,
        "spill_loads_bytes": int(m_sl.group(1)) if m_sl else 0,
    }
    if foreign_callee_lines:
        ft = "\n".join(foreign_callee_lines)
        f_sf = sum(int(m.group(1)) for m in _RE_PTXAS_STACK_FRAME.finditer(ft))
        f_ss = sum(int(m.group(1)) for m in _RE_PTXAS_SPILL_STORES.finditer(ft))
        f_sl = sum(int(m.group(1)) for m in _RE_PTXAS_SPILL_LOADS.finditer(ft))
        if f_sf > 0 or f_ss > 0 or f_sl > 0:
            res["callee_spills_present"] = True
            res["callee_stack_frame_bytes"] = f_sf
            res["callee_spill_stores_bytes"] = f_ss
            res["callee_spill_loads_bytes"] = f_sl
    return res


def _normalize_ptxas_metrics(
    raw_text: Optional[str],
    raw_dict: Optional[Dict[str, Any]],
    function_name: Optional[str],
) -> Optional[Dict[str, Any]]:
    # N2: Always prefer measured `ptxas -v` text over caller-supplied metric dicts when text is present!
    if raw_text:
        return parse_ptxas_v_output(raw_text, function_name=function_name)
    if isinstance(raw_dict, dict) and raw_dict.get("used_regs") is not None:
        raw_vals = (
            raw_dict["used_regs"],
            raw_dict.get("stack_frame_bytes", 0),
            raw_dict.get("spill_stores_bytes", 0),
            raw_dict.get("spill_loads_bytes", 0),
        )
        if any(isinstance(v, bool) for v in raw_vals):
            return None
        try:
            ur, sf, ss, sl = (int(v) for v in raw_vals)
        except (TypeError, ValueError, OverflowError):
            return None
        out: Dict[str, Any] = {
            "used_regs": ur,
            "stack_frame_bytes": sf,
            "spill_stores_bytes": ss,
            "spill_loads_bytes": sl,
        }
        if raw_dict.get("callee_spills_present"):
            out["callee_spills_present"] = True
        return out
    return None


def analyze_register_pressure(
    *,
    orig_ptx_text: Optional[str] = None,
    patched_ptx_text: Optional[str] = None,
    orig_function: Optional[str] = None,
    patched_function: Optional[str] = None,
    orig_ptxas_v: Optional[str] = None,
    patched_ptxas_v: Optional[str] = None,
    orig_ptxas_metrics: Optional[Dict[str, Any]] = None,
    patched_ptxas_metrics: Optional[Dict[str, Any]] = None,
    kernel_category: Optional[str] = None,
    source_hint: Optional[str] = None,
) -> Dict[str, Any]:
    """Compare `orig` vs `patched` register/stack/spill counts and flag `REGISTER_PRESSURE_RISK` or `REGISTER_PRESSURE_UNVERIFIED`."""
    orig_decl = (
        parse_ptx_declared_registers(orig_ptx_text, function_name=orig_function)
        if orig_ptx_text
        else None
    )
    patched_decl = (
        parse_ptx_declared_registers(patched_ptx_text, function_name=patched_function)
        if patched_ptx_text
        else None
    )
    ptx_lookup_failed = bool(
        (orig_ptx_text and orig_function and orig_decl is None)
        or (patched_ptx_text and patched_function and patched_decl is None)
    )

    register_delta: Optional[int] = None
    non_pred_register_delta: Optional[int] = None
    pred_register_delta: Optional[int] = None
    declared_delta_by_type: Dict[str, int] = {}
    if orig_decl is not None and patched_decl is not None:
        register_delta = (
            patched_decl["total_declared_registers"] - orig_decl["total_declared_registers"]
        )
        non_pred_register_delta = (
            patched_decl["non_pred_registers"] - orig_decl["non_pred_registers"]
        )
        pred_register_delta = (
            patched_decl["pred_registers"] - orig_decl["pred_registers"]
        )
        all_types = sorted(set(orig_decl["by_type"]) | set(patched_decl["by_type"]))
        for rt in all_types:
            d = patched_decl["by_type"].get(rt, 0) - orig_decl["by_type"].get(rt, 0)
            if d != 0:
                declared_delta_by_type[rt] = d

    orig_ptxas = _normalize_ptxas_metrics(orig_ptxas_v, orig_ptxas_metrics, orig_function)
    patched_ptxas = _normalize_ptxas_metrics(patched_ptxas_v, patched_ptxas_metrics, patched_function)
    ptxas_lookup_failed = bool(
        (orig_ptxas_v and orig_ptxas is None)
        or (patched_ptxas_v and patched_ptxas is None)
    )
    has_orig_ptxas_input = bool(orig_ptxas_v or (isinstance(orig_ptxas_metrics, dict) and orig_ptxas_metrics.get("used_regs") is not None))
    has_patched_ptxas_input = bool(patched_ptxas_v or (isinstance(patched_ptxas_metrics, dict) and patched_ptxas_metrics.get("used_regs") is not None))
    ptxas_one_sided = bool(has_orig_ptxas_input ^ has_patched_ptxas_input)

    regs_delta: Optional[int] = None
    stack_frame_delta: Optional[int] = None
    spill_stores_delta: Optional[int] = None
    spill_loads_delta: Optional[int] = None
    if orig_ptxas is not None and patched_ptxas is not None:
        regs_delta = patched_ptxas["used_regs"] - orig_ptxas["used_regs"]
        stack_frame_delta = (
            patched_ptxas["stack_frame_bytes"] - orig_ptxas["stack_frame_bytes"]
        )
        spill_stores_delta = (
            patched_ptxas["spill_stores_bytes"] - orig_ptxas["spill_stores_bytes"]
        )
        spill_loads_delta = (
            patched_ptxas["spill_loads_bytes"] - orig_ptxas["spill_loads_bytes"]
        )

    is_attn_or_gemm = (
        is_hot_attention_or_gemm_kernel(
            function_name=patched_function,
            source_hint=source_hint,
            kernel_category=kernel_category,
        )
        or is_hot_attention_or_gemm_kernel(
            function_name=orig_function,
            source_hint=source_hint,
            kernel_category=kernel_category,
        )
    )

    risk_reasons: List[str] = []
    if stack_frame_delta is not None and stack_frame_delta > 0:
        risk_reasons.append(f"NEW_STACK_FRAME_LOCAL_MEM(+{stack_frame_delta}_bytes)")
    if spill_stores_delta is not None and spill_stores_delta > 0:
        risk_reasons.append(f"NEW_REGISTER_SPILL_STORES(+{spill_stores_delta}_bytes)")
    if spill_loads_delta is not None and spill_loads_delta > 0:
        risk_reasons.append(f"NEW_REGISTER_SPILL_LOADS(+{spill_loads_delta}_bytes)")
    if is_attn_or_gemm:
        if regs_delta is not None:
            if regs_delta > 0:
                risk_reasons.append(f"ATTENTION_OR_GEMM_PTXAS_REGS_INCREASE(+{regs_delta})")
        elif register_delta is not None and register_delta > 0:
            risk_reasons.append(f"ATTENTION_OR_GEMM_DECLARED_REGS_INCREASE(+{register_delta})")

    has_risk = bool(risk_reasons)
    callee_spills_present = bool(
        (patched_ptxas and patched_ptxas.get("callee_spills_present"))
        or (orig_ptxas and orig_ptxas.get("callee_spills_present"))
    )
    # R4.1: For hot attention/GEMM/MoE kernels, virtual `.reg` declarations do NOT measure physical
    # register allocation or live-range extension across inner loops; ONLY two-sided `ptxas -v`
    # (`regs_delta is not None`) clears `REGISTER_PRESSURE_UNVERIFIED`!
    unverified = bool(is_attn_or_gemm and regs_delta is None)
    flags: List[str] = []
    if has_risk:
        flags.append("REGISTER_PRESSURE_RISK")
    if ptx_lookup_failed:
        flags.append("PTX_FUNCTION_NOT_FOUND")
    if ptxas_lookup_failed:
        flags.append("PTXAS_FUNCTION_NOT_FOUND")
    if ptxas_one_sided:
        flags.append("PTXAS_ONE_SIDED")
    if callee_spills_present:
        flags.append("CALLEE_SPILLS_PRESENT")
    if unverified:
        flags.append("REGISTER_PRESSURE_UNVERIFIED")

    requires_review = bool(
        has_risk or unverified or ptx_lookup_failed or ptxas_lookup_failed or ptxas_one_sided or callee_spills_present
    )

    return {
        "schema_version": "fpcert_register_pressure_v1",
        "is_attention_or_gemm": is_attn_or_gemm,
        "orig_declared_registers": orig_decl["total_declared_registers"] if orig_decl else None,
        "patched_declared_registers": patched_decl["total_declared_registers"] if patched_decl else None,
        "register_delta": register_delta,
        "non_pred_register_delta": non_pred_register_delta,
        "pred_register_delta": pred_register_delta,
        "orig_declared_by_type": orig_decl["by_type"] if orig_decl else {},
        "patched_declared_by_type": patched_decl["by_type"] if patched_decl else {},
        "declared_delta_by_type": declared_delta_by_type,
        "ptxas_available": (orig_ptxas is not None and patched_ptxas is not None),
        "orig_ptxas": orig_ptxas,
        "patched_ptxas": patched_ptxas,
        "regs_delta": regs_delta,
        "stack_frame_delta": stack_frame_delta,
        "spill_stores_delta": spill_stores_delta,
        "spill_loads_delta": spill_loads_delta,
        "ptx_lookup_failed": ptx_lookup_failed,
        "ptxas_lookup_failed": ptxas_lookup_failed,
        "ptxas_one_sided": ptxas_one_sided,
        "register_pressure_unverified": unverified,
        "register_pressure_risk": has_risk,
        "flags": flags,
        "risk_reasons": risk_reasons,
        "requires_mandatory_human_review": requires_review,
        "policy_reference": "docs/upstream_lessons.md#ml-explore-mlx-5216",
    }
