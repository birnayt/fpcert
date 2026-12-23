"""Real Triton MLIR (`.ttir` and `.ttgir`) Frontend -> NumIR (v3.0).

Parses real Triton MLIR generated offline by `triton.compiler.compile` for both
NVIDIA CUDA (`sm_80`/`sm_90`/`sm_100`/`sm_120`) and AMD ROCm (`gfx942`/`gfx950`),
supporting `tt.func`, `arith.*`, `math.*`, `tt.fp_to_fp`, `tt.bitcast`, `tt.splat`,
`tt.load`, `tt.store`, `tt.reduce`, `tt.extern_elementwise`, `arith.cmpf`/`cmpi`,
`arith.select`, `scf.if`, and `scf.for`.
"""
from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

from .numir import (
    NumFlags,
    NumFunction,
    NumModule,
    NumNode,
    NumOp,
    NumType,
    PathGuard,
    sha256_text,
)

_RE_TT_FUNC = re.compile(r"tt\.func\s+(?:public\s+|private\s+)?@([A-Za-z0-9_$.]+)\s*\(")
_RE_TARGET_ATTR = re.compile(r'ttg\.target\s*=\s*"([^"]+)"')
_RE_SSA_DEF = re.compile(
    r"^\s*(%[A-Za-z0-9_$.]+(?::\d+)?(?:\s*,\s*%[A-Za-z0-9_$.]+(?::\d+)?)*)\s*=\s*(.+)$"
)
_RE_SSA_REF = re.compile(r"%[A-Za-z0-9_$.]+(?:#\d+)?")
_RE_SCF_ITER_ARGS = re.compile(r"\biter_args\s*\(([^)]*)\)")
_RE_SCF_RESULT_TYPES = re.compile(r"->\s*\(([^)]*)\)|->\s*([^{\s:]+)")
_RE_FLOAT_CONST = re.compile(
    r"dense<\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|0[xX][0-9a-fA-F]+)\s*>"
    r"|(?<![A-Za-z0-9_.])([+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|0[xX][0-9a-fA-F]+)(?![A-Za-z0-9_.])"
)
_RE_INT_CONST = re.compile(r"dense<\s*(-?\d+)\s*>|(?<![A-Za-z0-9_.])(-?\d+)(?![A-Za-z0-9_.])")
_RE_MAKE_RANGE_START = re.compile(r"\bstart\s*=\s*(-?\d+)")
_RE_MAKE_RANGE_END = re.compile(r"\bend\s*=\s*(-?\d+)")


def _mlir_type_to_numtype(type_str: str) -> NumType:
    low = type_str.lower()
    if "f8e4m3fnuz" in low:
        return NumType.FP8_E4M3FNUZ
    if "f8e4m3fn" in low or "f8e4m3" in low:
        return NumType.FP8_E4M3FN
    if "f8e5m2" in low:
        return NumType.FP8_E5M2
    if "f4e2m1" in low or "e2m1" in low:
        return NumType.FP4_E2M1
    if "f8e8m0" in low or "ue8m0" in low or "e8m0" in low:
        return NumType.E8M0
    if "f64" in low:
        return NumType.F64
    if "f32" in low:
        return NumType.F32
    if "bf16" in low:
        return NumType.BF16
    if "f16" in low:
        return NumType.F16
    if "i64" in low:
        return NumType.I64
    if "i32" in low:
        return NumType.I32
    if "i16" in low:
        return NumType.I16
    if "i8" in low:
        return NumType.I8
    if "i1" in low:
        return NumType.I1
    if "!tt.ptr" in low:
        return NumType.PTR
    return NumType.F32


def _expand_ssa_defs(lhs: str) -> List[str]:
    """Expand MLIR multi-result definitions like `%s_4:2` into `['%s_4#0', '%s_4#1']`."""
    expanded: List[str] = []
    for raw_tok in lhs.split(","):
        tok = raw_tok.strip()
        if not tok:
            continue
        if ":" in tok:
            base, count_str = tok.rsplit(":", 1)
            if count_str.isdigit():
                n = int(count_str)
                if n == 1:
                    expanded.append(base)
                else:
                    for idx in range(n):
                        expanded.append(f"{base}#{idx}")
                continue
        expanded.append(tok)
    return expanded


def _extract_result_types(rhs: str, count: int) -> List[NumType]:
    """Extract a tuple of MLIR result types `-> (t0, t1)` or single type for multi-result ops."""
    clean = re.sub(r"\bloc\([^)]*\)\s*$", "", rhs).strip()
    m = _RE_SCF_RESULT_TYPES.search(clean)
    if m:
        if m.group(1) is not None:
            parts = [p.strip() for p in m.group(1).split(",") if p.strip()]
            types = [_mlir_type_to_numtype(p) for p in parts]
            while len(types) < count:
                types.append(types[-1] if types else NumType.F32)
            return types[:count]
        if m.group(2) is not None:
            return [_mlir_type_to_numtype(m.group(2))] * count
    return [_extract_result_type(rhs)] * count


def _extract_result_type(rhs: str) -> NumType:
    # Strip trailing loc(...)
    clean = re.sub(r"\bloc\([^)]*\)\s*$", "", rhs).strip()
    if " to " in clean:
        tail = clean.rsplit(" to ", 1)[-1]
        return _mlir_type_to_numtype(tail)
    if ":" in clean:
        tail = clean.rsplit(":", 1)[-1]
        if "->" in tail:
            tail = tail.rsplit("->", 1)[-1]
        return _mlir_type_to_numtype(tail)
    return NumType.F32


def _parse_ttir_constant(rhs: str, dtype: NumType) -> Tuple[Optional[float], Optional[int]]:
    clean = re.sub(r"\bloc\([^)]*\)\s*$", "", rhs).strip()
    # Extract value before the final ':' type annotation
    val_part = clean.split("arith.constant", 1)[-1]
    if ":" in val_part:
        val_part = val_part.split(":", 1)[0]
    val_part = val_part.strip()

    # Fail closed on non-splat multi-element dense<[...]> array constants (P2)
    if re.search(r"dense<\s*\[", val_part):
        return (None, None)

    if dtype == NumType.I1:
        if "true" in val_part:
            return (1.0, 1)
        if "false" in val_part:
            return (0.0, 0)
    if dtype.is_int:
        m = _RE_INT_CONST.search(val_part)
        if m:
            s = m.group(1) or m.group(2)
            iv = int(s)
            return (float(iv), iv)
        return (None, None)

    # Float constant (handle 0x... hex with exact dtype width, or decimal, or +-inf)
    val_lower = val_part.lower()
    if "+inf" in val_lower:
        return (math.inf, None)
    if "-inf" in val_lower:
        return (-math.inf, None)
    m = _RE_FLOAT_CONST.search(val_part)
    if m:
        raw = m.group(1) or m.group(2)
        if raw.lower().startswith("0x"):
            import struct
            bits = int(raw, 16)
            if dtype == NumType.F16:
                fv = struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]
            elif dtype == NumType.BF16:
                fv = struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]
            elif dtype == NumType.F64 or len(raw) > 10:
                fv = struct.unpack("<d", struct.pack("<Q", bits & 0xFFFFFFFFFFFFFFFF))[0]
            else:
                fv = struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]
            return (fv, bits)
        try:
            return (float(raw), None)
        except ValueError:
            pass
    mi = _RE_INT_CONST.search(val_part)
    if mi:
        iv = int(mi.group(1) or mi.group(2))
        return (float(iv), iv)
    return (None, None)


def _detect_reduce_op(body_lines: Sequence[Tuple[int, str]], start_idx: int) -> Tuple[NumOp, int]:
    """Inspect a `tt.reduce(...)` region to classify sum vs max vs min and return closing index."""
    depth = 0
    found_op = NumOp.REDUCE_SUM
    i = start_idx
    n = len(body_lines)
    while i < n:
        _, ln = body_lines[i]
        depth += ln.count("{") - ln.count("}")
        if "arith.maximumf" in ln or "arith.maxnumf" in ln or "arith.maxsi" in ln:
            found_op = NumOp.REDUCE_MAX
        elif "arith.minimumf" in ln or "arith.minnumf" in ln or "arith.minsi" in ln:
            found_op = NumOp.REDUCE_MIN
        elif "arith.addf" in ln or "arith.addi" in ln:
            found_op = NumOp.REDUCE_SUM
        if depth <= 0 and i > start_idx:
            return found_op, i
        i += 1
    return found_op, start_idx


def _extract_tt_func_params(header_line: str) -> List[str]:
    """Extract top-level parameter declarations from a `tt.func` header, handling nested `loc(...)` and `{...}`."""
    m = _RE_TT_FUNC.search(header_line)
    start = m.end() if m else (header_line.find("(") + 1)
    if start <= 0:
        return []
    depth_p = 1
    depth_b = 0
    depth_a = 0
    in_str = False
    escape = False
    end = -1
    for idx in range(start, len(header_line)):
        ch = header_line[idx]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "(":
            depth_p += 1
        elif ch == ")":
            depth_p -= 1
            if depth_p == 0:
                end = idx
                break
        elif ch == "{":
            depth_b += 1
        elif ch == "}":
            depth_b = max(0, depth_b - 1)
        elif ch == "<":
            depth_a += 1
        elif ch == ">":
            depth_a = max(0, depth_a - 1)
    if end < 0:
        return []
    inner = header_line[start:end]
    params: List[str] = []
    cur: List[str] = []
    depth_p = depth_b = depth_a = 0
    in_str = False
    escape = False
    for ch in inner:
        if in_str:
            cur.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            cur.append(ch)
        elif ch == "(":
            depth_p += 1
            cur.append(ch)
        elif ch == ")":
            depth_p = max(0, depth_p - 1)
            cur.append(ch)
        elif ch == "{":
            depth_b += 1
            cur.append(ch)
        elif ch == "}":
            depth_b = max(0, depth_b - 1)
            cur.append(ch)
        elif ch == "<":
            depth_a += 1
            cur.append(ch)
        elif ch == ">":
            depth_a = max(0, depth_a - 1)
            cur.append(ch)
        elif ch == "," and depth_p == 0 and depth_b == 0 and depth_a == 0:
            s = "".join(cur).strip()
            if s:
                params.append(s)
            cur = []
        else:
            cur.append(ch)
    s = "".join(cur).strip()
    if s:
        params.append(s)
    return params


def _parse_single_ttir_function(
    name: str,
    header_line: str,
    body_lines: List[Tuple[int, str]],
    backend: str,
    target_arch: str,
    source_file: str,
    ir_sha256: str,
) -> NumFunction:
    nodes: List[NumNode] = []
    ssa_map: Dict[str, str] = {}
    inputs: List[str] = []
    outputs: List[str] = []
    counter = 0

    def fresh_id(prefix: str) -> str:
        nonlocal counter
        counter += 1
        return f"{prefix}_{counter}"

    def add_node(node: NumNode) -> str:
        nodes.append(node)
        return node.id

    # Register function parameters as INPUT nodes (balanced parens handle inline `loc(...)` attributes)
    for param in _extract_tt_func_params(header_line):
        clean_param = re.sub(r"\bloc\s*\([^)]*\)", "", param).strip()
        pm = re.search(r"(%[A-Za-z0-9_$.]+)\s*:\s*([^,{]+)", clean_param)
        if pm:
            pname = pm.group(1)
            ptype = _mlir_type_to_numtype(pm.group(2))
            nid = fresh_id("arg")
            add_node(NumNode(
                id=nid, op=NumOp.INPUT, dtype=ptype,
                block="entry", source_line=0, raw_inst=param.strip(),
            ))
            ssa_map[pname] = nid
            inputs.append(nid)

    def resolve(ssa_name: str, default_dt: NumType, lineno: int) -> str:
        if ssa_name in ssa_map:
            return ssa_map[ssa_name]
        # Fail-closed: unresolved SSA references NEVER become finite INPUTs!
        uid = fresh_id("unk")
        add_node(NumNode(
            id=uid, op=NumOp.UNKNOWN, dtype=default_dt,
            block="entry", source_line=lineno, raw_inst=f"unresolved_ssa({ssa_name})",
        ))
        ssa_map[ssa_name] = uid
        return uid

    # Track `scf.if` scopes: each entry holds
    # {"depth": int, "guard": PathGuard | None, "cond_id": str | None, "dsts": List[str],
    #  "types": List[NumType], "in_else": bool, "then_yields": List[str] | None,
    #  "else_yields": List[str] | None, "lineno": int}
    if_stack: List[dict] = []
    # Track `scf.for` loop scopes: list of (brace_depth_at_for, dst_names, res_types, init_ids)
    loop_stack: List[Tuple[int, List[str], List[NumType], List[str]]] = []
    brace_depth = 0

    def _active_guards() -> Tuple[PathGuard, ...]:
        return tuple(e["guard"] for e in if_stack if e["guard"] is not None)

    i = 0
    n_lines = len(body_lines)
    while i < n_lines:
        lineno, raw = body_lines[i]
        stripped = raw.strip()
        if not stripped or stripped.startswith("//") or stripped.startswith("#"):
            i += 1
            continue

        # Handle `scf.yield %v0, %v1 : t0, t1` belonging to innermost enclosing `scf.if` or `scf.for`
        if stripped.startswith("scf.yield"):
            inner_if_depth = if_stack[-1]["depth"] if if_stack else -1
            inner_loop_depth = loop_stack[-1][0] if loop_stack else -1
            yield_body = stripped.split(":", 1)[0]
            y_refs = _RE_SSA_REF.findall(yield_body)
            if inner_if_depth > inner_loop_depth and if_stack:
                top_if = if_stack[-1]
                if top_if["dsts"]:
                    resolved_y = [
                        resolve(
                            y_refs[idx],
                            top_if["types"][idx] if idx < len(top_if["types"]) else NumType.F32,
                            lineno,
                        )
                        for idx in range(min(len(top_if["dsts"]), len(y_refs)))
                    ]
                    if top_if["in_else"]:
                        top_if["else_yields"] = resolved_y
                    else:
                        top_if["then_yields"] = resolved_y
            elif loop_stack and inner_loop_depth >= inner_if_depth:
                _, loop_dsts, loop_types, _ = loop_stack[-1]
                if loop_dsts:
                    for idx, dst_ssa in enumerate(loop_dsts):
                        if idx < len(y_refs):
                            dt_k = loop_types[idx] if idx < len(loop_types) else NumType.F32
                            ssa_map[dst_ssa] = resolve(y_refs[idx], dt_k, lineno)
            brace_depth += stripped.count("{") - stripped.count("}")
            i += 1
            continue

        # Handle `scf.for` (bare or multi-result `%s_4:2 = scf.for %iv = ... iter_args(...) -> (...)`)
        if stripped.startswith("scf.for ") or "= scf.for " in stripped:
            loop_dsts: List[str] = []
            rhs_for = stripped
            mfor = _RE_SSA_DEF.match(stripped)
            if mfor:
                loop_dsts = _expand_ssa_defs(mfor.group(1))
                rhs_for = mfor.group(2).strip()
            # Bind induction variable (`scf.for %iv = ...`) as an integer INPUT
            m_iv = re.match(r"scf\.for\s+(%[A-Za-z0-9_$.]+)\s*=", rhs_for)
            if m_iv:
                iv_ssa = m_iv.group(1)
                iv_dt = NumType.I64 if ": i64" in rhs_for else NumType.I32
                iv_id = fresh_id("loop_iv")
                add_node(NumNode(
                    id=iv_id, op=NumOp.INPUT, dtype=iv_dt,
                    block="loop", source_line=lineno, raw_inst=f"loop_iv({iv_ssa})",
                ))
                ssa_map[iv_ssa] = iv_id
                inputs.append(iv_id)
            res_types = _extract_result_types(rhs_for, max(len(loop_dsts), 1))
            init_ids: List[str] = []
            m_iter = _RE_SCF_ITER_ARGS.search(rhs_for)
            if m_iter:
                for idx, pair in enumerate(m_iter.group(1).split(",")):
                    pm = re.match(r"\s*(%[A-Za-z0-9_$.]+)\s*=\s*(%[A-Za-z0-9_$.]+(?:#\d+)?)\s*$", pair)
                    if pm:
                        arg_ssa, init_ssa = pm.group(1), pm.group(2)
                        dt_k = res_types[idx] if idx < len(res_types) else NumType.F32
                        init_id = resolve(init_ssa, dt_k, lineno)
                        init_ids.append(init_id)
                        # Sound loop-carried PHI: iteration 0 uses init_id, iteration >= 1 uses carry INPUT
                        carry_id = fresh_id("loop_carry")
                        add_node(NumNode(
                            id=carry_id, op=NumOp.INPUT, dtype=dt_k,
                            block="loop", source_line=lineno, raw_inst=f"loop_carry({arg_ssa})",
                        ))
                        inputs.append(carry_id)
                        phi_id = fresh_id("phi")
                        add_node(NumNode(
                            id=phi_id, op=NumOp.PHI, dtype=dt_k, args=(init_id, carry_id),
                            path_preds=_active_guards(),
                            source_line=lineno, raw_inst=f"iter_arg({arg_ssa} = {init_ssa})",
                        ))
                        ssa_map[arg_ssa] = phi_id
            loop_stack.append((brace_depth, loop_dsts, res_types, init_ids))
            brace_depth += stripped.count("{") - stripped.count("}")
            i += 1
            continue

        # Handle `scf.if %cond` (bare OR value-returning `%res = scf.if %cond -> (ty) { ... }`)
        if stripped.startswith("scf.if ") or "= scf.if " in stripped:
            if_dsts: List[str] = []
            rhs_if = stripped
            mif = _RE_SSA_DEF.match(stripped)
            if mif:
                if_dsts = _expand_ssa_defs(mif.group(1))
                rhs_if = mif.group(2).strip()
            if_types = _extract_result_types(rhs_if, max(len(if_dsts), 1)) if if_dsts else []
            m_cond = _RE_SSA_REF.search(rhs_if.split("scf.if", 1)[1])
            cid: Optional[str] = None
            guard_obj: Optional[PathGuard] = None
            if m_cond:
                cid = resolve(m_cond.group(0), NumType.I1, lineno)
                guard_obj = PathGuard(pred_id=cid, expected_truth=True)
            if_stack.append({
                "depth": brace_depth,
                "guard": guard_obj,
                "cond_id": cid,
                "dsts": if_dsts,
                "types": if_types,
                "in_else": False,
                "then_yields": None,
                "else_yields": None,
                "lineno": lineno,
            })
            brace_depth += stripped.count("{") - stripped.count("}")
            i += 1
            continue

        if stripped.startswith("} else {") or stripped.startswith("} else"):
            if if_stack:
                top_if = if_stack[-1]
                top_if["in_else"] = True
                if top_if["guard"] is not None:
                    g_if = top_if["guard"]
                    top_if["guard"] = PathGuard(pred_id=g_if.pred_id, expected_truth=(not g_if.expected_truth))
            brace_depth += stripped.count("{") - stripped.count("}")
            i += 1
            continue

        # Pop expired scf.if guards and scf.for scopes on closing brace
        if stripped.startswith("}"):
            brace_depth += stripped.count("{") - stripped.count("}")
            while if_stack and brace_depth <= if_stack[-1]["depth"]:
                closed_if = if_stack.pop()
                outer_preds = _active_guards()
                for idx, dst_ssa in enumerate(closed_if["dsts"]):
                    dt_k = closed_if["types"][idx] if idx < len(closed_if["types"]) else NumType.F32
                    ty = closed_if["then_yields"]
                    ey = closed_if["else_yields"]
                    if ty is not None and ey is not None and idx < len(ty) and idx < len(ey):
                        # Preserve exact branch condition when available; fall back to PHI otherwise
                        if closed_if["cond_id"] is not None:
                            sid = fresh_id("if_sel")
                            add_node(NumNode(
                                id=sid, op=NumOp.SELECT, dtype=dt_k,
                                args=(closed_if["cond_id"], ty[idx], ey[idx]),
                                path_preds=outer_preds, source_line=lineno,
                                raw_inst=f"scf_if_select({dst_ssa})",
                            ))
                            ssa_map[dst_ssa] = sid
                        else:
                            pid = fresh_id("if_phi")
                            add_node(NumNode(
                                id=pid, op=NumOp.PHI, dtype=dt_k,
                                args=(ty[idx], ey[idx]),
                                path_preds=outer_preds, source_line=lineno,
                                raw_inst=f"scf_if_phi({dst_ssa})",
                            ))
                            ssa_map[dst_ssa] = pid
                    else:
                        # Missing else branch or yield -> fail-closed UNKNOWN (never finite INPUT!)
                        uid = fresh_id("unk_if")
                        add_node(NumNode(
                            id=uid, op=NumOp.UNKNOWN, dtype=dt_k,
                            path_preds=outer_preds, source_line=lineno,
                            raw_inst=f"scf_if_incomplete({dst_ssa})",
                        ))
                        ssa_map[dst_ssa] = uid
            while loop_stack and brace_depth <= loop_stack[-1][0]:
                _, loop_dsts, res_types, _ = loop_stack.pop()
                # Fail-closed fallback if scf.yield did not bind the loop results
                for idx, dst_ssa in enumerate(loop_dsts):
                    if dst_ssa not in ssa_map:
                        dt_k = res_types[idx] if idx < len(res_types) else NumType.F32
                        uid = fresh_id("unk_for")
                        add_node(NumNode(
                            id=uid, op=NumOp.UNKNOWN, dtype=dt_k,
                            block="loop_exit", source_line=lineno, raw_inst=f"scf_for_unbound({dst_ssa})",
                        ))
                        ssa_map[dst_ssa] = uid
            i += 1
            continue

        cur_preds = _active_guards()

        # Handle `tt.store` (no SSA destination)
        if stripped.startswith("tt.store "):
            refs = _RE_SSA_REF.findall(stripped)
            dt = _extract_result_type(stripped)
            if len(refs) >= 2:
                val_id = resolve(refs[1], dt, lineno)
                nid = fresh_id("store")
                add_node(NumNode(
                    id=nid, op=NumOp.STORE, dtype=dt, args=(val_id,),
                    path_preds=cur_preds, source_line=lineno, raw_inst=stripped,
                ))
                outputs.append(nid)
            brace_depth += stripped.count("{") - stripped.count("}")
            i += 1
            continue

        mdef = _RE_SSA_DEF.match(stripped)
        if not mdef:
            brace_depth += stripped.count("{") - stripped.count("}")
            i += 1
            continue

        dst_names = _expand_ssa_defs(mdef.group(1))
        dst = dst_names[0]
        rhs = mdef.group(2).strip()
        dt = _extract_result_type(rhs)

        # Fast-math / rounding flags in MLIR
        flags = NumFlags(
            ftz=("ftz" in rhs.lower()),
            approx=("approx" in rhs.lower() or "fastmath<fast>" in rhs.lower()),
            satfinite=("satfinite" in rhs.lower() or "fp_to_fp" in rhs),
            fast=("fastmath<fast>" in rhs.lower()),
            nnan=("nnan" in rhs.lower()),
            ninf=("ninf" in rhs.lower()),
        )

        # `arith.constant`
        if rhs.startswith("arith.constant "):
            fv, iv = _parse_ttir_constant(rhs, dt)
            nid = fresh_id("const")
            if fv is None and iv is None:
                # Fail closed (P2): non-splat dense arrays or unparsed constants become unconstrained UNKNOWN, never 0.0!
                add_node(NumNode(
                    id=nid, op=NumOp.UNKNOWN, dtype=dt,
                    flags=flags, path_preds=cur_preds, source_line=lineno, raw_inst=stripped,
                ))
            else:
                add_node(NumNode(
                    id=nid, op=NumOp.CONST, dtype=dt, const_val=fv, const_int=iv,
                    flags=flags, path_preds=cur_preds, source_line=lineno, raw_inst=stripped,
                ))
            ssa_map[dst] = nid
            i += 1
            continue

        # `tt.reduce` multi-line region
        if rhs.startswith('"tt.reduce"') or rhs.startswith("tt.reduce"):
            refs = _RE_SSA_REF.findall(rhs.split("{", 1)[0])
            red_op, end_i = _detect_reduce_op(body_lines, i)
            red_dt = _extract_result_type(body_lines[end_i][1]) if end_i < n_lines else dt
            arg_ids = tuple(resolve(r, red_dt, lineno) for r in refs[:1])
            nid = fresh_id("reduce")
            add_node(NumNode(
                id=nid, op=red_op, dtype=red_dt, args=arg_ids,
                flags=flags, path_preds=cur_preds, source_line=lineno, raw_inst=stripped,
            ))
            ssa_map[dst] = nid
            i = end_i + 1
            continue

        # `tt.load`
        if rhs.startswith("tt.load "):
            nid = fresh_id("load")
            add_node(NumNode(
                id=nid, op=NumOp.LOAD, dtype=dt,
                flags=flags, path_preds=cur_preds, source_line=lineno, raw_inst=stripped,
            ))
            ssa_map[dst] = nid
            inputs.append(nid)
            i += 1
            continue

        # `tt.get_program_id` / `tt.get_num_programs` -> legitimate integer grid index INPUT
        if rhs.startswith(("tt.get_program_id", "tt.get_num_programs")):
            nid = fresh_id("pid")
            add_node(NumNode(
                id=nid, op=NumOp.INPUT, dtype=dt if dt.is_int else NumType.I32,
                flags=flags, path_preds=cur_preds, source_line=lineno, raw_inst=stripped,
            ))
            ssa_map[dst] = nid
            inputs.append(nid)
            i += 1
            continue

        # `tt.addptr` / `tt.make_tensor_ptr` / `tt.advance` -> pure pointer arithmetic:
        # alias to the base pointer without allocating a NumNode (preserves stable load_* IDs).
        if rhs.startswith(("tt.addptr ", "tt.make_tensor_ptr ", "tt.advance ")):
            ptr_refs = _RE_SSA_REF.findall(rhs)
            if ptr_refs and ptr_refs[0] in ssa_map:
                ssa_map[dst] = ssa_map[ptr_refs[0]]
            i += 1
            continue

        # `tt.make_range {end = E : i32, start = S : i32}` -> bounded integer input [S, E - 1] (GAP-05)
        if rhs.startswith("tt.make_range"):
            ms = _RE_MAKE_RANGE_START.search(rhs)
            me = _RE_MAKE_RANGE_END.search(rhs)
            meta_items: Tuple[Tuple[str, str], ...] = ()
            if ms and me:
                s_val = int(ms.group(1))
                e_val = int(me.group(1))
                if e_val > s_val:
                    meta_items = (("range_lo", str(s_val)), ("range_hi", str(e_val - 1)))
            nid = fresh_id("range")
            add_node(NumNode(
                id=nid, op=NumOp.INPUT, dtype=dt if dt.is_int else NumType.I32,
                flags=flags, path_preds=cur_preds, source_line=lineno, raw_inst=stripped,
                meta=meta_items,
            ))
            ssa_map[dst] = nid
            inputs.append(nid)
            i += 1
            continue

        # `tt.splat` / `tt.broadcast` / `tt.expand_dims` / `tt.reshape` / `ttg.convert_layout`
        if any(rhs.startswith(p) for p in ("tt.splat ", "tt.broadcast ", "tt.expand_dims ", "tt.reshape ", "ttg.convert_layout ")):
            refs = _RE_SSA_REF.findall(rhs)
            if refs:
                src_id = resolve(refs[0], dt, lineno)
                nid = fresh_id("splat")
                add_node(NumNode(
                    id=nid, op=NumOp.SPLAT, dtype=dt, args=(src_id,),
                    flags=flags, path_preds=cur_preds, source_line=lineno, raw_inst=stripped,
                ))
                ssa_map[dst] = nid
            i += 1
            continue

        # `tt.bitcast` / `arith.bitcast`
        if rhs.startswith("tt.bitcast ") or rhs.startswith("arith.bitcast "):
            refs = _RE_SSA_REF.findall(rhs)
            if refs:
                src_id = resolve(refs[0], dt, lineno)
                nid = fresh_id("bitcast")
                add_node(NumNode(
                    id=nid, op=NumOp.BITCAST, dtype=dt, args=(src_id,),
                    flags=flags, path_preds=cur_preds, source_line=lineno, raw_inst=stripped,
                ))
                ssa_map[dst] = nid
            i += 1
            continue

        # `tt.fp_to_fp` / `arith.extf` / `arith.truncf` / `arith.sitofp` / `arith.uitofp` / `arith.fptosi` / `arith.extsi` / `arith.extui` / `arith.trunci`
        if any(
            rhs.startswith(p)
            for p in (
                "tt.fp_to_fp ", "arith.extf ", "arith.truncf ", "arith.sitofp ",
                "arith.uitofp ", "arith.fptosi ", "arith.fptoui ",
                "arith.extsi ", "arith.extui ", "arith.trunci ",
            )
        ):
            refs = _RE_SSA_REF.findall(rhs)
            if refs:
                src_id = resolve(refs[0], dt, lineno)
                is_sat = rhs.startswith("tt.fp_to_fp ") or dt in (
                    NumType.FP8_E4M3FN, NumType.FP8_E4M3FNUZ, NumType.FP8_E5M2, NumType.FP4_E2M1, NumType.E8M0
                )
                cast_flags = flags
                if rhs.startswith(("arith.fptosi ", "arith.fptoui ", "arith.extui ", "arith.uitofp ")):
                    cast_flags = NumFlags(
                        ftz=flags.ftz,
                        approx=flags.approx,
                        satfinite=flags.satfinite,
                        fast=flags.fast,
                        nnan=flags.nnan,
                        ninf=flags.ninf,
                        rounding="rz" if rhs.startswith(("arith.fptosi ", "arith.fptoui ")) else flags.rounding,
                        unsigned=rhs.startswith(("arith.fptoui ", "arith.extui ", "arith.uitofp ")),
                    )
                nid = fresh_id("cast")
                add_node(NumNode(
                    id=nid, op=NumOp.SAT_CAST if is_sat else NumOp.CAST,
                    dtype=dt, args=(src_id,), flags=cast_flags,
                    path_preds=cur_preds, source_line=lineno, raw_inst=stripped,
                    target_dtype=dt,
                ))
                ssa_map[dst] = nid
            i += 1
            continue

        # `arith.cmpf` / `arith.cmpi`
        if rhs.startswith("arith.cmpf ") or rhs.startswith("arith.cmpi "):
            parts_c = rhs.split(",", 1)
            pred_tok = parts_c[0].split()[-1].strip().lower()
            cmp_map = {
                "oeq": NumOp.CMP_EQ, "ueq": NumOp.CMP_EQ, "eq": NumOp.CMP_EQ,
                "one": NumOp.CMP_NE, "une": NumOp.CMP_NE, "ne": NumOp.CMP_NE,
                "olt": NumOp.CMP_LT, "ult": NumOp.CMP_LT, "slt": NumOp.CMP_LT,
                "ole": NumOp.CMP_LE, "ule": NumOp.CMP_LE, "sle": NumOp.CMP_LE,
                "ogt": NumOp.CMP_GT, "ugt": NumOp.CMP_GT, "sgt": NumOp.CMP_GT,
                "oge": NumOp.CMP_GE, "uge": NumOp.CMP_GE, "sge": NumOp.CMP_GE,
                "uno": NumOp.CMP_UNO, "ord": NumOp.CMP_ORD,
            }
            is_fp_cmp = rhs.startswith("arith.cmpf ")
            if pred_tok in ("true", "false"):
                nid = fresh_id("const")
                add_node(NumNode(
                    id=nid, op=NumOp.CONST, dtype=NumType.I1,
                    const_int=(1 if pred_tok == "true" else 0),
                    flags=flags, path_preds=cur_preds, source_line=lineno, raw_inst=stripped,
                ))
                ssa_map[dst] = nid
                i += 1
                continue
            cop = cmp_map.get(pred_tok, NumOp.UNKNOWN)
            refs = _RE_SSA_REF.findall(rhs)
            if len(refs) >= 2:
                a_id = resolve(refs[0], dt, lineno)
                b_id = resolve(refs[1], dt, lineno)
                cmp_flags = NumFlags(
                    ftz=flags.ftz,
                    approx=flags.approx,
                    satfinite=flags.satfinite,
                    nnan=flags.nnan,
                    ninf=flags.ninf,
                    nsz=flags.nsz,
                    arcp=flags.arcp,
                    reassoc=flags.reassoc,
                    fast=flags.fast,
                    rounding=flags.rounding,
                    denorms_disabled=flags.denorms_disabled,
                    unsigned=(not is_fp_cmp and pred_tok in ("ugt", "uge", "ult", "ule")),
                    unordered=(is_fp_cmp and pred_tok in ("ueq", "une", "ult", "ule", "ugt", "uge", "uno")),
                )
                nid = fresh_id("cmp")
                add_node(NumNode(
                    id=nid, op=cop, dtype=NumType.I1, args=(a_id, b_id),
                    flags=cmp_flags, path_preds=cur_preds, source_line=lineno, raw_inst=stripped,
                    meta=(("cmp_pred", pred_tok),),
                ))
                ssa_map[dst] = nid
            i += 1
            continue

        # `arith.select %cond, %true_val, %false_val`
        if rhs.startswith("arith.select "):
            refs = _RE_SSA_REF.findall(rhs)
            if len(refs) >= 3:
                c_id = resolve(refs[0], NumType.I1, lineno)
                t_id = resolve(refs[1], dt, lineno)
                f_id = resolve(refs[2], dt, lineno)
                nid = fresh_id("select")
                add_node(NumNode(
                    id=nid, op=NumOp.SELECT, dtype=dt, args=(c_id, t_id, f_id),
                    flags=flags, path_preds=cur_preds, source_line=lineno, raw_inst=stripped,
                ))
                ssa_map[dst] = nid
            i += 1
            continue

        # `tt.extern_elementwise` (libdevice e.g. `__nv_log1pf`, `__nv_erfcf`, `__nv_erff`)
        # Strict boundary-aware matching so `__nv_expm1f` / `__nv_log10f` never misclassify as EXP/LOG!
        if rhs.startswith("tt.extern_elementwise "):
            refs = _RE_SSA_REF.findall(rhs)
            sym_m = re.search(r'symbol\s*=\s*"([^"]+)"', rhs)
            sym = sym_m.group(1).lower() if sym_m else ""
            ext_op = NumOp.UNKNOWN
            if re.search(r"(?:^|_)(?:expm1|exp10|frexp|ldexp|log10|logb|ilogb|atanh|asinh|acosh|sinh|cosh|asin|acos|atan2?|cbrt|hypot|pow|fmod|remainder|remquo)[fl]?$", sym):
                ext_op = NumOp.UNKNOWN
            elif re.search(r"(?:^|_)log1p[fl]?$", sym):
                ext_op = NumOp.LOG1P
            elif re.search(r"(?:^|_)erfc[fl]?$", sym):
                ext_op = NumOp.ERFC
            elif re.search(r"(?:^|_)erf[fl]?$", sym):
                ext_op = NumOp.ERF
            elif re.search(r"(?:^|_)tanh[fl]?$", sym):
                ext_op = NumOp.TANH
            elif re.search(r"(?:^|_)exp2[fl]?$", sym):
                ext_op = NumOp.EXP2
            elif re.search(r"(?:^|_)exp[fl]?$", sym):
                ext_op = NumOp.EXP
            elif re.search(r"(?:^|_)log2[fl]?$", sym):
                ext_op = NumOp.LOG2
            elif re.search(r"(?:^|_)log[fl]?$", sym):
                ext_op = NumOp.LOG
            elif re.search(r"(?:^|_)rsqrt[fl]?$", sym):
                ext_op = NumOp.RSQRT
            elif re.search(r"(?:^|_)sqrt[fl]?$", sym):
                ext_op = NumOp.SQRT
            elif re.search(r"(?:^|_)sin[fl]?$", sym):
                ext_op = NumOp.SIN
            elif re.search(r"(?:^|_)cos[fl]?$", sym):
                ext_op = NumOp.COS
            elif re.search(r"(?:^|_)f?abs[fl]?$", sym):
                ext_op = NumOp.ABS
            ext_rnd: Optional[str] = None
            if ext_op == NumOp.UNKNOWN:
                if re.search(r"(?:^|_)floor[fl]?$", sym):
                    ext_op, ext_rnd = NumOp.ROUND_INT, "rm"
                elif re.search(r"(?:^|_)ceil[fl]?$", sym):
                    ext_op, ext_rnd = NumOp.ROUND_INT, "rp"
                elif re.search(r"(?:^|_)trunc[fl]?$", sym):
                    ext_op, ext_rnd = NumOp.ROUND_INT, "rz"
                elif re.search(r"(?:^|_)(?:rint|nearbyint)[fl]?$", sym):
                    ext_op, ext_rnd = NumOp.ROUND_INT, "rn"
            if refs:
                arg_ids = tuple(resolve(r, dt, lineno) for r in refs)
                ext_flags = (
                    NumFlags(
                        ftz=flags.ftz, approx=flags.approx, satfinite=flags.satfinite,
                        nnan=flags.nnan, ninf=flags.ninf, nsz=flags.nsz, arcp=flags.arcp,
                        reassoc=flags.reassoc, fast=flags.fast, rounding=ext_rnd,
                    )
                    if ext_rnd is not None
                    else flags
                )
                nid = fresh_id("ext")
                add_node(NumNode(
                    id=nid, op=ext_op, dtype=dt, args=arg_ids,
                    flags=ext_flags, path_preds=cur_preds, source_line=lineno, raw_inst=stripped,
                    meta=(("symbol", sym),),
                ))
                ssa_map[dst] = nid
            i += 1
            continue

        # Exact IEEE round-to-integral float ops (`math.floor`, `math.ceil`, `math.trunc`, `math.roundeven`)
        op_prefix = rhs.split(None, 1)[0].strip()
        round_int_map = {
            "math.floor": "rm",
            "math.ceil": "rp",
            "math.trunc": "rz",
            "math.roundeven": "rn",
        }
        if op_prefix in round_int_map:
            refs = _RE_SSA_REF.findall(rhs)
            if refs:
                src_id = resolve(refs[0], dt, lineno)
                rnd_flags = NumFlags(
                    ftz=flags.ftz, approx=flags.approx, satfinite=flags.satfinite,
                    nnan=flags.nnan, ninf=flags.ninf, nsz=flags.nsz, arcp=flags.arcp,
                    reassoc=flags.reassoc, fast=flags.fast, rounding=round_int_map[op_prefix],
                )
                nid = fresh_id("rint")
                add_node(NumNode(
                    id=nid, op=NumOp.ROUND_INT, dtype=dt, args=(src_id,),
                    flags=rnd_flags, path_preds=cur_preds, source_line=lineno, raw_inst=stripped,
                ))
                ssa_map[dst] = nid
            i += 1
            continue

        # Unary & binary `arith.*` / `math.*`
        op_table = {
            "arith.addf": NumOp.ADD,
            "arith.subf": NumOp.SUB,
            "arith.mulf": NumOp.MUL,
            "arith.divf": NumOp.DIV,
            "arith.negf": NumOp.NEG,
            "arith.maximumf": NumOp.MAX,
            "arith.maxnumf": NumOp.MAX,
            "arith.minimumf": NumOp.MIN,
            "arith.minnumf": NumOp.MIN,
            "arith.maxsi": NumOp.MAX,
            "arith.maxui": NumOp.MAX,
            "arith.minsi": NumOp.MIN,
            "arith.minui": NumOp.MIN,
            "arith.addi": NumOp.IADD,
            "arith.subi": NumOp.ISUB,
            "arith.muli": NumOp.IMUL,
            "arith.divsi": NumOp.IDIV,
            "arith.divui": NumOp.IDIV,
            "arith.shli": NumOp.SHL,
            "arith.shrui": NumOp.LSHR,
            "arith.shrsi": NumOp.ASHR,
            "arith.andi": NumOp.AND,
            "arith.ori": NumOp.OR,
            "arith.xori": NumOp.XOR,
            "math.exp": NumOp.EXP,
            "math.exp2": NumOp.EXP2,
            "math.log": NumOp.LOG,
            "math.log2": NumOp.LOG2,
            "math.log1p": NumOp.LOG1P,
            "math.sqrt": NumOp.SQRT,
            "math.rsqrt": NumOp.RSQRT,
            "math.absf": NumOp.ABS,
            "math.erf": NumOp.ERF,
            "math.tanh": NumOp.TANH,
            "math.sin": NumOp.SIN,
            "math.cos": NumOp.COS,
            "math.fma": NumOp.FMA,
            "tt.precise_divf": NumOp.DIV,
            "tt.precise_sqrt": NumOp.SQRT,
        }
        mapped = op_table.get(op_prefix)
        if mapped is not None:
            refs = _RE_SSA_REF.findall(rhs)
            arg_ids = tuple(resolve(r, dt, lineno) for r in refs)
            nid = fresh_id(mapped.value)
            op_flags = NumFlags(
                ftz=flags.ftz,
                approx=flags.approx,
                satfinite=flags.satfinite,
                nnan=flags.nnan,
                ninf=flags.ninf,
                nsz=flags.nsz,
                arcp=flags.arcp,
                reassoc=flags.reassoc,
                fast=flags.fast,
                rounding=flags.rounding,
                denorms_disabled=flags.denorms_disabled,
                propagate_nan=(op_prefix in ("arith.maximumf", "arith.minimumf")),
                unsigned=(op_prefix in ("arith.maxui", "arith.minui", "arith.divui")),
            )
            add_node(NumNode(
                id=nid, op=mapped, dtype=dt, args=arg_ids,
                flags=op_flags, path_preds=cur_preds, source_line=lineno, raw_inst=stripped,
            ))
            ssa_map[dst] = nid
            i += 1
            continue

        # Fail-closed fallback: any unhandled op with an SSA destination (e.g. `arith.remf`, `tt.dot`,
        # `math.powf`) MUST bind every destination SSA to NumOp.UNKNOWN so downstream uses never become finite INPUTs!
        res_dts = _extract_result_types(rhs, len(dst_names)) if len(dst_names) > 1 else [dt]
        for idx_u, dst_u in enumerate(dst_names):
            dt_u = res_dts[idx_u] if idx_u < len(res_dts) else dt
            nid = fresh_id("unk")
            add_node(NumNode(
                id=nid, op=NumOp.UNKNOWN, dtype=dt_u,
                flags=flags, path_preds=cur_preds, source_line=lineno, raw_inst=stripped,
            ))
            ssa_map[dst_u] = nid
        brace_depth += stripped.count("{") - stripped.count("}")
        i += 1

    return NumFunction(
        name=name,
        backend=backend,
        target_arch=target_arch,
        nodes=tuple(nodes),
        inputs=tuple(dict.fromkeys(inputs)),
        outputs=tuple(dict.fromkeys(outputs)),
        source_file=source_file,
        ir_sha256=ir_sha256,
    )


def parse_triton_mlir(text: str, source_file: str = "<memory>") -> NumModule:
    """Parse real Triton `.ttir` or `.ttgir` MLIR text into `NumModule`."""
    ir_hash = sha256_text(text)
    backend = "ttgir" if "ttg." in text else "ttir"
    mt = _RE_TARGET_ATTR.search(text)
    target_arch = mt.group(1) if mt else ("cuda:90" if backend == "ttir" else "unknown")

    lines = list(enumerate(text.splitlines(), 1))
    funcs: List[NumFunction] = []
    i = 0
    n = len(lines)
    while i < n:
        lineno, line = lines[i]
        mf = _RE_TT_FUNC.search(line)
        if mf:
            fname = mf.group(1)
            header = line
            depth = line.count("{") - line.count("}")
            body: List[Tuple[int, str]] = []
            j = i + 1
            while j < n and depth > 0:
                lno, ln = lines[j]
                opens = ln.count("{")
                closes = ln.count("}")
                if depth + opens - closes == 0 and ln.strip() == "}":
                    j += 1
                    break
                body.append((lno, ln))
                depth += opens - closes
                j += 1
            funcs.append(
                _parse_single_ttir_function(
                    fname, header, body, backend, target_arch, source_file, ir_hash
                )
            )
            i = j
            continue
        i += 1

    return NumModule(
        backend=backend,
        target_arch=target_arch,
        source_file=source_file,
        ir_sha256=ir_hash,
        functions=tuple(funcs),
    )


def parse_triton_mlir_file(path: str) -> NumModule:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    return parse_triton_mlir(text, source_file=str(path))
