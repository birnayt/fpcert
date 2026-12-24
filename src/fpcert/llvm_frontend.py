"""Unified LLVM IR (`.ll`) Frontend -> NumIR (v3.0).

One single parser covers three major ecosystems:
  1. CPU x86 AVX2/AVX-512 & ARM64 (`clang -S -emit-llvm`, PyTorch ATen, oneDNN, llama.cpp, ORT)
  2. AMD AMDGCN LLVM (`hipcc --emit-llvm`, `@llvm.amdgcn.*`)
  3. Apple Metal AIR (`xcrun metal -S -emit-llvm`, `@air.*`, `!air.compile.denorms_disable`,
     `fast_math`, MLX `steel_attention.metal`)

Preserves fast-math flags (`fast`, `nnan`, `ninf`, `nsz`, `arcp`, `reassoc`),
`fcmp`/`icmp` + `select` + `br i1` control-flow guards, and module-level FTZ/denorm flags.
"""
from __future__ import annotations

import math
import re
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple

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

_RE_DEFINE = re.compile(r"^\s*define\s+.*@(?:\"([^\"]+)\"|([A-Za-z0-9_$.]+))\s*\(([^)]*)\)")
_RE_TRIPLE = re.compile(r'^target\s+triple\s*=\s*"([^"]+)"')
_RE_LABEL = re.compile(r"^([A-Za-z0-9_$.-]+):\s*(?:;.*)?$")
_RE_ASSIGN = re.compile(r"^\s*(%[A-Za-z0-9_$.-]+)\s*=\s*(.+)$")
_RE_HEX_FP = re.compile(r"^0x[0-9a-fA-F]{16}$")
_RE_FLOAT = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?$")
_RE_INT = re.compile(r"^-?\d+$")


def _llvm_type_to_numtype(t: str) -> NumType:
    s = t.strip().lower()
    # Handle vector types like `<4 x float>` -> element type
    mv = re.search(r"<\s*\d+\s*x\s*([^>]+)>", s)
    if mv:
        s = mv.group(1).strip()
    if s == "double" or "double" in s:
        return NumType.F64
    if s == "float" or "float" in s:
        return NumType.F32
    if s == "half" or "half" in s:
        return NumType.F16
    if s == "bfloat" or "bfloat" in s:
        return NumType.BF16
    if s == "i64":
        return NumType.I64
    if s == "i32":
        return NumType.I32
    if s == "i16":
        return NumType.I16
    if s == "i8":
        return NumType.I8
    if s == "i1":
        return NumType.I1
    if "ptr" in s or "*" in s:
        return NumType.PTR
    return NumType.F32


def _parse_llvm_flags(rhs: str, denorms_disabled: bool) -> NumFlags:
    toks = set(rhs.split()[:8])
    return NumFlags(
        ftz=denorms_disabled,
        approx=("fast" in toks or "afn" in toks or "@air.fast_" in rhs),
        nnan=("nnan" in toks or "fast" in toks),
        ninf=("ninf" in toks or "fast" in toks),
        nsz=("nsz" in toks or "fast" in toks),
        arcp=("arcp" in toks or "fast" in toks),
        reassoc=("reassoc" in toks or "fast" in toks),
        fast=("fast" in toks),
        denorms_disabled=denorms_disabled,
    )


def _parse_llvm_const(tok: str, expected_dt: NumType) -> Tuple[Optional[float], Optional[int], bool]:
    t = tok.strip().rstrip(",")
    if t in ("true", "false"):
        iv = 1 if t == "true" else 0
        return (float(iv), iv, True)
    if t in ("null", "zeroinitializer"):
        return (0.0, 0, True)
    if t in ("undef", "poison"):
        return (None, None, False)
    if _RE_HEX_FP.match(t):
        bits = int(t, 16)
        fv = struct.unpack("<d", struct.pack("<Q", bits))[0]
        return (fv, bits, True)
    if _RE_FLOAT.match(t):
        return (float(t), None, True)
    if _RE_INT.match(t):
        iv = int(t)
        return (float(iv), iv, True)
    # Vector splat constant: `splat (float 1.0)` is uniform; `<ty v0, ty v1, ...>` is ONLY
    # foldable to a scalar constant when EVERY lane parses to the exact same value (fail-closed otherwise).
    if t.startswith("splat") and "(" in t and ")" in t:
        inner_s = t[t.find("(") + 1:t.rfind(")")].strip()
        parts_s = inner_s.split(None, 1)
        if len(parts_s) == 2 and not parts_s[1].startswith("%"):
            return _parse_llvm_const(parts_s[1], expected_dt)
        return (None, None, False)
    if t.startswith("<") and t.endswith(">"):
        elems = [e.strip() for e in t[1:-1].split(",") if e.strip()]
        if not elems:
            return (None, None, False)
        parsed_elems = []
        for elem in elems:
            ep = elem.split(None, 1)
            val_tok = ep[1].strip() if len(ep) == 2 else elem
            if val_tok.startswith("%"):
                return (None, None, False)
            fv_e, iv_e, ok_e = _parse_llvm_const(val_tok, expected_dt)
            if not ok_e:
                return (None, None, False)
            parsed_elems.append((fv_e, iv_e))
        first = parsed_elems[0]
        if all(pe == first for pe in parsed_elems[1:]):
            return (first[0], first[1], True)
        return (None, None, False)
    return (None, None, False)


def _split_top_level_commas(s: str) -> List[str]:
    """Split on commas at angle/paren/bracket depth 0 so `<float 1.0, float 1.0>` stays intact."""
    out: List[str] = []
    cur: List[str] = []
    da = dp = db = 0
    for ch in s:
        if ch == "<":
            da += 1
        elif ch == ">":
            da = max(0, da - 1)
        elif ch == "(":
            dp += 1
        elif ch == ")":
            dp = max(0, dp - 1)
        elif ch == "[":
            db += 1
        elif ch == "]":
            db = max(0, db - 1)
        if ch == "," and da == 0 and dp == 0 and db == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur).strip())
    return out


_RE_ATTR_GROUP = re.compile(r"^\s*attributes\s+#(\d+)\s*=\s*\{([^}]*)\}", re.MULTILINE)
_RE_FTZ_ATTR = re.compile(
    r'"denormal-fp-math(?:-f32)?"\s*=\s*"(?:preserve-sign|positive-zero)\b'
)


def _classify_llvm_callee(callee: str) -> Tuple[NumOp, bool, bool, Optional[str]]:
    """Boundary-aware LLVM/libm/AMDGCN/Metal AIR callee classifier.

    Returns `(op, propagate_nan, unsigned, rounding_override)`. Unrecognized math functions
    (e.g. `expm1f`, `exp10f`, `log10f`, `fmodf`, `powf`) strictly return `NumOp.UNKNOWN`.
    """
    c = callee.lower()
    if "simd_max" in c:
        return (NumOp.REDUCE_MAX, False, False, None)
    if "simd_sum" in c:
        return (NumOp.REDUCE_SUM, False, False, None)
    # Explicit denylist for functions whose names contain modeled substrings (expm1, exp10, log10, etc.)
    if re.search(r"(?:^|[._])(?:__nv_|fast_)?(?:expm1|exp10|frexp|ldexp|log10|logb|ilogb|atanh|asinh|acosh|sinh|cosh|asin|acos|atan2?|cbrt|hypot|pow|fmod|remainder|remquo)[fl]?(?:\.|$)", c):
        return (NumOp.UNKNOWN, False, False, None)
    if re.search(r"(?:^|[._])(?:__nv_|fast_)?floor[fl]?(?:\.|$)", c):
        return (NumOp.ROUND_INT, False, False, "rm")
    if re.search(r"(?:^|[._])(?:__nv_|fast_)?ceil[fl]?(?:\.|$)", c):
        return (NumOp.ROUND_INT, False, False, "rp")
    if re.search(r"(?:^|[._])(?:__nv_|fast_)?trunc[fl]?(?:\.|$)", c):
        return (NumOp.ROUND_INT, False, False, "rz")
    if re.search(r"(?:^|[._])(?:__nv_|fast_)?(?:rint|nearbyint|roundeven)[fl]?(?:\.|$)", c):
        return (NumOp.ROUND_INT, False, False, "rn")
    if re.search(r"(?:^|[._])(?:__nv_|fast_)?erfc[fl]?(?:\.|$)", c):
        return (NumOp.ERFC, False, False, None)
    if re.search(r"(?:^|[._])(?:__nv_|fast_)?erf[fl]?(?:\.|$)", c):
        return (NumOp.ERF, False, False, None)
    if re.search(r"(?:^|[._])(?:__nv_|fast_)?log1p[fl]?(?:\.|$)", c):
        return (NumOp.LOG1P, False, False, None)
    if re.search(r"(?:^|[._])(?:__nv_|fast_)?exp2[fl]?(?:\.|$)", c):
        return (NumOp.EXP2, False, False, None)
    if re.search(r"(?:^|[._])(?:__nv_|fast_)?exp[fl]?(?:\.|$)", c):
        return (NumOp.EXP, False, False, None)
    if re.search(r"(?:^|[._])(?:__nv_|fast_)?log2[fl]?(?:\.|$)", c):
        return (NumOp.LOG2, False, False, None)
    if re.search(r"(?:^|[._])(?:__nv_|fast_)?log[fl]?(?:\.|$)", c):
        return (NumOp.LOG, False, False, None)
    if "amdgcn.rsq" in c or re.search(r"(?:^|[._])(?:__nv_|fast_)?rsqrt[fl]?(?:\.|$)", c):
        return (NumOp.RSQRT, False, False, None)
    if re.search(r"(?:^|[._])(?:__nv_|fast_)?sqrt[fl]?(?:\.|$)", c):
        return (NumOp.SQRT, False, False, None)
    if "amdgcn.rcp" in c or "air.fast_rcp" in c or re.search(r"(?:^|[._])(?:__nv_|fast_)?rcp[fl]?(?:\.|$)", c):
        return (NumOp.RCP, False, False, None)
    if re.search(r"(?:^|[._])(?:__nv_)?fma[fl]?(?:\.|$)", c):
        return (NumOp.FMA, False, False, None)
    if re.search(r"(?:^|[._])(?:__nv_)?f?abs[fl]?(?:\.|$)", c):
        return (NumOp.ABS, False, False, None)
    if re.search(r"(?:^|[._])(?:__nv_|fast_)?tanh[fl]?(?:\.|$)", c):
        return (NumOp.TANH, False, False, None)
    if re.search(r"(?:^|[._])(?:__nv_|fast_)?sin[fl]?(?:\.|$)", c):
        return (NumOp.SIN, False, False, None)
    if re.search(r"(?:^|[._])(?:__nv_|fast_)?cos[fl]?(?:\.|$)", c):
        return (NumOp.COS, False, False, None)
    if re.search(r"(?:^|[._])(?:__nv_)?(?:maxnum|fmax)(?:\.|$)", c) or "air.max" in c:
        return (NumOp.MAX, False, False, None)
    if re.search(r"(?:^|[._])maximum(?:\.|$)", c):
        return (NumOp.MAX, True, False, None)
    if re.search(r"(?:^|[._])umax(?:\.|$)", c):
        return (NumOp.MAX, False, True, None)
    if re.search(r"(?:^|[._])(?:__nv_)?(?:minnum|fmin)(?:\.|$)", c) or "air.min" in c:
        return (NumOp.MIN, False, False, None)
    if re.search(r"(?:^|[._])minimum(?:\.|$)", c):
        return (NumOp.MIN, True, False, None)
    if re.search(r"(?:^|[._])umin(?:\.|$)", c):
        return (NumOp.MIN, False, True, None)
    return (NumOp.UNKNOWN, False, False, None)


def _detect_backend(text: str, triple: str) -> Tuple[str, str]:
    if "@air." in text or "air.compile" in text or "air64" in triple:
        return "metal_air", (triple or "air64-apple-macosx")
    if "@llvm.amdgcn." in text or "amdgcn" in triple:
        return "amdgcn", (triple or "amdgcn-amd-amdhsa")
    if "nvptx" in triple:
        return "llvm", triple
    return "llvm", (triple or "x86_64-unknown-linux-gnu")


def _parse_single_llvm_function(
    name: str,
    params_str: str,
    body_lines: List[Tuple[int, str]],
    backend: str,
    target_arch: str,
    denorms_disabled: bool,
    source_file: str,
    ir_sha256: str,
) -> NumFunction:
    nodes: List[NumNode] = []
    ssa_map: Dict[str, str] = {}
    inputs: List[str] = []
    outputs: List[str] = []
    cur_block = "entry"
    counter = 0

    # CFG branch guards: label -> PathGuard coming from `br i1 %cond, label %T, label %F`
    block_guards: Dict[str, List[PathGuard]] = {}

    # Pre-scan CFG incoming edge counts per label so PathGuards are ONLY attached to blocks
    # with a single conditional-branch predecessor (prevents contradictory `c AND !c` at merges).
    _RE_STRIP_META = re.compile(r",\s*![A-Za-z0-9_.]+.*$")
    _RE_LLVM_TY = r"(?:<\s*\d+\s*x\s*[^>]+>|[^\s,\[]+)"
    _RE_BR_COND = re.compile(
        r"br\s+i1\s+(%[A-Za-z0-9_$.-]+|true|false)\s*,\s*label\s+%([A-Za-z0-9_$.-]+)\s*,\s*label\s+%([A-Za-z0-9_$.-]+)"
    )
    _RE_BR_UNCOND = re.compile(r"br\s+label\s+%([A-Za-z0-9_$.-]+)")
    preds_count: Dict[str, int] = {}
    for _, raw0 in body_lines:
        ln0 = _RE_STRIP_META.sub("", raw0.split(";", 1)[0]).strip()
        if not ln0:
            continue
        if ln0.startswith("br i1 "):
            mb0 = _RE_BR_COND.match(ln0)
            if mb0:
                preds_count[mb0.group(2)] = preds_count.get(mb0.group(2), 0) + 1
                preds_count[mb0.group(3)] = preds_count.get(mb0.group(3), 0) + 1
        elif ln0.startswith("br label "):
            mu0 = _RE_BR_UNCOND.match(ln0)
            if mu0:
                preds_count[mu0.group(1)] = preds_count.get(mu0.group(1), 0) + 1
        elif ln0.startswith(("switch ", "indirectbr ", "invoke ")):
            for tgt_lbl in re.findall(r"label\s+%([A-Za-z0-9_$.-]+)", ln0):
                preds_count[tgt_lbl] = preds_count.get(tgt_lbl, 0) + 2

    # Internal memory tracking (`alloca` slots and pointers written by `store` inside this function):
    # - `alloca_ptrs`: stack pointers created by `alloca`
    # - `written_ptrs`: all pointer SSA names written by `store` in this function (or derived from `alloca`)
    # - `block_mem`: trivial same-block store-to-load forwarding map (cleared on every block boundary / call)
    alloca_ptrs: set[str] = set()
    written_ptrs: set[str] = set()
    block_mem: Dict[str, str] = {}

    def fresh_id(prefix: str) -> str:
        nonlocal counter
        counter += 1
        return f"{prefix}_{counter}"

    def add_node(node: NumNode) -> str:
        nodes.append(node)
        return node.id

    def _leading_type_and_rest(s: str) -> Tuple[NumType, str]:
        s = s.strip()
        mv = re.match(r"^(<\s*\d+\s*x\s*[^>]+>)\s*(.*)$", s)
        if mv:
            return _llvm_type_to_numtype(mv.group(1)), mv.group(2).strip()
        parts = s.split(None, 1)
        if not parts:
            return NumType.F32, ""
        return _llvm_type_to_numtype(parts[0]), (parts[1].strip() if len(parts) > 1 else "")

    # Register function parameters
    if params_str.strip():
        for idx, p in enumerate(params_str.split(",")):
            ps = p.strip()
            if not ps or ps == "...":
                continue
            # Parameter name is last `%...` token, or positional `%0`, `%1`, ...
            pm = re.search(r"(%[A-Za-z0-9_$.-]+)\s*$", ps)
            pname = pm.group(1) if pm else f"%{idx}"
            ptype, _ = _leading_type_and_rest(ps)
            # Handle `float noundef %x` or `double %x` or `<4 x float> %x`
            if not ps.startswith("<"):
                for cand in ps.split():
                    if cand in ("float", "double", "half", "bfloat", "i64", "i32", "i16", "i8", "i1", "ptr"):
                        ptype = _llvm_type_to_numtype(cand)
                        break
            nid = fresh_id("arg")
            add_node(NumNode(
                id=nid, op=NumOp.INPUT, dtype=ptype,
                block="entry", source_line=0, raw_inst=ps,
            ))
            ssa_map[pname] = nid
            inputs.append(nid)

    def resolve(tok: str, expected_dt: NumType, lineno: int) -> str:
        t = tok.strip().rstrip(",")
        # Strip leading type token + optional LLVM parameter attributes (e.g. `float noundef %mul`)
        m_typed = re.match(
            r"^(<\s*\d+\s*x\s*[^>]+>|float|double|half|bfloat|i\d+|ptr)\s+"
            r"(?:(?:noundef|zeroext|signext|nonnull|nocapture|readonly|writeonly|readnone|returned|inreg|noalias|immarg)\s+)*"
            r"(.+)$",
            t,
        )
        if m_typed:
            expected_dt = _llvm_type_to_numtype(m_typed.group(1))
            t = m_typed.group(2).strip()
        if t in ssa_map:
            return ssa_map[t]
        if t in ("undef", "poison"):
            uid = fresh_id("unk")
            add_node(NumNode(
                id=uid, op=NumOp.UNKNOWN, dtype=expected_dt,
                block=cur_block, source_line=lineno, raw_inst=f"llvm_{t}",
            ))
            return uid
        fv, iv, is_c = _parse_llvm_const(t, expected_dt)
        if is_c:
            cid = fresh_id("const")
            add_node(NumNode(
                id=cid, op=NumOp.CONST, dtype=expected_dt,
                const_val=fv, const_int=iv, block=cur_block,
                source_line=lineno, raw_inst=t,
            ))
            return cid
        # Fail-closed: unresolved SSA references NEVER become finite INPUTs!
        uid = fresh_id("unk")
        add_node(NumNode(
            id=uid, op=NumOp.UNKNOWN, dtype=expected_dt,
            block=cur_block, source_line=lineno, raw_inst=f"unresolved({t})",
        ))
        ssa_map[t] = uid
        return uid

    for lineno, raw in body_lines:
        # Strip comments and ALL trailing LLVM metadata (!dbg, !tbaa, !fpmath, !range, etc.) ONCE up-front!
        line = _RE_STRIP_META.sub("", raw.split(";", 1)[0]).strip()
        if not line:
            continue

        # Basic block label
        ml = _RE_LABEL.match(line)
        if ml:
            cur_block = ml.group(1)
            block_mem.clear()
            continue

        cur_preds = tuple(block_guards.get(cur_block, ()))

        # Conditional branch: `br i1 %cond, label %L_true, label %L_false`
        if line.startswith("br i1 "):
            mb = _RE_BR_COND.match(line)
            if mb:
                cond_id = resolve(mb.group(1), NumType.I1, lineno)
                t_lbl, f_lbl = mb.group(2), mb.group(3)
                if t_lbl != f_lbl:
                    if preds_count.get(t_lbl, 0) == 1:
                        block_guards[t_lbl] = [PathGuard(pred_id=cond_id, expected_truth=True)]
                    if preds_count.get(f_lbl, 0) == 1:
                        block_guards[f_lbl] = [PathGuard(pred_id=cond_id, expected_truth=False)]
            continue

        # Return / store sinks
        if line.startswith("ret "):
            rest = line[4:].strip()
            if rest != "void":
                dt, _ = _leading_type_and_rest(rest)
                val_id = resolve(rest, dt, lineno)
                outputs.append(val_id)
            continue

        if line.startswith("store "):
            # `store float %val, ptr %p[, align 4]`
            rest = re.sub(r"^store\s+(?:volatile\s+|atomic\s+)?", "", line)
            parts_st = rest.split(",", 1)
            first = parts_st[0].strip()
            dt, _ = _leading_type_and_rest(first)
            val_id = resolve(first, dt, lineno)
            ptr_ssa: Optional[str] = None
            if len(parts_st) > 1:
                mptr = re.search(r"(?:ptr|[^,]+\*)\s+(%[A-Za-z0-9_$.-]+)", parts_st[1])
                if mptr:
                    ptr_ssa = mptr.group(1)
            if ptr_ssa is not None:
                written_ptrs.add(ptr_ssa)
                block_mem[ptr_ssa] = val_id
            else:
                # Unknown pointer store may alias any local slot
                block_mem.clear()
            if ptr_ssa is None or ptr_ssa not in alloca_ptrs:
                nid = fresh_id("store")
                add_node(NumNode(
                    id=nid, op=NumOp.STORE, dtype=dt, args=(val_id,),
                    path_preds=cur_preds, block=cur_block, source_line=lineno, raw_inst=line,
                ))
                outputs.append(nid)
            continue

        ma = _RE_ASSIGN.match(line)
        if not ma:
            continue
        dst, rhs_clean = ma.group(1), ma.group(2).strip()
        flags = _parse_llvm_flags(rhs_clean, denorms_disabled)

        # `alloca <type> ...` -> internal stack slot
        if rhs_clean.startswith("alloca "):
            alloca_ptrs.add(dst)
            written_ptrs.add(dst)
            nid = fresh_id("alloca")
            add_node(NumNode(
                id=nid, op=NumOp.INPUT, dtype=NumType.PTR,
                path_preds=cur_preds, block=cur_block, source_line=lineno, raw_inst=line,
            ))
            ssa_map[dst] = nid
            continue

        # `getelementptr ...` -> propagate local/alloca taint to derived pointers
        if rhs_clean.startswith("getelementptr "):
            gep_refs = re.findall(r"%[A-Za-z0-9_$.-]+", rhs_clean)
            if any(r in alloca_ptrs or r in written_ptrs for r in gep_refs):
                written_ptrs.add(dst)
                if any(r in alloca_ptrs for r in gep_refs):
                    alloca_ptrs.add(dst)
            nid = fresh_id("gep")
            add_node(NumNode(
                id=nid, op=NumOp.UNKNOWN, dtype=NumType.PTR,
                path_preds=cur_preds, block=cur_block, source_line=lineno, raw_inst=line,
            ))
            ssa_map[dst] = nid
            continue

        # `load <type>, ptr %p[, align 4]`
        if rhs_clean.startswith("load "):
            rest = re.sub(r"^load\s+(?:volatile\s+|atomic\s+)?", "", rhs_clean)
            parts_ld = rest.split(",", 1)
            dt = _llvm_type_to_numtype(parts_ld[0])
            ptr_ssa = None
            if len(parts_ld) > 1:
                mptr = re.search(r"(?:ptr|[^,]+\*)\s+(%[A-Za-z0-9_$.-]+)", parts_ld[1])
                if mptr:
                    ptr_ssa = mptr.group(1)
            if ptr_ssa is not None and ptr_ssa in block_mem:
                # Exact intra-block store-to-load forwarding (e.g. `clang -O0` stack slots)
                ssa_map[dst] = block_mem[ptr_ssa]
                continue
            if ptr_ssa is not None and (ptr_ssa in alloca_ptrs or ptr_ssa in written_ptrs):
                # Cross-block / aliased load from internally written memory: fail closed (UNKNOWN)!
                nid = fresh_id("unk_mem")
                add_node(NumNode(
                    id=nid, op=NumOp.UNKNOWN, dtype=dt, flags=flags,
                    path_preds=cur_preds, block=cur_block, source_line=lineno, raw_inst=line,
                ))
                ssa_map[dst] = nid
                continue
            nid = fresh_id("load")
            add_node(NumNode(
                id=nid, op=NumOp.LOAD, dtype=dt, flags=flags,
                path_preds=cur_preds, block=cur_block, source_line=lineno, raw_inst=line,
            ))
            ssa_map[dst] = nid
            inputs.append(nid)
            continue

        # `fcmp [flags] <pred> <type> <a>, <b>` or `icmp <pred> <type> <a>, <b>`
        if rhs_clean.startswith("fcmp ") or rhs_clean.startswith("icmp "):
            is_fp = rhs_clean.startswith("fcmp ")
            mc = re.match(
                r"(?:f|i)cmp\s+(?:(?:fast|nnan|ninf|nsz|arcp|contract|afn|reassoc)\s+)*"
                rf"([a-z]+)\s+({_RE_LLVM_TY})\s+(.+)$",
                rhs_clean,
            )
            if mc:
                pred, tstr, op_rest = mc.group(1), mc.group(2), mc.group(3)
                cmp_ops = _split_top_level_commas(op_rest)
                if len(cmp_ops) < 2:
                    cmp_ops = []
                if cmp_ops:
                    a_tok, b_tok = cmp_ops[0], cmp_ops[1]
                    dt = _llvm_type_to_numtype(tstr)
                    cmp_map = {
                        "oeq": NumOp.CMP_EQ, "ueq": NumOp.CMP_EQ, "eq": NumOp.CMP_EQ,
                        "one": NumOp.CMP_NE, "une": NumOp.CMP_NE, "ne": NumOp.CMP_NE,
                        "olt": NumOp.CMP_LT, "ult": NumOp.CMP_LT, "slt": NumOp.CMP_LT,
                        "ole": NumOp.CMP_LE, "ule": NumOp.CMP_LE, "sle": NumOp.CMP_LE,
                        "ogt": NumOp.CMP_GT, "ugt": NumOp.CMP_GT, "sgt": NumOp.CMP_GT,
                        "oge": NumOp.CMP_GE, "uge": NumOp.CMP_GE, "sge": NumOp.CMP_GE,
                        "uno": NumOp.CMP_UNO, "ord": NumOp.CMP_ORD,
                    }
                    if pred in ("true", "false"):
                        nid = fresh_id("const")
                        add_node(NumNode(
                            id=nid, op=NumOp.CONST, dtype=NumType.I1,
                            const_int=(1 if pred == "true" else 0),
                            flags=flags, path_preds=cur_preds, block=cur_block,
                            source_line=lineno, raw_inst=line,
                        ))
                        ssa_map[dst] = nid
                        continue
                    cop = cmp_map.get(pred, NumOp.UNKNOWN)
                    a_id = resolve(a_tok, dt, lineno)
                    b_id = resolve(b_tok, dt, lineno)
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
                        unsigned=(not is_fp and pred in ("ugt", "uge", "ult", "ule")),
                        unordered=(is_fp and pred in ("ueq", "une", "ult", "ule", "ugt", "uge", "uno")),
                    )
                    nid = fresh_id("cmp")
                    add_node(NumNode(
                        id=nid, op=cop, dtype=NumType.I1, args=(a_id, b_id),
                        flags=cmp_flags, path_preds=cur_preds, block=cur_block,
                        source_line=lineno, raw_inst=line, meta=(("cmp_pred", pred),),
                    ))
                    ssa_map[dst] = nid
                    continue

        # `select [flags] i1|<N x i1> %c, <ty> %a, <ty> %b`
        if rhs_clean.startswith("select "):
            ms = re.match(
                r"select\s+(?:(?:fast|nnan|ninf|nsz|arcp|contract|afn|reassoc)\s+)*"
                r"(?:i1|<\s*\d+\s*x\s*i1\s*>)\s+(.+)$",
                rhs_clean,
            )
            if ms:
                sel_ops = _split_top_level_commas(ms.group(1))
                if len(sel_ops) >= 3:
                    c_tok, t_tok, f_tok = sel_ops[0], sel_ops[1], sel_ops[2]
                    dt, _ = _leading_type_and_rest(t_tok)
                    c_id = resolve(c_tok, NumType.I1, lineno)
                    t_id = resolve(t_tok, dt, lineno)
                    f_id = resolve(f_tok, dt, lineno)
                    nid = fresh_id("select")
                    add_node(NumNode(
                        id=nid, op=NumOp.SELECT, dtype=dt, args=(c_id, t_id, f_id),
                        flags=flags, path_preds=cur_preds, block=cur_block,
                        source_line=lineno, raw_inst=line,
                    ))
                    ssa_map[dst] = nid
                    continue

        # `phi <type> [ %v1, %bb1 ], [ %v2, %bb2 ]`
        if rhs_clean.startswith("phi "):
            mp = re.match(rf"phi\s+(?:(?:fast|nnan|ninf|nsz|arcp|contract|afn|reassoc)\s+)*({_RE_LLVM_TY})\s+(.*)$", rhs_clean)
            if mp:
                dt = _llvm_type_to_numtype(mp.group(1))
                pairs = re.findall(r"\[\s*([^,]+)\s*,\s*%([A-Za-z0-9_$.-]+)\s*\]", mp.group(2))
                arg_ids = tuple(resolve(v.strip(), dt, lineno) for v, _ in pairs)
                if arg_ids:
                    nid = fresh_id("phi")
                    add_node(NumNode(
                        id=nid, op=NumOp.PHI, dtype=dt, args=arg_ids,
                        flags=flags, path_preds=cur_preds, block=cur_block,
                        source_line=lineno, raw_inst=line,
                    ))
                    ssa_map[dst] = nid
                    continue

        # `call` / `tail call` (intrinsics, libm, AMDGCN, Apple Metal `@air.*`)
        if rhs_clean.startswith(("call ", "tail call ", "musttail call ")):
            block_mem.clear()
            mcall = re.search(r"@(?:\"([^\"]+)\"|([A-Za-z0-9_$.]+))\s*\(([^)]*)\)", rhs_clean)
            if mcall:
                callee = (mcall.group(1) or mcall.group(2)).lower()
                args_raw = mcall.group(3)
                # Return type is between `call [flags]` and `@callee`
                pre_at = rhs_clean.split("@", 1)[0].strip()
                mv_ret = re.search(r"(<\s*\d+\s*x\s*[^>]+>)\s*$", pre_at)
                dt = _llvm_type_to_numtype(mv_ret.group(1) if mv_ret else (pre_at.split()[-1] if pre_at.split() else "float"))
                arg_list = [a.strip() for a in args_raw.split(",") if a.strip()]
                arg_ids = tuple(resolve(a, dt, lineno) for a in arg_list)

                # Per LLVM LangRef, `@llvm.fmuladd(a, b, c)` may lower to EITHER fused `fma(a, b, c)`
                # OR separate `fmul(a, b) + c` (unlike `@llvm.fma`, which guarantees fusion).
                # Model this faithfully as a nondeterministic PHI over both legal lowerings!
                if re.search(r"(?:^|[._])fmuladd(?:\.|$)", callee) and len(arg_ids) >= 3:
                    fma_id = fresh_id("fmuladd_fused")
                    add_node(NumNode(
                        id=fma_id, op=NumOp.FMA, dtype=dt, args=arg_ids[:3],
                        flags=flags, path_preds=cur_preds, block=cur_block,
                        source_line=lineno, raw_inst=line, meta=(("callee", callee), ("lowering", "fused")),
                    ))
                    mul_id = fresh_id("fmuladd_mul")
                    add_node(NumNode(
                        id=mul_id, op=NumOp.MUL, dtype=dt, args=arg_ids[:2],
                        flags=flags, path_preds=cur_preds, block=cur_block,
                        source_line=lineno, raw_inst=line, meta=(("callee", callee), ("lowering", "unfused_mul")),
                    ))
                    add_id = fresh_id("fmuladd_add")
                    add_node(NumNode(
                        id=add_id, op=NumOp.ADD, dtype=dt, args=(mul_id, arg_ids[2]),
                        flags=flags, path_preds=cur_preds, block=cur_block,
                        source_line=lineno, raw_inst=line, meta=(("callee", callee), ("lowering", "unfused_add")),
                    ))
                    phi_id = fresh_id("fmuladd")
                    add_node(NumNode(
                        id=phi_id, op=NumOp.PHI, dtype=dt, args=(fma_id, add_id),
                        flags=flags, path_preds=cur_preds, block=cur_block,
                        source_line=lineno, raw_inst=line, meta=(("callee", callee),),
                    ))
                    ssa_map[dst] = phi_id
                    continue

                # Classify callee across LLVM, libm, AMDGCN, and Metal AIR using strict boundary matching.
                cop, prop_nan, is_unsig, rnd_ovr = _classify_llvm_callee(callee)

                call_flags = NumFlags(
                    ftz=flags.ftz, approx=flags.approx, satfinite=flags.satfinite,
                    nnan=flags.nnan, ninf=flags.ninf, nsz=flags.nsz, arcp=flags.arcp,
                    reassoc=flags.reassoc, fast=flags.fast, rounding=(rnd_ovr or flags.rounding),
                    denorms_disabled=flags.denorms_disabled,
                    propagate_nan=prop_nan, unsigned=is_unsig,
                )
                nid = fresh_id(cop.value if cop != NumOp.UNKNOWN else "call")
                meta_items: List[Tuple[str, Any]] = [("callee", callee)]
                if "air.simd_sum" in callee or "air.simd_max" in callee:
                    meta_items.append(("lane_width", 32))
                add_node(NumNode(
                    id=nid, op=cop, dtype=dt, args=arg_ids,
                    flags=call_flags, path_preds=cur_preds, block=cur_block,
                    source_line=lineno, raw_inst=line, meta=tuple(meta_items),
                ))
                ssa_map[dst] = nid
                continue

        # Unary `fneg`
        if rhs_clean.startswith("fneg "):
            mf = re.match(rf"fneg\s+(?:(?:fast|nnan|ninf|nsz|arcp|contract|afn|reassoc)\s+)*({_RE_LLVM_TY})\s+(.+)$", rhs_clean)
            if mf:
                dt = _llvm_type_to_numtype(mf.group(1))
                a_id = resolve(mf.group(2), dt, lineno)
                nid = fresh_id("neg")
                add_node(NumNode(
                    id=nid, op=NumOp.NEG, dtype=dt, args=(a_id,),
                    flags=flags, path_preds=cur_preds, block=cur_block,
                    source_line=lineno, raw_inst=line,
                ))
                ssa_map[dst] = nid
                continue

        # Casts: `fpext`, `fptrunc`, `sitofp`, `uitofp`, `fptosi`, `fptoui`, `sext`, `zext`, `trunc`, `bitcast`
        mcast = re.match(
            rf"(fpext|fptrunc|sitofp|uitofp|fptosi|fptoui|sext|zext|trunc|bitcast)\s+({_RE_LLVM_TY})\s+(.+?)\s+to\s+({_RE_LLVM_TY})",
            rhs_clean,
        )
        if mcast:
            cop_s, src_t, src_v, dst_t = mcast.group(1), mcast.group(2), mcast.group(3), mcast.group(4)
            sdt = _llvm_type_to_numtype(src_t)
            ddt = _llvm_type_to_numtype(dst_t)
            s_id = resolve(src_v, sdt, lineno)
            cast_flags = flags
            if cop_s in ("fptosi", "fptoui", "zext", "uitofp"):
                cast_flags = NumFlags(
                    ftz=flags.ftz,
                    approx=flags.approx,
                    satfinite=flags.satfinite,
                    nnan=flags.nnan,
                    ninf=flags.ninf,
                    nsz=flags.nsz,
                    arcp=flags.arcp,
                    reassoc=flags.reassoc,
                    fast=flags.fast,
                    rounding="rz" if cop_s in ("fptosi", "fptoui") else flags.rounding,
                    denorms_disabled=flags.denorms_disabled,
                    propagate_nan=flags.propagate_nan,
                    unsigned=(cop_s in ("fptoui", "zext", "uitofp")),
                    unordered=flags.unordered,
                )
            nid = fresh_id("cast")
            add_node(NumNode(
                id=nid, op=NumOp.BITCAST if cop_s == "bitcast" else NumOp.CAST,
                dtype=ddt, args=(s_id,), flags=cast_flags, path_preds=cur_preds,
                block=cur_block, source_line=lineno, raw_inst=line, target_dtype=ddt,
            ))
            ssa_map[dst] = nid
            continue

        # Binary arithmetic / bitwise / shifts
        mbin = re.match(
            r"(fadd|fsub|fmul|fdiv|add|sub|mul|sdiv|udiv|shl|lshr|ashr|and|or|xor)\s+"
            r"(?:(?:fast|nnan|ninf|nsz|arcp|contract|afn|reassoc|nsw|nuw|exact)\s+)*"
            rf"({_RE_LLVM_TY})\s+(.+)$",
            rhs_clean,
        )
        if mbin:
            bop_s, tstr, bin_rest = mbin.group(1), mbin.group(2), mbin.group(3)
            bin_ops = _split_top_level_commas(bin_rest)
            if len(bin_ops) >= 2:
                a_tok, b_tok = bin_ops[0], bin_ops[1]
                dt = _llvm_type_to_numtype(tstr)
                bin_map = {
                    "fadd": NumOp.ADD, "fsub": NumOp.SUB, "fmul": NumOp.MUL, "fdiv": NumOp.DIV,
                    "add": NumOp.IADD, "sub": NumOp.ISUB, "mul": NumOp.IMUL,
                    "sdiv": NumOp.IDIV, "udiv": NumOp.IDIV,
                    "shl": NumOp.SHL, "lshr": NumOp.LSHR, "ashr": NumOp.ASHR,
                    "and": NumOp.AND, "or": NumOp.OR, "xor": NumOp.XOR,
                }
                op_enum = bin_map[bop_s]
                a_id = resolve(a_tok, dt, lineno)
                b_id = resolve(b_tok, dt, lineno)
                nid = fresh_id(op_enum.value)
                bin_flags = NumFlags(
                    ftz=flags.ftz, approx=flags.approx, satfinite=flags.satfinite,
                    nnan=flags.nnan, ninf=flags.ninf, nsz=flags.nsz, arcp=flags.arcp,
                    reassoc=flags.reassoc, fast=flags.fast, rounding=flags.rounding,
                    denorms_disabled=flags.denorms_disabled,
                    unsigned=(bop_s == "udiv"),
                )
                add_node(NumNode(
                    id=nid, op=op_enum, dtype=dt, args=(a_id, b_id),
                    flags=bin_flags, path_preds=cur_preds, block=cur_block,
                    source_line=lineno, raw_inst=line,
                ))
                ssa_map[dst] = nid
                continue

        # Fail-closed fallback: any unhandled assignment (e.g. `frem`, `extractelement`, `shufflevector`)
        # MUST bind `dst` to NumOp.UNKNOWN so downstream uses never become finite INPUTs!
        toks_unk = rhs_clean.split()
        unk_dt = NumType.F32
        mv_unk = re.search(r"<\s*\d+\s*x\s*[^>]+>", rhs_clean)
        if mv_unk:
            unk_dt = _llvm_type_to_numtype(mv_unk.group(0))
        elif len(toks_unk) >= 2:
            for cand_t in toks_unk[1:5]:
                if cand_t in ("float", "double", "half", "bfloat", "i64", "i32", "i16", "i8", "i1", "ptr"):
                    unk_dt = _llvm_type_to_numtype(cand_t)
                    break
        nid = fresh_id("unk")
        add_node(NumNode(
            id=nid, op=NumOp.UNKNOWN, dtype=unk_dt, flags=flags,
            path_preds=cur_preds, block=cur_block, source_line=lineno, raw_inst=line,
        ))
        ssa_map[dst] = nid

    return NumFunction(
        name=name,
        backend=backend,
        target_arch=target_arch,
        nodes=tuple(nodes),
        inputs=tuple(dict.fromkeys(inputs)),
        outputs=tuple(dict.fromkeys(outputs)),
        source_file=source_file,
        ir_sha256=ir_sha256,
        denorms_disabled=denorms_disabled,
    )


def parse_llvm_ir(text: str, source_file: str = "<memory>") -> NumModule:
    """Parse LLVM IR `.ll` (CPU, AMDGCN, or Apple Metal AIR `@air.*`) into `NumModule`."""
    ir_hash = sha256_text(text)
    triple = ""
    mt = _RE_TRIPLE.search(text)
    if mt:
        triple = mt.group(1)
    backend, target_arch = _detect_backend(text, triple)
    # Metal AIR compile option is genuinely module-scoped; LLVM `denormal-fp-math*` attributes
    # are strictly per-function via attribute groups (`attributes #N = { ... }`)!
    module_air_denorms_disabled = "air.compile.denorms_disable" in text
    attr_groups: Dict[str, str] = {
        m.group(1): m.group(2) for m in _RE_ATTR_GROUP.finditer(text)
    }

    lines = list(enumerate(text.splitlines(), 1))
    funcs: List[NumFunction] = []
    i = 0
    n = len(lines)
    while i < n:
        lineno, line = lines[i]
        md = _RE_DEFINE.match(line)
        if md:
            fname = md.group(1) or md.group(2)
            params = md.group(3)
            # Advance to opening brace '{' and collect the full function header for per-function attrs
            j = i
            header_parts: List[str] = []
            while j < n and "{" not in lines[j][1]:
                header_parts.append(lines[j][1])
                j += 1
            if j >= n:
                break
            header_parts.append(lines[j][1].split("{", 1)[0])
            header_text = " ".join(header_parts)
            # Resolve `#N` attribute groups referenced on this function definition ONLY
            header_no_meta = re.sub(r"![A-Za-z0-9_.]+.*$", "", header_text)
            fn_attr_ids = re.findall(r"#(\d+)\b", header_no_meta)
            fn_denorms_disabled = (
                module_air_denorms_disabled
                or bool(_RE_FTZ_ATTR.search(header_no_meta))
                or any(bool(_RE_FTZ_ATTR.search(attr_groups.get(aid, ""))) for aid in fn_attr_ids)
            )
            body: List[Tuple[int, str]] = []
            depth = lines[j][1].count("{") - lines[j][1].count("}")
            k = j + 1
            while k < n and depth > 0:
                lno, ln = lines[k]
                opens = ln.count("{")
                closes = ln.count("}")
                if depth + opens - closes == 0 and ln.strip() == "}":
                    k += 1
                    break
                body.append((lno, ln))
                depth += opens - closes
                k += 1
            funcs.append(
                _parse_single_llvm_function(
                    fname, params, body, backend, target_arch, fn_denorms_disabled, source_file, ir_hash
                )
            )
            i = k
            continue
        i += 1

    return NumModule(
        backend=backend,
        target_arch=target_arch,
        source_file=source_file,
        ir_sha256=ir_hash,
        functions=tuple(funcs),
    )


def parse_llvm_ir_file(path: str) -> NumModule:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    return parse_llvm_ir(text, source_file=str(path))
