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
    if t in ("undef", "poison", "null", "zeroinitializer"):
        return (0.0, 0, True)
    if _RE_HEX_FP.match(t):
        bits = int(t, 16)
        fv = struct.unpack("<d", struct.pack("<Q", bits))[0]
        return (fv, bits, True)
    if _RE_FLOAT.match(t):
        return (float(t), None, True)
    if _RE_INT.match(t):
        iv = int(t)
        return (float(iv), iv, True)
    # Vector splat constant e.g. `<float 1.0, float 1.0>` or `splat (float 1.0)`
    ms = re.search(r"(?:float|double|half|bfloat|i\d+)\s+([+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|0x[0-9a-fA-F]+|-?\d+)", t)
    if ms and not t.startswith("%"):
        return _parse_llvm_const(ms.group(1), expected_dt)
    return (None, None, False)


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

    def fresh_id(prefix: str) -> str:
        nonlocal counter
        counter += 1
        return f"{prefix}_{counter}"

    def add_node(node: NumNode) -> str:
        nodes.append(node)
        return node.id

    # Register function parameters
    if params_str.strip():
        for idx, p in enumerate(params_str.split(",")):
            ps = p.strip()
            if not ps or ps == "...":
                continue
            # Parameter name is last `%...` token, or positional `%0`, `%1`, ...
            pm = re.search(r"(%[A-Za-z0-9_$.-]+)\s*$", ps)
            pname = pm.group(1) if pm else f"%{idx}"
            ptype = _llvm_type_to_numtype(ps.split()[0] if ps.split() else "float")
            # Handle `float noundef %x` or `double %x`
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
            r"^(?:float|double|half|bfloat|i\d+|ptr|<[^>]+>)\s+"
            r"(?:(?:noundef|zeroext|signext|nonnull|nocapture|readonly|writeonly|readnone|returned|inreg|noalias|immarg)\s+)*"
            r"(.+)$",
            t,
        )
        if m_typed:
            expected_dt = _llvm_type_to_numtype(t.split()[0])
            t = m_typed.group(1).strip()
        if t in ssa_map:
            return ssa_map[t]
        fv, iv, is_c = _parse_llvm_const(t, expected_dt)
        if is_c:
            cid = fresh_id("const")
            add_node(NumNode(
                id=cid, op=NumOp.CONST, dtype=expected_dt,
                const_val=fv, const_int=iv, block=cur_block,
                source_line=lineno, raw_inst=t,
            ))
            return cid
        nid = fresh_id("in")
        add_node(NumNode(
            id=nid, op=NumOp.INPUT, dtype=expected_dt,
            block="entry", source_line=lineno, raw_inst=f"implicit({t})",
        ))
        ssa_map[t] = nid
        inputs.append(nid)
        return nid

    for lineno, raw in body_lines:
        line = raw.split(";", 1)[0].strip()
        if not line:
            continue

        # Basic block label
        ml = _RE_LABEL.match(line)
        if ml:
            cur_block = ml.group(1)
            continue

        cur_preds = tuple(block_guards.get(cur_block, ()))

        # Conditional branch: `br i1 %cond, label %L_true, label %L_false`
        if line.startswith("br i1 "):
            mb = re.match(
                r"br\s+i1\s+(%[A-Za-z0-9_$.-]+)\s*,\s*label\s+%([A-Za-z0-9_$.-]+)\s*,\s*label\s+%([A-Za-z0-9_$.-]+)",
                line,
            )
            if mb:
                cond_id = resolve(mb.group(1), NumType.I1, lineno)
                t_lbl, f_lbl = mb.group(2), mb.group(3)
                block_guards.setdefault(t_lbl, []).append(PathGuard(pred_id=cond_id, expected_truth=True))
                block_guards.setdefault(f_lbl, []).append(PathGuard(pred_id=cond_id, expected_truth=False))
            continue

        # Return / store sinks
        if line.startswith("ret "):
            rest = line[4:].strip()
            if rest != "void":
                dt = _llvm_type_to_numtype(rest.split()[0])
                val_id = resolve(rest, dt, lineno)
                outputs.append(val_id)
            continue

        if line.startswith("store "):
            # `store float %val, ptr %p`
            rest = re.sub(r"^store\s+(?:volatile\s+|atomic\s+)?", "", line)
            first = rest.split(",", 1)[0].strip()
            dt = _llvm_type_to_numtype(first.split()[0])
            val_id = resolve(first, dt, lineno)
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
        dst, rhs = ma.group(1), ma.group(2).strip()
        # Strip trailing metadata `!dbg ...`, `!tbaa ...`, `, align ...`
        rhs_clean = re.sub(r",\s*![A-Za-z0-9_.]+.*$", "", rhs).strip()
        flags = _parse_llvm_flags(rhs_clean, denorms_disabled)

        # `load <type>, ptr %p`
        if rhs_clean.startswith("load "):
            rest = re.sub(r"^load\s+(?:volatile\s+|atomic\s+)?", "", rhs_clean)
            dt = _llvm_type_to_numtype(rest.split(",", 1)[0])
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
                r"([a-z]+)\s+([^\s]+)\s+([^,]+),\s*(.+)$",
                rhs_clean,
            )
            if mc:
                pred, tstr, a_tok, b_tok = mc.group(1), mc.group(2), mc.group(3), mc.group(4)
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

        # `select [flags] i1 %c, <ty> %a, <ty> %b`
        if rhs_clean.startswith("select "):
            ms = re.match(
                r"select\s+(?:(?:fast|nnan|ninf|nsz|arcp|contract|afn|reassoc)\s+)*"
                r"i1\s+([^,]+),\s*([^,]+),\s*(.+)$",
                rhs_clean,
            )
            if ms:
                c_tok, t_tok, f_tok = ms.group(1), ms.group(2), ms.group(3)
                dt = _llvm_type_to_numtype(t_tok.split()[0])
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
            mp = re.match(r"phi\s+(?:(?:fast|nnan|ninf|nsz|arcp|contract|afn|reassoc)\s+)*([^\s\[]+)\s+(.*)$", rhs_clean)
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
            mcall = re.search(r"@(?:\"([^\"]+)\"|([A-Za-z0-9_$.]+))\s*\(([^)]*)\)", rhs_clean)
            if mcall:
                callee = (mcall.group(1) or mcall.group(2)).lower()
                args_raw = mcall.group(3)
                # Return type is between `call [flags]` and `@callee`
                pre_at = rhs_clean.split("@", 1)[0]
                dt = _llvm_type_to_numtype(pre_at.split()[-1] if pre_at.split() else "float")
                arg_list = [a.strip() for a in args_raw.split(",") if a.strip()]
                arg_ids = tuple(resolve(a, dt, lineno) for a in arg_list)

                # Classify callee across LLVM, libm, AMDGCN, and Metal AIR!
                cop = NumOp.UNKNOWN
                if "erfc" in callee:
                    cop = NumOp.ERFC
                elif re.search(r"(?:^|\.)erf[fl]?$", callee) or callee in ("erf", "erff", "erfl"):
                    cop = NumOp.ERF
                elif "log1p" in callee:
                    cop = NumOp.LOG1P
                elif "exp2" in callee:
                    cop = NumOp.EXP2
                elif "exp" in callee:
                    cop = NumOp.EXP
                elif "log2" in callee:
                    cop = NumOp.LOG2
                elif "log" in callee:
                    cop = NumOp.LOG
                elif "rsqrt" in callee or "amdgcn.rsq" in callee:
                    cop = NumOp.RSQRT
                elif "sqrt" in callee:
                    cop = NumOp.SQRT
                elif "amdgcn.rcp" in callee or "air.fast_rcp" in callee:
                    cop = NumOp.RCP
                elif "fma" in callee or "fmuladd" in callee:
                    cop = NumOp.FMA
                elif "fabs" in callee or "abs" in callee:
                    cop = NumOp.ABS
                elif "tanh" in callee:
                    cop = NumOp.TANH
                elif "simd_max" in callee:
                    cop = NumOp.REDUCE_MAX
                elif "simd_sum" in callee:
                    cop = NumOp.REDUCE_SUM
                prop_nan = False
                is_unsig = False
                if "maxnum" in callee or "air.max" in callee or "fmax" in callee:
                    cop = NumOp.MAX
                elif "maximum" in callee:
                    cop = NumOp.MAX
                    prop_nan = True
                elif "umax" in callee:
                    cop = NumOp.MAX
                    is_unsig = True
                elif "minnum" in callee or "air.min" in callee or "fmin" in callee:
                    cop = NumOp.MIN
                elif "minimum" in callee:
                    cop = NumOp.MIN
                    prop_nan = True
                elif "umin" in callee:
                    cop = NumOp.MIN
                    is_unsig = True

                call_flags = NumFlags(
                    ftz=flags.ftz, approx=flags.approx, satfinite=flags.satfinite,
                    nnan=flags.nnan, ninf=flags.ninf, nsz=flags.nsz, arcp=flags.arcp,
                    reassoc=flags.reassoc, fast=flags.fast, rounding=flags.rounding,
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
            mf = re.match(r"fneg\s+(?:(?:fast|nnan|ninf|nsz|arcp|contract|afn|reassoc)\s+)*([^\s]+)\s+(.+)$", rhs_clean)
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
            r"(fpext|fptrunc|sitofp|uitofp|fptosi|fptoui|sext|zext|trunc|bitcast)\s+([^\s]+)\s+(.+?)\s+to\s+([^\s,]+)",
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
            r"([^\s]+)\s+([^,]+),\s*(.+)$",
            rhs_clean,
        )
        if mbin:
            bop_s, tstr, a_tok, b_tok = mbin.group(1), mbin.group(2), mbin.group(3), mbin.group(4)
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
    denorms_disabled = (
        "air.compile.denorms_disable" in text
        or '"denormal-fp-math"="preserve-sign' in text
        or '"denormal-fp-math-f32"="preserve-sign' in text
    )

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
            # Advance to opening brace '{'
            j = i
            while j < n and "{" not in lines[j][1]:
                j += 1
            if j >= n:
                break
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
                    fname, params, body, backend, target_arch, denorms_disabled, source_file, ir_hash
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
