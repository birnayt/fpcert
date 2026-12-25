"""Real NVIDIA PTX Frontend -> NumIR (v3.0).

Parses real PTX assembly produced by `nvcc --ptx`, `triton.compile`, or
`cuobjdump --dump-ptx` (including SM80/SM89/SM90 Hopper/SM100/SM120 Blackwell
instructions such as `rcp.approx.ftz.f32`, `cvt.rn.satfinite.e2m1x2.f32`,
`cvt.rn.satfinite.e4m3x2.f32`, `cvt.rp.satfinite.ue8m0x2.f32`, `setp`, `selp`,
predicated branches `@%p bra`, `shfl.sync`, and PTX hex float literals `0f...`).
"""
from __future__ import annotations

import math
import re
import struct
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

# Regex patterns for PTX parsing
_RE_TARGET = re.compile(r"^\s*\.target\s+([a-zA-Z0-9_, ]+)")
_RE_ENTRY = re.compile(
    r"^\s*(?:\.visible\s+|\.weak\s+|\.extern\s+)*\.(entry|func)\s+"
    r"(?:\([^)]*\)\s*)?([A-Za-z0-9_$.]+)"
)
_RE_LABEL = re.compile(r"^\s*([A-Za-z0-9_$.]+):\s*$")
_RE_PRED_PREFIX = re.compile(r"^@(!?)(%[A-Za-z0-9_$.]+)\s+(.*)$")
_RE_HEX_F32 = re.compile(r"^0[fF]([0-9a-fA-F]{8})$")
_RE_HEX_F64 = re.compile(r"^0[dD]([0-9a-fA-F]{16})$")
_RE_INT_LIT = re.compile(r"^-?(?:0x[0-9a-fA-F]+|\d+)[uU]?$")
_RE_FLOAT_LIT = re.compile(r"^-?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?$")
_RE_REG_DECL = re.compile(r"^\s*\.reg\s+\.([a-z0-9]+)\s+%([A-Za-z0-9_$]+)<(\d+)>")
_RE_REG_NAME = re.compile(r"^%[A-Za-z0-9_$.]+$")
_PTX_SPECIAL_REG_RE = re.compile(
    r"^%(?:tid|ntid|ctaid|nctaid|laneid|warpid|nwarpid|smid|nsmid|gridid|warpsize|"
    r"lanemask_(?:eq|le|lt|ge|gt)|clock|clock_hi|clock64|"
    r"globaltimer|globaltimer_lo|globaltimer_hi|"
    r"pm\d+(?:_64)?|envreg\d+|dynamic_smem_size|total_smem_size|aggr_smem_size|"
    r"clusterid|nclusterid|cluster_ctaid|cluster_nctaid|cluster_ctarank|cluster_nctarank|"
    r"is_explicit_cluster|current_graph_exec|reserved_smem_offset_\w+)(?:\.[xyzw])?$"
)

# CUDA / PTX architectural bounds for hardware special registers (unsigned integer domains).
_PTX_SPECIAL_REG_RANGES: Dict[str, Tuple[int, int]] = {
    "%ntid.x": (1, 1024),
    "%ntid.y": (1, 1024),
    "%ntid.z": (1, 64),
    "%tid.x": (0, 1023),
    "%tid.y": (0, 1023),
    "%tid.z": (0, 63),
    "%nctaid.x": (1, 2147483647),
    "%nctaid.y": (1, 65535),
    "%nctaid.z": (1, 65535),
    "%ctaid.x": (0, 2147483646),
    "%ctaid.y": (0, 65534),
    "%ctaid.z": (0, 65534),
    "%laneid": (0, 31),
    "%warpsize": (32, 32),
    "%nwarpid": (1, 32),
    "%warpid": (0, 31),
    "%nsmid": (1, 2147483647),
    "%smid": (0, 2147483646),
    "%cluster_nctarank": (1, 16),
    "%cluster_ctarank": (0, 15),
}


def _strip_comments(text: str) -> List[Tuple[int, str]]:
    """Strip C/C++ style comments while preserving 1-based line numbers."""
    out: List[Tuple[int, str]] = []
    in_block = False
    for lineno, raw in enumerate(text.splitlines(), 1):
        s = raw
        if in_block:
            end = s.find("*/")
            if end == -1:
                continue
            s = s[end + 2:]
            in_block = False
        while "/*" in s:
            start = s.find("/*")
            end = s.find("*/", start + 2)
            if end == -1:
                s = s[:start]
                in_block = True
                break
            s = s[:start] + " " + s[end + 2:]
        sl = s.find("//")
        if sl != -1:
            s = s[:sl]
        s = s.strip()
        if s:
            out.append((lineno, s))
    return out


def _ptx_type_to_numtype(mods: Sequence[str], default: NumType = NumType.F32) -> NumType:
    for m in reversed(mods):
        ml = m.lower()
        if ml == "f64":
            return NumType.F64
        if ml == "f32":
            return NumType.F32
        if ml in ("f16", "f16x2"):
            return NumType.F16
        if ml in ("bf16", "bf16x2"):
            return NumType.BF16
        if ml in ("e2m1", "e2m1x2"):
            return NumType.FP4_E2M1
        if ml in ("e4m3", "e4m3x2"):
            return NumType.FP8_E4M3FN
        if ml in ("e5m2", "e5m2x2"):
            return NumType.FP8_E5M2
        if ml in ("ue8m0", "ue8m0x2", "e8m0"):
            return NumType.E8M0
        if ml in ("s64", "u64", "b64"):
            return NumType.I64
        if ml in ("s32", "u32", "b32"):
            return NumType.I32
        if ml in ("s16", "u16", "b16"):
            return NumType.I16
        if ml in ("s8", "u8", "b8"):
            return NumType.I8
        if ml == "pred":
            return NumType.I1
    return default


def _parse_ptx_literal(tok: str) -> Tuple[Optional[float], Optional[int], Optional[NumType]]:
    t = tok.strip()
    m32 = _RE_HEX_F32.match(t)
    if m32:
        bits = int(m32.group(1), 16)
        val = struct.unpack("<f", struct.pack("<I", bits))[0]
        return (val, bits, NumType.F32)
    m64 = _RE_HEX_F64.match(t)
    if m64:
        bits = int(m64.group(1), 16)
        val = struct.unpack("<d", struct.pack("<Q", bits))[0]
        return (val, bits, NumType.F64)
    if _RE_INT_LIT.match(t):
        s = t.rstrip("uU")
        iv = int(s, 16) if s.startswith(("0x", "-0x")) else int(s, 10)
        return (float(iv), iv, NumType.I32)
    if _RE_FLOAT_LIT.match(t):
        fv = float(t)
        return (fv, None, NumType.F32)
    return (None, None, None)


def _split_operands(ops_str: str) -> List[str]:
    """Split comma-separated PTX operands while keeping `{a, b}` and `[addr]` intact."""
    parts: List[str] = []
    cur: List[str] = []
    depth_b = 0
    depth_sq = 0
    for ch in ops_str:
        if ch == "{":
            depth_b += 1
        elif ch == "}":
            depth_b = max(0, depth_b - 1)
        elif ch == "[":
            depth_sq += 1
        elif ch == "]":
            depth_sq = max(0, depth_sq - 1)
        if ch == "," and depth_b == 0 and depth_sq == 0:
            s = "".join(cur).strip()
            if s:
                parts.append(s)
            cur = []
        else:
            cur.append(ch)
    s = "".join(cur).strip()
    if s:
        parts.append(s)
    return parts


def _parse_flags(mods: Sequence[str], target_arch: str) -> NumFlags:
    ml = {m.lower() for m in mods}
    rounding = "rn"
    for r in ("rn", "rz", "rm", "rp", "rni", "rzi", "rmi", "rpi"):
        if r in ml:
            rounding = r[:2]
            break
    return NumFlags(
        ftz=("ftz" in ml),
        approx=("approx" in ml),
        satfinite=("satfinite" in ml or "sat" in ml),
        rounding=rounding,
        propagate_nan=("nan" in ml),
        unsigned=any(m in ml for m in ("u8", "u16", "u32", "u64")),
    )


def _parse_entry_param_list(header_text: str, fname: str) -> Tuple[Tuple[str, str], ...]:
    """Extract declared `.entry` parameter `(name, normalized_decl_type)` list in positional order."""
    idx = header_text.find(fname)
    if idx < 0:
        return ()
    rest = header_text[idx + len(fname):]
    p_start = rest.find("(")
    if p_start < 0:
        return ()
    depth = 0
    p_end = -1
    for pos in range(p_start, len(rest)):
        ch = rest[pos]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                p_end = pos
                break
    if p_end < 0:
        return ()
    inner = rest[p_start + 1:p_end].strip()
    if not inner:
        return ()
    params: List[Tuple[str, str]] = []
    for raw_p in inner.split(","):
        seg = raw_p.strip()
        if not seg:
            continue
        m = re.match(
            r"^\.param\b(.*?)\b([A-Za-z_$.][A-Za-z0-9_$.]*)(?:\s*\[\s*(\d+)\s*\])?\s*$",
            seg,
        )
        if not m:
            # Unparseable parameter declaration -> fail closed on the whole signature!
            return ()
        mods_str = " ".join(m.group(1).split())
        pname = m.group(2)
        arr_sz = f"[{m.group(3)}]" if m.group(3) else ""
        ptype = f"{mods_str}{arr_sz}".strip() or ".b64"
        params.append((pname, ptype))
    return tuple(params)


_RE_LEADING_LABEL = re.compile(r"^([A-Za-z_$.][A-Za-z0-9_$.]*)\s*:(?!:)\s*(.*)$")


def _split_ptx_statements(body_lines: List[Tuple[int, str]]) -> List[Tuple[int, str]]:
    """Split multi-statement lines on `;`, isolate scope `{`/`}` delimiters, and peel same-line `LABEL: inst` prefixes."""
    out: List[Tuple[int, str]] = []
    for lineno, raw_line in body_lines:
        for chunk in raw_line.split(";"):
            seg = chunk.strip()
            if not seg:
                continue
            # Blocker C(a) + C'-1: Peel leading `{`/`}` scope delimiters and `LABEL:` prefixes alternately
            # in a single fixpoint loop; skip label peeling ONLY when the label immediately precedes `.callprototype`!
            while seg:
                if seg.startswith(("{", "}")):
                    out.append((lineno, seg[0]))
                    seg = seg[1:].strip()
                    continue
                ml = _RE_LEADING_LABEL.match(seg)
                if ml and not ml.group(2).lstrip().startswith(".callprototype"):
                    out.append((lineno, f"{ml.group(1)}:"))
                    seg = ml.group(2).strip()
                    continue
                break
            # Blocker C'-2: Compute trailing `}` balance AFTER leading `{`/`}` peeling on the residual
            # statement alone, so `{ mov.b64 {%r8, %r9}, %rd1 }` peels its closing `}` while
            # `st.global.v2.b32 [%rd1], {%r1, %r2}` keeps its balanced register tuple intact!
            trailing_closes = 0
            while seg.endswith("}") and seg.count("}") > seg.count("{"):
                trailing_closes += 1
                seg = seg[:-1].strip()
            if seg:
                out.append((lineno, seg))
            for _ in range(trailing_closes):
                out.append((lineno, "}"))
    return out


def _extract_functions_from_lines(
    lines: List[Tuple[int, str]],
) -> Tuple[str, List[Tuple[str, List[Tuple[int, str]], bool, Tuple[Tuple[str, str], ...]]]]:
    """Split PTX text into target architecture and per-function `(name, body, is_entry, entry_params)` tuples."""
    target_arch = "sm_90"
    funcs: List[Tuple[str, List[Tuple[int, str]], bool, Tuple[Tuple[str, str], ...]]] = []
    i = 0
    n = len(lines)
    while i < n:
        lineno, line = lines[i]
        mt = _RE_TARGET.match(line)
        if mt:
            target_arch = mt.group(1).split(",")[0].strip()
            i += 1
            continue
        me = _RE_ENTRY.match(line)
        if me:
            is_entry = (me.group(1) == "entry")
            fname = me.group(2)
            # Advance to opening brace '{' of function body (skip forward declarations ending with ';')
            j = i
            found_brace = False
            header_parts: List[str] = []
            while j < n:
                _, ln = lines[j]
                header_parts.append(ln)
                if "{" in ln:
                    found_brace = True
                    break
                if ";" in ln and j > i or (j == i and ln.endswith(";")):
                    break
                j += 1
            if not found_brace:
                i = j + 1
                continue
            header_text = " ".join(header_parts)
            brace_pos = header_text.find("{")
            if brace_pos >= 0:
                header_text = header_text[:brace_pos]
            entry_params = _parse_entry_param_list(header_text, fname) if is_entry else ()
            # Match balanced braces for function body (note inline `{ ... }` blocks inside PTX!)
            depth = 0
            body: List[Tuple[int, str]] = []
            k = j
            while k < n:
                lno, ln = lines[k]
                opens = ln.count("{")
                closes = ln.count("}")
                if k > j:
                    # Exclude outer closing brace line if depth drops to 0
                    if depth + opens - closes == 0 and ln.strip() == "}":
                        k += 1
                        break
                    body.append((lno, ln))
                depth += opens - closes
                k += 1
                if depth <= 0:
                    break
            funcs.append((fname, body, is_entry, entry_params))
            i = k
            continue
        i += 1
    return target_arch, funcs


def _reg_base_type(reg: str, reg_types: Dict[str, NumType]) -> NumType:
    if reg in reg_types:
        return reg_types[reg]
    if _PTX_SPECIAL_REG_RE.match(reg):
        if re.match(r"^%(?:clock64|globaltimer$|pm\d+_64)$", reg):
            return NumType.I64
        return NumType.I32
    # Standard PTX register prefix convention (%f=f32, %fd=f64, %r=i32, %rd=i64, %rs=i16, %p=i1)
    r = reg.lstrip("%")
    if r.startswith("fd"):
        return NumType.F64
    if r.startswith("f"):
        return NumType.F32
    if r.startswith("p"):
        return NumType.I1
    if r.startswith("rd"):
        return NumType.I64
    if r.startswith("rs") or r.startswith("h"):
        return NumType.I16
    if r.startswith("r"):
        return NumType.I32
    return NumType.F32


def _parse_single_ptx_function(
    name: str,
    body_lines: List[Tuple[int, str]],
    target_arch: str,
    source_file: str,
    ir_sha256: str,
    is_entry: bool = False,
    entry_params: Tuple[Tuple[str, str], ...] = (),
) -> NumFunction:
    nodes: List[NumNode] = []
    reg_types: Dict[str, NumType] = {}
    ssa_env: Dict[str, str] = {}
    ssa_counter: Dict[str, int] = {}
    inputs: List[str] = []
    outputs: List[str] = []
    cur_block = "entry"

    # Track branch guards with their dominance interval `(guard, push_idx, target_idx)`.
    # Only strictly forward `@%p bra TARGET` branches push a fallthrough guard `(!%p)`,
    # and guards are invalidated on unconditional branches or when entering a label with
    # an incoming edge from outside `(push_idx, target_idx)`.
    active_guard_spans: List[Tuple[PathGuard, int, int]] = []

    node_by_id: Dict[str, NumNode] = {}

    def fresh_id(base: str) -> str:
        c = ssa_counter.get(base, 0) + 1
        ssa_counter[base] = c
        return f"{base}_{c}"

    def add_node(node: NumNode) -> str:
        nodes.append(node)
        node_by_id[node.id] = node
        return node.id

    def resolve_operand(tok: str, expected_dtype: NumType, lineno: int, coerce_bits: bool = False) -> str:
        t = tok.strip()
        negate_pred = False
        if t.startswith("!"):
            negate_pred = True
            t = t[1:].strip()
        # Handle brace-packed operands: unwrap 1-element braces; fail closed on multi-element braces
        # (ld/st/mov handle vector braces explicitly before calling resolve_operand).
        if t.startswith("{") and t.endswith("}"):
            inner = [x.strip() for x in t[1:-1].split(",") if x.strip()]
            if len(inner) == 1:
                t = inner[0]
            elif len(inner) > 1:
                elem_ids = tuple(resolve_operand(x, expected_dtype, lineno) for x in inner)
                unk_id = fresh_id("unk_vec")
                add_node(NumNode(
                    id=unk_id, op=NumOp.UNKNOWN, dtype=expected_dtype, args=elem_ids,
                    block=cur_block, source_line=lineno, raw_inst=tok,
                ))
                return unk_id
        # Handle vector element `.x` / `.y`
        if t in ssa_env:
            nid = ssa_env[t]
            if negate_pred:
                not_id = fresh_id("not")
                add_node(NumNode(
                    id=not_id, op=NumOp.NOT, dtype=NumType.I1,
                    args=(nid,), block=cur_block, source_line=lineno, raw_inst=f"!{t}",
                ))
                return not_id
            if coerce_bits and nid in node_by_id:
                src_dt = node_by_id[nid].dtype
                if (
                    src_dt != expected_dtype
                    and expected_dtype != NumType.I1
                    and src_dt != NumType.I1
                    and src_dt.is_float != expected_dtype.is_float
                    and src_dt not in (NumType.FP4_E2M1, NumType.FP8_E4M3FN, NumType.FP8_E4M3FNUZ, NumType.FP8_E5M2, NumType.E8M0)
                    and expected_dtype not in (NumType.FP4_E2M1, NumType.FP8_E4M3FN, NumType.FP8_E4M3FNUZ, NumType.FP8_E5M2, NumType.E8M0)
                ):
                    if src_dt.bitwidth == expected_dtype.bitwidth:
                        bc_id = fresh_id("bitcast")
                        add_node(NumNode(
                            id=bc_id, op=NumOp.BITCAST, dtype=expected_dtype, args=(nid,),
                            block=cur_block, source_line=lineno, raw_inst=f"bitcast({t})",
                            target_dtype=expected_dtype,
                        ))
                        return bc_id
                    # W1: width-mismatched int<->float coercion must fail closed (never value-convert)
                    unk_id = fresh_id("unk_coerce")
                    add_node(NumNode(
                        id=unk_id, op=NumOp.UNKNOWN, dtype=expected_dtype, args=(nid,),
                        block=cur_block, source_line=lineno, raw_inst=f"unk_coerce({t})",
                    ))
                    return unk_id
            return nid
        # Check literal constant
        fv, iv, ltype = _parse_ptx_literal(t)
        if ltype is not None:
            dt = expected_dtype if expected_dtype.is_float and ltype in (NumType.F32, NumType.F64) else (
                expected_dtype if expected_dtype.is_int and ltype.is_int else ltype
            )
            cid = fresh_id("const")
            add_node(NumNode(
                id=cid, op=NumOp.CONST, dtype=dt,
                const_val=fv, const_int=iv, block=cur_block,
                source_line=lineno, raw_inst=t,
            ))
            return cid
        # Unseen register/operand: ONLY PTX hardware special registers are known inputs;
        # any other unresolved register or token fails closed to NumOp.UNKNOWN (never finite INPUT).
        in_dt = _reg_base_type(t, reg_types) if _RE_REG_NAME.match(t) else expected_dtype
        if expected_dtype.is_float and in_dt in (NumType.I16, NumType.I32, NumType.I64):
            if t.startswith("%f"):
                in_dt = expected_dtype
        if _PTX_SPECIAL_REG_RE.match(t):
            iid = fresh_id(t.lstrip("%").replace(".", "_"))
            sp_meta: List[Tuple[str, str]] = [("ptx_special_reg", t)]
            if t in _PTX_SPECIAL_REG_RANGES:
                rlo, rhi = _PTX_SPECIAL_REG_RANGES[t]
                sp_meta.append(("range_lo", str(rlo)))
                sp_meta.append(("range_hi", str(rhi)))
            add_node(NumNode(
                id=iid, op=NumOp.INPUT, dtype=in_dt,
                block="entry", source_line=lineno, raw_inst=f"input({t})",
                meta=tuple(sp_meta),
            ))
            ssa_env[t] = iid
            inputs.append(iid)
        else:
            iid = fresh_id("unk_reg_" + t.lstrip("%").replace(".", "_"))
            add_node(NumNode(
                id=iid, op=NumOp.UNKNOWN, dtype=in_dt,
                block=cur_block, source_line=lineno, raw_inst=f"unresolved({t})",
            ))
            ssa_env[t] = iid
        if negate_pred:
            not_id = fresh_id("not")
            add_node(NumNode(
                id=not_id, op=NumOp.NOT, dtype=NumType.I1,
                args=(iid,), block=cur_block, source_line=lineno, raw_inst=f"!{t}",
            ))
            return not_id
        return iid

    def bind_reg(reg: str, nid: str) -> None:
        r = reg.strip()
        if "|" in r:
            # Dual-predicate destination e.g. `%p1|%p2`
            r = r.split("|")[0].strip()
        ssa_env[r] = nid

    # R1 (Residuals 1a, 1b, 1c): Fail-closed PTX address provenance tracker:
    # - Maps virtual register -> `(canonical_entry_param_origin, byte_offset)`.
    # - Seeds ONLY in `.entry` kernels AND ONLY from symbols declared in the `.entry(...)` parameter list
    #   (NEVER local call-return/arg `.param` blocks and NEVER `.func` bodies!).
    # - Clears `reg_prov` on EVERY scope `{`/`}`, label, `call`, `st.param`, and kills on EVERY `.reg`
    #   declaration (vector or scalar) and EVERY write (including predicated/dynamic/unhandled ops).
    _RE_MEM_BRACKET = re.compile(r"^\[\s*([^\]]+?)\s*\]$")
    _RE_BASE_OFF = re.compile(r"^([%A-Za-z_$.][A-Za-z0-9_$.]*)(?:\s*([+-])\s*(0[xX][0-9a-fA-F]+|\d+))?$")
    _RE_INT_LIT = re.compile(r"^[+-]?(?:0[xX][0-9a-fA-F]+|\d+)$")
    _RE_PLAIN_SYM = re.compile(r"^[A-Za-z_$.][A-Za-z0-9_$.]*$")
    _RE_REG_NAMES_ANY = re.compile(r"%[A-Za-z0-9_$.]+")
    _PTX_MEM_SPACES = frozenset(("global", "param", "shared", "const", "local", "generic"))
    entry_param_map: Dict[str, Tuple[int, str]] = (
        {pname: (pidx, ptype) for pidx, (pname, ptype) in enumerate(entry_params)}
        if is_entry
        else {}
    )
    entry_param_sig: str = (
        ",".join(f"{pidx}:{ptype}" for pidx, (_pname, ptype) in enumerate(entry_params))
        if (is_entry and entry_params)
        else ""
    )
    reg_prov: Dict[str, Tuple[str, int]] = {}

    def _parse_int_lit(tok: str) -> Optional[int]:
        s = tok.strip()
        if not _RE_INT_LIT.match(s):
            return None
        try:
            return int(s, 0)
        except ValueError:
            return None

    def _parse_mem_addr(addr_tok: str) -> Optional[Tuple[str, int]]:
        mb = _RE_MEM_BRACKET.match(addr_tok.strip())
        if not mb:
            return None
        mbo = _RE_BASE_OFF.match(mb.group(1).strip())
        if not mbo:
            return None
        base_tok = mbo.group(1)
        off = 0
        if mbo.group(2) and mbo.group(3):
            mag = int(mbo.group(3), 0)
            off = mag if mbo.group(2) == "+" else -mag
        return base_tok, off

    def _kill_reg_prov(dst_tok: str) -> None:
        s = dst_tok.strip()
        if s.startswith("{") and s.endswith("}"):
            parts_d = [x.strip() for x in s[1:-1].split(",") if x.strip()]
        else:
            parts_d = [s]
        for p in parts_d:
            for sub in p.split("|"):
                r = sub.strip()
                if r:
                    reg_prov.pop(r, None)

    _RE_DECL_DIRECTIVE = re.compile(
        r"(?:^|[\s{}:])\.(reg|param|local|shared|const|global|sreg|tex|surf|sampler|callprototype)\b"
    )
    _RE_IDENT_TOKEN = re.compile(r"(?<![A-Za-z0-9_$.])%?([A-Za-z_$.][A-Za-z0-9_$.]*)(?:<\d+>|\[[^\]]*\])?")
    split_stmts = _split_ptx_statements(body_lines)
    # Pre-scan labels, branch targets, and internal memory stores (`st.shared` / `st.local`).
    label_pos: Dict[str, int] = {}
    label_in_sources: Dict[str, List[int]] = {}
    has_st_shared = False
    has_st_local = False
    for s_idx, (_ln, _st) in enumerate(split_stmts):
        ml_pre = _RE_LABEL.match(_st)
        if ml_pre:
            label_pos[ml_pre.group(1)] = s_idx
            continue
        _st_clean = _st.rstrip(";").strip()
        if not _st_clean or _st_clean.startswith((".", "{", "}")):
            continue
        _mp_pre = _RE_PRED_PREFIX.match(_st_clean)
        _body_pre = _mp_pre.group(3).strip() if _mp_pre else _st_clean
        _parts_pre = _body_pre.split(None, 1)
        if not _parts_pre:
            continue
        _toks_pre = _parts_pre[0].split(".")
        _bop_pre = _toks_pre[0].lower()
        _mods_pre = {m.lower() for m in _toks_pre[1:]}
        if _bop_pre == "bra" and len(_parts_pre) > 1:
            _ops_pre = _split_operands(_parts_pre[1].strip())
            if _ops_pre:
                label_in_sources.setdefault(_ops_pre[0].strip(), []).append(s_idx)
        elif _bop_pre == "st":
            if "shared" in _mods_pre:
                has_st_shared = True
            if "local" in _mods_pre:
                has_st_local = True

    # Track exact intra-block internal memory forwarding for `st.shared`/`ld.shared` and `st.local`/`ld.local`.
    shared_mem: Dict[Tuple[str, int], Tuple[str, NumType]] = {}
    local_mem: Dict[Tuple[str, int], Tuple[str, NumType]] = {}

    def _invalidate_mem_base(dst_tok: str) -> None:
        s = dst_tok.strip()
        regs = [x.strip() for x in s[1:-1].split(",")] if (s.startswith("{") and s.endswith("}")) else [s]
        for r0 in regs:
            for sub in r0.split("|"):
                r = sub.strip()
                if not r:
                    continue
                for k in [k for k in shared_mem if k[0] == r]:
                    shared_mem.pop(k, None)
                for k in [k for k in local_mem if k[0] == r]:
                    local_mem.pop(k, None)

    def _store_internal_mem(
        mem_map: Dict[Tuple[str, int], Tuple[str, NumType]],
        addr_tok: str,
        val_id: str,
        val_dt: NumType,
        predicated: bool,
    ) -> None:
        if predicated:
            mem_map.clear()
            return
        parsed = _parse_mem_addr(addr_tok)
        if parsed is None:
            mem_map.clear()
            return
        base_tok, imm_off = parsed
        # Conservatively drop entries with a different base pointer that could alias.
        for k in [k for k in mem_map if k[0] != base_tok]:
            mem_map.pop(k, None)
        mem_map[(base_tok, imm_off)] = (val_id, val_dt)

    # Blocker A + C(b) (fail-closed, scope-insensitive): remove ANY entry parameter name that is redeclared
    # anywhere in the function body by `.reg`, `.param`, `.local`, `.shared`, `.const`, `.global`, or `.callprototype`!
    if entry_param_map:
        shadowed_names = set()
        for _ln, _st in split_stmts:
            if _RE_DECL_DIRECTIVE.search(_st):
                for m_id in _RE_IDENT_TOKEN.finditer(_st):
                    cand = m_id.group(1)
                    if cand in entry_param_map:
                        shadowed_names.add(cand)
        for sname in shadowed_names:
            entry_param_map.pop(sname, None)

    for stmt_idx, (lineno, raw_line) in enumerate(split_stmts):
        # Scope delimiters `{` / `}` (Blocker C(c): fail closed on any statement starting with `{` or `}`):
        if raw_line.startswith(("{", "}")):
            reg_prov.clear()
            shared_mem.clear()
            local_mem.clear()
            continue

        # Handle register declarations (both vector `.reg .u64 %rd<4>` and scalar `.reg .u64 %rd1`)
        mreg = _RE_REG_DECL.match(raw_line)
        if mreg:
            ptype, prefix, count = mreg.group(1), mreg.group(2), int(mreg.group(3))
            nt = _ptx_type_to_numtype([ptype])
            for idx in range(min(count, 512)):
                rname = f"%{prefix}{idx}"
                reg_types[rname] = nt
                reg_prov.pop(rname, None)
            continue
        if raw_line.startswith(".reg"):
            # Scalar `.reg` declaration (e.g. `.reg .u64 %rd1;`) — kill every declared register name!
            found_regs = _RE_REG_NAMES_ANY.findall(raw_line)
            if found_regs:
                for rname in found_regs:
                    reg_prov.pop(rname, None)
            else:
                reg_prov.clear()
            continue

        # Skip other directives (.param, .shared, .local, .loc, .pragma)
        if raw_line.startswith("."):
            continue

        # Labels update basic block, drop expired/non-dominating branch guards, and clear reg_prov / internal mem.
        mlab = _RE_LABEL.match(raw_line)
        if mlab:
            lbl = mlab.group(1)
            cur_block = lbl
            reg_prov.clear()
            shared_mem.clear()
            local_mem.clear()
            in_srcs = label_in_sources.get(lbl, ())
            active_guard_spans = [
                (g, p_idx, t_idx)
                for (g, p_idx, t_idx) in active_guard_spans
                if stmt_idx < t_idx and all(p_idx < src < t_idx for src in in_srcs)
            ]
            continue

        # Strip trailing semicolon
        stmt = raw_line.rstrip(";").strip()
        if not stmt:
            continue

        # Check instruction-level predicate `@%p` or `@!%p`
        inst_guard: Optional[PathGuard] = None
        mpred = _RE_PRED_PREFIX.match(stmt)
        if mpred:
            neg = bool(mpred.group(1))
            preg = mpred.group(2)
            stmt = mpred.group(3).strip()
            pid = resolve_operand(preg, NumType.I1, lineno)
            inst_guard = PathGuard(pred_id=pid, expected_truth=(not neg))

        # Split opcode + modifiers from operands
        parts = stmt.split(None, 1)
        if not parts:
            continue
        opcode_full = parts[0]
        ops_str = parts[1].strip() if len(parts) > 1 else ""
        op_tokens = opcode_full.split(".")
        base_op = op_tokens[0].lower()
        mods = op_tokens[1:]
        flags = _parse_flags(mods, target_arch)
        operands = _split_operands(ops_str) if ops_str else []

        # Central fail-closed provenance update BEFORE any op-specific `continue`!
        cur_load_prov: Optional[Tuple[str, str, int]] = None
        if base_op == "call":
            reg_prov.clear()
        elif base_op == "st" and any(m.lower() == "param" for m in mods):
            # Writing to `.param` space (e.g. call argument frame or `.func` param) clears provenance conservatively.
            reg_prov.clear()
        elif base_op == "ld" and len(operands) >= 2:
            mem_space = next((m.lower() for m in mods if m.lower() in _PTX_MEM_SPACES), "generic")
            parsed_addr = _parse_mem_addr(operands[1])
            if parsed_addr is not None:
                base_tok, imm_off = parsed_addr
                if not base_tok.startswith("%") and _RE_PLAIN_SYM.match(base_tok):
                    # Residual 1a: ONLY seed/tag `.param` symbol loads when the symbol is a declared `.entry` parameter!
                    if mem_space == "param":
                        ep = entry_param_map.get(base_tok)
                        if ep is not None:
                            p_idx, p_type = ep
                            cur_load_prov = (mem_space, f"param#{p_idx}:{p_type}", imm_off)
                elif base_tok.startswith("%") and base_tok in reg_prov:
                    psym, poff = reg_prov[base_tok]
                    cur_load_prov = (mem_space, psym, poff + imm_off)

        if base_op not in ("st", "bra", "ret", "exit", "bar", "barrier", "membar", "fence", "prefetch", "nop", "call") and operands:
            dst_tok = operands[0].strip()
            # Read source provenance BEFORE killing dst_tok so in-place `add.s64 %rd1, %rd1, 16` works!
            new_dst_prov: Optional[Tuple[str, int]] = None
            if inst_guard is None and not dst_tok.startswith("{") and "|" not in dst_tok and dst_tok.startswith("%"):
                if base_op == "ld" and cur_load_prov is not None and cur_load_prov[0] == "param":
                    new_dst_prov = (f"{cur_load_prov[1]}@{cur_load_prov[2]}", 0)
                elif base_op in ("cvta", "mov") and len(operands) == 2:
                    src_tok = operands[1].strip()
                    if src_tok in reg_prov and any(m.lower() in ("u64", "s64", "b64", "u32", "s32", "b32") for m in mods):
                        new_dst_prov = reg_prov[src_tok]
                elif base_op in ("add", "sub") and len(operands) == 3 and any(m.lower() in ("u64", "s64", "u32", "s32") for m in mods):
                    s1, s2 = operands[1].strip(), operands[2].strip()
                    i1, i2 = _parse_int_lit(s1), _parse_int_lit(s2)
                    if s1 in reg_prov and i2 is not None:
                        psym, poff = reg_prov[s1]
                        new_dst_prov = (psym, poff + i2 if base_op == "add" else poff - i2)
                    elif base_op == "add" and s2 in reg_prov and i1 is not None:
                        psym, poff = reg_prov[s2]
                        new_dst_prov = (psym, poff + i1)
            _kill_reg_prov(dst_tok)
            _invalidate_mem_base(dst_tok)
            if new_dst_prov is not None:
                reg_prov[dst_tok] = new_dst_prov

        # Handle branch: only strictly forward predicated `@%p bra TARGET` pushes a fallthrough guard;
        # unconditional `bra` clears active guards (subsequent code until next label is unreachable).
        if base_op == "bra":
            if inst_guard is not None and operands:
                target_lbl = operands[0].strip()
                target_idx = label_pos.get(target_lbl)
                if target_idx is not None and target_idx > stmt_idx:
                    fallthrough_guard = PathGuard(
                        pred_id=inst_guard.pred_id,
                        expected_truth=(not inst_guard.expected_truth),
                    )
                    active_guard_spans.append((fallthrough_guard, stmt_idx, target_idx))
            else:
                active_guard_spans.clear()
            continue

        if base_op in ("ret", "exit", "bar", "barrier", "membar", "fence", "prefetch", "nop"):
            if base_op in ("ret", "exit"):
                active_guard_spans.clear()
            if base_op in ("bar", "barrier", "membar", "fence"):
                shared_mem.clear()
                local_mem.clear()
            continue

        active_guards = [g for (g, _p, _t) in active_guard_spans]
        cur_preds = tuple(active_guards + ([inst_guard] if inst_guard else []))

        # Memory load: `ld.global.f32 %f1, [%rd1]` -> fresh LOAD node (data input).
        # Internal memory (`ld.shared` / `ld.local` when `st.shared` / `st.local` exists in the function):
        # forward exact intra-block stores directly, else fail closed to NumOp.UNKNOWN (never finite LOAD!).
        if base_op == "ld":
            if len(operands) >= 1:
                dst = operands[0]
                dt = _ptx_type_to_numtype(mods, NumType.F32)
                ld_space = next((m.lower() for m in mods if m.lower() in _PTX_MEM_SPACES), "generic")
                is_internal_ld = (ld_space == "shared" and has_st_shared) or (ld_space == "local" and has_st_local)
                if is_internal_ld:
                    mem_map = shared_mem if ld_space == "shared" else local_mem
                    parsed_ld_addr = _parse_mem_addr(operands[1]) if len(operands) >= 2 else None
                    if not (dst.startswith("{") and dst.endswith("}")) and parsed_ld_addr is not None and parsed_ld_addr in mem_map:
                        stored_id, stored_dt = mem_map[parsed_ld_addr]
                        if stored_dt == dt:
                            bind_reg(dst, stored_id)
                        elif stored_dt.bitwidth == dt.bitwidth:
                            bc_id = fresh_id("bitcast")
                            add_node(NumNode(
                                id=bc_id, op=NumOp.BITCAST, dtype=dt, args=(stored_id,),
                                flags=flags, path_preds=cur_preds, block=cur_block,
                                source_line=lineno, raw_inst=raw_line, target_dtype=dt,
                            ))
                            bind_reg(dst, bc_id)
                        else:
                            unk_id = fresh_id(f"unk_ld_{ld_space}")
                            add_node(NumNode(
                                id=unk_id, op=NumOp.UNKNOWN, dtype=dt, args=(stored_id,),
                                flags=flags, path_preds=cur_preds, block=cur_block,
                                source_line=lineno, raw_inst=raw_line,
                            ))
                            bind_reg(dst, unk_id)
                    else:
                        targets_ld = [x.strip() for x in dst[1:-1].split(",") if x.strip()] if (dst.startswith("{") and dst.endswith("}")) else [dst]
                        for sub in targets_ld:
                            unk_id = fresh_id(f"unk_ld_{ld_space}")
                            add_node(NumNode(
                                id=unk_id, op=NumOp.UNKNOWN, dtype=dt,
                                flags=flags, path_preds=cur_preds, block=cur_block,
                                source_line=lineno, raw_inst=raw_line,
                            ))
                            bind_reg(sub, unk_id)
                    continue
                if dst.startswith("{") and dst.endswith("}"):
                    for lane_idx, sub in enumerate([x.strip() for x in dst[1:-1].split(",") if x.strip()]):
                        nid = fresh_id("ld")
                        ld_meta = (
                            (("addr_provenance", f"{cur_load_prov[0]}:{cur_load_prov[1]}:{cur_load_prov[2]}:lane{lane_idx}"),)
                            if cur_load_prov is not None
                            else ()
                        )
                        add_node(NumNode(
                            id=nid, op=NumOp.LOAD, dtype=dt, flags=flags,
                            path_preds=cur_preds, block=cur_block,
                            source_line=lineno, raw_inst=raw_line, meta=ld_meta,
                        ))
                        bind_reg(sub, nid)
                        inputs.append(nid)
                else:
                    nid = fresh_id("ld")
                    ld_meta = (
                        (("addr_provenance", f"{cur_load_prov[0]}:{cur_load_prov[1]}:{cur_load_prov[2]}"),)
                        if cur_load_prov is not None
                        else ()
                    )
                    add_node(NumNode(
                        id=nid, op=NumOp.LOAD, dtype=dt, flags=flags,
                        path_preds=cur_preds, block=cur_block,
                        source_line=lineno, raw_inst=raw_line, meta=ld_meta,
                    ))
                    bind_reg(dst, nid)
                    inputs.append(nid)
            continue

        # Memory store: `st.global.f32 [%rd1], %f1` or `st.global.v2.f32 [%rd1], {%f1, %f2}` -> STORE sink(s)
        if base_op == "st":
            if len(operands) >= 2:
                is_raw_bits = any(m.lower() in ("b8", "b16", "b32", "b64") for m in mods)
                st_space = next((m.lower() for m in mods if m.lower() in _PTX_MEM_SPACES), "generic")
                dt = _ptx_type_to_numtype(mods, NumType.F32)
                val_tok = operands[1].strip()
                if val_tok.startswith("{") and val_tok.endswith("}"):
                    val_elems = [x.strip() for x in val_tok[1:-1].split(",") if x.strip()]
                else:
                    val_elems = [val_tok]
                _std_floats = (NumType.F16, NumType.BF16, NumType.F32, NumType.F64)
                resolved_st_vals: List[Tuple[str, NumType]] = []
                for elem_tok in val_elems:
                    val_id = resolve_operand(elem_tok, dt, lineno, coerce_bits=(dt.is_float and not is_raw_bits))
                    val_node = node_by_id.get(val_id)
                    eff_dt = (
                        val_node.dtype
                        if (is_raw_bits and val_node is not None and val_node.dtype in _std_floats)
                        else dt
                    )
                    resolved_st_vals.append((val_id, eff_dt))
                if st_space in ("shared", "local"):
                    mem_map = shared_mem if st_space == "shared" else local_mem
                    if len(resolved_st_vals) == 1:
                        _store_internal_mem(
                            mem_map, operands[0], resolved_st_vals[0][0], resolved_st_vals[0][1],
                            predicated=(inst_guard is not None),
                        )
                    else:
                        mem_map.clear()
                    continue
                for val_id, st_dt in resolved_st_vals:
                    val_node = node_by_id.get(val_id)
                    if is_raw_bits and val_node is not None and val_node.op == NumOp.BITCAST and len(val_node.args) > 1:
                        # Raw bit store of a packed register (e.g. `mov.b32 %r, {%h1, %h2}; st.v4.b32`):
                        # expose every packed standard-float lane as a typed STORE output so NO_UNEXPECTED_NAN checks all lanes.
                        has_std_float_lane = False
                        for lane_id in val_node.args:
                            lane_node = node_by_id.get(lane_id)
                            if lane_node is not None and lane_node.dtype in _std_floats:
                                has_std_float_lane = True
                                lane_st = fresh_id("st")
                                add_node(NumNode(
                                    id=lane_st, op=NumOp.STORE, dtype=lane_node.dtype, args=(lane_id,),
                                    flags=flags, path_preds=cur_preds, block=cur_block,
                                    source_line=lineno, raw_inst=raw_line,
                                ))
                                outputs.append(lane_st)
                        if not has_std_float_lane:
                            nid = fresh_id("st")
                            add_node(NumNode(
                                id=nid, op=NumOp.STORE, dtype=dt, args=(val_id,),
                                flags=flags, path_preds=cur_preds, block=cur_block,
                                source_line=lineno, raw_inst=raw_line,
                            ))
                            outputs.append(nid)
                    else:
                        nid = fresh_id("st")
                        add_node(NumNode(
                            id=nid, op=NumOp.STORE, dtype=st_dt, args=(val_id,),
                            flags=flags, path_preds=cur_preds, block=cur_block,
                            source_line=lineno, raw_inst=raw_line,
                        ))
                        outputs.append(nid)
            continue

        # Move / bitcast / packed-byte move
        if base_op == "mov":
            if len(operands) >= 2:
                dst, src = operands[0], operands[1]
                dt = _ptx_type_to_numtype(mods, NumType.I32)
                if src.startswith("{") and src.endswith("}"):
                    # `mov.b32 %r, {elem0, elem1, ...}` -> preserve all packed lanes with lane-width fallback dtype
                    inner = [x.strip() for x in src[1:-1].split(",") if x.strip()]
                    lane_bw = dt.bitwidth // len(inner) if inner and dt.bitwidth % len(inner) == 0 else dt.bitwidth
                    elem_dt = {8: NumType.I8, 16: NumType.I16, 32: NumType.I32, 64: NumType.I64}.get(lane_bw, dt)
                    arg_ids = tuple(resolve_operand(x, elem_dt, lineno) for x in inner)
                    nid = fresh_id("pack")
                    add_node(NumNode(
                        id=nid, op=NumOp.BITCAST, dtype=dt, args=arg_ids,
                        flags=flags, path_preds=cur_preds, block=cur_block,
                        source_line=lineno, raw_inst=raw_line, target_dtype=dt,
                    ))
                    bind_reg(dst, nid)
                elif dst.startswith("{") and dst.endswith("}"):
                    subs = [x.strip() for x in dst[1:-1].split(",") if x.strip()]
                    src_id = resolve_operand(src, dt, lineno)
                    src_node = node_by_id.get(src_id)
                    _narrow_unpack_dts = (
                        NumType.FP4_E2M1, NumType.FP8_E4M3FN, NumType.FP8_E4M3FNUZ, NumType.FP8_E5M2, NumType.E8M0,
                    )
                    _exp_lane_bw = (dt.bitwidth // len(subs)) if (subs and dt.bitwidth % len(subs) == 0) else 0
                    if (
                        src_node is not None
                        and src_node.op == NumOp.BITCAST
                        and len(src_node.args) == len(subs)
                        and _exp_lane_bw > 0
                        and all(
                            (ln := node_by_id.get(lid)) is not None
                            and ln.dtype not in _narrow_unpack_dts
                            and ln.dtype.bitwidth == _exp_lane_bw
                            for lid in src_node.args
                        )
                    ):
                        for sub, lane_id in zip(subs, src_node.args):
                            bind_reg(sub, lane_id)
                    elif subs:
                        lane_bw = dt.bitwidth // len(subs) if dt.bitwidth % len(subs) == 0 else 0
                        lane_dt = {8: NumType.I8, 16: NumType.I16, 32: NumType.I32, 64: NumType.I64}.get(lane_bw)
                        unpack_src_id = src_id
                        if src_node is not None and src_node.dtype.is_float:
                            int_same_dt = {16: NumType.I16, 32: NumType.I32, 64: NumType.I64}.get(src_node.dtype.bitwidth)
                            if int_same_dt is not None:
                                bc_u = fresh_id("bitcast")
                                add_node(NumNode(
                                    id=bc_u, op=NumOp.BITCAST, dtype=int_same_dt, args=(src_id,),
                                    flags=flags, path_preds=cur_preds, block=cur_block,
                                    source_line=lineno, raw_inst=raw_line, target_dtype=int_same_dt,
                                ))
                                unpack_src_id = bc_u
                        for idx_s, sub in enumerate(subs):
                            if lane_dt is not None and lane_bw < dt.bitwidth:
                                if idx_s == 0:
                                    shifted_id = unpack_src_id
                                else:
                                    sh_c = fresh_id("const")
                                    add_node(NumNode(
                                        id=sh_c, op=NumOp.CONST, dtype=dt,
                                        const_val=float(idx_s * lane_bw), const_int=idx_s * lane_bw,
                                        block=cur_block, source_line=lineno, raw_inst=str(idx_s * lane_bw),
                                    ))
                                    shifted_id = fresh_id("unpack_shr")
                                    add_node(NumNode(
                                        id=shifted_id, op=NumOp.LSHR, dtype=dt, args=(unpack_src_id, sh_c),
                                        flags=flags, path_preds=cur_preds, block=cur_block,
                                        source_line=lineno, raw_inst=raw_line,
                                    ))
                                trunc_id = fresh_id("unpack")
                                add_node(NumNode(
                                    id=trunc_id, op=NumOp.CAST, dtype=lane_dt, args=(shifted_id,),
                                    flags=flags, path_preds=cur_preds, block=cur_block,
                                    source_line=lineno, raw_inst=raw_line, target_dtype=lane_dt,
                                ))
                                bind_reg(sub, trunc_id)
                            elif len(subs) == 1:
                                bind_reg(sub, unpack_src_id)
                            else:
                                unk_id = fresh_id("unk_unpack")
                                add_node(NumNode(
                                    id=unk_id, op=NumOp.UNKNOWN, dtype=dt, args=(unpack_src_id,),
                                    flags=flags, path_preds=cur_preds, block=cur_block,
                                    source_line=lineno, raw_inst=raw_line,
                                ))
                                bind_reg(sub, unk_id)
                else:
                    src_id = resolve_operand(src, dt, lineno)
                    # If predicated mov (`@%p mov dst, src`), emit SELECT(p, src, old_dst)
                    if inst_guard is not None and dst in ssa_env:
                        old_id = ssa_env[dst]
                        sel_id = fresh_id("pmov")
                        t_arg, f_arg = (src_id, old_id) if inst_guard.expected_truth else (old_id, src_id)
                        add_node(NumNode(
                            id=sel_id, op=NumOp.SELECT, dtype=dt,
                            args=(inst_guard.pred_id, t_arg, f_arg),
                            flags=flags, path_preds=tuple(active_guards),
                            block=cur_block, source_line=lineno, raw_inst=raw_line,
                        ))
                        bind_reg(dst, sel_id)
                    else:
                        bind_reg(dst, src_id)
            continue

        # Warp shuffle (e.g., shfl.sync.bfly.b32 %r2, %r1, 1, 31, -1) -> value-preserving SHFL
        if base_op == "shfl":
            if len(operands) >= 2:
                dst = operands[0]
                src = operands[1]
                dt = _ptx_type_to_numtype(mods, NumType.F32)
                src_id = resolve_operand(src, dt, lineno)
                # Preserve source's actual NumType if known
                src_node = next((x for x in reversed(nodes) if x.id == src_id), None)
                out_dt = src_node.dtype if src_node else dt
                nid = fresh_id("shfl")
                add_node(NumNode(
                    id=nid, op=NumOp.SHFL, dtype=out_dt, args=(src_id,),
                    flags=flags, path_preds=cur_preds, block=cur_block,
                    source_line=lineno, raw_inst=raw_line,
                ))
                bind_reg(dst, nid)
            continue

        # Comparison: `setp.<cmp>.<type> %p, a, b`
        if base_op == "setp":
            if len(operands) >= 3:
                dst, a_tok, b_tok = operands[0], operands[1], operands[2]
                dt = _ptx_type_to_numtype(mods, NumType.F32)
                cmp_mod = mods[0].lower() if mods else "eq"
                cmp_map = {
                    "eq": NumOp.CMP_EQ, "equ": NumOp.CMP_EQ,
                    "ne": NumOp.CMP_NE, "neu": NumOp.CMP_NE,
                    "lt": NumOp.CMP_LT, "ltu": NumOp.CMP_LT,
                    "le": NumOp.CMP_LE, "leu": NumOp.CMP_LE,
                    "gt": NumOp.CMP_GT, "gtu": NumOp.CMP_GT,
                    "ge": NumOp.CMP_GE, "geu": NumOp.CMP_GE,
                    "nan": NumOp.CMP_UNO, "num": NumOp.CMP_ORD,
                }
                cop = cmp_map.get(cmp_mod, NumOp.UNKNOWN)
                a_id = resolve_operand(a_tok, dt, lineno, coerce_bits=True)
                b_id = resolve_operand(b_tok, dt, lineno, coerce_bits=True)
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
                    propagate_nan=flags.propagate_nan,
                    unsigned=flags.unsigned,
                    unordered=(cmp_mod in ("equ", "neu", "ltu", "leu", "gtu", "geu", "nan")),
                )
                nid = fresh_id("setp")
                add_node(NumNode(
                    id=nid, op=cop, dtype=NumType.I1, args=(a_id, b_id),
                    flags=cmp_flags, path_preds=cur_preds, block=cur_block,
                    source_line=lineno, raw_inst=raw_line,
                    meta=(("cmp_mod", cmp_mod), ("cmp_dtype", dt.value)),
                ))
                bind_reg(dst, nid)
            continue

        # Float property predicate: `testp.{finite,infinite,number,notanumber,normal,subnormal}.{f32,f64} %p, %f`
        if base_op == "testp":
            if len(operands) >= 2:
                dst, src_tok = operands[0], operands[1]
                dt = _ptx_type_to_numtype(mods, NumType.F32)
                kind = next(
                    (m.lower() for m in mods if m.lower() in ("finite", "infinite", "number", "notanumber", "normal", "subnormal")),
                    None,
                )
                if kind is not None:
                    src_id = resolve_operand(src_tok, dt, lineno, coerce_bits=True)
                    nid = fresh_id("testp")
                    add_node(NumNode(
                        id=nid, op=NumOp.TESTP, dtype=NumType.I1, args=(src_id,),
                        flags=flags, path_preds=cur_preds, block=cur_block,
                        source_line=lineno, raw_inst=raw_line,
                        meta=(("testp_kind", kind),),
                    ))
                    bind_reg(dst, nid)
                    continue

        # Select: `selp.<type> dst, a, b, pred` -> if pred then a else b
        if base_op == "selp":
            if len(operands) >= 4:
                dst, t_tok, f_tok, p_tok = operands[0], operands[1], operands[2], operands[3]
                is_raw_bits = any(m.lower() in ("b16", "b32", "b64") for m in mods)
                dt = _ptx_type_to_numtype(mods, NumType.F32)
                p_id = resolve_operand(p_tok, NumType.I1, lineno)
                t_id = resolve_operand(t_tok, dt, lineno, coerce_bits=not is_raw_bits)
                f_id = resolve_operand(f_tok, dt, lineno, coerce_bits=not is_raw_bits)
                nid = fresh_id("selp")
                add_node(NumNode(
                    id=nid, op=NumOp.SELECT, dtype=dt, args=(p_id, t_id, f_id),
                    flags=flags, path_preds=cur_preds, block=cur_block,
                    source_line=lineno, raw_inst=raw_line,
                ))
                bind_reg(dst, nid)
            continue

        # Copysign (GAP-06 / B1): `copysign.<type> dst, a, b` -> exact IEEE sign bit of `a` with magnitude bits of `b`.
        # Bit-level lowering preserves `-0.0` and negative NaNs (unlike `a < 0.0`).
        if base_op == "copysign":
            if len(operands) >= 3:
                dst, sign_tok, mag_tok = operands[0], operands[1], operands[2]
                dt = _ptx_type_to_numtype(mods, NumType.F32)
                s_id = resolve_operand(sign_tok, dt, lineno, coerce_bits=True)
                m_id = resolve_operand(mag_tok, dt, lineno, coerce_bits=True)
                int_dt = NumType.I64 if dt == NumType.F64 else NumType.I32
                bw = int_dt.bitwidth
                sign_mask_u = 1 << (bw - 1)
                sign_mask_s = -(1 << (bw - 1))
                mag_mask = sign_mask_u - 1
                a_bits = fresh_id("bitcast")
                add_node(NumNode(
                    id=a_bits, op=NumOp.BITCAST, dtype=int_dt, args=(s_id,),
                    flags=flags, path_preds=cur_preds, block=cur_block,
                    source_line=lineno, raw_inst=raw_line, target_dtype=int_dt,
                ))
                b_bits = fresh_id("bitcast")
                add_node(NumNode(
                    id=b_bits, op=NumOp.BITCAST, dtype=int_dt, args=(m_id,),
                    flags=flags, path_preds=cur_preds, block=cur_block,
                    source_line=lineno, raw_inst=raw_line, target_dtype=int_dt,
                ))
                sm_id = fresh_id("const")
                add_node(NumNode(
                    id=sm_id, op=NumOp.CONST, dtype=int_dt,
                    const_val=float(sign_mask_s), const_int=sign_mask_s,
                    block=cur_block, source_line=lineno, raw_inst=hex(sign_mask_u),
                ))
                mm_id = fresh_id("const")
                add_node(NumNode(
                    id=mm_id, op=NumOp.CONST, dtype=int_dt,
                    const_val=float(mag_mask), const_int=mag_mask,
                    block=cur_block, source_line=lineno, raw_inst=hex(mag_mask),
                ))
                a_sign = fresh_id("and")
                add_node(NumNode(
                    id=a_sign, op=NumOp.AND, dtype=int_dt, args=(a_bits, sm_id),
                    flags=flags, path_preds=cur_preds, block=cur_block,
                    source_line=lineno, raw_inst=raw_line,
                ))
                b_mag = fresh_id("and")
                add_node(NumNode(
                    id=b_mag, op=NumOp.AND, dtype=int_dt, args=(b_bits, mm_id),
                    flags=flags, path_preds=cur_preds, block=cur_block,
                    source_line=lineno, raw_inst=raw_line,
                ))
                comb = fresh_id("or")
                add_node(NumNode(
                    id=comb, op=NumOp.OR, dtype=int_dt, args=(a_sign, b_mag),
                    flags=flags, path_preds=cur_preds, block=cur_block,
                    source_line=lineno, raw_inst=raw_line,
                ))
                nid = fresh_id("copysign")
                add_node(NumNode(
                    id=nid, op=NumOp.BITCAST, dtype=dt, args=(comb,),
                    flags=flags, path_preds=cur_preds, block=cur_block,
                    source_line=lineno, raw_inst=raw_line, target_dtype=dt,
                ))
                bind_reg(dst, nid)
            continue

        # Conversions: `cvt.<rnd>.<sat>.<dst_t>.<src_t> dst, src[, src2]`
        if base_op == "cvt":
            if len(operands) >= 2:
                dst = operands[0]
                type_mods = [
                    m for m in mods
                    if m.lower() in (
                        "f64", "f32", "f16", "f16x2", "bf16", "bf16x2",
                        "e2m1", "e2m1x2", "e4m3", "e4m3x2", "e5m2", "e5m2x2",
                        "ue8m0", "ue8m0x2", "e8m0",
                        "s64", "u64", "b64", "s32", "u32", "b32", "s16", "u16", "b16", "s8", "u8", "b8",
                    )
                ]
                dst_dt = _ptx_type_to_numtype([type_mods[0]]) if len(type_mods) >= 1 else NumType.F32
                src_dt = _ptx_type_to_numtype([type_mods[-1]]) if len(type_mods) >= 2 else NumType.F32
                is_x2_dst = bool(type_mods and type_mods[0].lower().endswith("x2"))
                is_x2_src = bool(len(type_mods) >= 2 and type_mods[-1].lower().endswith("x2"))
                _narrow_dts = (NumType.FP4_E2M1, NumType.FP8_E4M3FN, NumType.FP8_E4M3FNUZ, NumType.FP8_E5M2, NumType.E8M0)
                raw_arg_ids = []
                for op_tok in operands[1:]:
                    # For x2-source packed cvt (e.g. cvt.rn.f16x2.e4m3x2 %r1, %rs1), resolve raw packed register without scalar coercion.
                    aid = resolve_operand(op_tok, src_dt, lineno, coerce_bits=(not is_x2_src))
                    # PTX scalar `cvt.<dst>.e4m3/e5m2/e2m1/ue8m0` reads the low lane of a packed `cvt.*x2` register.
                    if not is_x2_src and src_dt in _narrow_dts and aid in node_by_id:
                        an = node_by_id[aid]
                        if an.op == NumOp.BITCAST and an.args:
                            lo_n = node_by_id.get(an.args[0])
                            if lo_n is not None and lo_n.dtype == src_dt:
                                aid = lo_n.id
                    raw_arg_ids.append(aid)
                arg_ids = tuple(raw_arg_ids)
                is_sat = flags.satfinite or dst_dt in (
                    NumType.FP4_E2M1, NumType.FP8_E4M3FN, NumType.FP8_E5M2, NumType.E8M0
                )
                cvt_flags = flags
                if len(type_mods) >= 1 and (dst_dt.is_int or src_dt.is_int):
                    # X2: PTX int->int and int->float conversions extend according to SOURCE signedness;
                    # float->int conversions saturate according to DESTINATION signedness!
                    if src_dt.is_int and len(type_mods) >= 2:
                        eff_unsigned = type_mods[-1].lower().startswith("u")
                    else:
                        eff_unsigned = type_mods[0].lower().startswith("u")
                    if eff_unsigned != flags.unsigned:
                        cvt_flags = NumFlags(
                            ftz=flags.ftz,
                            approx=flags.approx,
                            satfinite=flags.satfinite,
                            rounding=flags.rounding,
                            denorms_disabled=flags.denorms_disabled,
                            propagate_nan=flags.propagate_nan,
                            unsigned=eff_unsigned,
                            unordered=flags.unordered,
                        )
                op_kind = NumOp.SAT_CAST if is_sat else NumOp.CAST
                if is_x2_src and is_x2_dst and len(arg_ids) == 1:
                    # V1: Packed x2->x2 conversion (e.g. `cvt.rn.f16x2.e4m3x2 %r1, %rs1`).
                    # Unpack BOTH lanes (lo, hi), convert each lane to dst_dt, and pack into destination width.
                    p_src_id = arg_ids[0]
                    p_src_node = node_by_id.get(p_src_id)
                    _pack_lanes_match = (
                        p_src_node is not None
                        and p_src_node.op == NumOp.BITCAST
                        and len(p_src_node.args) == 2
                        and all(
                            (ln := node_by_id.get(lid)) is not None and ln.dtype == src_dt
                            for lid in p_src_node.args
                        )
                    )
                    if _pack_lanes_match:
                        lo_src, hi_src = p_src_node.args[0], p_src_node.args[1]
                    else:
                        lane_bw = src_dt.bitwidth
                        src_reg_bw = p_src_node.dtype.bitwidth if p_src_node is not None else (lane_bw * 2)
                        src_int_dt = {8: NumType.I8, 16: NumType.I16, 32: NumType.I32, 64: NumType.I64}.get(src_reg_bw, NumType.I16)
                        raw_int_id = p_src_id
                        if p_src_node is not None and p_src_node.dtype.is_float:
                            bc_s = fresh_id("bitcast")
                            add_node(NumNode(
                                id=bc_s, op=NumOp.BITCAST, dtype=src_int_dt, args=(p_src_id,),
                                flags=flags, path_preds=cur_preds, block=cur_block,
                                source_line=lineno, raw_inst=raw_line, target_dtype=src_int_dt,
                            ))
                            raw_int_id = bc_s
                        sh_c = fresh_id("const")
                        add_node(NumNode(
                            id=sh_c, op=NumOp.CONST, dtype=src_int_dt,
                            const_val=float(lane_bw), const_int=lane_bw,
                            block=cur_block, source_line=lineno, raw_inst=str(lane_bw),
                        ))
                        hi_shr = fresh_id("unpack_shr")
                        add_node(NumNode(
                            id=hi_shr, op=NumOp.LSHR, dtype=src_int_dt, args=(raw_int_id, sh_c),
                            flags=flags, path_preds=cur_preds, block=cur_block,
                            source_line=lineno, raw_inst=raw_line,
                        ))
                        if lane_bw in (8, 16) and lane_bw < src_int_dt.bitwidth:
                            lane_int_dt = NumType.I8 if lane_bw == 8 else NumType.I16
                            lo_bits = fresh_id("unpack")
                            add_node(NumNode(
                                id=lo_bits, op=NumOp.CAST, dtype=lane_int_dt, args=(raw_int_id,),
                                flags=flags, path_preds=cur_preds, block=cur_block,
                                source_line=lineno, raw_inst=raw_line, target_dtype=lane_int_dt,
                            ))
                            hi_bits = fresh_id("unpack")
                            add_node(NumNode(
                                id=hi_bits, op=NumOp.CAST, dtype=lane_int_dt, args=(hi_shr,),
                                flags=flags, path_preds=cur_preds, block=cur_block,
                                source_line=lineno, raw_inst=raw_line, target_dtype=lane_int_dt,
                            ))
                        elif lane_bw == 4:
                            mask_c = fresh_id("const")
                            add_node(NumNode(
                                id=mask_c, op=NumOp.CONST, dtype=src_int_dt,
                                const_val=15.0, const_int=0xF,
                                block=cur_block, source_line=lineno, raw_inst="0xF",
                            ))
                            lo_bits = fresh_id("unpack")
                            add_node(NumNode(
                                id=lo_bits, op=NumOp.AND, dtype=src_int_dt, args=(raw_int_id, mask_c),
                                flags=flags, path_preds=cur_preds, block=cur_block,
                                source_line=lineno, raw_inst=raw_line,
                            ))
                            hi_bits = fresh_id("unpack")
                            add_node(NumNode(
                                id=hi_bits, op=NumOp.AND, dtype=src_int_dt, args=(hi_shr, mask_c),
                                flags=flags, path_preds=cur_preds, block=cur_block,
                                source_line=lineno, raw_inst=raw_line,
                            ))
                        else:
                            lo_bits, hi_bits = raw_int_id, hi_shr
                        lo_src = fresh_id("bitcast")
                        add_node(NumNode(
                            id=lo_src, op=NumOp.BITCAST, dtype=src_dt, args=(lo_bits,),
                            flags=flags, path_preds=cur_preds, block=cur_block,
                            source_line=lineno, raw_inst=raw_line, target_dtype=src_dt,
                        ))
                        hi_src = fresh_id("bitcast")
                        add_node(NumNode(
                            id=hi_src, op=NumOp.BITCAST, dtype=src_dt, args=(hi_bits,),
                            flags=flags, path_preds=cur_preds, block=cur_block,
                            source_line=lineno, raw_inst=raw_line, target_dtype=src_dt,
                        ))
                    nid_lo = fresh_id("cvt")
                    add_node(NumNode(
                        id=nid_lo, op=op_kind, dtype=dst_dt, args=(lo_src,),
                        flags=cvt_flags, path_preds=cur_preds, block=cur_block,
                        source_line=lineno, raw_inst=raw_line, target_dtype=dst_dt,
                    ))
                    nid_hi = fresh_id("cvt")
                    add_node(NumNode(
                        id=nid_hi, op=op_kind, dtype=dst_dt, args=(hi_src,),
                        flags=cvt_flags, path_preds=cur_preds, block=cur_block,
                        source_line=lineno, raw_inst=raw_line, target_dtype=dst_dt,
                    ))
                    pack_bw = dst_dt.bitwidth * 2
                    pack_dt = {8: NumType.I8, 16: NumType.I16, 32: NumType.I32, 64: NumType.I64}.get(pack_bw, NumType.I32)
                    pack_id = fresh_id("pack")
                    add_node(NumNode(
                        id=pack_id, op=NumOp.BITCAST, dtype=pack_dt, args=(nid_lo, nid_hi),
                        flags=cvt_flags, path_preds=cur_preds, block=cur_block,
                        source_line=lineno, raw_inst=raw_line, target_dtype=pack_dt,
                    ))
                    bind_reg(dst, pack_id)
                    if dst_dt in (NumType.FP4_E2M1, NumType.FP8_E4M3FN, NumType.FP8_E5M2, NumType.E8M0):
                        outputs.append(nid_hi)
                        outputs.append(nid_lo)
                elif is_x2_src:
                    # Unhandled x2-source shape: fail closed to UNKNOWN
                    unk_id = fresh_id("unk_cvt_x2")
                    add_node(NumNode(
                        id=unk_id, op=NumOp.UNKNOWN, dtype=dst_dt, args=arg_ids,
                        flags=cvt_flags, path_preds=cur_preds, block=cur_block,
                        source_line=lineno, raw_inst=raw_line,
                    ))
                    bind_reg(dst, unk_id)
                elif is_x2_dst and len(arg_ids) >= 2:
                    # W2: PTX `cvt.*x2 d, a, b` converts `a` -> upper lane and `b` -> lower lane.
                    # Emit one CAST/SAT_CAST per distinct lane + little-endian pack (lo=b, hi=a) so neither lane is dropped.
                    nid_hi = fresh_id("cvt")
                    add_node(NumNode(
                        id=nid_hi, op=op_kind, dtype=dst_dt, args=(arg_ids[0],),
                        flags=cvt_flags, path_preds=cur_preds, block=cur_block,
                        source_line=lineno, raw_inst=raw_line, target_dtype=dst_dt,
                    ))
                    if arg_ids[1] == arg_ids[0]:
                        nid_lo = nid_hi
                    else:
                        nid_lo = fresh_id("cvt")
                        add_node(NumNode(
                            id=nid_lo, op=op_kind, dtype=dst_dt, args=(arg_ids[1],),
                            flags=cvt_flags, path_preds=cur_preds, block=cur_block,
                            source_line=lineno, raw_inst=raw_line, target_dtype=dst_dt,
                        ))
                    pack_bw = dst_dt.bitwidth * 2
                    pack_dt = {8: NumType.I8, 16: NumType.I16, 32: NumType.I32, 64: NumType.I64}.get(pack_bw, NumType.I32)
                    pack_id = fresh_id("pack")
                    add_node(NumNode(
                        id=pack_id, op=NumOp.BITCAST, dtype=pack_dt, args=(nid_lo, nid_hi),
                        flags=cvt_flags, path_preds=cur_preds, block=cur_block,
                        source_line=lineno, raw_inst=raw_line, target_dtype=pack_dt,
                    ))
                    bind_reg(dst, pack_id)
                    if dst_dt in (NumType.FP4_E2M1, NumType.FP8_E4M3FN, NumType.FP8_E5M2, NumType.E8M0):
                        outputs.append(nid_hi)
                        if nid_lo != nid_hi:
                            outputs.append(nid_lo)
                else:
                    is_int_round_fp = (
                        not is_x2_dst
                        and not is_x2_src
                        and dst_dt.is_float
                        and src_dt.is_float
                        and dst_dt not in _narrow_dts
                        and src_dt not in _narrow_dts
                        and any(m.lower() in ("rni", "rzi", "rmi", "rpi") for m in mods)
                    )
                    if is_int_round_fp and len(arg_ids) == 1:
                        src_for_rnd = arg_ids[0]
                        if src_dt != dst_dt:
                            cast_id = fresh_id("cvt")
                            add_node(NumNode(
                                id=cast_id, op=NumOp.CAST, dtype=dst_dt, args=(src_for_rnd,),
                                flags=cvt_flags, path_preds=cur_preds, block=cur_block,
                                source_line=lineno, raw_inst=raw_line, target_dtype=dst_dt,
                            ))
                            src_for_rnd = cast_id
                        nid = fresh_id("rint")
                        add_node(NumNode(
                            id=nid, op=NumOp.ROUND_INT, dtype=dst_dt, args=(src_for_rnd,),
                            flags=cvt_flags, path_preds=cur_preds, block=cur_block,
                            source_line=lineno, raw_inst=raw_line,
                        ))
                        bind_reg(dst, nid)
                        continue
                    nid = fresh_id("cvt")
                    add_node(NumNode(
                        id=nid, op=op_kind, dtype=dst_dt, args=arg_ids,
                        flags=cvt_flags, path_preds=cur_preds, block=cur_block,
                        source_line=lineno, raw_inst=raw_line, target_dtype=dst_dt,
                    ))
                    bind_reg(dst, nid)
                    if dst_dt in (NumType.FP4_E2M1, NumType.FP8_E4M3FN, NumType.FP8_E5M2, NumType.E8M0):
                        outputs.append(nid)
            continue

        # Arithmetic / Transcendental / Bitwise instructions
        dt = _ptx_type_to_numtype(mods, NumType.F32)
        op_map_unary = {
            "rcp": NumOp.RCP,
            "sqrt": NumOp.SQRT,
            "rsqrt": NumOp.RSQRT,
            "ex2": NumOp.EXP2,
            "lg2": NumOp.LOG2,
            "sin": NumOp.SIN,
            "cos": NumOp.COS,
            "tanh": NumOp.TANH,
            "abs": NumOp.ABS,
            "neg": NumOp.NEG,
            "not": NumOp.NOT,
        }
        op_map_binary_fp = {
            "add": NumOp.ADD,
            "sub": NumOp.SUB,
            "mul": NumOp.MUL,
            "div": NumOp.DIV,
            "min": NumOp.MIN,
            "max": NumOp.MAX,
        }
        op_map_binary_int = {
            "add": NumOp.IADD,
            "sub": NumOp.ISUB,
            "mul": NumOp.IMUL,
            "div": NumOp.IDIV,
            "shl": NumOp.SHL,
            "shr": NumOp.ASHR if any(m.lower().startswith("s") for m in mods) else NumOp.LSHR,
            "and": NumOp.AND,
            "or": NumOp.OR,
            "xor": NumOp.XOR,
            "min": NumOp.MIN,
            "max": NumOp.MAX,
        }

        if base_op in op_map_unary and len(operands) >= 2:
            dst, src = operands[0], operands[1]
            src_id = resolve_operand(src, dt, lineno, coerce_bits=True)
            nid = fresh_id(base_op)
            add_node(NumNode(
                id=nid, op=op_map_unary[base_op], dtype=dt, args=(src_id,),
                flags=flags, path_preds=cur_preds, block=cur_block,
                source_line=lineno, raw_inst=raw_line,
            ))
            bind_reg(dst, nid)
            continue

        if base_op in ("fma", "mad") and len(operands) >= 4:
            dst = operands[0]
            a_id = resolve_operand(operands[1], dt, lineno, coerce_bits=True)
            b_id = resolve_operand(operands[2], dt, lineno, coerce_bits=True)
            c_id = resolve_operand(operands[3], dt, lineno, coerce_bits=True)
            nid = fresh_id(base_op)
            add_node(NumNode(
                id=nid, op=NumOp.FMA, dtype=dt, args=(a_id, b_id, c_id),
                flags=flags, path_preds=cur_preds, block=cur_block,
                source_line=lineno, raw_inst=raw_line,
            ))
            bind_reg(dst, nid)
            continue

        if base_op in op_map_binary_fp and dt.is_float and len(operands) >= 3:
            dst = operands[0]
            a_id = resolve_operand(operands[1], dt, lineno, coerce_bits=True)
            b_id = resolve_operand(operands[2], dt, lineno, coerce_bits=True)
            nid = fresh_id(base_op)
            add_node(NumNode(
                id=nid, op=op_map_binary_fp[base_op], dtype=dt, args=(a_id, b_id),
                flags=flags, path_preds=cur_preds, block=cur_block,
                source_line=lineno, raw_inst=raw_line,
            ))
            bind_reg(dst, nid)
            continue

        if base_op in op_map_binary_int and len(operands) >= 3:
            dst = operands[0]
            a_id = resolve_operand(operands[1], dt, lineno, coerce_bits=True)
            b_id = resolve_operand(operands[2], dt, lineno, coerce_bits=True)
            nid = fresh_id(base_op)
            add_node(NumNode(
                id=nid, op=op_map_binary_int[base_op], dtype=dt, args=(a_id, b_id),
                flags=flags, path_preds=cur_preds, block=cur_block,
                source_line=lineno, raw_inst=raw_line,
            ))
            bind_reg(dst, nid)
            continue

        # Fail-closed fallback: any unhandled instruction that writes destination register(s)
        # binds them to NumOp.UNKNOWN (never silently skipped or turned into finite INPUT).
        if base_op == "call":
            shared_mem.clear()
            local_mem.clear()
            m_ret = re.match(r"^\(\s*([^)]+)\s*\)\s*,", ops_str)
            if m_ret:
                for rtok in [x.strip() for x in m_ret.group(1).split(",") if x.strip()]:
                    if rtok.startswith("%"):
                        rdt = _reg_base_type(rtok, reg_types)
                        uid = fresh_id("unk_call")
                        add_node(NumNode(
                            id=uid, op=NumOp.UNKNOWN, dtype=rdt,
                            flags=flags, path_preds=cur_preds, block=cur_block,
                            source_line=lineno, raw_inst=raw_line,
                        ))
                        bind_reg(rtok, uid)
            continue

        if base_op not in ("st", "bra", "ret", "exit", "bar", "barrier", "membar", "fence", "prefetch", "nop", "call", "trap", "brkpt", "pmevent", "cp", "red", "discard", "elect") and operands:
            dst_tok = operands[0].strip()
            src_arg_ids = tuple(dict.fromkeys(
                ssa_env[r]
                for op_s in operands[1:]
                for r in _RE_REG_NAMES_ANY.findall(op_s)
                if r in ssa_env
            ))
            if dst_tok.startswith("{") and dst_tok.endswith("}"):
                dst_regs = [x.strip() for x in dst_tok[1:-1].split(",") if x.strip()]
            elif "|" in dst_tok:
                dst_regs = [x.strip() for x in dst_tok.split("|") if x.strip()]
            else:
                dst_regs = [dst_tok]
            for dreg in dst_regs:
                if not dreg.startswith("%"):
                    continue
                if dreg.startswith("%p") or base_op in ("testp", "isspacep"):
                    ddt = NumType.I1
                else:
                    ddt = _ptx_type_to_numtype(mods, _reg_base_type(dreg, reg_types))
                uid = fresh_id(f"unk_{base_op}")
                add_node(NumNode(
                    id=uid, op=NumOp.UNKNOWN, dtype=ddt, args=src_arg_ids,
                    flags=flags, path_preds=cur_preds, block=cur_block,
                    source_line=lineno, raw_inst=raw_line,
                ))
                ssa_env[dreg] = uid
            continue

    fn_meta: Tuple[Tuple[str, str], ...] = (
        ("is_entry", "1" if is_entry else "0"),
        ("entry_param_sig", entry_param_sig),
    )
    return NumFunction(
        name=name,
        backend="ptx",
        target_arch=target_arch,
        nodes=tuple(nodes),
        inputs=tuple(dict.fromkeys(inputs)),
        outputs=tuple(dict.fromkeys(outputs)),
        source_file=source_file,
        ir_sha256=ir_sha256,
        denorms_disabled=False,
        meta=fn_meta,
    )


def parse_ptx(text: str, source_file: str = "<memory>") -> NumModule:
    """Parse PTX text (single kernel or multi-kernel `cuobjdump --dump-ptx` dump) into `NumModule`."""
    ir_hash = sha256_text(text)
    lines = _strip_comments(text)
    target_arch, raw_funcs = _extract_functions_from_lines(lines)
    functions: List[NumFunction] = []
    for fname, body, is_entry, entry_params in raw_funcs:
        fn = _parse_single_ptx_function(
            fname,
            body,
            target_arch,
            source_file,
            ir_hash,
            is_entry=is_entry,
            entry_params=entry_params,
        )
        functions.append(fn)
    return NumModule(
        backend="ptx",
        target_arch=target_arch,
        source_file=source_file,
        ir_sha256=ir_hash,
        functions=tuple(functions),
    )


def parse_ptx_file(path: str) -> NumModule:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    return parse_ptx(text, source_file=str(path))
