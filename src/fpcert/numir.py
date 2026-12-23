"""NumIR: Unified Immutable SSA Numerical IR for GPU/CPU Kernel Verification (v3.0).

All frontends (NVIDIA PTX, Triton MLIR `.ttir`/`.ttgir`, and unified LLVM IR covering
CPU x86/ARM, AMD AMDGCN, and Apple Metal AIR `@air.*`) lower into this single SSA
representation with explicit control-flow guards, FTZ/approx/fast-math flags, and
canonical SHA-256 provenance hashing.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


class NumType(str, Enum):
    F64 = "f64"
    F32 = "f32"
    F16 = "f16"
    BF16 = "bf16"
    FP8_E4M3FN = "fp8_e4m3fn"
    FP8_E4M3FNUZ = "fp8_e4m3fnuz"
    FP8_E5M2 = "fp8_e5m2"
    FP4_E2M1 = "fp4_e2m1"
    E8M0 = "e8m0"
    I64 = "i64"
    I32 = "i32"
    I16 = "i16"
    I8 = "i8"
    I1 = "i1"
    PTR = "ptr"
    UNKNOWN = "unknown"

    @property
    def is_float(self) -> bool:
        return self in (
            NumType.F64,
            NumType.F32,
            NumType.F16,
            NumType.BF16,
            NumType.FP8_E4M3FN,
            NumType.FP8_E4M3FNUZ,
            NumType.FP8_E5M2,
            NumType.FP4_E2M1,
            NumType.E8M0,
        )

    @property
    def is_int(self) -> bool:
        return self in (NumType.I64, NumType.I32, NumType.I16, NumType.I8, NumType.I1)

    @property
    def bitwidth(self) -> int:
        return {
            NumType.F64: 64,
            NumType.F32: 32,
            NumType.F16: 16,
            NumType.BF16: 16,
            NumType.FP8_E4M3FN: 8,
            NumType.FP8_E4M3FNUZ: 8,
            NumType.FP8_E5M2: 8,
            NumType.FP4_E2M1: 4,
            NumType.E8M0: 8,
            NumType.I64: 64,
            NumType.I32: 32,
            NumType.I16: 16,
            NumType.I8: 8,
            NumType.I1: 1,
            NumType.PTR: 64,
            NumType.UNKNOWN: 32,
        }[self]


class NumOp(str, Enum):
    INPUT = "input"
    CONST = "const"
    LOAD = "load"
    STORE = "store"
    BITCAST = "bitcast"
    CAST = "cast"
    SAT_CAST = "sat_cast"
    SPLAT = "splat"
    ADD = "add"
    SUB = "sub"
    MUL = "mul"
    DIV = "div"
    RCP = "rcp"
    FMA = "fma"
    NEG = "neg"
    ABS = "abs"
    MIN = "min"
    MAX = "max"
    SQRT = "sqrt"
    RSQRT = "rsqrt"
    EXP = "exp"
    EXP2 = "exp2"
    LOG = "log"
    LOG2 = "log2"
    LOG1P = "log1p"
    ERF = "erf"
    ERFC = "erfc"
    TANH = "tanh"
    SIN = "sin"
    COS = "cos"
    SIGMOID = "sigmoid"
    SHL = "shl"
    LSHR = "lshr"
    ASHR = "ashr"
    AND = "and"
    OR = "or"
    XOR = "xor"
    IADD = "iadd"
    ISUB = "isub"
    IMUL = "imul"
    IDIV = "idiv"
    CMP_EQ = "cmp_eq"
    CMP_NE = "cmp_ne"
    CMP_LT = "cmp_lt"
    CMP_LE = "cmp_le"
    CMP_GT = "cmp_gt"
    CMP_GE = "cmp_ge"
    CMP_UNO = "cmp_uno"
    CMP_ORD = "cmp_ord"
    ROUND_INT = "round_int"
    TESTP = "testp"
    NOT = "not"
    SELECT = "select"
    PHI = "phi"
    REDUCE_SUM = "reduce_sum"
    REDUCE_MAX = "reduce_max"
    REDUCE_MIN = "reduce_min"
    SHFL = "shfl"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class NumFlags:
    ftz: bool = False
    approx: bool = False
    satfinite: bool = False
    nnan: bool = False
    ninf: bool = False
    nsz: bool = False
    arcp: bool = False
    reassoc: bool = False
    fast: bool = False
    rounding: str = "rn"  # rn, rz, rm, rp
    denorms_disabled: bool = False
    propagate_nan: bool = False
    unsigned: bool = False
    unordered: bool = False
    truncated_cone_input: bool = False

    def to_dict(self) -> Dict[str, object]:
        return {
            "ftz": self.ftz,
            "approx": self.approx,
            "satfinite": self.satfinite,
            "nnan": self.nnan,
            "ninf": self.ninf,
            "nsz": self.nsz,
            "arcp": self.arcp,
            "reassoc": self.reassoc,
            "fast": self.fast,
            "rounding": self.rounding,
            "denorms_disabled": self.denorms_disabled,
            "propagate_nan": self.propagate_nan,
            "unsigned": self.unsigned,
            "unordered": self.unordered,
            "truncated_cone_input": self.truncated_cone_input,
        }


@dataclass(frozen=True)
class PathGuard:
    """Dominating control-flow guard: `pred_id == expected_truth`."""
    pred_id: str
    expected_truth: bool = True


@dataclass(frozen=True)
class NumNode:
    id: str
    op: NumOp
    dtype: NumType
    args: Tuple[str, ...] = ()
    const_val: Optional[float] = None
    const_int: Optional[int] = None
    flags: NumFlags = field(default_factory=NumFlags)
    path_preds: Tuple[PathGuard, ...] = ()
    block: str = "entry"
    source_line: int = 0
    raw_inst: str = ""
    target_dtype: Optional[NumType] = None
    meta: Tuple[Tuple[str, str], ...] = ()

    def meta_dict(self) -> Dict[str, str]:
        return dict(self.meta)

    def to_dict(self) -> Dict[str, object]:
        return {
            "id": self.id,
            "op": self.op.value,
            "dtype": self.dtype.value,
            "args": list(self.args),
            "const_val": self.const_val,
            "const_int": self.const_int,
            "flags": self.flags.to_dict(),
            "path_preds": [
                {"pred_id": g.pred_id, "expected_truth": g.expected_truth}
                for g in self.path_preds
            ],
            "block": self.block,
            "source_line": self.source_line,
            "raw_inst": self.raw_inst,
            "target_dtype": self.target_dtype.value if self.target_dtype else None,
            "meta": dict(self.meta),
        }


@dataclass(frozen=True)
class NumFunction:
    name: str
    backend: str  # ptx, ttir, ttgir, llvm, amdgcn, metal_air
    target_arch: str = "unknown"
    nodes: Tuple[NumNode, ...] = ()
    inputs: Tuple[str, ...] = ()
    outputs: Tuple[str, ...] = ()
    source_file: str = ""
    ir_sha256: str = ""
    denorms_disabled: bool = False
    meta: Tuple[Tuple[str, str], ...] = ()
    is_sliced: bool = False

    def node_map(self) -> Dict[str, NumNode]:
        return {n.id: n for n in self.nodes}

    def canonical_sha256(self) -> str:
        payload = {
            "name": self.name,
            "backend": self.backend,
            "target_arch": self.target_arch,
            "denorms_disabled": self.denorms_disabled,
            "nodes": [
                {
                    "id": n.id,
                    "op": n.op.value,
                    "dtype": n.dtype.value,
                    "args": list(n.args),
                    "const_val": n.const_val,
                    "const_int": n.const_int,
                    "flags": n.flags.to_dict(),
                    "path_preds": [(g.pred_id, g.expected_truth) for g in n.path_preds],
                    "target_dtype": n.target_dtype.value if n.target_dtype else None,
                }
                for n in self.nodes
            ],
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def to_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "backend": self.backend,
            "target_arch": self.target_arch,
            "inputs": list(self.inputs),
            "outputs": list(self.outputs),
            "source_file": self.source_file,
            "ir_sha256": self.ir_sha256,
            "cone_sha256": self.canonical_sha256(),
            "denorms_disabled": self.denorms_disabled,
            "node_count": len(self.nodes),
            "nodes": [n.to_dict() for n in self.nodes],
        }


@dataclass(frozen=True)
class NumModule:
    backend: str
    target_arch: str
    source_file: str
    ir_sha256: str
    functions: Tuple[NumFunction, ...] = ()
    meta: Tuple[Tuple[str, str], ...] = ()

    def get_function(self, name: str) -> Optional[NumFunction]:
        for fn in self.functions:
            if fn.name == name:
                return fn
        return None


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def extract_cone(
    fn: NumFunction,
    root_id: str,
    max_nodes: int = 96,
) -> NumFunction:
    """Extract a self-contained backward SSA cone rooted at `root_id`, preserving path guards."""
    nmap = fn.node_map()
    if root_id not in nmap:
        raise KeyError(f"Root node {root_id!r} not in NumFunction {fn.name!r}")

    visited: Set[str] = set()
    queue: List[str] = [root_id]
    while queue and len(visited) < max_nodes:
        cur = queue.pop(0)
        if cur in visited or cur not in nmap:
            continue
        visited.add(cur)
        node = nmap[cur]
        for a in node.args:
            if a in nmap and a not in visited:
                queue.append(a)
        for g in node.path_preds:
            if g.pred_id in nmap and g.pred_id not in visited:
                queue.append(g.pred_id)

    # Preserve original topological order and replace truncated dependencies with fresh INPUT nodes
    ordered: List[NumNode] = []
    truncated_inputs: Dict[str, NumNode] = {}
    for n in fn.nodes:
        if n.id not in visited:
            continue
        for a in n.args:
            if a not in visited and a in nmap and a not in truncated_inputs:
                orig_a = nmap[a]
                truncated_inputs[a] = NumNode(
                    id=a,
                    op=NumOp.INPUT,
                    dtype=orig_a.dtype,
                    flags=NumFlags(truncated_cone_input=True),
                    block="entry",
                    source_line=orig_a.source_line,
                    raw_inst=f"truncated_cone_input({a})",
                )
        for g in n.path_preds:
            if g.pred_id not in visited and g.pred_id in nmap and g.pred_id not in truncated_inputs:
                orig_g = nmap[g.pred_id]
                truncated_inputs[g.pred_id] = NumNode(
                    id=g.pred_id,
                    op=NumOp.INPUT,
                    dtype=NumType.I1,
                    flags=NumFlags(truncated_cone_input=True),
                    block="entry",
                    source_line=orig_g.source_line,
                    raw_inst=f"truncated_guard_input({g.pred_id})",
                )

    for inp_node in truncated_inputs.values():
        ordered.append(inp_node)
    for n in fn.nodes:
        if n.id in visited:
            ordered.append(n)

    cone_inputs = tuple(n.id for n in ordered if n.op in (NumOp.INPUT, NumOp.LOAD))
    return NumFunction(
        name=f"{fn.name}::cone({root_id})",
        backend=fn.backend,
        target_arch=fn.target_arch,
        nodes=tuple(ordered),
        inputs=cone_inputs,
        outputs=(root_id,),
        source_file=fn.source_file,
        ir_sha256=fn.ir_sha256,
        denorms_disabled=fn.denorms_disabled,
        meta=fn.meta + (("cone_root", root_id),),
        is_sliced=True,
    )


def summarize_ops(fn: NumFunction) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for n in fn.nodes:
        counts[n.op.value] = counts.get(n.op.value, 0) + 1
    return counts
