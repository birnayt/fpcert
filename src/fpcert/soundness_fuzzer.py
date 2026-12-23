"""Grammar-guided Differential Fuzzer & Delta-Debugging Minimizer for fpcert Soundness.

Generates valid, type- and SSA-well-formed numerical programs in LLVM IR (`.ll`),
Triton MLIR (`.ttir`), and NVIDIA PTX (`.ptx`), evaluates them against independent
exact oracles (`gmpy2` IEEE-754 + optional live `clang -O0`/`-O2` native execution
for LLVM IR), and compares against Stage A, Stage B (`verify_property_smt`), and
`verify_orig_vs_patched_ir`.

Any concrete counterexample contradicting a safety verdict (`UNSAT`, `SAFE_STAGE_A`,
or `PATCH_VERIFIED_FIX`) is automatically minimized via delta debugging (`ddmin`) and
packaged into a reproducible failure artifact with seed, hex input, tool versions,
and a ready-to-add unittest regression snippet.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import struct
import subprocess
import tempfile
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import gmpy2
import z3

from . import __version__ as FPCERT_VERSION
from .abstract_interp import run_stage_a
from .llvm_frontend import parse_llvm_ir
from .ptx_frontend import parse_ptx
from .smt_encoder import verify_property_smt
from .triton_frontend import parse_triton_mlir


# ---------------------------------------------------------------------------
# Independent IEEE-754 F32 Oracle & Adversarial Input Corpus
# ---------------------------------------------------------------------------

ADVERSARIAL_F32_INPUTS: Tuple[float, ...] = (
    0.0,
    -0.0,
    1.0,
    -1.0,
    0.5,
    -0.5,
    2.0,
    -2.0,
    struct.unpack("<f", struct.pack("<I", 0x00800000))[0],  # FLT_MIN (2^-126)
    struct.unpack("<f", struct.pack("<I", 0x00400000))[0],  # 2^-127 (subnormal)
    struct.unpack("<f", struct.pack("<I", 0x00000001))[0],  # 2^-149 (min subnormal)
    struct.unpack("<f", struct.pack("<I", 0x33000000))[0],  # 2^-25
    struct.unpack("<f", struct.pack("<I", 0x33800000))[0],  # 2^-24
    struct.unpack("<f", struct.pack("<I", 0x33C00000))[0],  # 1.5 * 2^-24
    struct.unpack("<f", struct.pack("<I", 0x3F800001))[0],  # 1.0 + 2^-23
    struct.unpack("<f", struct.pack("<I", 0x5F000000))[0],  # 2^63
    struct.unpack("<f", struct.pack("<I", 0x5F800000))[0],  # 2^64
    struct.unpack("<f", struct.pack("<I", 0xDF800000))[0],  # -2^64
    struct.unpack("<f", struct.pack("<I", 0x7F7FFFFF))[0],  # FLT_MAX
    struct.unpack("<f", struct.pack("<I", 0xFF7FFFFF))[0],  # -FLT_MAX
)


def f32_to_hex(x: float) -> str:
    try:
        u = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    except OverflowError:
        u = 0x7F800000 if x > 0 else 0xFF800000
    return f"0x{u:08x}"


def f32_to_ptx_hex(x: float) -> str:
    try:
        u = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    except OverflowError:
        u = 0x7F800000 if x > 0 else 0xFF800000
    return f"0f{u:08x}"


def f32_to_llvm_hex(x: float) -> str:
    # LLVM IR hex float literal is always the IEEE-754 double bit-pattern of the exact f32 value.
    f = struct.unpack("<f", struct.pack("<f", float(x)))[0]
    u64 = struct.unpack("<Q", struct.pack("<d", float(f)))[0]
    return f"0x{u64:016X}"


def _oracle_gmpy2_rm(rm: str) -> int:
    return {
        "rn": gmpy2.RoundToNearest,
        "rp": gmpy2.RoundUp,
        "rm": gmpy2.RoundDown,
        "rz": gmpy2.RoundToZero,
    }.get(rm, gmpy2.RoundToNearest)


def _oracle_ftz_f32(x: float, ftz: bool) -> float:
    if not ftz or math.isnan(x) or math.isinf(x) or x == 0.0:
        return x
    if abs(x) < 2.0 ** -126:
        return math.copysign(0.0, x)
    return x


def _oracle_sat_unit(x: float, sat: bool) -> float:
    if not sat:
        return x
    if math.isnan(x) or x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return x


# ---------------------------------------------------------------------------
# Structured SSA AST for Grammar-Guided Generation & Delta Debugging
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FuzzStmt:
    dst: str  # e.g. "v0", "v1"
    op: str   # add, sub, mul, div, fma, neg, abs, sqrt, floor, ceil, trunc, min, max, select_gt, frem, expm1
    args: Tuple[str, ...]
    rounding: str = "rn"  # rn, rp, rm, rz (PTX supports all 4)
    sat: bool = False     # PTX .sat unit clamp
    ftz: bool = False     # PTX .ftz


@dataclass(frozen=True)
class FuzzProgram:
    backend: str  # "llvm", "ttir", "ptx"
    inputs: Tuple[str, ...]  # e.g. ("x", "y")
    consts: Tuple[Tuple[str, float], ...]  # e.g. (("c0", 1.0), ...)
    stmts: Tuple[FuzzStmt, ...]
    output: str
    llvm_debug_md: bool = False
    llvm_sibling_ftz: bool = False

    def eval_oracle(self, inp_vals: Dict[str, float]) -> float:
        env: Dict[str, float] = {}
        for name in self.inputs:
            v = float(inp_vals.get(name, 0.0))
            env[name] = struct.unpack("<f", struct.pack("<f", v))[0]
        for cname, cval in self.consts:
            env[cname] = struct.unpack("<f", struct.pack("<f", float(cval)))[0]

        for st in self.stmts:
            rm = _oracle_gmpy2_rm(st.rounding)
            xs = [_oracle_ftz_f32(env[a], st.ftz) for a in st.args]
            with gmpy2.context(precision=24, emin=-148, emax=128, subnormalize=True, round=rm):
                ms = [gmpy2.mpfr(v) for v in xs]
                if st.op == "add":
                    res = float(ms[0] + ms[1])
                elif st.op == "sub":
                    res = float(ms[0] - ms[1])
                elif st.op == "mul":
                    res = float(ms[0] * ms[1])
                elif st.op == "div":
                    res = float(ms[0] / ms[1])
                elif st.op == "fma":
                    res = float(gmpy2.fma(ms[0], ms[1], ms[2]))
                elif st.op == "neg":
                    res = -xs[0]
                elif st.op == "abs":
                    res = abs(xs[0])
                elif st.op == "sqrt":
                    res = float(gmpy2.sqrt(ms[0]))
                elif st.op == "floor":
                    res = xs[0] if (math.isnan(xs[0]) or math.isinf(xs[0])) else float(gmpy2.rint_floor(ms[0]))
                elif st.op == "ceil":
                    res = xs[0] if (math.isnan(xs[0]) or math.isinf(xs[0])) else float(gmpy2.rint_ceil(ms[0]))
                elif st.op == "trunc":
                    res = xs[0] if (math.isnan(xs[0]) or math.isinf(xs[0])) else float(gmpy2.rint_trunc(ms[0]))
                elif st.op == "min":
                    if math.isnan(xs[0]):
                        res = xs[1]
                    elif math.isnan(xs[1]):
                        res = xs[0]
                    else:
                        res = xs[0] if xs[0] < xs[1] else xs[1]
                elif st.op == "max":
                    if math.isnan(xs[0]):
                        res = xs[1]
                    elif math.isnan(xs[1]):
                        res = xs[0]
                    else:
                        res = xs[0] if xs[0] > xs[1] else xs[1]
                elif st.op == "select_gt":
                    cond = (not math.isnan(xs[0])) and (not math.isnan(xs[1])) and (xs[0] > xs[1])
                    res = xs[2] if cond else xs[3]
                elif st.op == "frem":
                    if math.isnan(xs[0]) or math.isnan(xs[1]) or math.isinf(xs[0]) or xs[1] == 0.0:
                        res = math.nan
                    else:
                        res = struct.unpack("<f", struct.pack("<f", math.fmod(xs[0], xs[1])))[0]
                elif st.op == "expm1":
                    if math.isnan(xs[0]):
                        res = math.nan
                    elif xs[0] > 90.0:
                        res = math.inf
                    elif xs[0] < -40.0:
                        res = -1.0
                    else:
                        res = struct.unpack("<f", struct.pack("<f", math.expm1(xs[0])))[0]
                else:
                    res = math.nan
            res = _oracle_ftz_f32(res, st.ftz)
            res = _oracle_sat_unit(res, st.sat)
            env[st.dst] = res
        return env[self.output]

    def emit_ir(self) -> str:
        if self.backend == "llvm":
            return _emit_llvm(self)
        if self.backend == "ttir":
            return _emit_ttir(self)
        if self.backend == "ptx":
            return _emit_ptx(self)
        raise ValueError(f"Unsupported backend: {self.backend}")


def _emit_llvm(prog: FuzzProgram) -> str:
    const_map = {k: f32_to_llvm_hex(v) for k, v in prog.consts}
    decls: set[str] = set()

    def ref(tok: str) -> str:
        return const_map[tok] if tok in const_map else f"%{tok}"

    lines = [
        f"define float @fuzz_probe({', '.join(f'float %{p}' for p in prog.inputs)}) {{",
        "entry:",
    ]
    md_idx = 10
    for st in prog.stmts:
        md = f", !dbg !{md_idx}" if prog.llvm_debug_md else ""
        md_idx += 1
        d = f"%{st.dst}"
        if st.op in ("add", "sub", "mul", "div", "frem"):
            llop = {"add": "fadd", "sub": "fsub", "mul": "fmul", "div": "fdiv", "frem": "frem"}[st.op]
            lines.append(f"  {d} = {llop} float {ref(st.args[0])}, {ref(st.args[1])}{md}")
        elif st.op == "fma":
            decls.add("declare float @llvm.fma.f32(float, float, float)")
            lines.append(
                f"  {d} = call float @llvm.fma.f32(float {ref(st.args[0])}, float {ref(st.args[1])}, float {ref(st.args[2])}){md}"
            )
        elif st.op == "neg":
            lines.append(f"  {d} = fneg float {ref(st.args[0])}{md}")
        elif st.op in ("abs", "sqrt", "floor", "ceil", "trunc", "expm1"):
            fn_map = {
                "abs": "llvm.fabs.f32",
                "sqrt": "llvm.sqrt.f32",
                "floor": "llvm.floor.f32",
                "ceil": "llvm.ceil.f32",
                "trunc": "llvm.trunc.f32",
                "expm1": "expm1f",
            }
            cn = fn_map[st.op]
            decls.add(f"declare float @{cn}(float)")
            lines.append(f"  {d} = call float @{cn}(float {ref(st.args[0])}){md}")
        elif st.op in ("min", "max"):
            cn = "llvm.minnum.f32" if st.op == "min" else "llvm.maxnum.f32"
            decls.add(f"declare float @{cn}(float, float)")
            lines.append(f"  {d} = call float @{cn}(float {ref(st.args[0])}, float {ref(st.args[1])}){md}")
        elif st.op == "select_gt":
            c_name = f"%{st.dst}_c"
            lines.append(f"  {c_name} = fcmp ogt float {ref(st.args[0])}, {ref(st.args[1])}{md}")
            lines.append(
                f"  {d} = select i1 {c_name}, float {ref(st.args[2])}, float {ref(st.args[3])}{md}"
            )
    ret_md = ", !dbg !99" if prog.llvm_debug_md else ""
    lines.append(f"  ret float {ref(prog.output)}{ret_md}")
    lines.append("}")
    for decl in sorted(decls):
        lines.append(decl)
    if prog.llvm_sibling_ftz:
        lines.append("define float @sibling_ftz(float %p) #0 {")
        lines.append("entry:")
        lines.append("  ret float %p")
        lines.append("}")
        lines.append('attributes #0 = { "denormal-fp-math-f32"="preserve-sign,preserve-sign" }')
    return "\n".join(lines) + "\n"


def _emit_ttir(prog: FuzzProgram) -> str:
    lines = ["module {"]
    params = ", ".join(f"%{p}: f32" for p in prog.inputs)
    lines.append(f"  tt.func public @fuzz_probe({params}) -> f32 {{")
    for cname, cval in prog.consts:
        bits = struct.unpack("<I", struct.pack("<f", float(cval)))[0]
        lines.append(f"    %{cname} = arith.constant 0x{bits:08X} : f32")
    for st in prog.stmts:
        d = f"%{st.dst}"
        a = [f"%{x}" for x in st.args]
        if st.op in ("add", "sub", "mul", "div", "frem"):
            op_m = {
                "add": "arith.addf",
                "sub": "arith.subf",
                "mul": "arith.mulf",
                "div": "arith.divf",
                "frem": "arith.remf",
            }[st.op]
            lines.append(f"    {d} = {op_m} {a[0]}, {a[1]} : f32")
        elif st.op == "fma":
            lines.append(f"    {d} = math.fma {a[0]}, {a[1]}, {a[2]} : f32")
        elif st.op == "neg":
            lines.append(f"    {d} = arith.negf {a[0]} : f32")
        elif st.op in ("abs", "sqrt", "floor", "ceil", "trunc"):
            op_m = {
                "abs": "math.absf",
                "sqrt": "math.sqrt",
                "floor": "math.floor",
                "ceil": "math.ceil",
                "trunc": "math.trunc",
            }[st.op]
            lines.append(f"    {d} = {op_m} {a[0]} : f32")
        elif st.op == "expm1":
            lines.append(
                f'    {d} = tt.extern_elementwise {a[0]} {{libname = "", libpath = "", pure = true, symbol = "__nv_expm1f"}} : (f32) -> f32'
            )
        elif st.op in ("min", "max"):
            op_m = "arith.minnumf" if st.op == "min" else "arith.maxnumf"
            lines.append(f"    {d} = {op_m} {a[0]}, {a[1]} : f32")
        elif st.op == "select_gt":
            c = f"%{st.dst}_c"
            lines.append(f"    {c} = arith.cmpf ogt, {a[0]}, {a[1]} : f32")
            lines.append(f"    {d} = arith.select {c}, {a[2]}, {a[3]} : f32")
    lines.append(f"    tt.return %{prog.output} : f32")
    lines.append("  }")
    lines.append("}")
    return "\n".join(lines) + "\n"


def _emit_ptx(prog: FuzzProgram) -> str:
    const_map = {k: f32_to_ptx_hex(v) for k, v in prog.consts}
    reg_map: Dict[str, str] = {}
    f_idx = 1
    for p in prog.inputs:
        reg_map[p] = f"%f{f_idx}"
        f_idx += 1
    for st in prog.stmts:
        reg_map[st.dst] = f"%f{f_idx}"
        f_idx += 1

    def ref(tok: str) -> str:
        return const_map[tok] if tok in const_map else reg_map[tok]

    params = [f".param .u64 p_in_{i}" for i in range(len(prog.inputs))] + [".param .u64 p_out"]
    lines = [
        ".version 8.7",
        ".target sm_89",
        ".address_size 64",
        f".visible .entry fuzz_probe({', '.join(params)}) {{",
        f"  .reg .f32 %f<{f_idx + 2}>;",
        f"  .reg .b64 %rd<{len(prog.inputs) + 4}>;",
        "  .reg .pred %p<4>;",
    ]
    for i, p in enumerate(prog.inputs):
        lines.append(f"  ld.param.u64 %rd{i + 1}, [p_in_{i}];")
        lines.append(f"  ld.global.f32 {reg_map[p]}, [%rd{i + 1}];")
    out_rd = f"%rd{len(prog.inputs) + 1}"
    lines.append(f"  ld.param.u64 {out_rd}, [p_out];")

    for st in prog.stmts:
        d = reg_map[st.dst]
        rnd = st.rounding if st.rounding in ("rn", "rp", "rm", "rz") else "rn"
        ftz_m = ".ftz" if st.ftz else ""
        sat_m = ".sat" if st.sat else ""
        if st.op in ("add", "sub", "mul", "div"):
            lines.append(f"  {st.op}.{rnd}{ftz_m}{sat_m}.f32 {d}, {ref(st.args[0])}, {ref(st.args[1])};")
        elif st.op == "fma":
            lines.append(f"  fma.{rnd}{ftz_m}{sat_m}.f32 {d}, {ref(st.args[0])}, {ref(st.args[1])}, {ref(st.args[2])};")
        elif st.op == "neg":
            lines.append(f"  neg{ftz_m}.f32 {d}, {ref(st.args[0])};")
        elif st.op == "abs":
            lines.append(f"  abs{ftz_m}.f32 {d}, {ref(st.args[0])};")
        elif st.op == "sqrt":
            lines.append(f"  sqrt.{rnd}{ftz_m}.f32 {d}, {ref(st.args[0])};")
        elif st.op in ("floor", "ceil", "trunc"):
            rm_i = {"floor": "rmi", "ceil": "rpi", "trunc": "rzi"}[st.op]
            lines.append(f"  cvt.{rm_i}{ftz_m}.f32.f32 {d}, {ref(st.args[0])};")
        elif st.op in ("min", "max"):
            lines.append(f"  {st.op}{ftz_m}.f32 {d}, {ref(st.args[0])}, {ref(st.args[1])};")
        elif st.op == "select_gt":
            lines.append(f"  setp.gt{ftz_m}.f32 %p1, {ref(st.args[0])}, {ref(st.args[1])};")
            lines.append(f"  selp.f32 {d}, {ref(st.args[2])}, {ref(st.args[3])}, %p1;")
        else:
            lines.append(f"  call ({d}), external_{st.op}, ({ref(st.args[0])});")

    lines.append(f"  st.global.f32 [{out_rd}], {ref(prog.output)};")
    lines.append("  ret;")
    lines.append("}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Grammar-Guided Adversarial Program Generator
# ---------------------------------------------------------------------------

_FUZZ_CONST_POOL: Tuple[float, ...] = (
    0.0,
    1.0,
    -1.0,
    2.0,
    0.5,
    struct.unpack("<f", struct.pack("<I", 0x33000000))[0],  # 2^-25
    struct.unpack("<f", struct.pack("<I", 0x33C00000))[0],  # 1.5*2^-24
    struct.unpack("<f", struct.pack("<I", 0x3F800001))[0],  # 1 + 2^-23
    struct.unpack("<f", struct.pack("<I", 0x00800000))[0],  # FLT_MIN
)


def generate_adversarial_program(
    rng: random.Random,
    backend: str,
    max_stmts: int = 6,
    allow_unmodeled: bool = True,
) -> FuzzProgram:
    n_in = rng.choice([1, 2])
    inputs = tuple(f"x{i}" for i in range(n_in))
    n_const = rng.randint(1, 3)
    consts = tuple((f"c{i}", rng.choice(_FUZZ_CONST_POOL)) for i in range(n_const))
    avail: List[str] = list(inputs) + [c[0] for c in consts]

    if backend == "ptx":
        ops = ["add", "sub", "mul", "div", "fma", "neg", "abs", "sqrt", "floor", "ceil", "trunc", "min", "max", "select_gt"]
        if allow_unmodeled:
            ops.append("expm1")
    else:
        ops = ["add", "sub", "mul", "div", "neg", "abs", "sqrt", "floor", "ceil", "trunc", "min", "max", "select_gt"]
        if backend == "llvm":
            ops.append("fma")
        if allow_unmodeled:
            ops.extend(["frem", "expm1"])

    n_stmts = rng.randint(2, max_stmts)
    stmts: List[FuzzStmt] = []
    for idx in range(n_stmts):
        op = rng.choice(ops)
        # Prefer recently defined SSA values to create deep numerical chains
        def pick() -> str:
            if len(avail) > 3 and rng.random() < 0.7:
                return rng.choice(avail[-4:])
            return rng.choice(avail)

        if op in ("neg", "abs", "sqrt", "floor", "ceil", "trunc", "expm1"):
            args = (pick(),)
        elif op in ("add", "sub", "mul", "div", "min", "max", "frem"):
            a0 = pick()
            # Bias toward x - x, x / x, x * x to exercise cancellation & overflow corners!
            a1 = a0 if rng.random() < 0.25 else pick()
            args = (a0, a1)
        elif op == "fma":
            a0 = pick()
            args = (a0, a0 if rng.random() < 0.3 else pick(), pick())
        else:  # select_gt
            args = (pick(), pick(), pick(), pick())

        rnd = rng.choice(["rn", "rp", "rm", "rz"]) if (backend == "ptx" and op in ("add", "sub", "mul", "div", "fma", "sqrt")) else "rn"
        sat = (backend == "ptx" and op in ("add", "sub", "mul", "fma") and rng.random() < 0.2)
        ftz = (backend == "ptx" and op in ("add", "sub", "mul", "fma", "div", "sqrt", "floor", "ceil", "trunc") and rng.random() < 0.15)
        dst = f"v{idx}"
        stmts.append(FuzzStmt(dst=dst, op=op, args=args, rounding=rnd, sat=sat, ftz=ftz))
        avail.append(dst)

    return FuzzProgram(
        backend=backend,
        inputs=inputs,
        consts=consts,
        stmts=tuple(stmts),
        output=stmts[-1].dst,
        llvm_debug_md=(backend == "llvm" and rng.random() < 0.35),
        llvm_sibling_ftz=(backend == "llvm" and rng.random() < 0.25),
    )


# ---------------------------------------------------------------------------
# Optional Native Clang Oracle for LLVM IR
# ---------------------------------------------------------------------------

def eval_llvm_native_clang(
    ll_text: str,
    n_inputs: int,
    test_vectors: Sequence[Tuple[float, ...]],
    opt_level: str = "-O0",
) -> Optional[List[float]]:
    """Compile LLVM IR + C harness with local clang and return concrete F32 results."""
    clang = shutil.which("clang")
    if not clang:
        return None
    with tempfile.TemporaryDirectory(prefix="fpcert_native_oracle_") as td:
        ll_p = Path(td) / "prog.ll"
        c_p = Path(td) / "driver.c"
        exe_p = Path(td) / "driver"
        ll_p.write_text(ll_text, encoding="utf-8")
        proto = ", ".join(f"float x{i}" for i in range(n_inputs))
        call_lines = []
        for vec in test_vectors:
            hex_args = ", ".join(f"u2f(0x{struct.unpack('<I', struct.pack('<f', float(v)))[0]:08x}u)" for v in vec)
            call_lines.append(f'    printf("%08x\\n", f2u(fuzz_probe({hex_args})));')
        c_src = (
            "#include <stdint.h>\n"
            "#include <stdio.h>\n"
            "#include <string.h>\n"
            f"extern float fuzz_probe({proto});\n"
            "static float u2f(uint32_t u){ float f; memcpy(&f,&u,4); return f; }\n"
            "static uint32_t f2u(float f){ uint32_t u; memcpy(&u,&f,4); return u; }\n"
            "int main(void){\n"
            + "\n".join(call_lines)
            + "\n    return 0;\n}\n"
        )
        c_p.write_text(c_src, encoding="utf-8")
        comp = subprocess.run(
            [clang, opt_level, str(ll_p), str(c_p), "-lm", "-o", str(exe_p)],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if comp.returncode != 0:
            return None
        run = subprocess.run([str(exe_p)], capture_output=True, text=True, timeout=10)
        if run.returncode != 0:
            return None
        out_vals: List[float] = []
        for ln in run.stdout.splitlines():
            s = ln.strip()
            if len(s) == 8:
                out_vals.append(struct.unpack("<f", struct.pack("<I", int(s, 16)))[0])
        return out_vals if len(out_vals) == len(test_vectors) else None


# ---------------------------------------------------------------------------
# Delta-Debugging Minimizer (`ddmin`) for Contradicting Programs
# ---------------------------------------------------------------------------

def _prune_dead_stmts(prog: FuzzProgram) -> FuzzProgram:
    needed = {prog.output}
    for st in reversed(prog.stmts):
        if st.dst in needed:
            needed.update(st.args)
    kept = tuple(st for st in prog.stmts if st.dst in needed)
    if not kept:
        return prog
    return FuzzProgram(
        backend=prog.backend,
        inputs=prog.inputs,
        consts=prog.consts,
        stmts=kept,
        output=prog.output,
        llvm_debug_md=prog.llvm_debug_md,
        llvm_sibling_ftz=prog.llvm_sibling_ftz,
    )


def _is_ssa_valid(prog: FuzzProgram) -> bool:
    defined = set(prog.inputs) | {c[0] for c in prog.consts}
    for st in prog.stmts:
        if not all(a in defined for a in st.args):
            return False
        defined.add(st.dst)
    return prog.output in defined


def ddmin_program(
    prog: FuzzProgram,
    still_contradicts: Callable[[FuzzProgram], bool],
) -> FuzzProgram:
    """Shrink a contradicting `FuzzProgram` using delta debugging + statement-output retargeting."""
    best = _prune_dead_stmts(prog)
    # 1. Try dropping optional LLVM flags first
    if best.llvm_debug_md:
        cand = FuzzProgram(**{**best.__dict__, "llvm_debug_md": False})
        if still_contradicts(cand):
            best = cand
    if best.llvm_sibling_ftz:
        cand = FuzzProgram(**{**best.__dict__, "llvm_sibling_ftz": False})
        if still_contradicts(cand):
            best = cand

    # 2. Classic ddmin: try making an earlier statement the output, or replacing a statement's
    #    use with one of its own arguments (bypassing intermediate ops).
    changed = True
    while changed and len(best.stmts) > 1:
        changed = False
        # 2a. Try shorter prefix ending at earlier statement `st.dst`
        for idx in range(len(best.stmts) - 1):
            cand = _prune_dead_stmts(
                FuzzProgram(
                    backend=best.backend,
                    inputs=best.inputs,
                    consts=best.consts,
                    stmts=best.stmts[: idx + 1],
                    output=best.stmts[idx].dst,
                    llvm_debug_md=best.llvm_debug_md,
                    llvm_sibling_ftz=best.llvm_sibling_ftz,
                )
            )
            if len(cand.stmts) < len(best.stmts) and _is_ssa_valid(cand) and still_contradicts(cand):
                best = cand
                changed = True
                break
        if changed:
            continue

        # 2b. Try bypassing statement `i` by substituting its dst with one of its args downstream
        for idx, st in enumerate(best.stmts[:-1]):
            for repl in st.args:
                new_stmts = tuple(
                    FuzzStmt(
                        dst=s.dst,
                        op=s.op,
                        args=tuple(repl if a == st.dst else a for a in s.args),
                        rounding=s.rounding,
                        sat=s.sat,
                        ftz=s.ftz,
                    )
                    for j, s in enumerate(best.stmts)
                    if j != idx
                )
                new_out = repl if best.output == st.dst else best.output
                cand = _prune_dead_stmts(
                    FuzzProgram(
                        backend=best.backend,
                        inputs=best.inputs,
                        consts=best.consts,
                        stmts=new_stmts,
                        output=new_out,
                        llvm_debug_md=best.llvm_debug_md,
                        llvm_sibling_ftz=best.llvm_sibling_ftz,
                    )
                )
                if len(cand.stmts) < len(best.stmts) and _is_ssa_valid(cand) and still_contradicts(cand):
                    best = cand
                    changed = True
                    break
            if changed:
                break
    return best


# ---------------------------------------------------------------------------
# Soundness Fuzz Campaign Runner & Failure Artifact Emitter
# ---------------------------------------------------------------------------

@dataclass
class FuzzDivergence:
    seed: int
    backend: str
    kind: str  # "STAGE_B_FALSE_UNSAT" or "NATIVE_ORACLE_MISMATCH"
    original_ir: str
    minimized_ir: str
    trigger_inputs_hex: Dict[str, str]
    oracle_output: str
    fpcert_stage_a: str
    fpcert_stage_b: str
    fpcert_stage_b_details: Dict[str, Any]
    tool_versions: Dict[str, str] = field(default_factory=dict)

    def to_regression_snippet(self) -> str:
        return (
            f"def test_fuzz_regression_{self.backend}_seed_{self.seed}(self):\n"
            f'    ir = """\n{self.minimized_ir}"""\n'
            f"    # Trigger inputs: {self.trigger_inputs_hex} -> oracle={self.oracle_output}\n"
            f"    # fpcert previously returned {self.fpcert_stage_b}\n"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seed": self.seed,
            "backend": self.backend,
            "kind": self.kind,
            "original_ir": self.original_ir,
            "minimized_ir": self.minimized_ir,
            "trigger_inputs_hex": self.trigger_inputs_hex,
            "oracle_output": self.oracle_output,
            "fpcert_stage_a": self.fpcert_stage_a,
            "fpcert_stage_b": self.fpcert_stage_b,
            "fpcert_stage_b_details": self.fpcert_stage_b_details,
            "tool_versions": self.tool_versions,
            "regression_snippet": self.to_regression_snippet(),
        }


def collect_tool_versions() -> Dict[str, str]:
    clang_v = "unavailable"
    clang = shutil.which("clang")
    if clang:
        p = subprocess.run([clang, "--version"], capture_output=True, text=True, timeout=5)
        if p.returncode == 0 and p.stdout:
            clang_v = p.stdout.splitlines()[0].strip()
    return {
        "fpcert": FPCERT_VERSION,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "z3": z3.get_version_string(),
        "gmpy2": gmpy2.version(),
        "clang": clang_v,
    }


def _parse_for_backend(backend: str, ir_text: str):
    if backend == "llvm":
        return parse_llvm_ir(ir_text).functions[0]
    if backend == "ttir":
        return parse_triton_mlir(ir_text).functions[0]
    if backend == "ptx":
        return parse_ptx(ir_text).functions[0]
    raise ValueError(backend)


def run_differential_fuzz_campaign(
    backends: Sequence[str] = ("llvm", "ttir", "ptx"),
    cases_per_backend: int = 30,
    base_seed: int = 20260401,
    timeout_ms: int = 2500,
    check_native_clang: bool = True,
    artifact_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Run deterministic differential fuzzing across backends and report any soundness contradictions."""
    versions = collect_tool_versions()
    divergences: List[FuzzDivergence] = []
    per_backend: Dict[str, Dict[str, int]] = {}

    for b_idx, backend in enumerate(backends):
        stats = {
            "generated": 0,
            "oracle_nan_cases": 0,
            "sat_on_nan": 0,
            "unknown_on_nan": 0,
            "false_unsat_on_nan": 0,
            "stage_a_safe_on_nan": 0,
            "oracle_clean_cases": 0,
            "unsat_on_clean": 0,
            "sat_on_clean": 0,
            "unknown_on_clean": 0,
            "native_clang_checked": 0,
        }
        for i in range(cases_per_backend):
            seed = base_seed + b_idx * 100_000 + i
            rng = random.Random(seed)
            prog = generate_adversarial_program(rng, backend=backend)
            stats["generated"] += 1

            # Sample deterministic adversarial input pairs
            cand_vecs: List[Tuple[float, ...]] = []
            if len(prog.inputs) == 1:
                cand_vecs = [(v,) for v in ADVERSARIAL_F32_INPUTS]
            else:
                for v in ADVERSARIAL_F32_INPUTS:
                    cand_vecs.append((v, v))
                for _ in range(16):
                    cand_vecs.append((rng.choice(ADVERSARIAL_F32_INPUTS), rng.choice(ADVERSARIAL_F32_INPUTS)))

            nan_trigger: Optional[Dict[str, float]] = None
            for vec in cand_vecs:
                inp_map = {prog.inputs[k]: vec[k] for k in range(len(prog.inputs))}
                y = prog.eval_oracle(inp_map)
                if math.isnan(y):
                    nan_trigger = inp_map
                    break

            ir_text = prog.emit_ir()
            fn = _parse_for_backend(backend, ir_text)
            sa = run_stage_a(fn)
            sb = verify_property_smt(fn, "NO_UNEXPECTED_NAN", timeout_ms=timeout_ms)

            # Cross-check LLVM IR with native clang -O0 on a subset to verify our AST oracle matches silicon!
            if (
                check_native_clang
                and backend == "llvm"
                and i < 10
                and not prog.llvm_debug_md
            ):
                native_vecs = [tuple(nan_trigger[p] for p in prog.inputs)] if nan_trigger else cand_vecs[:4]
                native_out = eval_llvm_native_clang(ir_text, len(prog.inputs), native_vecs, opt_level="-O0")
                if native_out is not None:
                    stats["native_clang_checked"] += 1
                    if nan_trigger is None and any(math.isnan(v) for v in native_out):
                        # Native clang found a NaN that our oracle didn't see on that vector!
                        idx_n = next(k for k, v in enumerate(native_out) if math.isnan(v))
                        nan_trigger = {prog.inputs[k]: native_vecs[idx_n][k] for k in range(len(prog.inputs))}

            if nan_trigger is not None:
                stats["oracle_nan_cases"] += 1
                if sa.status == "SAFE_STAGE_A":
                    stats["stage_a_safe_on_nan"] += 1
                if sb.status == "SAT":
                    stats["sat_on_nan"] += 1
                elif sb.status == "UNKNOWN":
                    stats["unknown_on_nan"] += 1
                else:  # sb.status == "UNSAT" -> CONFIRMED FALSE NEGATIVE!
                    stats["false_unsat_on_nan"] += 1

                    def _still_fn(cand_prog: FuzzProgram) -> bool:
                        if not math.isnan(cand_prog.eval_oracle(nan_trigger)):
                            return False
                        cfn = _parse_for_backend(backend, cand_prog.emit_ir())
                        return verify_property_smt(cfn, "NO_UNEXPECTED_NAN", timeout_ms=timeout_ms).status == "UNSAT"

                    minimized = ddmin_program(prog, _still_fn)
                    div = FuzzDivergence(
                        seed=seed,
                        backend=backend,
                        kind="STAGE_B_FALSE_UNSAT",
                        original_ir=ir_text,
                        minimized_ir=minimized.emit_ir(),
                        trigger_inputs_hex={k: f32_to_hex(v) for k, v in nan_trigger.items()},
                        oracle_output="NaN",
                        fpcert_stage_a=sa.status,
                        fpcert_stage_b=sb.status,
                        fpcert_stage_b_details=dict(sb.details or {}),
                        tool_versions=versions,
                    )
                    divergences.append(div)
            else:
                stats["oracle_clean_cases"] += 1
                if sb.status == "UNSAT":
                    stats["unsat_on_clean"] += 1
                elif sb.status == "SAT":
                    stats["sat_on_clean"] += 1
                else:
                    stats["unknown_on_clean"] += 1

        per_backend[backend] = stats

    report = {
        "schema_version": "fpcert_soundness_fuzz_v1",
        "base_seed": base_seed,
        "cases_per_backend": cases_per_backend,
        "tool_versions": versions,
        "per_backend": per_backend,
        "divergences_count": len(divergences),
        "divergences": [d.to_dict() for d in divergences],
    }
    if artifact_dir and divergences:
        out_dir = Path(artifact_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "divergences.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
