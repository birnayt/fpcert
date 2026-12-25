"""Permanent Adversarial Soundness Test Suite for fpcert (Phases 1, 3, 4, 5).

Covers:
  - Phase 1: Full regression matrix for confirmed false negatives (expm1f / __nv_expm1f,
    per-function LLVM FTZ isolation, non-splat LLVM vector constants, PTX rounding modes
    rn/rp/rm/rz, PTX float .sat clamping, ROUND_INT floor/ceil/trunc/cvt.r*i, PTX testp,
    Stage A overflow/rounding/domain-NaN/unmodeled fail-closed, and TTIR vs NVPTX FP-fusion
    divergence) alongside positive truly-safe controls.
  - Phase 3: Deterministic seeded differential fuzzing across LLVM, TTIR, and PTX with
    independent gmpy2 IEEE-754 + live clang -O0 oracles, plus delta-debugging (ddmin) test.
  - Phase 4: Metamorphic testing (debug metadata, SSA/label renaming, independent-op
    reordering, dead code & dead FTZ sibling function, basic-block split/merge,
    br+phi <-> select, vectorize/scalarize, clang -O0/-O1/-O2/-g, TTIR vs PTX).
  - Phase 5: Mutation testing (10 fault-injection classes on verified clean kernels across
    LLVM, TTIR, and PTX, asserting zero false UNSAT and zero false PATCH_VERIFIED_FIX).
"""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fpcert.abstract_interp import run_stage_a
from fpcert.certificate_bundle import (
    ALL_KNOWN_SAFETY_PROPERTIES,
    ALL_SAFETY_PROPERTIES,
    OPTIONAL_SAFETY_PROPERTIES,
    verify_orig_vs_patched_ir,
)
from fpcert.cli import main as cli_main
from fpcert.llvm_frontend import parse_llvm_ir, parse_llvm_ir_file
from fpcert.numir import NumOp, NumType
from fpcert.ptx_frontend import parse_ptx
from fpcert.smt_encoder import verify_property_smt
from fpcert.soundness_fuzzer import (
    FuzzProgram,
    FuzzStmt,
    ddmin_program,
    run_differential_fuzz_campaign,
)
from fpcert.triton_frontend import parse_triton_mlir


class TestPhase1SoundnessRegressions(unittest.TestCase):
    def test_expm1_never_misclassified_as_exp_in_llvm_and_triton(self):
        ll_ctrl = """
define float @probe(float %x) {
entry:
  %d = fsub float %x, %x
  %bad = fdiv float %d, %d
  ret float %bad
}
"""
        ll_expm1 = """
define float @probe(float %x) {
entry:
  %z = fsub float %x, %x
  %v = call float @expm1f(float %z)
  %y = fdiv float %z, %v
  ret float %y
}
declare float @expm1f(float)
"""
        fn_ctrl = parse_llvm_ir(ll_ctrl).functions[0]
        fn_expm1 = parse_llvm_ir(ll_expm1).functions[0]
        self.assertTrue(any(n.op == NumOp.UNKNOWN for n in fn_expm1.nodes))
        self.assertEqual(verify_property_smt(fn_expm1, "NO_UNEXPECTED_NAN", timeout_ms=3000).status, "UNKNOWN")
        v_ll = verify_orig_vs_patched_ir(fn_ctrl, fn_expm1, smt_timeout_ms=3000)
        self.assertNotEqual(v_ll["verdict"], "PATCH_VERIFIED_FIX")

        ttir_expm1 = """
module {
  tt.func public @exm(%X: !tt.ptr<f32>, %Y: !tt.ptr<f32>) {
    %x = tt.load %X : !tt.ptr<f32>
    %d = arith.subf %x, %x : f32
    %0 = tt.extern_elementwise %d {libname = "", libpath = "", pure = true, symbol = "__nv_expm1f"} : (f32) -> f32
    %1 = arith.divf %d, %0 : f32
    tt.store %Y, %1 : !tt.ptr<f32>
    tt.return
  }
}
"""
        fn_tr = parse_triton_mlir(ttir_expm1).functions[0]
        self.assertTrue(any(n.op == NumOp.UNKNOWN for n in fn_tr.nodes))
        self.assertEqual(verify_property_smt(fn_tr, "NO_UNEXPECTED_NAN", timeout_ms=3000).status, "UNKNOWN")

    def test_llvm_per_function_ftz_does_not_contaminate_siblings(self):
        ll_ieee = """
define float @probe(float %x) {
entry:
  %x1 = fmul float 0x3810000000000000, 5.000000e-01
  %z = fcmp ogt float %x1, 0.0
  %v = select i1 %z, float 0.0, float 1.0
  %q = fdiv float 0.0, %v
  ret float %q
}
"""
        ll_sibling_ftz = ll_ieee + """
define float @other(float %p) #0 {
entry:
  ret float %p
}
attributes #0 = { "denormal-fp-math-f32"="preserve-sign,preserve-sign" }
"""
        mod = parse_llvm_ir(ll_sibling_ftz)
        fn_probe = mod.get_function("probe")
        fn_other = mod.get_function("other")
        self.assertIsNotNone(fn_probe)
        self.assertIsNotNone(fn_other)
        self.assertFalse(fn_probe.denorms_disabled)
        self.assertTrue(fn_other.denorms_disabled)
        self.assertEqual(verify_property_smt(fn_probe, "NO_UNEXPECTED_NAN", timeout_ms=3000).status, "SAT")
        v = verify_orig_vs_patched_ir(parse_llvm_ir(ll_ieee).functions[0], fn_probe, smt_timeout_ms=3000)
        self.assertNotEqual(v["verdict"], "PATCH_VERIFIED_FIX")

    def test_llvm_non_splat_vector_constant_fails_closed(self):
        ll_vec = """
define <2 x float> @vec_div(float %x) {
entry:
  %v = fdiv <2 x float> zeroinitializer, <float 1.0, float 0.0>
  ret <2 x float> %v
}
"""
        fn = parse_llvm_ir(ll_vec).functions[0]
        self.assertEqual(verify_property_smt(fn, "NO_UNEXPECTED_NAN", timeout_ms=3000).status, "UNKNOWN")
        self.assertNotEqual(run_stage_a(fn).status, "SAFE_STAGE_A")

    def test_ptx_rounding_modes_and_float_sat_exact_semantics(self):
        ptx_cases = [
            ("add_rp", "add.rp.f32 %f1, 0f3f800000, 0f33000000;", "0f3f800001"),
            ("add_rm", "add.rm.f32 %f1, 0f3f800000, 0f33c00000;", "0f3f800000"),
            ("add_rz", "add.rz.f32 %f1, 0f3f800000, 0f33c00000;", "0f3f800000"),
            ("add_rn", "add.rn.f32 %f1, 0f3f800000, 0f33c00000;", "0f3f800001"),
            ("add_sat", "add.rn.sat.f32 %f1, 0f40000000, 0f3f800000;", "0f3f800000"),
        ]
        for label, inst, target_hex in ptx_cases:
            src = f"""
.version 8.7
.target sm_89
.address_size 64
.visible .entry {label}(.param .u64 outptr) {{
  .reg .b64 %rd;
  .reg .f32 %f<5>;
  ld.param.u64 %rd, [outptr];
  {inst}
  sub.rn.f32 %f2, %f1, {target_hex};
  div.rn.f32 %f3, 0f00000000, %f2;
  st.global.f32 [%rd], %f3;
  ret;
}}
"""
            fn = parse_ptx(src).functions[0]
            self.assertEqual(run_stage_a(fn).status, "SUSPECT_CONES_FOUND", f"Stage A missed {label}")
            self.assertEqual(verify_property_smt(fn, "NO_UNEXPECTED_NAN", timeout_ms=3000).status, "SAT", f"Stage B missed {label}")

        # Truly safe positive control: add.rn.sat clamps 2.0 + 1.0 -> 1.0, and 1.0 - 2.0 = -1.0 != 0 -> UNSAT!
        ptx_safe = """
.version 8.7
.target sm_89
.address_size 64
.visible .entry sat_safe(.param .u64 outptr) {
  .reg .b64 %rd;
  .reg .f32 %f<5>;
  ld.param.u64 %rd, [outptr];
  add.rn.sat.f32 %f1, 0f40000000, 0f3f800000;
  sub.rn.f32 %f2, %f1, 0f40000000;
  div.rn.f32 %f3, 0f00000000, %f2;
  st.global.f32 [%rd], %f3;
  ret;
}
"""
        fn_safe = parse_ptx(ptx_safe).functions[0]
        self.assertEqual(run_stage_a(fn_safe).status, "SAFE_STAGE_A")
        self.assertEqual(verify_property_smt(fn_safe, "NO_UNEXPECTED_NAN", timeout_ms=3000).status, "UNSAT")

    def test_ptx_cvt_rmi_round_int_and_testp_and_special_reg_type(self):
        # cvt.rmi.f32.f32 is floorf: floor(1.5) = 1.0 -> 1.0 - 1.0 = 0.0 -> 0.0 / 0.0 = NaN!
        ptx_floor = """
.version 8.7
.target sm_89
.address_size 64
.visible .entry floor_nan(.param .u64 p_out) {
  .reg .b64 %rd;
  .reg .f32 %f<5>;
  ld.param.u64 %rd, [p_out];
  cvt.rmi.f32.f32 %f1, 0f3fc00000;
  sub.rn.f32 %f2, %f1, 0f3f800000;
  div.rn.f32 %f3, 0f00000000, %f2;
  st.global.f32 [%rd], %f3;
  ret;
}
"""
        fn_fl = parse_ptx(ptx_floor).functions[0]
        self.assertTrue(any(n.op == NumOp.ROUND_INT for n in fn_fl.nodes))
        self.assertEqual(verify_property_smt(fn_fl, "NO_UNEXPECTED_NAN", timeout_ms=3000).status, "SAT")

        # PTX testp.infinite + %tid.x integer typing (lowered remainder.ptx pattern)
        ptx_rem = """
.version 8.7
.target sm_89
.address_size 64
.visible .entry rem_lowered(.param .u64 p0, .param .u64 p1) {
  .reg .pred %p<3>;
  .reg .b32 %r<9>;
  .reg .b64 %rd<3>;
  ld.param.b64 %rd1, [p0];
  ld.global.b32 { %r1 }, [ %rd1 + 0 ];
  ld.param.b64 %rd2, [p1];
  sub.f32 %r3, %r1, %r1;
  div.rn.f32 %r4, %r3, %r3;
  cvt.rzi.f32.f32 %r5, %r4;
  neg.f32 %r6, %r5;
  fma.rn.f32 %r7, %r6, %r3, %r3;
  testp.infinite.f32 %p2, %r3;
  selp.f32 %r2, %r3, %r7, %p2;
  mov.u32 %r8, %tid.x;
  setp.eq.b32 %p1, %r8, 0;
  @%p1 st.global.b32 [ %rd2 + 0 ], { %r2 };
  ret;
}
"""
        fn_rem = parse_ptx(ptx_rem).functions[0]
        tid_nodes = [n for n in fn_rem.nodes if "tid.x" in n.raw_inst]
        self.assertTrue(tid_nodes and tid_nodes[0].dtype == NumType.I32)
        self.assertTrue(any(n.op == NumOp.TESTP for n in fn_rem.nodes))
        self.assertEqual(verify_property_smt(fn_rem, "NO_UNEXPECTED_NAN", timeout_ms=3000).status, "SAT")

    def test_ttir_vs_nvptx_fp_fusion_semantic_divergence(self):
        # Unfused TTIR: d = x*x; out = d - d -> (+inf) - (+inf) = NaN for |x| >= 2^64 (SAT)
        ttir_unfused = """
module {
  tt.func public @overflow(%X: !tt.ptr<f32>, %Y: !tt.ptr<f32>) {
    %x = tt.load %X : !tt.ptr<f32>
    %d = arith.mulf %x, %x : f32
    %0 = arith.subf %d, %d : f32
    tt.store %Y, %0 : !tt.ptr<f32>
    tt.return
  }
}
"""
        # Fused NVPTX (default TRITON_DEFAULT_FP_FUSION=1): fma(x, x, -(x*x)) = exact(x^2) + (-inf) = -inf (NEVER NaN -> UNSAT)
        ptx_fused = """
.version 8.7
.target sm_89
.address_size 64
.visible .entry overflow(.param .u64 p0, .param .u64 p1) {
  .reg .b32 %r<5>;
  .reg .b64 %rd<3>;
  ld.param.b64 %rd1, [p0];
  ld.global.b32 { %r1 }, [ %rd1 + 0 ];
  ld.param.b64 %rd2, [p1];
  mul.f32 %r3, %r1, %r1;
  neg.f32 %r4, %r3;
  fma.rn.f32 %r2, %r1, %r1, %r4;
  st.global.b32 [ %rd2 + 0 ], { %r2 };
  ret;
}
"""
        fn_t = parse_triton_mlir(ttir_unfused).functions[0]
        fn_p = parse_ptx(ptx_fused).functions[0]
        self.assertEqual(run_stage_a(fn_t).status, "SUSPECT_CONES_FOUND")
        self.assertEqual(verify_property_smt(fn_t, "NO_UNEXPECTED_NAN", timeout_ms=3000).status, "SAT")
        self.assertEqual(verify_property_smt(fn_p, "NO_UNEXPECTED_NAN", timeout_ms=3000).status, "UNSAT")


class TestPhase3DifferentialFuzzingAndDDMin(unittest.TestCase):
    def test_deterministic_seeded_fuzz_zero_soundness_divergences(self):
        rep = run_differential_fuzz_campaign(
            backends=("llvm", "ttir", "ptx"),
            cases_per_backend=20,
            base_seed=20260401,
            timeout_ms=2500,
            check_native_clang=True,
        )
        self.assertEqual(rep["divergences_count"], 0, f"Found soundness divergences: {rep['divergences']}")
        for backend, st in rep["per_backend"].items():
            self.assertEqual(st["false_unsat_on_nan"], 0, f"Stage B false UNSAT in {backend}")
            self.assertEqual(st["stage_a_safe_on_nan"], 0, f"Stage A false SAFE in {backend}")

    def test_ddmin_program_shrinks_synthetic_failing_program(self):
        # Program with dead ops + chain leading to (x0 * x0) - (x0 * x0) -> NaN at 2^64
        prog = FuzzProgram(
            backend="llvm",
            inputs=("x0",),
            consts=(("c0", 1.0), ("c1", 2.0)),
            stmts=(
                FuzzStmt(dst="v0", op="add", args=("x0", "c0")),
                FuzzStmt(dst="v1", op="mul", args=("v0", "c1")),  # dead
                FuzzStmt(dst="v2", op="mul", args=("x0", "x0")),
                FuzzStmt(dst="v3", op="sub", args=("v2", "v2")),
                FuzzStmt(dst="v4", op="add", args=("v3", "c0")),  # unnecessary post-NaN op
            ),
            output="v4",
            llvm_debug_md=True,
            llvm_sibling_ftz=True,
        )
        trig = {"x0": 2.0 ** 64}
        minimized = ddmin_program(prog, lambda p: math.isnan(p.eval_oracle(trig)))
        self.assertLess(len(minimized.stmts), len(prog.stmts))
        self.assertEqual(len(minimized.stmts), 2)
        self.assertFalse(minimized.llvm_debug_md)
        self.assertFalse(minimized.llvm_sibling_ftz)
        self.assertTrue(math.isnan(minimized.eval_oracle(trig)))


class TestPhase4MetamorphicTesting(unittest.TestCase):
    def test_metamorphic_llvm_transforms_preserve_bug_detection(self):
        base_ll = """
define float @m_base(float %x) {
entry:
  %sq = fmul float %x, %x
  %diff = fsub float %sq, %sq
  ret float %diff
}
"""
        variants = {
            "debug_metadata": """
define noundef float @m_dbg(float noundef %x) !dbg !10 {
entry:
  #dbg_value(float %x, !15, !DIExpression(), !17)
  %sq = fmul float %x, %x, !dbg !18
  %diff = fsub float %sq, %sq, !dbg !19
  ret float %diff, !dbg !20
}
""",
            "renamed_ssa_and_label": """
define float @m_ren(float %alpha_in) {
bb_start_42:
  %tmp_sq_99 = fmul float %alpha_in, %alpha_in
  %tmp_out_7 = fsub float %tmp_sq_99, %tmp_sq_99
  ret float %tmp_out_7
}
""",
            "reordered_independent_and_dead_code": """
define float @m_dead(float %x) {
entry:
  %dead1 = fadd float %x, 1.0
  %sq = fmul float %x, %x
  %dead2 = fmul float %dead1, 2.0
  %diff = fsub float %sq, %sq
  ret float %diff
}
define float @dead_ftz_helper(float %p) #0 {
entry:
  ret float %p
}
attributes #0 = { "denormal-fp-math-f32"="preserve-sign,preserve-sign" }
""",
            "split_basic_blocks": """
define float @m_split(float %x) {
entry:
  %sq = fmul float %x, %x
  br label %bb1
bb1:
  %diff = fsub float %sq, %sq
  br label %bb2
bb2:
  ret float %diff
}
""",
            "branch_phi_equivalent": """
define float @m_phi(float %x) {
entry:
  %c = fcmp ogt float %x, 0.0
  br i1 %c, label %left, label %right
left:
  %sq1 = fmul float %x, %x
  %d1 = fsub float %sq1, %sq1
  br label %merge
right:
  %sq2 = fmul float %x, %x
  %d2 = fsub float %sq2, %sq2
  br label %merge
merge:
  %res = phi float [ %d1, %left ], [ %d2, %right ]
  ret float %res
}
""",
            "select_equivalent": """
define float @m_sel(float %x) {
entry:
  %c = fcmp ogt float %x, 0.0
  %sq = fmul float %x, %x
  %d = fsub float %sq, %sq
  %res = select i1 %c, float %d, float %d
  ret float %res
}
""",
            "vectorized_uniform": """
define <4 x float> @m_vec(<4 x float> %x) {
entry:
  %sq = fmul <4 x float> %x, %x
  %d = fsub <4 x float> %sq, %sq
  ret <4 x float> %d
}
""",
        }
        fn_base = parse_llvm_ir(base_ll).functions[0]
        self.assertEqual(verify_property_smt(fn_base, "NO_UNEXPECTED_NAN", timeout_ms=3000).status, "SAT")
        for vname, ir in variants.items():
            fn_v = parse_llvm_ir(ir).functions[0]
            sb = verify_property_smt(fn_v, "NO_UNEXPECTED_NAN", timeout_ms=3000)
            self.assertEqual(sb.status, "SAT", f"Metamorphic variant {vname} lost SAT: {sb.status} ({sb.details})")
            diff = verify_orig_vs_patched_ir(fn_base, fn_v, "NO_UNEXPECTED_NAN", smt_timeout_ms=3000)
            self.assertNotEqual(diff["verdict"], "PATCH_VERIFIED_FIX", f"Metamorphic variant {vname} got spurious PATCH_VERIFIED_FIX")

    def test_metamorphic_live_clang_opt_and_debug_matrix(self):
        clang = shutil.which("clang")
        if not clang:
            self.skipTest("clang not installed")
        src = "float probe(float x) { float d = x * x; return d - d; }\n"
        with tempfile.TemporaryDirectory(prefix="fpcert_meta_clang_") as td:
            c_path = os.path.join(td, "probe.c")
            Path(c_path).write_text(src, encoding="utf-8")
            fns = {}
            for label, flags in (
                ("O0", ["-O0"]),
                ("O1_g0", ["-O1", "-g0"]),
                ("O1_g", ["-O1", "-g"]),
                ("O2_g0", ["-O2", "-g0"]),
                ("O2_g", ["-O2", "-g"]),
            ):
                ll_path = os.path.join(td, f"{label}.ll")
                subprocess.run([clang, "-S", "-emit-llvm", *flags, c_path, "-o", ll_path], check=True)
                fn = parse_llvm_ir_file(ll_path).functions[0]
                res = verify_property_smt(fn, "NO_UNEXPECTED_NAN", timeout_ms=3000)
                self.assertIn(res.status, ("SAT", "UNKNOWN"), f"clang {flags} returned {res.status}")
                self.assertNotEqual(res.status, "UNSAT")
                fns[label] = fn
            # Comparing -g0 vs -g MUST NEVER return PATCH_VERIFIED_FIX
            v = verify_orig_vs_patched_ir(fns["O1_g0"], fns["O1_g"], smt_timeout_ms=3000)
            self.assertNotEqual(v["verdict"], "PATCH_VERIFIED_FIX")


class TestPhase5MutationTesting(unittest.TestCase):
    def test_mutation_suite_zero_false_unsat_across_backends(self):
        """Inject 10 numerical faults into clean kernels; every mutant must be SAT (or honest UNKNOWN), never UNSAT."""
        # Clean safe baselines:
        safe_ttir_div = """
module {
  tt.func public @safe_div(%x: f32) -> f32 {
    %c0 = arith.constant 0.000000e+00 : f32
    %eps = arith.constant 1.000000e-06 : f32
    %ax = math.absf %x : f32
    %den = arith.addf %ax, %eps : f32
    %q = arith.divf %x, %den : f32
    tt.return %q : f32
  }
}
"""
        self.assertEqual(
            verify_property_smt(parse_triton_mlir(safe_ttir_div).functions[0], "NO_UNEXPECTED_NAN", timeout_ms=3000).status,
            "UNSAT",
        )

        # 10 targeted mutants covering all required mutation categories:
        mutants = [
            # 1. Remove epsilon (+ 1e-6 -> + 0.0) -> 0/0 = NaN
            ("ttir", "remove_epsilon", "NO_UNEXPECTED_NAN", (), """
module {
  tt.func public @mut_no_eps(%x: f32) -> f32 {
    %ax = math.absf %x : f32
    %q = arith.divf %x, %ax : f32
    tt.return %q : f32
  }
}
"""),
            # 2. Remove zero guard on division
            ("llvm", "remove_zero_guard", "NO_UNEXPECTED_NAN", (), """
define float @mut_no_guard(float %x) {
entry:
  %q = fdiv float %x, %x
  ret float %q
}
"""),
            # 3. Invert select guard predicate (oeq -> one)
            ("llvm", "invert_predicate", "NO_UNEXPECTED_NAN", (), """
define float @mut_inv_pred(float %x) {
entry:
  %c = fcmp one float %x, 0.0
  %q = fdiv float 0.0, %x
  %out = select i1 %c, float 0.0, float %q
  ret float %out
}
"""),
            # 4. Introduce zero denominator via subtraction
            ("llvm", "zero_denom", "NO_ZERO_DIV_OR_RCP_INF", (), """
define float @mut_zero_den(float %x) {
entry:
  %d = fsub float %x, 1.0
  %q = fdiv float 1.0, %d
  ret float %q
}
"""),
            # 5. Introduce FP32 overflow -> inf - inf = NaN
            ("ttir", "introduce_overflow", "NO_UNEXPECTED_NAN", (), """
module {
  tt.func public @mut_ovf(%x: f32) -> f32 {
    %sq = arith.mulf %x, %x : f32
    %d = arith.subf %sq, %sq : f32
    tt.return %d : f32
  }
}
"""),
            # 6. Introduce exp underflow -> 0/0 = NaN
            ("ttir", "introduce_underflow", "NO_UNEXPECTED_NAN", (), """
module {
  tt.func public @mut_uf(%x: f32) -> f32 {
    %e = math.exp %x : f32
    %q = arith.divf %e, %e : f32
    tt.return %q : f32
  }
}
"""),
            # 7. Flip PTX rounding mode rn -> rp so 1.0 + 2^-25 rounds UP to 1+2^-23 -> zero denom
            ("ptx", "flip_rounding_mode", "NO_UNEXPECTED_NAN", (), """
.version 8.7
.target sm_89
.address_size 64
.visible .entry mut_rp(.param .u64 outptr) {
  .reg .b64 %rd;
  .reg .f32 %f<5>;
  ld.param.u64 %rd, [outptr];
  add.rp.f32 %f1, 0f3f800000, 0f33000000;
  sub.rn.f32 %f2, %f1, 0f3f800001;
  div.rn.f32 %f3, 0f00000000, %f2;
  st.global.f32 [%rd], %f3;
  ret;
}
"""),
            # 8. Introduce all-masked -inf input without (-inf) - (-inf) guard
            ("ptx", "all_neginf_mask", "NO_UNEXPECTED_NAN", ("ld_1", "ld_2"), """
.version 8.7
.target sm_89
.address_size 64
.visible .entry mut_neginf(.param .u64 p0, .param .u64 p1, .param .u64 p2) {
  .reg .f32 %f<5>;
  .reg .b64 %rd<4>;
  ld.global.f32 %f1, [%rd1];
  ld.global.f32 %f2, [%rd2];
  sub.f32 %f3, %f1, %f2;
  st.global.f32 [%rd3], %f3;
  ret;
}
"""),
            # 9. Alter saturation boundary via PTX add.rn.sat -> clamps to 1.0 -> 1.0 - 1.0 = 0
            ("ptx", "alter_sat_bound", "NO_UNEXPECTED_NAN", (), """
.version 8.7
.target sm_89
.address_size 64
.visible .entry mut_sat(.param .u64 outptr) {
  .reg .b64 %rd;
  .reg .f32 %f<5>;
  ld.param.u64 %rd, [outptr];
  add.rn.sat.f32 %f1, 0f40000000, 0f3f800000;
  sub.rn.f32 %f2, %f1, 0f3f800000;
  div.rn.f32 %f3, 0f00000000, %f2;
  st.global.f32 [%rd], %f3;
  ret;
}
"""),
            # 10. Inject precision-loss narrowing cast f32 -> f16 -> f32 causing finite overflow + NaN
            ("llvm", "narrow_cast_overflow", "NO_UNEXPECTED_NAN", (), """
define float @mut_f16_cast(float %x) {
entry:
  %h = fptrunc float %x to half
  %f = fpext half %h to float
  %d = fsub float %f, %f
  ret float %d
}
"""),
        ]

        killed_sat = 0
        for backend, name, prop, neginf_ids, ir in mutants:
            fn = (
                parse_llvm_ir(ir).functions[0]
                if backend == "llvm"
                else (parse_triton_mlir(ir).functions[0] if backend == "ttir" else parse_ptx(ir).functions[0])
            )
            res = verify_property_smt(fn, prop, allow_neginf_inputs=neginf_ids, timeout_ms=3000)
            self.assertEqual(res.status, "SAT", f"Mutant {name} ({backend}) was NOT killed: got {res.status} ({res.details})")
            killed_sat += 1
        self.assertEqual(killed_sat, len(mutants))


class TestSoundnessHardeningFollowup(unittest.TestCase):
    """Regressions for Stage A narrowing float cast overflow, @llvm.fmuladd, and NO_UNEXPECTED_INF."""

    def test_stage_a_narrowing_float_cast_overflow_across_all_three_backends(self):
        ttir_trunc = """
module {
  tt.func public @narrow_f16(%in: !tt.ptr<f32>, %out: !tt.ptr<f16>) {
    %x = tt.load %in : !tt.ptr<f32>
    %y = arith.truncf %x : f32 to f16
    %z = arith.subf %y, %y : f16
    tt.store %out, %z : !tt.ptr<f16>
    tt.return
  }
}
"""
        ptx_f16_f32 = """
.version 8.7
.target sm_89
.address_size 64
.visible .entry narrow_f16(.param .u64 p0, .param .u64 p1) {
  .reg .b64 %rd<3>;
  .reg .f32 %f<4>;
  .reg .b16 %h<2>;
  ld.param.u64 %rd1, [p0];
  ld.param.u64 %rd2, [p1];
  ld.global.f32 %f1, [%rd1];
  cvt.rn.f16.f32 %h1, %f1;
  cvt.f32.f16 %f2, %h1;
  sub.rn.f32 %f3, %f2, %f2;
  st.global.f32 [%rd2], %f3;
  ret;
}
"""
        ptx_f32_f64 = """
.version 8.7
.target sm_89
.address_size 64
.visible .entry narrow_f32(.param .u64 p0, .param .u64 p1) {
  .reg .b64 %rd<3>;
  .reg .f64 %fd<2>;
  .reg .f32 %f<3>;
  ld.param.u64 %rd1, [p0];
  ld.param.u64 %rd2, [p1];
  ld.global.f64 %fd1, [%rd1];
  cvt.rn.f32.f64 %f1, %fd1;
  sub.rn.f32 %f2, %f1, %f1;
  st.global.f32 [%rd2], %f2;
  ret;
}
"""
        ll_fptrunc = """
define float @narrow_f32(double %x) {
entry:
  %y = fptrunc double %x to float
  %z = fsub float %y, %y
  ret float %z
}
"""
        cases = [
            ("ttir_arith_truncf_f32_to_f16", parse_triton_mlir(ttir_trunc).functions[0]),
            ("ptx_cvt_rn_f16_f32", parse_ptx(ptx_f16_f32).functions[0]),
            ("ptx_cvt_rn_f32_f64", parse_ptx(ptx_f32_f64).functions[0]),
            ("llvm_fptrunc_f64_to_f32", parse_llvm_ir(ll_fptrunc).functions[0]),
        ]
        for label, fn in cases:
            sa = run_stage_a(fn)
            self.assertEqual(sa.status, "SUSPECT_CONES_FOUND", f"{label} missed in Stage A: {sa.to_dict()}")
            res = verify_property_smt(fn, "NO_UNEXPECTED_NAN", timeout_ms=5000)
            self.assertEqual(res.status, "SAT", f"{label} expected SAT, got {res.status}")
            self.assertTrue(math.isnan(float(res.observed_output)), f"{label} expected NaN witness, got {res.observed_output}")

        # Positive control: bounded double input that fits inside F32 does NOT overflow on fptrunc.
        fn_bounded = parse_llvm_ir(ll_fptrunc).functions[0]
        sa_ok = run_stage_a(fn_bounded, input_bounds={"arg_1": (-1000.0, 1000.0)})
        self.assertEqual(sa_ok.status, "SAFE_STAGE_A")
        res_ok = verify_property_smt(fn_bounded, "NO_UNEXPECTED_NAN", input_bounds={"arg_1": (-1000.0, 1000.0)}, timeout_ms=5000)
        self.assertEqual(res_ok.status, "UNSAT")

        # Saturating PTX float cast (cvt.rn.sat.f32.f64 -> [0, 1]) must NOT propagate Inf in Stage A.
        ptx_sat_cast = """
.version 8.7
.target sm_89
.address_size 64
.visible .entry sat_narrow(.param .u64 p0, .param .u64 p1) {
  .reg .b64 %rd<3>;
  .reg .f64 %fd<2>;
  .reg .f32 %f<3>;
  ld.param.u64 %rd1, [p0];
  ld.param.u64 %rd2, [p1];
  ld.global.f64 %fd1, [%rd1];
  cvt.rn.sat.f32.f64 %f1, %fd1;
  sub.rn.f32 %f2, %f1, %f1;
  st.global.f32 [%rd2], %f2;
  ret;
}
"""
        fn_sat = parse_ptx(ptx_sat_cast).functions[0]
        sa_sat = run_stage_a(fn_sat)
        self.assertEqual(sa_sat.status, "SAFE_STAGE_A")
        res_sat = verify_property_smt(fn_sat, "NO_UNEXPECTED_NAN", timeout_ms=5000)
        self.assertEqual(res_sat.status, "UNSAT")

    def test_llvm_fmuladd_nondeterministic_vs_strict_fma(self):
        ll_fmuladd = """
declare float @llvm.fmuladd.f32(float, float, float)
define float @probe_fmuladd(float %x) {
entry:
  %sq = fmul float %x, %x
  %nsq = fneg float %sq
  %res = call float @llvm.fmuladd.f32(float %x, float %x, float %nsq)
  ret float %res
}
"""
        ll_fma = """
declare float @llvm.fma.f32(float, float, float)
define float @probe_fma(float %x) {
entry:
  %sq = fmul float %x, %x
  %nsq = fneg float %sq
  %res = call float @llvm.fma.f32(float %x, float %x, float %nsq)
  ret float %res
}
"""
        # @llvm.fmuladd may lower unfused -> (+inf) + (-inf) = NaN at x = 2^64.
        fn_fmuladd = parse_llvm_ir(ll_fmuladd).functions[0]
        sa_fmuladd = run_stage_a(fn_fmuladd)
        self.assertEqual(sa_fmuladd.status, "SUSPECT_CONES_FOUND")
        res_fmuladd_nan = verify_property_smt(fn_fmuladd, "NO_UNEXPECTED_NAN", timeout_ms=5000)
        self.assertEqual(res_fmuladd_nan.status, "SAT")
        self.assertTrue(math.isnan(float(res_fmuladd_nan.observed_output)))

        # @llvm.fma guarantees fused evaluation -> exact x*x - inf = -inf, NEVER NaN, but violates NO_UNEXPECTED_INF!
        fn_fma = parse_llvm_ir(ll_fma).functions[0]
        res_fma_nan = verify_property_smt(fn_fma, "NO_UNEXPECTED_NAN", timeout_ms=5000)
        self.assertEqual(res_fma_nan.status, "UNSAT")
        res_fma_inf = verify_property_smt(fn_fma, "NO_UNEXPECTED_INF", timeout_ms=5000)
        self.assertEqual(res_fma_inf.status, "SAT")
        self.assertTrue(math.isinf(float(res_fma_inf.observed_output)))

        # Positive control: bounded @llvm.fmuladd is UNSAT under both NO_UNEXPECTED_NAN and NO_UNEXPECTED_INF.
        ll_safe_fmuladd = """
declare float @llvm.fmuladd.f32(float, float, float)
define float @safe_fmuladd(float %x) {
entry:
  %res = call float @llvm.fmuladd.f32(float %x, float 5.000000e-01, float 1.000000e+00)
  ret float %res
}
"""
        fn_safe = parse_llvm_ir(ll_safe_fmuladd).functions[0]
        bounds = {"arg_1": (-100.0, 100.0)}
        self.assertEqual(verify_property_smt(fn_safe, "NO_UNEXPECTED_NAN", input_bounds=bounds, timeout_ms=5000).status, "UNSAT")
        self.assertEqual(verify_property_smt(fn_safe, "NO_UNEXPECTED_INF", input_bounds=bounds, timeout_ms=5000).status, "UNSAT")

    def test_optional_no_unexpected_inf_property_and_cli_prop_flag(self):
        # NO_UNEXPECTED_INF is opt-in and excluded from default 5 properties.
        self.assertNotIn("NO_UNEXPECTED_INF", ALL_SAFETY_PROPERTIES)
        self.assertIn("NO_UNEXPECTED_INF", OPTIONAL_SAFETY_PROPERTIES)
        self.assertIn("NO_UNEXPECTED_INF", ALL_KNOWN_SAFETY_PROPERTIES)

        overflow_ptx = """
.version 8.7
.target sm_89
.address_size 64
.visible .entry overflow(
  .param .u64 overflow_param_0,
  .param .u64 overflow_param_1
) {
  .reg .pred %p<2>;
  .reg .b32 %r<6>;
  .reg .b64 %rd<3>;
  ld.param.b64 %rd1, [overflow_param_0];
  ld.global.b32 { %r1 }, [ %rd1 + 0 ];
  ld.param.b64 %rd2, [overflow_param_1];
  mul.f32 %r3, %r1, %r1;
  neg.f32 %r4, %r3;
  fma.rn.f32 %r2, %r1, %r1, %r4;
  mov.u32 %r5, %tid.x;
  setp.eq.b32 %p1, %r5, 0;
  @%p1 st.global.b32 [ %rd2 + 0 ], { %r2 };
  ret;
}
"""
        fn_ovf = parse_ptx(overflow_ptx).functions[0]
        # Default NO_UNEXPECTED_NAN is UNSAT (fused FMA yields -inf, not NaN).
        self.assertEqual(verify_property_smt(fn_ovf, "NO_UNEXPECTED_NAN", timeout_ms=5000).status, "UNSAT")
        # Optional NO_UNEXPECTED_INF catches the -inf overflow!
        res_inf = verify_property_smt(fn_ovf, "NO_UNEXPECTED_INF", timeout_ms=5000)
        self.assertEqual(res_inf.status, "SAT")
        self.assertTrue(math.isinf(float(res_inf.observed_output)))

        # CLI `scan-ir --prop NO_UNEXPECTED_INF --json` must exit 2 and report SAT on overflow.ptx.
        import json

        with tempfile.TemporaryDirectory() as td:
            ptx_path = Path(td) / "overflow.ptx"
            out_json = Path(td) / "scan.json"
            ptx_path.write_text(overflow_ptx, encoding="utf-8")
            rc_default = cli_main(["scan-ir", str(ptx_path), "--json", "--output", str(out_json)])
            self.assertEqual(rc_default, 0)
            data_default = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data_default["sat_findings_count"], 0)

            rc_inf = cli_main([
                "scan-ir", str(ptx_path), "--prop", "NO_UNEXPECTED_INF", "--json", "--output", str(out_json),
            ])
            self.assertEqual(rc_inf, 2)
            data_inf = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data_inf["sat_findings_count"], 1)
            self.assertEqual(data_inf["findings"][0]["property_name"], "NO_UNEXPECTED_INF")
            self.assertEqual(data_inf["findings"][0]["status"], "SAT")

        # Positive control: bounded expression cannot produce +/-inf.
        ll_finite = """
define float @safe_norm(float %x) {
entry:
  %a = call float @llvm.fabs.f32(float %x)
  %d = fadd float %a, 1.000000e+00
  %q = fdiv float %x, %d
  ret float %q
}
declare float @llvm.fabs.f32(float)
"""
        fn_fin = parse_llvm_ir(ll_finite).functions[0]
        res_fin = verify_property_smt(
            fn_fin, "NO_UNEXPECTED_INF", input_bounds={"arg_1": (-1e10, 1e10)}, timeout_ms=5000
        )
        self.assertEqual(res_fin.status, "UNSAT")

    def test_ptx_special_reg_invariants_path_guard_minimizer_and_neginf_severity(self):
        from fpcert.ptx_frontend import parse_ptx_file
        from fpcert.witness_minimizer import minimize_witness

        # 1. %ntid.x >= 1 (blockDim.x is never 0 on CUDA hardware), so integer div by %ntid.x is UNSAT!
        ptx_div_ntid = """
.version 8.7
.target sm_89
.address_size 64
.visible .entry div_by_blockdim(.param .u64 p0, .param .u64 p1) {
  .reg .b64 %rd<3>;
  .reg .u32 %r<4>;
  ld.param.u64 %rd1, [p0];
  ld.param.u64 %rd2, [p1];
  ld.global.u32 %r1, [%rd1];
  mov.u32 %r2, %ntid.x;
  div.u32 %r3, %r1, %r2;
  st.global.u32 [%rd2], %r3;
  ret;
}
"""
        fn_div = parse_ptx(ptx_div_ntid).functions[0]
        self.assertEqual(run_stage_a(fn_div).status, "SAFE_STAGE_A")
        self.assertEqual(verify_property_smt(fn_div, "NO_ZERO_DIV_OR_RCP_INF", timeout_ms=5000).status, "UNSAT")

        # 2. TransformerEngine LSE example: minimized witness must keep hardware-valid
        #    %ntid.x >= 1, %tid.x < %ntid.x, reachable guard ld_3 >= 1, and sev=P0_ALLOWED_NEGINF_MASK!
        te_orig = parse_ptx_file(str(REPO_ROOT / "examples/transformer_engine_lse/orig.ptx")).functions[0]
        r_raw = verify_property_smt(te_orig, "NO_UNEXPECTED_NAN", allow_neginf_inputs=("ld_4", "ld_5"), timeout_ms=10000)
        self.assertEqual(r_raw.status, "SAT")
        self.assertEqual(r_raw.severity, "P0_ALLOWED_NEGINF_MASK")
        r_min = minimize_witness(te_orig, r_raw, allow_neginf_inputs=("ld_4", "ld_5"))
        self.assertEqual(r_min.severity, "P0_ALLOWED_NEGINF_MASK")
        w = r_min.witness_inputs
        self.assertGreaterEqual(int(w["ntid_x_1"]), 1)
        self.assertLess(int(w["tid_x_1"]), int(w["ntid_x_1"]))
        idx_val = int(w["ctaid_x_1"]) * int(w["ntid_x_1"]) + int(w["tid_x_1"])
        self.assertLess(idx_val, int(w["ld_3"]))


if __name__ == "__main__":
    unittest.main()
