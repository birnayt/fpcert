"""Regression tests for the 5 fail-closed false-negative hardening classes:
1. Unresolved SSA / unhandled op fail-closed across LLVM, Triton, and PTX frontends.
2. LLVM trailing metadata stripping (`clang -g`), vector `select <N x i1>`, `poison`/`undef`,
   and Triton value-returning `scf.if` (single & multi-result).
3. Internal memory (`alloca`/`store`/`load` at `-O0`, PTX `st.shared`/`ld.shared` and `st.local`/`ld.local`).
4. Contradictory `PathGuard` prevention in LLVM merge blocks & PTX back-edges, plus
   defense-in-depth `vacuous_path_guard` rejection in `smt_encoder.verify_property_smt`.
5. Live `clang` `-O1`, `-O1 -g`, and `-O0` end-to-end check (when `clang` is installed).
"""
from __future__ import annotations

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

from fpcert.certificate_bundle import verify_orig_vs_patched_ir
from fpcert.llvm_frontend import parse_llvm_ir, parse_llvm_ir_file
from fpcert.numir import NumFunction, NumNode, NumOp, NumType, PathGuard
from fpcert.ptx_frontend import parse_ptx
from fpcert.smt_encoder import verify_property_smt
from fpcert.triton_frontend import parse_triton_mlir


class TestFalseNegativeHardening(unittest.TestCase):
    # ------------------------------------------------------------------
    # Class 1 & 2A: LLVM trailing metadata (`clang -g`), vector select,
    # poison/undef, unhandled ops, and unresolved SSA
    # ------------------------------------------------------------------
    def test_llvm_debug_metadata_ret_still_detects_bug(self):
        ll_dbg = """
define float @bad_dbg(float %x) {
entry:
  %mul = fmul float %x, %x, !dbg !15
  %sub = fsub float %mul, %mul, !dbg !16
  ret float %sub, !dbg !20
}
"""
        fn = parse_llvm_ir(ll_dbg).functions[0]
        self.assertTrue(fn.outputs, "ret with !dbg metadata must register output")
        res = verify_property_smt(fn, "NO_UNEXPECTED_NAN", timeout_ms=5000)
        self.assertEqual(res.status, "SAT")
        # Identical orig vs patched must NEVER produce PATCH_VERIFIED_FIX
        v = verify_orig_vs_patched_ir(fn, fn, "NO_UNEXPECTED_NAN", smt_timeout_ms=5000)
        self.assertNotEqual(v["verdict"], "PATCH_VERIFIED_FIX")

    def test_llvm_vector_select_detects_broken_and_verifies_safe(self):
        ll_vec_broken = """
define <4 x float> @vec_sel_broken(<4 x float> %x) {
entry:
  %sq = fmul <4 x float> %x, %x
  %diff = fsub <4 x float> %sq, %sq
  %cond = fcmp ogt <4 x float> %x, zeroinitializer
  %res = select <4 x i1> %cond, <4 x float> %diff, <4 x float> %diff
  ret <4 x float> %res
}
"""
        fn_b = parse_llvm_ir(ll_vec_broken).functions[0]
        res_b = verify_property_smt(fn_b, "NO_UNEXPECTED_NAN", timeout_ms=5000)
        self.assertEqual(res_b.status, "SAT")

        ll_vec_safe = """
define <4 x float> @vec_sel_safe(<4 x float> %x) {
entry:
  %cond = fcmp oeq <4 x float> %x, zeroinitializer
  %inv = fdiv <4 x float> <float 1.0, float 1.0, float 1.0, float 1.0>, %x
  %res = select <4 x i1> %cond, <4 x float> zeroinitializer, <4 x float> %inv
  ret <4 x float> %res
}
"""
        fn_s = parse_llvm_ir(ll_vec_safe).functions[0]
        res_s = verify_property_smt(fn_s, "NO_UNEXPECTED_NAN", timeout_ms=5000)
        self.assertEqual(res_s.status, "UNSAT")

    def test_llvm_unhandled_frem_and_poison_undef_fail_closed(self):
        ll_frem = """
define float @with_frem(float %x, float %y) {
entry:
  %r = frem float %x, %y
  ret float %r
}
"""
        fn_frem = parse_llvm_ir(ll_frem).functions[0]
        res_frem = verify_property_smt(fn_frem, "NO_UNEXPECTED_NAN", timeout_ms=5000)
        self.assertEqual(res_frem.status, "UNKNOWN")
        self.assertEqual(res_frem.details.get("reason"), "unmodeled_ops_present")

        for tok in ("poison", "undef"):
            ll_ub = f"""
define float @with_{tok}(float %x) {{
entry:
  %r = fadd float %x, {tok}
  ret float %r
}}
"""
            fn_ub = parse_llvm_ir(ll_ub).functions[0]
            res_ub = verify_property_smt(fn_ub, "NO_UNEXPECTED_NAN", timeout_ms=5000)
            self.assertEqual(res_ub.status, "UNKNOWN", f"{tok} must fail closed, not fold to 0.0")

        ll_unresolved = """
define float @with_unresolved(float %x) {
entry:
  %r = fadd float %x, %ghost_ssa
  ret float %r
}
"""
        fn_unr = parse_llvm_ir(ll_unresolved).functions[0]
        res_unr = verify_property_smt(fn_unr, "NO_UNEXPECTED_NAN", timeout_ms=5000)
        self.assertEqual(res_unr.status, "UNKNOWN")

    def test_llvm_live_clang_o1_g_and_o0(self):
        clang = shutil.which("clang")
        if not clang:
            self.skipTest("clang not installed")
        src = """
float bad_sq_diff(float x) {
    float y = x * x;
    return y - y;
}
"""
        with tempfile.TemporaryDirectory(prefix="fpcert_clang_fn_") as td:
            c_path = os.path.join(td, "k.c")
            with open(c_path, "w", encoding="utf-8") as f:
                f.write(src)
            for flags, expected in (
                (["-O1"], {"SAT"}),
                (["-O1", "-g"], {"SAT"}),
                (["-O0"], {"SAT", "UNKNOWN"}),
            ):
                ll_path = os.path.join(td, f"k_{'_'.join(x.lstrip('-') for x in flags)}.ll")
                subprocess.run([clang, "-S", "-emit-llvm", *flags, c_path, "-o", ll_path], check=True)
                fn = parse_llvm_ir_file(ll_path).functions[0]
                res = verify_property_smt(fn, "NO_UNEXPECTED_NAN", timeout_ms=5000)
                self.assertIn(res.status, expected, f"clang {flags} returned {res.status}")
                self.assertNotEqual(res.status, "UNSAT", f"clang {flags} must never prove UNSAT on x*x - x*x")

    # ------------------------------------------------------------------
    # Class 1 & 2B: Triton scf.if (single & multi-result) + unhandled ops
    # ------------------------------------------------------------------
    def test_triton_scf_if_value_returning_detects_bug_and_verifies_safe(self):
        ttir_if_broken = """
module {
  tt.func public @scf_if_broken(%x: f32, %c: i1) -> f32 {
    %res = scf.if %c -> (f32) {
      %sq1 = arith.mulf %x, %x : f32
      %d1 = arith.subf %sq1, %sq1 : f32
      scf.yield %d1 : f32
    } else {
      %sq2 = arith.mulf %x, %x : f32
      %d2 = arith.subf %sq2, %sq2 : f32
      scf.yield %d2 : f32
    }
    tt.return %res : f32
  }
}
"""
        fn_b = parse_triton_mlir(ttir_if_broken).functions[0]
        res_b = verify_property_smt(fn_b, "NO_UNEXPECTED_NAN", timeout_ms=5000)
        self.assertEqual(res_b.status, "SAT")
        v_b = verify_orig_vs_patched_ir(fn_b, fn_b, "NO_UNEXPECTED_NAN", smt_timeout_ms=5000)
        self.assertNotEqual(v_b["verdict"], "PATCH_VERIFIED_FIX")

        ttir_if_multi = """
module {
  tt.func public @scf_if_multi(%x: f32, %c: i1) -> f32 {
    %res:2 = scf.if %c -> (f32, f32) {
      %sq = arith.mulf %x, %x : f32
      %d = arith.subf %sq, %sq : f32
      scf.yield %x, %d : f32, f32
    } else {
      %sq2 = arith.mulf %x, %x : f32
      %d2 = arith.subf %sq2, %sq2 : f32
      scf.yield %x, %d2 : f32, f32
    }
    tt.return %res#1 : f32
  }
}
"""
        fn_m = parse_triton_mlir(ttir_if_multi).functions[0]
        self.assertEqual(verify_property_smt(fn_m, "NO_UNEXPECTED_NAN", timeout_ms=5000).status, "SAT")

        ttir_if_no_else = """
module {
  tt.func public @scf_if_no_else(%x: f32, %c: i1) -> f32 {
    %res = scf.if %c -> (f32) {
      scf.yield %x : f32
    }
    tt.return %res : f32
  }
}
"""
        fn_ne = parse_triton_mlir(ttir_if_no_else).functions[0]
        self.assertEqual(verify_property_smt(fn_ne, "NO_UNEXPECTED_NAN", timeout_ms=5000).status, "UNKNOWN")

        ttir_if_safe = """
module {
  tt.func public @scf_if_safe(%x: f32) -> f32 {
    %c0 = arith.constant 0.000000e+00 : f32
    %c1 = arith.constant 1.000000e+00 : f32
    %is_zero = arith.cmpf oeq, %x, %c0 : f32
    %res = scf.if %is_zero -> (f32) {
      scf.yield %c0 : f32
    } else {
      %q = arith.divf %c1, %x : f32
      scf.yield %q : f32
    }
    tt.return %res : f32
  }
}
"""
        fn_s = parse_triton_mlir(ttir_if_safe).functions[0]
        self.assertEqual(verify_property_smt(fn_s, "NO_UNEXPECTED_NAN", timeout_ms=5000).status, "UNSAT")

    def test_triton_unhandled_remf_and_unresolved_ssa_fail_closed(self):
        ttir_remf = """
module {
  tt.func public @triton_remf(%x: f32, %y: f32) -> f32 {
    %r = arith.remf %x, %y : f32
    tt.return %r : f32
  }
}
"""
        fn_r = parse_triton_mlir(ttir_remf).functions[0]
        res_r = verify_property_smt(fn_r, "NO_UNEXPECTED_NAN", timeout_ms=5000)
        self.assertEqual(res_r.status, "UNKNOWN")
        self.assertEqual(res_r.details.get("reason"), "unmodeled_ops_present")

        ttir_ghost = """
module {
  tt.func public @triton_ghost(%x: f32) -> f32 {
    %r = arith.addf %x, %ghost : f32
    tt.return %r : f32
  }
}
"""
        fn_g = parse_triton_mlir(ttir_ghost).functions[0]
        self.assertEqual(verify_property_smt(fn_g, "NO_UNEXPECTED_NAN", timeout_ms=5000).status, "UNKNOWN")

        # Real Triton 3.9 headers embed `loc("...":line:col)` inside the parameter list;
        # every parameter after the first `loc(...)` must still register as NumOp.INPUT.
        ttir_loc_params = """
module {
  tt.func public @loc_params(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32} loc("/tmp/k.py":5:0), %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32} loc("/tmp/k.py":5:0)) {
    %0 = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
    %1 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %2 = tt.addptr %1, %0 : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    %3 = tt.load %2 : tensor<8x!tt.ptr<f32>>
    %4 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
    %5 = tt.addptr %4, %0 : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
    tt.store %5, %3 : tensor<8x!tt.ptr<f32>>
    tt.return
  }
}
"""
        fn_loc = parse_triton_mlir(ttir_loc_params).functions[0]
        self.assertFalse(any(n.op == NumOp.UNKNOWN for n in fn_loc.nodes))
        self.assertEqual(verify_property_smt(fn_loc, "NO_CATASTROPHIC_CANCELLATION", timeout_ms=5000).status, "UNSAT")

    # ------------------------------------------------------------------
    # Class 1 (PTX): Unhandled op & unresolved register fail-closed
    # ------------------------------------------------------------------
    def test_ptx_unhandled_op_and_unresolved_reg_fail_closed(self):
        ptx_unhandled = """
.version 8.7
.target sm_90
.address_size 64
.visible .entry unk_op(.param .u64 p0, .param .u64 p1) {
    .reg .f32 %f<4>;
    .reg .b64 %rd<4>;
    ld.global.f32 %f1, [%rd1];
    call (%f2), external_helper, (%f1);
    st.global.f32 [%rd2], %f2;
    ret;
}
"""
        fn_u = parse_ptx(ptx_unhandled).functions[0]
        res_u = verify_property_smt(fn_u, "NO_UNEXPECTED_NAN", timeout_ms=5000)
        self.assertEqual(res_u.status, "UNKNOWN")

        ptx_unseen_reg = """
.version 8.7
.target sm_90
.address_size 64
.visible .entry unseen_reg(.param .u64 p0, .param .u64 p1) {
    .reg .f32 %f<10>;
    .reg .b64 %rd<4>;
    ld.global.f32 %f1, [%rd1];
    add.f32 %f2, %f1, %f9;
    st.global.f32 [%rd2], %f2;
    ret;
}
"""
        fn_ur = parse_ptx(ptx_unseen_reg).functions[0]
        res_ur = verify_property_smt(fn_ur, "NO_UNEXPECTED_NAN", timeout_ms=5000)
        self.assertEqual(res_ur.status, "UNKNOWN")

        # Special hardware register %tid.x must still remain NumOp.INPUT
        ptx_tid = """
.version 8.7
.target sm_90
.address_size 64
.visible .entry uses_tid(.param .u64 p0) {
    .reg .u32 %r<4>;
    .reg .b64 %rd<4>;
    mov.u32 %r1, %tid.x;
    st.global.u32 [%rd1], %r1;
    ret;
}
"""
        fn_tid = parse_ptx(ptx_tid).functions[0]
        self.assertTrue(any(n.op == NumOp.INPUT and "tid.x" in n.raw_inst for n in fn_tid.nodes))

    # ------------------------------------------------------------------
    # Class 3: Internal memory (LLVM alloca -O0, PTX st.shared/st.local)
    # ------------------------------------------------------------------
    def test_llvm_internal_alloca_memory_never_proves_unsat(self):
        ll_o0_intra = """
define float @alloca_intra(float %x) {
entry:
  %slot = alloca float, align 4
  %sq = fmul float %x, %x
  store float %sq, ptr %slot, align 4
  %v = load float, ptr %slot, align 4
  %d = fsub float %v, %v
  ret float %d
}
"""
        fn_intra = parse_llvm_ir(ll_o0_intra).functions[0]
        self.assertEqual(verify_property_smt(fn_intra, "NO_UNEXPECTED_NAN", timeout_ms=5000).status, "SAT")

        ll_o0_cross = """
define float @alloca_cross(float %x) {
entry:
  %slot = alloca float, align 4
  %sq = fmul float %x, %x
  store float %sq, ptr %slot, align 4
  br label %next
next:
  %v = load float, ptr %slot, align 4
  %d = fsub float %v, %v
  ret float %d
}
"""
        fn_cross = parse_llvm_ir(ll_o0_cross).functions[0]
        res_cross = verify_property_smt(fn_cross, "NO_UNEXPECTED_NAN", timeout_ms=5000)
        self.assertNotEqual(res_cross.status, "UNSAT")
        self.assertEqual(res_cross.status, "UNKNOWN")

    def test_ptx_shared_and_local_memory_never_proves_unsat(self):
        ptx_shared_intra = """
.version 8.7
.target sm_90
.address_size 64
.visible .entry smem_intra(.param .u64 p0, .param .u64 p1) {
    .shared .f32 smem;
    .reg .f32 %f<8>;
    .reg .b64 %rd<4>;
    ld.global.f32 %f1, [%rd1];
    mul.f32 %f2, %f1, %f1;
    st.shared.f32 [smem], %f2;
    ld.shared.f32 %f4, [smem];
    sub.f32 %f5, %f4, %f4;
    st.global.f32 [%rd2], %f5;
    ret;
}
"""
        fn_si = parse_ptx(ptx_shared_intra).functions[0]
        self.assertEqual(verify_property_smt(fn_si, "NO_UNEXPECTED_NAN", timeout_ms=5000).status, "SAT")

        ptx_shared_barrier = """
.version 8.7
.target sm_90
.address_size 64
.visible .entry smem_barrier(.param .u64 p0, .param .u64 p1) {
    .shared .f32 smem;
    .reg .f32 %f<8>;
    .reg .b64 %rd<4>;
    ld.global.f32 %f1, [%rd1];
    mul.f32 %f2, %f1, %f1;
    st.shared.f32 [smem], %f2;
    bar.sync 0;
    ld.shared.f32 %f4, [smem];
    sub.f32 %f5, %f4, %f4;
    st.global.f32 [%rd2], %f5;
    ret;
}
"""
        fn_sb = parse_ptx(ptx_shared_barrier).functions[0]
        res_sb = verify_property_smt(fn_sb, "NO_UNEXPECTED_NAN", timeout_ms=5000)
        self.assertEqual(res_sb.status, "UNKNOWN")

        ptx_local_intra = """
.version 8.7
.target sm_90
.address_size 64
.visible .entry lmem_intra(.param .u64 p0, .param .u64 p1) {
    .local .align 4 .b8 __local_depot[4];
    .reg .f32 %f<8>;
    .reg .b64 %rd<4>;
    ld.global.f32 %f1, [%rd1];
    mul.f32 %f2, %f1, %f1;
    st.local.f32 [__local_depot], %f2;
    ld.local.f32 %f4, [__local_depot];
    sub.f32 %f5, %f4, %f4;
    st.global.f32 [%rd2], %f5;
    ret;
}
"""
        fn_li = parse_ptx(ptx_local_intra).functions[0]
        self.assertEqual(verify_property_smt(fn_li, "NO_UNEXPECTED_NAN", timeout_ms=5000).status, "SAT")

    # ------------------------------------------------------------------
    # Class 4: Contradictory PathGuard (LLVM merge, PTX back-edge, SMT vacuity)
    # ------------------------------------------------------------------
    def test_llvm_merge_block_no_contradictory_path_guard(self):
        ll_merge = """
define float @merge_diamond(float %x) {
entry:
  %c = fcmp ogt float %x, 0.0
  br i1 %c, label %merge, label %merge
merge:
  %sq = fmul float %x, %x
  %d = fsub float %sq, %sq
  ret float %d
}
"""
        fn_m = parse_llvm_ir(ll_merge).functions[0]
        self.assertEqual(verify_property_smt(fn_m, "NO_UNEXPECTED_NAN", timeout_ms=5000).status, "SAT")

        ll_two_arm_merge = """
define float @two_arm_merge(float %x) {
entry:
  %c = fcmp ogt float %x, 0.0
  br i1 %c, label %left, label %merge
left:
  br label %merge
merge:
  %sq = fmul float %x, %x
  %d = fsub float %sq, %sq
  ret float %d
}
"""
        fn_2 = parse_llvm_ir(ll_two_arm_merge).functions[0]
        self.assertEqual(verify_property_smt(fn_2, "NO_UNEXPECTED_NAN", timeout_ms=5000).status, "SAT")

    def test_ptx_loop_backedge_no_contradictory_path_guard(self):
        ptx_loop = """
.version 8.7
.target sm_90
.address_size 64
.visible .entry loop_backedge(.param .u64 p0, .param .u64 p1) {
    .reg .pred %p<2>;
    .reg .f32 %f<8>;
    .reg .b64 %rd<4>;
    ld.global.f32 %f1, [%rd1];
    setp.gt.f32 %p1, %f1, 0f00000000;
$L_loop:
    @%p1 bra $L_loop;
    @!%p1 bra $L_skip;
    mul.f32 %f2, %f1, %f1;
    sub.f32 %f3, %f2, %f2;
    st.global.f32 [%rd2], %f3;
$L_skip:
    ret;
}
"""
        fn_lp = parse_ptx(ptx_loop).functions[0]
        # Before the fix, `@%p1 bra $L_loop` leaked `!%p1` onto active_guards, which collided with
        # `@!%p1 bra $L_skip` (`%p1`) to produce a vacuous UNSAT on the broken `mul`/`sub` body!
        self.assertEqual(verify_property_smt(fn_lp, "NO_UNEXPECTED_NAN", timeout_ms=5000).status, "SAT")

    def test_smt_encoder_rejects_vacuous_contradictory_path_guard(self):
        fn_vac = NumFunction(
            name="synthetic_vacuous_guard",
            backend="llvm",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32),
                NumNode(id="z", op=NumOp.CONST, dtype=NumType.F32, const_val=0.0),
                NumNode(id="c", op=NumOp.CMP_GT, dtype=NumType.I1, args=("x", "z")),
                NumNode(id="sq", op=NumOp.MUL, dtype=NumType.F32, args=("x", "x")),
                NumNode(
                    id="diff",
                    op=NumOp.SUB,
                    dtype=NumType.F32,
                    args=("sq", "sq"),
                    path_preds=(
                        PathGuard(pred_id="c", expected_truth=True),
                        PathGuard(pred_id="c", expected_truth=False),
                    ),
                ),
            ),
            inputs=("x",),
            outputs=("diff",),
        )
        res = verify_property_smt(fn_vac, "NO_UNEXPECTED_NAN", timeout_ms=5000)
        self.assertEqual(res.status, "UNKNOWN")
        self.assertEqual(res.details.get("reason"), "vacuous_path_guard")


if __name__ == "__main__":
    unittest.main()
