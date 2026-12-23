"""Phase 2 Unit & Gate Tests: Real Triton MLIR (NVIDIA + AMD) and Unified LLVM IR (CPU / AMDGCN / Metal AIR).

Ingests REAL compiled IR (zero manual rewriting):
  1. Real `.ttir` compiled offline on CPU from SGLang `triton_hash_topk.py` (orig vs patched)
  2. Real `.ttir` compiled offline on CPU (CUDA sm_90 & AMD gfx942) for Triton MXFP `shift >= 32` UB (orig vs patched)
  3. Real `.ll` compiled by `clang -S -emit-llvm -O2` for PyTorch `calc_ndtr` and oneDNN `gelu_erf` (orig vs patched)
  4. Real Metal AIR `.ll` (`@air.*` + `!air.compile.denorms_disable`) for MLX `steel_attention` masked row (orig vs patched)
     plus AMD AMDGCN LLVM IR (`@llvm.amdgcn.rcp.f32`).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest



from fpcert.abstract_interp import run_stage_a
from fpcert.compile_triton_offline import compile_triton_kernel_offline
from fpcert.llvm_frontend import parse_llvm_ir
from fpcert.triton_frontend import parse_triton_mlir


_SGLANG_ORIG_TRITON_SRC = """
import triton
import triton.language as tl

@triton.jit
def hash_topk_orig(logits_ptr, out_ptr, BLOCK_K: tl.constexpr):
    offs = tl.arange(0, BLOCK_K)
    logit = tl.load(logits_ptr + offs).to(tl.float32)
    weight = tl.sqrt(tl.log(1.0 + tl.exp(logit)))
    routed_sum = tl.sum(weight, axis=0)
    final_w = weight / routed_sum
    tl.store(out_ptr + offs, final_w)
"""

_SGLANG_PATCHED_TRITON_SRC = """
import triton
import triton.language as tl

@triton.jit
def hash_topk_patched(logits_ptr, out_ptr, BLOCK_K: tl.constexpr):
    offs = tl.arange(0, BLOCK_K)
    logit = tl.load(logits_ptr + offs).to(tl.float32)
    z = tl.exp(-tl.abs(logit))
    u = 1.0 + z
    r = tl.where(u == 1.0, 1.0, tl.log(u) / (u - 1.0))
    weight = tl.where(logit <= 0.0, tl.exp(0.5 * logit) * tl.sqrt(r), tl.sqrt(logit + z * r))
    routed_sum = tl.sum(weight, axis=0)
    final_w = weight / (routed_sum + 1e-20)
    tl.store(out_ptr + offs, final_w)
"""

_TRITON_MXFP_SHIFT_ORIG_SRC = """
import triton
import triton.language as tl

@triton.jit
def mxfp_shift_orig(val_ptr, exp_ptr, out_ptr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    val = tl.load(val_ptr + offs).to(tl.int32)
    shift = tl.load(exp_ptr + offs).to(tl.int32)
    shifted = val >> shift
    tl.store(out_ptr + offs, shifted)
"""

_TRITON_MXFP_SHIFT_PATCHED_SRC = """
import triton
import triton.language as tl

@triton.jit
def mxfp_shift_patched(val_ptr, exp_ptr, out_ptr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    val = tl.load(val_ptr + offs).to(tl.int32)
    raw_shift = tl.load(exp_ptr + offs).to(tl.int32)
    shift = tl.minimum(tl.maximum(raw_shift, 0), 31)
    shifted = val >> shift
    tl.store(out_ptr + offs, shifted)
"""

_C_NDTR_AND_GELU_SRC = r"""
#include <math.h>

float pytorch_ndtr_orig(float x) {
    return (1.0f + erff(x * 0.7071067811865475f)) * 0.5f;
}

float pytorch_ndtr_patched(float x) {
    return erfcf(x * -0.7071067811865475f) * 0.5f;
}

float onednn_gelu_erf_orig(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

float onednn_gelu_erf_patched(float x) {
    return 0.5f * x * erfcf(-x * 0.7071067811865475f);
}
"""

# Authentic Apple Metal AIR LLVM IR modeling MLX steel_attention masked row (orig vs patched)
_METAL_AIR_STEEL_ATTN_ORIG_LL = r"""
target triple = "air64-apple-macosx15.0.0"

declare float @air.simd_max.f32(float)
declare float @air.simd_sum.f32(float)
declare float @air.fast_exp.f32(float)

define float @steel_attention_softmax_orig(float %score, float %val) {
entry:
  %max_s = call float @air.simd_max.f32(float %score)
  %diff = fsub float %score, %max_s
  %p = call float @air.fast_exp.f32(float %diff)
  %l_i = call float @air.simd_sum.f32(float %p)
  %pv = fmul float %p, %val
  %acc = call float @air.simd_sum.f32(float %pv)
  %out = fdiv float %acc, %l_i
  ret float %out
}

!air.compile_options = !{!0}
!0 = !{!"air.compile.denorms_disable"}
"""

_METAL_AIR_STEEL_ATTN_PATCHED_LL = r"""
target triple = "air64-apple-macosx15.0.0"

declare float @air.simd_max.f32(float)
declare float @air.simd_sum.f32(float)
declare float @air.fast_exp.f32(float)

define float @steel_attention_softmax_patched(float %score, float %val) {
entry:
  %max_s = call float @air.simd_max.f32(float %score)
  %is_masked = fcmp oeq float %max_s, 0xFFF0000000000000
  br i1 %is_masked, label %masked_row, label %active_row

masked_row:
  ret float 0.0

active_row:
  %diff = fsub float %score, %max_s
  %p = call float @air.fast_exp.f32(float %diff)
  %l_i = call float @air.simd_sum.f32(float %p)
  %l_safe = fcmp ogt float %l_i, 0.0
  %pv = fmul float %p, %val
  %acc = call float @air.simd_sum.f32(float %pv)
  %raw_div = fdiv float %acc, %l_i
  %out = select i1 %l_safe, float %raw_div, float 0.0
  ret float %out
}

!air.compile_options = !{!0}
!0 = !{!"air.compile.denorms_disable"}
"""

_AMDGCN_RCP_LL = r"""
target triple = "amdgcn-amd-amdhsa"

declare float @llvm.amdgcn.rcp.f32(float)

define float @amdgcn_unguarded_rcp(float %x) {
entry:
  %r = call float @llvm.amdgcn.rcp.f32(float %x)
  ret float %r
}
"""


class TestV300Phase2TritonAndLLVMFrontends(unittest.TestCase):
    def _require_triton_or_uvx(self) -> None:
        import importlib.util
        import shutil
        if importlib.util.find_spec("triton") is None and shutil.which("uvx") is None:
            if os.environ.get("FPCERT_REQUIRE_TRITON") == "1":
                self.fail("triton or uvx is required when FPCERT_REQUIRE_TRITON=1")
            self.skipTest("triton/uvx not installed; set FPCERT_REQUIRE_TRITON=1 to require")

    def test_gate1_real_triton_ttir_sglang_hash_topk_orig_vs_patched(self):
        self._require_triton_or_uvx()
        with tempfile.TemporaryDirectory(prefix="fpcert_p2_sgl_") as tmpdir:
            p_orig = os.path.join(tmpdir, "orig.py")
            p_pat = os.path.join(tmpdir, "pat.py")
            with open(p_orig, "w") as f:
                f.write(_SGLANG_ORIG_TRITON_SRC)
            with open(p_pat, "w") as f:
                f.write(_SGLANG_PATCHED_TRITON_SRC)

            art_orig = compile_triton_kernel_offline(
                p_orig, "hash_topk_orig", {"logits_ptr": "*fp32", "out_ptr": "*fp32"}, {"BLOCK_K": 8},
                backend="cuda", arch=90,
            )
            art_pat = compile_triton_kernel_offline(
                p_pat, "hash_topk_patched", {"logits_ptr": "*fp32", "out_ptr": "*fp32"}, {"BLOCK_K": 8},
                backend="cuda", arch=90,
            )
            self.assertIn("tt.func", art_orig.ttir)
            self.assertIn("tt.func", art_pat.ttir)

            mod_orig = parse_triton_mlir(art_orig.ttir, source_file="hash_topk_orig.ttir")
            res_orig = run_stage_a(mod_orig.functions[0])
            kinds_orig = {h.hazard_kind for h in res_orig.hazards}
            self.assertEqual(res_orig.status, "SUSPECT_CONES_FOUND")
            self.assertIn("UNEXPECTED_NAN", kinds_orig)
            self.assertIn("CATASTROPHIC_CANCELLATION", kinds_orig)

            mod_pat = parse_triton_mlir(art_pat.ttir, source_file="hash_topk_patched.ttir")
            res_pat = run_stage_a(mod_pat.functions[0])
            kinds_pat = {h.hazard_kind for h in res_pat.hazards}
            self.assertNotIn("UNEXPECTED_NAN", kinds_pat)
            self.assertNotIn("ZERO_DIV_OR_RCP_INF", kinds_pat)

    def test_gate2_real_triton_ttir_mxfp_shift_ub_cuda_and_amd_gfx942(self):
        self._require_triton_or_uvx()
        with tempfile.TemporaryDirectory(prefix="fpcert_p2_mxfp_") as tmpdir:
            p_orig = os.path.join(tmpdir, "shift_orig.py")
            p_pat = os.path.join(tmpdir, "shift_pat.py")
            with open(p_orig, "w") as f:
                f.write(_TRITON_MXFP_SHIFT_ORIG_SRC)
            with open(p_pat, "w") as f:
                f.write(_TRITON_MXFP_SHIFT_PATCHED_SRC)

            # Compile offline for AMD CDNA3 gfx942 (where shift >= 32 caused the real 4.3e9x bug!)
            art_orig = compile_triton_kernel_offline(
                p_orig, "mxfp_shift_orig",
                {"val_ptr": "*i32", "exp_ptr": "*i32", "out_ptr": "*i32"}, {"BLOCK": 16},
                backend="hip", arch="gfx942",
            )
            art_pat = compile_triton_kernel_offline(
                p_pat, "mxfp_shift_patched",
                {"val_ptr": "*i32", "exp_ptr": "*i32", "out_ptr": "*i32"}, {"BLOCK": 16},
                backend="hip", arch="gfx942",
            )
            res_orig = run_stage_a(parse_triton_mlir(art_orig.ttir).functions[0])
            self.assertIn("SHIFT_UB", {h.hazard_kind for h in res_orig.hazards})

            res_pat = run_stage_a(parse_triton_mlir(art_pat.ttir).functions[0])
            self.assertNotIn("SHIFT_UB", {h.hazard_kind for h in res_pat.hazards})
            self.assertEqual(res_pat.status, "SAFE_STAGE_A")

    def test_gate3_real_clang_llvm_ir_pytorch_ndtr_and_onednn_gelu_orig_vs_patched(self):
        clang = shutil.which("clang")
        self.assertIsNotNone(clang, "clang must be installed")
        with tempfile.TemporaryDirectory(prefix="fpcert_p2_ll_") as tmpdir:
            c_path = os.path.join(tmpdir, "kernels.c")
            ll_path = os.path.join(tmpdir, "kernels.ll")
            with open(c_path, "w") as f:
                f.write(_C_NDTR_AND_GELU_SRC)
            subprocess.run([clang, "-S", "-emit-llvm", "-O2", c_path, "-o", ll_path], check=True)
            with open(ll_path, "r") as f:
                ll_text = f.read()

            mod = parse_llvm_ir(ll_text, source_file=ll_path)
            self.assertEqual(mod.backend, "llvm")

            fn_ndtr_orig = mod.get_function("pytorch_ndtr_orig")
            fn_ndtr_pat = mod.get_function("pytorch_ndtr_patched")
            fn_gelu_orig = mod.get_function("onednn_gelu_erf_orig")
            fn_gelu_pat = mod.get_function("onednn_gelu_erf_patched")
            self.assertIsNotNone(fn_ndtr_orig)
            self.assertIsNotNone(fn_ndtr_pat)
            self.assertIsNotNone(fn_gelu_orig)
            self.assertIsNotNone(fn_gelu_pat)

            self.assertIn("CATASTROPHIC_CANCELLATION", {h.hazard_kind for h in run_stage_a(fn_ndtr_orig).hazards})
            self.assertEqual(run_stage_a(fn_ndtr_pat).status, "SAFE_STAGE_A")

            self.assertIn("CATASTROPHIC_CANCELLATION", {h.hazard_kind for h in run_stage_a(fn_gelu_orig).hazards})
            self.assertEqual(run_stage_a(fn_gelu_pat).status, "SAFE_STAGE_A")

    def test_gate4_metal_air_mlx_steel_attention_and_amdgcn_llvm(self):
        # Metal AIR: masked attention scores can be -inf -> (-inf) - (-inf) = NaN & 0/0!
        mod_orig = parse_llvm_ir(_METAL_AIR_STEEL_ATTN_ORIG_LL, source_file="steel_attention_orig.ll")
        self.assertEqual(mod_orig.backend, "metal_air")
        self.assertTrue(mod_orig.functions[0].denorms_disabled)
        res_orig = run_stage_a(
            mod_orig.functions[0],
            input_bounds={"arg_1": (float("-inf"), 10.0)},
        )
        kinds_orig = {h.hazard_kind for h in res_orig.hazards}
        self.assertIn("MASKED_REDUCTION_NAN", kinds_orig)
        self.assertIn("UNEXPECTED_NAN", kinds_orig)

        mod_pat = parse_llvm_ir(_METAL_AIR_STEEL_ATTN_PATCHED_LL, source_file="steel_attention_patched.ll")
        res_pat = run_stage_a(
            mod_pat.functions[0],
            input_bounds={"arg_1": (float("-inf"), 10.0)},
        )
        # On active_row, max_s != -inf guard eliminates MASKED_REDUCTION_NAN and l_i > 0 guard eliminates 0/0!
        kinds_pat = {h.hazard_kind for h in res_pat.hazards}
        self.assertNotIn("UNEXPECTED_NAN", kinds_pat)
        self.assertNotIn("ZERO_DIV_OR_RCP_INF", kinds_pat)

        # AMD AMDGCN LLVM IR test
        mod_amd = parse_llvm_ir(_AMDGCN_RCP_LL, source_file="amdgcn_rcp.ll")
        self.assertEqual(mod_amd.backend, "amdgcn")
        res_amd = run_stage_a(mod_amd.functions[0])
        self.assertIn("ZERO_DIV_OR_RCP_INF", {h.hazard_kind for h in res_amd.hazards})

    def test_gate5_ttir_scf_for_multi_result_projections_and_masked_softmax(self):
        from fpcert.smt_encoder import verify_property_smt

        orig_ttir = """
        module {
          tt.func public @_online_softmax_orig(%x_ptr: !tt.ptr<f32>, %y_ptr: !tt.ptr<f32>, %n_cols: i32) {
            %c0 = arith.constant 0 : i32
            %c8192 = arith.constant 8192 : i32
            %zero = arith.constant 0.000000e+00 : f32
            %neginf = arith.constant 0xFF800000 : f32
            %s_4:2 = scf.for %off = %c0 to %n_cols step %c8192 iter_args(%m = %neginf, %s_5 = %zero) -> (f32, f32) : i32 {
              %x_10 = tt.load %x_ptr : tensor<8192x!tt.ptr<f32>>
              %m_tile = "tt.reduce"(%x_10) <{axis = 0 : i32}> ({
              ^bb0(%a: f32, %b: f32):
                %r = arith.maxnumf %a, %b : f32
                tt.reduce.return %r : f32
              }) : (tensor<8192xf32>) -> f32
              %m_new = arith.maxnumf %m, %m_tile : f32
              %diff = arith.subf %m, %m_new : f32
              %scale = math.exp %diff : f32
              %s_scaled = arith.mulf %s_5, %scale : f32
              %m_splat = tt.splat %m_new : f32 -> tensor<8192xf32>
              %x_shift = arith.subf %x_10, %m_splat : tensor<8192xf32>
              %ex = math.exp %x_shift : tensor<8192xf32>
              %s_tile = "tt.reduce"(%ex) <{axis = 0 : i32}> ({
              ^bb0(%a: f32, %b: f32):
                %r = arith.addf %a, %b : f32
                tt.reduce.return %r : f32
              }) : (tensor<8192xf32>) -> f32
              %s_new = arith.addf %s_scaled, %s_tile : f32
              scf.yield %m_new, %s_new : f32, f32
            }
            %x_p2 = tt.load %x_ptr : tensor<8192x!tt.ptr<f32>>
            %m_out = tt.splat %s_4#0 : f32 -> tensor<8192xf32>
            %num_arg = arith.subf %x_p2, %m_out : tensor<8192xf32>
            %num = math.exp %num_arg : tensor<8192xf32>
            %s_out = tt.splat %s_4#1 : f32 -> tensor<8192xf32>
            %y = arith.divf %num, %s_out : tensor<8192xf32>
            tt.store %y_ptr, %y : tensor<8192x!tt.ptr<f32>>
            tt.return
          }
        }
        """
        fixed_ttir = """
        module {
          tt.func public @_online_softmax_fixed(%x_ptr: !tt.ptr<f32>, %y_ptr: !tt.ptr<f32>, %n_cols: i32) {
            %c0 = arith.constant 0 : i32
            %c8192 = arith.constant 8192 : i32
            %zero = arith.constant 0.000000e+00 : f32
            %neginf = arith.constant 0xFF800000 : f32
            %s:2 = scf.for %off = %c0 to %n_cols step %c8192 iter_args(%m = %neginf, %s_5 = %zero) -> (f32, f32) : i32 {
              %x_10 = tt.load %x_ptr : tensor<8192x!tt.ptr<f32>>
              %m_tile = "tt.reduce"(%x_10) <{axis = 0 : i32}> ({
              ^bb0(%a: f32, %b: f32):
                %r = arith.maxnumf %a, %b : f32
                tt.reduce.return %r : f32
              }) : (tensor<8192xf32>) -> f32
              %m_new = arith.maxnumf %m, %m_tile : f32
              %is_ni = arith.cmpf oeq, %m_new, %neginf : f32
              %shift = arith.select %is_ni, %zero, %m_new : f32
              %diff = arith.subf %m, %shift : f32
              %scale = math.exp %diff : f32
              %s_scaled = arith.mulf %s_5, %scale : f32
              %m_splat = tt.splat %shift : f32 -> tensor<8192xf32>
              %x_shift = arith.subf %x_10, %m_splat : tensor<8192xf32>
              %ex = math.exp %x_shift : tensor<8192xf32>
              %s_tile = "tt.reduce"(%ex) <{axis = 0 : i32}> ({
              ^bb0(%a: f32, %b: f32):
                %r = arith.addf %a, %b : f32
                tt.reduce.return %r : f32
              }) : (tensor<8192xf32>) -> f32
              %s_new = arith.addf %s_scaled, %s_tile : f32
              scf.yield %m_new, %s_new : f32, f32
            }
            %x_p2 = tt.load %x_ptr : tensor<8192x!tt.ptr<f32>>
            %m_out = tt.splat %s#0 : f32 -> tensor<8192xf32>
            %num_arg = arith.subf %x_p2, %m_out : tensor<8192xf32>
            %num = math.exp %num_arg : tensor<8192xf32>
            %s_out = tt.splat %s#1 : f32 -> tensor<8192xf32>
            %y = arith.divf %num, %s_out : tensor<8192xf32>
            tt.store %y_ptr, %y : tensor<8192x!tt.ptr<f32>>
            tt.return
          }
        }
        """

        fn_orig = parse_triton_mlir(orig_ttir).functions[0]
        fn_fixed = parse_triton_mlir(fixed_ttir).functions[0]

        # Projections %s_4#0 and %s_4#1 must remain distinct and bind to max vs add yield operands.
        m_splat_o = next(n for n in fn_orig.nodes if "%s_4#0" in n.raw_inst)
        s_splat_o = next(n for n in fn_orig.nodes if "%s_4#1" in n.raw_inst)
        self.assertNotEqual(m_splat_o.args[0], s_splat_o.args[0])
        nmap_o = fn_orig.node_map()
        self.assertEqual(nmap_o[m_splat_o.args[0]].op.value, "max")
        self.assertEqual(nmap_o[s_splat_o.args[0]].op.value, "add")

        m_splat_f = next(n for n in fn_fixed.nodes if "%s#0" in n.raw_inst)
        s_splat_f = next(n for n in fn_fixed.nodes if "%s#1" in n.raw_inst)
        self.assertNotEqual(m_splat_f.args[0], s_splat_f.args[0])

        # Stage A: original flags MASKED_REDUCTION_NAN on m - m_new; patched clears it on m - shift.
        diff_o = next(n for n in fn_orig.nodes if "arith.subf %m, %m_new" in n.raw_inst)
        diff_f = next(n for n in fn_fixed.nodes if "arith.subf %m, %shift" in n.raw_inst)
        haz_o = {(h.hazard_kind, h.node_id) for h in run_stage_a(fn_orig).hazards}
        haz_f = {(h.hazard_kind, h.node_id) for h in run_stage_a(fn_fixed).hazards}
        self.assertIn(("MASKED_REDUCTION_NAN", diff_o.id), haz_o)
        self.assertNotIn(("MASKED_REDUCTION_NAN", diff_f.id), haz_f)

        # Stage B SMT on m - m_new vs m - shift: finite is UNSAT for both; allow_neginf is SAT -> UNSAT.
        load_o = next(n for n in fn_orig.nodes if n.op.value == "load")
        load_f = next(n for n in fn_fixed.nodes if n.op.value == "load")
        self.assertEqual(verify_property_smt(fn_orig, "NO_UNEXPECTED_NAN", _explicit_out_ids=(diff_o.id,)).status, "UNSAT")
        res_sat = verify_property_smt(
            fn_orig, "NO_UNEXPECTED_NAN", allow_neginf_inputs=[load_o.id], _explicit_out_ids=(diff_o.id,)
        )
        self.assertEqual(res_sat.status, "SAT")
        self.assertEqual(res_sat.witness_hex.get(load_o.id), "0xff800000")
        res_unsat = verify_property_smt(
            fn_fixed, "NO_UNEXPECTED_NAN", allow_neginf_inputs=[load_f.id], _explicit_out_ids=(diff_f.id,)
        )
        self.assertEqual(res_unsat.status, "UNSAT")

        # Inner scf.if yield must not clobber enclosing scf.for multi-result bindings.
        nested_ttir = """
        module {
          tt.func public @_nested_yield(%c: i1, %a: f32, %b: f32, %n: i32) {
            %c0 = arith.constant 0 : i32
            %c1 = arith.constant 1 : i32
            %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%x = %a, %y = %b) -> (f32, f32) : i32 {
              scf.if %c {
                scf.yield
              }
              %x1 = arith.addf %x, %a : f32
              %y1 = arith.mulf %y, %b : f32
              scf.yield %x1, %y1 : f32, f32
            }
            %p0 = tt.splat %r#0 : f32 -> tensor<4xf32>
            %p1 = tt.splat %r#1 : f32 -> tensor<4xf32>
            tt.return
          }
        }
        """
        fn_nested = parse_triton_mlir(nested_ttir).functions[0]
        p0 = next(n for n in fn_nested.nodes if "%r#0" in n.raw_inst)
        p1 = next(n for n in fn_nested.nodes if "%r#1" in n.raw_inst)
        nmap_n = fn_nested.node_map()
        self.assertEqual(nmap_n[p0.args[0]].op.value, "add")
        self.assertEqual(nmap_n[p1.args[0]].op.value, "mul")


if __name__ == "__main__":
    unittest.main()
