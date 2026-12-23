"""Phase 3 Gate Tests: Golden Retrospective 6/6 + Cross-Backend Equivalence + 10/10 Healthy Controls.

Without any manual hint, verifies `IR -> Stage A -> Stage B (Z3 QF_FP + QF_BV + MPFR-200) -> Witness Minimizer`:
  - 6/6 original real-world bugs MUST return `SAT` with a bit-exact verified hex counterexample (`P0_FINITE_NORMAL_INPUT`)
  - 6/6 patched versions MUST return `UNSAT` (SAFE)
  - Cross-backend NVIDIA E4M3FN vs AMD E4M3FNUZ MUST synthesize a real divergence witness (`SAT`)
  - 10/10 healthy real cones MUST return `UNSAT` (0% false positive rate!)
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
from fpcert.ptx_frontend import parse_ptx
from fpcert.smt_encoder import (
    ALL_SAFETY_PROPERTIES,
    verify_cross_backend_equivalence,
    verify_function_all_properties,
    verify_property_smt,
)
from fpcert.triton_frontend import parse_triton_mlir
from fpcert.witness_minimizer import minimize_witness

from tests.test_numir_ptx_absint import (
    _BRANCH_GUARDED_RCP_PTX,
    _TRTLLM_FP4_CONVERTER_ORIG_PTX,
    _TRTLLM_FP4_CONVERTER_PATCHED_SFVALUE_PTX,
)
from tests.test_triton_llvm_frontends import (
    _C_NDTR_AND_GELU_SRC,
    _METAL_AIR_STEEL_ATTN_ORIG_LL,
    _METAL_AIR_STEEL_ATTN_PATCHED_LL,
    _SGLANG_ORIG_TRITON_SRC,
    _SGLANG_PATCHED_TRITON_SRC,
    _TRITON_MXFP_SHIFT_ORIG_SRC,
    _TRITON_MXFP_SHIFT_PATCHED_SRC,
)


class TestV300Phase3SMTGolden6AndControls(unittest.TestCase):
    def test_golden_1_trtllm_fp4_converter_ptx_sat_and_unsat(self):
        pos_scale = {"ld_2": (1.0, 100.0)}
        fn_orig = parse_ptx(_TRTLLM_FP4_CONVERTER_ORIG_PTX).functions[0]
        self.assertEqual(run_stage_a(fn_orig, input_bounds=pos_scale).status, "SUSPECT_CONES_FOUND")

        r_orig = verify_property_smt(fn_orig, "NO_SILENT_SATURATION_CORRUPTION", input_bounds=pos_scale)
        self.assertEqual(r_orig.status, "SAT")
        r_min = minimize_witness(fn_orig, r_orig, input_bounds=pos_scale)
        self.assertEqual(r_min.severity, "P0_FINITE_NORMAL_INPUT")
        self.assertEqual(r_min.witness_inputs["ld_1"], 0.0)
        self.assertEqual(r_min.witness_hex["ld_1"], "0x00000000")

        fn_pat = parse_ptx(_TRTLLM_FP4_CONVERTER_PATCHED_SFVALUE_PTX).functions[0]
        r_pat = verify_property_smt(fn_pat, "NO_SILENT_SATURATION_CORRUPTION", input_bounds=pos_scale)
        self.assertEqual(r_pat.status, "UNSAT")
        r_pat_nan = verify_property_smt(fn_pat, "NO_UNEXPECTED_NAN", input_bounds=pos_scale)
        self.assertEqual(r_pat_nan.status, "UNSAT")

    def _require_triton_or_uvx(self) -> None:
        import importlib.util
        if importlib.util.find_spec("triton") is None and shutil.which("uvx") is None:
            if os.environ.get("FPCERT_REQUIRE_TRITON") == "1":
                self.fail("triton or uvx is required when FPCERT_REQUIRE_TRITON=1")
            self.skipTest("triton/uvx not installed; set FPCERT_REQUIRE_TRITON=1 to require")

    def test_golden_2_sglang_triton_hash_topk_ttir_sat_and_unsat(self):
        self._require_triton_or_uvx()
        with tempfile.TemporaryDirectory(prefix="fpcert_g2_") as td:
            p_o, p_p = os.path.join(td, "o.py"), os.path.join(td, "p.py")
            with open(p_o, "w", encoding="utf-8") as f:
                f.write(_SGLANG_ORIG_TRITON_SRC)
            with open(p_p, "w", encoding="utf-8") as f:
                f.write(_SGLANG_PATCHED_TRITON_SRC)
            art_o = compile_triton_kernel_offline(p_o, "hash_topk_orig", {"logits_ptr": "*fp32", "out_ptr": "*fp32"}, {"BLOCK_K": 8})
            art_p = compile_triton_kernel_offline(p_p, "hash_topk_patched", {"logits_ptr": "*fp32", "out_ptr": "*fp32"}, {"BLOCK_K": 8})

            fn_orig = parse_triton_mlir(art_o.ttir).functions[0]
            r_orig = verify_property_smt(fn_orig, "NO_UNEXPECTED_NAN")
            self.assertEqual(r_orig.status, "SAT")
            r_min = minimize_witness(fn_orig, r_orig)
            self.assertEqual(r_min.severity, "P0_FINITE_NORMAL_INPUT")
            self.assertEqual(r_min.observed_output, "nan")

            fn_pat = parse_triton_mlir(art_p.ttir).functions[0]
            self.assertEqual(verify_property_smt(fn_pat, "NO_UNEXPECTED_NAN").status, "UNSAT")
            self.assertEqual(verify_property_smt(fn_pat, "NO_CATASTROPHIC_CANCELLATION").status, "UNSAT")

    def test_golden_3_triton_mxfp_shift_ub_amd_gfx942_sat_and_unsat(self):
        self._require_triton_or_uvx()
        with tempfile.TemporaryDirectory(prefix="fpcert_g3_") as td:
            p_o, p_p = os.path.join(td, "o.py"), os.path.join(td, "p.py")
            with open(p_o, "w", encoding="utf-8") as f:
                f.write(_TRITON_MXFP_SHIFT_ORIG_SRC)
            with open(p_p, "w", encoding="utf-8") as f:
                f.write(_TRITON_MXFP_SHIFT_PATCHED_SRC)
            art_o = compile_triton_kernel_offline(
                p_o, "mxfp_shift_orig",
                {"val_ptr": "*i32", "exp_ptr": "*i32", "out_ptr": "*i32"}, {"BLOCK": 16},
                backend="hip", arch="gfx942",
            )
            art_p = compile_triton_kernel_offline(
                p_p, "mxfp_shift_patched",
                {"val_ptr": "*i32", "exp_ptr": "*i32", "out_ptr": "*i32"}, {"BLOCK": 16},
                backend="hip", arch="gfx942",
            )
            fn_orig = parse_triton_mlir(art_o.ttir).functions[0]
            r_orig = verify_property_smt(fn_orig, "NO_SHIFT_UB")
            self.assertEqual(r_orig.status, "SAT")
            r_min = minimize_witness(fn_orig, r_orig)
            self.assertEqual(r_min.severity, "P0_FINITE_NORMAL_INPUT")

            fn_pat = parse_triton_mlir(art_p.ttir).functions[0]
            self.assertEqual(verify_property_smt(fn_pat, "NO_SHIFT_UB").status, "UNSAT")

    def test_golden_4_and_5_pytorch_ndtr_and_onednn_gelu_clang_llvm_sat_and_unsat(self):
        clang = shutil.which("clang")
        self.assertIsNotNone(clang)
        with tempfile.TemporaryDirectory(prefix="fpcert_g45_") as td:
            c_p, ll_p = os.path.join(td, "k.c"), os.path.join(td, "k.ll")
            with open(c_p, "w", encoding="utf-8") as f:
                f.write(_C_NDTR_AND_GELU_SRC)
            subprocess.run([clang, "-S", "-emit-llvm", "-O2", c_p, "-o", ll_p], check=True)
            with open(ll_p, "r", encoding="utf-8") as f:
                mod = parse_llvm_ir(f.read(), source_file=ll_p)

            # Golden 4: PyTorch special.ndtr
            fn_ndtr_o = mod.get_function("pytorch_ndtr_orig")
            fn_ndtr_p = mod.get_function("pytorch_ndtr_patched")
            r4_o = minimize_witness(fn_ndtr_o, verify_property_smt(fn_ndtr_o, "NO_CATASTROPHIC_CANCELLATION"))
            self.assertEqual(r4_o.status, "SAT")
            self.assertEqual(r4_o.severity, "P0_FINITE_NORMAL_INPUT")
            self.assertGreater(r4_o.mpfr_rel_err, 0.99)
            self.assertEqual(verify_property_smt(fn_ndtr_p, "NO_CATASTROPHIC_CANCELLATION").status, "UNSAT")

            # Golden 5: oneDNN gelu_erf
            fn_gelu_o = mod.get_function("onednn_gelu_erf_orig")
            fn_gelu_p = mod.get_function("onednn_gelu_erf_patched")
            r5_o = minimize_witness(fn_gelu_o, verify_property_smt(fn_gelu_o, "NO_CATASTROPHIC_CANCELLATION"))
            self.assertEqual(r5_o.status, "SAT")
            self.assertEqual(r5_o.severity, "P0_FINITE_NORMAL_INPUT")
            self.assertGreater(r5_o.mpfr_rel_err, 0.99)
            self.assertEqual(verify_property_smt(fn_gelu_p, "NO_CATASTROPHIC_CANCELLATION").status, "UNSAT")

    def test_golden_6_mlx_steel_attention_metal_air_sat_and_unsat(self):
        fn_orig = parse_llvm_ir(_METAL_AIR_STEEL_ATTN_ORIG_LL).functions[0]
        r_orig = verify_property_smt(fn_orig, "NO_UNEXPECTED_NAN", allow_neginf_inputs=("arg_1",))
        self.assertEqual(r_orig.status, "SAT")
        r_min = minimize_witness(fn_orig, r_orig, allow_neginf_inputs=("arg_1",))
        self.assertEqual(r_min.severity, "P0_FINITE_NORMAL_INPUT")
        self.assertEqual(r_min.witness_hex["arg_1"], "0xff800000")

        fn_pat = parse_llvm_ir(_METAL_AIR_STEEL_ATTN_PATCHED_LL).functions[0]
        # Under realistic bounded V (|val| <= 1e6), 32-lane air.simd_sum cannot overflow to (+Inf)+(-Inf)=NaN -> UNSAT!
        r_pat = verify_property_smt(
            fn_pat,
            "NO_UNEXPECTED_NAN",
            input_bounds={"arg_2": (-1e6, 1e6)},
            allow_neginf_inputs=("arg_1",),
        )
        self.assertEqual(r_pat.status, "UNSAT")
        # Soundness check: WITHOUT V bounds (±3.4e38), 4 lanes [+2e38,+2e38,-2e38,-2e38] really CAN
        # overflow simd_sum to (+Inf)+(-Inf)=NaN, so the verifier MUST NOT return false UNSAT!
        r_pat_unbounded = verify_property_smt(fn_pat, "NO_UNEXPECTED_NAN", allow_neginf_inputs=("arg_1",))
        self.assertNotEqual(r_pat_unbounded.status, "UNSAT")

    def test_property_6_cross_backend_fp8_e4m3fn_vs_e4m3fnuz_divergence(self):
        ttir_nv = """
        module {
          tt.func public @cast_nv(%x: f32) {
            %q = tt.fp_to_fp %x : f32 -> f8E4M3FN
            %y = arith.extf %q : f8E4M3FN to f32
            tt.return
          }
        }
        """
        ttir_amd = """
        module {
          tt.func public @cast_amd(%x: f32) {
            %q = tt.fp_to_fp %x : f32 -> f8E4M3FNUZ
            %y = arith.extf %q : f8E4M3FNUZ to f32
            tt.return
          }
        }
        """
        fn_nv = parse_triton_mlir(ttir_nv).functions[0]
        fn_amd = parse_triton_mlir(ttir_amd).functions[0]
        res = verify_cross_backend_equivalence(
            fn_nv, fn_amd, abs_tol=1.0, input_bounds={"arg_1": (-448.0, 448.0)}
        )
        self.assertEqual(res.status, "SAT")
        x_val = abs(float(res.witness_inputs["arg_1"]))
        self.assertGreater(x_val, 240.0)
        self.assertLessEqual(x_val, 448.0)

    def test_10_of_10_healthy_real_controls_all_unsat(self):
        """Mandatory negative control: 10/10 healthy real cones MUST return UNSAT (0% FP rate)."""
        healthy_cases = [
            # 1. Guarded quantization.cuh SFValue != 0.0f ? rcp(SFValue) : 0.0f
            ("ptx", _TRTLLM_FP4_CONVERTER_PATCHED_SFVALUE_PTX, {"ld_2": (1.0, 100.0)}),
            # 2. fused_add_rmsnorm_fp8_block_quant with fmaxf(lamax, 1e-4f) floor
            ("ptx", """
                .version 8.7
                .target sm_90
                .visible .entry rmsnorm_fp8_floored(.param .u64 p1) {
                    .reg .f32 %f<6>; .reg .b64 %rd<2>;
                    ld.global.f32 %f1, [%rd1];
                    abs.f32 %f2, %f1;
                    max.f32 %f3, %f2, 0f38D1B717;
                    rcp.approx.ftz.f32 %f4, %f3;
                    mul.f32 %f5, %f1, %f4;
                    st.global.f32 [%rd1], %f5;
                    ret;
                }
            """, None),
            # 3. RMSNorm rsqrt(x*x + 1e-6)
            ("llvm", """
                define float @rmsnorm_safe(float %x) {
                entry:
                  %sq = fmul float %x, %x
                  %v = fadd float %sq, 1.000000e-06
                  %inv = call float @llvm.sqrt.f32(float %v)
                  %out = fdiv float %x, %inv
                  ret float %out
                }
            """, {"arg_1": (-1e6, 1e6)}),
            # 4. LayerNorm rsqrt(max(var, 0.0) + 1e-5)
            ("llvm", """
                define float @layernorm_safe(float %var) {
                entry:
                  %clamped = call float @llvm.maxnum.f32(float %var, float 0.0)
                  %v = fadd float %clamped, 1.000000e-05
                  %s = call float @llvm.sqrt.f32(float %v)
                  %inv = fdiv float 1.0, %s
                  ret float %inv
                }
            """, {"arg_1": (-1e6, 1e6)}),
            # 5. Guarded vLLM fp8_reciprocal_scale (scale == 0.0f ? 0.0f : 1.0f / scale)
            ("ptx", """
                .version 8.7
                .target sm_90
                .visible .entry fp8_reciprocal_scale_safe(.param .u64 p1) {
                    .reg .pred %p<2>; .reg .f32 %f<5>; .reg .b64 %rd<2>;
                    ld.global.f32 %f1, [%rd1];
                    setp.eq.f32 %p1, %f1, 0f00000000;
                    div.rn.f32 %f2, 0f3F800000, %f1;
                    selp.f32 %f3, 0f00000000, %f2, %p1;
                    st.global.f32 [%rd1], %f3;
                    ret;
                }
            """, None),
            # 6. Safe masked 32-bit shift `(sh & 31)` in Triton MLIR
            ("ttir", """
                module {
                  tt.func public @safe_masked_shift(%x: i32, %sh: i32) {
                    %c31 = arith.constant 31 : i32
                    %s = arith.andi %sh, %c31 : i32
                    %y = arith.shrsi %x, %s : i32
                    tt.return
                  }
                }
            """, None),
            # 7. Safe clamped 64-bit shift `min(max(s, 0), 63)` in LLVM IR
            ("llvm", """
                define i64 @safe_clamped_shift64(i64 %x, i64 %s) {
                entry:
                  %c0 = icmp slt i64 %s, 0
                  %s1 = select i1 %c0, i64 0, i64 %s
                  %c63 = icmp sgt i64 %s1, 63
                  %s2 = select i1 %c63, i64 63, i64 %s1
                  %y = shl i64 %x, %s2
                  ret i64 %y
                }
            """, None),
            # 8. Safe erfc(-x / sqrt(2)) * 0.5
            ("llvm", """
                define float @safe_erfc_ndtr(float %x) {
                entry:
                  %nx = fmul float %x, -7.07106781e-01
                  %e = call float @erfcf(float %nx)
                  %y = fmul float %e, 5.000000e-01
                  ret float %y
                }
            """, None),
            # 9. Softmax renormalization with positive epsilon `sum + 1e-20`
            ("ttir", """
                module {
                  tt.func public @safe_renorm(%w: f32) {
                    %c0 = arith.constant 0.0 : f32
                    %ceps = arith.constant 1.0e-20 : f32
                    %wp = arith.maximumf %w, %c0 : f32
                    %den = arith.addf %wp, %ceps : f32
                    %y = arith.divf %wp, %den : f32
                    tt.return
                  }
                }
            """, {"arg_1": (-1e6, 1e6)}),
            # 10. Branch-guarded PTX rcp (`@%p1 bra $L_ZERO; rcp.approx.f32 ...`)
            ("ptx", _BRANCH_GUARDED_RCP_PTX, None),
        ]

        self.assertEqual(len(healthy_cases), 10)
        for idx, (kind, src, bnds) in enumerate(healthy_cases, 1):
            if kind == "ptx":
                fn = parse_ptx(src).functions[0]
            elif kind == "ttir":
                fn = parse_triton_mlir(src).functions[0]
            else:
                fn = parse_llvm_ir(src).functions[0]
            results = verify_function_all_properties(fn, properties=ALL_SAFETY_PROPERTIES, input_bounds=bnds)
            sat_hits = [r for r in results if r.status == "SAT"]
            self.assertEqual(
                sat_hits, [],
                f"Healthy control #{idx} ({fn.name}) had false positive SAT: {sat_hits}",
            )


if __name__ == "__main__":
    unittest.main()
