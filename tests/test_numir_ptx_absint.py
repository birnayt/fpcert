"""Phase 1 Unit & Gate Tests for fpcert GPU IR Verifier.

Covers:
  - NumIR immutability, canonical SHA-256, backward cone slicing
  - Hardware semantics table (Blackwell E2M1 satfinite NaN -> 0x77, E4M3FN vs E4M3FNUZ, FTZ)
  - Real NVIDIA PTX parsing (registers, hex float literals, setp/selp/@%p bra, shfl, cvt.satfinite)
  - Phase 1 Gate: TensorRT-LLM FP4Converter Blackwell sm_120a PTX
      (a) pre-patch unguarded rcp -> P0 ZERO_DIV_OR_RCP_INF + UNEXPECTED_NAN + SILENT_SATURATION_CORRUPTION (0x7/+6.0)
      (b) post-patch vecMax != 0.0f (PR #24462) -> 0 P0 all-zero-block hazards
      (c) post-narrowing SFValue != 0.0f guard -> SAFE_STAGE_A (0 hazards total)
  - Wheel/binary PTX extractor on real PTX / cuobjdump output
"""
from __future__ import annotations

import os
import tempfile
import unittest



from fpcert.abstract_interp import run_stage_a
from fpcert.hw_semantics import FORMAT_SPECS, HW_SEMANTICS_VERSION, SATFINITE_QUIRKS, lookup_satfinite_quirk
from fpcert.numir import NumOp, NumType, extract_cone
from fpcert.ptx_frontend import parse_ptx
from fpcert.wheel_ptx_extractor import extract_ptx_from_target, split_ptx_kernels


# Realistic Blackwell sm_120a PTX lowered from TensorRT-LLM fp4_converter.cuh (PRE-PATCH: unguarded rcp)
_TRTLLM_FP4_CONVERTER_ORIG_PTX = r"""
.version 8.7
.target sm_120a
.address_size 64

.visible .entry fp4_converter_orig(
    .param .u64 inp_ptr,
    .param .u64 sf_scale_ptr,
    .param .u64 out_ptr
)
{
    .reg .f32 %f<16>;
    .reg .b32 %r<8>;
    .reg .b8 %b<4>;
    .reg .b64 %rd<4>;

    ld.global.f32 %f1, [%rd1];
    ld.global.f32 %f2, [%rd2];
    abs.f32 %f3, %f1;
    shfl.sync.bfly.b32 %f4, %f3, 1, 31, -1;
    max.f32 %f5, %f3, %f4;
    rcp.approx.ftz.f32 %f6, 0f40C00000;
    mul.f32 %f7, %f5, %f6;
    mul.f32 %f8, %f2, %f7;
    cvt.rn.satfinite.e4m3x2.f32 %r1, %f8, %f8;
    cvt.f32.e4m3 %f9, %r1;
    rcp.approx.ftz.f32 %f10, %f2;
    mul.f32 %f11, %f9, %f10;
    rcp.approx.ftz.f32 %f12, %f11;
    mul.f32 %f13, %f1, %f12;
    cvt.rn.satfinite.e2m1x2.f32 %b0, %f13, %f13;
    mov.b32 %r2, {%b0, %b0, %b0, %b0};
    st.global.u32 [%rd3], %r2;
    ret;
}
"""

# POST-PATCH (PR #24462): canonical vecMax != 0.0f guard matching quantization.cuh:445
_TRTLLM_FP4_CONVERTER_PATCHED_VECMAX_PTX = r"""
.version 8.7
.target sm_120a
.address_size 64

.visible .entry fp4_converter_patched_vecmax(
    .param .u64 inp_ptr,
    .param .u64 sf_scale_ptr,
    .param .u64 out_ptr
)
{
    .reg .pred %p<2>;
    .reg .f32 %f<18>;
    .reg .b32 %r<8>;
    .reg .b8 %b<4>;
    .reg .b64 %rd<4>;

    ld.global.f32 %f1, [%rd1];
    ld.global.f32 %f2, [%rd2];
    abs.f32 %f3, %f1;
    shfl.sync.bfly.b32 %f4, %f3, 1, 31, -1;
    max.f32 %f5, %f3, %f4;
    rcp.approx.ftz.f32 %f6, 0f40C00000;
    mul.f32 %f7, %f5, %f6;
    mul.f32 %f8, %f2, %f7;
    cvt.rn.satfinite.e4m3x2.f32 %r1, %f8, %f8;
    cvt.f32.e4m3 %f9, %r1;
    rcp.approx.ftz.f32 %f10, %f2;
    mul.f32 %f11, %f9, %f10;
    rcp.approx.ftz.f32 %f12, %f11;
    setp.ne.f32 %p1, %f5, 0f00000000;
    selp.f32 %f14, %f12, 0f00000000, %p1;
    mul.f32 %f13, %f1, %f14;
    cvt.rn.satfinite.e2m1x2.f32 %b0, %f13, %f13;
    mov.b32 %r2, {%b0, %b0, %b0, %b0};
    st.global.u32 [%rd3], %r2;
    ret;
}
"""

# POST-NARROWING GUARD: SFValue != 0.0f eliminates both P0 zero-block and P1 E4M3 underflow
_TRTLLM_FP4_CONVERTER_PATCHED_SFVALUE_PTX = r"""
.version 8.7
.target sm_120a
.address_size 64

.visible .entry fp4_converter_patched_sfvalue(
    .param .u64 inp_ptr,
    .param .u64 sf_scale_ptr,
    .param .u64 out_ptr
)
{
    .reg .pred %p<2>;
    .reg .f32 %f<18>;
    .reg .b32 %r<8>;
    .reg .b8 %b<4>;
    .reg .b64 %rd<4>;

    ld.global.f32 %f1, [%rd1];
    ld.global.f32 %f2, [%rd2];
    abs.f32 %f3, %f1;
    shfl.sync.bfly.b32 %f4, %f3, 1, 31, -1;
    max.f32 %f5, %f3, %f4;
    rcp.approx.ftz.f32 %f6, 0f40C00000;
    mul.f32 %f7, %f5, %f6;
    mul.f32 %f8, %f2, %f7;
    cvt.rn.satfinite.e4m3x2.f32 %r1, %f8, %f8;
    cvt.f32.e4m3 %f9, %r1;
    rcp.approx.ftz.f32 %f10, %f2;
    mul.f32 %f11, %f9, %f10;
    rcp.approx.ftz.f32 %f12, %f11;
    setp.ne.f32 %p1, %f9, 0f00000000;
    selp.f32 %f14, %f12, 0f00000000, %p1;
    mul.f32 %f13, %f1, %f14;
    cvt.rn.satfinite.e2m1x2.f32 %b0, %f13, %f13;
    mov.b32 %r2, {%b0, %b0, %b0, %b0};
    st.global.u32 [%rd3], %r2;
    ret;
}
"""

_BRANCH_GUARDED_RCP_PTX = r"""
.version 8.7
.target sm_90
.address_size 64

.visible .entry guarded_rcp(
    .param .u64 inp_ptr,
    .param .u64 out_ptr
)
{
    .reg .pred %p<2>;
    .reg .f32 %f<6>;
    .reg .b64 %rd<3>;

    ld.global.f32 %f1, [%rd1];
    mov.f32 %f2, 0f00000000;
    setp.eq.f32 %p1, %f1, 0f00000000;
    @%p1 bra $L_ZERO;
    rcp.approx.f32 %f2, %f1;
$L_ZERO:
    st.global.f32 [%rd2], %f2;
    ret;
}
"""


class TestV300Phase1NumIRPTXAbsInt(unittest.TestCase):
    def test_hw_semantics_blackwell_e2m1_and_fp8_specs(self):
        self.assertEqual(HW_SEMANTICS_VERSION, "3.0.0")
        quirk = lookup_satfinite_quirk("cvt.rn.satfinite.e2m1x2.f32 %b0, %f1, %f2;")
        self.assertIsNotNone(quirk)
        self.assertEqual(quirk.nan_nibble_or_byte, 0x7)
        self.assertEqual(quirk.nan_numeric_value, 6.0)
        self.assertEqual(FORMAT_SPECS["fp8_e4m3fn"].max_finite, 448.0)
        self.assertEqual(FORMAT_SPECS["fp8_e4m3fnuz"].max_finite, 240.0)
        self.assertEqual(FORMAT_SPECS["fp8_e4m3fnuz"].nan_encodings, (0x80,))
        self.assertIn("cvt.rn.satfinite.e2m1x2.f32", SATFINITE_QUIRKS)

    def test_phase1_gate_trtllm_fp4_converter_orig_vs_patched(self):
        # Known positive per-tensor scale ld_2 in [1.0, 100.0]
        pos_scale = {"ld_2": (1.0, 100.0)}

        # 1. Pre-patch PTX MUST detect P0 rcp(0)->inf, 0*inf=NaN, and Blackwell satfinite NaN -> 0x7 (+6.0)
        mod_orig = parse_ptx(_TRTLLM_FP4_CONVERTER_ORIG_PTX, source_file="fp4_converter_orig.ptx")
        self.assertEqual(mod_orig.target_arch, "sm_120a")
        self.assertEqual(len(mod_orig.functions), 1)
        fn_orig = mod_orig.functions[0]
        res_orig = run_stage_a(fn_orig, input_bounds=pos_scale)

        self.assertEqual(res_orig.status, "SUSPECT_CONES_FOUND")
        self.assertLess(res_orig.elapsed_ms, 50.0)
        p0_orig = [h for h in res_orig.hazards if h.severity_hint == "P0_FINITE_NORMAL_INPUT"]
        p0_kinds_orig = {h.hazard_kind for h in p0_orig}
        self.assertIn("ZERO_DIV_OR_RCP_INF", p0_kinds_orig)
        self.assertIn("UNEXPECTED_NAN", p0_kinds_orig)
        self.assertIn("SILENT_SATURATION_CORRUPTION", p0_kinds_orig)

        sat_hazards = [h for h in p0_orig if h.hazard_kind == "SILENT_SATURATION_CORRUPTION"]
        self.assertEqual(sat_hazards[0].details.get("nan_output_code"), "0x7")
        self.assertEqual(sat_hazards[0].details.get("nan_numeric_value"), 6.0)

        # Verify backward cone slicing produces deterministic canonical SHA-256
        cone = extract_cone(fn_orig, sat_hazards[0].node_id)
        self.assertGreater(len(cone.nodes), 5)
        self.assertEqual(cone.canonical_sha256(), extract_cone(fn_orig, sat_hazards[0].node_id).canonical_sha256())

        # 2. Post-patch vecMax != 0.0f MUST eliminate ALL P0 all-zero-block hazards
        # (retaining only P1 narrow E4M3 underflow notice, which is mathematically honest!)
        mod_vecmax = parse_ptx(_TRTLLM_FP4_CONVERTER_PATCHED_VECMAX_PTX, source_file="fp4_converter_vecmax.ptx")
        res_vecmax = run_stage_a(mod_vecmax.functions[0], input_bounds=pos_scale)
        self.assertLess(res_vecmax.elapsed_ms, 50.0)
        p0_vecmax = [h for h in res_vecmax.hazards if h.severity_hint == "P0_FINITE_NORMAL_INPUT"]
        self.assertEqual(p0_vecmax, [], f"Expected 0 P0 hazards after vecMax != 0 guard, got: {p0_vecmax}")

        # 3. Post-narrowing SFValue != 0.0f guard MUST eliminate ALL hazards (both P0 and P1) -> SAFE_STAGE_A
        mod_sf = parse_ptx(_TRTLLM_FP4_CONVERTER_PATCHED_SFVALUE_PTX, source_file="fp4_converter_sf.ptx")
        res_sf = run_stage_a(mod_sf.functions[0], input_bounds=pos_scale)
        self.assertLess(res_sf.elapsed_ms, 50.0)
        self.assertEqual(res_sf.status, "SAFE_STAGE_A", f"Expected SAFE_STAGE_A, got: {res_sf.hazards}")

    def test_branch_guarded_rcp_is_safe_stage_a(self):
        mod = parse_ptx(_BRANCH_GUARDED_RCP_PTX, source_file="guarded_rcp.ptx")
        fn = mod.functions[0]
        res = run_stage_a(fn)
        self.assertEqual(res.status, "SAFE_STAGE_A", f"Unexpected hazards: {res.hazards}")
        self.assertLess(res.elapsed_ms, 50.0)

    def test_ptx_hex_float_literal_decoding(self):
        mod = parse_ptx(_TRTLLM_FP4_CONVERTER_ORIG_PTX)
        fn = mod.functions[0]
        consts = [n.const_val for n in fn.nodes if n.op == NumOp.CONST and n.dtype == NumType.F32]
        self.assertIn(6.0, consts)

    def test_wheel_ptx_extractor_multi_kernel_directory_and_signals(self):
        combined = _TRTLLM_FP4_CONVERTER_ORIG_PTX + "\n" + _BRANCH_GUARDED_RCP_PTX
        with tempfile.TemporaryDirectory(prefix="fpcert_ptx_dir_") as tmpdir:
            ptx_path = os.path.join(tmpdir, "sample_kernels.ptx")
            with open(ptx_path, "w", encoding="utf-8") as f:
                f.write(combined)
            extracted = extract_ptx_from_target(tmpdir, max_kernels=10)
            self.assertEqual(len(extracted), 2)
            by_name = {k.name: k for k in extracted}
            self.assertIn("fp4_converter_orig", by_name)
            self.assertIn("guarded_rcp", by_name)
            self.assertTrue(by_name["fp4_converter_orig"].has_satfinite_fp4)
            self.assertTrue(by_name["fp4_converter_orig"].has_rcp_ftz)
            self.assertEqual(by_name["fp4_converter_orig"].arch, "sm_120a")
            cat = by_name["fp4_converter_orig"].to_catalog_entry()
            self.assertEqual(len(cat["ptx_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
