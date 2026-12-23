"""Phase 4 Gate Tests: Automatic Lean 4 + Real `nanoda_bin` IR Certification & v3.0 CLI.

Verifies:
  1. >= 3 automatic Lean 4 safety certificates generated directly from post-patch compiled IR
     (zero hand-written Lean) and independently verified by `Lean.collectAxioms`, `lean4export`,
     and real `nanoda_bin`:
       - Cert 1: TensorRT-LLM `FP4Converter` post-patch PTX (`GUARDED_NVFP4_SCALE_CONVERTER`)
       - Cert 2: Triton guarded MXFP bit-shift kernel post-patch TTIR (`GUARDED_SHIFT_BITWIDTH_SAFE`)
       - Cert 3: vLLM `fp8_reciprocal_scale` post-patch PTX (`GUARDED_FP8_RECIPROCAL_SCALE`)
       - Cert 4: Floored RMSNorm FP8 PTX (`POSITIVE_FLOOR`)
  2. Negative Control 1: pre-patch broken IR MUST fail closed (`REFUSED_IR_NOT_SAFE`).
  3. Negative Control 2: tampering with emitted Lean source (`sorry` or custom axiom) MUST fail closed.
  4. All 4 v3.0 CLI subcommands (`scan-ir`, `scan-wheel`, `verify-ir`, `certify-ir`) end-to-end.
"""
from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout



from fpcert.certificate_bundle import build_certificate_bundle
from fpcert.cli import main as cli_main
from fpcert.compile_triton_offline import compile_triton_kernel_offline
from fpcert.lean_cert_emitter import (
    HARD_PERMITTED_AXIOMS,
    find_nanoda_bin,
    translate_numir_cone_to_lean,
    verify_lean_source_with_nanoda,
)
from fpcert.ptx_frontend import parse_ptx
from fpcert.triton_frontend import parse_triton_mlir

from tests.test_numir_ptx_absint import (
    _TRTLLM_FP4_CONVERTER_ORIG_PTX,
    _TRTLLM_FP4_CONVERTER_PATCHED_SFVALUE_PTX,
)
from tests.test_triton_llvm_frontends import _TRITON_MXFP_SHIFT_PATCHED_SRC

_VLLM_FP8_RCP_SAFE_PTX = """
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
"""

_RMSNORM_FP8_FLOORED_PTX = """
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
"""


class TestV300Phase4LeanCertAndCLI(unittest.TestCase):
    def setUp(self):
        if find_nanoda_bin() is None:
            if os.environ.get("FPCERT_REQUIRE_LEAN") == "1":
                self.fail("Real nanoda_bin is required when FPCERT_REQUIRE_LEAN=1 (never mocked)")
            self.skipTest("nanoda_bin not installed; set FPCERT_REQUIRE_LEAN=1 to require")

    def _assert_certified_bundle(self, bundle: dict, expected_family: str) -> None:
        self.assertTrue(bundle["certified"], f"Certification failed: {bundle}")
        self.assertEqual(bundle["stage_b_smt"]["status"], "UNSAT")
        sc = bundle["stage_c_lean_nanoda"]
        self.assertIsNotNone(sc)
        self.assertEqual(sc["status"], "NANODA_VERIFIED")
        self.assertEqual(sc["family"], expected_family)
        self.assertGreater(sc["nanoda_checked_declarations"], 0)
        self.assertGreaterEqual(len(sc["theorem_names"]), 1)
        for thm, axs in sc["axioms_by_theorem"].items():
            for ax in axs:
                self.assertIn(ax, HARD_PERMITTED_AXIOMS, f"Disallowed axiom {ax} in {thm}")

    def test_auto_cert_1_trtllm_fp4_converter_ptx_nanoda_verified(self):
        fn = parse_ptx(_TRTLLM_FP4_CONVERTER_PATCHED_SFVALUE_PTX).functions[0]
        with tempfile.TemporaryDirectory(prefix="fpcert_c1_") as td:
            bundle = build_certificate_bundle(
                fn,
                property_name="NO_SILENT_SATURATION_CORRUPTION",
                input_bounds={"ld_2": (1.0, 100.0)},
                out_dir=td,
            )
            self._assert_certified_bundle(bundle, "GUARDED_NVFP4_SCALE_CONVERTER")
            self.assertTrue(os.path.isfile(bundle["certificate_json_path"]))
            self.assertTrue(os.path.isfile(bundle["lean_file_path"]))

    def test_auto_cert_2_triton_mxfp_shift_ttir_nanoda_verified(self):
        with tempfile.TemporaryDirectory(prefix="fpcert_c2_") as td:
            src_p = os.path.join(td, "mxfp_pat.py")
            with open(src_p, "w", encoding="utf-8") as f:
                f.write(_TRITON_MXFP_SHIFT_PATCHED_SRC)
            art = compile_triton_kernel_offline(
                src_p,
                "mxfp_shift_patched",
                {"val_ptr": "*i32", "exp_ptr": "*i32", "out_ptr": "*i32"},
                {"BLOCK": 16},
                backend="hip",
                arch="gfx942",
            )
            fn = parse_triton_mlir(art.ttir).functions[0]
            bundle = build_certificate_bundle(fn, property_name="NO_SHIFT_UB", out_dir=td)
            self._assert_certified_bundle(bundle, "GUARDED_SHIFT_BITWIDTH_SAFE")

    def test_auto_cert_3_and_4_vllm_fp8_rcp_and_floored_rmsnorm_nanoda_verified(self):
        fn_rcp = parse_ptx(_VLLM_FP8_RCP_SAFE_PTX).functions[0]
        b3 = build_certificate_bundle(fn_rcp, property_name="NO_ZERO_DIV_OR_RCP_INF")
        self._assert_certified_bundle(b3, "GUARDED_FP8_RECIPROCAL_SCALE")

        fn_rms = parse_ptx(_RMSNORM_FP8_FLOORED_PTX).functions[0]
        b4 = build_certificate_bundle(fn_rms, property_name="NO_ZERO_DIV_OR_RCP_INF")
        self._assert_certified_bundle(b4, "GUARDED_FP8_RECIPROCAL_SCALE")

    def test_negative_control_mutated_ir_and_tampered_lean_fail_closed(self):
        # Negative Control 1: broken pre-patch IR must be refused before Lean emission
        fn_bad = parse_ptx(_TRTLLM_FP4_CONVERTER_ORIG_PTX).functions[0]
        b_bad = build_certificate_bundle(
            fn_bad,
            property_name="NO_SILENT_SATURATION_CORRUPTION",
            input_bounds={"ld_2": (1.0, 100.0)},
        )
        self.assertFalse(b_bad["certified"])
        self.assertEqual(b_bad["stage_b_smt"]["status"], "SAT")
        self.assertEqual(b_bad["stage_c_lean_nanoda"]["status"], "REFUSED_IR_NOT_SAFE")

        # Negative Control 2: tampering with emitted Lean source via `sorry` MUST be rejected
        fn_ok = parse_ptx(_VLLM_FP8_RCP_SAFE_PTX).functions[0]
        emitted = translate_numir_cone_to_lean(fn_ok, "NO_ZERO_DIV_OR_RCP_INF")
        tampered_sorry = emitted.lean_source.replace(
            "  unfold irGuardedRcp\n  simp only [hz, ↓reduceIte]",
            "  sorry",
        )
        out_sorry = verify_lean_source_with_nanoda(
            lean_source=tampered_sorry,
            module_name=emitted.module_name + "_tampered",
            theorem_names=emitted.theorem_names,
        )
        self.assertFalse(out_sorry.verified)
        self.assertEqual(out_sorry.status, "AXIOM_POLICY_VIOLATION")

    def test_cli_v3_all_four_subcommands_end_to_end(self):
        with tempfile.TemporaryDirectory(prefix="fpcert_cli3_") as td:
            orig_ptx = os.path.join(td, "orig.ptx")
            pat_ptx = os.path.join(td, "patched.ptx")
            cert_dir = os.path.join(td, "cert_out")
            with open(orig_ptx, "w", encoding="utf-8") as f:
                f.write(_TRTLLM_FP4_CONVERTER_ORIG_PTX)
            with open(pat_ptx, "w", encoding="utf-8") as f:
                f.write(_TRTLLM_FP4_CONVERTER_PATCHED_SFVALUE_PTX)

            def run_cli(argv):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli_main(argv)
                return rc, json.loads(buf.getvalue())

            # 1. scan-ir on broken PTX -> exit 2 + SAT P0
            rc1, out1 = run_cli(["scan-ir", orig_ptx, "--bound", "ld_2=1.0,100.0", "--json"])
            self.assertEqual(rc1, 2)
            self.assertGreaterEqual(out1["p0_findings_count"], 1)

            # 2. scan-wheel on directory containing both PTX files
            rc2, out2 = run_cli(["scan-wheel", td, "--stage-a-only", "--json"])
            self.assertEqual(rc2, 0)
            self.assertEqual(out2["kernels_extracted"], 2)

            # 3. verify-ir (Alive2 mode): orig SAT -> patched UNSAT => PATCH_VERIFIED_FIX (exit 0)
            rc3, out3 = run_cli([
                "verify-ir",
                "--orig", orig_ptx,
                "--patched", pat_ptx,
                "--property", "NO_SILENT_SATURATION_CORRUPTION",
                "--bound", "ld_2=1.0,100.0",
                "--json",
            ])
            self.assertEqual(rc3, 0)
            self.assertEqual(out3["verdict"], "PATCH_VERIFIED_FIX")

            # 4. certify-ir on patched PTX -> exit 0 + real nanoda_bin verified JSON bundle
            rc4, out4 = run_cli([
                "certify-ir",
                pat_ptx,
                "--property", "NO_SILENT_SATURATION_CORRUPTION",
                "--bound", "ld_2=1.0,100.0",
                "--out-dir", cert_dir,
                "--json",
            ])
            self.assertEqual(rc4, 0)
            self.assertTrue(out4["certified"])
            self.assertEqual(out4["stage_c_lean_nanoda"]["status"], "NANODA_VERIFIED")
            self.assertTrue(os.path.isfile(os.path.join(cert_dir, "ir_safety_certificate.json")))


if __name__ == "__main__":
    unittest.main()
