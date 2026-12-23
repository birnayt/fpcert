"""Regression tests covering every blocking soundness & Stage-C/CLI finding from the Opus 5.5 High v3.0 audit."""
from __future__ import annotations

import fractions
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


from fpcert.certificate_bundle import build_certificate_bundle
from fpcert.lean_cert_emitter import (
    CERTIFICATION_SCOPE,
    _detect_guarded_rcp_or_div,
    _detect_shift_guard,
    _float_to_pos_rational,
    certify_numir_function,
    translate_numir_cone_to_lean,
)
from fpcert.numir import NumFlags, NumFunction, NumNode, NumOp, NumType
from fpcert.ptx_frontend import parse_ptx
from fpcert.smt_encoder import (
    verify_cross_backend_equivalence,
    verify_property_smt,
)
from fpcert.triton_frontend import parse_triton_mlir


class TestOpusSoundnessRegressions(unittest.TestCase):
    def test_b1_f16_rcp_zero_is_sat_with_f16_hex(self) -> None:
        fn = NumFunction(
            name="f16_rcp",
            backend="ptx",
            target_arch="sm_90",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F16),
                NumNode(id="r", op=NumOp.RCP, dtype=NumType.F16, args=("x",)),
            ),
            outputs=("r",),
        )
        res = verify_property_smt(fn, "NO_ZERO_DIV_OR_RCP_INF")
        self.assertEqual(res.status, "SAT")
        self.assertEqual(res.witness_inputs["x"], 0.0)
        # Bit-exact F16 hex is 4 hex digits (0x0000 or 0x8000), not 8-digit F32 hex!
        self.assertIn(res.witness_hex["x"], ("0x0000", "0x8000"))

    def test_b2_f32_erf_saturation_at_4_0_is_sat_and_tanh_not_falsely_1(self) -> None:
        # 1 / (1 - erf(x)) on x in [0, 4.1] MUST be SAT because f32 erf(4.0) == 1.0f!
        fn_erf = NumFunction(
            name="inv_one_minus_erf",
            backend="llvm",
            target_arch="x86_64",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32),
                NumNode(id="e", op=NumOp.ERF, dtype=NumType.F32, args=("x",)),
                NumNode(id="one", op=NumOp.CONST, dtype=NumType.F32, const_val=1.0),
                NumNode(id="d", op=NumOp.SUB, dtype=NumType.F32, args=("one", "e")),
                NumNode(id="y", op=NumOp.DIV, dtype=NumType.F32, args=("one", "d")),
            ),
            outputs=("y",),
        )
        res = verify_property_smt(fn_erf, "NO_ZERO_DIV_OR_RCP_INF", input_bounds={"x": (0.0, 4.1)})
        self.assertEqual(res.status, "SAT")

        # 1 / (1 - tanh(x)) on x in [4.0, 4.5] MUST NOT be SAT (f32 tanh(4.5) < 1.0f!)
        fn_tanh = NumFunction(
            name="inv_one_minus_tanh",
            backend="llvm",
            target_arch="x86_64",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32),
                NumNode(id="t", op=NumOp.TANH, dtype=NumType.F32, args=("x",)),
                NumNode(id="one", op=NumOp.CONST, dtype=NumType.F32, const_val=1.0),
                NumNode(id="d", op=NumOp.SUB, dtype=NumType.F32, args=("one", "t")),
                NumNode(id="y", op=NumOp.DIV, dtype=NumType.F32, args=("one", "d")),
            ),
            outputs=("y",),
        )
        res_t = verify_property_smt(fn_tanh, "NO_ZERO_DIV_OR_RCP_INF", input_bounds={"x": (4.0, 4.5)})
        self.assertEqual(res_t.status, "UNSAT")

    def test_b3_and_b3b_exp_overflow_f32_and_f16(self) -> None:
        # B3: exp(x) * 0 on f32 [88.75, 88.79] -> exp overflows to +Inf -> Inf * 0 = NaN -> SAT!
        fn32 = NumFunction(
            name="exp_zero_f32",
            backend="llvm",
            target_arch="x86_64",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32),
                NumNode(id="e", op=NumOp.EXP, dtype=NumType.F32, args=("x",)),
                NumNode(id="z", op=NumOp.CONST, dtype=NumType.F32, const_val=0.0),
                NumNode(id="y", op=NumOp.MUL, dtype=NumType.F32, args=("e", "z")),
            ),
            outputs=("y",),
        )
        r32 = verify_property_smt(fn32, "NO_UNEXPECTED_NAN", input_bounds={"x": (88.75, 88.79)})
        self.assertEqual(r32.status, "SAT")

        # B3b: exp(x) * 0 on f16 [12.0, 20.0] -> f16 exp overflows above ~11.09 -> SAT!
        fn16 = NumFunction(
            name="exp_zero_f16",
            backend="triton",
            target_arch="sm_90",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F16),
                NumNode(id="e", op=NumOp.EXP, dtype=NumType.F16, args=("x",)),
                NumNode(id="z", op=NumOp.CONST, dtype=NumType.F16, const_val=0.0),
                NumNode(id="y", op=NumOp.MUL, dtype=NumType.F16, args=("e", "z")),
            ),
            outputs=("y",),
        )
        r16 = verify_property_smt(fn16, "NO_UNEXPECTED_NAN", input_bounds={"x": (12.0, 20.0)})
        self.assertEqual(r16.status, "SAT")

    def test_b4_phi_nondeterministic_second_incoming_edge(self) -> None:
        fn = NumFunction(
            name="phi_zero_div",
            backend="llvm",
            target_arch="x86_64",
            nodes=(
                NumNode(id="c1", op=NumOp.CONST, dtype=NumType.F32, const_val=1.0),
                NumNode(id="c0", op=NumOp.CONST, dtype=NumType.F32, const_val=0.0),
                NumNode(id="p", op=NumOp.PHI, dtype=NumType.F32, args=("c1", "c0")),
                NumNode(id="r", op=NumOp.RCP, dtype=NumType.F32, args=("p",)),
            ),
            outputs=("r",),
        )
        res = verify_property_smt(fn, "NO_ZERO_DIV_OR_RCP_INF")
        self.assertEqual(res.status, "SAT")

    def test_b5_partial_select_guard_not_safe_and_stage_c_refuses(self) -> None:
        # r = rcp(x); s = select(x != 0, r, 0); o2 = r + 0 -> unguarded use o2 MUST be SAT!
        fn = NumFunction(
            name="b5_spoof",
            backend="ptx",
            target_arch="sm_90",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32),
                NumNode(id="z", op=NumOp.CONST, dtype=NumType.F32, const_val=0.0),
                NumNode(id="r", op=NumOp.RCP, dtype=NumType.F32, args=("x",)),
                NumNode(id="cond", op=NumOp.CMP_NE, dtype=NumType.I1, args=("x", "z")),
                NumNode(id="s", op=NumOp.SELECT, dtype=NumType.F32, args=("cond", "r", "z")),
                NumNode(id="o2", op=NumOp.ADD, dtype=NumType.F32, args=("r", "z")),
            ),
            outputs=("s", "o2"),
        )
        res = verify_property_smt(fn, "NO_ZERO_DIV_OR_RCP_INF")
        self.assertEqual(res.status, "SAT")
        # Structural detector MUST also refuse!
        self.assertIsNone(_detect_guarded_rcp_or_div(fn))
        smt_r, lean_r = certify_numir_function(fn, "NO_ZERO_DIV_OR_RCP_INF")
        self.assertEqual(smt_r.status, "SAT")
        self.assertIsNotNone(lean_r)
        self.assertFalse(lean_r.verified)
        self.assertEqual(lean_r.status, "REFUSED_IR_NOT_SAFE")

    def test_b6_triton_maximumf_propagates_nan(self) -> None:
        mlir = """
module {
  tt.func public @maxf_nan(%x: f32) -> f32 {
    %c0 = arith.constant 0.000000e+00 : f32
    %r = arith.divf %x, %c0 : f32
    %nan = arith.subf %r, %r : f32
    %m = arith.maximumf %nan, %c0 : f32
    tt.return %m : f32
  }
}
"""
        mod = parse_triton_mlir(mlir)
        fn = mod.functions[0]
        res = verify_property_smt(fn, "NO_UNEXPECTED_NAN", input_bounds={"arg_0": (1.0, 2.0)})
        self.assertEqual(res.status, "SAT")

    def test_b7_and_f1_sin_and_unknown_never_zero_or_false_unsat(self) -> None:
        # F1: rcp(sin(x)) on [1, 2] where sin(x) > 0.84 MUST NOT produce a fabricated SAT!
        fn_sin = NumFunction(
            name="rcp_sin",
            backend="ptx",
            target_arch="sm_90",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32),
                NumNode(id="s", op=NumOp.SIN, dtype=NumType.F32, args=("x",)),
                NumNode(id="r", op=NumOp.RCP, dtype=NumType.F32, args=("s",)),
            ),
            outputs=("r",),
        )
        r_sin = verify_property_smt(fn_sin, "NO_ZERO_DIV_OR_RCP_INF", input_bounds={"x": (1.0, 2.0)})
        self.assertNotEqual(r_sin.status, "SAT")

        # B7: UNKNOWN op MUST return UNKNOWN (never UNSAT and never treated as 0.0)!
        fn_unk = NumFunction(
            name="unk_op",
            backend="llvm",
            target_arch="x86_64",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32),
                NumNode(id="u", op=NumOp.UNKNOWN, dtype=NumType.F32, args=("x",)),
                NumNode(id="z", op=NumOp.CONST, dtype=NumType.F32, const_val=0.0),
                NumNode(id="y", op=NumOp.MUL, dtype=NumType.F32, args=("u", "z")),
            ),
            outputs=("y",),
        )
        r_unk = verify_property_smt(fn_unk, "NO_UNEXPECTED_NAN")
        self.assertEqual(r_unk.status, "UNKNOWN")

    def test_b8_truncated_cone_input_not_assumed_finite(self) -> None:
        fn = NumFunction(
            name="truncated_cone",
            backend="llvm",
            target_arch="x86_64",
            nodes=(
                NumNode(
                    id="t_in",
                    op=NumOp.INPUT,
                    dtype=NumType.F32,
                    flags=NumFlags(truncated_cone_input=True),
                ),
                NumNode(id="z", op=NumOp.CONST, dtype=NumType.F32, const_val=0.0),
                NumNode(id="y", op=NumOp.MUL, dtype=NumType.F32, args=("t_in", "z")),
            ),
            outputs=("y",),
        )
        # Because `t_in` is truncated from upstream IR, it may be Inf/NaN -> NOT proven UNSAT!
        res = verify_property_smt(fn, "NO_UNEXPECTED_NAN")
        self.assertNotEqual(res.status, "UNSAT")

    def test_f2_bitcast_exponent_shift_is_unsat(self) -> None:
        # 1 << ((bits(x) >> 23) - 120) for x in [1.0, 1.9]:
        # IEEE f32 exponent bits for [1.0, 1.9] are 127, so (bits >> 23) - 120 == 7 -> 0 <= 7 < 32 -> UNSAT!
        fn = NumFunction(
            name="bitcast_exp_shift",
            backend="llvm",
            target_arch="x86_64",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32),
                NumNode(id="b", op=NumOp.BITCAST, dtype=NumType.I32, args=("x",)),
                NumNode(id="c23", op=NumOp.CONST, dtype=NumType.I32, const_int=23),
                NumNode(id="c120", op=NumOp.CONST, dtype=NumType.I32, const_int=120),
                NumNode(id="c1", op=NumOp.CONST, dtype=NumType.I32, const_int=1),
                NumNode(id="e", op=NumOp.LSHR, dtype=NumType.I32, args=("b", "c23")),
                NumNode(id="sh", op=NumOp.SUB, dtype=NumType.I32, args=("e", "c120")),
                NumNode(id="y", op=NumOp.SHL, dtype=NumType.I32, args=("c1", "sh")),
            ),
            outputs=("y",),
        )
        res = verify_property_smt(fn, "NO_SHIFT_UB", input_bounds={"x": (1.0, 1.9)})
        self.assertEqual(res.status, "UNSAT")

    def test_f3_unsigned_min_shift_is_unsat(self) -> None:
        fn = NumFunction(
            name="min_u32_shift",
            backend="llvm",
            target_arch="x86_64",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.I32),
                NumNode(id="c31", op=NumOp.CONST, dtype=NumType.I32, const_int=31),
                NumNode(id="c1", op=NumOp.CONST, dtype=NumType.I32, const_int=1),
                NumNode(id="sh", op=NumOp.MIN, dtype=NumType.I32, args=("x", "c31"), flags=NumFlags(unsigned=True)),
                NumNode(id="y", op=NumOp.SHL, dtype=NumType.I32, args=("c1", "sh")),
            ),
            outputs=("y",),
        )
        res = verify_property_smt(fn, "NO_SHIFT_UB")
        self.assertEqual(res.status, "UNSAT")

    def test_f4_e8m0_input_has_no_zero(self) -> None:
        fn = NumFunction(
            name="e8m0_rcp",
            backend="ptx",
            target_arch="sm_100a",
            nodes=(
                NumNode(id="s", op=NumOp.INPUT, dtype=NumType.E8M0),
                NumNode(id="r", op=NumOp.RCP, dtype=NumType.F32, args=("s",)),
            ),
            outputs=("r",),
        )
        res = verify_property_smt(fn, "NO_ZERO_DIV_OR_RCP_INF")
        self.assertEqual(res.status, "UNSAT")

    def test_f5_cross_backend_identical_exp_never_fabricated_sat(self) -> None:
        fn = NumFunction(
            name="exp_id",
            backend="ptx",
            target_arch="sm_90",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32),
                NumNode(id="e", op=NumOp.EXP, dtype=NumType.F32, args=("x",)),
            ),
            outputs=("e",),
        )
        res = verify_cross_backend_equivalence(fn, fn, abs_tol=1e-4, input_bounds={"x": (-2.0, 2.0)})
        self.assertNotEqual(res.status, "SAT")

    def test_ptx_shift_clamping_is_defined(self) -> None:
        ptx = """
.version 8.5
.target sm_90
.visible .entry ptx_shl_test(
    .param .u32 p_x,
    .param .u32 p_sh
)
{
    .reg .u32 %r<4>;
    ld.param.u32 %r1, [p_x];
    ld.param.u32 %r2, [p_sh];
    shl.b32 %r3, %r1, %r2;
    ret;
}
"""
        mod = parse_ptx(ptx)
        fn = mod.functions[0]
        res = verify_property_smt(fn, "NO_SHIFT_UB")
        self.assertEqual(res.status, "UNSAT")

    def test_stage_c_hardening_detectors_exact_rational_and_sanitization(self) -> None:
        # 1. Exact binary rational (no 1/10^k approximation!)
        p, q = _float_to_pos_rational(3e-10)
        self.assertEqual(fractions.Fraction(p, q), fractions.Fraction(3e-10))

        # 2. Signed `x + eps` MUST NOT match POSITIVE_FLOOR (x = -eps gives 0!)
        fn_signed_add = NumFunction(
            name="signed_add_eps",
            backend="llvm",
            target_arch="x86_64",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32),
                NumNode(id="eps", op=NumOp.CONST, dtype=NumType.F32, const_val=1e-6),
                NumNode(id="den", op=NumOp.ADD, dtype=NumType.F32, args=("x", "eps")),
                NumNode(id="r", op=NumOp.RCP, dtype=NumType.F32, args=("den",)),
            ),
            outputs=("r",),
        )
        self.assertIsNone(_detect_guarded_rcp_or_div(fn_signed_add))

        # 3. Function with 1 masked shift + 1 unmasked shift MUST be rejected by _detect_shift_guard
        fn_two_shifts = NumFunction(
            name="two_shifts",
            backend="llvm",
            target_arch="x86_64",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.I32),
                NumNode(id="sh", op=NumOp.INPUT, dtype=NumType.I32),
                NumNode(id="m31", op=NumOp.CONST, dtype=NumType.I32, const_int=31),
                NumNode(id="masked", op=NumOp.AND, dtype=NumType.I32, args=("sh", "m31")),
                NumNode(id="s1", op=NumOp.SHL, dtype=NumType.I32, args=("x", "masked")),
                NumNode(id="s2", op=NumOp.SHL, dtype=NumType.I32, args=("s1", "sh")),
            ),
            outputs=("s2",),
        )
        self.assertIsNone(_detect_shift_guard(fn_two_shifts))

        # 4. Comment injection & path traversal sanitization in Lean source + bundle output!
        fn_evil = NumFunction(
            name="../../evil -/ axiom pwn : False /- k",
            backend="llvm -/ bad",
            target_arch="x86_64 -/ bad",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.I32),
                NumNode(id="sh", op=NumOp.INPUT, dtype=NumType.I32),
                NumNode(id="m31", op=NumOp.CONST, dtype=NumType.I32, const_int=31),
                NumNode(id="masked", op=NumOp.AND, dtype=NumType.I32, args=("sh", "m31")),
                NumNode(id="s1", op=NumOp.SHL, dtype=NumType.I32, args=("x", "masked")),
            ),
            outputs=("s1",),
        )
        emitted = translate_numir_cone_to_lean(fn_evil, "NO_SHIFT_UB")
        self.assertEqual(emitted.certification_scope, CERTIFICATION_SCOPE)
        target_lines = [ln for ln in emitted.lean_source.splitlines() if ln.startswith("- Target Kernel:")]
        self.assertEqual(len(target_lines), 1)
        self.assertNotIn("-/", target_lines[0])
        self.assertNotIn("/-", target_lines[0])
        # Code outside the header doc comment must never contain injected `axiom`
        after_header = emitted.lean_source.split("-/", 1)[1]
        self.assertNotIn("axiom pwn", after_header)

        # 5. Unsupported family returns structured UNSUPPORTED_CONE_FAMILY + strict JSON bundle
        fn_const = NumFunction(
            name="../escape_test",
            backend="llvm",
            target_arch="x86_64",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32),
                NumNode(id="y", op=NumOp.ADD, dtype=NumType.F32, args=("x", "x")),
            ),
            outputs=("y",),
        )
        with tempfile.TemporaryDirectory(prefix="fpcert_reg_") as td:
            bundle = build_certificate_bundle(fn_const, "NO_UNEXPECTED_NAN", out_dir=td)
            self.assertFalse(bundle["certified"])
            self.assertEqual(bundle["certification_scope"], CERTIFICATION_SCOPE)
            self.assertEqual(bundle["stage_c_lean_nanoda"]["status"], "UNSUPPORTED_CONE_FAMILY")
            cert_path = Path(bundle["certificate_json_path"])
            self.assertEqual(cert_path.parent.resolve(), Path(td).resolve())
            # Must parse strictly as valid JSON (no NaN/Infinity tokens)
            parsed = json.loads(cert_path.read_text(encoding="utf-8"))
            self.assertEqual(parsed["certification_scope"], CERTIFICATION_SCOPE)

    def test_cli_scan_ir_with_kernel_filter(self) -> None:
        ll = """
define float @k_safe(float %x) {
entry:
  %a = fadd float %x, 1.000000e+00
  ret float %a
}
define float @k_other(float %x) {
entry:
  %r = fdiv float 1.000000e+00, %x
  ret float %r
}
"""
        with tempfile.TemporaryDirectory(prefix="fpcert_cli_k_") as td:
            ll_p = Path(td) / "multi.ll"
            ll_p.write_text(ll, encoding="utf-8")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m", "fpcert.cli",
                    "scan-ir",
                    str(ll_p),
                    "--kernel",
                    "k_safe",
                    "--json",
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}")
            data = json.loads(proc.stdout)
            self.assertEqual(data["functions_scanned"], 1)
            self.assertEqual(data["functions"][0]["function_name"], "k_safe")

    def test_pass2_probes_exp2_f16_ftz_bf16_erf_reduce_sum_fp4_icmp_ugt_fcmp_ult_and_pathguard(self) -> None:
        from fpcert.llvm_frontend import parse_llvm_ir
        from fpcert.numir import PathGuard

        # 1. F16 exp2(x) * 0 on [15.99, 16.0] -> SAT (2^16 = 65536 > 65504 overflows f16!)
        fn_f16_exp2 = NumFunction(
            name="f16_exp2_zero",
            backend="triton",
            target_arch="sm_90",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F16),
                NumNode(id="e", op=NumOp.EXP2, dtype=NumType.F16, args=("x",)),
                NumNode(id="z", op=NumOp.CONST, dtype=NumType.F16, const_val=0.0),
                NumNode(id="y", op=NumOp.MUL, dtype=NumType.F16, args=("e", "z")),
            ),
            outputs=("y",),
        )
        self.assertEqual(
            verify_property_smt(fn_f16_exp2, "NO_UNEXPECTED_NAN", input_bounds={"x": (15.99, 16.0)}).status,
            "SAT",
        )

        # 2. rcp(ex2.ftz(x)) at x = -126.0 -> UNSAT (2^-126 is normal in f32, NOT flushed to 0!)
        fn_ex2_ftz = NumFunction(
            name="ex2_ftz_neg126",
            backend="ptx",
            target_arch="sm_90",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32),
                NumNode(id="e", op=NumOp.EXP2, dtype=NumType.F32, args=("x",), flags=NumFlags(ftz=True)),
                NumNode(id="r", op=NumOp.RCP, dtype=NumType.F32, args=("e",), flags=NumFlags(ftz=True)),
            ),
            outputs=("r",),
        )
        self.assertEqual(
            verify_property_smt(fn_ex2_ftz, "NO_ZERO_DIV_OR_RCP_INF", input_bounds={"x": (-126.0, -126.0)}).status,
            "UNSAT",
        )

        # 3. BF16 1 / (1 - erf(x)) on [2.25, 2.45] -> SAT (bf16 erf saturates at 2.203125!)
        fn_bf16_erf = NumFunction(
            name="bf16_inv_1_minus_erf",
            backend="llvm",
            target_arch="x86_64",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.BF16),
                NumNode(id="e", op=NumOp.ERF, dtype=NumType.BF16, args=("x",)),
                NumNode(id="one", op=NumOp.CONST, dtype=NumType.BF16, const_val=1.0),
                NumNode(id="d", op=NumOp.SUB, dtype=NumType.BF16, args=("one", "e")),
                NumNode(id="y", op=NumOp.DIV, dtype=NumType.BF16, args=("one", "d")),
            ),
            outputs=("y",),
        )
        self.assertEqual(
            verify_property_smt(fn_bf16_erf, "NO_ZERO_DIV_OR_RCP_INF", input_bounds={"x": (2.25, 2.45)}).status,
            "SAT",
        )

        # 4. reduce_sum(x) - reduce_sum(x) on [1e38, 1.1e38] -> SAT (4-lane sum overflows f32 to +Inf -> Inf - Inf = NaN!)
        fn_red = NumFunction(
            name="reduce_sum_ovf",
            backend="triton",
            target_arch="sm_90",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32),
                NumNode(id="s", op=NumOp.REDUCE_SUM, dtype=NumType.F32, args=("x",)),
                NumNode(id="d", op=NumOp.SUB, dtype=NumType.F32, args=("s", "s")),
            ),
            outputs=("d",),
        )
        self.assertEqual(
            verify_property_smt(fn_red, "NO_UNEXPECTED_NAN", input_bounds={"x": (1e38, 1.1e38)}).status,
            "SAT",
        )

        # 5. rcp(fp4 x - 0.25) -> UNSAT (0.25 is NOT an E2M1 code point!)
        fn_fp4 = NumFunction(
            name="fp4_minus_quarter",
            backend="ptx",
            target_arch="sm_120a",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.FP4_E2M1),
                NumNode(id="c", op=NumOp.CONST, dtype=NumType.F32, const_val=0.25),
                NumNode(id="d", op=NumOp.SUB, dtype=NumType.F32, args=("x", "c")),
                NumNode(id="r", op=NumOp.RCP, dtype=NumType.F32, args=("d",)),
            ),
            outputs=("r",),
        )
        self.assertEqual(verify_property_smt(fn_fp4, "NO_ZERO_DIV_OR_RCP_INF").status, "UNSAT")

        # 6. LLVM select(icmp ugt x, INT_MAX, 1/y, 0) -> SAT (x=-1 unsigned > INT_MAX takes 1/y with y=0!)
        ll_ugt = """
define float @ugt_div(i32 %x, float %y) {
entry:
  %c = icmp ugt i32 %x, 2147483647
  %q = fdiv float 1.000000e+00, %y
  %s = select i1 %c, float %q, float 0.000000e+00
  ret float %s
}
"""
        fn_ugt = parse_llvm_ir(ll_ugt).functions[0]
        self.assertEqual(verify_property_smt(fn_ugt, "NO_ZERO_DIV_OR_RCP_INF").status, "SAT")

        # 7. LLVM select(fcmp ult n, 0, 0, sqrt(n)) where n = exp(x) - exp(x) -> UNSAT (unordered ult takes 0 arm on NaN!)
        ll_ult = """
declare float @llvm.exp.f32(float)
declare float @llvm.sqrt.f32(float)
define float @ult_sqrt(float %x) {
entry:
  %e = call float @llvm.exp.f32(float %x)
  %n = fsub float %e, %e
  %c = fcmp ult float %n, 0.000000e+00
  %sq = call float @llvm.sqrt.f32(float %n)
  %s = select i1 %c, float 0.000000e+00, float %sq
  ret float %s
}
"""
        fn_ult = parse_llvm_ir(ll_ult).functions[0]
        self.assertEqual(verify_property_smt(fn_ult, "NO_UNEXPECTED_NAN").status, "UNSAT")

        # 8. PathGuard attribute name (`pred_id` / `expected_truth`) works cleanly in Stage C detector!
        fn_pg = NumFunction(
            name="path_guarded_rcp",
            backend="llvm",
            target_arch="x86_64",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32),
                NumNode(id="z", op=NumOp.CONST, dtype=NumType.F32, const_val=0.0),
                NumNode(id="c", op=NumOp.CMP_NE, dtype=NumType.I1, args=("x", "z")),
                NumNode(
                    id="r",
                    op=NumOp.RCP,
                    dtype=NumType.F32,
                    args=("x",),
                    path_preds=(PathGuard(pred_id="c", expected_truth=True),),
                ),
            ),
            outputs=("r",),
        )
        info = _detect_guarded_rcp_or_div(fn_pg)
        self.assertIsNotNone(info)
        self.assertEqual(info["guard_kind"], "ZERO_SELECT_OR_BRANCH")

    def test_pass2_api_b1_ptx_ordered_setp_ne_vs_neu_and_llvm_true_false(self) -> None:
        from fpcert.llvm_frontend import parse_llvm_ir

        # B-1a: PTX ordered `setp.ne.f32` returns FALSE on NaN, so `selp 0.0, nan, p` returns NaN -> SAT!
        ptx_ordered_ne = """
.version 8.5
.target sm_90
.visible .entry ptx_ordered_ne_nan(.param .u64 p_in, .param .u64 p_out) {
    .reg .f32 %f<6>; .reg .pred %p<2>; .reg .b64 %rd<3>;
    ld.global.f32 %f1, [%rd1];
    rcp.approx.f32 %f2, %f1;
    sub.f32 %f3, %f2, %f2;
    setp.ne.f32 %p1, %f3, %f3;
    selp.f32 %f4, 0f00000000, %f3, %p1;
    st.global.f32 [%rd2], %f4;
    ret;
}
"""
        fn_ord = parse_ptx(ptx_ordered_ne).functions[0]
        r_ord = verify_property_smt(fn_ord, "NO_UNEXPECTED_NAN")
        self.assertEqual(r_ord.status, "SAT")
        smt_r, lean_r = certify_numir_function(fn_ord, "NO_UNEXPECTED_NAN")
        self.assertEqual(smt_r.status, "SAT")
        self.assertIsNotNone(lean_r)
        self.assertFalse(lean_r.verified)

        # B-1b: PTX unordered `setp.neu.f32` returns TRUE on NaN, so `selp 0.0, nan, p` selects 0.0 -> UNSAT!
        ptx_unordered_neu = ptx_ordered_ne.replace("setp.ne.f32", "setp.neu.f32").replace("ptx_ordered_ne_nan", "ptx_unordered_neu_nan")
        fn_uno = parse_ptx(ptx_unordered_neu).functions[0]
        r_uno = verify_property_smt(fn_uno, "NO_UNEXPECTED_NAN")
        self.assertEqual(r_uno.status, "UNSAT")

        # B-1c: LLVM `fcmp true` / `fcmp false` -> exact CONST I1 (no silent default to CMP_NE!)
        ll_tf = """
define float @fcmp_false_guard(float %x) {
entry:
  %c = fcmp false float %x, 0.000000e+00
  %r = fdiv float 1.000000e+00, %x
  %s = select i1 %c, float 0.000000e+00, float %r
  ret float %s
}
"""
        fn_tf = parse_llvm_ir(ll_tf).functions[0]
        self.assertEqual(verify_property_smt(fn_tf, "NO_ZERO_DIV_OR_RCP_INF").status, "SAT")

    def test_pass2_api_b2_narrow_bitcast_i8_to_fp8_and_reverse_fail_closed(self) -> None:
        # B-2a: `i8 -> f8E4M3FN -> f32` MUST find `0x7F` / `0xFF` -> NaN (`SAT`)!
        mlir_i8_to_fp8 = """
module {
  tt.func public @bitcast_i8_fp8(%x: i8) -> f32 {
    %q = tt.bitcast %x : i8 -> f8E4M3FN
    %y = tt.fp_to_fp %q : f8E4M3FN -> f32
    tt.return %y : f32
  }
}
"""
        fn_bc = parse_triton_mlir(mlir_i8_to_fp8).functions[0]
        res_bc = verify_property_smt(fn_bc, "NO_UNEXPECTED_NAN")
        self.assertEqual(res_bc.status, "SAT")
        self.assertIn(int(res_bc.witness_inputs["arg_1"]) & 0xFF, (0x7F, 0xFF))

        # B-2b: Reverse `FP8_E4M3FN -> I8` feeding a shift MUST fail closed (`UNKNOWN`)!
        fn_rev = NumFunction(
            name="fp8_to_i8_shift",
            backend="triton",
            target_arch="sm_90",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.FP8_E4M3FN),
                NumNode(id="b", op=NumOp.BITCAST, dtype=NumType.I8, args=("x",), target_dtype=NumType.I8),
                NumNode(id="c1", op=NumOp.CONST, dtype=NumType.I8, const_int=1),
                NumNode(id="s", op=NumOp.SHL, dtype=NumType.I8, args=("c1", "b")),
            ),
            outputs=("s",),
        )
        self.assertEqual(verify_property_smt(fn_rev, "NO_SHIFT_UB").status, "UNKNOWN")

    def test_pass2_api_b3_cross_lane_reduce_sum_layernorm_and_shfl(self) -> None:
        # B-3a: `reduce_sum(x) - reduce_sum(x)` on `[1e37, 8e37]` -> SAT (8+ lanes overflow f32 -> Inf - Inf = NaN!)
        fn_ovf8 = NumFunction(
            name="reduce_sum_8lane_ovf",
            backend="triton",
            target_arch="sm_90",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32),
                NumNode(id="s", op=NumOp.REDUCE_SUM, dtype=NumType.F32, args=("x",)),
                NumNode(id="d", op=NumOp.SUB, dtype=NumType.F32, args=("s", "s")),
            ),
            outputs=("d",),
        )
        self.assertEqual(
            verify_property_smt(fn_ovf8, "NO_UNEXPECTED_NAN", input_bounds={"x": (1e37, 8e37)}).status,
            "SAT",
        )

        # B-3b: One-pass LayerNorm `sqrt(reduce_sum(x*x)/N - (reduce_sum(x)/N)^2)` MUST NOT return UNSAT!
        fn_ln = NumFunction(
            name="one_pass_layernorm_var",
            backend="triton",
            target_arch="sm_90",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32),
                NumNode(id="x2", op=NumOp.MUL, dtype=NumType.F32, args=("x", "x")),
                NumNode(id="s_x", op=NumOp.REDUCE_SUM, dtype=NumType.F32, args=("x",)),
                NumNode(id="s_x2", op=NumOp.REDUCE_SUM, dtype=NumType.F32, args=("x2",)),
                NumNode(id="n", op=NumOp.CONST, dtype=NumType.F32, const_val=32.0),
                NumNode(id="m1", op=NumOp.DIV, dtype=NumType.F32, args=("s_x", "n")),
                NumNode(id="m2", op=NumOp.DIV, dtype=NumType.F32, args=("s_x2", "n")),
                NumNode(id="m1_sq", op=NumOp.MUL, dtype=NumType.F32, args=("m1", "m1")),
                NumNode(id="var", op=NumOp.SUB, dtype=NumType.F32, args=("m2", "m1_sq")),
                NumNode(id="std", op=NumOp.SQRT, dtype=NumType.F32, args=("var",)),
            ),
            outputs=("std",),
        )
        self.assertNotEqual(
            verify_property_smt(fn_ln, "NO_UNEXPECTED_NAN", input_bounds={"x": (1000.0, 1001.0)}).status,
            "UNSAT",
        )

        # B-3c: `sqrt(shfl(x) - x)` -> SAT (peer lane has smaller value than current lane!)
        fn_shfl = NumFunction(
            name="sqrt_shfl_diff",
            backend="ptx",
            target_arch="sm_90",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32),
                NumNode(id="p", op=NumOp.SHFL, dtype=NumType.F32, args=("x",)),
                NumNode(id="d", op=NumOp.SUB, dtype=NumType.F32, args=("p", "x")),
                NumNode(id="y", op=NumOp.SQRT, dtype=NumType.F32, args=("d",)),
            ),
            outputs=("y",),
        )
        self.assertEqual(
            verify_property_smt(fn_shfl, "NO_UNEXPECTED_NAN", input_bounds={"x": (0.0, 10.0)}).status,
            "SAT",
        )

    def test_pass2_api_b4_b5_b6_b7_b8_soundness(self) -> None:
        # B-4: `rcp(1 - tanh.approx.f32(x))` on `[4.5, 8.5]` MUST NOT be UNSAT!
        fn_approx_tanh = NumFunction(
            name="rcp_one_minus_tanh_approx",
            backend="ptx",
            target_arch="sm_90",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32),
                NumNode(id="t", op=NumOp.TANH, dtype=NumType.F32, args=("x",), flags=NumFlags(approx=True)),
                NumNode(id="one", op=NumOp.CONST, dtype=NumType.F32, const_val=1.0),
                NumNode(id="d", op=NumOp.SUB, dtype=NumType.F32, args=("one", "t")),
                NumNode(id="r", op=NumOp.RCP, dtype=NumType.F32, args=("d",)),
            ),
            outputs=("r",),
        )
        self.assertNotEqual(
            verify_property_smt(fn_approx_tanh, "NO_ZERO_DIV_OR_RCP_INF", input_bounds={"x": (4.5, 8.5)}).status,
            "UNSAT",
        )

        # B-5: `EXP` transition window straddling `ln(eps_tie)` for F64 (-36.736801..-36.7368006) & F32 (-16.635534..-16.635533):
        # `1.0 + exp(x)` rounding to exact `1.0` MUST be SAT (not falsely ruled out as > eps_tie)!
        for dt_t, lo_t, hi_t in (
            (NumType.F64, -36.736801, -36.7368006),
            (NumType.F32, -16.6356, -16.6355),
        ):
            fn_exp_tie = NumFunction(
                name=f"exp_tie_{dt_t.value}",
                backend="llvm",
                target_arch="x86_64",
                nodes=(
                    NumNode(id="x", op=NumOp.INPUT, dtype=dt_t),
                    NumNode(id="e", op=NumOp.EXP, dtype=dt_t, args=("x",)),
                    NumNode(id="one", op=NumOp.CONST, dtype=dt_t, const_val=1.0),
                    NumNode(id="s", op=NumOp.ADD, dtype=dt_t, args=("one", "e")),
                    NumNode(id="l", op=NumOp.LOG, dtype=dt_t, args=("s",)),
                ),
                outputs=("l",),
            )
            r_tie = verify_property_smt(fn_exp_tie, "NO_CATASTROPHIC_CANCELLATION", input_bounds={"x": (lo_t, hi_t)})
            self.assertEqual(r_tie.status, "SAT", f"Expected SAT in exp tie window for {dt_t.value}, got {r_tie}")

        # B-6: `rcp(e8m0_s - 1.5)` -> UNSAT (1.5 is NOT one of the 255 exact E8M0 power-of-2 code points!)
        fn_e8m0 = NumFunction(
            name="e8m0_minus_1_5",
            backend="ptx",
            target_arch="sm_120a",
            nodes=(
                NumNode(id="s", op=NumOp.INPUT, dtype=NumType.E8M0),
                NumNode(id="c", op=NumOp.CONST, dtype=NumType.F32, const_val=1.5),
                NumNode(id="d", op=NumOp.SUB, dtype=NumType.F32, args=("s", "c")),
                NumNode(id="r", op=NumOp.RCP, dtype=NumType.F32, args=("d",)),
            ),
            outputs=("r",),
        )
        self.assertEqual(verify_property_smt(fn_e8m0, "NO_ZERO_DIV_OR_RCP_INF").status, "UNSAT")

        # B-7: `sdiv i32 %x, %y` -> catches both `y == 0` AND signed `INT_MIN / -1`!
        fn_sdiv = NumFunction(
            name="sdiv_i32",
            backend="llvm",
            target_arch="x86_64",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.I32),
                NumNode(id="y", op=NumOp.INPUT, dtype=NumType.I32),
                NumNode(id="q", op=NumOp.IDIV, dtype=NumType.I32, args=("x", "y")),
            ),
            outputs=("q",),
        )
        r_div0 = verify_property_smt(fn_sdiv, "NO_ZERO_DIV_OR_RCP_INF")
        self.assertEqual(r_div0.status, "SAT")
        # Exclude y == 0 via bounds y in [-2, -1]: MUST still catch INT_MIN / -1!
        r_intmin = verify_property_smt(fn_sdiv, "NO_ZERO_DIV_OR_RCP_INF", input_bounds={"y": (-2, -1)})
        self.assertEqual(r_intmin.status, "SAT")
        self.assertEqual(r_intmin.witness_inputs["x"], -2147483648)
        self.assertEqual(r_intmin.witness_inputs["y"], -1)

        # B-8: `r = rcp(x); s = select(x != 0, r, r)` (both arms select `r`) -> SAT!
        fn_both_arms = NumFunction(
            name="select_both_arms_rcp",
            backend="llvm",
            target_arch="x86_64",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32),
                NumNode(id="z", op=NumOp.CONST, dtype=NumType.F32, const_val=0.0),
                NumNode(id="r", op=NumOp.RCP, dtype=NumType.F32, args=("x",)),
                NumNode(id="c", op=NumOp.CMP_NE, dtype=NumType.I1, args=("x", "z")),
                NumNode(id="s", op=NumOp.SELECT, dtype=NumType.F32, args=("c", "r", "r")),
            ),
            outputs=("s",),
        )
        self.assertEqual(verify_property_smt(fn_both_arms, "NO_ZERO_DIV_OR_RCP_INF").status, "SAT")

    def test_pass3_p3_1_cross_lane_realizability_nested_reduce_and_target_scoped_events(self) -> None:
        from fpcert.smt_encoder import eval_concrete_ieee

        # P3-1(a): `x in [0, 10]; p = SHFL(x); r = RCP(p - 100.0)` MUST be UNSAT (no fabricated peer-lane SAT!)
        fn_shfl_bnd = NumFunction(
            name="shfl_bounded_no_div0",
            backend="ptx",
            target_arch="sm_90",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32),
                NumNode(id="p", op=NumOp.SHFL, dtype=NumType.F32, args=("x",)),
                NumNode(id="c100", op=NumOp.CONST, dtype=NumType.F32, const_val=100.0),
                NumNode(id="d", op=NumOp.SUB, dtype=NumType.F32, args=("p", "c100")),
                NumNode(id="r", op=NumOp.RCP, dtype=NumType.F32, args=("d",)),
            ),
            outputs=("r",),
        )
        r_shfl = verify_property_smt(fn_shfl_bnd, "NO_ZERO_DIV_OR_RCP_INF", input_bounds={"x": (0.0, 10.0)})
        self.assertEqual(r_shfl.status, "UNSAT")

        # P3-1(b): Nested reductions evaluated topologically in eval_concrete_ieee with uniform_k_lanes=4
        fn_nested = NumFunction(
            name="nested_reduce_two_pass",
            backend="triton",
            target_arch="sm_90",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32),
                NumNode(id="s1", op=NumOp.REDUCE_SUM, dtype=NumType.F32, args=("x",)),
                NumNode(id="c4", op=NumOp.CONST, dtype=NumType.F32, const_val=4.0),
                NumNode(id="mean", op=NumOp.DIV, dtype=NumType.F32, args=("s1", "c4")),
                NumNode(id="diff", op=NumOp.SUB, dtype=NumType.F32, args=("x", "mean")),
                NumNode(id="sq", op=NumOp.MUL, dtype=NumType.F32, args=("diff", "diff")),
                NumNode(id="s2", op=NumOp.REDUCE_SUM, dtype=NumType.F32, args=("sq",)),
            ),
            outputs=("s2",),
        )
        env4, _ = eval_concrete_ieee(fn_nested, {"x": 2.0}, uniform_k_lanes=4)
        self.assertEqual(env4["s1"], 8.0)
        self.assertEqual(env4["mean"], 2.0)
        self.assertEqual(env4["diff"], 0.0)
        self.assertEqual(env4["s2"], 0.0)

        # P3-1(c): Out-of-cone unmodeled op feeding an unrelated rcp_bad MUST NOT confirm safe target rcp_safe!
        fn_two_rcp = NumFunction(
            name="cone_scoped_two_rcp",
            backend="llvm",
            target_arch="x86_64",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32),
                NumNode(id="r_safe", op=NumOp.RCP, dtype=NumType.F32, args=("x",)),
                NumNode(id="u", op=NumOp.UNKNOWN, dtype=NumType.F32, args=("x",)),
                NumNode(id="r_bad", op=NumOp.RCP, dtype=NumType.F32, args=("u",)),
            ),
            outputs=("r_safe",),
        )
        r_two = verify_property_smt(fn_two_rcp, "NO_ZERO_DIV_OR_RCP_INF", input_bounds={"x": (1.0, 2.0)})
        self.assertNotEqual(r_two.status, "SAT")

    def test_pass3_p3_2_idiv_select_guard_still_ub_in_triton_and_llvm(self) -> None:
        from fpcert.llvm_frontend import parse_llvm_ir

        # P3-2 (Triton): `tl.where(d != 0, n // d, 0)` is STILL immediate UB at `arith.divsi` -> SAT!
        mlir_divsi = """
module {
  tt.func public @triton_where_divsi(%n: i32, %d: i32) -> i32 {
    %z = arith.constant 0 : i32
    %c = arith.cmpi ne, %d, %z : i32
    %q = arith.divsi %n, %d : i32
    %r = arith.select %c, %q, %z : i32
    tt.return %r : i32
  }
}
"""
        fn_triton_div = parse_triton_mlir(mlir_divsi).functions[0]
        r_tdiv = verify_property_smt(fn_triton_div, "NO_ZERO_DIV_OR_RCP_INF")
        self.assertEqual(r_tdiv.status, "SAT")

        # P3-2 (LLVM): `select (d != 0), (sdiv n, d), 0` is ALSO immediate UB -> SAT!
        ll_sdiv = """
define i32 @llvm_select_sdiv(i32 %n, i32 %d) {
entry:
  %c = icmp ne i32 %d, 0
  %q = sdiv i32 %n, %d
  %r = select i1 %c, i32 %q, i32 0
  ret i32 %r
}
"""
        fn_ll_div = parse_llvm_ir(ll_sdiv).functions[0]
        self.assertEqual(verify_property_smt(fn_ll_div, "NO_ZERO_DIV_OR_RCP_INF").status, "SAT")

    def test_pass3_p3_3_libm_ulp_approx_rcp_tanh_exp2_and_ptx_frontend(self) -> None:
        # P3-3(a): 2-ulp libdevice/libm `tanhf` on [8.6, 8.99] & `erff` on [3.80, 3.89] MUST NOT be UNSAT!
        for op_t, lo_t, hi_t in ((NumOp.TANH, 8.6, 8.99), (NumOp.ERF, 3.80, 3.89)):
            fn_libm = NumFunction(
                name=f"libm_ulp_{op_t.value}",
                backend="llvm",
                target_arch="x86_64",
                nodes=(
                    NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32),
                    NumNode(id="f", op=op_t, dtype=NumType.F32, args=("x",)),
                    NumNode(id="one", op=NumOp.CONST, dtype=NumType.F32, const_val=1.0),
                    NumNode(id="d", op=NumOp.SUB, dtype=NumType.F32, args=("one", "f")),
                    NumNode(id="r", op=NumOp.RCP, dtype=NumType.F32, args=("d",)),
                ),
                outputs=("r",),
            )
            self.assertNotEqual(
                verify_property_smt(fn_libm, "NO_ZERO_DIV_OR_RCP_INF", input_bounds={"x": (lo_t, hi_t)}).status,
                "UNSAT",
            )

        # P3-3(b) + (e): Real PTX `tanh.approx.f32`: frontend sets `approx=True`, [4.5, 8.5] not UNSAT,
        # AND `sqrt(1 - tanh.approx(x))` on [10.0, 12.0] NOT UNSAT (no forced exact y<=1.0 under approx!).
        ptx_tanh_approx = """
.version 8.5
.target sm_90
.visible .entry ptx_tanh_approx_sqrt(.param .u64 p_in, .param .u64 p_out) {
    .reg .f32 %f<6>; .reg .b64 %rd<3>;
    ld.global.f32 %f1, [%rd1];
    tanh.approx.f32 %f2, %f1;
    sub.f32 %f3, 0f3F800000, %f2;
    sqrt.rn.f32 %f4, %f3;
    st.global.f32 [%rd2], %f4;
    ret;
}
"""
        fn_ptx_tanh = parse_ptx(ptx_tanh_approx).functions[0]
        tanh_nodes = [n for n in fn_ptx_tanh.nodes if n.op == NumOp.TANH]
        self.assertEqual(len(tanh_nodes), 1)
        self.assertTrue(tanh_nodes[0].flags.approx)
        self.assertNotEqual(
            verify_property_smt(fn_ptx_tanh, "NO_UNEXPECTED_NAN", input_bounds={"ld_1": (10.0, 12.0)}).status,
            "UNSAT",
        )

        # P3-3(c): `sqrt(1 - rcp.approx(x))` on [1.0, 2.0] MUST NOT be UNSAT (1-ulp allows rcp.approx(1) > 1)!
        fn_rcp_ap = NumFunction(
            name="sqrt_one_minus_rcp_approx",
            backend="ptx",
            target_arch="sm_90",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32),
                NumNode(id="y", op=NumOp.RCP, dtype=NumType.F32, args=("x",), flags=NumFlags(approx=True)),
                NumNode(id="one", op=NumOp.CONST, dtype=NumType.F32, const_val=1.0),
                NumNode(id="d", op=NumOp.SUB, dtype=NumType.F32, args=("one", "y")),
                NumNode(id="s", op=NumOp.SQRT, dtype=NumType.F32, args=("d",)),
            ),
            outputs=("s",),
        )
        self.assertNotEqual(
            verify_property_smt(fn_rcp_ap, "NO_UNEXPECTED_NAN", input_bounds={"x": (1.0, 2.0)}).status,
            "UNSAT",
        )

        # P3-3(d): `ex2.approx.f32` at x = -24.0: `rcp((1 + ex2.approx(x)) - 1)` MUST NOT be falsely UNSAT or forced <= eps!
        fn_ex2_ap = NumFunction(
            name="ex2_approx_neg24",
            backend="ptx",
            target_arch="sm_90",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32),
                NumNode(id="e", op=NumOp.EXP2, dtype=NumType.F32, args=("x",), flags=NumFlags(approx=True)),
                NumNode(id="one", op=NumOp.CONST, dtype=NumType.F32, const_val=1.0),
                NumNode(id="s", op=NumOp.ADD, dtype=NumType.F32, args=("one", "e")),
                NumNode(id="d", op=NumOp.SUB, dtype=NumType.F32, args=("s", "one")),
                NumNode(id="r", op=NumOp.RCP, dtype=NumType.F32, args=("d",)),
            ),
            outputs=("r",),
        )
        self.assertNotEqual(
            verify_property_smt(fn_ex2_ap, "NO_ZERO_DIV_OR_RCP_INF", input_bounds={"x": (-24.0, -24.0)}).status,
            "UNSAT",
        )

        # N-6 discriminating B-5 test: `rcp((1 + exp(x)) - 1)` on F32 (-16.6356..-16.6355) -> SAT!
        fn_b5_disc = NumFunction(
            name="b5_discriminating_rcp_exp",
            backend="llvm",
            target_arch="x86_64",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32),
                NumNode(id="e", op=NumOp.EXP, dtype=NumType.F32, args=("x",)),
                NumNode(id="one", op=NumOp.CONST, dtype=NumType.F32, const_val=1.0),
                NumNode(id="s", op=NumOp.ADD, dtype=NumType.F32, args=("one", "e")),
                NumNode(id="d", op=NumOp.SUB, dtype=NumType.F32, args=("s", "one")),
                NumNode(id="r", op=NumOp.RCP, dtype=NumType.F32, args=("d",)),
            ),
            outputs=("r",),
        )
        self.assertEqual(
            verify_property_smt(fn_b5_disc, "NO_ZERO_DIV_OR_RCP_INF", input_bounds={"x": (-16.6356, -16.6355)}).status,
            "SAT",
        )

    def test_pass3_p3_4_llvm_and_triton_unordered_une_isnan_idiom(self) -> None:
        from fpcert.llvm_frontend import parse_llvm_ir

        # LLVM `select(fcmp une x, x, x, 0.0)` where x = exp(a) - exp(a) -> SAT (une is True on NaN!)
        ll_une_sat = """
declare float @llvm.exp.f32(float)
define float @llvm_une_nan_sat(float %a) {
entry:
  %e = call float @llvm.exp.f32(float %a)
  %x = fsub float %e, %e
  %c = fcmp une float %x, %x
  %s = select i1 %c, float %x, float 0.000000e+00
  ret float %s
}
"""
        fn_ll_sat = parse_llvm_ir(ll_une_sat).functions[0]
        cmp_ll = [n for n in fn_ll_sat.nodes if n.op == NumOp.CMP_NE]
        self.assertEqual(len(cmp_ll), 1)
        self.assertTrue(cmp_ll[0].flags.unordered)
        self.assertEqual(verify_property_smt(fn_ll_sat, "NO_UNEXPECTED_NAN").status, "SAT")

        # LLVM `select(fcmp une x, x, 0.0, x)` -> UNSAT (une is True on NaN, picks 0.0!)
        ll_une_unsat = ll_une_sat.replace("float %x, float 0.000000e+00", "float 0.000000e+00, float %x")
        fn_ll_unsat = parse_llvm_ir(ll_une_unsat).functions[0]
        self.assertEqual(verify_property_smt(fn_ll_unsat, "NO_UNEXPECTED_NAN").status, "UNSAT")

        # Triton `arith.cmpf une` -> flags.unordered=True; `select(une, x, 0.0)` -> SAT, `select(une, 0.0, x)` -> UNSAT!
        mlir_une_sat = """
module {
  tt.func public @triton_une_nan_sat(%a: f32) -> f32 {
    %z = arith.constant 0.000000e+00 : f32
    %e = math.exp %a : f32
    %x = arith.subf %e, %e : f32
    %c = arith.cmpf une, %x, %x : f32
    %s = arith.select %c, %x, %z : f32
    tt.return %s : f32
  }
}
"""
        fn_tr_sat = parse_triton_mlir(mlir_une_sat).functions[0]
        cmp_tr = [n for n in fn_tr_sat.nodes if n.op == NumOp.CMP_NE]
        self.assertEqual(len(cmp_tr), 1)
        self.assertTrue(cmp_tr[0].flags.unordered)
        self.assertEqual(verify_property_smt(fn_tr_sat, "NO_UNEXPECTED_NAN").status, "SAT")

        mlir_une_unsat = mlir_une_sat.replace("%c, %x, %z", "%c, %z, %x")
        fn_tr_unsat = parse_triton_mlir(mlir_une_unsat).functions[0]
        self.assertEqual(verify_property_smt(fn_tr_unsat, "NO_UNEXPECTED_NAN").status, "UNSAT")

    def test_pass4_p4_1_p4_2_p4_3_bv_bounds_vacuity_joint_peer_and_neginf(self) -> None:
        # P4-1a: Triton `arith.divui %a, %b : i32` with unsigned full-range `(0, 4294967295)` -> SAT (`b=0`)!
        mlir_divui = """
module {
  tt.func public @triton_divui_u32(%a: i32, %b: i32) -> i32 {
    %q = arith.divui %a, %b : i32
    tt.return %q : i32
  }
}
"""
        fn_divui = parse_triton_mlir(mlir_divui).functions[0]
        r_u32 = verify_property_smt(fn_divui, "NO_ZERO_DIV_OR_RCP_INF", input_bounds={"arg_2": (0, 4294967295)})
        self.assertEqual(r_u32.status, "SAT")

        # P4-1b: i8 `(0, 255)` packed byte domain on `i8 -> f8E4M3FN -> f32` -> SAT (0x7F/0xFF -> NaN, NOT vacuous UNSAT!)
        mlir_i8 = """
module {
  tt.func public @bitcast_i8_fp8_full(%x: i8) -> f32 {
    %q = tt.bitcast %x : i8 -> f8E4M3FN
    %y = tt.fp_to_fp %q : f8E4M3FN -> f32
    tt.return %y : f32
  }
}
"""
        fn_i8 = parse_triton_mlir(mlir_i8).functions[0]
        r_i8 = verify_property_smt(fn_i8, "NO_UNEXPECTED_NAN", input_bounds={"arg_1": (0, 255)})
        self.assertEqual(r_i8.status, "SAT")

        # P4-1c: Signed i8 out-of-range `(-200, 100)` MUST clamp to `[-128, 100]`, NOT wrap -200 to +56 (div by 0 still SAT!)
        fn_i8_div = NumFunction(
            name="i8_div_clamped",
            backend="llvm",
            target_arch="x86_64",
            nodes=(
                NumNode(id="a", op=NumOp.INPUT, dtype=NumType.I8),
                NumNode(id="b", op=NumOp.INPUT, dtype=NumType.I8),
                NumNode(id="q", op=NumOp.IDIV, dtype=NumType.I8, args=("a", "b")),
            ),
            outputs=("q",),
        )
        r_i8_div = verify_property_smt(fn_i8_div, "NO_ZERO_DIV_OR_RCP_INF", input_bounds={"b": (-200, 100)})
        self.assertEqual(r_i8_div.status, "SAT")

        # P4-1d: Vacuous/empty precondition (e.g. lo > hi or empty F32 grid) MUST fail closed to UNKNOWN, NEVER UNSAT!
        r_vac = verify_property_smt(fn_i8_div, "NO_ZERO_DIV_OR_RCP_INF", input_bounds={"b": (10, 5)})
        self.assertEqual(r_vac.status, "UNKNOWN")
        self.assertEqual(r_vac.details.get("reason"), "vacuous_preconditions_unsat")

        # P4-2: Joint multi-reduction cone `s = sum(x); m = max(x); sqrt(s - m)` on [1, 10] MUST NOT fabricate SAT!
        fn_sum_max = NumFunction(
            name="sum_minus_max_sqrt",
            backend="triton",
            target_arch="sm_90",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32),
                NumNode(id="s", op=NumOp.REDUCE_SUM, dtype=NumType.F32, args=("x",)),
                NumNode(id="m", op=NumOp.REDUCE_MAX, dtype=NumType.F32, args=("x",)),
                NumNode(id="d", op=NumOp.SUB, dtype=NumType.F32, args=("s", "m")),
                NumNode(id="r", op=NumOp.SQRT, dtype=NumType.F32, args=("d",)),
            ),
            outputs=("r",),
        )
        r_sm = verify_property_smt(fn_sum_max, "NO_UNEXPECTED_NAN", input_bounds={"x": (1.0, 10.0)})
        self.assertNotEqual(r_sm.status, "SAT")

        # P4-3: Masked attention `score` with BOTH `input_bounds=(-100, 100)` AND `allow_neginf_inputs=("score",)`:
        # `m = max(score); score - m` MUST find SAT at `score = -inf` (`0xff800000`)!
        fn_masked = NumFunction(
            name="masked_attn_bounded_neginf",
            backend="llvm",
            target_arch="air64",
            nodes=(
                NumNode(id="score", op=NumOp.INPUT, dtype=NumType.F32),
                NumNode(id="m", op=NumOp.REDUCE_MAX, dtype=NumType.F32, args=("score",)),
                NumNode(id="diff", op=NumOp.SUB, dtype=NumType.F32, args=("score", "m")),
            ),
            outputs=("diff",),
        )
        r_mask = verify_property_smt(
            fn_masked,
            "NO_UNEXPECTED_NAN",
            input_bounds={"score": (-100.0, 100.0)},
            allow_neginf_inputs=("score",),
        )
        self.assertEqual(r_mask.status, "SAT")
        self.assertEqual(r_mask.witness_hex["score"], "0xff800000")

    def test_pass5_p5_1_monotone_signless_bv_bounds_union(self) -> None:
        import math

        # P5-1a + monotonicity: Triton `%c = arith.addi %b, %b; %q = arith.divui %a, %c : i32`
        # Both `(1, 1e10)` AND strictly wider `(1, math.inf)` MUST return SAT at `b = 0x80000000`!
        mlir_wrap_div = """
module {
  tt.func public @triton_addi_divui(%a: i32, %b: i32) -> i32 {
    %c = arith.addi %b, %b : i32
    %q = arith.divui %a, %c : i32
    tt.return %q : i32
  }
}
"""
        fn_wrap = parse_triton_mlir(mlir_wrap_div).functions[0]
        r_narrow = verify_property_smt(fn_wrap, "NO_ZERO_DIV_OR_RCP_INF", input_bounds={"arg_2": (1, 1e10)})
        r_wide = verify_property_smt(fn_wrap, "NO_ZERO_DIV_OR_RCP_INF", input_bounds={"arg_2": (1, math.inf)})
        self.assertEqual(r_narrow.status, "SAT")
        self.assertEqual(r_wide.status, "SAT")
        self.assertEqual(r_wide.witness_hex["arg_2"], "0x80000000")
        self.assertEqual(r_wide.details.get("int_bounds_reading", {}).get("arg_2"), "unsigned")

        # P5-1b: Signed analogue `sdiv i8 %a, (or %b, 1)` with `(-math.inf, 200)`:
        # MUST NOT exclude `-2` / `-1` (INT_MIN / -1 UB -> SAT!)
        fn_i8_or_sdiv = NumFunction(
            name="i8_or1_sdiv",
            backend="llvm",
            target_arch="x86_64",
            nodes=(
                NumNode(id="a", op=NumOp.INPUT, dtype=NumType.I8),
                NumNode(id="b", op=NumOp.INPUT, dtype=NumType.I8),
                NumNode(id="c1", op=NumOp.CONST, dtype=NumType.I8, const_int=1),
                NumNode(id="den", op=NumOp.OR, dtype=NumType.I8, args=("b", "c1")),
                NumNode(id="q", op=NumOp.IDIV, dtype=NumType.I8, args=("a", "den")),
            ),
            outputs=("q",),
        )
        r_sdiv_inf = verify_property_smt(fn_i8_or_sdiv, "NO_ZERO_DIV_OR_RCP_INF", input_bounds={"b": (-math.inf, 200)})
        self.assertEqual(r_sdiv_inf.status, "SAT")
        self.assertEqual(r_sdiv_inf.witness_inputs["a"], -128)
        self.assertIn(r_sdiv_inf.witness_inputs["b"], (-2, -1))

        # P5-1c: Mixed signed/unsigned i8 `(-5, 200)` MUST remain a superset of `(0, 200)` (catches 0x80..200)!
        fn_i8_sub150 = NumFunction(
            name="i8_div_sub150",
            backend="llvm",
            target_arch="x86_64",
            nodes=(
                NumNode(id="a", op=NumOp.INPUT, dtype=NumType.I8),
                NumNode(id="b", op=NumOp.INPUT, dtype=NumType.I8),
                NumNode(id="c150", op=NumOp.CONST, dtype=NumType.I8, const_int=150),
                NumNode(id="d", op=NumOp.ISUB, dtype=NumType.I8, args=("b", "c150")),
                NumNode(id="q", op=NumOp.IDIV, dtype=NumType.I8, args=("a", "d"), flags=NumFlags(unsigned=True)),
            ),
            outputs=("q",),
        )
        self.assertEqual(verify_property_smt(fn_i8_sub150, "NO_ZERO_DIV_OR_RCP_INF", input_bounds={"b": (0, 200)}).status, "SAT")
        self.assertEqual(verify_property_smt(fn_i8_sub150, "NO_ZERO_DIV_OR_RCP_INF", input_bounds={"b": (-5, 200)}).status, "SAT")


if __name__ == "__main__":
    unittest.main()
