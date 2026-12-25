"""Tests for fpcert surgical fixes + Opus Pass-1 soundness blockers (B1–B7, N1–N9):
1. Sound float-finiteness inference for untyped b16/b32/b64 LOADs feeding BITCAST -> F16/BF16/F32/F64
   or mov-unpack per-lane (f16_lo/bf16_lo/f16_hi/bf16_hi/f16x2/bf16x2), with strict B1–B4 guards:
   - B1: orig/patched differential domain parity (intersection of inferred loads + per-side reporting)
   - B2: `_encode_function_to_z3` never auto-infers on direct/sliced callers
   - B3: operand-position checks for `SHFL`, `LSHR`, `STORE`
   - B4: independent per-lane unpack tags so unused integer halves are never constrained
   - N1: raw-bit NaN witnesses under `allow_raw_bit_nan=True` classify as P2 (not P0)
2. Multi-arg BITCAST width guard + canonical NaN encoding + Z3 vs concrete round-trip parity.
3. Stage A `maxnum`/`minnum` clamp-only routing to sub-8-bit casts, B5 strict finite/float-only/
   non-underflow/target-attributed cancellation confirmation, and B6 Triton constexpr default priority.
4. `docs/upstream_lessons.md` + B7(a)-(e) fail-closed register-pressure gate (`REGISTER_PRESSURE_UNVERIFIED`,
   strict function lookups, `stack_frame_delta` + `spill_loads_delta`, expanded hot-kernel patterns,
   and CLI register-pressure gating) + N3 CLI path check.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import z3

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fpcert.abstract_interp import run_stage_a
from fpcert.certificate_bundle import verify_orig_vs_patched_ir
from fpcert.compile_triton_offline import infer_triton_constexpr_default
from fpcert.numir import NumFlags, NumFunction, NumNode, NumOp, NumType
from fpcert.ptx_frontend import parse_ptx
from fpcert.register_pressure import (
    analyze_register_pressure,
    is_hot_attention_or_gemm_kernel,
    parse_ptx_declared_registers,
    parse_ptxas_v_output,
)
from fpcert.smt_encoder import (
    _encode_function_to_z3,
    _infer_float_bit_load_types,
    eval_concrete_ieee,
    slice_function_to_roots,
    verify_property_smt,
)


class TestV320RescanPrecisionAndRegPressure(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. Sound float-finiteness inference (B1, B2, B3, B4, N1)
    # ------------------------------------------------------------------
    def test_1a_untyped_b16_b32_load_to_bf16_f32_bitcast_and_allow_raw_bit_nan_n1(self):
        ptx = """
        .visible .entry load_bf16_add(.param .u64 p_in, .param .u64 p_out) {
            .reg .u64 %rd<3>;
            .reg .b16 %rs<4>;
            .reg .f32 %f<4>;
            ld.param.u64 %rd1, [p_in];
            ld.param.u64 %rd2, [p_out];
            ld.global.b16 %rs1, [%rd1];
            cvt.f32.bf16 %f1, %rs1;
            add.f32 %f2, %f1, 0f3F800000;
            st.global.f32 [%rd2], %f2;
            ret;
        }
        """
        fn = parse_ptx(ptx).functions[0]
        inferred = _infer_float_bit_load_types(fn)
        self.assertTrue(
            any(v == "bf16" for v in inferred.values()),
            f"Expected bf16 inferred load, got {inferred}",
        )

        # Default (allow_raw_bit_nan=False): finite BF16 + 1.0 cannot be NaN -> UNSAT!
        r_def = verify_property_smt(fn, "NO_UNEXPECTED_NAN", timeout_ms=3000)
        self.assertEqual(r_def.status, "UNSAT", f"Expected UNSAT with finite bit-load inference: {r_def}")
        self.assertFalse(r_def.details.get("allow_raw_bit_nan"))
        self.assertTrue(r_def.details.get("inferred_finite_bit_loads"))

        # Explicit allow_raw_bit_nan=True: raw BF16 NaN bits trigger SAT AND classify as P2 (N1)!
        r_raw = verify_property_smt(fn, "NO_UNEXPECTED_NAN", timeout_ms=3000, allow_raw_bit_nan=True)
        self.assertEqual(r_raw.status, "SAT", f"Expected SAT when allow_raw_bit_nan=True: {r_raw}")
        self.assertEqual(r_raw.severity, "P2_CALLER_CONTRACT_VIOLATION")
        self.assertTrue(r_raw.details.get("allow_raw_bit_nan"))
        self.assertNotIn("inferred_finite_bit_loads", r_raw.details)

    def test_1b_untyped_b32_mov_unpack_bf16x2_and_f16x2(self):
        ptx = """
        .visible .entry load_bf16x2_unpack(.param .u64 p_in, .param .u64 p_out) {
            .reg .u64 %rd<3>;
            .reg .b32 %r<2>;
            .reg .b16 %rs<3>;
            .reg .f32 %f<4>;
            ld.param.u64 %rd1, [p_in];
            ld.param.u64 %rd2, [p_out];
            ld.global.b32 %r1, [%rd1];
            mov.b32 {%rs1, %rs2}, %r1;
            cvt.f32.bf16 %f1, %rs1;
            cvt.f32.bf16 %f2, %rs2;
            add.f32 %f3, %f1, 0f3F800000;
            st.global.f32 [%rd2], %f3;
            ret;
        }
        """
        fn = parse_ptx(ptx).functions[0]
        inferred = _infer_float_bit_load_types(fn)
        self.assertTrue(
            any(v == "bf16x2" for v in inferred.values()),
            f"Expected bf16x2 inferred load for mov unpack, got {inferred}",
        )
        r_def = verify_property_smt(fn, "NO_UNEXPECTED_NAN", timeout_ms=3000)
        self.assertEqual(r_def.status, "UNSAT")
        r_raw = verify_property_smt(fn, "NO_UNEXPECTED_NAN", timeout_ms=3000, allow_raw_bit_nan=True)
        self.assertEqual(r_raw.status, "SAT")
        self.assertEqual(r_raw.severity, "P2_CALLER_CONTRACT_VIOLATION")

    def test_1c_soundness_negative_controls_narrow_mixed_conflict_and_input(self):
        # Negative control A: LOAD I8 -> BITCAST FP8_E4M3FN must NEVER be constrained!
        fn_fp8 = NumFunction(
            name="fp8_raw_load",
            backend="ptx",
            target_arch="sm_90",
            nodes=(
                NumNode(id="ld_1", op=NumOp.LOAD, dtype=NumType.I8, args=()),
                NumNode(id="bc_1", op=NumOp.BITCAST, dtype=NumType.FP8_E4M3FN, args=("ld_1",), target_dtype=NumType.FP8_E4M3FN),
                NumNode(id="st_1", op=NumOp.STORE, dtype=NumType.FP8_E4M3FN, args=("bc_1",)),
            ),
            inputs=("ld_1",),
            outputs=("st_1",),
        )
        self.assertEqual(_infer_float_bit_load_types(fn_fp8), {})

        # Negative control B: LOAD I32 used in BOTH BITCAST(F32) AND integer arithmetic (IADD)
        fn_mixed = NumFunction(
            name="mixed_int_and_float_load",
            backend="ptx",
            target_arch="sm_90",
            nodes=(
                NumNode(id="ld_1", op=NumOp.LOAD, dtype=NumType.I32, args=()),
                NumNode(id="c_1", op=NumOp.CONST, dtype=NumType.I32, args=(), const_int=1, const_val=1.0),
                NumNode(id="iadd_dead", op=NumOp.IADD, dtype=NumType.I32, args=("ld_1", "c_1")),
                NumNode(id="bc_f", op=NumOp.BITCAST, dtype=NumType.F32, args=("ld_1",), target_dtype=NumType.F32),
                NumNode(id="c_one", op=NumOp.CONST, dtype=NumType.F32, args=(), const_val=1.0),
                NumNode(id="add_f", op=NumOp.ADD, dtype=NumType.F32, args=("bc_f", "c_one")),
                NumNode(id="st_f", op=NumOp.STORE, dtype=NumType.F32, args=("add_f",)),
            ),
            inputs=("ld_1",),
            outputs=("st_f",),
        )
        self.assertEqual(_infer_float_bit_load_types(fn_mixed), {})
        r_mix = verify_property_smt(fn_mixed, "NO_UNEXPECTED_NAN", timeout_ms=3000)
        self.assertEqual(r_mix.status, "SAT", f"Mixed int+float load must stay unconstrained after slicing: {r_mix}")
        self.assertNotIn("inferred_finite_bit_loads", r_mix.details or {})

        # Negative control C: Conflicting float bitcast targets (F16 and BF16) must NOT infer.
        fn_conflict = NumFunction(
            name="conflicting_f16_bf16_load",
            backend="ptx",
            target_arch="sm_90",
            nodes=(
                NumNode(id="ld_1", op=NumOp.LOAD, dtype=NumType.I16, args=()),
                NumNode(id="bc_f16", op=NumOp.BITCAST, dtype=NumType.F16, args=("ld_1",), target_dtype=NumType.F16),
                NumNode(id="bc_bf16", op=NumOp.BITCAST, dtype=NumType.BF16, args=("ld_1",), target_dtype=NumType.BF16),
            ),
            inputs=("ld_1",),
            outputs=("bc_f16",),
        )
        self.assertEqual(_infer_float_bit_load_types(fn_conflict), {})

        # Negative control D: INPUT (not LOAD) must NOT infer.
        fn_in = NumFunction(
            name="raw_input_not_load",
            backend="ptx",
            target_arch="sm_90",
            nodes=(
                NumNode(id="in_1", op=NumOp.INPUT, dtype=NumType.I32, args=()),
                NumNode(id="bc_1", op=NumOp.BITCAST, dtype=NumType.F32, args=("in_1",), target_dtype=NumType.F32),
            ),
            inputs=("in_1",),
            outputs=("bc_1",),
        )
        self.assertEqual(_infer_float_bit_load_types(fn_in), {})

    def test_b1_differential_orig_vs_patched_domain_parity(self):
        # B1: orig uses bit-trick `AND(ld_1, 0x7fffffff)` (so ld_1 is NOT inferred finite);
        # patched replaces it with `BITCAST(F32) -> ABS` (so patched alone WOULD infer ld_1 finite).
        # Both sides still output NaN on NaN bits — differential mode MUST use the intersection `{}`
        # and MUST NOT emit `PATCH_VERIFIED_FIX`!
        fn_orig = NumFunction(
            name="fabs_bittrick",
            backend="ptx",
            target_arch="sm_90",
            nodes=(
                NumNode(id="ld_1", op=NumOp.LOAD, dtype=NumType.I32, args=()),
                NumNode(id="mask", op=NumOp.CONST, dtype=NumType.I32, args=(), const_int=0x7FFFFFFF),
                NumNode(id="and_1", op=NumOp.AND, dtype=NumType.I32, args=("ld_1", "mask")),
                NumNode(id="bc_1", op=NumOp.BITCAST, dtype=NumType.F32, args=("and_1",), target_dtype=NumType.F32),
                NumNode(id="st_1", op=NumOp.STORE, dtype=NumType.F32, args=("bc_1",)),
            ),
            inputs=("ld_1",),
            outputs=("st_1",),
        )
        fn_patched = NumFunction(
            name="fabs_bittrick",
            backend="ptx",
            target_arch="sm_90",
            nodes=(
                NumNode(id="ld_1", op=NumOp.LOAD, dtype=NumType.I32, args=()),
                NumNode(id="bc_1", op=NumOp.BITCAST, dtype=NumType.F32, args=("ld_1",), target_dtype=NumType.F32),
                NumNode(id="abs_1", op=NumOp.ABS, dtype=NumType.F32, args=("bc_1",)),
                NumNode(id="st_1", op=NumOp.STORE, dtype=NumType.F32, args=("abs_1",)),
            ),
            inputs=("ld_1",),
            outputs=("st_1",),
        )
        rep = verify_orig_vs_patched_ir(fn_orig, fn_patched, property_name="NO_UNEXPECTED_NAN", smt_timeout_ms=3000)
        self.assertNotEqual(rep["verdict"], "PATCH_VERIFIED_FIX")
        self.assertEqual(rep["orig_inferred_finite_bit_loads"], {})
        self.assertEqual(rep["patched_inferred_finite_bit_loads"], {"ld_1": "f32"})
        self.assertEqual(rep["differential_shared_finite_bit_loads"], {})
        self.assertEqual(rep["patched_results"][0]["status"], "SAT")

    def test_b2_direct_encoder_call_does_not_auto_infer_on_sliced_fn(self):
        # B2: Direct call to `_encode_function_to_z3` on a sliced function must default to `{}`!
        fn_mixed = NumFunction(
            name="mixed_sliced",
            backend="ptx",
            target_arch="sm_90",
            nodes=(
                NumNode(id="ld_1", op=NumOp.LOAD, dtype=NumType.I32, args=()),
                NumNode(id="c_1", op=NumOp.CONST, dtype=NumType.I32, args=(), const_int=1),
                NumNode(id="iadd_dead", op=NumOp.IADD, dtype=NumType.I32, args=("ld_1", "c_1")),
                NumNode(id="bc_f", op=NumOp.BITCAST, dtype=NumType.F32, args=("ld_1",), target_dtype=NumType.F32),
                NumNode(id="st_f", op=NumOp.STORE, dtype=NumType.F32, args=("bc_f",)),
            ),
            inputs=("ld_1",),
            outputs=("st_f",),
        )
        sliced = slice_function_to_roots(fn_mixed, ["st_f"])
        solver = z3.Solver()
        zenv, _, _, meta = _encode_function_to_z3(sliced, solver, assume_finite_inputs=True)
        self.assertEqual(meta["inferred_finite_bit_loads"], {})
        solver.add(z3.fpIsNaN(zenv["st_f"]))
        self.assertEqual(solver.check(), z3.sat)

    def test_b3_shfl_non_value_operand_and_lshr_shift_not_inferred(self):
        # B3: load used as SHFL lane/mask (args[1] / args[2]) must NEVER be inferred as float!
        fn_shfl_idx = NumFunction(
            name="shfl_idx_load",
            backend="ptx",
            target_arch="sm_90",
            nodes=(
                NumNode(id="ld_val", op=NumOp.LOAD, dtype=NumType.I32, args=()),
                NumNode(id="ld_idx", op=NumOp.LOAD, dtype=NumType.I32, args=()),
                NumNode(id="ld_mask", op=NumOp.LOAD, dtype=NumType.I32, args=()),
                NumNode(id="shfl_1", op=NumOp.SHFL, dtype=NumType.I32, args=("ld_val", "ld_idx", "ld_mask")),
                NumNode(id="bc_1", op=NumOp.BITCAST, dtype=NumType.F32, args=("shfl_1",), target_dtype=NumType.F32),
                NumNode(id="st_1", op=NumOp.STORE, dtype=NumType.F32, args=("bc_1",)),
            ),
            inputs=("ld_val", "ld_idx", "ld_mask"),
            outputs=("st_1",),
        )
        inferred = _infer_float_bit_load_types(fn_shfl_idx)
        self.assertEqual(inferred, {"ld_val": "f32"})
        self.assertNotIn("ld_idx", inferred)
        self.assertNotIn("ld_mask", inferred)

    def test_b4_unpack_half_lane_with_raw_store_only_constrains_float_lane(self):
        # B4: Packed `{bf16 lo; int16 hi}` with CAST(I16)->BITCAST(BF16) on low lane and raw STORE of word.
        # Must infer `bf16_lo` (NOT `bf16x2`), leaving high 16 bits completely unconstrained (e.g. 0xFFFF = -1)!
        fn_half = NumFunction(
            name="packed_bf16_lo_int16_hi",
            backend="ptx",
            target_arch="sm_90",
            nodes=(
                NumNode(id="ld_1", op=NumOp.LOAD, dtype=NumType.I32, args=()),
                NumNode(id="lo_i16", op=NumOp.CAST, dtype=NumType.I16, args=("ld_1",), target_dtype=NumType.I16),
                NumNode(id="lo_bf16", op=NumOp.BITCAST, dtype=NumType.BF16, args=("lo_i16",), target_dtype=NumType.BF16),
                NumNode(id="st_raw", op=NumOp.STORE, dtype=NumType.I32, args=("ld_1",)),
            ),
            inputs=("ld_1",),
            outputs=("lo_bf16", "st_raw"),
        )
        inferred = _infer_float_bit_load_types(fn_half)
        self.assertEqual(inferred, {"ld_1": "bf16_lo"})

        # Verify Z3 allows high 16 bits == 0xFFFF (int16 -1, which would be BF16 NaN if wrongly constrained!)
        solver = z3.Solver()
        zenv, _, _, meta = _encode_function_to_z3(
            fn_half, solver, assume_finite_inputs=True, _pre_slice_inferred_finite_loads=inferred
        )
        self.assertEqual(meta["inferred_finite_bit_loads"], {"ld_1": "bf16_lo"})
        solver.add(z3.Extract(31, 16, zenv["ld_1"]) == z3.BitVecVal(0xFFFF, 16))
        self.assertEqual(solver.check(), z3.sat)
        # While low 16 bits CANNOT be BF16 NaN (exponent 0xFF):
        solver.add(z3.Extract(14, 7, zenv["ld_1"]) == z3.BitVecVal(0xFF, 8))
        self.assertEqual(solver.check(), z3.unsat)

    # ------------------------------------------------------------------
    # 2. Multi-arg BITCAST width guard + Z3 vs concrete parity
    # ------------------------------------------------------------------
    def test_2a_multiarg_bitcast_bf16_pack_no_z3_exception(self):
        ptx = """
        .visible .entry pack_two_bf16_adds(.param .u64 p_a, .param .u64 p_b, .param .u64 p_out) {
            .reg .u64 %rd<4>;
            .reg .b16 %rs<8>;
            .reg .b32 %r<2>;
            .reg .f32 %f<3>;
            ld.param.u64 %rd1, [p_a];
            ld.param.u64 %rd2, [p_b];
            ld.param.u64 %rd3, [p_out];
            ld.global.b16 %rs1, [%rd1];
            ld.global.b16 %rs2, [%rd2];
            add.rn.bf16 %rs3, %rs1, %rs2;
            add.rn.bf16 %rs4, %rs1, %rs2;
            mov.b32 %r1, {%rs3, %rs4};
            mov.b32 {%rs5, %rs6}, %r1;
            cvt.f32.bf16 %f1, %rs5;
            st.global.f32 [%rd3], %f1;
            ret;
        }
        """
        fn = parse_ptx(ptx).functions[0]
        # Finite bf16 + finite bf16 cannot produce NaN (only overflow to +/-inf) -> UNSAT with finite load inference
        r_def = verify_property_smt(fn, "NO_UNEXPECTED_NAN", timeout_ms=3000)
        self.assertEqual(r_def.status, "UNSAT", f"Expected UNSAT without Z3Exception: {r_def}")
        # Under allow_raw_bit_nan=True, raw NaN bits flow through pack/unpack to float output -> SAT!
        r_raw = verify_property_smt(fn, "NO_UNEXPECTED_NAN", timeout_ms=3000, allow_raw_bit_nan=True)
        self.assertEqual(r_raw.status, "SAT", f"Expected SAT under allow_raw_bit_nan=True: {r_raw}")

    def test_2b_multiarg_bitcast_pack_z3_matches_concrete(self):
        # Pack (bf16, f16) into i32 and confirm Z3 bit-layout matches eval_concrete_ieee bit-for-bit.
        fn = NumFunction(
            name="pack_bf16_f16",
            backend="ptx",
            target_arch="sm_90",
            nodes=(
                NumNode(id="a", op=NumOp.INPUT, dtype=NumType.BF16, args=()),
                NumNode(id="b", op=NumOp.INPUT, dtype=NumType.F16, args=()),
                NumNode(id="pk", op=NumOp.BITCAST, dtype=NumType.I32, args=("a", "b"), target_dtype=NumType.I32),
            ),
            inputs=("a", "b"),
            outputs=("pk",),
        )
        for av, bv in ((1.5, -2.0), (0.0, 3.25), (-4.0, 0.5)):
            c_env, c_ev = eval_concrete_ieee(fn, {"a": av, "b": bv})
            self.assertFalse(c_ev)
            expected_u32 = c_env["pk"] & 0xFFFFFFFF
            s = z3.Solver()
            zenv, _, _, meta = _encode_function_to_z3(fn, s, assume_finite_inputs=True)
            self.assertFalse(meta["has_unmodeled_ops"])
            s.add(zenv["a"] == z3.FPVal(av, z3.FPSort(8, 8)))
            s.add(zenv["b"] == z3.FPVal(bv, z3.Float16()))
            s.add(zenv["pk"] != z3.BitVecVal(expected_u32, 32))
            self.assertEqual(s.check(), z3.unsat, f"Pack mismatch for ({av}, {bv}): expected 0x{expected_u32:08x}")

    # ------------------------------------------------------------------
    # 3. Stage A clamp routing, B5 cancellation confirmation, B6 constexprs
    # ------------------------------------------------------------------
    def test_3a_stage_a_routes_const_clamp_maxnum_minnum_not_attention_rowmax(self):
        # Clamp `minnum(q, 448.0)` feeding FP8 cast -> flagged!
        fn_bug = NumFunction(
            name="clamp_maxnum_to_fp8",
            backend="triton",
            target_arch="sm_90",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32, args=()),
                NumNode(id="s", op=NumOp.INPUT, dtype=NumType.F32, args=()),
                NumNode(id="q", op=NumOp.DIV, dtype=NumType.F32, args=("x", "s")),
                NumNode(id="hi", op=NumOp.CONST, dtype=NumType.F32, args=(), const_val=448.0),
                NumNode(id="clamped", op=NumOp.MIN, dtype=NumType.F32, args=("q", "hi"), flags=NumFlags(propagate_nan=False)),
                NumNode(id="fp8", op=NumOp.SAT_CAST, dtype=NumType.FP8_E4M3FN, args=("clamped",), target_dtype=NumType.FP8_E4M3FN),
                NumNode(id="st", op=NumOp.STORE, dtype=NumType.FP8_E4M3FN, args=("fp8",)),
            ),
            inputs=("x", "s"),
            outputs=("st",),
        )
        sa_bug = run_stage_a(fn_bug)
        self.assertIn("SILENT_SATURATION_CORRUPTION", [h.hazard_kind for h in sa_bug.hazards])
        r_bug = verify_property_smt(fn_bug, "NO_SILENT_SATURATION_CORRUPTION", timeout_ms=3000)
        self.assertEqual(r_bug.status, "SAT")

        # Attention row-max `maxnum(m_i, m_ij)` (no CONST bound, feeding BF16) must NOT flood Stage A!
        fn_rowmax = NumFunction(
            name="attn_rowmax_bf16",
            backend="triton",
            target_arch="sm_90",
            nodes=(
                NumNode(id="a", op=NumOp.INPUT, dtype=NumType.F32, args=()),
                NumNode(id="b", op=NumOp.INPUT, dtype=NumType.F32, args=()),
                NumNode(id="q", op=NumOp.DIV, dtype=NumType.F32, args=("a", "b")),
                NumNode(id="m_new", op=NumOp.MAX, dtype=NumType.F32, args=("q", "a"), flags=NumFlags(propagate_nan=False)),
                NumNode(id="out_bf16", op=NumOp.CAST, dtype=NumType.BF16, args=("m_new",), target_dtype=NumType.BF16),
                NumNode(id="st", op=NumOp.STORE, dtype=NumType.BF16, args=("out_bf16",)),
            ),
            inputs=("a", "b"),
            outputs=("st",),
        )
        sa_rm = run_stage_a(fn_rowmax)
        self.assertNotIn("SILENT_SATURATION_CORRUPTION", [h.hazard_kind for h in sa_rm.hazards])

    def test_3b_multi_output_cancellation_and_b5_rejects_nan_inf_underflow(self):
        # Multi-output gelu_and_mul: valid finite cancellation confirmed on st_gelu
        fn = NumFunction(
            name="multi_out_gelu_mul",
            backend="triton",
            target_arch="sm_90",
            nodes=(
                NumNode(id="u", op=NumOp.INPUT, dtype=NumType.F32, args=()),
                NumNode(id="x1", op=NumOp.INPUT, dtype=NumType.F32, args=()),
                NumNode(id="x3", op=NumOp.INPUT, dtype=NumType.F32, args=()),
                NumNode(id="c_inv_s2", op=NumOp.CONST, dtype=NumType.F32, args=(), const_val=0.7071067811865475),
                NumNode(id="c_one", op=NumOp.CONST, dtype=NumType.F32, args=(), const_val=1.0),
                NumNode(id="c_half", op=NumOp.CONST, dtype=NumType.F32, args=(), const_val=0.5),
                NumNode(id="st_unrelated", op=NumOp.STORE, dtype=NumType.F32, args=("u",)),
                NumNode(id="scaled", op=NumOp.MUL, dtype=NumType.F32, args=("x1", "c_inv_s2")),
                NumNode(id="e1", op=NumOp.ERF, dtype=NumType.F32, args=("scaled",)),
                NumNode(id="add1", op=NumOp.ADD, dtype=NumType.F32, args=("e1", "c_one")),
                NumNode(id="g1", op=NumOp.MUL, dtype=NumType.F32, args=("add1", "c_half")),
                NumNode(id="g2", op=NumOp.MUL, dtype=NumType.F32, args=("x1", "g1")),
                NumNode(id="out_val", op=NumOp.MUL, dtype=NumType.F32, args=("g2", "x3")),
                NumNode(id="st_gelu", op=NumOp.STORE, dtype=NumType.F32, args=("out_val",)),
            ),
            inputs=("u", "x1", "x3"),
            outputs=("st_unrelated", "st_gelu"),
        )
        r = verify_property_smt(fn, "NO_CATASTROPHIC_CANCELLATION", timeout_ms=4000)
        self.assertEqual(r.status, "SAT", f"Expected SAT on multi-output gelu_and_mul: {r}")
        self.assertEqual(r.details.get("observed_output_node_id"), "st_gelu")
        self.assertGreater(r.mpfr_rel_err or 0.0, 0.99)

        # B5 negative control 1: Pure underflow-to-zero (`x in [-100, -50]`, erfc(35) << 2^-149)
        # MUST NOT be confirmed as SAT cancellation (exact F32 rounding is also 0.0!).
        r_uf = verify_property_smt(
            fn,
            "NO_CATASTROPHIC_CANCELLATION",
            timeout_ms=3000,
            input_bounds={"x1": (-100.0, -50.0), "x3": (1.0, 2.0)},
        )
        self.assertNotEqual(r_uf.status, "SAT", f"Pure underflow-to-zero must not confirm as cancellation: {r_uf}")

        # B5 negative control 2: Output is NaN (`(1 + erf(x)) / (1 + erf(x))` = 0/0 = NaN on cancellation)
        # MUST NOT be confirmed as NO_CATASTROPHIC_CANCELLATION (belongs to NO_UNEXPECTED_NAN)!
        fn_nan = NumFunction(
            name="cancel_to_nan",
            backend="triton",
            target_arch="sm_90",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32, args=()),
                NumNode(id="c1", op=NumOp.CONST, dtype=NumType.F32, args=(), const_val=1.0),
                NumNode(id="e1", op=NumOp.ERF, dtype=NumType.F32, args=("x",)),
                NumNode(id="add1", op=NumOp.ADD, dtype=NumType.F32, args=("c1", "e1")),
                NumNode(id="div1", op=NumOp.DIV, dtype=NumType.F32, args=("add1", "add1")),
                NumNode(id="st1", op=NumOp.STORE, dtype=NumType.F32, args=("div1",)),
            ),
            inputs=("x",),
            outputs=("st1",),
        )
        r_nan = verify_property_smt(fn_nan, "NO_CATASTROPHIC_CANCELLATION", timeout_ms=3000)
        self.assertNotEqual(r_nan.status, "SAT", f"NaN output must not confirm as cancellation: {r_nan}")

        # B5 negative control 3: Output is +Inf (`1.0 / (1 + erf(x))` = 1/0 = +Inf on cancellation)
        fn_inf = NumFunction(
            name="cancel_to_inf",
            backend="triton",
            target_arch="sm_90",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32, args=()),
                NumNode(id="c1", op=NumOp.CONST, dtype=NumType.F32, args=(), const_val=1.0),
                NumNode(id="e1", op=NumOp.ERF, dtype=NumType.F32, args=("x",)),
                NumNode(id="add1", op=NumOp.ADD, dtype=NumType.F32, args=("c1", "e1")),
                NumNode(id="rcp1", op=NumOp.RCP, dtype=NumType.F32, args=("add1",)),
                NumNode(id="st1", op=NumOp.STORE, dtype=NumType.F32, args=("rcp1",)),
            ),
            inputs=("x",),
            outputs=("st1",),
        )
        r_inf = verify_property_smt(
            fn_inf,
            "NO_CATASTROPHIC_CANCELLATION",
            timeout_ms=3000,
            input_bounds={"x": (-10.0, -5.0)},
        )
        self.assertNotEqual(r_inf.status, "SAT", f"Inf output must not confirm as cancellation: {r_inf}")

    def test_b6_triton_constexpr_bool_defaults_and_int_sizing_preserved(self):
        # Missing-default epsilon parameters -> 1e-6
        self.assertEqual(infer_triton_constexpr_default("norm_eps"), 1e-6)
        self.assertEqual(infer_triton_constexpr_default("hc_eps"), 1e-6)
        self.assertEqual(infer_triton_constexpr_default("eps"), 1e-6)
        # Explicit numeric defaults (including 0.0!) MUST be preserved verbatim (never masked)
        self.assertEqual(infer_triton_constexpr_default("eps", 0.0), 0.0)
        self.assertEqual(infer_triton_constexpr_default("eps", 1e-5), 1e-5)
        # Boolean defaults ALWAYS win — even for `USE_EPS=False` / `rms_epsilon=False`!
        self.assertIs(infer_triton_constexpr_default("USE_EPS", False), False)
        self.assertIs(infer_triton_constexpr_default("HAS_EPS", False), False)
        self.assertIs(infer_triton_constexpr_default("rms_epsilon", False), False)
        self.assertIs(infer_triton_constexpr_default("EPS_OUTSIDE_SQRT", False), False)
        # Unambiguous bool prefixes without default -> False (even if ending in `_eps`!)
        self.assertIs(infer_triton_constexpr_default("USE_EPS"), False)
        self.assertIs(infer_triton_constexpr_default("HAS_EPS"), False)
        self.assertIs(infer_triton_constexpr_default("ADD_EPS"), False)
        self.assertIs(infer_triton_constexpr_default("APPLY_EPS"), False)
        # Integer sizing constexprs MUST NOT become False (0)!
        for int_name in ("MAX_SEQLEN", "MAX_BLOCK_N", "MIN_BLOCK", "SCALE_BLOCK", "PER_TOKEN_GROUP_SIZE"):
            val = infer_triton_constexpr_default(int_name)
            self.assertNotIsInstance(val, bool, f"{int_name} must not become bool!")
            self.assertGreater(int(val), 0, f"{int_name} must be positive int, got {val!r}")

    # ------------------------------------------------------------------
    # 4. Upstream lessons doc + B7(a)-(e) register-pressure gate + N3 CLI
    # ------------------------------------------------------------------
    def test_b7_register_pressure_unverified_lookup_stack_frame_hot_names_and_pr_gate(self):
        doc_path = REPO_ROOT / "docs" / "upstream_lessons.md"
        self.assertTrue(doc_path.is_file())
        doc = doc_path.read_text(encoding="utf-8")
        for token in (
            "uxlfoundation/oneDNN#6896",
            "NVIDIA/TensorRT-LLM#24462",
            "Lokathor/wide#417",
            "vllm-project/vllm#76940",
            "sgl-project/sglang#60620",
            "REGISTER_PRESSURE_RISK",
            "REGISTER_PRESSURE_UNVERIFIED",
            "stack_frame_delta",
        ):
            self.assertIn(token, doc, f"Missing expected token {token!r} in docs/upstream_lessons.md")

        # B7(d): Expanded hot kernel patterns
        for hot_name in (
            "_fwd_kernel",
            "_fwd_kernel_stage1",
            "fused_moe_kernel",
            "fmha_cutlass_fwd",
            "BatchPrefillWithPagedKVCacheKernel",
            "sgemm_nt",
            "hgemm_128x128",
            "hmma_tile_kernel",
            "xmma_gemm",
            "GEMMKernel",
        ):
            self.assertTrue(
                is_hot_attention_or_gemm_kernel(function_name=hot_name),
                f"Expected hot attention/GEMM match for {hot_name!r}",
            )

        # B7(a): Hot kernel with NO PTX / ptxas data emits REGISTER_PRESSURE_UNVERIFIED (fail closed!)
        rp_unv = analyze_register_pressure(orig_function="steel_attention", patched_function="steel_attention")
        self.assertTrue(rp_unv["is_attention_or_gemm"])
        self.assertTrue(rp_unv["register_pressure_unverified"])
        self.assertIn("REGISTER_PRESSURE_UNVERIFIED", rp_unv["flags"])
        self.assertTrue(rp_unv["requires_mandatory_human_review"])

        # B7(b): Missing function name in PTX / ptxas -v fails closed (no whole-module or substring fallback!)
        ptx_other = ".visible .entry attn_bwd()\n{\n    .reg .f32 %f<32>;\n    ret;\n}\n"
        self.assertIsNone(parse_ptx_declared_registers(ptx_other, function_name="attn"))
        ptxas_other = (
            "ptxas info    : Compiling entry function 'attn_bwd' for 'sm_90a'\n"
            "ptxas info    : Used 64 registers, 0 bytes cmem[0]\n"
        )
        self.assertIsNone(parse_ptxas_v_output(ptxas_other, function_name="attn"))
        rp_miss = analyze_register_pressure(
            orig_ptx_text=ptx_other,
            patched_ptx_text=ptx_other,
            orig_function="attn",
            patched_function="attn",
            orig_ptxas_v=ptxas_other,
            patched_ptxas_v=ptxas_other,
        )
        self.assertTrue(rp_miss["ptx_lookup_failed"])
        self.assertTrue(rp_miss["ptxas_lookup_failed"])
        self.assertIn("PTX_FUNCTION_NOT_FOUND", rp_miss["flags"])
        self.assertIn("PTXAS_FUNCTION_NOT_FOUND", rp_miss["flags"])
        self.assertIn("REGISTER_PRESSURE_UNVERIFIED", rp_miss["flags"])

        # B7(c): Stack-frame-only delta (exact mlx#5216 dynamic-indexed local array demotion:
        # same register count, 0 spill stores, +64 bytes stack frame!) MUST raise REGISTER_PRESSURE_RISK!
        ptxas_orig_sf = (
            "ptxas info    : Compiling entry function 'flash_attn_fwd' for 'sm_90a'\n"
            "ptxas info    : Used 64 registers, 0 bytes cmem[0]\n"
            "ptxas info    : 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
        )
        ptxas_patched_sf = (
            "ptxas info    : Compiling entry function 'flash_attn_fwd' for 'sm_90a'\n"
            "ptxas info    : Used 64 registers, 0 bytes cmem[0]\n"
            "ptxas info    : 64 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
        )
        rp_sf = analyze_register_pressure(
            orig_function="flash_attn_fwd",
            patched_function="flash_attn_fwd",
            orig_ptxas_v=ptxas_orig_sf,
            patched_ptxas_v=ptxas_patched_sf,
        )
        self.assertEqual(rp_sf["regs_delta"], 0)
        self.assertEqual(rp_sf["spill_stores_delta"], 0)
        self.assertEqual(rp_sf["stack_frame_delta"], 64)
        self.assertTrue(rp_sf["register_pressure_risk"])
        self.assertIn("REGISTER_PRESSURE_RISK", rp_sf["flags"])
        self.assertTrue(any("STACK_FRAME" in r for r in rp_sf["risk_reasons"]))


    def test_n3_cli_verify_ir_rejects_missing_ptxas_path(self):
        from fpcert import cli as fpcert_cli

        ptx = ".visible .entry k(.param .u64 p) {\n    .reg .f32 %f<2>;\n    ret;\n}\n"
        with tempfile.TemporaryDirectory() as td:
            p1 = os.path.join(td, "orig.ptx")
            p2 = os.path.join(td, "patched.ptx")
            Path(p1).write_text(ptx, encoding="utf-8")
            Path(p2).write_text(ptx, encoding="utf-8")
            rc = fpcert_cli.main([
                "verify-ir",
                "--orig", p1,
                "--patched", p2,
                "--orig-ptxas-v", os.path.join(td, "does_not_exist.ptxas"),
                "--json",
            ])
            self.assertEqual(rc, 3, "Missing ptxas path must fail closed with exit code 3 (N3)")

    # ------------------------------------------------------------------
    # 5. Opus Pass-2 blockers (R1–R5, B2 is_sliced residual, Stage C refusal)
    # ------------------------------------------------------------------
    def test_r1_differential_renumbered_loads_witness_replay_and_minimizer_bounds(self):
        # PTX with two loads in swapped order between orig and patched:
        # orig loads [%rd1] with bit-mask AND (unconstrained) and [%rd2] as pure f32 (inferred).
        # patched swaps load order ([%rd2] first, [%rd1] second) and replaces AND with abs.f32 on [%rd1].
        # Both still return NaN on NaN bits at [%rd1], so differential MUST NOT emit PATCH_VERIFIED_FIX!
        ptx_orig = """
        .visible .entry reordered_loads(.param .u64 p_a, .param .u64 p_b, .param .u64 p_out) {
            .reg .u64 %rd<4>;
            .reg .b32 %r<4>;
            .reg .f32 %f<4>;
            ld.param.u64 %rd1, [p_a];
            ld.param.u64 %rd2, [p_b];
            ld.param.u64 %rd3, [p_out];
            ld.global.b32 %r1, [%rd1];
            ld.global.b32 %r2, [%rd2];
            and.b32 %r3, %r1, 0x7fffffff;
            mov.b32 %f1, %r3;
            mov.b32 %f2, %r2;
            add.f32 %f3, %f1, %f2;
            st.global.f32 [%rd3], %f3;
            ret;
        }
        """
        ptx_patched = """
        .visible .entry reordered_loads(.param .u64 p_a, .param .u64 p_b, .param .u64 p_out) {
            .reg .u64 %rd<4>;
            .reg .b32 %r<4>;
            .reg .f32 %f<4>;
            ld.param.u64 %rd1, [p_a];
            ld.param.u64 %rd2, [p_b];
            ld.param.u64 %rd3, [p_out];
            ld.global.b32 %r1, [%rd2];
            ld.global.b32 %r2, [%rd1];
            mov.b32 %f1, %r1;
            mov.b32 %f2, %r2;
            abs.f32 %f2, %f2;
            add.f32 %f3, %f1, %f2;
            st.global.f32 [%rd3], %f3;
            ret;
        }
        """
        fn_o = parse_ptx(ptx_orig).functions[0]
        fn_p = parse_ptx(ptx_patched).functions[0]
        rep = verify_orig_vs_patched_ir(fn_o, fn_p, property_name="NO_UNEXPECTED_NAN", smt_timeout_ms=3000)
        self.assertNotEqual(rep["verdict"], "PATCH_VERIFIED_FIX")
        self.assertEqual(rep["differential_load_match_mode"], "canonical_address_identity")
        self.assertEqual(len(rep["differential_shared_finite_bit_loads"]), 1)
        self.assertEqual(rep["patched_results"][0]["status"], "SAT")

        # Synthetic renumbered loads without raw_inst -> fail closed to empty shared dict
        fn_syn_o = NumFunction(
            name="syn_reorder",
            backend="ptx",
            target_arch="sm_90",
            nodes=(
                NumNode(id="ld_a", op=NumOp.LOAD, dtype=NumType.I32, args=()),
                NumNode(id="ld_b", op=NumOp.LOAD, dtype=NumType.I32, args=()),
                NumNode(id="bc_a", op=NumOp.BITCAST, dtype=NumType.F32, args=("ld_a",), target_dtype=NumType.F32),
                NumNode(id="bc_b", op=NumOp.BITCAST, dtype=NumType.F32, args=("ld_b",), target_dtype=NumType.F32),
                NumNode(id="add_1", op=NumOp.ADD, dtype=NumType.F32, args=("bc_a", "bc_b")),
                NumNode(id="st_1", op=NumOp.STORE, dtype=NumType.F32, args=("add_1",)),
            ),
            inputs=("ld_a", "ld_b"),
            outputs=("st_1",),
        )
        fn_syn_p = NumFunction(
            name="syn_reorder",
            backend="ptx",
            target_arch="sm_90",
            nodes=(
                NumNode(id="ld_b", op=NumOp.LOAD, dtype=NumType.I32, args=()),
                NumNode(id="ld_a", op=NumOp.LOAD, dtype=NumType.I32, args=()),
                NumNode(id="bc_b", op=NumOp.BITCAST, dtype=NumType.F32, args=("ld_b",), target_dtype=NumType.F32),
                NumNode(id="bc_a", op=NumOp.BITCAST, dtype=NumType.F32, args=("ld_a",), target_dtype=NumType.F32),
                NumNode(id="add_1", op=NumOp.ADD, dtype=NumType.F32, args=("bc_a", "bc_b")),
                NumNode(id="st_1", op=NumOp.STORE, dtype=NumType.F32, args=("add_1",)),
            ),
            inputs=("ld_b", "ld_a"),
            outputs=("st_1",),
        )
        rep_syn = verify_orig_vs_patched_ir(fn_syn_o, fn_syn_p, property_name="NO_UNEXPECTED_NAN", smt_timeout_ms=3000)
        self.assertEqual(rep_syn["differential_load_match_mode"], "ambiguous_fail_closed_empty")
        self.assertEqual(rep_syn["differential_shared_finite_bit_loads"], {})

        # Witness minimizer _in_bounds rejects raw NaN/Inf bit patterns (e.g. -1 == 0xFFFFFFFF) when inferred finite
        from fpcert.witness_minimizer import _in_bounds

        self.assertFalse(_in_bounds(-1, None, False, dtype=NumType.I32, raw_bit_layout="f32"))
        self.assertFalse(_in_bounds(0x7F800000, None, False, dtype=NumType.I32, raw_bit_layout="f32"))
        self.assertTrue(_in_bounds(0x3F800000, None, False, dtype=NumType.I32, raw_bit_layout="f32"))

    def test_r2_large_kernel_no_unexpected_nan_preserves_non_div_float_outputs(self):
        # Build >90-node function with 2 safe DIV chains PLUS an independent raw-bit NaN output chain!
        # Under R2, per-target splitting MUST keep `st_nan` in target_groups so allow_raw_bit_nan=True finds SAT.
        nodes = [
            NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32, args=()),
            NumNode(id="c_one", op=NumOp.CONST, dtype=NumType.F32, args=(), const_val=1.0),
            NumNode(id="c_two", op=NumOp.CONST, dtype=NumType.F32, args=(), const_val=2.0),
            NumNode(id="div1", op=NumOp.DIV, dtype=NumType.F32, args=("x", "c_two")),
            NumNode(id="div2", op=NumOp.DIV, dtype=NumType.F32, args=("div1", "c_two")),
            NumNode(id="ld_raw", op=NumOp.LOAD, dtype=NumType.I32, args=()),
            NumNode(id="bc_raw", op=NumOp.BITCAST, dtype=NumType.F32, args=("ld_raw",), target_dtype=NumType.F32),
            NumNode(id="add_raw", op=NumOp.ADD, dtype=NumType.F32, args=("bc_raw", "c_one")),
            NumNode(id="st_nan", op=NumOp.STORE, dtype=NumType.F32, args=("add_raw",)),
        ]
        prev = "div2"
        for i in range(85):
            nid = f"pad_{i}"
            nodes.append(NumNode(id=nid, op=NumOp.ADD, dtype=NumType.F32, args=(prev, "c_one")))
            prev = nid
        nodes.append(NumNode(id="st_div", op=NumOp.STORE, dtype=NumType.F32, args=(prev,)))
        fn = NumFunction(
            name="large_multi_out_nan",
            backend="ptx",
            target_arch="sm_90",
            nodes=tuple(nodes),
            inputs=("x", "ld_raw"),
            outputs=("st_div", "st_nan"),
        )
        self.assertGreater(len(fn.nodes), 90)
        r_raw = verify_property_smt(fn, "NO_UNEXPECTED_NAN", timeout_ms=4000, allow_raw_bit_nan=True)
        self.assertEqual(r_raw.status, "SAT", f"R2 must not drop non-DIV output st_nan on >80-node split: {r_raw}")

    def test_r3_cancellation_rejects_subnormal_underflow_control_edge_and_minimizer_drift(self):
        # (a) Gradual-underflow subnormal: `1 + erf(x)` for x in [-7.6, -7.2] has exact value
        # erfc(7.2) ~ 2.4e-24 (normal), whereas erfc(9.5) ~ 4e-41 < min_normal(F32) = 1.175e-38
        # (non-zero subnormal in F32!). Must NOT be confirmed as SAT cancellation.
        fn_sub = NumFunction(
            name="subnormal_erfc_tail",
            backend="triton",
            target_arch="sm_90",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32, args=()),
                NumNode(id="c1", op=NumOp.CONST, dtype=NumType.F32, args=(), const_val=1.0),
                NumNode(id="e1", op=NumOp.ERF, dtype=NumType.F32, args=("x",)),
                NumNode(id="add1", op=NumOp.ADD, dtype=NumType.F32, args=("c1", "e1")),
                NumNode(id="st1", op=NumOp.STORE, dtype=NumType.F32, args=("add1",)),
            ),
            inputs=("x",),
            outputs=("st1",),
        )
        r_sub = verify_property_smt(
            fn_sub,
            "NO_CATASTROPHIC_CANCELLATION",
            timeout_ms=3000,
            input_bounds={"x": (-9.8, -9.4)},
        )
        self.assertNotEqual(r_sub.status, "SAT", f"Subnormal underflow (< min_normal) must not confirm as SAT: {r_sub}")

        # (b) Control-edge-only output (path_preds, NOT data-reachable from add1) must NOT be attributed!
        from fpcert.numir import PathGuard
        from fpcert.smt_encoder import _confirm_cancellation_concrete, eval_mpfr200

        fn_ctrl = NumFunction(
            name="ctrl_edge_only",
            backend="triton",
            target_arch="sm_90",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32, args=()),
                NumNode(id="u", op=NumOp.INPUT, dtype=NumType.F32, args=()),
                NumNode(id="c1", op=NumOp.CONST, dtype=NumType.F32, args=(), const_val=1.0),
                NumNode(id="c0", op=NumOp.CONST, dtype=NumType.F32, args=(), const_val=0.0),
                NumNode(id="e1", op=NumOp.ERF, dtype=NumType.F32, args=("x",)),
                NumNode(id="add1", op=NumOp.ADD, dtype=NumType.F32, args=("c1", "e1")),
                NumNode(id="cmp1", op=NumOp.CMP_EQ, dtype=NumType.I1, args=("add1", "c0")),
                NumNode(
                    id="st_ctrl",
                    op=NumOp.STORE,
                    dtype=NumType.F32,
                    args=("u",),
                    path_preds=(PathGuard(pred_id="cmp1", expected_truth=True),),
                ),
            ),
            inputs=("x", "u"),
            outputs=("st_ctrl",),
        )
        w = {"x": -4.0, "u": 1.0}
        c_env, _ = eval_concrete_ieee(fn_ctrl, w)
        m_env = eval_mpfr200(fn_ctrl, w)
        ok_ctrl, *_ = _confirm_cancellation_concrete(
            fn=fn_ctrl,
            nmap=fn_ctrl.node_map(),
            c_env=c_env,
            m_env=m_env,
            target_id="add1",
            out_ids=["st_ctrl"],
            cancel_rel_tol=1e-2,
        )
        self.assertFalse(ok_ctrl, "Control-edge-only output must not be confirmed as cancellation of add1")

        # (c) Minimizer _still_violates must NOT drift witness from target_node_id="add_a" to unrelated "add_b"!
        from fpcert.witness_minimizer import _still_violates

        fn_two = NumFunction(
            name="two_cancel_targets",
            backend="triton",
            target_arch="sm_90",
            nodes=(
                NumNode(id="xa", op=NumOp.INPUT, dtype=NumType.F32, args=()),
                NumNode(id="xb", op=NumOp.INPUT, dtype=NumType.F32, args=()),
                NumNode(id="c1", op=NumOp.CONST, dtype=NumType.F32, args=(), const_val=1.0),
                NumNode(id="ea", op=NumOp.ERF, dtype=NumType.F32, args=("xa",)),
                NumNode(id="eb", op=NumOp.ERF, dtype=NumType.F32, args=("xb",)),
                NumNode(id="add_a", op=NumOp.ADD, dtype=NumType.F32, args=("c1", "ea")),
                NumNode(id="add_b", op=NumOp.ADD, dtype=NumType.F32, args=("c1", "eb")),
                NumNode(id="st_a", op=NumOp.STORE, dtype=NumType.F32, args=("add_a",)),
                NumNode(id="st_b", op=NumOp.STORE, dtype=NumType.F32, args=("add_b",)),
            ),
            inputs=("xa", "xb"),
            outputs=("st_a", "st_b"),
        )
        # When xa=0.0 (no cancellation on add_a!) and xb=-4.0 (cancels on add_b), target_node_id="add_a" MUST be False!
        ok_drift, *_ = _still_violates(
            fn_two,
            "NO_CATASTROPHIC_CANCELLATION",
            {"xa": 0.0, "xb": -4.0},
            target_node_id="add_a",
        )
        self.assertFalse(ok_drift, "Minimizer must not drift witness from add_a onto unrelated add_b")

    def test_r4_hot_kernel_ptxas_required_mangled_names_file_override_and_one_sided_ptxas(self):
        # R4.1: Virtual .reg delta=0 on hot attention kernel WITHOUT ptxas -v STILL emits REGISTER_PRESSURE_UNVERIFIED!
        ptx_hot = ".visible .entry flash_fwd_kernel()\n{\n    .reg .f32 %f<32>;\n    ret;\n}\n"
        rp_virt = analyze_register_pressure(
            orig_ptx_text=ptx_hot,
            patched_ptx_text=ptx_hot,
            orig_function="flash_fwd_kernel",
            patched_function="flash_fwd_kernel",
        )
        self.assertEqual(rp_virt["register_delta"], 0)
        self.assertIsNone(rp_virt["regs_delta"])
        self.assertFalse(rp_virt["register_pressure_risk"])
        self.assertTrue(rp_virt["register_pressure_unverified"])
        self.assertIn("REGISTER_PRESSURE_UNVERIFIED", rp_virt["flags"])

        # R4.2: Itanium C++ mangled names (CUTLASS GEMM & FlashAttention) detected as hot!
        for mangled in (
            "_ZN7cutlass6KernelINS_4gemm6kernel13GemmUniversalIddEEE",
            "_Z28flash_fwd_kernel_splitkv_f16ILi128EEvPKv",
            "_ZN8flash_ml20fused_moe_gemm_entryEv",
        ):
            self.assertTrue(
                is_hot_attention_or_gemm_kernel(function_name=mangled),
                f"Expected Itanium mangled name to match hot attention/GEMM: {mangled}",
            )

        # R4.4: One-sided ptxas -v emits PTXAS_ONE_SIDED!
        ptxas_only_orig = (
            "ptxas info    : Compiling entry function 'elem_norm' for 'sm_90a'\n"
            "ptxas info    : Used 32 registers, 0 bytes cmem[0]\n"
        )
        rp_onesided = analyze_register_pressure(
            orig_function="elem_norm",
            patched_function="elem_norm",
            orig_ptxas_v=ptxas_only_orig,
            patched_ptxas_v=None,
        )
        self.assertTrue(rp_onesided["ptxas_one_sided"])
        self.assertIn("PTXAS_ONE_SIDED", rp_onesided["flags"])

        # Parser nits: .extern .func prototype before real entry, and nested callee Function properties in ptxas -v
        ptx_with_proto = (
            ".extern .func flash_fwd_kernel();\n"
            ".visible .entry flash_fwd_kernel()\n{\n    .reg .f32 %f<12>;\n    ret;\n}\n"
        )
        self.assertEqual(parse_ptx_declared_registers(ptx_with_proto, "flash_fwd_kernel")["total_declared_registers"], 12)
        ptxas_nested = (
            "ptxas info    : Compiling entry function 'flash_fwd_kernel' for 'sm_90a'\n"
            "ptxas info    : Function properties for __helper_callee\n"
            "    32 bytes stack frame, 32 bytes spill stores, 32 bytes spill loads\n"
            "ptxas info    : Used 64 registers, 0 bytes cmem[0]\n"
        )
        parsed_nested = parse_ptxas_v_output(ptxas_nested, "flash_fwd_kernel")
        self.assertEqual(parsed_nested["used_regs"], 64)
        self.assertEqual(parsed_nested["spill_stores_bytes"], 0)
        self.assertEqual(parsed_nested["stack_frame_bytes"], 0)


    def test_r5_multiarg_bitcast_allows_arbitrary_ieee_nan_payloads(self):
        # R5: When a float lane is NaN, multi-arg BITCAST MUST allow PTX canonical NaN (0x7FFF for F16/BF16)
        # and negative NaN (0xFFFF), NOT just a single hardcoded payload, while rejecting non-NaN bit patterns!
        fn = NumFunction(
            name="pack_nan_check",
            backend="ptx",
            target_arch="sm_90",
            nodes=(
                NumNode(id="a", op=NumOp.INPUT, dtype=NumType.BF16, args=()),
                NumNode(id="b", op=NumOp.INPUT, dtype=NumType.F16, args=()),
                NumNode(id="pk", op=NumOp.BITCAST, dtype=NumType.I32, args=("a", "b"), target_dtype=NumType.I32),
            ),
            inputs=("a", "b"),
            outputs=("pk",),
        )
        for ptx_nan_u16 in (0x7FFF, 0xFFFF, 0x7FC0, 0x7F81):
            s = z3.Solver()
            zenv, _, _, _ = _encode_function_to_z3(fn, s, assume_finite_inputs=False)
            s.add(z3.fpIsNaN(zenv["a"]))
            s.add(zenv["b"] == z3.FPVal(1.0, z3.Float16()))
            s.add(z3.Extract(15, 0, zenv["pk"]) == z3.BitVecVal(ptx_nan_u16, 16))
            self.assertEqual(s.check(), z3.sat, f"R5 must allow valid BF16 NaN payload 0x{ptx_nan_u16:04x}")

        # Must NOT allow non-NaN pattern 0x3F80 (1.0) or 0x7F80 (+Inf) when `a` is NaN!
        for non_nan_u16 in (0x3F80, 0x7F80, 0x0000):
            s = z3.Solver()
            zenv, _, _, _ = _encode_function_to_z3(fn, s, assume_finite_inputs=False)
            s.add(z3.fpIsNaN(zenv["a"]))
            s.add(z3.Extract(15, 0, zenv["pk"]) == z3.BitVecVal(non_nan_u16, 16))
            self.assertEqual(s.check(), z3.unsat, f"R5 must reject non-NaN bits 0x{non_nan_u16:04x} for NaN lane")

    def test_b2_residual_is_sliced_blocks_verify_property_smt_auto_inference(self):
        # B2 residual: calling verify_property_smt on an ALREADY-SLICED function (via extract_cone or
        # slice_function_to_roots) MUST NOT auto-infer finite bit-loads because integer users were pruned!
        from fpcert.numir import extract_cone

        fn_mixed = NumFunction(
            name="mixed_pre_sliced",
            backend="ptx",
            target_arch="sm_90",
            nodes=(
                NumNode(id="ld_1", op=NumOp.LOAD, dtype=NumType.I32, args=()),
                NumNode(id="c_1", op=NumOp.CONST, dtype=NumType.I32, args=(), const_int=1),
                NumNode(id="iadd_dead", op=NumOp.IADD, dtype=NumType.I32, args=("ld_1", "c_1")),
                NumNode(id="bc_f", op=NumOp.BITCAST, dtype=NumType.F32, args=("ld_1",), target_dtype=NumType.F32),
                NumNode(id="st_f", op=NumOp.STORE, dtype=NumType.F32, args=("bc_f",)),
            ),
            inputs=("ld_1",),
            outputs=("st_f",),
        )
        cone_fn = extract_cone(fn_mixed, "st_f")
        self.assertTrue(cone_fn.is_sliced)
        r_cone = verify_property_smt(cone_fn, "NO_UNEXPECTED_NAN", timeout_ms=3000)
        self.assertEqual(r_cone.status, "SAT", f"Pre-sliced cone must not auto-infer finite bit-loads: {r_cone}")
        self.assertNotIn("inferred_finite_bit_loads", r_cone.details or {})

    def test_stage_c_residual_refuses_lean_cert_when_unsat_depends_on_inferred_bit_loads(self):
        # Stage C residual: ld.global.b16 -> bf16 + 1.0 is UNSAT ONLY under inferred finite bit-loads
        # (under allow_raw_bit_nan=True it is SAT). Stage C MUST refuse unconditional Lean certification!
        from fpcert.certificate_bundle import build_certificate_bundle
        from fpcert.lean_cert_emitter import certify_numir_function

        ptx = """
        .visible .entry load_bf16_add_cert(.param .u64 p_in, .param .u64 p_out) {
            .reg .u64 %rd<3>;
            .reg .b16 %rs<4>;
            .reg .f32 %f<4>;
            ld.param.u64 %rd1, [p_in];
            ld.param.u64 %rd2, [p_out];
            ld.global.b16 %rs1, [%rd1];
            cvt.f32.bf16 %f1, %rs1;
            add.f32 %f2, %f1, 0f3F800000;
            st.global.f32 [%rd2], %f2;
            ret;
        }
        """
        fn = parse_ptx(ptx).functions[0]
        smt_res, lean_out = certify_numir_function(fn, "NO_UNEXPECTED_NAN", smt_timeout_ms=3000)
        self.assertEqual(smt_res.status, "UNSAT")
        self.assertIsNotNone(lean_out)
        self.assertFalse(lean_out.verified)
        self.assertEqual(lean_out.status, "REFUSED_REQUIRES_INFERRED_BIT_LOAD_ASSUMPTIONS")

        bundle = build_certificate_bundle(fn, "NO_UNEXPECTED_NAN", smt_timeout_ms=3000)
        self.assertFalse(bundle["certified"])
        self.assertTrue(bundle["stage_b_assumptions"]["inferred_finite_bit_loads"])
        self.assertEqual(bundle["stage_c_lean_nanoda"]["status"], "REFUSED_REQUIRES_INFERRED_BIT_LOAD_ASSUMPTIONS")

    def test_pass3_blocker1_swapped_ld_param_registers_and_redefined_addr(self):
        # Exact Opus Pass-3 Blocker 1 concrete attack:
        # orig: %rd1 <- [p_a] (pure f32 -> inferred), %rd2 <- [p_b] (AND mask -> unconstrained)
        # patched: swaps ld.param allocation (%rd1 <- [p_b], %rd2 <- [p_a]) and replaces AND with abs.f32
        # (NOT a fix because abs(NaN) == NaN!).
        # Provenance tracking MUST tie loads to param symbols (p_a vs p_b), NOT virtual register names (%rd1/%rd2),
        # so patched is verified with p_b unconstrained -> SAT + replay contradiction -> NOT PATCH_VERIFIED_FIX!
        ptx_orig = """
        .visible .entry swapped_params(.param .u64 p_a, .param .u64 p_b, .param .u64 p_out) {
            .reg .u64 %rd<4>;
            .reg .b32 %r<4>;
            .reg .f32 %f<5>;
            .reg .pred %p<2>;
            ld.param.u64 %rd1, [p_a];
            ld.param.u64 %rd2, [p_b];
            ld.param.u64 %rd3, [p_out];
            ld.global.b32 %r1, [%rd1];
            ld.global.b32 %r2, [%rd2];
            mov.b32 %f1, %r1;
            setp.gt.f32 %p1, %f1, 0f00000000;
            and.b32 %r3, %r2, 0x7fffffff;
            mov.b32 %f2, %r3;
            add.f32 %f3, %f2, 0f3F800000;
            selp.f32 %f4, 0f3F800000, %f3, %p1;
            st.global.f32 [%rd3], %f4;
            ret;
        }
        """
        ptx_patched = """
        .visible .entry swapped_params(.param .u64 p_a, .param .u64 p_b, .param .u64 p_out) {
            .reg .u64 %rd<4>;
            .reg .b32 %r<4>;
            .reg .f32 %f<5>;
            .reg .pred %p<2>;
            ld.param.u64 %rd1, [p_b];
            ld.param.u64 %rd2, [p_a];
            ld.param.u64 %rd3, [p_out];
            ld.global.b32 %r1, [%rd2];
            ld.global.b32 %r2, [%rd1];
            mov.b32 %f1, %r1;
            setp.gt.f32 %p1, %f1, 0f00000000;
            mov.b32 %f2, %r2;
            abs.f32 %f2, %f2;
            add.f32 %f3, %f2, 0f3F800000;
            selp.f32 %f4, 0f3F800000, %f3, %p1;
            st.global.f32 [%rd3], %f4;
            ret;
        }
        """
        fn_o = parse_ptx(ptx_orig).functions[0]
        fn_p = parse_ptx(ptx_patched).functions[0]
        rep = verify_orig_vs_patched_ir(fn_o, fn_p, property_name="NO_UNEXPECTED_NAN", smt_timeout_ms=3000)
        self.assertNotEqual(rep["verdict"], "PATCH_VERIFIED_FIX", f"Swapped ld.param regs must NOT fake fix: {rep}")
        self.assertEqual(rep["differential_load_match_mode"], "canonical_address_identity")
        self.assertEqual(rep["orig_results"][0]["status"], "SAT")
        self.assertEqual(rep["patched_results"][0]["status"], "SAT")
        # Both sides constrained ONLY the `p_a` load (leaving `p_b` unconstrained on both orig and patched!)
        o_shared = rep["differential_shared_finite_bit_loads"]
        p_shared = rep["differential_shared_patched_finite_bit_loads"]
        self.assertEqual(len(o_shared), 1)
        self.assertEqual(len(p_shared), 1)
        o_id = next(iter(o_shared))
        p_id = next(iter(p_shared))
        self.assertEqual(fn_o.node_map()[o_id].meta_dict().get("addr_provenance"), "global:param#0:.u64@0:0")
        self.assertEqual(fn_p.node_map()[p_id].meta_dict().get("addr_provenance"), "global:param#0:.u64@0:0")
        # Defense-in-depth: provenance-mapped witness replay also independently detects patched NaN!
        from fpcert.certificate_bundle import _match_differential_inferred_loads, _replay_orig_witness_violates_patched

        _, _, o2p, _ = _match_differential_inferred_loads(
            fn_o, fn_p, rep["orig_inferred_finite_bit_loads"], rep["patched_inferred_finite_bit_loads"], False
        )
        r_o_smt = verify_property_smt(fn_o, "NO_UNEXPECTED_NAN", timeout_ms=3000, _pre_slice_inferred_finite_loads=o_shared)
        self.assertTrue(_replay_orig_witness_violates_patched(fn_p, "NO_UNEXPECTED_NAN", r_o_smt, o2p))

        # Dynamic address redefinition (`add.s64 %rd1, %rd1, %rd4`) MUST kill provenance and fail closed to empty!
        ptx_dyn = """
        .visible .entry dyn_addr(.param .u64 p_a, .param .u64 p_out) {
            .reg .u64 %rd<5>;
            .reg .b32 %r<2>;
            .reg .f32 %f<3>;
            ld.param.u64 %rd1, [p_a];
            ld.param.u64 %rd2, [p_out];
            add.s64 %rd1, %rd1, %rd4;
            ld.global.b32 %r1, [%rd1];
            mov.b32 %f1, %r1;
            add.f32 %f2, %f1, 0f3F800000;
            st.global.f32 [%rd2], %f2;
            ret;
        }
        """
        fn_d1 = parse_ptx(ptx_dyn).functions[0]
        fn_d2 = parse_ptx(ptx_dyn).functions[0]
        rep_d = verify_orig_vs_patched_ir(fn_d1, fn_d2, property_name="NO_UNEXPECTED_NAN", smt_timeout_ms=3000)
        self.assertEqual(rep_d["differential_load_match_mode"], "ambiguous_fail_closed_empty")
        self.assertEqual(rep_d["differential_shared_finite_bit_loads"], {})

    def test_pass4_residuals_1a_call_return_1b_shifted_params_1c_reg_shadowing(self):
        # Residual 1a: Call-return local `.param` symbols (`rx`/`ry`) MUST NOT seed provenance!
        ptx_call_orig = """
        .visible .entry call_swap(.param .u64 p_out) {
            .reg .u64 %rd<4>;
            .reg .b32 %r<4>;
            .reg .f32 %f<5>;
            .reg .pred %p<2>;
            ld.param.u64 %rd3, [p_out];
            { .param .b64 rx; call.uni (rx), get_a, (); ld.param.b64 %rd1, [rx]; }
            { .param .b64 ry; call.uni (ry), get_b, (); ld.param.b64 %rd2, [ry]; }
            ld.global.b32 %r1, [%rd1];
            ld.global.b32 %r2, [%rd2];
            mov.b32 %f1, %r1;
            setp.gt.f32 %p1, %f1, 0f00000000;
            and.b32 %r3, %r2, 0x7fffffff;
            mov.b32 %f2, %r3;
            add.f32 %f3, %f2, 0f3F800000;
            selp.f32 %f4, 0f3F800000, %f3, %p1;
            st.global.f32 [%rd3], %f4;
            ret;
        }
        """
        ptx_call_patched = """
        .visible .entry call_swap(.param .u64 p_out) {
            .reg .u64 %rd<4>;
            .reg .b32 %r<4>;
            .reg .f32 %f<5>;
            .reg .pred %p<2>;
            ld.param.u64 %rd3, [p_out];
            { .param .b64 rx; call.uni (rx), get_b, (); ld.param.b64 %rd1, [rx]; }
            { .param .b64 ry; call.uni (ry), get_a, (); ld.param.b64 %rd2, [ry]; }
            ld.global.b32 %r1, [%rd2];
            ld.global.b32 %r2, [%rd1];
            mov.b32 %f1, %r1;
            setp.gt.f32 %p1, %f1, 0f00000000;
            mov.b32 %f2, %r2;
            abs.f32 %f2, %f2;
            add.f32 %f3, %f2, 0f3F800000;
            selp.f32 %f4, 0f3F800000, %f3, %p1;
            st.global.f32 [%rd3], %f4;
            ret;
        }
        """
        rep_1a = verify_orig_vs_patched_ir(
            parse_ptx(ptx_call_orig).functions[0],
            parse_ptx(ptx_call_patched).functions[0],
            property_name="NO_UNEXPECTED_NAN",
            smt_timeout_ms=3000,
        )
        self.assertNotEqual(rep_1a["verdict"], "PATCH_VERIFIED_FIX")
        self.assertEqual(rep_1a["differential_load_match_mode"], "ambiguous_fail_closed_empty")
        self.assertEqual(rep_1a["differential_shared_finite_bit_loads"], {})

        # Residual 1b: Inserted parameter shifting `_param_N` MUST fail closed via parameter signature check!
        ptx_shift_orig = """
        .visible .entry k_shift(.param .u64 k_param_0, .param .u64 k_param_1, .param .u64 k_param_2) {
            .reg .u64 %rd<4>;
            .reg .b32 %r<4>;
            .reg .f32 %f<5>;
            .reg .pred %p<2>;
            ld.param.u64 %rd1, [k_param_0];
            ld.param.u64 %rd2, [k_param_1];
            ld.param.u64 %rd3, [k_param_2];
            ld.global.b32 %r1, [%rd1];
            ld.global.b32 %r2, [%rd2];
            mov.b32 %f1, %r1;
            setp.gt.f32 %p1, %f1, 0f00000000;
            and.b32 %r3, %r2, 0x7fffffff;
            mov.b32 %f2, %r3;
            add.f32 %f3, %f2, 0f3F800000;
            selp.f32 %f4, 0f3F800000, %f3, %p1;
            st.global.f32 [%rd3], %f4;
            ret;
        }
        """
        ptx_shift_patched = """
        .visible .entry k_shift(.param .u64 k_param_0, .param .u64 k_param_1, .param .u64 k_param_2, .param .u64 k_param_3) {
            .reg .u64 %rd<5>;
            .reg .b32 %r<4>;
            .reg .f32 %f<5>;
            .reg .pred %p<2>;
            ld.param.u64 %rd1, [k_param_1];
            ld.param.u64 %rd2, [k_param_0];
            ld.param.u64 %rd3, [k_param_3];
            ld.global.b32 %r1, [%rd1];
            ld.global.b32 %r2, [%rd2];
            mov.b32 %f1, %r1;
            setp.gt.f32 %p1, %f1, 0f00000000;
            mov.b32 %f2, %r2;
            abs.f32 %f2, %f2;
            add.f32 %f3, %f2, 0f3F800000;
            selp.f32 %f4, 0f3F800000, %f3, %p1;
            st.global.f32 [%rd3], %f4;
            ret;
        }
        """
        rep_1b = verify_orig_vs_patched_ir(
            parse_ptx(ptx_shift_orig).functions[0],
            parse_ptx(ptx_shift_patched).functions[0],
            property_name="NO_UNEXPECTED_NAN",
            smt_timeout_ms=3000,
        )
        self.assertNotEqual(rep_1b["verdict"], "PATCH_VERIFIED_FIX")
        self.assertEqual(rep_1b["differential_load_match_mode"], "ambiguous_fail_closed_empty")
        self.assertEqual(rep_1b["differential_shared_finite_bit_loads"], {})

        # Residual 1c: Nested scope `{ .reg .u64 %rd1; ld.param.u64 %rd1, [p_b]; }` shadowing outer `%rd1`
        # AND multi-statement single line `ld.param.u64 %rd1,[p_a]; add.s64 %rd1,%rd1,%rd4;` MUST clear provenance!
        ptx_shadow_orig = """
        .visible .entry shadow_k(.param .u64 p_a, .param .u64 p_b, .param .u64 p_out) {
            .reg .u64 %rd<4>;
            .reg .b32 %r<4>;
            .reg .f32 %f<5>;
            .reg .pred %p<2>;
            ld.param.u64 %rd1, [p_a];
            ld.param.u64 %rd2, [p_b];
            ld.param.u64 %rd3, [p_out];
            {
                .reg .u64 %rd1;
                ld.param.u64 %rd1, [p_b];
            }
            ld.global.b32 %r1, [%rd1];
            ld.global.b32 %r2, [%rd2];
            mov.b32 %f1, %r1;
            setp.gt.f32 %p1, %f1, 0f00000000;
            and.b32 %r3, %r2, 0x7fffffff;
            mov.b32 %f2, %r3;
            add.f32 %f3, %f2, 0f3F800000;
            selp.f32 %f4, 0f3F800000, %f3, %p1;
            st.global.f32 [%rd3], %f4;
            ret;
        }
        """
        ptx_shadow_patched = """
        .visible .entry shadow_k(.param .u64 p_a, .param .u64 p_b, .param .u64 p_out) {
            .reg .u64 %rd<4>;
            .reg .b32 %r<4>;
            .reg .f32 %f<5>;
            .reg .pred %p<2>;
            ld.param.u64 %rd1, [p_a];
            ld.param.u64 %rd2, [p_b];
            ld.param.u64 %rd3, [p_out];
            ld.global.b32 %r1, [%rd1];
            ld.global.b32 %r2, [%rd2];
            mov.b32 %f1, %r1;
            setp.gt.f32 %p1, %f1, 0f00000000;
            mov.b32 %f2, %r2;
            abs.f32 %f2, %f2;
            add.f32 %f3, %f2, 0f3F800000;
            selp.f32 %f4, 0f3F800000, %f3, %p1;
            st.global.f32 [%rd3], %f4;
            ret;
        }
        """
        rep_1c = verify_orig_vs_patched_ir(
            parse_ptx(ptx_shadow_orig).functions[0],
            parse_ptx(ptx_shadow_patched).functions[0],
            property_name="NO_UNEXPECTED_NAN",
            smt_timeout_ms=3000,
        )
        self.assertNotEqual(rep_1c["verdict"], "PATCH_VERIFIED_FIX")
        self.assertEqual(rep_1c["differential_load_match_mode"], "ambiguous_fail_closed_empty")
        self.assertEqual(rep_1c["differential_shared_finite_bit_loads"], {})

        # Multi-statement single line with dynamic add MUST kill provenance
        ptx_multistmt = """
        .visible .entry multi_stmt(.param .u64 p_a, .param .u64 p_out) {
            .reg .u64 %rd<5>;
            .reg .b32 %r<2>;
            .reg .f32 %f<3>;
            ld.param.u64 %rd1, [p_a]; add.s64 %rd1, %rd1, %rd4;
            ld.param.u64 %rd2, [p_out];
            ld.global.b32 %r1, [%rd1];
            mov.b32 %f1, %r1;
            add.f32 %f2, %f1, 0f3F800000;
            st.global.f32 [%rd2], %f2;
            ret;
        }
        """
        fn_ms = parse_ptx(ptx_multistmt).functions[0]
        global_lds = [n for n in fn_ms.nodes if n.op == NumOp.LOAD and "ld.global" in (n.raw_inst or "")]
        self.assertEqual(len(global_lds), 1)
        self.assertNotIn("addr_provenance", global_lds[0].meta_dict())

    def test_pass5_blocker_a_param_and_reg_shadowing_and_blocker_b_same_line_label(self):
        # Blocker A variant 1: in-body `.param .b64 p_a;` shadows declared entry parameter `p_a`!
        ptx_param_shadow_orig = """
        .visible .entry k_shadow_param(.param .u64 p_a, .param .u64 p_b, .param .u64 p_out) {
            .reg .u64 %rd<4>;
            .reg .b32 %r<4>;
            .reg .f32 %f<5>;
            .reg .pred %p<2>;
            ld.param.u64 %rd3, [p_out];
            { .param .b64 p_a; call.uni (p_a), get_b, (); ld.param.b64 %rd1, [p_a]; }
            ld.param.u64 %rd2, [p_b];
            ld.global.b32 %r1, [%rd1];
            ld.global.b32 %r2, [%rd2];
            mov.b32 %f1, %r1;
            setp.gt.f32 %p1, %f1, 0f00000000;
            and.b32 %r3, %r2, 0x7fffffff;
            mov.b32 %f2, %r3;
            add.f32 %f3, %f2, 0f3F800000;
            selp.f32 %f4, 0f3F800000, %f3, %p1;
            st.global.f32 [%rd3], %f4;
            ret;
        }
        """
        ptx_param_shadow_patched = """
        .visible .entry k_shadow_param(.param .u64 p_a, .param .u64 p_b, .param .u64 p_out) {
            .reg .u64 %rd<4>;
            .reg .b32 %r<4>;
            .reg .f32 %f<5>;
            .reg .pred %p<2>;
            ld.param.u64 %rd1, [p_a];
            ld.param.u64 %rd2, [p_b];
            ld.param.u64 %rd3, [p_out];
            ld.global.b32 %r1, [%rd2];
            ld.global.b32 %r2, [%rd1];
            mov.b32 %f1, %r1;
            setp.gt.f32 %p1, %f1, 0f00000000;
            mov.b32 %f2, %r2;
            abs.f32 %f2, %f2;
            add.f32 %f3, %f2, 0f3F800000;
            selp.f32 %f4, 0f3F800000, %f3, %p1;
            st.global.f32 [%rd3], %f4;
            ret;
        }
        """
        rep_a1 = verify_orig_vs_patched_ir(
            parse_ptx(ptx_param_shadow_orig).functions[0],
            parse_ptx(ptx_param_shadow_patched).functions[0],
            property_name="NO_UNEXPECTED_NAN",
            smt_timeout_ms=3000,
        )
        self.assertNotEqual(rep_a1["verdict"], "PATCH_VERIFIED_FIX")
        self.assertEqual(rep_a1["differential_load_match_mode"], "ambiguous_fail_closed_empty")
        self.assertEqual(rep_a1["differential_shared_finite_bit_loads"], {})

        # Blocker A variant 2: bare-identifier `.reg .u64 p_a;` shadows entry parameter `p_a`!
        ptx_reg_shadow_orig = """
        .visible .entry k_shadow_reg(.param .u64 p_a, .param .u64 p_b, .param .u64 p_out) {
            .reg .u64 %rd<10>;
            .reg .b32 %r<4>;
            .reg .f32 %f<5>;
            .reg .pred %p<2>;
            ld.param.u64 %rd3, [p_out];
            ld.param.u64 %rd2, [p_b];
            { .reg .u64 p_a; mov.u64 p_a, %rd9; ld.param.u64 %rd1, [p_a]; }
            ld.global.b32 %r1, [%rd1];
            ld.global.b32 %r2, [%rd2];
            mov.b32 %f1, %r1;
            setp.gt.f32 %p1, %f1, 0f00000000;
            and.b32 %r3, %r2, 0x7fffffff;
            mov.b32 %f2, %r3;
            add.f32 %f3, %f2, 0f3F800000;
            selp.f32 %f4, 0f3F800000, %f3, %p1;
            st.global.f32 [%rd3], %f4;
            ret;
        }
        """
        rep_a2 = verify_orig_vs_patched_ir(
            parse_ptx(ptx_reg_shadow_orig).functions[0],
            parse_ptx(ptx_param_shadow_patched).functions[0],
            property_name="NO_UNEXPECTED_NAN",
            smt_timeout_ms=3000,
        )
        self.assertNotEqual(rep_a2["verdict"], "PATCH_VERIFIED_FIX")
        self.assertEqual(rep_a2["differential_load_match_mode"], "ambiguous_fail_closed_empty")
        self.assertEqual(rep_a2["differential_shared_finite_bit_loads"], {})

        # Blocker B: same-line `LOOP: ld.global.b32 %r1, [%rd1];` MUST peel label, clear reg_prov,
        # AND still parse the `ld.global.b32` instruction into NumIR without losing it!
        ptx_same_line_lbl = """
        .visible .entry loop_inline_lbl(.param .u64 p_a, .param .u64 p_out) {
            .reg .u64 %rd<5>;
            .reg .b32 %r<2>;
            .reg .f32 %f<3>;
            ld.param.u64 %rd1, [p_a];
            ld.param.u64 %rd2, [p_out];
            LOOP: ld.global.b32 %r1, [%rd1];
            add.s64 %rd1, %rd1, %rd4;
            mov.b32 %f1, %r1;
            add.f32 %f2, %f1, 0f3F800000;
            st.global.f32 [%rd2], %f2;
            ret;
        }
        """
        fn_lbl = parse_ptx(ptx_same_line_lbl).functions[0]
        g_lds = [n for n in fn_lbl.nodes if n.op == NumOp.LOAD and "ld.global" in (n.raw_inst or "")]
        self.assertEqual(len(g_lds), 1, "Same-line label instruction must NOT be dropped from NumIR")
        self.assertEqual(g_lds[0].block, "LOOP")
        self.assertNotIn("addr_provenance", g_lds[0].meta_dict(), "Same-line label must clear reg_prov")
        rep_b = verify_orig_vs_patched_ir(fn_lbl, fn_lbl, property_name="NO_UNEXPECTED_NAN", smt_timeout_ms=3000)
        self.assertEqual(rep_b["differential_load_match_mode"], "ambiguous_fail_closed_empty")
        self.assertEqual(rep_b["differential_shared_finite_bit_loads"], {})

    def test_pass6_blocker_c_label_before_brace_variants(self):
        ptx_patched = """
        .visible .entry k_lbl_brace(.param .u64 p_a, .param .u64 p_b, .param .u64 p_out) {
            .reg .u64 %rd<4>;
            .reg .b32 %r<4>;
            .reg .f32 %f<5>;
            .reg .pred %p<2>;
            ld.param.u64 %rd1, [p_a];
            ld.param.u64 %rd2, [p_b];
            ld.param.u64 %rd3, [p_out];
            ld.global.b32 %r1, [%rd2];
            ld.global.b32 %r2, [%rd1];
            mov.b32 %f1, %r1;
            setp.gt.f32 %p1, %f1, 0f00000000;
            mov.b32 %f2, %r2;
            abs.f32 %f2, %f2;
            add.f32 %f3, %f2, 0f3F800000;
            selp.f32 %f4, 0f3F800000, %f3, %p1;
            st.global.f32 [%rd3], %f4;
            ret;
        }
        """
        fn_patched = parse_ptx(ptx_patched).functions[0]

        # Variant 1: `LBL: { .param .b64 p_a; ... }`
        ptx_v1 = """
        .visible .entry k_lbl_brace(.param .u64 p_a, .param .u64 p_b, .param .u64 p_out) {
            .reg .u64 %rd<10>;
            .reg .b32 %r<4>;
            .reg .f32 %f<5>;
            .reg .pred %p<2>;
            ld.param.u64 %rd3, [p_out];
            ld.param.u64 %rd9, [p_b];
            LBL: { .param .b64 p_a; st.param.b64 [p_a], %rd9; ld.param.u64 %rd1, [p_a]; ld.global.b32 %r1, [%rd1]; }
            ld.param.u64 %rd2, [p_b];
            ld.global.b32 %r2, [%rd2];
            mov.b32 %f1, %r1;
            setp.gt.f32 %p1, %f1, 0f00000000;
            and.b32 %r3, %r2, 0x7fffffff;
            mov.b32 %f2, %r3;
            add.f32 %f3, %f2, 0f3F800000;
            selp.f32 %f4, 0f3F800000, %f3, %p1;
            st.global.f32 [%rd3], %f4;
            ret;
        }
        """
        # Variant 2: `LBL: { .reg .u64 p_a; ... }`
        ptx_v2 = """
        .visible .entry k_lbl_brace(.param .u64 p_a, .param .u64 p_b, .param .u64 p_out) {
            .reg .u64 %rd<10>;
            .reg .b32 %r<4>;
            .reg .f32 %f<5>;
            .reg .pred %p<2>;
            ld.param.u64 %rd3, [p_out];
            ld.param.u64 %rd9, [p_b];
            LBL: { .reg .u64 p_a; mov.u64 p_a, %rd9; ld.param.u64 %rd1, [p_a]; ld.global.b32 %r1, [%rd1]; }
            ld.param.u64 %rd2, [p_b];
            ld.global.b32 %r2, [%rd2];
            mov.b32 %f1, %r1;
            setp.gt.f32 %p1, %f1, 0f00000000;
            and.b32 %r3, %r2, 0x7fffffff;
            mov.b32 %f2, %r3;
            add.f32 %f3, %f2, 0f3F800000;
            selp.f32 %f4, 0f3F800000, %f3, %p1;
            st.global.f32 [%rd3], %f4;
            ret;
        }
        """
        # Variant 3: `LBL: } { .param .b64 p_a; ... }`
        ptx_v3 = """
        .visible .entry k_lbl_brace(.param .u64 p_a, .param .u64 p_b, .param .u64 p_out) {
            .reg .u64 %rd<10>;
            .reg .b32 %r<4>;
            .reg .f32 %f<5>;
            .reg .pred %p<2>;
            ld.param.u64 %rd3, [p_out];
            ld.param.u64 %rd9, [p_b];
            {
            LBL: } { .param .b64 p_a; st.param.b64 [p_a], %rd9; ld.param.u64 %rd1, [p_a]; ld.global.b32 %r1, [%rd1]; }
            ld.param.u64 %rd2, [p_b];
            ld.global.b32 %r2, [%rd2];
            mov.b32 %f1, %r1;
            setp.gt.f32 %p1, %f1, 0f00000000;
            and.b32 %r3, %r2, 0x7fffffff;
            mov.b32 %f2, %r3;
            add.f32 %f3, %f2, 0f3F800000;
            selp.f32 %f4, 0f3F800000, %f3, %p1;
            st.global.f32 [%rd3], %f4;
            ret;
        }
        """
        for label, ptx_src in (("v1_lbl_brace_param", ptx_v1), ("v2_lbl_brace_reg", ptx_v2), ("v3_lbl_close_open_param", ptx_v3)):
            rep = verify_orig_vs_patched_ir(
                parse_ptx(ptx_src).functions[0],
                fn_patched,
                property_name="NO_UNEXPECTED_NAN",
                smt_timeout_ms=3000,
            )
            self.assertNotEqual(rep["verdict"], "PATCH_VERIFIED_FIX", f"{label} must NOT fake fix")
            self.assertEqual(rep["differential_load_match_mode"], "ambiguous_fail_closed_empty", label)
            self.assertEqual(rep["differential_shared_finite_bit_loads"], {}, label)

        # Variant 4: `LOOP: { ld.global.b32 %r1, [%rd1]; ... }` must yield 1 LOAD in block LOOP with no addr_provenance
        ptx_loop_brace = """
        .visible .entry loop_brace_k(.param .u64 p_a, .param .u64 p_out) {
            .reg .u64 %rd<5>;
            .reg .b32 %r<2>;
            .reg .f32 %f<3>;
            ld.param.u64 %rd1, [p_a];
            ld.param.u64 %rd2, [p_out];
            LOOP: { ld.global.b32 %r1, [%rd1]; add.s64 %rd1, %rd1, %rd4; }
            mov.b32 %f1, %r1;
            add.f32 %f2, %f1, 0f3F800000;
            st.global.f32 [%rd2], %f2;
            ret;
        }
        """
        fn_lb = parse_ptx(ptx_loop_brace).functions[0]
        g_lds = [n for n in fn_lb.nodes if n.op == NumOp.LOAD and "ld.global" in (n.raw_inst or "")]
        self.assertEqual(len(g_lds), 1, "LOOP: { ld.global ... } must yield exactly one LOAD node")
        self.assertEqual(g_lds[0].block, "LOOP")
        self.assertNotIn("addr_provenance", g_lds[0].meta_dict())

    def test_pass7_splitter_exact_and_c_prime_1_callprototype_scope_exit(self):
        from fpcert.ptx_frontend import _split_ptx_statements

        def split_strs(line: str) -> list[str]:
            return [s for _ln, s in _split_ptx_statements([(1, line)])]

        # Direct splitter unit assertions (C'-1 & C'-2)
        self.assertEqual(
            split_strs("LBL: } proto: .callprototype ()_ (.param .b64 _a)"),
            ["LBL:", "}", "proto: .callprototype ()_ (.param .b64 _a)"],
        )
        self.assertEqual(
            split_strs("LBL: { proto: .callprototype ()_ (.param .b64 _a)"),
            ["LBL:", "{", "proto: .callprototype ()_ (.param .b64 _a)"],
        )
        self.assertEqual(
            split_strs("proto: .callprototype ()_ (.param .b64 _a)"),
            ["proto: .callprototype ()_ (.param .b64 _a)"],
        )
        self.assertEqual(
            split_strs("{ mov.b64 {%r8, %r9}, %rd1 }"),
            ["{", "mov.b64 {%r8, %r9}, %rd1", "}"],
        )
        self.assertEqual(
            split_strs("st.global.v2.b32 [%rd1], {%r1, %r2}"),
            ["st.global.v2.b32 [%rd1], {%r1, %r2}"],
        )

        # End-to-end C'-1 exploit: `LBL: } proto: .callprototype ...` MUST clear inner shadowed `%rd1`!
        ptx_c1_orig = """
        .visible .entry k_c1(.param .u64 p_a, .param .u64 p_b, .param .u64 p_out) {
            .reg .u64 %rd<4>;
            .reg .b32 %r<4>;
            .reg .f32 %f<5>;
            .reg .pred %p<2>;
            ld.param.u64 %rd3, [p_out];
            ld.param.u64 %rd1, [p_b];
            { .reg .b64 %rd1; ld.param.u64 %rd1, [p_a];
            LBL: } proto: .callprototype ()_ (.param .b64 _a);
            ld.param.u64 %rd2, [p_b];
            ld.global.b32 %r1, [%rd1];
            ld.global.b32 %r2, [%rd2];
            mov.b32 %f1, %r1;
            setp.gt.f32 %p1, %f1, 0f00000000;
            and.b32 %r3, %r2, 0x7fffffff;
            mov.b32 %f2, %r3;
            add.f32 %f3, %f2, 0f3F800000;
            selp.f32 %f4, 0f3F800000, %f3, %p1;
            st.global.f32 [%rd3], %f4;
            ret;
        }
        """
        ptx_c1_patched = """
        .visible .entry k_c1(.param .u64 p_a, .param .u64 p_b, .param .u64 p_out) {
            .reg .u64 %rd<4>;
            .reg .b32 %r<4>;
            .reg .f32 %f<5>;
            .reg .pred %p<2>;
            ld.param.u64 %rd1, [p_a];
            ld.param.u64 %rd2, [p_b];
            ld.param.u64 %rd3, [p_out];
            ld.global.b32 %r1, [%rd2];
            ld.global.b32 %r2, [%rd1];
            mov.b32 %f1, %r1;
            setp.gt.f32 %p1, %f1, 0f00000000;
            mov.b32 %f2, %r2;
            abs.f32 %f2, %f2;
            add.f32 %f3, %f2, 0f3F800000;
            selp.f32 %f4, 0f3F800000, %f3, %p1;
            st.global.f32 [%rd3], %f4;
            ret;
        }
        """
        fn_o = parse_ptx(ptx_c1_orig).functions[0]
        fn_p = parse_ptx(ptx_c1_patched).functions[0]
        outer_ld1 = [n for n in fn_o.nodes if n.op == NumOp.LOAD and "[%rd1]" in (n.raw_inst or "")]
        self.assertEqual(len(outer_ld1), 1)
        self.assertNotIn("addr_provenance", outer_ld1[0].meta_dict(), "Outer ld.global [%rd1] must have NO provenance!")
        rep = verify_orig_vs_patched_ir(fn_o, fn_p, property_name="NO_UNEXPECTED_NAN", smt_timeout_ms=3000)
        self.assertNotEqual(rep["verdict"], "PATCH_VERIFIED_FIX")
        self.assertEqual(rep["differential_load_match_mode"], "ambiguous_fail_closed_empty")
        self.assertEqual(rep["differential_shared_finite_bit_loads"], {})

    def test_pass3_blocker2_ptx_branch_hot_override_and_callee_spills(self):
        # Hot source_hint overrides an innocuous function name when ptxas -v is absent.
        ptx_anon = ".visible .entry kernel_0d1d2d()\n{\n    .reg .f32 %f<16>;\n    ret;\n}\n"
        rp_hot = analyze_register_pressure(
            orig_ptx_text=ptx_anon,
            patched_ptx_text=ptx_anon,
            orig_function="kernel_0d1d2d",
            patched_function="kernel_0d1d2d",
            source_hint="kernels/steel/attn/kernels/steel_attention.h",
        )
        self.assertTrue(rp_hot["is_attention_or_gemm"])
        self.assertTrue(rp_hot["register_pressure_unverified"])
        self.assertIn("REGISTER_PRESSURE_UNVERIFIED", rp_hot["flags"])
        self.assertTrue(rp_hot["requires_mandatory_human_review"])

        # Foreign callee spills inside ptxas -v are surfaced via CALLEE_SPILLS_PRESENT
        ptxas_nested = (
            "ptxas info    : Compiling entry function 'flash_fwd_kernel' for 'sm_90a'\n"
            "ptxas info    : Function properties for __helper_callee\n"
            "    32 bytes stack frame, 32 bytes spill stores, 32 bytes spill loads\n"
            "ptxas info    : Used 64 registers, 0 bytes cmem[0]\n"
        )
        rp_cal = analyze_register_pressure(
            orig_function="flash_fwd_kernel",
            patched_function="flash_fwd_kernel",
            orig_ptxas_v=ptxas_nested,
            patched_ptxas_v=ptxas_nested,
        )
        self.assertIn("CALLEE_SPILLS_PRESENT", rp_cal["flags"])
        self.assertTrue(rp_cal["requires_mandatory_human_review"])

    def test_allow_neginf_raw_bit_load_constrains_to_finite_or_neginf_and_selp_shields_sub(self):
        ptx_orig = """
        .visible .entry masked_step_orig(.param .u64 p_in, .param .u64 p_out) {
            .reg .u64 %rd<3>;
            .reg .b32 %r<2>;
            .reg .f32 %f<10>;
            ld.param.u64 %rd1, [p_in];
            ld.param.u64 %rd2, [p_out];
            ld.global.b32 %r1, [%rd1];
            mov.b32 %f1, %r1;
            max.f32 %f2, %f1, 0fFF800000;
            mov.f32 %f3, 0fFF800000;
            sub.f32 %f4, %f3, %f2;
            mul.f32 %f5, %f4, 0f3FB8AA3B;
            ex2.approx.f32 %f6, %f5;
            st.global.f32 [%rd2], %f6;
            ret;
        }
        """
        ptx_patched = """
        .visible .entry masked_step_patched(.param .u64 p_in, .param .u64 p_out) {
            .reg .u64 %rd<3>;
            .reg .b32 %r<2>;
            .reg .pred %p<2>;
            .reg .f32 %f<10>;
            ld.param.u64 %rd1, [p_in];
            ld.param.u64 %rd2, [p_out];
            ld.global.b32 %r1, [%rd1];
            mov.b32 %f1, %r1;
            max.f32 %f2, %f1, 0fFF800000;
            setp.ne.f32 %p1, %f2, 0fFF800000;
            mov.f32 %f3, 0fFF800000;
            sub.f32 %f4, %f3, %f2;
            mul.f32 %f5, %f4, 0f3FB8AA3B;
            ex2.approx.f32 %f6, %f5;
            selp.f32 %f7, %f6, 0f00000000, %p1;
            st.global.f32 [%rd2], %f7;
            ret;
        }
        """
        # Negative soundness control: speculative sub.f32 escapes to an unguarded store too!
        ptx_leaky = """
        .visible .entry masked_step_leaky(.param .u64 p_in, .param .u64 p_out, .param .u64 p_leak) {
            .reg .u64 %rd<4>;
            .reg .b32 %r<2>;
            .reg .pred %p<2>;
            .reg .f32 %f<10>;
            ld.param.u64 %rd1, [p_in];
            ld.param.u64 %rd2, [p_out];
            ld.param.u64 %rd3, [p_leak];
            ld.global.b32 %r1, [%rd1];
            mov.b32 %f1, %r1;
            max.f32 %f2, %f1, 0fFF800000;
            setp.ne.f32 %p1, %f2, 0fFF800000;
            mov.f32 %f3, 0fFF800000;
            sub.f32 %f4, %f3, %f2;
            mul.f32 %f5, %f4, 0f3FB8AA3B;
            ex2.approx.f32 %f6, %f5;
            selp.f32 %f7, %f6, 0f00000000, %p1;
            st.global.f32 [%rd2], %f7;
            st.global.f32 [%rd3], %f4;
            ret;
        }
        """

        fn_o = parse_ptx(ptx_orig).functions[0]
        fn_p = parse_ptx(ptx_patched).functions[0]

        # 1. Stage A: original flags MASKED_REDUCTION_NAN; patched clears it via selp;
        # direct (%f4) and indirect (%f5 mul, %f6 ex2) leaks before selp must keep the alert,
        # while storing the post-selp value (%f7) stays SAFE_STAGE_A!
        self.assertIn("MASKED_REDUCTION_NAN", {h.hazard_kind for h in run_stage_a(fn_o).hazards})
        self.assertEqual(run_stage_a(fn_p).hazards, ())
        self.assertEqual(run_stage_a(fn_p).status, "SAFE_STAGE_A")
        for leaked_reg in ("%f4", "%f5", "%f6"):
            fn_leak = parse_ptx(ptx_leaky.replace("[%rd3], %f4;", f"[%rd3], {leaked_reg};")).functions[0]
            self.assertIn(
                "MASKED_REDUCTION_NAN",
                {h.hazard_kind for h in run_stage_a(fn_leak).hazards},
                f"Stage A must keep MASKED_REDUCTION_NAN when {leaked_reg} escapes before selp",
            )
            self.assertIn(
                "MASKED_REDUCTION_NAN",
                {h.hazard_kind for h in run_stage_a(fn_leak, assume_finite_inputs=False).hazards},
                f"Stage A (nonfinite) must keep MASKED_REDUCTION_NAN when {leaked_reg} escapes before selp",
            )
        fn_post_selp = parse_ptx(ptx_leaky.replace("[%rd3], %f4;", "[%rd3], %f7;")).functions[0]
        self.assertEqual(run_stage_a(fn_post_selp).hazards, ())
        self.assertEqual(run_stage_a(fn_post_selp).status, "SAFE_STAGE_A")

        # 2. Stage B SMT with allow_neginf on raw-bit ld.global.b32:
        # Must constrain to (finite OR 0xff800000), NEVER relaxing to +inf or NaN!
        ld_o = next(n.id for n in fn_o.nodes if "ld.global.b32" in n.raw_inst)
        ld_p = next(n.id for n in fn_p.nodes if "ld.global.b32" in n.raw_inst)

        # Pure finite inputs: original is UNSAT (no -inf possible)
        self.assertEqual(verify_property_smt(fn_o, "NO_UNEXPECTED_NAN", timeout_ms=5000).status, "UNSAT")

        r_o = verify_property_smt(fn_o, "NO_UNEXPECTED_NAN", allow_neginf_inputs=[ld_o], timeout_ms=5000)
        self.assertEqual(r_o.status, "SAT")
        self.assertEqual(r_o.severity, "P0_ALLOWED_NEGINF_MASK")
        self.assertEqual(r_o.witness_hex.get(ld_o), "0xff800000")

        r_p = verify_property_smt(fn_p, "NO_UNEXPECTED_NAN", allow_neginf_inputs=[ld_p], timeout_ms=5000)
        self.assertEqual(r_p.status, "UNSAT")

        # Negative control: explicit allow_raw_bit_nan=True without allow_neginf catches raw NaN bits on orig as P2
        r_raw = verify_property_smt(
            fn_o, "NO_UNEXPECTED_NAN", allow_raw_bit_nan=True, timeout_ms=5000
        )
        self.assertEqual(r_raw.status, "SAT")
        self.assertEqual(r_raw.severity, "P2_CALLER_CONTRACT_VIOLATION")

        # Full differential verify_orig_vs_patched_ir proves PATCH_VERIFIED_FIX!
        rep = verify_orig_vs_patched_ir(
            fn_o, fn_p, property_name="NO_UNEXPECTED_NAN", allow_neginf_inputs=[ld_o], smt_timeout_ms=5000
        )
        self.assertEqual(rep["verdict"], "PATCH_VERIFIED_FIX")


if __name__ == "__main__":
    unittest.main()
