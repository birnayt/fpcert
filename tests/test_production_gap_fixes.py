"""Regression tests for fpcert production IR gap fixes (GAP-02 through GAP-08)."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fpcert.abstract_interp import run_stage_a  # noqa: E402
from fpcert.certificate_bundle import parse_ir_file, verify_orig_vs_patched_ir  # noqa: E402
from fpcert.lean_cert_emitter import certify_numir_function, find_nanoda_bin  # noqa: E402
from fpcert.numir import NumFlags, NumFunction, NumNode, NumOp, NumType  # noqa: E402
from fpcert.ptx_frontend import parse_ptx  # noqa: E402
from fpcert.smt_encoder import (  # noqa: E402
    _safe_int,
    eval_concrete_ieee,
    slice_function_to_roots,
    verify_property_smt,
)
from fpcert.triton_frontend import parse_triton_mlir  # noqa: E402

EXAMPLES_DIR = ROOT / "examples"


class TestV310ProductionGapFixes(unittest.TestCase):
    """Verify every surgical fix from the 270-kernel production IR hunt (v3.1)."""

    def test_gap02_sound_backward_cone_slicing_prunes_unrelated_nodes(self):
        # Build a 120-node function where 110 nodes are unrelated integer pointer math
        # and only 5 nodes feed the guarded reciprocal output.
        nodes = [
            NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F32),
            NumNode(id="c_eps", op=NumOp.CONST, dtype=NumType.F32, const_val=1e-6),
            NumNode(id="x_abs", op=NumOp.ABS, dtype=NumType.F32, args=("x",)),
            NumNode(id="den", op=NumOp.MAX, dtype=NumType.F32, args=("x_abs", "c_eps")),
            NumNode(id="inv", op=NumOp.RCP, dtype=NumType.F32, args=("den",)),
            NumNode(id="st", op=NumOp.STORE, dtype=NumType.F32, args=("inv",)),
            NumNode(id="ptr0", op=NumOp.INPUT, dtype=NumType.I64),
            NumNode(id="stride", op=NumOp.CONST, dtype=NumType.I64, const_int=128),
        ]
        prev = "ptr0"
        for i in range(110):
            nid = f"addr_{i}"
            nodes.append(NumNode(id=nid, op=NumOp.IADD, dtype=NumType.I64, args=(prev, "stride")))
            prev = nid
        fn = NumFunction(
            name="large_with_dead_ptr_math",
            backend="ptx",
            target_arch="sm_90a",
            nodes=tuple(nodes),
            inputs=("x", "ptr0"),
            outputs=("st",),
        )
        sliced = slice_function_to_roots(fn, ["inv"])
        self.assertLessEqual(len(sliced.nodes), 6)
        res = verify_property_smt(fn, "NO_ZERO_DIV_OR_RCP_INF", timeout_ms=5000)
        self.assertEqual(res.status, "UNSAT")

    def test_gap03_safe_int_and_no_overflow_crash(self):
        # _safe_int must never raise OverflowError on +/-inf or NaN
        self.assertIsInstance(_safe_int(float("inf"), 32), int)
        self.assertIsInstance(_safe_int(float("-inf"), 32), int)
        self.assertIsInstance(_safe_int(float("nan"), 32), int)
        self.assertEqual(_safe_int(42.0, 32), 42)

    def test_gap04_sigmoid_not_flagged_and_fma_tanh_cancellation_caught(self):
        # 1) Sigmoid `x / (1.0 + exp(-x))` has NO cancellation (not fed into log)
        ttir_sigmoid = """
        module {
          tt.func public @silu_clean(%x_ptr: !tt.ptr<f32>, %out_ptr: !tt.ptr<f32>) {
            %x = tt.load %x_ptr : !tt.ptr<f32>
            %c0 = arith.constant 0.000000e+00 : f32
            %c1 = arith.constant 1.000000e+00 : f32
            %nx = arith.subf %c0, %x : f32
            %e = math.exp %nx : f32
            %den = arith.addf %c1, %e : f32
            %y = arith.divf %x, %den : f32
            tt.store %out_ptr, %y : !tt.ptr<f32>
            tt.return
          }
        }
        """
        fn_sig = parse_triton_mlir(ttir_sigmoid).functions[0]
        sa = run_stage_a(fn_sig)
        self.assertEqual([h for h in sa.hazards if h.hazard_kind == "CATASTROPHIC_CANCELLATION"], [])
        self.assertEqual(verify_property_smt(fn_sig, "NO_CATASTROPHIC_CANCELLATION", timeout_ms=5000).status, "UNSAT")

        # 2) Pattern C: factored `fma(h, tanh.approx(h), h)` = `h * (1 + tanh(h))` collapses in negative tail
        ptx_orig = """
        .version 8.7
        .target sm_90a
        .address_size 64
        .visible .entry factored_tanh_silu_orig(.param .u64 p0, .param .u64 p1) {
            .reg .f32 %f<6>;
            .reg .b64 %rd<3>;
            ld.param.u64 %rd1, [p0];
            ld.param.u64 %rd2, [p1];
            ld.global.f32 %f1, [%rd1];
            mul.f32 %f2, %f1, 0f3f000000;
            tanh.approx.f32 %f3, %f2;
            fma.rn.f32 %f4, %f2, %f3, %f2;
            st.global.f32 [%rd2], %f4;
            ret;
        }
        """
        fo = parse_ptx(ptx_orig).functions[0]
        sa_o = run_stage_a(fo)
        self.assertTrue(any(h.hazard_kind == "CATASTROPHIC_CANCELLATION" for h in sa_o.hazards))
        ro = verify_property_smt(fo, "NO_CATASTROPHIC_CANCELLATION", timeout_ms=10000)
        self.assertEqual(ro.status, "SAT")
        self.assertEqual(ro.severity, "P0_FINITE_NORMAL_INPUT")

    def test_gap05_triton_negative_scalar_constants_and_bounded_make_range(self):
        ttir_range_and_neg = """
        module {
          tt.func public @pack_mxfp4(%in_ptr: !tt.ptr<i32>, %out_ptr: !tt.ptr<i32>) {
            %c_neg = arith.constant -4.480000e+02 : f32
            %c4 = arith.constant 4 : i32
            %v = tt.load %in_ptr : !tt.ptr<i32>
            %r = tt.make_range {end = 2 : i32, start = 0 : i32} : tensor<2xi32>
            %sh = arith.muli %r, %c4 : tensor<2xi32>
            %packed = arith.shli %v, %sh : tensor<2xi32>
            tt.store %out_ptr, %packed : !tt.ptr<i32>
            tt.return
          }
        }
        """
        fn = parse_triton_mlir(ttir_range_and_neg).functions[0]
        # Negative scalar float constant must keep its minus sign (-448.0, not +448.0)
        consts = [n for n in fn.nodes if n.op == NumOp.CONST and n.dtype == NumType.F32]
        self.assertEqual(len(consts), 1)
        self.assertAlmostEqual(consts[0].const_val, -448.0, places=3)

        # Bounded make_range {start=0, end=2} * 4 -> shift in {0, 4} < 32 => NO_SHIFT_UB is UNSAT!
        res = verify_property_smt(fn, "NO_SHIFT_UB", timeout_ms=5000)
        self.assertEqual(res.status, "UNSAT")

    def test_gap06_ptx_copysign_eliminates_phantom_free_input(self):
        ptx_copysign = """
        .version 8.7
        .target sm_90a
        .address_size 64
        .visible .entry test_copysign(.param .u64 p0, .param .u64 p1) {
            .reg .f32 %f<5>;
            .reg .b64 %rd<3>;
            ld.param.u64 %rd1, [p0];
            ld.param.u64 %rd2, [p1];
            ld.global.f32 %f1, [%rd1];
            abs.f32 %f2, %f1;
            copysign.f32 %f3, %f1, %f2;
            st.global.f32 [%rd2], %f3;
            ret;
        }
        """
        fn = parse_ptx(ptx_copysign).functions[0]
        self.assertEqual([n for n in fn.nodes if n.op == NumOp.INPUT], [])
        env_neg, _ = eval_concrete_ieee(fn, {"ld_3": -3.5})
        env_pos, _ = eval_concrete_ieee(fn, {"ld_3": 3.5})
        self.assertAlmostEqual(env_neg[fn.outputs[0]], -3.5, places=6)
        self.assertAlmostEqual(env_pos[fn.outputs[0]], 3.5, places=6)

    def test_vllm_quickstart_bounds_cover_both_inputs_on_both_sides(self):
        # The TTIR loader numbers nodes in source order. Moving patch-only
        # constants before the loads used to silently drop both patched bounds.
        folder = EXAMPLES_DIR / "vllm_silu_mul_quant"
        orig, patched = [parse_ir_file(str(folder / name)).functions[0]
                         for name in ("orig.ttir", "patched.ttir")]
        bounds = {"load_8": (1.0, 500.0), "load_9": (1.0, 500.0)}
        for fn in (orig, patched):
            self.assertEqual([n.id for n in fn.nodes if n.op == NumOp.LOAD], list(bounds))
        # Exercise the actual CLI, including bound parsing, in a fresh Z3 process.
        def compare(upper):
            proc = subprocess.run(
                [sys.executable, "-m", "fpcert.cli", "verify-ir", "--json",
                 "--orig", str(folder / "orig.ttir"), "--patched", str(folder / "patched.ttir"),
                 "--property", "NO_SILENT_SATURATION_CORRUPTION",
                 "--bound", f"load_8=1.0,{upper}", "--bound", f"load_9=1.0,{upper}"],
                capture_output=True, text=True, timeout=90,
            )
            self.assertIn(proc.returncode, (0, 2), proc.stderr)
            return json.loads(proc.stdout)

        result = compare(500.0)
        self.assertEqual(result["verdict"], "PATCH_VERIFIED_FIX")
        witness = result["fixed_properties"][0]["orig_witness"]
        for name, (lo, hi) in bounds.items():
            self.assertTrue(lo <= witness[name] <= hi)
        # When both inputs are small the original multiplication cannot overflow.
        self.assertEqual(compare(2.0)["verdict"], "NO_BUG_IN_ORIG")

    def test_fp4_reduced_model_distinguishes_zero_scale_from_zero_maximum(self):
        path = EXAMPLES_DIR / "trtllm_fp4_converter" / "patched.ptx"
        model = path.read_text()
        guard = "setp.ne.f32 %p1, %f9,"
        self.assertIn(guard, model)
        by_max = model.replace(guard, "setp.ne.f32 %p1, %f5,")
        # A nonzero neighbor makes the maximum positive, but the scale
        # rounds to zero in E4M3. Observe the conversion, before packing.
        for text, expected in ((model, 0.0), (by_max, 6.0)):
            fn = parse_ptx(text).functions[0]
            vals, _ = eval_concrete_ieee(fn, {"ld_1": 0.0, "ld_2": 1.0},
                                         cross_lane_vals={"shfl_1": 2.0**-10})
            self.assertGreater(vals["max_1"], 0.0)
            self.assertEqual(vals["cvt_1"], 0.0)
            self.assertEqual(vals["cvt_3"], expected)

    def test_saturation_probe_is_only_a_hint(self):
        # The maximum finite FP16 input misses this bug. The unrestricted
        # query must still find x=0, where maxnum silently consumes 0/0.
        fn = NumFunction(
            name="zero_only", backend="triton", target_arch="sm_90",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=NumType.F16),
                NumNode(id="one", op=NumOp.CONST, dtype=NumType.F16, const_val=1.0),
                NumNode(id="q", op=NumOp.DIV, dtype=NumType.F16, args=("x", "x")),
                NumNode(id="out", op=NumOp.MAX, dtype=NumType.F16, args=("q", "one")),
            ),
            inputs=("x",), outputs=("out",),
        )
        prop = "NO_SILENT_SATURATION_CORRUPTION"
        hit = verify_property_smt(fn, prop)
        self.assertEqual(hit.status, "SAT")
        self.assertEqual(hit.witness_inputs["x"], 0.0)
        safe = verify_property_smt(fn, prop, input_bounds={"x": (1.0, 2.0)})
        self.assertEqual(safe.status, "UNSAT")

    def test_gap07_maxnum_nan_swallow(self):
        orig_p = EXAMPLES_DIR / "vllm_silu_mul_quant" / "orig.ttir"
        pat_p = EXAMPLES_DIR / "vllm_silu_mul_quant" / "patched.ttir"
        self.assertTrue(orig_p.exists() and pat_p.exists(), "Expected vllm_silu_mul_quant example fixtures")

        # GAP-07: maxnum(div_rn(+inf, +inf), -448.0) silently swallows NaN -> SAT on orig, UNSAT on patched!
        fo = parse_ir_file(str(orig_p)).functions[0]
        fp = parse_ir_file(str(pat_p)).functions[0]
        ro = verify_property_smt(fo, "NO_SILENT_SATURATION_CORRUPTION", timeout_ms=10000)
        rp = verify_property_smt(fp, "NO_SILENT_SATURATION_CORRUPTION", timeout_ms=10000)
        self.assertEqual(ro.status, "SAT")
        self.assertEqual(rp.status, "UNSAT")
        self.assertEqual(ro.observed_output, "-448.0")
        self.assertEqual(ro.witness_hex, {"load_8": "0x7bff", "load_9": "0x7bff"})

    def test_gap08_scaled_floor_lean_cert(self):
        if find_nanoda_bin() is None and os.environ.get("FPCERT_REQUIRE_LEAN") != "1":
            self.skipTest("nanoda_bin not available")
        scaled_floor_ttir = """
        module {
          tt.func public @silu_mul_quant_scaled_floor(%x_ptr: !tt.ptr<f32>, %out_ptr: !tt.ptr<f32>) {
            %c0 = arith.constant 0 : i32
            %eps = arith.constant 1.000000e-10 : f32
            %inv448 = arith.constant 2.23214284e-03 : f32
            %px = tt.addptr %x_ptr, %c0 : !tt.ptr<f32>, i32
            %po = tt.addptr %out_ptr, %c0 : !tt.ptr<f32>, i32
            %val = tt.load %px : !tt.ptr<f32>
            %aval = math.absf %val : f32
            %smax = arith.maxnumf %aval, %eps : f32
            %scale = arith.mulf %smax, %inv448 : f32
            %q = arith.divf %val, %scale : f32
            tt.store %po, %q : !tt.ptr<f32>
            tt.return
          }
        }
        """
        fp_scaled = parse_triton_mlir(scaled_floor_ttir).functions[0]
        with tempfile.TemporaryDirectory(prefix="fpcert_gap08_") as td:
            smt_r, cert = certify_numir_function(
                fp_scaled,
                "NO_ZERO_DIV_OR_RCP_INF",
                save_lean_path=os.path.join(td, "scaled_floor_cert.lean"),
                lean_timeout_s=90,
            )
            self.assertEqual(smt_r.status, "UNSAT")
            self.assertIsNotNone(cert)
            self.assertTrue(cert.verified, f"Expected NANODA_VERIFIED, got {cert.status}: {cert.error}")
            self.assertEqual(cert.status, "NANODA_VERIFIED")
            self.assertGreater(cert.nanoda_checked_declarations, 0)
            for thm, axioms in cert.axioms_by_theorem.items():
                self.assertTrue(set(axioms).issubset({"propext", "Classical.choice", "Quot.sound"}), (thm, axioms))
            self.assertEqual(cert.extracted_params.get("floor_mode"), "SCALED_MAX_FLOOR")

    def test_soundness_b1_copysign_preserves_negative_zero_sign_bit(self):
        ptx = """
        .version 8.7
        .target sm_90a
        .address_size 64
        .visible .entry k_cs_neg0(.param .u64 p0, .param .u64 p1) {
            .reg .f32 %f<6>;
            .reg .b64 %rd<3>;
            ld.param.u64 %rd1, [p0];
            ld.param.u64 %rd2, [p1];
            ld.global.f32 %f1, [%rd1];
            mul.f32 %f2, %f1, 0f00000000;
            copysign.f32 %f3, %f2, 0f3f800000;
            sqrt.rn.f32 %f4, %f3;
            st.global.f32 [%rd2], %f4;
            ret;
        }
        """
        fn = parse_ptx(ptx).functions[0]
        res = verify_property_smt(fn, "NO_UNEXPECTED_NAN", timeout_ms=10000)
        self.assertEqual(res.status, "SAT")
        env, _ = eval_concrete_ieee(fn, {"ld_3": -1.0})
        self.assertTrue(math.isnan(env[fn.outputs[0]]))

    def test_soundness_b2_and_b3_per_target_split_sat_and_guarded_chain(self):
        F = NumType.F32
        # B2: >90 nodes with 2 targets where one is SAT -> must return SAT without FrozenInstanceError!
        nodes = [
            NumNode(id="x", op=NumOp.INPUT, dtype=F),
            NumNode(id="y", op=NumOp.INPUT, dtype=F),
            NumNode(id="c1", op=NumOp.CONST, dtype=F, const_val=1.0),
            NumNode(id="d_bad", op=NumOp.DIV, dtype=F, args=("c1", "x")),
        ]
        prev = "y"
        for k in range(95):
            nid = f"pad_{k}"
            nodes.append(NumNode(id=nid, op=NumOp.ADD, dtype=F, args=(prev, "c1")))
            prev = nid
        nodes.append(NumNode(id="d_ok", op=NumOp.DIV, dtype=F, args=(prev, "c1")))
        fn_sat = NumFunction(
            name="b2_split_sat", backend="ptx", target_arch="sm_90a",
            nodes=tuple(nodes), inputs=("x", "y"), outputs=("d_bad", "d_ok"),
        )
        r_sat = verify_property_smt(fn_sat, "NO_ZERO_DIV_OR_RCP_INF", timeout_ms=10000)
        self.assertEqual(r_sat.status, "SAT")
        self.assertIn("cone_sliced_from_nodes", r_sat.details)

        # B3: d1 = x/2; cmp = (d1 != 0); d2 = rcp(d1); s2 = select(cmp, d2, 0); + >90-node safe d3
        # Full solve is UNSAT; per-target split must also return UNSAT (no spurious SAT on d1 cone!).
        nodes_g = [
            NumNode(id="x", op=NumOp.INPUT, dtype=F),
            NumNode(id="y", op=NumOp.INPUT, dtype=F),
            NumNode(id="c2", op=NumOp.CONST, dtype=F, const_val=2.0),
            NumNode(id="c0", op=NumOp.CONST, dtype=F, const_val=0.0),
            NumNode(id="d1", op=NumOp.DIV, dtype=F, args=("x", "c2")),
            NumNode(id="cmp", op=NumOp.CMP_NE, dtype=NumType.I1, args=("d1", "c0")),
            NumNode(id="d2", op=NumOp.RCP, dtype=F, args=("d1",)),
            NumNode(id="s2", op=NumOp.SELECT, dtype=F, args=("cmp", "d2", "c0")),
        ]
        prev_y = "y"
        for k in range(95):
            nid = f"py_{k}"
            nodes_g.append(NumNode(id=nid, op=NumOp.ADD, dtype=F, args=(prev_y, "c2")))
            prev_y = nid
        nodes_g.append(NumNode(id="d3", op=NumOp.DIV, dtype=F, args=(prev_y, "c2")))
        fn_g = NumFunction(
            name="b3_guarded_chain", backend="ptx", target_arch="sm_90a",
            nodes=tuple(nodes_g), inputs=("x", "y"), outputs=("s2", "d3"),
        )
        r_split = verify_property_smt(fn_g, "NO_ZERO_DIV_OR_RCP_INF", timeout_ms=10000, _allow_per_target_split=True)
        r_nosplit = verify_property_smt(fn_g, "NO_ZERO_DIV_OR_RCP_INF", timeout_ms=10000, _allow_per_target_split=False)
        self.assertEqual(r_nosplit.status, "UNSAT")
        self.assertEqual(r_split.status, "UNSAT")

    def test_soundness_p1_cvt_f2i_f2u_rounding_and_saturation(self):
        # P1a: cvt.rzi.s32.f32 truncates [0.6, 0.9] -> 0 (div by 0!), NOT RNE -> 1
        ptx_rzi = """
        .version 8.7
        .target sm_90a
        .address_size 64
        .visible .entry k_rzi(.param .u64 p0, .param .u64 p1) {
            .reg .f32 %f<5>;
            .reg .s32 %r<5>;
            .reg .b64 %rd<3>;
            ld.param.u64 %rd1, [p0];
            ld.param.u64 %rd2, [p1];
            ld.global.f32 %f1, [%rd1];
            max.f32 %f2, %f1, 0f3f19999a;
            min.f32 %f3, %f2, 0f3f666666;
            cvt.rzi.s32.f32 %r1, %f3;
            div.s32 %r2, 100, %r1;
            st.global.s32 [%rd2], %r2;
            ret;
        }
        """
        fn1 = parse_ptx(ptx_rzi).functions[0]
        r1 = verify_property_smt(fn1, "NO_ZERO_DIV_OR_RCP_INF", timeout_ms=10000)
        self.assertEqual(r1.status, "SAT")

        # P1b: cvt.rzi.u32.f32 saturates negative [-10, -1] -> 0 (div by 0!)
        ptx_u32 = """
        .version 8.7
        .target sm_90a
        .address_size 64
        .visible .entry k_u32(.param .u64 p0, .param .u64 p1) {
            .reg .f32 %f<5>;
            .reg .u32 %r<5>;
            .reg .b64 %rd<3>;
            ld.param.u64 %rd1, [p0];
            ld.param.u64 %rd2, [p1];
            ld.global.f32 %f1, [%rd1];
            max.f32 %f2, %f1, 0fc1200000;
            min.f32 %f3, %f2, 0fbf800000;
            cvt.rzi.u32.f32 %r1, %f3;
            div.u32 %r2, 100, %r1;
            st.global.u32 [%rd2], %r2;
            ret;
        }
        """
        fn2 = parse_ptx(ptx_u32).functions[0]
        r2 = verify_property_smt(fn2, "NO_ZERO_DIV_OR_RCP_INF", timeout_ms=10000)
        self.assertEqual(r2.status, "SAT")

    def test_soundness_p2_triton_hex_constants_by_dtype_and_non_splat_fail_closed(self):
        ttir = """
        module {
          tt.func public @k_consts(%p: !tt.ptr<f32>) {
            %c_bf16 = arith.constant dense<0xFF80> : tensor<4xbf16>
            %c_f16 = arith.constant dense<0xFC00> : tensor<4xf16>
            %c_f32_ninf = arith.constant 0xFF800000 : f32
            %c_f32_nan = arith.constant 0x7FC00000 : f32
            %c_arr = arith.constant dense<[1.0, -2.0]> : tensor<2xf32>
            tt.return
          }
        }
        """
        fn = parse_triton_mlir(ttir).functions[0]
        by_raw = {n.raw_inst: n for n in fn.nodes}
        n_bf16 = next(n for raw, n in by_raw.items() if "0xFF80>" in raw)
        n_f16 = next(n for raw, n in by_raw.items() if "0xFC00>" in raw)
        n_ninf = next(n for raw, n in by_raw.items() if "0xFF800000" in raw)
        n_nan = next(n for raw, n in by_raw.items() if "0x7FC00000" in raw)
        n_arr = next(n for raw, n in by_raw.items() if "[1.0, -2.0]" in raw)
        self.assertTrue(math.isinf(n_bf16.const_val) and n_bf16.const_val < 0)
        self.assertTrue(math.isinf(n_f16.const_val) and n_f16.const_val < 0)
        self.assertTrue(math.isinf(n_ninf.const_val) and n_ninf.const_val < 0)
        self.assertTrue(math.isnan(n_nan.const_val))
        self.assertEqual(n_arr.op, NumOp.UNKNOWN)

    def test_soundness_n1_n2_n4_safe_int_wrap_neg_fma_and_ftz_floor_rejection(self):
        from fpcert.lean_cert_emitter import _detect_guarded_rcp_or_div
        # N1: _safe_int wraps non-finite floats to target bitwidth
        self.assertEqual(_safe_int(math.inf, 16), 0)
        self.assertEqual(_safe_int(math.nan, 8), 0)

        # N2: Stage A and Stage B both catch fma(h, neg(tanh(u)), h) and fma(neg(h), tanh(u), h)
        F = NumType.F32
        for neg_h in (False, True):
            nodes = [
                NumNode(id="h", op=NumOp.INPUT, dtype=F),
                NumNode(id="u", op=NumOp.INPUT, dtype=F),
                NumNode(id="t", op=NumOp.TANH, dtype=F, args=("u",)),
            ]
            if neg_h:
                nodes += [
                    NumNode(id="nh", op=NumOp.NEG, dtype=F, args=("h",)),
                    NumNode(id="o", op=NumOp.FMA, dtype=F, args=("nh", "t", "h")),
                ]
            else:
                nodes += [
                    NumNode(id="nt", op=NumOp.NEG, dtype=F, args=("t",)),
                    NumNode(id="o", op=NumOp.FMA, dtype=F, args=("h", "nt", "h")),
                ]
            fn = NumFunction(name="n2_fma", backend="ptx", target_arch="sm_90a", nodes=tuple(nodes), inputs=("h", "u"), outputs=("o",))
            sa = run_stage_a(fn)
            self.assertTrue(any(h.hazard_kind == "CATASTROPHIC_CANCELLATION" for h in sa.hazards))
            res = verify_property_smt(fn, "NO_CATASTROPHIC_CANCELLATION", timeout_ms=10000)
            self.assertEqual(res.status, "SAT")

        # N4a: FTZ subnormal product `max(|x|, 1e-30) * 1e-10 = 1e-40 < FLT_MIN` must NOT extract a Lean floor!
        ftz = NumFlags(ftz=True)
        fn_sub = NumFunction(
            name="n4_ftz_sub", backend="ptx", target_arch="sm_90a",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=F),
                NumNode(id="ax", op=NumOp.ABS, dtype=F, args=("x",)),
                NumNode(id="eps", op=NumOp.CONST, dtype=F, const_val=1e-30),
                NumNode(id="m", op=NumOp.MAX, dtype=F, args=("ax", "eps")),
                NumNode(id="c", op=NumOp.CONST, dtype=F, const_val=1e-10),
                NumNode(id="den", op=NumOp.MUL, dtype=F, args=("m", "c"), flags=ftz),
                NumNode(id="r", op=NumOp.RCP, dtype=F, args=("den",), flags=ftz),
            ),
            inputs=("x",), outputs=("r",),
        )
        self.assertIsNone(_detect_guarded_rcp_or_div(fn_sub))

        # N4b: `maximumf` (`propagate_nan=True`) must NOT extract MAX_FLOOR!
        fn_pnan = NumFunction(
            name="n4_pnan_max", backend="triton", target_arch="sm_90",
            nodes=(
                NumNode(id="x", op=NumOp.INPUT, dtype=F),
                NumNode(id="eps", op=NumOp.CONST, dtype=F, const_val=1e-6),
                NumNode(id="m", op=NumOp.MAX, dtype=F, args=("x", "eps"), flags=NumFlags(propagate_nan=True)),
                NumNode(id="r", op=NumOp.RCP, dtype=F, args=("m",)),
            ),
            inputs=("x",), outputs=("r",),
        )
        self.assertIsNone(_detect_guarded_rcp_or_div(fn_pnan))

    def test_soundness_x1_x2_x3_and_not_fp_regressions(self):
        from fpcert.llvm_frontend import parse_llvm_ir

        # X1: exact div/sqrt fallback inside per-target split must forward _explicit_out_ids,
        # _target_node_ids, _pre_slice_unknown_ids, and _allow_per_target_split=False.
        F = NumType.F32
        nodes = [
            NumNode(id="x", op=NumOp.INPUT, dtype=F),
            NumNode(id="z", op=NumOp.INPUT, dtype=F),
            NumNode(id="one", op=NumOp.CONST, dtype=F, const_val=1.0),
            NumNode(id="k", op=NumOp.CONST, dtype=F, const_val=1.5),
            NumNode(id="ax", op=NumOp.ABS, dtype=F, args=("x",)),
            NumNode(id="xa", op=NumOp.ADD, dtype=F, args=("ax", "one")),
            NumNode(id="q", op=NumOp.DIV, dtype=F, args=("x", "xa")),
            NumNode(id="w", op=NumOp.SUB, dtype=F, args=("q", "k")),
            NumNode(id="d1", op=NumOp.DIV, dtype=F, args=("z", "w")),
            NumNode(id="c0", op=NumOp.CONST, dtype=F, const_val=0.0),
            NumNode(id="cmp", op=NumOp.CMP_NE, dtype=NumType.I1, args=("d1", "c0")),
            NumNode(id="d2", op=NumOp.RCP, dtype=F, args=("d1",)),
            NumNode(id="s2", op=NumOp.SELECT, dtype=F, args=("cmp", "d2", "c0")),
            NumNode(id="y", op=NumOp.INPUT, dtype=F),
        ]
        prev = "y"
        for i in range(95):
            nodes.append(NumNode(id=f"a{i}", op=NumOp.ADD, dtype=F, args=(prev, "y")))
            prev = f"a{i}"
        nodes += [
            NumNode(id="c4", op=NumOp.CONST, dtype=F, const_val=4.0),
            NumNode(id="d3", op=NumOp.DIV, dtype=F, args=(prev, "c4")),
        ]
        fn_x1 = NumFunction(
            name="x1_exact_fallback", backend="ptx", target_arch="sm_90a",
            nodes=tuple(nodes), inputs=("x", "z", "y"), outputs=("s2", "d3"),
        )
        res_x1 = verify_property_smt(fn_x1, "NO_ZERO_DIV_OR_RCP_INF", timeout_ms=4000)
        # Must NOT emit a spurious SAT on d2 due to dropped _explicit_out_ids in fallback
        self.assertNotEqual(res_x1.status, "SAT")

        # X2a: PTX cvt.u64.s32 must SIGN-extend (-1 -> 0xFFFF..FF -> +1 == 0 -> div by 0)
        hdr = """
        .version 8.7
        .target sm_90a
        .address_size 64
        .visible .entry t(.param .u64 p0, .param .u64 p1) {
          .reg .f32 %f<9>;
          .reg .b32 %r<9>;
          .reg .b64 %rd<9>;
          ld.param.u64 %rd1, [p0];
          ld.param.u64 %rd2, [p1];
        """
        fn_sext = parse_ptx(hdr + """
          ld.global.s32 %r1, [%rd1];
          cvt.u64.s32 %rd3, %r1;
          add.u64 %rd4, %rd3, 1;
          div.u64 %rd5, 100, %rd4;
          st.global.u64 [%rd2], %rd5;
          ret;
        }
        """).functions[0]
        self.assertEqual(verify_property_smt(fn_sext, "NO_ZERO_DIV_OR_RCP_INF", timeout_ms=10000).status, "SAT")

        # X2b: PTX cvt.s64.u32 must ZERO-extend (0xFFFFFFFF -> 4294967295 -> -4294967295 == 0)
        fn_zext = parse_ptx(hdr + """
          ld.global.u32 %r1, [%rd1];
          cvt.s64.u32 %rd3, %r1;
          sub.s64 %rd4, %rd3, 4294967295;
          div.s64 %rd5, 100, %rd4;
          st.global.s64 [%rd2], %rd5;
          ret;
        }
        """).functions[0]
        self.assertEqual(verify_property_smt(fn_zext, "NO_ZERO_DIV_OR_RCP_INF", timeout_ms=10000).status, "SAT")

        # X2c (R7d): LLVM fptosi truncates toward zero (x in [0.6, 0.9] -> 0 -> sdiv by 0)
        ll_fptosi = """
        define void @k(float* %p, i32* %q) {
        entry:
          %x = load float, float* %p
          %a = call float @llvm.fabs.f32(float %x)
          %b = call float @llvm.minnum.f32(float %a, float 0x3FECCCCCC0000000)
          %c = call float @llvm.maxnum.f32(float %b, float 0x3FE3333340000000)
          %i = fptosi float %c to i32
          %d = sdiv i32 100, %i
          store i32 %d, i32* %q
          ret void
        }
        """
        fn_ll = parse_llvm_ir(ll_fptosi).functions[0]
        self.assertEqual(verify_property_smt(fn_ll, "NO_ZERO_DIV_OR_RCP_INF", timeout_ms=10000).status, "SAT")

        # X3a: PTX mov.b32 float<->int sign-bit idiom -> sqrt(-1.0) = NaN
        fn_b32_fp = parse_ptx(hdr + """
          ld.global.f32 %f1, [%rd1];
          mov.b32 %r1, %f1;
          and.b32 %r2, %r1, -2147483648;
          or.b32 %r3, %r2, 1065353216;
          mov.b32 %f2, %r3;
          sqrt.rn.f32 %f3, %f2;
          st.global.f32 [%rd2], %f3;
          ret;
        }
        """).functions[0]
        self.assertEqual(verify_property_smt(fn_b32_fp, "NO_UNEXPECTED_NAN", timeout_ms=10000).status, "SAT")
        inp_f = [n.id for n in fn_b32_fp.nodes if n.op == NumOp.LOAD and n.dtype.is_float][0]
        env_f, _ = eval_concrete_ieee(fn_b32_fp, {inp_f: -0.5})
        self.assertTrue(math.isnan(env_f[fn_b32_fp.outputs[0]]))

        # X3b: PTX mov.b32 sign-bit extraction of negative fraction [-0.75, -0.25] -> xor sign -> 0 -> div.u32 by 0
        fn_b32_div = parse_ptx(hdr + """
          ld.global.f32 %f1, [%rd1];
          min.f32 %f2, %f1, 0fBE800000;
          max.f32 %f3, %f2, 0fBF400000;
          mov.b32 %r1, %f3;
          and.b32 %r2, %r1, -2147483648;
          xor.b32 %r3, %r2, -2147483648;
          div.u32 %r4, 100, %r3;
          st.global.u32 [%rd2], %r4;
          ret;
        }
        """).functions[0]
        self.assertEqual(verify_property_smt(fn_b32_div, "NO_ZERO_DIV_OR_RCP_INF", timeout_ms=10000).status, "SAT")

        # NumOp.NOT on float register (PTX not.b32 on float bit-pattern) must not crash with TypeError
        fn_not = parse_ptx(hdr + """
          ld.global.f32 %f1, [%rd1];
          not.b32 %r1, %f1;
          st.global.u32 [%rd2], %r1;
          ret;
        }
        """).functions[0]
        res_not = verify_property_smt(fn_not, "NO_UNEXPECTED_NAN", timeout_ms=10000)
        self.assertIn(res_not.status, ("UNSAT", "SAT", "UNKNOWN"))

    def test_soundness_y1_and_y2_float_store_and_triton_extui(self):
        # Y1: __int_as_float -> st.global.f32 must detect NaN (not false UNSAT)
        ptx_y1 = """
        .version 8.7
        .target sm_90a
        .address_size 64
        .visible .entry t(.param .u64 p0, .param .u64 p1) {
          .reg .f32 %f<9>;
          .reg .b32 %r<9>;
          .reg .b64 %rd<9>;
          ld.param.u64 %rd1, [p0];
          ld.param.u64 %rd2, [p1];
          ld.global.f32 %f1, [%rd1];
          mov.b32 %r1, %f1;
          or.b32 %r2, %r1, 2143289344;
          mov.b32 %f2, %r2;
          st.global.f32 [%rd2], %f2;
          ret;
        }
        """
        fn_y1 = parse_ptx(ptx_y1).functions[0]
        r_y1 = verify_property_smt(fn_y1, "NO_UNEXPECTED_NAN", timeout_ms=10000)
        self.assertEqual(r_y1.status, "SAT")

        # Y1 backstop: direct NumFunction with float-typed STORE taking a BV32 NaN constant (no BITCAST node)
        fn_y1_direct = NumFunction(
            name="y1_direct_bv_store", backend="ptx", target_arch="sm_90a",
            nodes=(
                NumNode(id="c_nan", op=NumOp.CONST, dtype=NumType.I32, const_int=0x7FC00000),
                NumNode(id="st_f", op=NumOp.STORE, dtype=NumType.F32, args=("c_nan",)),
            ),
            inputs=(), outputs=("st_f",),
        )
        self.assertEqual(verify_property_smt(fn_y1_direct, "NO_UNEXPECTED_NAN", timeout_ms=10000).status, "SAT")

        # Y2: Triton arith.extui must ZERO-extend (0xFF -> 255 -> 255 - 255 = 0 -> divsi by 0),
        # while arith.extsi must SIGN-extend ([-128, 127] - 255 != 0 -> UNSAT).
        for op, expected in (("arith.extui", "SAT"), ("arith.extsi", "UNSAT")):
            ttir = f"""
            module {{
              tt.func public @k(%p: !tt.ptr<i8>, %q: !tt.ptr<i32>) {{
                %v = tt.load %p : !tt.ptr<i8>
                %w = {op} %v : i8 to i32
                %c255 = arith.constant 255 : i32
                %c100 = arith.constant 100 : i32
                %d = arith.subi %w, %c255 : i32
                %r = arith.divsi %c100, %d : i32
                tt.store %q, %r : !tt.ptr<i32>
                tt.return
              }}
            }}
            """
            fn_y2 = parse_triton_mlir(ttir).functions[0]
            self.assertEqual(
                verify_property_smt(fn_y2, "NO_ZERO_DIV_OR_RCP_INF", timeout_ms=10000).status,
                expected,
            )

    def test_soundness_z1_vector_stores_and_packed_f16x2_v4(self):
        # Z1a (r12): st.global.v2.f32 {%f2, %f3} where lane 0 is safe abs(x) and lane 1 is sqrt(x)
        ptx_v2 = """
        .version 8.7
        .target sm_90a
        .address_size 64
        .visible .entry t(.param .u64 p0, .param .u64 p1) {
          .reg .f32 %f<9>;
          .reg .b64 %rd<9>;
          ld.param.u64 %rd1, [p0];
          ld.param.u64 %rd2, [p1];
          ld.global.f32 %f1, [%rd1];
          abs.f32 %f2, %f1;
          sqrt.rn.f32 %f3, %f1;
          st.global.v2.f32 [%rd2], {%f2, %f3};
          ret;
        }
        """
        fn_v2 = parse_ptx(ptx_v2).functions[0]
        self.assertEqual(len(fn_v2.outputs), 2)
        self.assertEqual(verify_property_smt(fn_v2, "NO_UNEXPECTED_NAN", timeout_ms=10000).status, "SAT")

        # Z1b: st.global.v4.b32 of packed f16x2 (`mov.b32 %r1, {%h1, %h2}`) where high half is NaN on x < 0
        ptx_v4_f16x2 = """
        .version 8.7
        .target sm_90a
        .address_size 64
        .visible .entry t(.param .u64 p0, .param .u64 p1) {
          .reg .f32 %f<9>;
          .reg .b16 %h<9>;
          .reg .b32 %r<9>;
          .reg .b64 %rd<9>;
          ld.param.u64 %rd1, [p0];
          ld.param.u64 %rd2, [p1];
          ld.global.f32 %f1, [%rd1];
          abs.f32 %f2, %f1;
          sqrt.rn.f32 %f3, %f1;
          cvt.rn.f16.f32 %h1, %f2;
          cvt.rn.f16.f32 %h2, %f3;
          mov.b32 %r0, 0;
          mov.b32 %r1, {%h1, %h2};
          st.global.v4.b32 [%rd2], {%r0, %r0, %r1, %r0};
          ret;
        }
        """
        fn_v4 = parse_ptx(ptx_v4_f16x2).functions[0]
        self.assertGreaterEqual(len(fn_v4.outputs), 5)
        self.assertEqual(verify_property_smt(fn_v4, "NO_UNEXPECTED_NAN", timeout_ms=10000).status, "SAT")

        # Z1c: mov.b32 pack high-half bit extraction (`shr 16`) must preserve high lane (not drop it)
        ptx_pack_hi = """
        .version 8.7
        .target sm_90a
        .address_size 64
        .visible .entry t(.param .u64 p0, .param .u64 p1) {
          .reg .b16 %h<5>;
          .reg .b32 %r<5>;
          .reg .b64 %rd<5>;
          ld.param.u64 %rd1, [p0];
          ld.param.u64 %rd2, [p1];
          ld.global.u16 %h1, [%rd1];
          mov.b16 %h0, 1;
          mov.b32 %r1, {%h0, %h1};
          shr.u32 %r2, %r1, 16;
          div.u32 %r3, 100, %r2;
          st.global.u32 [%rd2], %r3;
          ret;
        }
        """
        fn_hi = parse_ptx(ptx_pack_hi).functions[0]
        self.assertEqual(verify_property_smt(fn_hi, "NO_ZERO_DIV_OR_RCP_INF", timeout_ms=10000).status, "SAT")

    def test_soundness_w1_and_w2_mov_unpack_and_cvt_x2(self):
        hdr = """
        .version 8.7
        .target sm_100a
        .address_size 64
        .visible .entry t(.param .u64 p0, .param .u64 p1) {
          .reg .f32 %f<9>;
          .reg .b16 %h<9>;
          .reg .b16 %rs<9>;
          .reg .b32 %r<9>;
          .reg .b64 %rd<9>;
          ld.param.u64 %rd1, [p0];
          ld.param.u64 %rd2, [p1];
        """
        # W1: mov.b32 {%h1, %h2}, %r1 must truncate both halves to I16 so F16 ops bitcast (not value-convert)
        for lane_reg in ("%h1", "%h2"):
            fn_u = parse_ptx(hdr + f"""
              ld.global.b32 %r1, [%rd1];
              mov.b32 {{%h1, %h2}}, %r1;
              mov.b16 %h4, 0x3800;
              sub.f16 %h3, {lane_reg}, %h4;
              cvt.f32.f16 %f1, %h3;
              rcp.rn.f32 %f2, %f1;
              st.global.f32 [%rd2], %f2;
              ret;
            }}
            """).functions[0]
            self.assertEqual(verify_property_smt(fn_u, "NO_ZERO_DIV_OR_RCP_INF", timeout_ms=10000).status, "SAT")

        # W2a: cvt.rn.f16x2.f32 checks BOTH operand lanes (NaN in 1st or 2nd operand)
        for pair in ("%f2, %f3", "%f3, %f2"):
            fn_f16x2 = parse_ptx(hdr + f"""
              ld.global.f32 %f1, [%rd1];
              sqrt.rn.f32 %f3, %f1;
              mov.f32 %f2, 0f3F800000;
              cvt.rn.f16x2.f32 %r1, {pair};
              st.global.b32 [%rd2], %r1;
              ret;
            }}
            """).functions[0]
            self.assertEqual(verify_property_smt(fn_f16x2, "NO_UNEXPECTED_NAN", timeout_ms=10000).status, "SAT")

        # W2b: cvt.rn.satfinite.e2m1x2.f32 checks BOTH operand lanes under NO_SILENT_SATURATION_CORRUPTION
        for pair in ("%f2, %f3", "%f3, %f2"):
            fn_e2m1x2 = parse_ptx(hdr + f"""
              ld.global.f32 %f1, [%rd1];
              sqrt.rn.f32 %f3, %f1;
              mov.f32 %f2, 0f3F800000;
              cvt.rn.satfinite.e2m1x2.f32 %rs1, {pair};
              st.global.b8 [%rd2], %rs1;
              ret;
            }}
            """).functions[0]
            self.assertEqual(
                verify_property_smt(fn_e2m1x2, "NO_SILENT_SATURATION_CORRUPTION", timeout_ms=10000).status,
                "SAT",
            )

    def test_soundness_v1_packed_x2_source_cvt_e4m3x2_to_f16x2(self):
        hdr = """
        .version 8.7
        .target sm_100a
        .address_size 64
        .visible .entry t(.param .u64 p0, .param .u64 p1) {
          .reg .f32 %f<9>;
          .reg .b16 %rs<9>;
          .reg .b16 %h<9>;
          .reg .b32 %r<9>;
          .reg .b64 %rd<9>;
          ld.param.u64 %rd1, [p0];
          ld.param.u64 %rd2, [p1];
          ld.global.b16 %rs1, [%rd1];
          cvt.rn.f16x2.e4m3x2 %r1, %rs1;
        """
        # V1a (R15a): cvt.rn.f16x2.e4m3x2 -> st.global.b32 exposes both f16 lanes and catches E4M3 NaN (0x7f/0xff)
        fn_15a = parse_ptx(hdr + """
          st.global.b32 [%rd2], %r1;
          ret;
        }
        """).functions[0]
        self.assertEqual(len(fn_15a.outputs), 2)
        self.assertEqual(verify_property_smt(fn_15a, "NO_UNEXPECTED_NAN", timeout_ms=10000).status, "SAT")

        # V1b (R15b): unpacking upper lane %h2 preserves FP8 NaN -> F16 -> F32
        fn_15b = parse_ptx(hdr + """
          mov.b32 {%h1, %h2}, %r1;
          cvt.f32.f16 %f1, %h2;
          st.global.f32 [%rd2], %f1;
          ret;
        }
        """).functions[0]
        self.assertEqual(verify_property_smt(fn_15b, "NO_UNEXPECTED_NAN", timeout_ms=10000).status, "SAT")

        # V1c (R16b/R16c): hi lane subtraction -> rcp and packed sub.f16x2 must NEVER return false UNSAT
        fn_16b = parse_ptx(hdr + """
          mov.b32 {%h1, %h2}, %r1;
          mov.b16 %h4, 0x3800;
          sub.f16 %h3, %h2, %h4;
          cvt.f32.f16 %f1, %h3;
          rcp.rn.f32 %f2, %f1;
          st.global.f32 [%rd2], %f2;
          ret;
        }
        """).functions[0]
        self.assertNotEqual(verify_property_smt(fn_16b, "NO_ZERO_DIV_OR_RCP_INF", timeout_ms=10000).status, "UNSAT")

        fn_16c = parse_ptx(hdr + """
          mov.b32 %r4, 0x38003800;
          sub.f16x2 %r3, %r1, %r4;
          mov.b32 {%h1, %h2}, %r3;
          cvt.f32.f16 %f1, %h1;
          rcp.rn.f32 %f2, %f1;
          st.global.f32 [%rd2], %f2;
          ret;
        }
        """).functions[0]
        self.assertEqual(verify_property_smt(fn_16c, "NO_ZERO_DIV_OR_RCP_INF", timeout_ms=10000).status, "UNKNOWN")

    def test_soundness_v1_prime_pack_unpack_dtype_guards(self):
        hdr = """
        .version 8.7
        .target sm_100a
        .address_size 64
        .visible .entry t(.param .u64 p0, .param .u64 p1) {
          .reg .f32 %f<9>;
          .reg .b8 %b<9>;
          .reg .b16 %rs<9>;
          .reg .b16 %h<9>;
          .reg .b32 %r<9>;
          .reg .b64 %rd<9>;
          ld.param.u64 %rd1, [p0];
          ld.param.u64 %rd2, [p1];
        """
        # V1': mov.b16 %rs1, {%b1, %b2} packs I8 bytes -> cvt.rn.f16x2.e4m3x2 must decode FP8 bits (not value-convert I8!)
        fn_v1p = parse_ptx(hdr + """
          ld.global.b8 %b1, [%rd1];
          ld.global.b8 %b2, [%rd1];
          mov.b16 %rs1, {%b1, %b2};
          cvt.rn.f16x2.e4m3x2 %r1, %rs1;
          st.global.b32 [%rd2], %r1;
          ret;
        }
        """).functions[0]
        self.assertEqual(verify_property_smt(fn_v1p, "NO_UNEXPECTED_NAN", timeout_ms=10000).status, "SAT")

        # V1' rcp hi-lane variant: byte 0x80 -> -0.0 in E4M3 -> rcp(-0.0) = -inf; must NEVER return UNSAT
        fn_v1p_rcp = parse_ptx(hdr + """
          ld.global.b8 %b1, [%rd1];
          ld.global.b8 %b2, [%rd1];
          mov.b16 %rs1, {%b1, %b2};
          cvt.rn.f16x2.e4m3x2 %r1, %rs1;
          mov.b32 {%h1, %h2}, %r1;
          cvt.f32.f16 %f1, %h2;
          rcp.rn.f32 %f2, %f1;
          st.global.f32 [%rd2], %f2;
          ret;
        }
        """).functions[0]
        self.assertNotEqual(verify_property_smt(fn_v1p_rcp, "NO_ZERO_DIV_OR_RCP_INF", timeout_ms=10000).status, "UNSAT")

        # V1'': mov.b16 {%b1, %b2}, %rs1 on narrow FP8 pack must NOT bypass fail-closed into FP8 value conversion
        fn_v1pp = parse_ptx(hdr + """
          ld.global.f32 %f1, [%rd1];
          ld.global.f32 %f2, [%rd1];
          cvt.rn.satfinite.e4m3x2.f32 %rs1, %f1, %f2;
          mov.b16 {%b1, %b2}, %rs1;
          cvt.u32.u8 %r1, %b1;
          xor.b32 %r2, %r1, 255;
          div.u32 %r3, 100, %r2;
          st.global.u32 [%rd2], %r3;
          ret;
        }
        """).functions[0]
        self.assertNotEqual(verify_property_smt(fn_v1pp, "NO_ZERO_DIV_OR_RCP_INF", timeout_ms=10000).status, "UNSAT")

        # e2m1x2 4-bit unpack with explicit AND 0xF mask: zero nibble -> 0.0 -> rcp(0.0) = inf (SAT)
        fn_e2m1_src = parse_ptx(hdr + """
          ld.global.b8 %b1, [%rd1];
          cvt.rn.f16x2.e2m1x2 %r1, %b1;
          mov.b32 {%h1, %h2}, %r1;
          cvt.f32.f16 %f1, %h2;
          rcp.rn.f32 %f2, %f1;
          st.global.f32 [%rd2], %f2;
          ret;
        }
        """).functions[0]
        self.assertEqual(verify_property_smt(fn_e2m1_src, "NO_ZERO_DIV_OR_RCP_INF", timeout_ms=10000).status, "SAT")

    def test_register_pressure_detector(self):
        from fpcert.register_pressure import (
            analyze_register_pressure,
            parse_ptx_declared_registers,
            parse_ptxas_v_output,
        )

        ptx_orig = ".visible .entry attn_fwd() {\n    .reg .f32 %f<16>;\n    ret;\n}\n"
        ptx_patched = ".visible .entry attn_fwd() {\n    .reg .f32 %f<20>;\n    ret;\n}\n"
        self.assertEqual(parse_ptx_declared_registers(ptx_orig, "attn_fwd")["total_declared_registers"], 16)
        self.assertEqual(parse_ptx_declared_registers(ptx_patched, "attn_fwd")["total_declared_registers"], 20)
        ptxas_o = (
            "ptxas info    : Compiling entry function 'attn_fwd' for 'sm_90a'\n"
            "ptxas info    : Used 64 registers, 0 bytes cmem[0]\n"
            "ptxas info    : 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
        )
        ptxas_p = (
            "ptxas info    : Compiling entry function 'attn_fwd' for 'sm_90a'\n"
            "ptxas info    : Used 72 registers, 0 bytes cmem[0]\n"
            "ptxas info    : 0 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads\n"
        )
        self.assertEqual(parse_ptxas_v_output(ptxas_p, "attn_fwd")["spill_stores_bytes"], 16)
        rp = analyze_register_pressure(
            orig_ptx_text=ptx_orig,
            patched_ptx_text=ptx_patched,
            orig_function="attn_fwd",
            patched_function="attn_fwd",
            orig_ptxas_v=ptxas_o,
            patched_ptxas_v=ptxas_p,
        )
        self.assertEqual(rp["register_delta"], 4)
        self.assertEqual(rp["regs_delta"], 8)
        self.assertEqual(rp["spill_stores_delta"], 16)
        self.assertTrue(rp["register_pressure_risk"])
        self.assertIn("REGISTER_PRESSURE_RISK", rp["flags"])


if __name__ == "__main__":
    unittest.main()
