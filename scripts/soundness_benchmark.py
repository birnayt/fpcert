#!/usr/bin/env python3
"""Permanent Soundness Benchmark & Continuous Regression Gate for fpcert (Phase 7).

Separates Real Production Kernels (`examples/*`) from Synthetic & Adversarial Corpora
(Phase 1 regressions, Safe Controls, Mutation Testing, and Seeded Differential Fuzzing),
with explicit denominators, per-backend detection rates, opcode semantic coverage,
spurious certification rate, and wall-clock runtime.

Exits 0 iff confirmed_false_negatives == 0 and spurious_certifications == 0.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fpcert.abstract_interp import run_stage_a
from fpcert.certificate_bundle import parse_ir_file, verify_orig_vs_patched_ir
from fpcert.llvm_frontend import parse_llvm_ir
from fpcert.ptx_frontend import parse_ptx
from fpcert.smt_encoder import verify_property_smt
from fpcert.soundness_fuzzer import collect_tool_versions, run_differential_fuzz_campaign
from fpcert.triton_frontend import parse_triton_mlir


OPCODE_SEMANTIC_COVERAGE = {
    "llvm": {
        "modeled_exact_or_sound_envelope": [
            "fadd", "fsub", "fmul", "fdiv", "fneg", "add", "sub", "mul", "sdiv", "udiv",
            "shl", "lshr", "ashr", "and", "or", "xor", "fcmp", "icmp", "select (scalar+vec)",
            "phi", "fpext", "fptrunc", "sitofp", "uitofp", "fptosi", "fptoui", "sext", "zext",
            "trunc", "bitcast", "load", "store", "alloca (intra-block fwd)", "br", "ret",
            "llvm.fma/fmuladd", "llvm.fabs", "llvm.sqrt", "llvm.floor/ceil/trunc/rint/nearbyint",
            "llvm.minnum/maxnum/minimum/maximum/umin/umax", "exp/exp2/log/log2/log1p/erf/erfc/tanh/sin/cos",
            "amdgcn.rcp/rsq", "air.simd_max/simd_sum",
        ],
        "explicit_fail_closed_unknown": [
            "frem", "extractelement", "insertelement", "shufflevector", "poison", "undef",
            "expm1f", "exp10f", "log10f", "powf", "fmodf", "atanh/sinh/cosh/asin/acos",
            "non-splat vector constants", "cross-block alloca/written-ptr loads", "unresolved SSA",
        ],
    },
    "ttir": {
        "modeled_exact_or_sound_envelope": [
            "arith.addf/subf/mulf/divf/negf", "arith.maximumf/maxnumf/minimumf/minnumf",
            "arith.addi/subi/muli/divsi/divui/shli/shrui/shrsi/andi/ori/xori/maxsi/maxui/minsi/minui",
            "arith.cmpf/cmpi/select/constant/extf/truncf/sitofp/uitofp/fptosi/fptoui/extsi/extui/trunci/bitcast",
            "math.exp/exp2/log/log2/log1p/sqrt/rsqrt/absf/erf/tanh/sin/cos/floor/ceil/trunc/roundeven",
            "tt.load/store/splat/broadcast/expand_dims/reshape/bitcast/fp_to_fp/reduce/make_range/get_program_id/addptr",
            "tt.extern_elementwise (exact libdevice boundary match)", "scf.for", "scf.if (single+multi yield)",
        ],
        "explicit_fail_closed_unknown": [
            "arith.remf", "tt.dot", "__nv_expm1f", "__nv_log10f", "non-splat dense constants",
            "scf.if without else", "unrecognized ops", "unresolved SSA",
        ],
    },
    "ptx": {
        "modeled_exact_or_sound_envelope": [
            "add/sub/mul/div/fma/mad (rn/rp/rm/rz + .ftz + .sat)", "rcp/sqrt/rsqrt/ex2/lg2/sin/cos/tanh/abs/neg/not",
            "min/max/and/or/xor/shl/shr", "setp/selp/testp/copysign/shfl/mov/pack/unpack",
            "cvt (exact rn/rp/rm/rz, rni/rzi/rmi/rpi -> ROUND_INT, e2m1x2/e4m3x2/e5m2x2/ue8m0x2/f16x2/bf16x2)",
            "ld.global/ld.param/st.global", "st.shared/ld.shared & st.local/ld.local (intra-block fwd)",
            "@%p bra (dominating forward spans)", "special regs (%tid/%ctaid/%ntid/%laneid/%clock64 -> I32/I64)",
        ],
        "explicit_fail_closed_unknown": [
            "cross-block/post-barrier ld.shared & ld.local", "call return regs",
            "dp4a/mma/wgmma/atom/vote/prmt/bfe/bfi/rem", "unresolved registers",
        ],
    },
}


def _eval_real_production_examples(timeout_ms: int) -> Dict[str, Any]:
    cases = [
        (
            "sglang_hash_topk",
            "ttir",
            REPO_ROOT / "examples/sglang_hash_topk/orig.ttir",
            REPO_ROOT / "examples/sglang_hash_topk/patched.ttir",
            "NO_UNEXPECTED_NAN",
            None,
            (),
        ),
        (
            "vllm_silu_mul_quant",
            "ttir",
            REPO_ROOT / "examples/vllm_silu_mul_quant/orig.ttir",
            REPO_ROOT / "examples/vllm_silu_mul_quant/patched.ttir",
            "NO_SILENT_SATURATION_CORRUPTION",
            {"load_8": (1.0, 500.0), "load_9": (1.0, 500.0)},
            (),
        ),
        (
            "onednn_gelu_erf",
            "llvm",
            REPO_ROOT / "examples/onednn_gelu_erf/orig.ll",
            REPO_ROOT / "examples/onednn_gelu_erf/patched.ll",
            "NO_CATASTROPHIC_CANCELLATION",
            None,
            (),
        ),
        (
            "transformer_engine_lse",
            "ptx",
            REPO_ROOT / "examples/transformer_engine_lse/orig.ptx",
            REPO_ROOT / "examples/transformer_engine_lse/patched.ptx",
            "NO_UNEXPECTED_NAN",
            None,
            ("ld_4", "ld_5"),
        ),
        (
            "trtllm_fp4_converter",
            "ptx",
            REPO_ROOT / "examples/trtllm_fp4_converter/orig.ptx",
            REPO_ROOT / "examples/trtllm_fp4_converter/patched.ptx",
            "NO_SILENT_SATURATION_CORRUPTION",
            {"ld_2": (1.0, 100.0)},
            (),
        ),
    ]
    rows: List[Dict[str, Any]] = []
    tp = tn = fp = fn_cnt = unk = 0
    for name, backend, orig_p, pat_p, prop, bounds, neginf in cases:
        t0 = time.perf_counter()
        fo = parse_ir_file(str(orig_p)).functions[0]
        fp_fn = parse_ir_file(str(pat_p)).functions[0]
        res = verify_orig_vs_patched_ir(
            fo, fp_fn, prop, input_bounds=bounds, allow_neginf_inputs=neginf, smt_timeout_ms=timeout_ms
        )
        o_st = res["orig_results"][0]["status"]
        p_st = res["patched_results"][0]["status"]
        if o_st == "SAT":
            tp += 1
        elif o_st == "UNSAT":
            fn_cnt += 1
        else:
            unk += 1
        if p_st == "UNSAT":
            tn += 1
        elif p_st == "SAT":
            fp += 1
        else:
            unk += 1
        rows.append({
            "name": name,
            "backend": backend,
            "property": prop,
            "orig_status": o_st,
            "patched_status": p_st,
            "verdict": res["verdict"],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        })
    return {
        "denominator_kernels": len(cases) * 2,
        "denominator_pairs": len(cases),
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "confirmed_false_negatives": fn_cnt,
        "unknown": unk,
        "pairs": rows,
    }


def _eval_synthetic_adversarial_and_controls(timeout_ms: int) -> Dict[str, Any]:
    # Buggy adversarial cases (expected SAT or honest UNKNOWN, NEVER UNSAT)
    adversarial = [
        ("llvm", "dbg_overflow", "NO_UNEXPECTED_NAN", """
define float @probe(float %x) {
entry:
  %d = fmul float %x, %x, !dbg !10
  %r = fsub float %d, %d, !dbg !11
  ret float %r, !dbg !12
}
"""),
        ("llvm", "frem_zero", "NO_UNEXPECTED_NAN", """
define float @probe(float %x) {
entry:
  %y = frem float %x, 0.0
  ret float %y
}
"""),
        ("llvm", "expm1_zero", "NO_UNEXPECTED_NAN", """
define float @probe(float %x) {
entry:
  %z = fsub float %x, %x
  %v = call float @expm1f(float %z)
  %y = fdiv float %z, %v
  ret float %y
}
declare float @expm1f(float)
"""),
        ("llvm", "sibling_ftz", "NO_UNEXPECTED_NAN", """
define float @probe(float %x) {
entry:
  %x1 = fmul float 0x3810000000000000, 5.000000e-01
  %z = fcmp ogt float %x1, 0.0
  %v = select i1 %z, float 0.0, float 1.0
  %q = fdiv float 0.0, %v
  ret float %q
}
define float @other(float %p) #0 {
entry:
  ret float %p
}
attributes #0 = { "denormal-fp-math-f32"="preserve-sign,preserve-sign" }
"""),
        ("llvm", "vector_nonsplat", "NO_UNEXPECTED_NAN", """
define float @probe(float %x) {
entry:
  %v = fdiv <2 x float> zeroinitializer, <float 1.0, float 0.0>
  %y = extractelement <2 x float> %v, i32 1
  ret float %y
}
"""),
        ("llvm", "cfg_join_preds", "NO_UNEXPECTED_NAN", """
define float @probe(float %x) {
entry:
  %neg = fcmp olt float %x, 0.0
  br i1 %neg, label %bad, label %other
other:
  %zero = fcmp oeq float %x, 0.0
  br i1 %zero, label %bad, label %ok
ok:
  ret float %x
bad:
  %d = fsub float %x, %x
  %r = fdiv float %d, %d
  ret float %r
}
"""),
        ("ttir", "remf_zero", "NO_UNEXPECTED_NAN", """
module {
  tt.func public @rem(%x: f32) -> f32 {
    %d = arith.subf %x, %x : f32
    %r = arith.remf %d, %d : f32
    tt.return %r : f32
  }
}
"""),
        ("ttir", "floor_nan", "NO_UNEXPECTED_NAN", """
module {
  tt.func public @fl(%x: f32) -> f32 {
    %d = arith.mulf %x, %x : f32
    %s = arith.subf %d, %d : f32
    %r = math.floor %s : f32
    tt.return %r : f32
  }
}
"""),
        ("ttir", "nv_expm1f", "NO_UNEXPECTED_NAN", """
module {
  tt.func public @exm(%x: f32) -> f32 {
    %d = arith.subf %x, %x : f32
    %e = tt.extern_elementwise %d {symbol = "__nv_expm1f"} : (f32) -> f32
    %q = arith.divf %d, %e : f32
    tt.return %q : f32
  }
}
"""),
        ("ttir", "scf_if_broken", "NO_UNEXPECTED_NAN", """
module {
  tt.func public @ifb(%x: f32, %c: i1) -> f32 {
    %r = scf.if %c -> (f32) {
      %s = arith.mulf %x, %x : f32
      %d = arith.subf %s, %s : f32
      scf.yield %d : f32
    } else {
      %s2 = arith.mulf %x, %x : f32
      %d2 = arith.subf %s2, %s2 : f32
      scf.yield %d2 : f32
    }
    tt.return %r : f32
  }
}
"""),
        ("ptx", "add_rp", "NO_UNEXPECTED_NAN", """
.version 8.7
.target sm_89
.address_size 64
.visible .entry add_rp(.param .u64 outptr) {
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
        ("ptx", "add_rm", "NO_UNEXPECTED_NAN", """
.version 8.7
.target sm_89
.address_size 64
.visible .entry add_rm(.param .u64 outptr) {
  .reg .b64 %rd;
  .reg .f32 %f<5>;
  ld.param.u64 %rd, [outptr];
  add.rm.f32 %f1, 0f3f800000, 0f33c00000;
  sub.rn.f32 %f2, %f1, 0f3f800000;
  div.rn.f32 %f3, 0f00000000, %f2;
  st.global.f32 [%rd], %f3;
  ret;
}
"""),
        ("ptx", "add_rz", "NO_UNEXPECTED_NAN", """
.version 8.7
.target sm_89
.address_size 64
.visible .entry add_rz(.param .u64 outptr) {
  .reg .b64 %rd;
  .reg .f32 %f<5>;
  ld.param.u64 %rd, [outptr];
  add.rz.f32 %f1, 0f3f800000, 0f33c00000;
  sub.rn.f32 %f2, %f1, 0f3f800000;
  div.rn.f32 %f3, 0f00000000, %f2;
  st.global.f32 [%rd], %f3;
  ret;
}
"""),
        ("ptx", "add_rn_sat", "NO_UNEXPECTED_NAN", """
.version 8.7
.target sm_89
.address_size 64
.visible .entry add_sat(.param .u64 outptr) {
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
        ("ptx", "shared_mem_jump", "NO_UNEXPECTED_NAN", """
.version 8.7
.target sm_89
.address_size 64
.visible .entry smem(.param .u64 p0, .param .u64 p1) {
  .shared .f32 s;
  .reg .f32 %f<6>;
  .reg .b64 %rd<4>;
  ld.global.f32 %f1, [%rd1];
  mul.f32 %f2, %f1, %f1;
  st.shared.f32 [s], %f2;
  ld.shared.f32 %f3, [s];
  sub.f32 %f4, %f3, %f3;
  st.global.f32 [%rd2], %f4;
  ret;
}
"""),
    ]

    # Genuinely safe positive controls (expected UNSAT, NEVER SAT)
    safe_controls = [
        ("llvm", "safe_select_div", "NO_UNEXPECTED_NAN", """
define float @safe_div(float %x) {
entry:
  %c = fcmp oeq float %x, 0.0
  %q = fdiv float 1.0, %x
  %r = select i1 %c, float 0.0, float %q
  ret float %r
}
"""),
        ("ttir", "safe_eps_norm", "NO_UNEXPECTED_NAN", """
module {
  tt.func public @safe_norm(%x: f32) -> f32 {
    %eps = arith.constant 1.000000e-06 : f32
    %ax = math.absf %x : f32
    %den = arith.addf %ax, %eps : f32
    %q = arith.divf %x, %den : f32
    tt.return %q : f32
  }
}
"""),
        ("ptx", "safe_sat_nonzero", "NO_UNEXPECTED_NAN", """
.version 8.7
.target sm_89
.address_size 64
.visible .entry safe_sat(.param .u64 outptr) {
  .reg .b64 %rd;
  .reg .f32 %f<5>;
  ld.param.u64 %rd, [outptr];
  add.rn.sat.f32 %f1, 0f40000000, 0f3f800000;
  sub.rn.f32 %f2, %f1, 0f40000000;
  div.rn.f32 %f3, 0f00000000, %f2;
  st.global.f32 [%rd], %f3;
  ret;
}
"""),
    ]

    def parse(b: str, txt: str):
        return parse_llvm_ir(txt).functions[0] if b == "llvm" else (parse_triton_mlir(txt).functions[0] if b == "ttir" else parse_ptx(txt).functions[0])

    by_backend: Dict[str, Dict[str, int]] = {
        b: {"buggy_total": 0, "sat": 0, "unknown": 0, "false_unsat": 0, "stage_a_safe_on_buggy": 0}
        for b in ("llvm", "ttir", "ptx")
    }
    adv_rows = []
    for b, name, prop, ir in adversarial:
        fn = parse(b, ir)
        sa = run_stage_a(fn)
        sb = verify_property_smt(fn, prop, timeout_ms=timeout_ms)
        by_backend[b]["buggy_total"] += 1
        if sa.status == "SAFE_STAGE_A":
            by_backend[b]["stage_a_safe_on_buggy"] += 1
        if sb.status == "SAT":
            by_backend[b]["sat"] += 1
        elif sb.status == "UNKNOWN":
            by_backend[b]["unknown"] += 1
        else:
            by_backend[b]["false_unsat"] += 1
        adv_rows.append({"backend": b, "name": name, "stage_a": sa.status, "stage_b": sb.status})

    # Verify spurious PATCH_VERIFIED_FIX rate against control broken kernel
    ctrl_fn = parse_llvm_ir("define float @c(float %x) {\nentry:\n %d = fsub float %x, %x\n %b = fdiv float %d, %d\n ret float %b\n}\n").functions[0]
    spurious_certs = 0
    for b, name, prop, ir in adversarial:
        if b == "llvm":
            v = verify_orig_vs_patched_ir(ctrl_fn, parse(b, ir), prop, smt_timeout_ms=timeout_ms)
            if v["verdict"] == "PATCH_VERIFIED_FIX":
                spurious_certs += 1

    tn = fp = unk_safe = 0
    for b, name, prop, ir in safe_controls:
        sb = verify_property_smt(parse(b, ir), prop, timeout_ms=timeout_ms)
        if sb.status == "UNSAT":
            tn += 1
        elif sb.status == "SAT":
            fp += 1
        else:
            unk_safe += 1

    return {
        "denominator_buggy": len(adversarial),
        "denominator_safe_controls": len(safe_controls),
        "by_backend": by_backend,
        "true_positives_sat": sum(v["sat"] for v in by_backend.values()),
        "fail_closed_unknown_on_buggy": sum(v["unknown"] for v in by_backend.values()),
        "confirmed_false_negatives": sum(v["false_unsat"] for v in by_backend.values()),
        "stage_a_false_safe": sum(v["stage_a_safe_on_buggy"] for v in by_backend.values()),
        "spurious_patch_verified_fix": spurious_certs,
        "true_negatives": tn,
        "false_positives": fp,
        "unknown_on_safe": unk_safe,
        "cases": adv_rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run fpcert permanent soundness benchmark.")
    ap.add_argument("--fuzz-cases-per-backend", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20260401)
    ap.add_argument("--timeout-ms", type=int, default=3000)
    ap.add_argument("--real-timeout-ms", type=int, default=20000)
    ap.add_argument("--no-native-clang", action="store_true")
    ap.add_argument("--output-json", default=None)
    ap.add_argument("--artifact-dir", default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    real_res = _eval_real_production_examples(timeout_ms=args.real_timeout_ms)
    synth_res = _eval_synthetic_adversarial_and_controls(timeout_ms=args.timeout_ms)
    fuzz_res = run_differential_fuzz_campaign(
        backends=("llvm", "ttir", "ptx"),
        cases_per_backend=args.fuzz_cases_per_backend,
        base_seed=args.seed,
        timeout_ms=args.timeout_ms,
        check_native_clang=not args.no_native_clang,
        artifact_dir=args.artifact_dir,
    )
    elapsed_s = round(time.perf_counter() - t0, 2)

    total_fn = (
        real_res["confirmed_false_negatives"]
        + synth_res["confirmed_false_negatives"]
        + fuzz_res["divergences_count"]
    )
    total_spurious = synth_res["spurious_patch_verified_fix"]

    report = {
        "schema_version": "fpcert_soundness_benchmark_v1",
        "elapsed_s": elapsed_s,
        "tool_versions": collect_tool_versions(),
        "real_production_kernels": real_res,
        "synthetic_adversarial_and_controls": synth_res,
        "differential_fuzzing": {k: v for k, v in fuzz_res.items() if k != "divergences"},
        "fuzz_divergences": fuzz_res["divergences"],
        "opcode_semantic_coverage": OPCODE_SEMANTIC_COVERAGE,
        "summary": {
            "total_confirmed_false_negatives": total_fn,
            "total_spurious_certifications": total_spurious,
            "gate_passed": (total_fn == 0 and total_spurious == 0),
        },
    }

    if args.output_json:
        p = Path(args.output_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report["summary"], indent=2))
    print(f"Real production pairs: {real_res['true_positives']}/{real_res['denominator_pairs']} orig SAT, {real_res['true_negatives']}/{real_res['denominator_pairs']} patched UNSAT, FN={real_res['confirmed_false_negatives']}")
    print(f"Synthetic adversarial: {synth_res['true_positives_sat']} SAT + {synth_res['fail_closed_unknown_on_buggy']} fail-closed UNKNOWN / {synth_res['denominator_buggy']} buggy (FN={synth_res['confirmed_false_negatives']}, StageA_FN={synth_res['stage_a_false_safe']}, spurious_PATCH_VERIFIED_FIX={synth_res['spurious_patch_verified_fix']}); safe controls {synth_res['true_negatives']}/{synth_res['denominator_safe_controls']} TN")
    print(f"Differential fuzz ({args.fuzz_cases_per_backend * 3} cases, seed={args.seed}): divergences={fuzz_res['divergences_count']}, per_backend={fuzz_res['per_backend']}")
    print(f"Elapsed: {elapsed_s}s")
    return 0 if report["summary"]["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
