"""Command-line interface for fpcert (scan-ir, verify-ir, certify-ir, scan-wheel)."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import __version__


def _sanitize_json_obj(obj: Any) -> Any:
    if isinstance(obj, float):
        if math.isnan(obj):
            return "NaN"
        if math.isinf(obj):
            return "Inf" if obj > 0 else "-Inf"
        return obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(v) for v in obj]
    return obj


def _parse_ir_bounds(items: Sequence[str]) -> Dict[str, Tuple[float, float]]:
    out: Dict[str, Tuple[float, float]] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid --bound '{item}': expected node_id=lo,hi")
        nid, rng = item.split("=", 1)
        parts = rng.split(",")
        if len(parts) != 2:
            raise ValueError(f"Invalid --bound range '{item}': expected node_id=lo,hi")
        lo, hi = float(parts[0]), float(parts[1])
        if lo > hi:
            raise ValueError(f"Invalid --bound '{item}': lo ({lo}) > hi ({hi})")
        out[nid.strip()] = (lo, hi)
    return out


def _load_opt_text(val: Optional[str]) -> Optional[str]:
    if not val:
        return None
    p = Path(val)
    if p.is_file():
        return p.read_text(encoding="utf-8", errors="replace")
    if (
        "\n" not in val
        and "Used " not in val
        and (
            "/" in val
            or "\\" in val
            or p.suffix.lower() in (".txt", ".log", ".ptxas", ".out", ".ptx", ".stderr")
        )
    ):
        raise FileNotFoundError(f"ptxas -v log file not found: {val}")
    return val


def _print_human(res: Dict[str, Any], cmd: str) -> None:
    if cmd == "scan-ir":
        fns = res.get("functions", [])
        suspects = sum(
            1 for f in fns if f.get("stage_a", {}).get("status") in ("SUSPECT_CONES_FOUND", "UNMODELED_OPS_PRESENT")
        )
        stage_a_ms = round(sum(float(f.get("stage_a", {}).get("elapsed_ms", 0.0)) for f in fns), 2)
        print(
            f"fpcert scan-ir: backend={res.get('backend')} "
            f"functions={res.get('functions_scanned')} "
            f"stage_a_suspects={suspects} "
            f"sat_findings={res.get('sat_findings_count')} "
            f"(stage_a={stage_a_ms} ms)"
        )
        for fn in fns:
            sa = fn.get("stage_a", {})
            print(
                f"  kernel {fn.get('function_name')}: "
                f"stage_a={sa.get('status')} ({len(sa.get('hazards', []))} hazards)"
            )
            for f in fn.get("stage_b", []):
                if f.get("status") == "SAT":
                    print(
                        f"    [SAT] {f.get('property_name')} sev={f.get('severity')} "
                        f"witness={f.get('witness_hex')} obs={f.get('observed_output')} "
                        f"ref={f.get('mpfr_reference')}"
                    )
        return

    if cmd == "verify-ir":
        print(f"fpcert verify-ir: verdict={res.get('verdict')}")
        for r in res.get("orig_results", []):
            print(
                f"  orig    [{r.get('property_name')}]: {r.get('status')} "
                f"sev={r.get('severity')} witness={r.get('witness_hex')} obs={r.get('observed_output')}"
            )
        for r in res.get("patched_results", []):
            print(
                f"  patched [{r.get('property_name')}]: {r.get('status')} "
                f"sev={r.get('severity')} witness={r.get('witness_hex')} obs={r.get('observed_output')}"
            )
        rp = res.get("register_pressure")
        if isinstance(rp, dict):
            print(
                f"  register_pressure: register_delta={rp.get('register_delta')} "
                f"ptxas_regs_delta={rp.get('regs_delta')} "
                f"spill_stores_delta={rp.get('spill_stores_delta')} "
                f"risk={rp.get('register_pressure_risk')}"
            )
        return

    if cmd == "scan-wheel":
        print(
            f"fpcert scan-wheel: artifact={res.get('artifact')} "
            f"kernels_extracted={res.get('kernels_extracted', 0)} "
            f"stage_a_suspects={res.get('stage_a_suspects', 0)} "
            f"sat_findings={res.get('sat_findings_count', 0)} "
            f"p0_findings={res.get('p0_findings_count', 0)}"
        )
        for f in res.get("findings", []):
            if f.get("status") == "SAT":
                print(
                    f"  [SAT] {f.get('demangled_name') or f.get('function_name')} "
                    f"{f.get('property_name')} sev={f.get('severity')} "
                    f"witness={f.get('witness_hex')} obs={f.get('observed_output')}"
                )
        return

    if cmd == "certify-ir":
        sb = res.get("stage_b_smt", {})
        sc = res.get("stage_c_lean_nanoda") or {}
        tgt = res.get("target") or {}
        assump = res.get("stage_b_assumptions") or {}
        print(
            f"fpcert certify-ir: certified={res.get('certified')} "
            f"scope={res.get('certification_scope')} "
            f"stage_b={sb.get('status')} stage_c={sc.get('status')} "
            f"nanoda_decls={sc.get('nanoda_checked_declarations')}"
        )
        print(
            f"  assumptions: arch={tgt.get('arch')} property={tgt.get('property_name')} "
            f"bounds={assump.get('input_bounds', {})} "
            f"allow_neginf={assump.get('allow_neginf_inputs', [])} "
            f"allow_raw_bit_nan={assump.get('allow_raw_bit_nan', False)} "
            f"inferred_finite_bit_loads={assump.get('inferred_finite_bit_loads', {})}"
        )
        if sc.get("axioms_by_theorem"):
            print(f"  axioms: {sc.get('axioms_by_theorem')}")
        if res.get("certificate_json_path"):
            print(f"  bundle: {res.get('certificate_json_path')}")
        return

    print(json.dumps(res, indent=2, allow_nan=False))


def _normalize_negative_flag_args(raw_argv: List[str]) -> List[str]:
    neg_safe = {"--bound", "--orig-ptxas-v", "--patched-ptxas-v"}
    norm: List[str] = []
    i = 0
    while i < len(raw_argv):
        tok = raw_argv[i]
        if tok in neg_safe and i + 1 < len(raw_argv):
            norm.append(f"{tok}={raw_argv[i + 1]}")
            i += 2
        else:
            norm.append(tok)
            i += 1
    return norm


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fpcert",
        description=(
            "Static and symbolic IEEE-754 / microscaling verifier for compiled "
            "GPU and CPU IR (PTX, Triton MLIR, LLVM IR)."
        ),
    )
    parser.add_argument("--version", action="version", version=f"fpcert {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sir = sub.add_parser(
        "scan-ir",
        help="Scan compiled IR (.ptx, .ttir/.ttgir, .ll/.air, .c) with Stage A AbsInt and optional Stage B Z3 + MPFR",
    )
    p_sir.add_argument("ir_file", help="Compiled IR file (.ptx, .ttir, .ttgir, .ll, .air, or .c)")
    p_sir.add_argument("--kernel", default=None, help="Filter to a specific kernel/function name")
    p_sir.add_argument("--arch", default=None, help="Optional target architecture (e.g., sm_90a, sm_100a, gfx942)")
    p_sir.add_argument("--stage-a-only", action="store_true", help="Run Stage A abstract interpretation only (no z3)")
    p_sir.add_argument(
        "--property",
        "--prop",
        dest="property",
        action="append",
        default=[],
        help="Specific safety property to check (repeatable; e.g. NO_UNEXPECTED_INF). Default: 5 core properties",
    )
    p_sir.add_argument("--timeout-ms", type=int, default=15000, help="Per-property Z3 timeout in ms")
    p_sir.add_argument("--bound", action="append", default=[], help="Input bound `node_id=lo,hi` (repeatable)")
    p_sir.add_argument("--allow-neginf", action="append", default=[], help="Allow -inf mask on input `node_id`")
    p_sir.add_argument(
        "--allow-raw-bit-nan",
        action="store_true",
        help="Disable finite-input contract on raw b16/b32/b64 loads feeding bitcast->float",
    )
    p_sir.add_argument("--output", default=None, help="Optional path to write strict JSON report")
    p_sir.add_argument("--json", action="store_true", help="Print machine-readable strict JSON output")

    p_swhl = sub.add_parser(
        "scan-wheel",
        help="Extract PTX from .whl/.so/.ptx/directory via cuobjdump and run Stage A + Stage B Z3",
    )
    p_swhl.add_argument("artifact", help="Path to .whl, .so, .cubin, .ptx, or directory of PTX files")
    p_swhl.add_argument("--max-kernels", type=int, default=500, help="Maximum PTX kernels to extract")
    p_swhl.add_argument("--name-filter", default=None, help="Optional regex filter on kernel names")
    p_swhl.add_argument("--stage-a-only", action="store_true", help="Run Stage A only (no z3)")
    p_swhl.add_argument("--smt-top", type=int, default=30, help="Maximum suspect cones sent to Stage B Z3")
    p_swhl.add_argument("--timeout-ms", type=int, default=5000, help="Per-property Z3 timeout in ms")
    p_swhl.add_argument("--output", default=None, help="Optional path to write strict JSON report")
    p_swhl.add_argument("--json", action="store_true", help="Print machine-readable strict JSON output")

    p_vir = sub.add_parser(
        "verify-ir",
        help="Differential IR verification: prove SAT on original IR and UNSAT on patched IR + register-pressure check",
    )
    p_vir.add_argument("--orig", required=True, help="Original (pre-patch) IR file")
    p_vir.add_argument("--patched", required=True, help="Patched (post-patch) IR file")
    p_vir.add_argument("--orig-kernel", default=None, help="Target function name in original IR")
    p_vir.add_argument("--patched-kernel", default=None, help="Target function name in patched IR")
    p_vir.add_argument("--property", "--prop", dest="property", default=None, help="Specific safety property (default: 5 core properties; optional: NO_UNEXPECTED_INF)")
    p_vir.add_argument("--bound", action="append", default=[], help="Input bound `node_id=lo,hi`")
    p_vir.add_argument("--allow-neginf", action="append", default=[], help="Allow -inf on input `node_id`")
    p_vir.add_argument(
        "--allow-raw-bit-nan",
        action="store_true",
        help="Disable finite-input contract on raw b16/b32/b64 loads feeding bitcast->float",
    )
    p_vir.add_argument("--orig-ptxas-v", default=None, help="File path or text containing `ptxas -v` output for orig")
    p_vir.add_argument("--patched-ptxas-v", default=None, help="File path or text containing `ptxas -v` output for patched")
    p_vir.add_argument(
        "--kernel-category",
        default=None,
        choices=("auto", "attention", "gemm", "elementwise", "quant", "norm", "moe", "other"),
        help="Optional kernel category for register-pressure gating",
    )
    p_vir.add_argument("--timeout-ms", type=int, default=15000, help="Per-property Z3 timeout in ms")
    p_vir.add_argument("--output", default=None, help="Optional path to write strict JSON report")
    p_vir.add_argument("--json", action="store_true", help="Print machine-readable strict JSON output")

    p_cir = sub.add_parser(
        "certify-ir",
        help="Certify safe post-patch IR: Stage B Z3 UNSAT -> Lean 4 structural model -> Lean.collectAxioms + nanoda_bin",
    )
    p_cir.add_argument("ir_file", help="Compiled IR file (.ptx, .ttir, .ttgir, .ll, .air, or .c)")
    p_cir.add_argument("--kernel", default=None, help="Target kernel name in IR file")
    p_cir.add_argument(
        "--property",
        "--prop",
        dest="property",
        required=True,
        help="Safety property to certify (e.g., NO_SILENT_SATURATION_CORRUPTION, NO_SHIFT_UB, NO_ZERO_DIV_OR_RCP_INF, NO_UNEXPECTED_INF)",
    )
    p_cir.add_argument("--bound", action="append", default=[], help="Input bound `node_id=lo,hi`")
    p_cir.add_argument("--allow-neginf", action="append", default=[], help="Allow -inf on input `node_id`")
    p_cir.add_argument(
        "--allow-raw-bit-nan",
        action="store_true",
        help="Disable finite-input contract on raw b16/b32/b64 loads feeding bitcast->float",
    )
    p_cir.add_argument("--out-dir", default=None, help="Directory to write emitted .lean file and ir_safety_certificate.json")
    p_cir.add_argument("--timeout-ms", type=int, default=15000, help="Z3 timeout in ms")
    p_cir.add_argument("--lean-timeout", type=int, default=120, help="Lean / nanoda timeout in seconds")
    p_cir.add_argument("--json", action="store_true", help="Print machine-readable strict JSON output")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(_normalize_negative_flag_args(raw_argv))

    if args.cmd == "scan-ir":
        from .certificate_bundle import parse_ir_file, scan_ir_module
        from .numir import NumModule

        try:
            mod = parse_ir_file(args.ir_file, arch=args.arch)
            if args.kernel:
                fn = mod.get_function(args.kernel)
                if fn is None:
                    raise ValueError(f"Kernel '{args.kernel}' not found in {args.ir_file}")
                mod = NumModule(
                    source_file=mod.source_file,
                    backend=mod.backend,
                    target_arch=mod.target_arch,
                    ir_sha256=mod.ir_sha256,
                    functions=(fn,),
                )
            scan_kwargs: Dict[str, Any] = dict(
                run_stage_b=not args.stage_a_only,
                smt_timeout_ms=args.timeout_ms,
                input_bounds=_parse_ir_bounds(args.bound),
                allow_neginf_inputs=tuple(args.allow_neginf),
                allow_raw_bit_nan=bool(args.allow_raw_bit_nan),
            )
            if args.property:
                scan_kwargs["properties"] = tuple(args.property)
            res = scan_ir_module(mod, **scan_kwargs)
        except Exception as exc:
            print(f"scan-ir error: {exc}", file=sys.stderr)
            return 3

        clean_res = _sanitize_json_obj(res)
        serialized = json.dumps(clean_res, ensure_ascii=False, indent=2, allow_nan=False)
        if args.output:
            out_p = Path(args.output)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(serialized + "\n", encoding="utf-8")
        if args.json:
            print(serialized)
        else:
            _print_human(clean_res, "scan-ir")
        return 2 if clean_res.get("sat_findings_count", 0) > 0 else 0

    if args.cmd == "scan-wheel":
        from .abstract_interp import run_stage_a
        from .certificate_bundle import _require_smt
        from .ptx_frontend import parse_ptx
        from .wheel_ptx_extractor import extract_ptx_from_target

        t0 = time.perf_counter()
        try:
            extracted = extract_ptx_from_target(
                args.artifact,
                max_kernels=args.max_kernels,
                name_filter=args.name_filter,
            )
            suspect_pairs = []
            stage_a_summaries = []
            for rec in extracted:
                mod = parse_ptx(rec.ptx_text, source_file=rec.source_artifact)
                for fn in mod.functions:
                    sa = run_stage_a(fn)
                    stage_a_summaries.append(
                        {
                            "kernel": rec.demangled_name,
                            "mangled": rec.name,
                            "arch": rec.arch,
                            "ptx_sha256": rec.ptx_sha256,
                            "status": sa.status,
                            "p0_alarms": sum(
                                1 for h in sa.hazards if h.severity_hint == "P0_FINITE_NORMAL_INPUT"
                            ),
                            "total_alarms": len(sa.hazards),
                            "elapsed_ms": round(sa.elapsed_ms, 3),
                        }
                    )
                    if sa.status in ("SUSPECT_CONES_FOUND", "UNMODELED_OPS_PRESENT"):
                        p0_cnt = sum(
                            1 for h in sa.hazards if h.severity_hint == "P0_FINITE_NORMAL_INPUT"
                        )
                        suspect_pairs.append((p0_cnt, len(sa.hazards), rec, fn))

            suspect_pairs.sort(key=lambda x: (-x[0], -x[1], x[2].name))
            smt_findings = []
            smt_checked = 0
            if not args.stage_a_only:
                _, smt_mod, wmin_mod = _require_smt()
                for _, _, rec, fn in suspect_pairs[: max(0, args.smt_top)]:
                    smt_checked += 1
                    for r in smt_mod.verify_function_all_properties(
                        fn,
                        properties=smt_mod.ALL_SAFETY_PROPERTIES,
                        timeout_ms=args.timeout_ms,
                    ):
                        if r.status == "SAT":
                            r = wmin_mod.minimize_witness(fn, r)
                            d = r.to_dict()
                            d["demangled_name"] = rec.demangled_name
                            d["arch"] = rec.arch
                            d["ptx_sha256"] = rec.ptx_sha256
                            smt_findings.append(d)

            res = {
                "schema_version": "fpcert_wheel_scan_v1",
                "artifact": args.artifact,
                "kernels_extracted": len(extracted),
                "stage_a_suspects": len(suspect_pairs),
                "stage_b_checked": smt_checked,
                "sat_findings_count": len(smt_findings),
                "p0_findings_count": sum(
                    1 for f in smt_findings if f["severity"] == "P0_FINITE_NORMAL_INPUT"
                ),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "findings": smt_findings,
                "stage_a_catalog": stage_a_summaries,
            }
        except Exception as exc:
            print(f"scan-wheel error: {exc}", file=sys.stderr)
            return 3

        clean_res = _sanitize_json_obj(res)
        serialized = json.dumps(clean_res, ensure_ascii=False, indent=2, allow_nan=False)
        if args.output:
            out_p = Path(args.output)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(serialized + "\n", encoding="utf-8")
        if args.json:
            print(serialized)
        else:
            _print_human(clean_res, "scan-wheel")
        return 2 if clean_res.get("p0_findings_count", 0) > 0 else 0

    if args.cmd == "verify-ir":
        from .certificate_bundle import parse_ir_file, verify_orig_vs_patched_ir

        try:
            mod_o = parse_ir_file(args.orig)
            mod_p = parse_ir_file(args.patched)
            fn_o = (
                mod_o.get_function(args.orig_kernel)
                if args.orig_kernel
                else (mod_o.functions[0] if mod_o.functions else None)
            )
            fn_p = (
                mod_p.get_function(args.patched_kernel)
                if args.patched_kernel
                else (mod_p.functions[0] if mod_p.functions else None)
            )
            if fn_o is None or fn_p is None:
                raise ValueError("Target function not found in original or patched IR")
            orig_ir_txt = (
                Path(args.orig).read_text(encoding="utf-8", errors="replace")
                if Path(args.orig).is_file()
                else None
            )
            patched_ir_txt = (
                Path(args.patched).read_text(encoding="utf-8", errors="replace")
                if Path(args.patched).is_file()
                else None
            )
            res = verify_orig_vs_patched_ir(
                fn_o,
                fn_p,
                property_name=args.property,
                input_bounds=_parse_ir_bounds(args.bound),
                allow_neginf_inputs=tuple(args.allow_neginf),
                smt_timeout_ms=args.timeout_ms,
                orig_ir_text=orig_ir_txt if fn_o.backend == "ptx" else None,
                patched_ir_text=patched_ir_txt if fn_p.backend == "ptx" else None,
                orig_ptxas_v=_load_opt_text(args.orig_ptxas_v),
                patched_ptxas_v=_load_opt_text(args.patched_ptxas_v),
                kernel_category=args.kernel_category,
                allow_raw_bit_nan=bool(args.allow_raw_bit_nan),
            )
        except Exception as exc:
            print(f"verify-ir error: {exc}", file=sys.stderr)
            return 3

        clean_res = _sanitize_json_obj(res)
        serialized = json.dumps(clean_res, ensure_ascii=False, indent=2, allow_nan=False)
        if args.output:
            out_p = Path(args.output)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(serialized + "\n", encoding="utf-8")
        if args.json:
            print(serialized)
        else:
            _print_human(clean_res, "verify-ir")
        return 0 if clean_res.get("verdict") == "PATCH_VERIFIED_FIX" else 2

    if args.cmd == "certify-ir":
        from .certificate_bundle import build_certificate_bundle, parse_ir_file

        try:
            mod = parse_ir_file(args.ir_file)
            fn = (
                mod.get_function(args.kernel)
                if args.kernel
                else (mod.functions[0] if mod.functions else None)
            )
            if fn is None:
                if args.kernel:
                    raise ValueError(f"Kernel '{args.kernel}' not found in {args.ir_file}")
                raise ValueError(f"No functions found in {args.ir_file}")
            res = build_certificate_bundle(
                fn,
                property_name=args.property,
                source_ir_path=args.ir_file,
                input_bounds=_parse_ir_bounds(args.bound),
                allow_neginf_inputs=tuple(args.allow_neginf),
                smt_timeout_ms=args.timeout_ms,
                lean_timeout_s=args.lean_timeout,
                out_dir=args.out_dir,
                allow_raw_bit_nan=bool(args.allow_raw_bit_nan),
            )
        except Exception as exc:
            print(f"certify-ir error: {exc}", file=sys.stderr)
            return 3

        clean_res = _sanitize_json_obj(res)
        serialized = json.dumps(clean_res, ensure_ascii=False, indent=2, allow_nan=False)
        if args.json:
            print(serialized)
        else:
            _print_human(clean_res, "certify-ir")
        return 0 if clean_res.get("certified") else 2

    return 4


if __name__ == "__main__":
    raise SystemExit(main())
