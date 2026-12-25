"""Self-Contained IR Safety Certificate Bundle & Alive2-Style Differential Verifier (v3.0).

Provides:
  1. `parse_ir_file(path)` — auto-detects `.ptx`, `.ttir`/`.ttgir`/`.mlir`, `.ll`/`.air`,
     or `.c`/`.cpp` (compiles via `clang -S -emit-llvm -O2`) and returns a `NumModule`.
  2. `verify_orig_vs_patched_ir(orig_fn, patched_fn, ...)` — "Alive2 for AI Kernels":
     proves `orig_fn` violates a safety property (`SAT` with minimized concrete witness),
     proves `patched_fn` satisfies it (`UNSAT`), and verifies equivalence on clean inputs.
  3. `build_certificate_bundle(...)` — generates a deterministic `ir_safety_certificate.json`
     combining IR SHA-256, Stage A summary, Stage B Z3 `UNSAT` proof metadata, generated
     Lean 4 source + SHA-256, `Lean.collectAxioms` audit, and real `nanoda_bin` verification.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

from .abstract_interp import run_stage_a
from .hw_semantics import HW_SEMANTICS_VERSION
from .llvm_frontend import parse_llvm_ir
from .numir import NumFunction, NumModule, NumNode, NumOp
from .ptx_frontend import parse_ptx
from .register_pressure import analyze_register_pressure, is_hot_attention_or_gemm_kernel
from .triton_frontend import parse_triton_mlir

if TYPE_CHECKING:
    from .smt_encoder import SMTCheckResult

ALL_SAFETY_PROPERTIES: Tuple[str, ...] = (
    "NO_UNEXPECTED_NAN",
    "NO_ZERO_DIV_OR_RCP_INF",
    "NO_SILENT_SATURATION_CORRUPTION",
    "NO_SHIFT_UB",
    "NO_CATASTROPHIC_CANCELLATION",
)
OPTIONAL_SAFETY_PROPERTIES: Tuple[str, ...] = (
    "NO_UNEXPECTED_INF",
)
ALL_KNOWN_SAFETY_PROPERTIES: Tuple[str, ...] = ALL_SAFETY_PROPERTIES + OPTIONAL_SAFETY_PROPERTIES


def _require_smt():
    try:
        import z3
        from . import smt_encoder, witness_minimizer
    except ImportError as exc:
        raise ImportError(
            "Stage B SMT verification requires optional dependencies. "
            "Install with: pip install 'fpcert[smt]'"
        ) from exc
    return z3, smt_encoder, witness_minimizer


def _require_lean_emitter():
    from . import lean_cert_emitter
    return lean_cert_emitter


def _canonical_load_identity(node: NumNode) -> Optional[Tuple[str, str]]:
    """Extract canonical memory-input provenance `(addr_provenance, dtype)` for a LOAD node (R1).

    ONLY trusts resolved declared `.entry` kernel-parameter provenance (`space:param#idx:type@off:byte_off`,
    attached by the frontend after walking `ld.param` -> `cvta`/`mov` -> constant `add`/`sub` and failing
    closed across scopes `{`/`}`, `.reg` shadowing, labels, calls, `st.param`, predicated writes, and
    dynamic address arithmetic). NEVER matches on virtual-register names (`%rd1`) or MLIR SSA numbers (`%N`).
    """
    prov = node.meta_dict().get("addr_provenance")
    if prov:
        return (prov, node.dtype.value)
    return None


def _match_differential_inferred_loads(
    orig_fn: NumFunction,
    patched_fn: NumFunction,
    orig_inferred: Dict[str, str],
    patched_inferred: Dict[str, str],
    allow_raw_bit_nan: bool,
) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, str], str]:
    """Match inferred bit-loads between `orig_fn` and `patched_fn` by canonical parameter provenance (R1).

    Returns `(shared_orig_map, shared_patched_map, orig_to_patched_input_id, match_mode)`.
    Fail-closed guarantees:
    1) Residual 1b: Both functions MUST be `.entry` kernels with identical non-empty declared parameter
       signatures (`count, order, type`) before canonical provenance matching is allowed!
    2) If ANY inferred load lacks unbroken kernel-parameter provenance or is ambiguous/duplicated,
       returns `({}, {}, ...)` so BOTH sides are verified completely unconstrained!
    """
    o_nmap = orig_fn.node_map()
    p_nmap = patched_fn.node_map()
    o_meta = dict(orig_fn.meta)
    p_meta = dict(patched_fn.meta)
    param_sigs_match = bool(
        o_meta.get("is_entry") == "1"
        and p_meta.get("is_entry") == "1"
        and o_meta.get("entry_param_sig")
        and o_meta.get("entry_param_sig") == p_meta.get("entry_param_sig")
    )

    # Build canonical identity map across ALL LOAD/INPUT nodes (for both domain intersection AND witness replay!)
    o_in_nodes = [n for n in orig_fn.nodes if n.op in (NumOp.INPUT, NumOp.LOAD)]
    p_in_nodes = [n for n in patched_fn.nodes if n.op in (NumOp.INPUT, NumOp.LOAD)]

    o_key_to_ids: Dict[Tuple[str, str], List[str]] = {}
    p_key_to_ids: Dict[Tuple[str, str], List[str]] = {}
    if param_sigs_match:
        for n in o_in_nodes:
            k = _canonical_load_identity(n)
            if k is not None:
                o_key_to_ids.setdefault(k, []).append(n.id)
        for n in p_in_nodes:
            k = _canonical_load_identity(n)
            if k is not None:
                p_key_to_ids.setdefault(k, []).append(n.id)

    orig_to_patched: Dict[str, str] = {}
    # 1) Unique canonical parameter-provenance matches (ONLY when entry parameter signatures match!)
    if param_sigs_match:
        for k, o_ids in o_key_to_ids.items():
            p_ids = p_key_to_ids.get(k)
            if p_ids and len(o_ids) == 1 and len(p_ids) == 1:
                orig_to_patched[o_ids[0]] = p_ids[0]
    # 2) Exact identical non-LOAD input signatures when both functions have matching non-LOAD inputs
    o_nonload = [(n.id, n.dtype) for n in o_in_nodes if n.op == NumOp.INPUT]
    p_nonload = [(n.id, n.dtype) for n in p_in_nodes if n.op == NumOp.INPUT]
    if o_nonload == p_nonload:
        for nid, _ in o_nonload:
            orig_to_patched[nid] = nid

    if allow_raw_bit_nan or not orig_inferred or not patched_inferred:
        return {}, {}, orig_to_patched, ("disabled_allow_raw_bit_nan" if allow_raw_bit_nan else "empty")

    # Try canonical provenance matching for every inferred load in orig_inferred & patched_inferred:
    all_canon_ok = param_sigs_match
    if all_canon_ok:
        for nid in orig_inferred:
            nd = o_nmap.get(nid)
            k = _canonical_load_identity(nd) if nd is not None else None
            if k is None or len(o_key_to_ids.get(k, ())) != 1:
                all_canon_ok = False
                break
    if all_canon_ok:
        for nid in patched_inferred:
            nd = p_nmap.get(nid)
            k = _canonical_load_identity(nd) if nd is not None else None
            if k is None or len(p_key_to_ids.get(k, ())) != 1:
                all_canon_ok = False
                break

    if all_canon_ok:
        sh_o: Dict[str, str] = {}
        sh_p: Dict[str, str] = {}
        for o_id, o_tag in orig_inferred.items():
            p_id = orig_to_patched.get(o_id)
            if p_id is not None and patched_inferred.get(p_id) == o_tag:
                sh_o[o_id] = o_tag
                sh_p[p_id] = o_tag
        return sh_o, sh_p, orig_to_patched, "canonical_address_identity"

    # Synthetic NumIR without `raw_inst`: ONLY allow ID matching when ALL input/load IDs & dtypes
    # are strictly identical in order AND have no raw_inst reordering!
    o_sig = [(n.id, n.op, n.dtype, n.raw_inst) for n in o_in_nodes]
    p_sig = [(n.id, n.op, n.dtype, n.raw_inst) for n in p_in_nodes]
    if o_sig == p_sig and all(not r for _, _, _, r in o_sig):
        for nid, _, _, _ in o_sig:
            orig_to_patched[nid] = nid
        sh = {k: v for k, v in orig_inferred.items() if patched_inferred.get(k) == v}
        return dict(sh), dict(sh), orig_to_patched, "exact_synthetic_signature"

    # Fail closed: ambiguous or renumbered loads -> BOTH sides verified unconstrained!
    return {}, {}, orig_to_patched, "ambiguous_fail_closed_empty"


def _replay_orig_witness_violates_patched(
    patched_fn: NumFunction,
    property_name: str,
    orig_result: SMTCheckResult,
    orig_to_patched: Dict[str, str],
) -> bool:
    """R1: Concretely replay an orig SAT witness on `patched_fn` (mapped by canonical input identity).

    Returns True if `patched_fn` STILL violates `property_name` on the mapped witness.
    """
    if orig_result.status != "SAT" or not orig_result.witness_inputs:
        return False
    p_inputs: Dict[str, Any] = {}
    for o_id, val in orig_result.witness_inputs.items():
        p_id = orig_to_patched.get(o_id)
        if p_id is not None:
            p_inputs[p_id] = val
    if not p_inputs:
        return False
    _, _smt, _ = _require_smt()
    c_env, c_events = _smt.eval_concrete_ieee(patched_fn, p_inputs)
    if property_name == "NO_UNEXPECTED_NAN":
        out_ids = list(patched_fn.outputs) if patched_fn.outputs else ([patched_fn.nodes[-1].id] if patched_fn.nodes else [])
        return any(isinstance(c_env.get(oid), float) and math.isnan(c_env.get(oid)) for oid in out_ids)
    if property_name == "NO_UNEXPECTED_INF":
        out_ids = list(patched_fn.outputs) if patched_fn.outputs else ([patched_fn.nodes[-1].id] if patched_fn.nodes else [])
        return any(isinstance(c_env.get(oid), float) and math.isinf(c_env.get(oid)) for oid in out_ids)
    if property_name == "NO_SILENT_SATURATION_CORRUPTION":
        return any(e["kind"] == "SILENT_SATURATION_CORRUPTION" for e in c_events)
    if property_name == "NO_ZERO_DIV_OR_RCP_INF":
        p_nmap = patched_fn.node_map()
        p_out_set = set(patched_fn.outputs) if patched_fn.outputs else (
            {patched_fn.nodes[-1].id} if patched_fn.nodes else set()
        )
        for ev in c_events:
            if ev.get("kind") != "ZERO_DIV_OR_RCP_INF":
                continue
            nid = ev.get("node_id")
            nd = p_nmap.get(nid) if nid is not None else None
            if nd is None:
                return True
            if nd.op == NumOp.IDIV and patched_fn.backend != "ptx":
                return True
            users = [u for u in patched_fn.nodes if nid in u.args]
            if (nid in p_out_set) or (len(users) == 0):
                return True
            for user in users:
                if (
                    user.op == NumOp.SELECT
                    and len(user.args) >= 3
                    and user.args[0] != nid
                    and ((user.args[1] == nid) ^ (user.args[2] == nid))
                ):
                    # Check whether this SELECT's path_preds are active and the arm selecting `nid` is taken.
                    u_active = True
                    for g in user.path_preds:
                        gv = c_env.get(g.pred_id)
                        if gv is not None and bool(gv) != g.expected_truth:
                            u_active = False
                            break
                    if not u_active:
                        continue
                    c_val = bool(c_env.get(user.args[0]))
                    arm_taken = c_val if user.args[1] == nid else (not c_val)
                    if arm_taken:
                        return True
                else:
                    return True
        return False
    if property_name == "NO_SHIFT_UB":
        return any(e["kind"] == "SHIFT_UB" for e in c_events)
    return False


def _sanitize_strict_json(obj: Any) -> Any:
    """Convert non-finite floats (`NaN`, `±Inf`) to strings so strict `allow_nan=False` JSON never fails."""
    if isinstance(obj, float):
        if math.isnan(obj):
            return "nan"
        if math.isinf(obj):
            return "inf" if obj > 0 else "-inf"
        return obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_strict_json(v) for v in obj]
    return obj


def parse_ir_file(path: str, arch: Optional[str] = None) -> NumModule:
    """Auto-detect and parse `.ptx`, `.ttir`/`.ttgir`/`.mlir`, `.ll`/`.air`, or `.c` into `NumModule`."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"IR file not found: {path}")
    suf = p.suffix.lower()
    text = p.read_text(encoding="utf-8", errors="replace")

    if suf == ".ptx" or (".version " in text[:400] and ".target " in text[:400]):
        return parse_ptx(text, source_file=str(p))
    if suf in (".ttir", ".ttgir", ".mlir") or ("tt.func" in text[:1200] or "arith." in text[:1200]):
        return parse_triton_mlir(text, source_file=str(p))
    if suf in (".ll", ".air") or ("define " in text[:2000] and "target " in text[:2000]):
        return parse_llvm_ir(text, source_file=str(p))
    if suf in (".c", ".cpp", ".cc"):
        clang = shutil.which("clang")
        if not clang:
            raise RuntimeError("clang is required to emit LLVM IR from C/C++ source")
        with tempfile.TemporaryDirectory(prefix="fpcert_clang_ll_") as td:
            ll_p = os.path.join(td, "out.ll")
            cmd = [clang, "-S", "-emit-llvm", "-O2", str(p), "-o", ll_p]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if proc.returncode != 0:
                raise RuntimeError(f"clang -emit-llvm failed: {proc.stderr[:800]}")
            return parse_llvm_ir(Path(ll_p).read_text(encoding="utf-8"), source_file=str(p))
    # Fallback heuristic
    if "define " in text:
        return parse_llvm_ir(text, source_file=str(p))
    raise ValueError(f"Unsupported IR file format: {path}")


def scan_ir_module(
    mod: NumModule,
    properties: Sequence[str] = ALL_SAFETY_PROPERTIES,
    run_stage_b: bool = True,
    smt_timeout_ms: int = 15000,
    input_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    allow_neginf_inputs: Optional[Sequence[str]] = None,
    allow_raw_bit_nan: bool = False,
) -> Dict[str, Any]:
    """Run Stage A (fast abstract interp) + Stage B (Z3 + MPFR + minimizer) on all functions in a `NumModule`."""
    severity_rank = {
        "P0_FINITE_NORMAL_INPUT": 0,
        "P0_ALLOWED_NEGINF_MASK": 0,
        "P1_EXTREME_FINITE_OR_SUBNORMAL": 1,
        "P2_CALLER_CONTRACT_VIOLATION": 2,
        "SAFE": 3,
    }
    fn_reports: List[Dict[str, Any]] = []
    findings: List[Dict[str, Any]] = []

    z3_ver = "not_used_stage_a_only"
    if run_stage_b:
        _z3, _smt, _wmin = _require_smt()
        z3_ver = _z3.get_version_string()
        verify_function_all_properties = _smt.verify_function_all_properties
        minimize_witness = _wmin.minimize_witness

    for fn in mod.functions:
        stage_a = run_stage_a(fn, input_bounds=input_bounds)
        smt_results: List[Dict[str, Any]] = []
        if run_stage_b:
            raw_results = verify_function_all_properties(
                fn,
                properties=properties,
                timeout_ms=smt_timeout_ms,
                input_bounds=input_bounds,
                allow_neginf_inputs=allow_neginf_inputs,
                allow_raw_bit_nan=allow_raw_bit_nan,
            )
            for r in raw_results:
                if r.status == "SAT":
                    r = minimize_witness(
                        fn, r, input_bounds=input_bounds, allow_neginf_inputs=allow_neginf_inputs
                    )
                    findings.append(r.to_dict())
                smt_results.append(r.to_dict())

        fn_reports.append({
            "function_name": fn.name,
            "backend": fn.backend,
            "arch": fn.target_arch,
            "node_count": len(fn.nodes),
            "ir_sha256": fn.canonical_sha256(),
            "stage_a": stage_a.to_dict(),
            "stage_b": smt_results,
        })

    findings.sort(key=lambda x: (severity_rank.get(x["severity"], 9), x["function_name"], x["property_name"]))
    return {
        "schema_version": "fpcert_ir_scan_v1",
        "hw_semantics_version": HW_SEMANTICS_VERSION,
        "z3_version": z3_ver,
        "source_file": mod.source_file,
        "backend": mod.backend,
        "arch": mod.target_arch,
        "allow_raw_bit_nan": allow_raw_bit_nan,
        "functions_scanned": len(mod.functions),
        "sat_findings_count": len(findings),
        "p0_findings_count": sum(1 for f in findings if str(f["severity"]).startswith("P0_")),
        "findings": findings,
        "functions": fn_reports,
    }


def verify_orig_vs_patched_ir(
    orig_fn: NumFunction,
    patched_fn: NumFunction,
    property_name: Optional[str] = None,
    input_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    allow_neginf_inputs: Optional[Sequence[str]] = None,
    clean_equiv_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    equiv_abs_tol: float = 1e-4,
    smt_timeout_ms: int = 15000,
    orig_ir_text: Optional[str] = None,
    patched_ir_text: Optional[str] = None,
    orig_ptxas_v: Optional[str] = None,
    patched_ptxas_v: Optional[str] = None,
    kernel_category: Optional[str] = None,
    allow_raw_bit_nan: bool = False,
) -> Dict[str, Any]:
    """Alive2-style differential verification: proves `orig` fails (`SAT`) and `patched` is safe (`UNSAT`).

    Soundness invariants (B1 / R1):
    - BOTH `orig_fn` and `patched_fn` are verified under the EXACT SAME canonical input-identity
      intersection of inferred float-bit loads (failing closed to `{}` on any unmatched/ambiguous
      or renumbered load, or when `allow_raw_bit_nan=True`).
    - Every orig `SAT` witness is additionally replayed concretely on `patched_fn` (mapped by
      canonical input identity); if `patched_fn` still violates, `PATCH_VERIFIED_FIX` is REFUSED!
    """
    _z3, _smt, _wmin = _require_smt()
    _infer_float_bit_load_types = _smt._infer_float_bit_load_types
    verify_property_smt = _smt.verify_property_smt
    verify_cross_backend_equivalence = _smt.verify_cross_backend_equivalence
    minimize_witness = _wmin.minimize_witness
    props = (property_name,) if property_name else ALL_SAFETY_PROPERTIES
    orig_results: List[SMTCheckResult] = []
    patched_results: List[SMTCheckResult] = []
    fixed_properties: List[Dict[str, Any]] = []
    regressions: List[Dict[str, Any]] = []
    replay_contradictions: List[Dict[str, Any]] = []

    orig_inferred_loads = {} if orig_fn.is_sliced else _infer_float_bit_load_types(orig_fn)
    patched_inferred_loads = {} if patched_fn.is_sliced else _infer_float_bit_load_types(patched_fn)
    shared_orig_loads, shared_patched_loads, orig_to_patched, match_mode = _match_differential_inferred_loads(
        orig_fn,
        patched_fn,
        orig_inferred_loads,
        patched_inferred_loads,
        allow_raw_bit_nan=allow_raw_bit_nan,
    )

    for prop in props:
        r_o = verify_property_smt(
            orig_fn,
            prop,
            timeout_ms=smt_timeout_ms,
            input_bounds=input_bounds,
            allow_neginf_inputs=allow_neginf_inputs,
            allow_raw_bit_nan=allow_raw_bit_nan,
            _pre_slice_inferred_finite_loads=shared_orig_loads,
            _pre_slice_raw_bit_layouts=orig_inferred_loads,
        )
        if r_o.status == "SAT":
            r_o = minimize_witness(orig_fn, r_o, input_bounds=input_bounds, allow_neginf_inputs=allow_neginf_inputs)
        r_p = verify_property_smt(
            patched_fn,
            prop,
            timeout_ms=smt_timeout_ms,
            input_bounds=input_bounds,
            allow_neginf_inputs=allow_neginf_inputs,
            allow_raw_bit_nan=allow_raw_bit_nan,
            _pre_slice_inferred_finite_loads=shared_patched_loads,
            _pre_slice_raw_bit_layouts=patched_inferred_loads,
        )
        if r_p.status == "SAT":
            r_p = minimize_witness(patched_fn, r_p, input_bounds=input_bounds, allow_neginf_inputs=allow_neginf_inputs)
        orig_results.append(r_o)
        patched_results.append(r_p)

        if r_o.status == "SAT" and r_p.status == "UNSAT":
            if _replay_orig_witness_violates_patched(patched_fn, prop, r_o, orig_to_patched):
                replay_contradictions.append({
                    "property": prop,
                    "orig_witness": r_o.witness_inputs,
                    "reason": "patched_still_violates_replayed_orig_witness",
                })
            else:
                fixed_properties.append({
                    "property": prop,
                    "orig_witness": r_o.witness_inputs,
                    "orig_witness_hex": r_o.witness_hex,
                    "orig_severity": r_o.severity,
                    "patched_status": "UNSAT",
                })
        elif r_o.status == "UNSAT" and r_p.status == "SAT":
            regressions.append({
                "property": prop,
                "patched_witness": r_p.witness_inputs,
                "patched_severity": r_p.severity,
            })

    clean_equiv: Optional[Dict[str, Any]] = None
    if clean_equiv_bounds is not None:
        eq_res = verify_cross_backend_equivalence(
            orig_fn, patched_fn, abs_tol=equiv_abs_tol,
            timeout_ms=smt_timeout_ms, input_bounds=clean_equiv_bounds,
        )
        clean_equiv = eq_res.to_dict()

    # Objective register-pressure check (mlx#5216 lesson): extract PTX `.reg` declarations and optional `ptxas -v`.
    # B7(a): ALWAYS run on hot attention/GEMM kernels even for non-PTX backends so unmeasured hot kernels
    # explicitly emit `REGISTER_PRESSURE_UNVERIFIED` instead of silently failing open!
    eff_orig_ptx = orig_ir_text
    eff_patched_ptx = patched_ir_text
    if orig_fn.backend == "ptx" and eff_orig_ptx is None and orig_fn.source_file and os.path.isfile(orig_fn.source_file):
        eff_orig_ptx = Path(orig_fn.source_file).read_text(encoding="utf-8", errors="replace")
    if patched_fn.backend == "ptx" and eff_patched_ptx is None and patched_fn.source_file and os.path.isfile(patched_fn.source_file):
        eff_patched_ptx = Path(patched_fn.source_file).read_text(encoding="utf-8", errors="replace")

    is_hot_kernel = (
        is_hot_attention_or_gemm_kernel(
            function_name=patched_fn.name,
            source_hint=patched_fn.source_file,
            kernel_category=kernel_category,
        )
        or is_hot_attention_or_gemm_kernel(
            function_name=orig_fn.name,
            source_hint=orig_fn.source_file,
            kernel_category=kernel_category,
        )
    )
    register_pressure: Optional[Dict[str, Any]] = None
    if (
        is_hot_kernel
        or orig_fn.backend == "ptx"
        or patched_fn.backend == "ptx"
        or (eff_orig_ptx and eff_patched_ptx)
        or (orig_ptxas_v or patched_ptxas_v)
    ):
        register_pressure = analyze_register_pressure(
            orig_ptx_text=eff_orig_ptx,
            patched_ptx_text=eff_patched_ptx,
            orig_function=orig_fn.name,
            patched_function=patched_fn.name,
            orig_ptxas_v=orig_ptxas_v,
            patched_ptxas_v=patched_ptxas_v,
            kernel_category=kernel_category,
            source_hint=patched_fn.source_file or orig_fn.source_file,
        )

    warnings: List[str] = []
    if register_pressure:
        for fl in register_pressure.get("flags") or []:
            if fl not in warnings:
                warnings.append(fl)

    all_patched_safe = all(r.status == "UNSAT" for r in patched_results) and not replay_contradictions
    verdict = (
        "PATCH_VERIFIED_FIX"
        if (fixed_properties and all_patched_safe and not regressions)
        else ("REGRESSION_DETECTED" if regressions else ("NO_BUG_IN_ORIG" if all_patched_safe else "INCOMPLETE_OR_STILL_UNSAFE"))
    )

    return {
        "schema_version": "fpcert_verify_ir_v1",
        "verdict": verdict,
        "warnings": warnings,
        "allow_raw_bit_nan": allow_raw_bit_nan,
        "orig_inferred_finite_bit_loads": orig_inferred_loads,
        "patched_inferred_finite_bit_loads": patched_inferred_loads,
        "differential_shared_finite_bit_loads": shared_orig_loads,
        "differential_shared_patched_finite_bit_loads": shared_patched_loads,
        "differential_load_match_mode": match_mode,
        "replay_contradictions": replay_contradictions,
        "orig_function": orig_fn.name,
        "orig_ir_sha256": orig_fn.canonical_sha256(),
        "patched_function": patched_fn.name,
        "patched_ir_sha256": patched_fn.canonical_sha256(),
        "fixed_properties": fixed_properties,
        "regressions": regressions,
        "clean_domain_equivalence": clean_equiv,
        "register_pressure": register_pressure,
        "orig_results": [r.to_dict() for r in orig_results],
        "patched_results": [r.to_dict() for r in patched_results],
    }


def build_certificate_bundle(
    fn: NumFunction,
    property_name: str,
    source_ir_path: Optional[str] = None,
    input_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    allow_neginf_inputs: Optional[Sequence[str]] = None,
    smt_timeout_ms: int = 15000,
    lean_timeout_s: int = 120,
    out_dir: Optional[str] = None,
    allow_raw_bit_nan: bool = False,
) -> Dict[str, Any]:
    """Run full Stage A + Stage B + Stage C certification and emit strict `ir_safety_certificate.json`."""
    stage_a = run_stage_a(fn, input_bounds=input_bounds)

    lean_save: Optional[str] = None
    _z3, _, _ = _require_smt()
    _le = _require_lean_emitter()
    CERTIFICATION_SCOPE = _le.CERTIFICATION_SCOPE
    HARD_PERMITTED_AXIOMS = _le.HARD_PERMITTED_AXIOMS
    LEAN_MODEL_BINDING_NOTE = _le.LEAN_MODEL_BINDING_NOTE
    _sanitize_ident = _le._sanitize_ident
    certify_numir_function = _le.certify_numir_function
    if out_dir:
        out_p = Path(out_dir).resolve()
        out_p.mkdir(parents=True, exist_ok=True)
        safe_fn = _sanitize_ident(fn.name)
        safe_prop = _sanitize_ident(property_name)
        candidate = (out_p / f"{safe_fn}_{safe_prop}.lean").resolve()
        if candidate.parent != out_p:
            raise ValueError(f"Refusing path traversal in Lean certificate path: {candidate}")
        lean_save = str(candidate)

    smt_res, lean_outcome = certify_numir_function(
        fn,
        property_name=property_name,
        input_bounds=input_bounds,
        allow_neginf_inputs=allow_neginf_inputs,
        smt_timeout_ms=smt_timeout_ms,
        lean_timeout_s=lean_timeout_s,
        save_lean_path=lean_save,
        allow_raw_bit_nan=allow_raw_bit_nan,
    )

    source_file_sha256 = None
    if source_ir_path and os.path.isfile(source_ir_path):
        source_file_sha256 = hashlib.sha256(Path(source_ir_path).read_bytes()).hexdigest()

    bundle: Dict[str, Any] = {
        "schema_version": "fpcert_ir_safety_certificate_v1",
        "certification_scope": CERTIFICATION_SCOPE,
        "lean_model_binding_note": LEAN_MODEL_BINDING_NOTE,
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hw_semantics_version": HW_SEMANTICS_VERSION,
        "z3_version": _z3.get_version_string(),
        "permitted_axioms": sorted(HARD_PERMITTED_AXIOMS),
        "stage_b_assumptions": {
            "input_bounds": {k: [float(v[0]), float(v[1])] for k, v in (input_bounds or {}).items()},
            "allow_neginf_inputs": list(allow_neginf_inputs or ()),
            "allow_raw_bit_nan": bool((smt_res.details or {}).get("allow_raw_bit_nan", allow_raw_bit_nan)),
            "inferred_finite_bit_loads": dict((smt_res.details or {}).get("inferred_finite_bit_loads") or {}),
        },
        "trusted_computing_base": [
            "fpcert IR frontends (PTX / Triton MLIR / LLVM IR -> NumIR)",
            "Stage A abstract interpretation and backward cone slicer",
            "Stage B Z3 QF_FP/QF_BV solver",
            "Python structural def-use guard extractor -> Lean 4 model emission",
            "Lean 4 kernel + lean4export + independent nanoda_bin typechecker",
        ],
        "target": {
            "function_name": fn.name,
            "backend": fn.backend,
            "arch": fn.target_arch,
            "source_ir_path": source_ir_path,
            "source_file_sha256": source_file_sha256,
            "numir_canonical_sha256": fn.canonical_sha256(),
            "property_name": property_name,
        },
        "stage_a": stage_a.to_dict(),
        "stage_b_smt": smt_res.to_dict(),
        "stage_c_lean_nanoda": lean_outcome.to_dict() if lean_outcome is not None else None,
        "certified": bool(smt_res.status == "UNSAT" and lean_outcome is not None and lean_outcome.verified),
    }

    clean_bundle = _sanitize_strict_json(bundle)
    if out_dir:
        out_p = Path(out_dir).resolve()
        out_p.mkdir(parents=True, exist_ok=True)
        cert_json = out_p / "ir_safety_certificate.json"
        if lean_save and os.path.isfile(lean_save):
            clean_bundle["lean_file_path"] = lean_save
        clean_bundle["certificate_json_path"] = str(cert_json)
        cert_json.write_text(
            json.dumps(clean_bundle, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    return clean_bundle
