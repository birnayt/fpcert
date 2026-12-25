"""Witness Minimizer & Automatic P0/P1/P2 Classifier for Stage B SMT Models (v3.0).

Converts raw Z3 `SAT` models into clean, human-readable, bit-exact hex counterexamples
(preferring simple canonical values like `0.0`, `-17.0`, `-10.0`, `1.0`, powers of 2,
or `32` for 32-bit shift UB) via concrete IEEE-754 + MPFR-200 confirmation, and
produces final `P0_FINITE_NORMAL_INPUT` / `P1_EXTREME_FINITE_OR_SUBNORMAL` /
`P2_CALLER_CONTRACT_VIOLATION` classification.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import gmpy2

from .numir import NumFunction, NumOp, NumType
from .smt_encoder import (
    SMTCheckResult,
    _confirm_cancellation_concrete,
    _decode_raw_bit_float_lanes,
    _infer_float_bit_load_types,
    classify_witness_severity,
    eval_concrete_ieee,
    eval_mpfr200,
    float_to_hex,
)

_CLEAN_FLOAT_CANDIDATES: Tuple[float, ...] = (
    0.0, 1.0, -1.0, 2.0, -2.0, -6.0, -8.0, -10.0, -17.0, -20.0, -30.0, -250.0,
    0.5, -0.5, 4.0, -4.0, 16.0, 100.0, 1e-4, -1e-4, float("-inf"),
)

_CLEAN_INT_CANDIDATES: Tuple[int, ...] = (
    0, 1, 32, 64, -1, 31, 33, 63, 65, 16, 8,
)


def _still_violates(
    fn: NumFunction,
    property_name: str,
    candidate_inputs: Dict[str, Any],
    cancel_rel_tol: float = 1e-2,
    phi_choices: Optional[Dict[str, int]] = None,
    observed_out_id: Optional[str] = None,
    target_node_id: Optional[str] = None,
) -> Tuple[bool, Any, Optional[str], Optional[float]]:
    nmap = fn.node_map()
    out_id = observed_out_id or (fn.outputs[0] if fn.outputs else fn.nodes[-1].id)
    c_env, c_events = eval_concrete_ieee(fn, candidate_inputs, phi_choices=phi_choices)
    obs = c_env.get(out_id)

    # Preserve path-guard reachability of the target/observed output node during minimization
    # (prevents relaxing e.g. kernel length N to 0 when `idx < N` guards the failing store).
    chk_node = nmap.get(target_node_id or out_id) or nmap.get(out_id)
    if chk_node is not None and chk_node.path_preds:
        for pg in chk_node.path_preds:
            gv = c_env.get(pg.pred_id)
            if gv is not None and bool(gv) != pg.expected_truth:
                return False, obs, None, None

    if property_name == "NO_UNEXPECTED_NAN":
        ok = isinstance(obs, float) and math.isnan(obs)
        return ok, obs, None, None
    if property_name == "NO_UNEXPECTED_INF":
        ok = isinstance(obs, float) and math.isinf(obs)
        return ok, obs, None, None
    if property_name == "NO_SILENT_SATURATION_CORRUPTION":
        ok = any(
            e["kind"] == "SILENT_SATURATION_CORRUPTION"
            and (target_node_id is None or e.get("node_id") == target_node_id)
            for e in c_events
        )
        return ok, obs, None, None
    if property_name == "NO_ZERO_DIV_OR_RCP_INF":
        ok = any(
            e["kind"] == "ZERO_DIV_OR_RCP_INF"
            and (target_node_id is None or e.get("node_id") == target_node_id)
            for e in c_events
        )
        return ok, obs, None, None
    if property_name == "NO_SHIFT_UB":
        ok = any(
            e["kind"] == "SHIFT_UB"
            and (target_node_id is None or e.get("node_id") == target_node_id)
            for e in c_events
        )
        return ok, obs, None, None
    if property_name == "NO_CATASTROPHIC_CANCELLATION":
        m_env = eval_mpfr200(fn, candidate_inputs, phi_choices=phi_choices)
        eff_target = target_node_id or out_id
        cand_outs = [observed_out_id] if observed_out_id else (list(fn.outputs) if fn.outputs else [eff_target])
        ok, _obs_oid, c_obs, mref, mrel = _confirm_cancellation_concrete(
            fn=fn,
            nmap=nmap,
            c_env=c_env,
            m_env=m_env,
            target_id=eff_target,
            out_ids=cand_outs,
            cancel_rel_tol=cancel_rel_tol,
        )
        return ok, c_obs, mref, mrel
    return False, obs, None, None


_E2M1_VALID_VALUES = frozenset((0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0, 6.0, -6.0))


def _in_bounds(
    val: Any,
    bounds: Optional[Tuple[float, float]],
    allow_neginf: bool,
    dtype: NumType = NumType.F32,
    raw_bit_layout: Optional[str] = None,
) -> bool:
    if isinstance(val, int) and not isinstance(val, bool):
        if dtype == NumType.I1 and val not in (0, 1):
            return False
        if raw_bit_layout:
            # Preserve the inferred finite float-bit domain during minimization (never step to -1 = 0xFFFFFFFF NaN!)
            for fv_lane in _decode_raw_bit_float_lanes(val, raw_bit_layout):
                if math.isnan(fv_lane) or math.isinf(fv_lane):
                    return False
        if bounds is None:
            return True
        return bounds[0] <= val <= bounds[1]
    fv = float(val)
    if math.isnan(fv):
        return False
    if math.isinf(fv):
        return fv < 0 and allow_neginf
    # Respect exact narrow-format representable value domains (E8M0 = exact powers of 2, E2M1 = 15 code points!)
    if dtype == NumType.E8M0:
        if not (2.0**-127 <= fv <= 2.0**127):
            return False
        m, _e = math.frexp(fv)
        if m != 0.5:
            return False
    if dtype == NumType.FP8_E4M3FN and abs(fv) > 448.0:
        return False
    if dtype == NumType.FP8_E4M3FNUZ and abs(fv) > 240.0:
        return False
    if dtype == NumType.FP4_E2M1 and fv not in _E2M1_VALID_VALUES:
        return False
    if bounds is None:
        return True
    lo, hi = bounds
    return lo <= fv <= hi


def minimize_witness(
    fn: NumFunction,
    result: SMTCheckResult,
    input_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    allow_neginf_inputs: Optional[Sequence[str]] = None,
    cancel_rel_tol: float = 1e-2,
) -> SMTCheckResult:
    """Lexicographically simplify a `SAT` witness to clean canonical values while preserving violation."""
    if result.status != "SAT" or not result.witness_inputs:
        return result
    # Preserve multi-lane / peer-lane witnesses intact so derived cross_lane_vals stay consistent.
    if isinstance(result.details, dict) and result.details.get("cross_lane_vals"):
        return result

    bounds = input_bounds or {}
    neginf_set = set(allow_neginf_inputs or ())
    nmap = fn.node_map()
    in_types: Dict[str, NumType] = {
        nid: (nmap[nid].dtype if nid in nmap else NumType.F32)
        for nid in result.witness_inputs
    }
    det_d = result.details if isinstance(result.details, dict) else {}
    phi_choices = det_d.get("phi_choices")
    obs_out_id = det_d.get("observed_output_node_id")
    inferred_constrained = det_d.get("inferred_finite_bit_loads") or {}
    raw_bit_layouts = {} if fn.is_sliced else _infer_float_bit_load_types(fn)

    best = dict(result.witness_inputs)
    best_obs = result.observed_output
    best_mref = result.mpfr_reference
    best_mrel = result.mpfr_rel_err

    # Extract PTX special-register pairs so coordinate-wise minimization never violates
    # architectural invariants like `%tid.x < %ntid.x` or `%ctaid.x < %nctaid.x`.
    sp_reg_to_nid: Dict[str, str] = {}
    for nid in best:
        nd = nmap.get(nid)
        if nd is not None:
            sp_name = nd.meta_dict().get("ptx_special_reg")
            if sp_name:
                sp_reg_to_nid[sp_name] = nid
    ptx_lt_pairs: List[Tuple[str, str]] = []
    for idx_r, dim_r in (
        ("%tid.x", "%ntid.x"), ("%tid.y", "%ntid.y"), ("%tid.z", "%ntid.z"),
        ("%ctaid.x", "%nctaid.x"), ("%ctaid.y", "%nctaid.y"), ("%ctaid.z", "%nctaid.z"),
        ("%warpid", "%nwarpid"), ("%smid", "%nsmid"), ("%cluster_ctarank", "%cluster_nctarank"),
    ):
        if idx_r in sp_reg_to_nid and dim_r in sp_reg_to_nid:
            idx_id, dim_id = sp_reg_to_nid[idx_r], sp_reg_to_nid[dim_r]
            if idx_id not in bounds and dim_id not in bounds:
                ptx_lt_pairs.append((idx_id, dim_id))

    # Coordinate-wise greedy simplification preferring simpler canonical values
    for nid in list(best.keys()):
        dt = in_types[nid]
        cands = _CLEAN_INT_CANDIDATES if dt.is_int else _CLEAN_FLOAT_CANDIDATES
        eff_bounds = bounds.get(nid)
        if eff_bounds is None and dt.is_int and nid in nmap:
            md_n = nmap[nid].meta_dict()
            if "range_lo" in md_n and "range_hi" in md_n:
                try:
                    eff_bounds = (float(int(md_n["range_lo"])), float(int(md_n["range_hi"])))
                except ValueError:
                    eff_bounds = None
        for cand in cands:
            if not _in_bounds(
                cand,
                eff_bounds,
                nid in neginf_set,
                dtype=dt,
                raw_bit_layout=inferred_constrained.get(nid),
            ):
                continue
            trial = dict(best)
            trial[nid] = cand
            if any(int(trial[i_id]) >= int(trial[d_id]) for i_id, d_id in ptx_lt_pairs):
                continue
            ok, obs, mref, mrel = _still_violates(
                fn,
                result.property_name,
                trial,
                cancel_rel_tol=cancel_rel_tol,
                phi_choices=phi_choices,
                observed_out_id=obs_out_id,
                target_node_id=result.target_node_id,
            )
            if ok:
                best = trial
                best_obs = str(obs)
                best_mref = mref
                best_mrel = mrel
                break

    best_hex = {
        nid: (
            hex(int(val) & ((1 << in_types[nid].bitwidth) - 1))
            if in_types[nid].is_int
            else float_to_hex(float(val), in_types[nid])
        )
        for nid, val in best.items()
    }
    sev = classify_witness_severity(
        best,
        in_types,
        allow_neginf_inputs or (),
        raw_bit_layouts=raw_bit_layouts,
    )

    return SMTCheckResult(
        property_name=result.property_name,
        function_name=result.function_name,
        status="SAT",
        elapsed_ms=result.elapsed_ms,
        severity=sev,
        witness_inputs=best,
        witness_hex=best_hex,
        observed_output=best_obs,
        mpfr_reference=best_mref,
        mpfr_rel_err=best_mrel,
        target_node_id=result.target_node_id,
        details={**result.details, "minimized": True},
    )
