"""Offline CPU verification and tamper controls for the Infer-climb Triton softmax study."""
from __future__ import annotations

import copy
from hashlib import sha256
import json
from pathlib import Path

from fpcert.abstract_interp import run_stage_a
from fpcert.ptx_frontend import parse_ptx_file
from fpcert.smt_encoder import verify_property_smt
from fpcert.triton_frontend import parse_triton_mlir_file

HERE = Path(__file__).resolve().parent

PINNED_SHA256 = {
    "fix.diff": "26fd5d25a29ec26a7194fb9e0a1ffeab1117abf4fc29fe85a53c5cec40fe119a",
    "fixed.gpu.ptx": "234d6b2d92c7328eee51d92eeae557dde51fdcf1aef8f4773b992d8aeeca7a00",
    "fixed.gpu.ttir": "246c2e715867b9712b79eece03c1c1fa128c08fd290a5c52344d7170d25549d2",
    "gpu.json": "da992c57b82e99ecf96681a8d895426b1c7904b6e2fd3d96d6563ba2e3c5fc7f",
    "original.gpu.ptx": "f2e2b2ee75efc73588c26f662ee53af9c044dadd40e1df90f5fcbfa383f25665",
    "original.gpu.ttir": "fd906d1b192303f5ac812421884d9e64bd18e10289cd4e5e04e5baeb55ab67e7",
}


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def verify_gpu_capture(data: dict) -> None:
    gi = data["gpu_info"]
    require("RTX 4090" in gi["gpu"] and gi["sm"] == [8, 9], "expected RTX 4090 SM 8.9")
    full = gi["full"]
    require(full["shape"] == [4096, 393216] and full["mask_prefix"] == 8192, "unexpected full shape")
    st = full["stats"]
    require(st["reference"]["nan"] == 0 and st["reference"]["inf"] == 0, "reference not finite")
    require(st["original"]["nan"] == 4096 * 393216, "original must turn all 1,610,612,736 outputs to NaN")
    require(st["fixed"]["nan"] == 0 and st["fixed"]["unequal_to_ref"] == 0 and st["fixed"]["max_abs"] == 0.0, "fixed must match reference bit-for-bit")
    require(gi["repeats"] == [[393216, 0]] * 3, "repeats mismatch")

    cases = data["replay_cuda"]["cases"]
    require(len(cases) == 15, f"expected 15 cases, got {len(cases)}")
    for k, row in cases.items():
        should_fail = k in {"prefix_8192", "prefix_8193", "prefix_393215"}
        require(row["fixed"]["v5_comparator"] is True and row["fixed"]["nan"] == 0, f"fixed failed on {k}")
        require(row["original"]["v5_comparator"] is (not should_fail), f"original v5 mismatch on {k}")
        require(row["original"]["nan"] == (393216 if should_fail else 0), f"original nan mismatch on {k}")

    require(data["finite_4096x393216_parity"]["bitwise_equal"] is True, "finite parity broken")
    require(data["finite_4096x393216_parity"]["max_abs_diff"] == 0.0, "finite max_abs_diff != 0")

    lat = data["paired_latency_4096x393216"]
    require(lat["rounds"] == 30 and abs(lat["median_paired_delta_pct"]) < 2.0, "latency delta out of bounds")
    require("Used 48 registers" in data["ptxas_v"]["original"], "original register count mismatch")
    require("Used 48 registers" in data["ptxas_v"]["fixed"], "fixed register count mismatch")
    require("0 bytes spill stores" in data["ptxas_v"]["fixed"], "fixed introduced spills")


def verify_ir_analysis() -> None:
    # 1. GPU-compiled TTIR: multi-result scf.for projections distinct, Stage A + Stage B SAT -> UNSAT
    fn_o = parse_triton_mlir_file(str(HERE / "original.gpu.ttir")).functions[0]
    fn_f = parse_triton_mlir_file(str(HERE / "fixed.gpu.ttir")).functions[0]

    s0_o = next(n for n in fn_o.nodes if "%9#0" in n.raw_inst)
    s1_o = next(n for n in fn_o.nodes if "%9#1" in n.raw_inst)
    require(s0_o.args[0] != s1_o.args[0], "original.gpu.ttir merged %9#0 and %9#1")

    s0_f = next(n for n in fn_f.nodes if "%9#0" in n.raw_inst)
    s1_f = next(n for n in fn_f.nodes if "%9#1" in n.raw_inst)
    require(s0_f.args[0] != s1_f.args[0], "fixed.gpu.ttir merged %9#0 and %9#1")

    sub_o = next(n for n in fn_o.nodes if "arith.subf %arg5," in n.raw_inst)
    sub_f = next(n for n in fn_f.nodes if "arith.subf %arg5," in n.raw_inst)
    load_o = next(n for n in fn_o.nodes if n.op.value == "load")
    load_f = next(n for n in fn_f.nodes if n.op.value == "load")

    haz_o = {(h.hazard_kind, h.node_id) for h in run_stage_a(fn_o).hazards}
    haz_f = {(h.hazard_kind, h.node_id) for h in run_stage_a(fn_f).hazards}
    require(("MASKED_REDUCTION_NAN", sub_o.id) in haz_o, "Stage A missed MASKED_REDUCTION_NAN on original.gpu.ttir")
    require(("MASKED_REDUCTION_NAN", sub_f.id) not in haz_f, "Stage A still flagged sub_f on fixed.gpu.ttir")

    require(verify_property_smt(fn_o, "NO_UNEXPECTED_NAN", _explicit_out_ids=(sub_o.id,)).status == "UNSAT", "finite original subf must be UNSAT")
    res_sat = verify_property_smt(fn_o, "NO_UNEXPECTED_NAN", allow_neginf_inputs=[load_o.id], _explicit_out_ids=(sub_o.id,))
    require(res_sat.status == "SAT" and res_sat.witness_hex.get(load_o.id) == "0xff800000", "masked original subf must be SAT with -inf")
    res_unsat = verify_property_smt(fn_f, "NO_UNEXPECTED_NAN", allow_neginf_inputs=[load_f.id], _explicit_out_ids=(sub_f.id,))
    require(res_unsat.status == "UNSAT", "masked fixed subf must be UNSAT")

    # 2. GPU-compiled PTX: Stage A MASKED_REDUCTION_NAN drops from 1 -> 0
    ptx_o = parse_ptx_file(str(HERE / "original.gpu.ptx")).functions[0]
    ptx_f = parse_ptx_file(str(HERE / "fixed.gpu.ptx")).functions[0]
    m_o = [h for h in run_stage_a(ptx_o).hazards if h.hazard_kind == "MASKED_REDUCTION_NAN"]
    m_f = [h for h in run_stage_a(ptx_f).hazards if h.hazard_kind == "MASKED_REDUCTION_NAN"]
    require(len(m_o) == 1 and len(m_f) == 0, f"expected PTX MASKED_REDUCTION_NAN 1 -> 0, got {len(m_o)} -> {len(m_f)}")


def run_negative_controls(data: dict) -> None:
    m1 = copy.deepcopy(data)
    m1["gpu_info"]["full"]["stats"]["fixed"]["nan"] = 1
    try:
        verify_gpu_capture(m1)
    except ValueError:
        pass
    else:
        raise AssertionError("Control 1 failed: mutated fixed NaN accepted")

    m2 = copy.deepcopy(data)
    m2["finite_4096x393216_parity"]["bitwise_equal"] = False
    try:
        verify_gpu_capture(m2)
    except ValueError:
        pass
    else:
        raise AssertionError("Control 2 failed: mutated finite parity accepted")

    m3 = copy.deepcopy(data)
    m3["ptxas_v"]["fixed"] = "Used 52 registers, 4 bytes spill stores"
    try:
        verify_gpu_capture(m3)
    except ValueError:
        pass
    else:
        raise AssertionError("Control 3 failed: mutated register pressure accepted")


def main() -> None:
    for fname, expected in PINNED_SHA256.items():
        actual = sha256((HERE / fname).read_bytes()).hexdigest()
        require(actual == expected, f"SHA-256 mismatch for {fname}: {actual} != {expected}")
    data = json.loads((HERE / "gpu.json").read_text(encoding="utf-8"))
    verify_gpu_capture(data)
    verify_ir_analysis()
    run_negative_controls(data)
    print("infer_climb offline replay, TTIR/PTX verification, and 3 negative controls passed.")


if __name__ == "__main__":
    main()
