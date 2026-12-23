"""Offline CPU replay and tamper controls for the vLLM v0.35.0 vs PR #76940 H200 captures,
the 4-composition FP64 parity study, and the DeepSeek-V3 weight reachability audit."""
from __future__ import annotations

import copy
from hashlib import sha256
import json
import math
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def f32(x: float) -> float:
    if math.isnan(x) or math.isinf(x):
        return float(x)
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def f32_mul(a: float, b: float) -> float:
    return f32(f32(a) * f32(b))


def check_binary32_scale_order_model() -> None:
    """Reproduce in pure IEEE-754 binary32 why left-assoc overflows and combined-scale stays finite."""
    q_outlier = f32(256.0)          # FP8 E4M3FN 0x78
    a_scale = f32(2.0 ** 120)       # 0x7b800000
    w2_unit = f32(1.0)
    dot_val = f32_mul(q_outlier, w2_unit)

    # Manual FP32 reconstruction: 256.0 * 2^120 = 2^128 -> +inf in binary32.
    require(math.isinf(f32_mul(q_outlier, a_scale)) and f32_mul(q_outlier, a_scale) > 0, "manual dequant must be +inf")

    for exp_pow in (-24, -16, -10, -8, -4, -1, 0):
        b_scale = f32(2.0 ** exp_pow)
        # Left-associative (SWAP_AB=False): (dot * a_scale) * b_scale
        left_assoc = f32_mul(f32_mul(dot_val, a_scale), b_scale)
        require(math.isinf(left_assoc) and left_assoc > 0, f"left-assoc must overflow at 2^{exp_pow}")

    # Combined-scale parenthesization at b_scale <= 2^-10: dot * (a_scale * b_scale)
    b_scale_dsv3 = f32(2.0 ** -10)
    combined = f32_mul(dot_val, f32_mul(a_scale, b_scale_dsv3))
    require(math.isfinite(combined) and combined == f32(2.0 ** 118), "combined scale must stay finite (2^118)")

    # Right-associative / SWAP_AB=True at b_scale = 2^-16: (dot * b_scale) * a_scale
    b_scale_ctrl = f32(2.0 ** -16)
    right_assoc = f32_mul(f32_mul(dot_val, b_scale_ctrl), a_scale)
    require(math.isfinite(right_assoc) and right_assoc == f32(2.0 ** 112), "SWAP_AB=True must stay finite (2^112)")

    # Stock RMSNorm squaring overflow at 2.035e36 (observed H200 C2 max) -> +inf variance -> 0.0 output.
    c2_max = f32(2.035e36)
    require(math.isinf(f32_mul(c2_max, c2_max)), "stock RMSNorm squaring must overflow FP32")
    # Max-scaled RMSNorm divides by m first: u = x / m in [-1, 1], u^2 <= 1.0 stays finite.
    u = f32(c2_max / c2_max)
    require(math.isfinite(f32_mul(u, u)) and u == 1.0, "max-scaled RMSNorm must stay bounded in [-1, 1]")


def verify(data: dict, *, check_pin: bool = True) -> None:
    pins = json.loads((HERE / "pins.json").read_text(encoding="utf-8"))
    if check_pin:
        for fname, expected in pins["artifacts"].items():
            actual = sha256((HERE / fname).read_bytes()).hexdigest()
            require(actual == expected, f"SHA-256 mismatch for {fname}: {actual} != {expected}")

    env = data["environment"]
    require("H200" in env["device_name"], "expected NVIDIA H200 capture")
    require(env["compute_capability"] == [9, 0], "expected SM 9.0")
    require(env["vllm_version"] == "0.35.0", "expected vLLM 0.35.0")
    require(env["is_deep_gemm_e8m0_used"] is True, "expected DeepGEMM E8M0 enabled")
    require(env["enable_swap_ab_64_128"] is False, "expected SWAP_AB=False for 64x128 on H200")
    require(env["triton_moe_py_sha256"] == pins["vllm_release"]["triton_moe_py_sha256"], "triton_moe.py hash mismatch")
    require(env["fused_moe_py_sha256"] == pins["vllm_release"]["fused_moe_py_sha256"], "fused_moe.py hash mismatch")
    require(env["shape"] == {
        "M": 1024,
        "E": 256,
        "hidden": 7168,
        "local_intermediate": 256,
        "top_k": 8,
        "vocab": 4096,
        "block_shape": [128, 128],
        "dtype": "bfloat16",
    }, "unexpected MoE shape")

    det = data["determinism_check"]
    require(det["normal_realistic_hashes_match"] is True, "normal run must be deterministic")
    require(det["extreme_realistic_w2_hashes_match"] is True, "extreme run must be deterministic")

    # 1) Normal realistic inputs: exact bitwise parity between v0.35.0 and PR #76940
    s1 = data["scenarios"]["normal_realistic"]
    require(s1["bitwise_equal"] == {"moe_out": True, "normed": True, "logits": True}, "normal parity broken")
    for ver in ("v0.35.0", "pr76940"):
        r = s1[ver]
        require(r["gemm1_c_is_sorted"] and r["gemm2_a_is_sorted"] and r["silu_sorted_called"], f"{ver} did not use sorted-A TMA")
        require(r["swap_ab_used"] is False, f"{ver} swap_ab mismatch")
        require(r["logits_tok0"]["finite"] == 4096 and r["logits_tok0"]["nan"] == 0, f"{ver} normal logits not finite")
        require(r["logits_other_tokens"]["finite"] == 1023 * 4096, f"{ver} other tokens not finite")

    # 2) Extreme injected gate=up=2e19 with realistic w2 (std=0.02, w2_scale ~ 1.8e-4)
    s2 = data["scenarios"]["extreme_injected_realistic_w2"]
    q_base = s2["v0.35.0"]["quant_target_row"]
    q_pr = s2["pr76940"]["quant_target_row"]
    require(q_base["lane0_fp8_byte"] == "0xfe" and q_base["group0_scale_hex"] == "0x7f800000", "v0.35.0 quant mismatch")
    require(q_base["manual_dequant_neighbors_nan"] == 127, "v0.35.0 manual dequant neighbors must be 127 NaN")
    require(q_pr["lane0_fp8_byte"] == "0x78" and q_pr["group0_scale_hex"] == "0x7b800000", "PR #76940 quant mismatch")
    require(q_pr["manual_dequant_lane0_is_posinf"] is True and q_pr["manual_dequant_neighbors_nan"] == 0, "PR #76940 manual dequant mismatch")
    g2_pr = s2["pr76940"]["gemm2_tok0_slot0"]
    require(g2_pr["pos_inf"] + g2_pr["neg_inf"] == 7107 and g2_pr["finite"] == 61 and g2_pr["nan"] == 0, "unexpected realistic w2 GEMM2 counts")
    require(s2["pr76940"]["rmsnorm_tok0"]["nan"] == 7107, "unexpected realistic w2 RMSNorm NaN count")
    require(s2["pr76940"]["logits_tok0"]["nan"] == 4096, "expected 4096/4096 NaN logits in realistic w2 case")
    require(s2["pr76940"]["logits_other_tokens"]["finite"] == 1023 * 4096, "contamination leaked to other tokens")

    # 3) End-to-end GEMM1-driven extreme (no cache1 edit) -> 4096/4096 NaN logits in both v0.35.0 and PR #76940
    s3 = data["scenarios"]["extreme_e2e_gemm1_realistic_w2"]
    for ver in ("v0.35.0", "pr76940"):
        require(s3[ver]["cache1_target_gate0"] > 1e19 and s3[ver]["cache1_target_up0"] > 1e19, f"{ver} GEMM1 did not reach ~2e19")
        require(s3[ver]["logits_tok0"]["nan"] == 4096, f"{ver} e2e logits must be 4096 NaN")
        require(s3[ver]["logits_other_tokens"]["finite"] == 1023 * 4096, f"{ver} e2e leaked to other tokens")

    # 4) Unit w2 positive: v0.35.0 flips sign to 7168 -inf, PR #76940 preserves sign as 7168 +inf; both hit 4096 NaN logits
    s4 = data["scenarios"]["extreme_injected_unit_w2_pos"]
    require(s4["v0.35.0"]["gemm2_tok0_slot0"]["neg_inf"] == 7168, "v0.35.0 unit w2 must flip sign to -inf")
    require(s4["pr76940"]["gemm2_tok0_slot0"]["pos_inf"] == 7168, "PR #76940 unit w2 must stay +inf")
    require(s4["pr76940"]["logits_tok0"]["nan"] == 4096, "PR #76940 unit w2 logits must be NaN")

    # 5) Scale sweep: all 7 scales from 2^-24 to 2^0 overflow to 7168 +inf under SWAP_AB=False -> 4096 NaN logits
    for exp_pow in (-24, -16, -10, -8, -4, -1, 0):
        row = data["scale_sweep"][f"2^{exp_pow}"]
        require(row["swap_ab_used"] is False, f"sweep 2^{exp_pow} expected SWAP_AB=False")
        require(row["gemm2_tok0_slot0"]["pos_inf"] == 7168, f"sweep 2^{exp_pow} expected 7168 +inf")
        require(row["logits_tok0"]["nan"] == 4096, f"sweep 2^{exp_pow} expected 4096 NaN logits")

    # 6) Causal SWAP_AB control at w2_scale = 2^-16:
    ctrl_f = data["swap_ab_control"]["SWAP_AB=False"]
    ctrl_t = data["swap_ab_control"]["SWAP_AB=True"]
    require(ctrl_f["gemm2_tok0_slot0"]["pos_inf"] == 7168 and ctrl_f["logits_tok0"]["nan"] == 4096, "SWAP_AB=False control mismatch")
    require(ctrl_t["gemm2_tok0_slot0"]["finite"] == 7168 and ctrl_t["gemm2_tok0_slot0"]["pos_inf"] == 0, "SWAP_AB=True control must stay finite in GEMM2")
    require(ctrl_t["moe_sum_tok0"]["finite"] == 7168, "SWAP_AB=True control must stay finite in moe_sum")
    require(ctrl_t["rmsnorm_tok0"]["finite"] == 7168 and ctrl_t["logits_tok0"]["finite"] == 4096, "SWAP_AB=True control must stay finite through logits")

    check_binary32_scale_order_model()


def verify_composition(comp: dict, pins: dict) -> None:
    """Validate the literal-PR #76940 4-composition H200 capture against FP64 reference."""
    env = comp["environment"]
    require("H200" in env["device_name"], "composition capture must be NVIDIA H200")
    require(env["compute_capability"] == [9, 0], "composition capture must be SM 9.0")
    require(env["vllm_version"] == "0.35.0", "composition capture must be vLLM 0.35.0")
    require(env["is_deep_gemm_e8m0_used"] is True, "expected DeepGEMM E8M0 enabled")
    require(env["enable_swap_ab_64_128"] is False, "expected SWAP_AB=False on H200")
    require(
        env["literal_pr76940_kernel_sha256"] == pins["pr76940"]["literal_patched_kernel_sha256"],
        "literal PR #76940 kernel hash mismatch",
    )
    require(
        env["combined_scale_gemm2_kernel_sha256"] == pins["pr76940"]["combined_scale_gemm2_kernel_sha256"],
        "combined-scale GEMM2 kernel hash mismatch",
    )

    # Normal realistic parity across C0..C3 vs FP64 reference
    norm = comp["normal_realistic"]
    ref_norm_argmax = norm["fp64_reference_tok0_argmax"]
    require(ref_norm_argmax == 745, "unexpected normal FP64 argmax")
    for cid in (
        "C0_stock_v0350",
        "C1_pr76940_stock_gemm2_stock_rms",
        "C2_pr76940_fixed_gemm2_stock_rms",
        "C3_pr76940_fixed_gemm2_scaled_rms",
    ):
        row = norm[cid]
        require(row["logits_tok0"]["finite"] == 4096 and row["logits_tok0"]["nan"] == 0, f"{cid} normal logits not finite")
        require(row["logits_other_tokens"]["finite"] == 1023 * 4096, f"{cid} normal other tokens not finite")
        require(row["logits_tok0_argmax"] == ref_norm_argmax, f"{cid} normal argmax mismatch")
        require(row["vs_fp64_logits_tok0"]["cosine_sim"] > 0.99999, f"{cid} normal cosine too low")
        require(row["vs_fp64_logits_tok0"]["rel_l2_err"] < 0.005, f"{cid} normal rel_l2_err too high")
    require(norm["C1_pr76940_stock_gemm2_stock_rms"]["logits_vs_C0_max_abs_diff"] == 0.0, "C1 normal diff != 0")
    require(norm["C2_pr76940_fixed_gemm2_stock_rms"]["logits_vs_C0_max_abs_diff"] == 0.0, "C2 normal diff != 0")

    # Extreme realistic w2 (calibrated to DeepSeek-V3 Layer 60) across C0..C3 vs FP64
    ext = comp["extreme_realistic_w2"]
    ref_ext = ext["fp64_reference_tok0"]
    require(ref_ext["logits_argmax"] == 3943, "unexpected extreme FP64 argmax")

    c0 = ext["C0_stock_v0350"]
    require(c0["quant_tok0"]["lane0_byte"] == "0xfe" and c0["quant_tok0"]["scale_hex"] == "0x7f800000", "C0 quant mismatch")
    require(c0["gemm2_tok0_slot0"]["finite"] == 0 and c0["rmsnorm_tok0"]["nan"] == 7168 and c0["logits_tok0"]["nan"] == 4096, "C0 collapse mismatch")

    c1 = ext["C1_pr76940_stock_gemm2_stock_rms"]
    require(c1["quant_tok0"]["lane0_byte"] == "0x78" and c1["quant_tok0"]["scale_hex"] == "0x7b800000", "C1 quant mismatch")
    require(c1["gemm2_tok0_slot0"]["pos_inf"] + c1["gemm2_tok0_slot0"]["neg_inf"] == 7107, "C1 GEMM2 inf mismatch")
    require(c1["rmsnorm_tok0"]["nan"] == 7107 and c1["logits_tok0"]["nan"] == 4096, "C1 NaN mismatch")

    # C2: combined-scale GEMM2 stays 100% finite (~2.035e36), but stock RMSNorm silently collapses to 0.0 (rel_l2_err == 1.0)
    c2 = ext["C2_pr76940_fixed_gemm2_stock_rms"]
    require(c2["gemm2_tok0_slot0"]["finite"] == 7168 and c2["moe_sum_tok0"]["finite"] == 7168, "C2 GEMM2 must stay finite")
    require(c2["rmsnorm_tok0"]["finite"] == 7168 and c2["rmsnorm_tok0"]["max_abs_finite"] == 0.0, "C2 RMSNorm must silently collapse to 0.0")
    require(c2["logits_tok0"]["finite"] == 4096 and c2["logits_tok0"]["max_abs_finite"] == 0.0, "C2 logits must silently collapse to 0.0")
    require(c2["vs_fp64_logits_tok0"]["rel_l2_err"] == 1.0 and c2["argmax_matches_fp64"] is False, "C2 must record 100% silent loss")

    # C3: combined-scale GEMM2 + max-scaled RMSNorm recovers FP64 direction & argmax
    c3 = ext["C3_pr76940_fixed_gemm2_scaled_rms"]
    require(c3["gemm2_tok0_slot0"]["finite"] == 7168 and c3["rmsnorm_tok0"]["finite"] == 7168, "C3 must stay finite")
    require(c3["logits_tok0"]["finite"] == 4096 and c3["logits_tok0"]["nan"] == 0, "C3 logits must stay finite")
    require(c3["logits_other_tokens"]["finite"] == 1023 * 4096, "C3 other tokens must stay finite")
    require(c3["argmax_matches_fp64"] is True and c3["logits_tok0_argmax"] == ref_ext["logits_argmax"], "C3 must match FP64 argmax")
    require(c3["vs_fp64_normed_tok0"]["cosine_sim"] > 0.999995, "C3 RMSNorm cosine too low")
    require(c3["vs_fp64_logits_tok0"]["cosine_sim"] > 0.999995, "C3 logits cosine too low")
    require(c3["vs_fp64_logits_tok0"]["rel_l2_err"] < 0.005, "C3 logits rel_l2_err too high")

    # Paired AB/BA latency check: combined-scale GEMM2 adds no material latency overhead
    moe_bench = comp["benchmarks"]["moe_full_stock_vs_combined_scale_gemm2"]
    require(moe_bench["rounds"] == 40 and abs(moe_bench["median_paired_delta_pct"]) < 5.0, "unexpected MoE latency delta")


def verify_dsv3_bounds(bounds: dict) -> None:
    """Validate real DeepSeek-V3 Cauchy-Schwarz bounds and down_proj scale bounds."""
    require(bounds["model"] == "deepseek-ai/DeepSeek-V3", "expected deepseek-ai/DeepSeek-V3")
    l3 = bounds["layers"]["layer_3"]
    l60 = bounds["layers"]["layer_60"]
    require(l3["hidden_dim"] == 7168 and l60["hidden_dim"] == 7168, "expected hidden_dim=7168")

    e0_l3 = l3["exact_cauchy_schwarz_bounds"]["expert_0"]
    e0_l60 = l60["exact_cauchy_schwarz_bounds"]["expert_0"]
    require(0 < e0_l3["exact_upper_abs_silu_mul_up_after_rmsnorm"] < 250.0, "unexpected Layer 3 upper bound")
    require(0 < e0_l60["exact_upper_abs_silu_mul_up_after_rmsnorm"] < 20000.0, "unexpected Layer 60 upper bound")
    require(e0_l3["exceeds_fp16_max_65504"] is False and e0_l3["exceeds_bf16_max_3p39e38"] is False, "Layer 3 overflow flag wrong")
    require(e0_l60["exceeds_fp16_max_65504"] is False and e0_l60["exceeds_bf16_max_3p39e38"] is False, "Layer 60 overflow flag wrong")
    # Real down_proj scales stay strictly below 2^-10, matching Composition.lean hypothesis
    require(l3["down_proj_w2_scale_inv_4experts"]["max"] < 2.0 ** -10, "Layer 3 down_proj scale exceeds 2^-10")
    require(l60["down_proj_w2_scale_inv_4experts"]["max"] < 2.0 ** -10, "Layer 60 down_proj scale exceeds 2^-10")


def run_negative_controls(data: dict, comp: dict, bounds: dict, pins: dict) -> None:
    """Confirm verify helpers reject tampered captures."""
    m1 = copy.deepcopy(data)
    m1["scenarios"]["normal_realistic"]["bitwise_equal"]["logits"] = False
    try:
        verify(m1, check_pin=False)
    except ValueError:
        pass
    else:
        raise AssertionError("Control 1 failed: mutated normal parity was accepted")

    m2 = copy.deepcopy(data)
    m2["swap_ab_control"]["SWAP_AB=True"]["logits_tok0"]["nan"] = 1
    m2["swap_ab_control"]["SWAP_AB=True"]["logits_tok0"]["finite"] = 4095
    try:
        verify(m2, check_pin=False)
    except ValueError:
        pass
    else:
        raise AssertionError("Control 2 failed: mutated SWAP_AB=True control was accepted")

    m3 = copy.deepcopy(data)
    m3["scenarios"]["extreme_injected_realistic_w2"]["pr76940"]["logits_tok0"]["nan"] = 0
    try:
        verify(m3, check_pin=False)
    except ValueError:
        pass
    else:
        raise AssertionError("Control 3 failed: mutated realistic-w2 logits was accepted")

    m4 = copy.deepcopy(comp)
    m4["extreme_realistic_w2"]["C3_pr76940_fixed_gemm2_scaled_rms"]["logits_tok0_argmax"] = 0
    try:
        verify_composition(m4, pins)
    except ValueError:
        pass
    else:
        raise AssertionError("Control 4 failed: mutated C3 argmax was accepted")

    m5 = copy.deepcopy(bounds)
    m5["layers"]["layer_60"]["down_proj_w2_scale_inv_4experts"]["max"] = 0.01
    try:
        verify_dsv3_bounds(m5)
    except ValueError:
        pass
    else:
        raise AssertionError("Control 5 failed: mutated DeepSeek-V3 down_proj scale was accepted")


def main() -> None:
    pins = json.loads((HERE / "pins.json").read_text(encoding="utf-8"))
    data = json.loads((HERE / "gpu.json").read_text(encoding="utf-8"))
    comp = json.loads((HERE / "composition_h200.json").read_text(encoding="utf-8"))
    bounds = json.loads((HERE / "dsv3_bounds.json").read_text(encoding="utf-8"))
    verify(data, check_pin=True)
    verify_composition(comp, pins)
    verify_dsv3_bounds(bounds)
    run_negative_controls(data, comp, bounds, pins)
    print("vllm_bf16 offline replay, composition check, DeepSeek-V3 bounds, and 5 negative controls passed.")


if __name__ == "__main__":
    main()
