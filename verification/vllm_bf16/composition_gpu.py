"""H200 end-to-end composition study: Quant -> GEMM2 -> moe_sum -> RMSNorm -> Logits.

Compares four compositions on real NVIDIA H200 with official vLLM v0.35.0:
  C0: stock v0.35.0 (unpatched quantizer + stock GEMM2 + stock vLLM RMSNorm)
  C1: literal PR #76940 quantizer + stock GEMM2 + stock vLLM RMSNorm
  C2: literal PR #76940 quantizer + parenthesized GEMM2 (a_scale * b_scale first) + stock vLLM RMSNorm
  C3: literal PR #76940 quantizer + parenthesized GEMM2 + max-scaled Triton RMSNorm

All kernels patched from literal installed vLLM v0.35.0 source (asserting exact replacements).
Evaluates numerical error vs an exact FP64 reference, Triton compiled register/spill counts,
and interleaved AB/BA CUDA-event latency on H200.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import statistics
import struct
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

import vllm
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe import fused_moe as fused_moe_mod
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.all2all_utils import (
    maybe_make_prepare_finalize,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
    fp8_w8a8_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.experts import triton_moe
from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEKernel
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used
from vllm.v1.worker.workspace import init_workspace_manager

M = 1024
E = 256
HIDDEN = 7168
INTER = 256
TOPK = 8
VOCAB = 4096
BLOCK_SHAPE = [128, 128]


def _get_jit_source(jit_fn) -> str:
    raw = textwrap.dedent(inspect.getsource(getattr(jit_fn, "fn", jit_fn)))
    if not raw.lstrip().startswith("@triton.jit"):
        raw = "@triton.jit\n" + raw
    return raw


def build_literal_pr76940_kernel():
    """Patch the literal installed v0.35.0 _silu_mul_quant_sorted_kernel with the exact PR #76940 diff."""
    src = _get_jit_source(triton_moe._silu_mul_quant_sorted_kernel)
    old_1 = "    result = (silu * up).to(input_ptr.dtype.element_ty).to(tl.float32)"
    new_1 = (
        "    if input_ptr.dtype.element_ty == tl.float16:\n"
        "        dtype_max = 65504.0\n"
        "    elif input_ptr.dtype.element_ty == tl.bfloat16:\n"
        "        dtype_max = 3.3895313892515355e38\n"
        "    else:\n"
        "        dtype_max = 3.4028234663852886e38\n"
        "    result = silu * up\n"
        "    result = tl.minimum(\n"
        "        tl.maximum(result, -dtype_max, propagate_nan=tl.PropagateNan.ALL),\n"
        "        dtype_max,\n"
        "        propagate_nan=tl.PropagateNan.ALL,\n"
        "    )\n"
        "    result = result.to(input_ptr.dtype.element_ty).to(tl.float32)"
    )
    old_2 = "    quantized = tl.minimum(tl.maximum(tl.div_rn(result, scale[:, None]), -448.0), 448.0)"
    new_2 = (
        "    quantized = tl.minimum(\n"
        "        tl.maximum(\n"
        "            tl.div_rn(result, scale[:, None]),\n"
        "            -448.0,\n"
        "            propagate_nan=tl.PropagateNan.ALL,\n"
        "        ),\n"
        "        448.0,\n"
        "        propagate_nan=tl.PropagateNan.ALL,\n"
        "    )"
    )
    assert src.count(old_1) == 1, "Exact PR #76940 hunk 1 did not match installed v0.35.0"
    assert src.count(old_2) == 1, "Exact PR #76940 hunk 2 did not match installed v0.35.0"
    patched_src = src.replace(old_1, new_1, 1).replace(old_2, new_2, 1)
    src_file = Path("/tmp/pr76940_literal_silu_mul_quant_sorted.py")
    src_file.write_text(patched_src, encoding="utf-8")
    ns = dict(triton_moe.__dict__)
    exec(compile(patched_src, str(src_file), "exec"), ns)
    return ns["_silu_mul_quant_sorted_kernel"], hashlib.sha256(patched_src.encode()).hexdigest()


def build_parenthesized_fused_moe_kernel():
    """Patch the literal installed v0.35.0 fused_moe_kernel to combine (a_scale * b_scale) before scaling dot."""
    src = _get_jit_source(fused_moe_mod.fused_moe_kernel)
    old_a = "accumulator += tl.dot(a, b) * a_scale[:, None] * b_scale\n"
    new_a = "accumulator += tl.dot(a, b) * (a_scale[:, None] * b_scale)\n"
    old_b = "accumulator += tl.dot(a, b) * a_scale[:, None] * b_scale[None, :]\n"
    new_b = "accumulator += tl.dot(a, b) * (a_scale[:, None] * b_scale[None, :])\n"
    assert src.count(old_a) == 1, "Expected 1 scalar-b_scale GEMM2 line"
    assert src.count(old_b) == 1, "Expected 1 vec-b_scale GEMM2 line"
    patched_src = src.replace(old_a, new_a, 1).replace(old_b, new_b, 1)
    src_file = Path("/tmp/fused_moe_kernel_combined_scale.py")
    src_file.write_text(patched_src, encoding="utf-8")
    ns = dict(fused_moe_mod.__dict__)
    exec(compile(patched_src, str(src_file), "exec"), ns)
    return ns["fused_moe_kernel"], hashlib.sha256(patched_src.encode()).hexdigest()


@triton.jit
def _max_scaled_rmsnorm_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    stride_x,
    stride_y,
    N: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Scale-invariant single-pass RMSNorm: divides by row max_abs before squaring so x^2 never overflows FP32."""
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    m = tl.max(tl.abs(x), axis=0)
    # Safe scale factor: if row is all zeros, m_safe = 1.0 avoids 0/0 while u stays 0.
    m_safe = tl.where(m > 0.0, m, 1.0)
    u = x / m_safe
    mean_sq = tl.sum(u * u, axis=0) / N
    # Exact scaled epsilon: eps / m^2, avoiding m*m overflow by dividing twice.
    inv_m = 1.0 / m_safe
    eps_scaled = (EPS * inv_m) * inv_m
    inv_rms = tl.rsqrt(mean_sq + eps_scaled)
    y = (u * inv_rms) * w
    tl.store(y_ptr + row * stride_y + cols, y.to(y_ptr.dtype.element_ty), mask=mask)


def run_max_scaled_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    rows, n = x.shape
    y = torch.empty_like(x)
    block_n = triton.next_power_of_2(n)
    _max_scaled_rmsnorm_kernel[(rows,)](
        x, weight, y, x.stride(0), y.stride(0), N=n, EPS=eps, BLOCK_N=block_n, num_warps=8
    )
    return y


def fp64_reference_downstream(
    moe_out: torch.Tensor,
    residual: torch.Tensor,
    rms_weight: torch.Tensor,
    lm_head_w: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact binary64 reference for residual + RMSNorm + LM head (handles |x| up to 1e150 without x^2 overflow)."""
    h64 = residual.double() + moe_out.double()
    rms64 = torch.sqrt(h64.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed64 = (h64 / rms64) * rms_weight.double()
    logits64 = F.linear(normed64, lm_head_w.double())
    return normed64, logits64


def compare_vs_fp64(actual: torch.Tensor, ref64: torch.Tensor) -> dict:
    a64 = actual.detach().double()
    r64 = ref64.detach().double()
    fin = torch.isfinite(a64)
    if not bool(fin.all().item()):
        return {
            "all_finite": False,
            "nan_count": int(torch.isnan(a64).sum().item()),
            "inf_count": int(torch.isinf(a64).sum().item()),
            "rel_l2_err": None,
            "max_abs_err": None,
            "cosine_sim": None,
        }
    diff = a64 - r64
    r_norm = float(torch.linalg.norm(r64).item())
    a_norm = float(torch.linalg.norm(a64).item())
    rel_l2 = float(torch.linalg.norm(diff).item() / r_norm) if r_norm > 0 else 0.0
    cos = float((a64 * r64).sum().item() / (a_norm * r_norm)) if (a_norm > 0 and r_norm > 0) else None
    return {
        "all_finite": True,
        "nan_count": 0,
        "inf_count": 0,
        "rel_l2_err": rel_l2,
        "max_abs_err": float(diff.abs().max().item()),
        "cosine_sim": cos,
        "actual_l2_norm": a_norm,
        "ref64_l2_norm": r_norm,
    }


def extract_triton_kernel_stats(jit_fn) -> list[dict]:
    """Extract exact ptxas register and spill counts from Triton's CompiledKernel cache."""
    stats = []
    cache = getattr(jit_fn, "cache", None)
    if not isinstance(cache, dict):
        return stats

    def _walk(obj):
        if isinstance(obj, dict):
            for v in obj.values():
                _walk(v)
        elif hasattr(obj, "n_regs") and hasattr(obj, "n_spills"):
            stats.append({
                "name": getattr(obj, "name", "unknown"),
                "n_regs": int(obj.n_regs),
                "n_spills": int(obj.n_spills),
                "shared_bytes": int(getattr(obj, "metadata", None).shared) if hasattr(getattr(obj, "metadata", None), "shared") else None,
            })

    _walk(cache)
    return stats


def f32_hex(val: float) -> str:
    return f"0x{struct.unpack('<I', struct.pack('<f', float(val)))[0]:08x}"


def sha256_tensor(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def tensor_stats(t: torch.Tensor) -> dict:
    f = t.detach().float()
    fin = torch.isfinite(f)
    return {
        "numel": int(t.numel()),
        "finite": int(fin.sum().item()),
        "pos_inf": int(torch.isposinf(f).sum().item()),
        "neg_inf": int(torch.isneginf(f).sum().item()),
        "nan": int(torch.isnan(f).sum().item()),
        "max_abs_finite": float(f[fin].abs().max().item()) if bool(fin.any().item()) else None,
    }


def quantize_weights_block_fp8(w: torch.Tensor, block_n: int = 128, block_k: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    e, n, k = w.shape
    wf = w.float().view(e, n // block_n, block_n, k // block_k, block_k)
    amax = wf.abs().amax(dim=(2, 4)).clamp(min=1e-12)
    scale = (amax / 448.0).to(torch.float32)
    q = (wf / scale[:, :, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.view(e, n, k).contiguous(), scale.contiguous()


def build_modular_kernel(w1_scale: torch.Tensor, w2_scale: torch.Tensor) -> tuple[FusedMoEKernel, triton_moe.TritonExperts]:
    quant_config = fp8_w8a8_moe_quant_config(w1_scale=w1_scale, w2_scale=w2_scale, block_shape=BLOCK_SHAPE)
    moe_config = FusedMoEConfig(
        num_experts=E,
        experts_per_token=TOPK,
        hidden_dim=HIDDEN,
        intermediate_size=INTER,
        num_local_experts=E,
        num_logical_experts=E,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=MoEActivation.SILU,
        in_dtype=torch.bfloat16,
        device=current_platform.device_type,
        routing_method=RoutingMethodType.TopK,
        max_num_tokens=M,
    )
    experts = triton_moe.TritonExperts(moe_config, quant_config)
    prep_fin = maybe_make_prepare_finalize(moe=moe_config, quant_config=quant_config, allow_new_interface=True, use_monolithic=False)
    return FusedMoEKernel(prep_fin, experts), experts


def run_composition(
    *,
    comp_id: str,
    use_pr_quant: bool,
    use_combined_scale_gemm2: bool,
    use_max_scaled_rmsnorm: bool,
    pr_quant_kernel,
    combined_gemm2_kernel,
    x: torch.Tensor,
    residual: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    rms_norm: RMSNorm,
    lm_head_w: torch.Tensor,
    inject_cache1_extreme: bool,
) -> tuple[dict, dict[str, torch.Tensor]]:
    orig_silu = triton_moe._silu_mul_quant_sorted_kernel
    orig_gemm = fused_moe_mod.fused_moe_kernel
    orig_invoke = triton_moe.invoke_fused_moe_triton_kernel

    trace: dict = {
        "composition": comp_id,
        "use_pr_quant": use_pr_quant,
        "use_combined_scale_gemm2": use_combined_scale_gemm2,
        "use_max_scaled_rmsnorm": use_max_scaled_rmsnorm,
        "sorted_a_used": False,
        "swap_ab_used": None,
    }
    captured: dict[str, torch.Tensor] = {}

    def wrapped_invoke(*args, **kwargs):
        if kwargs.get("C_is_sorted", False):
            ret = orig_invoke(*args, **kwargs)
            c_buf = args[2]
            sorted_ids = args[6]
            trow = int((sorted_ids == 0).nonzero(as_tuple=False)[0, 0].item())
            trace["target_sorted_row"] = trow
            if inject_cache1_extreme:
                c_buf[trow, 0, :128] = 4.0
                c_buf[trow, 0, INTER : INTER + 128] = 1.0
                c_buf[trow, 0, 0] = torch.tensor(2.0e19, dtype=torch.bfloat16, device=c_buf.device)
                c_buf[trow, 0, INTER] = torch.tensor(2.0e19, dtype=torch.bfloat16, device=c_buf.device)
            return ret

        if kwargs.get("A_is_sorted", False):
            trace["sorted_a_used"] = True
            a_q, c_gemm2, a_scale, down_cfg = args[0], args[2], args[3], args[11]
            trow = trace["target_sorted_row"]
            q_row = a_q[trow, :128].detach().cpu()
            q_bytes = q_row.view(torch.uint8).tolist()
            s_val = float(a_scale[trow, 0].item())
            trace["quant_tok0"] = {
                "lane0_byte": f"0x{q_bytes[0]:02x}",
                "lane0_val": float(q_row[0].float().item()),
                "scale_hex": f32_hex(s_val),
                "scale_f32": s_val if math.isfinite(s_val) else str(s_val),
            }
            trace["swap_ab_used"] = bool(fused_moe_mod.enable_swap_ab(down_cfg["BLOCK_SIZE_M"], down_cfg["BLOCK_SIZE_N"]))
            # Swap GEMM2 kernel ONLY during GEMM2 if requested
            if use_combined_scale_gemm2:
                fused_moe_mod.fused_moe_kernel = combined_gemm2_kernel
            try:
                ret = orig_invoke(*args, **kwargs)
            finally:
                fused_moe_mod.fused_moe_kernel = orig_gemm
            trace["gemm2_tok0_slot0"] = tensor_stats(c_gemm2[0, 0])
            captured["gemm2_tok0_slot0"] = c_gemm2[0, 0].detach().clone()
            return ret

        return orig_invoke(*args, **kwargs)

    try:
        triton_moe._silu_mul_quant_sorted_kernel = pr_quant_kernel if use_pr_quant else orig_silu
        kernel, _ = build_modular_kernel(w1_scale, w2_scale)
        vllm_cfg = VllmConfig()
        with set_current_vllm_config(vllm_cfg):
            with patch.object(triton_moe, "invoke_fused_moe_triton_kernel", side_effect=wrapped_invoke):
                moe_out = kernel.apply(
                    x, w1, w2, topk_weights, topk_ids,
                    activation=MoEActivation.SILU,
                    global_num_experts=E,
                    expert_map=None,
                    apply_router_weight_on_input=False,
                )
            hidden_after_res = residual + moe_out
            if use_max_scaled_rmsnorm:
                normed = run_max_scaled_rmsnorm(hidden_after_res, rms_norm.weight, eps=1e-6)
            else:
                normed = rms_norm(hidden_after_res)
            logits = F.linear(normed, lm_head_w)
            torch.cuda.synchronize()

        captured["moe_out"] = moe_out.detach().clone()
        captured["normed"] = normed.detach().clone()
        captured["logits"] = logits.detach().clone()

        trace["moe_sum_tok0"] = tensor_stats(moe_out[0])
        trace["rmsnorm_tok0"] = tensor_stats(normed[0])
        trace["logits_tok0"] = tensor_stats(logits[0])
        trace["logits_other_tokens"] = tensor_stats(logits[1:])
        trace["logits_tok0_argmax"] = int(logits[0].float().argmax().item()) if trace["logits_tok0"]["finite"] == VOCAB else None
        trace["hashes"] = {
            "moe_out": sha256_tensor(moe_out),
            "normed": sha256_tensor(normed),
            "logits": sha256_tensor(logits),
        }
    finally:
        triton_moe._silu_mul_quant_sorted_kernel = orig_silu
        fused_moe_mod.fused_moe_kernel = orig_gemm

    return trace, captured


def paired_latency_benchmark(fn_a, fn_b, rounds: int = 40, warmup: int = 8) -> dict:
    """Interleaved AB/BA CUDA-event paired microbenchmark."""
    for _ in range(warmup):
        fn_a()
        fn_b()
    torch.cuda.synchronize()
    a_ms, b_ms, deltas_pct = [], [], []
    for r in range(rounds):
        order = (fn_a, fn_b) if (r % 2 == 0) else (fn_b, fn_a)
        times = []
        for fn in order:
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            fn()
            ev1.record()
            torch.cuda.synchronize()
            times.append(ev0.elapsed_time(ev1))
        ta, tb = (times[0], times[1]) if (r % 2 == 0) else (times[1], times[0])
        a_ms.append(ta)
        b_ms.append(tb)
        deltas_pct.append(100.0 * (tb - ta) / ta)
    med_a = statistics.median(a_ms)
    med_b = statistics.median(b_ms)
    med_delta = statistics.median(deltas_pct)
    return {
        "rounds": rounds,
        "orig_median_ms": round(med_a, 5),
        "patched_median_ms": round(med_b, 5),
        "median_paired_delta_pct": round(med_delta, 3),
        "iqr_delta_pct": [round(statistics.quantiles(deltas_pct, n=4)[0], 3), round(statistics.quantiles(deltas_pct, n=4)[2], 3)],
    }


def main() -> None:
    t0 = time.perf_counter()
    torch.set_default_device("cuda")
    init_workspace_manager(torch.device("cuda"))
    torch.manual_seed(20261223)

    pr_quant_kernel, pr_quant_sha = build_literal_pr76940_kernel()
    combined_gemm2_kernel, combined_gemm2_sha = build_parenthesized_fused_moe_kernel()

    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version,name,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()

    env_info = {
        "device_name": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "nvidia_smi": driver,
        "vllm_version": getattr(vllm, "__version__", "unknown"),
        "torch_version": torch.__version__,
        "triton_version": triton.__version__,
        "cuda_version": torch.version.cuda,
        "is_deep_gemm_e8m0_used": bool(is_deep_gemm_e8m0_used()),
        "enable_swap_ab_64_128": bool(fused_moe_mod.enable_swap_ab(64, 128)),
        "literal_pr76940_kernel_sha256": pr_quant_sha,
        "combined_scale_gemm2_kernel_sha256": combined_gemm2_sha,
        "shape": {"M": M, "E": E, "hidden": HIDDEN, "local_intermediate": INTER, "top_k": TOPK, "vocab": VOCAB, "block_shape": BLOCK_SHAPE, "dtype": "bfloat16"},
    }

    gen = torch.Generator(device="cuda").manual_seed(42)
    x_norm = (torch.randn((M, HIDDEN), generator=gen, device="cuda", dtype=torch.float32) * 0.1).to(torch.bfloat16)
    residual = (torch.randn((M, HIDDEN), generator=gen, device="cuda", dtype=torch.float32) * 0.1).to(torch.bfloat16)

    # Calibrate realistic w1/w2 to DeepSeek-V3 Layer 60 real down_proj scale (~1.39e-4 median)
    w1_fp32 = torch.randn((E, 2 * INTER, HIDDEN), generator=gen, device="cuda", dtype=torch.float32) * 0.016
    w1_real, w1_scale_real = quantize_weights_block_fp8(w1_fp32)
    del w1_fp32
    w2_fp32 = torch.randn((E, HIDDEN, INTER), generator=gen, device="cuda", dtype=torch.float32) * 0.0155
    w2_real, w2_scale_real = quantize_weights_block_fp8(w2_fp32)
    del w2_fp32

    env_info["w2_scale_stats_calibrated_to_dsv3_l60"] = {
        "min": float(w2_scale_real.min().item()),
        "median": float(w2_scale_real.median().item()),
        "max": float(w2_scale_real.max().item()),
    }

    topk_ids = torch.randint(0, E, (M, TOPK), generator=gen, device="cuda", dtype=torch.int32)
    topk_ids[0] = torch.arange(TOPK, device="cuda", dtype=torch.int32)
    router_logits = torch.randn((M, E), generator=gen, device="cuda", dtype=torch.float32)
    topk_weights = torch.softmax(router_logits[:, :TOPK], dim=-1).to(torch.float32).contiguous()

    with set_current_vllm_config(VllmConfig()):
        rms_norm = RMSNorm(HIDDEN, eps=1e-6).to(device="cuda", dtype=torch.bfloat16)
        # Non-trivial realistic DeepSeek-V3 Layer 60 gamma magnitude (~0.5)
        rms_norm.weight.data.copy_((torch.randn((HIDDEN,), generator=gen, device="cuda", dtype=torch.float32) * 0.1 + 0.5).to(torch.bfloat16))
    lm_head_w = (torch.randn((VOCAB, HIDDEN), generator=gen, device="cuda", dtype=torch.float32) * 0.02).to(torch.bfloat16)

    compositions = [
        ("C0_stock_v0350", False, False, False),
        ("C1_pr76940_stock_gemm2_stock_rms", True, False, False),
        ("C2_pr76940_fixed_gemm2_stock_rms", True, True, False),
        ("C3_pr76940_fixed_gemm2_scaled_rms", True, True, True),
    ]

    out: dict = {
        "environment": env_info,
        "normal_realistic": {},
        "extreme_realistic_w2": {},
        "benchmarks": {},
        "triton_register_counts": {},
    }

    # --- 1) Normal realistic inputs across all 4 compositions + FP64 reference ---
    normal_caps = {}
    for cid, pq, fg, sr in compositions:
        tr, cap = run_composition(
            comp_id=cid, use_pr_quant=pq, use_combined_scale_gemm2=fg, use_max_scaled_rmsnorm=sr,
            pr_quant_kernel=pr_quant_kernel, combined_gemm2_kernel=combined_gemm2_kernel,
            x=x_norm, residual=residual, w1=w1_real, w1_scale=w1_scale_real,
            w2=w2_real, w2_scale=w2_scale_real, topk_weights=topk_weights, topk_ids=topk_ids,
            rms_norm=rms_norm, lm_head_w=lm_head_w, inject_cache1_extreme=False,
        )
        out["normal_realistic"][cid] = tr
        normal_caps[cid] = cap

    ref_n_norm64, ref_n_log64 = fp64_reference_downstream(
        normal_caps["C0_stock_v0350"]["moe_out"], residual, rms_norm.weight, lm_head_w, eps=1e-6
    )
    out["normal_realistic"]["fp64_reference_tok0_argmax"] = int(ref_n_log64[0].argmax().item())
    for cid in [c[0] for c in compositions]:
        out["normal_realistic"][cid]["vs_fp64_normed_tok0"] = compare_vs_fp64(normal_caps[cid]["normed"][0], ref_n_norm64[0])
        out["normal_realistic"][cid]["vs_fp64_logits_tok0"] = compare_vs_fp64(normal_caps[cid]["logits"][0], ref_n_log64[0])
        out["normal_realistic"][cid]["moe_out_vs_C0_max_abs_diff"] = float(
            (normal_caps[cid]["moe_out"].float() - normal_caps["C0_stock_v0350"]["moe_out"].float()).abs().max().item()
        )
        out["normal_realistic"][cid]["logits_vs_C0_max_abs_diff"] = float(
            (normal_caps[cid]["logits"].float() - normal_caps["C0_stock_v0350"]["logits"].float()).abs().max().item()
        )
    print("Normal realistic compositions done", file=sys.stderr)

    # --- 2) Extreme gate=up=2e19 + realistic DeepSeek-V3-calibrated w2 across all 4 compositions + FP64 reference ---
    ext_caps = {}
    for cid, pq, fg, sr in compositions:
        tr, cap = run_composition(
            comp_id=cid, use_pr_quant=pq, use_combined_scale_gemm2=fg, use_max_scaled_rmsnorm=sr,
            pr_quant_kernel=pr_quant_kernel, combined_gemm2_kernel=combined_gemm2_kernel,
            x=x_norm, residual=residual, w1=w1_real, w1_scale=w1_scale_real,
            w2=w2_real, w2_scale=w2_scale_real, topk_weights=topk_weights, topk_ids=topk_ids,
            rms_norm=rms_norm, lm_head_w=lm_head_w, inject_cache1_extreme=True,
        )
        out["extreme_realistic_w2"][cid] = tr
        ext_caps[cid] = cap

    # Exact FP64 downstream reference on the finite C2/C3 moe_out (where GEMM2 stayed finite at ~1e33!)
    ref_e_norm64, ref_e_log64 = fp64_reference_downstream(
        ext_caps["C3_pr76940_fixed_gemm2_scaled_rms"]["moe_out"], residual, rms_norm.weight, lm_head_w, eps=1e-6
    )
    out["extreme_realistic_w2"]["fp64_reference_tok0"] = {
        "normed_l2": float(torch.linalg.norm(ref_e_norm64[0]).item()),
        "normed_max_abs": float(ref_e_norm64[0].abs().max().item()),
        "logits_l2": float(torch.linalg.norm(ref_e_log64[0]).item()),
        "logits_max_abs": float(ref_e_log64[0].abs().max().item()),
        "logits_argmax": int(ref_e_log64[0].argmax().item()),
    }
    for cid in [c[0] for c in compositions]:
        out["extreme_realistic_w2"][cid]["vs_fp64_normed_tok0"] = compare_vs_fp64(ext_caps[cid]["normed"][0], ref_e_norm64[0])
        out["extreme_realistic_w2"][cid]["vs_fp64_logits_tok0"] = compare_vs_fp64(ext_caps[cid]["logits"][0], ref_e_log64[0])
        out["extreme_realistic_w2"][cid]["argmax_matches_fp64"] = (
            out["extreme_realistic_w2"][cid]["logits_tok0_argmax"] == out["extreme_realistic_w2"]["fp64_reference_tok0"]["logits_argmax"]
        )
    print("Extreme realistic compositions done", file=sys.stderr)

    # --- 3) Triton compiled register & spill counts ---
    out["triton_register_counts"] = {
        "stock_fused_moe_kernel": extract_triton_kernel_stats(fused_moe_mod.fused_moe_kernel),
        "combined_scale_fused_moe_kernel": extract_triton_kernel_stats(combined_gemm2_kernel),
        "stock_silu_mul_quant_sorted": extract_triton_kernel_stats(triton_moe._silu_mul_quant_sorted_kernel),
        "literal_pr76940_silu_mul_quant_sorted": extract_triton_kernel_stats(pr_quant_kernel),
        "max_scaled_rmsnorm_kernel": extract_triton_kernel_stats(_max_scaled_rmsnorm_kernel),
    }

    # --- 4) Paired AB/BA latency benchmarks (40 rounds) on H200 ---
    # 4a) Full MoE layer: stock GEMM2 vs combined-scale GEMM2 (both with PR #76940 quantizer, normal inputs)
    kernel_bench, _ = build_modular_kernel(w1_scale_real, w2_scale_real)
    vllm_cfg_b = VllmConfig()
    orig_silu_b = triton_moe._silu_mul_quant_sorted_kernel
    orig_gemm_b = fused_moe_mod.fused_moe_kernel
    try:
        triton_moe._silu_mul_quant_sorted_kernel = pr_quant_kernel

        def run_moe_stock_gemm2():
            fused_moe_mod.fused_moe_kernel = orig_gemm_b
            with set_current_vllm_config(vllm_cfg_b):
                return kernel_bench.apply(
                    x_norm, w1_real, w2_real, topk_weights, topk_ids,
                    activation=MoEActivation.SILU, global_num_experts=E,
                    expert_map=None, apply_router_weight_on_input=False,
                )

        def run_moe_fixed_gemm2():
            fused_moe_mod.fused_moe_kernel = combined_gemm2_kernel
            with set_current_vllm_config(vllm_cfg_b):
                return kernel_bench.apply(
                    x_norm, w1_real, w2_real, topk_weights, topk_ids,
                    activation=MoEActivation.SILU, global_num_experts=E,
                    expert_map=None, apply_router_weight_on_input=False,
                )

        out["benchmarks"]["moe_full_stock_vs_combined_scale_gemm2"] = paired_latency_benchmark(
            run_moe_stock_gemm2, run_moe_fixed_gemm2, rounds=40, warmup=8
        )
    finally:
        triton_moe._silu_mul_quant_sorted_kernel = orig_silu_b
        fused_moe_mod.fused_moe_kernel = orig_gemm_b

    # 4b) RMSNorm: stock vLLM RMSNorm vs max-scaled Triton RMSNorm on (1024, 7168) BF16
    h_bench = (residual + normal_caps["C0_stock_v0350"]["moe_out"]).contiguous()

    def run_rms_stock():
        with set_current_vllm_config(vllm_cfg_b):
            return rms_norm(h_bench)

    def run_rms_scaled():
        return run_max_scaled_rmsnorm(h_bench, rms_norm.weight, eps=1e-6)

    out["benchmarks"]["rmsnorm_1024x7168_stock_vs_max_scaled"] = paired_latency_benchmark(
        run_rms_stock, run_rms_scaled, rounds=60, warmup=10
    )

    out["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    Path("composition_h200.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"DONE in {out['elapsed_sec']}s -> composition_h200.json", file=sys.stderr)


if __name__ == "__main__":
    main()
