"""H200 end-to-end verification of vLLM v0.35.0 vs PR #76940 BF16 MoE overflow propagation.

Runs the real vLLM automatic Triton sorted-A TMA path on NVIDIA H200:
  E=256, local_intermediate=256, hidden=7168, M=1024, top_k=8, BF16, FP8 [128, 128] blocks.
Tracks values stage-by-stage from _silu_mul_quant_sorted_kernel through GEMM2,
expert weighted sum (moe_sum), residual + vLLM RMSNorm, and LM head logits.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import struct
import subprocess
import sys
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


@triton.jit
def _silu_mul_quant_sorted_kernel_pr76940(
    input_ptr,
    output_ptr,
    scale_ptr,
    num_tokens_post_padded_ptr,
    intermediate,
    BLOCK_M: tl.constexpr,
    GROUP_K: tl.constexpr,
):
    """Exact PR #76940 kernel (vllm-project/vllm@237144100459ea95dc4d861af79f33fd7b352f2e)."""
    pid_m = tl.program_id(0)
    pid_g = tl.program_id(1)
    num_valid = tl.load(num_tokens_post_padded_ptr)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < num_valid
    cols = pid_g * GROUP_K + tl.arange(0, GROUP_K)
    base = rows[:, None] * (2 * intermediate)
    gate = tl.load(
        input_ptr + base + cols[None, :], mask=row_mask[:, None], other=0.0
    ).to(tl.float32)
    up = tl.load(
        input_ptr + base + intermediate + cols[None, :],
        mask=row_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    silu = tl.div_rn(gate, 1.0 + tl.extra.cuda.libdevice.exp(-gate))
    silu = silu.to(input_ptr.dtype.element_ty).to(tl.float32)
    if input_ptr.dtype.element_ty == tl.float16:
        dtype_max = 65504.0
    elif input_ptr.dtype.element_ty == tl.bfloat16:
        dtype_max = 3.3895313892515355e38
    else:
        dtype_max = 3.4028234663852886e38
    result = silu * up
    result = tl.minimum(
        tl.maximum(result, -dtype_max, propagate_nan=tl.PropagateNan.ALL),
        dtype_max,
        propagate_nan=tl.PropagateNan.ALL,
    )
    result = result.to(input_ptr.dtype.element_ty).to(tl.float32)
    scale_raw = tl.maximum(tl.max(tl.abs(result), 1), 1e-10) * (1.0 / 448.0)
    scale = tl.math.exp2(tl.ceil(tl.log2(scale_raw)))
    quantized = tl.minimum(
        tl.maximum(
            tl.div_rn(result, scale[:, None]),
            -448.0,
            propagate_nan=tl.PropagateNan.ALL,
        ),
        448.0,
        propagate_nan=tl.PropagateNan.ALL,
    )
    tl.store(
        output_ptr + rows[:, None] * intermediate + cols[None, :],
        quantized.to(output_ptr.dtype.element_ty),
        mask=row_mask[:, None],
    )
    tl.store(
        scale_ptr + rows * (intermediate // GROUP_K) + pid_g,
        scale,
        mask=row_mask,
    )


def f32_hex(val: float) -> str:
    return f"0x{struct.unpack('<I', struct.pack('<f', float(val)))[0]:08x}"


def sha256_tensor(t: torch.Tensor) -> str:
    arr = t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(arr).hexdigest()


def tensor_stats(t: torch.Tensor) -> dict:
    f = t.detach().float()
    nan_cnt = int(torch.isnan(f).sum().item())
    pos_inf_cnt = int(torch.isposinf(f).sum().item())
    neg_inf_cnt = int(torch.isneginf(f).sum().item())
    fin_mask = torch.isfinite(f)
    fin_cnt = int(fin_mask.sum().item())
    max_abs = float(f[fin_mask].abs().max().item()) if fin_cnt > 0 else None
    return {
        "shape": list(t.shape),
        "dtype": str(t.dtype),
        "numel": int(t.numel()),
        "finite": fin_cnt,
        "pos_inf": pos_inf_cnt,
        "neg_inf": neg_inf_cnt,
        "nan": nan_cnt,
        "max_abs_finite": max_abs,
    }


def quantize_weights_block_fp8(w: torch.Tensor, block_n: int = 128, block_k: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [E, N, K] weights into 128x128 FP8 E4M3FN blocks with FP32 scales."""
    e, n, k = w.shape
    assert n % block_n == 0 and k % block_k == 0
    wf = w.float().view(e, n // block_n, block_n, k // block_k, block_k)
    amax = wf.abs().amax(dim=(2, 4)).clamp(min=1e-12)
    scale = (amax / 448.0).to(torch.float32)  # [E, N//128, K//128]
    q = (wf / scale[:, :, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.view(e, n, k).contiguous(), scale.contiguous()


def build_modular_kernel(w1_scale: torch.Tensor, w2_scale: torch.Tensor) -> tuple[FusedMoEKernel, triton_moe.TritonExperts]:
    quant_config = fp8_w8a8_moe_quant_config(
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        block_shape=BLOCK_SHAPE,
    )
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
    prep_fin = maybe_make_prepare_finalize(
        moe=moe_config,
        quant_config=quant_config,
        allow_new_interface=True,
        use_monolithic=False,
    )
    kernel = FusedMoEKernel(prep_fin, experts)
    return kernel, experts


def run_single_scenario(
    *,
    scenario_name: str,
    variant: str,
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
    inject_cache1_extreme: bool = False,
    force_swap_ab: bool | None = None,
) -> tuple[dict, dict[str, torch.Tensor]]:
    orig_silu_kernel = triton_moe._silu_mul_quant_sorted_kernel
    orig_invoke = triton_moe.invoke_fused_moe_triton_kernel
    orig_swap_fn = fused_moe_mod.enable_swap_ab

    trace: dict = {
        "scenario": scenario_name,
        "variant": variant,
        "gemm1_c_is_sorted": False,
        "gemm2_a_is_sorted": False,
        "silu_sorted_called": False,
        "down_config": None,
        "swap_ab_used": None,
    }
    captured_tensors: dict[str, torch.Tensor] = {}

    def wrapped_invoke(*args, **kwargs):
        c_is_sorted = kwargs.get("C_is_sorted", False)
        a_is_sorted = kwargs.get("A_is_sorted", False)
        if c_is_sorted:
            trace["gemm1_c_is_sorted"] = True
            ret = orig_invoke(*args, **kwargs)
            # args: (A, B, C, A_scale, B_scale, topk_weights, sorted_token_ids, ...)
            c_buf = args[2]
            sorted_token_ids = args[6]
            # Find sorted row corresponding to token 0, topk slot 0 (token_slot_id == 0)
            matches = (sorted_token_ids == 0).nonzero(as_tuple=False)
            assert matches.numel() > 0, "token 0 slot 0 not found in sorted_token_ids"
            target_srow = int(matches[0, 0].item())
            trace["target_sorted_row"] = target_srow
            if inject_cache1_extreme:
                # Set all 128 lanes of group 0 to neighbor baseline (gate=4.0, up=1.0),
                # then lane 0 to BF16 2e19 for both gate and up (matching PR #76940 test).
                c_buf[target_srow, 0, :128] = 4.0
                c_buf[target_srow, 0, INTER : INTER + 128] = 1.0
                c_buf[target_srow, 0, 0] = torch.tensor(2.0e19, dtype=torch.bfloat16, device=c_buf.device)
                c_buf[target_srow, 0, INTER] = torch.tensor(2.0e19, dtype=torch.bfloat16, device=c_buf.device)
            trace["cache1_target_gate0"] = float(c_buf[target_srow, 0, 0].float().item())
            trace["cache1_target_up0"] = float(c_buf[target_srow, 0, INTER].float().item())
            return ret

        if a_is_sorted:
            trace["gemm2_a_is_sorted"] = True
            trace["silu_sorted_called"] = True
            a_q = args[0]  # qintermediate_cache2 [num_sorted_rows, INTER] fp8
            c_gemm2 = args[2]  # intermediate_cache3 [M, TOPK, HIDDEN] bf16
            a_scale = args[3]  # a2q_scale [num_sorted_rows, INTER//128] fp32
            down_cfg = args[11]
            trace["down_config"] = dict(down_cfg)
            trow = trace["target_sorted_row"]
            q_row = a_q[trow, :128].detach().cpu()
            q_bytes = q_row.view(torch.uint8).tolist()
            q_f32 = q_row.float()
            s_val = float(a_scale[trow, 0].item())
            manual_dequant = q_f32 * s_val
            trace["quant_target_row"] = {
                "lane0_fp8_byte": f"0x{q_bytes[0]:02x}",
                "lane0_fp8_val": float(q_f32[0].item()),
                "group0_scale_f32": s_val if not (s_val != s_val or abs(s_val) == float("inf")) else str(s_val),
                "group0_scale_hex": f32_hex(s_val),
                "manual_dequant_lane0_is_posinf": bool(torch.isposinf(manual_dequant[0]).item()),
                "manual_dequant_lane0_is_nan": bool(torch.isnan(manual_dequant[0]).item()),
                "manual_dequant_neighbors_nan": int(torch.isnan(manual_dequant[1:]).sum().item()),
                "manual_dequant_neighbors_finite": int(torch.isfinite(manual_dequant[1:]).sum().item()),
                "q_neighbors_nan": int(torch.isnan(q_f32[1:]).sum().item()),
            }

            if force_swap_ab is not None:
                fused_moe_mod.enable_swap_ab = lambda bm, bn: force_swap_ab
                trace["swap_ab_used"] = bool(force_swap_ab)
            else:
                trace["swap_ab_used"] = bool(orig_swap_fn(down_cfg["BLOCK_SIZE_M"], down_cfg["BLOCK_SIZE_N"]))
            try:
                ret = orig_invoke(*args, **kwargs)
            finally:
                fused_moe_mod.enable_swap_ab = orig_swap_fn

            captured_tensors["gemm2_tok0_slot0"] = c_gemm2[0, 0].detach().clone()
            trace["gemm2_tok0_slot0"] = tensor_stats(c_gemm2[0, 0])
            trace["gemm2_tok0_all_slots"] = tensor_stats(c_gemm2[0])
            trace["gemm2_other_tokens"] = tensor_stats(c_gemm2[1:])
            return ret

        return orig_invoke(*args, **kwargs)

    try:
        if variant == "pr76940":
            triton_moe._silu_mul_quant_sorted_kernel = _silu_mul_quant_sorted_kernel_pr76940
        else:
            triton_moe._silu_mul_quant_sorted_kernel = orig_silu_kernel

        kernel, experts = build_modular_kernel(w1_scale, w2_scale)
        assert isinstance(experts, triton_moe.TritonExperts)
        vllm_cfg = VllmConfig()

        with set_current_vllm_config(vllm_cfg):
            with patch.object(triton_moe, "invoke_fused_moe_triton_kernel", side_effect=wrapped_invoke):
                moe_out = kernel.apply(
                    x,
                    w1,
                    w2,
                    topk_weights,
                    topk_ids,
                    activation=MoEActivation.SILU,
                    global_num_experts=E,
                    expert_map=None,
                    apply_router_weight_on_input=False,
                )

            # Downstream layer path: residual add -> vLLM RMSNorm -> LM head logits
            hidden_after_res = residual + moe_out
            normed = rms_norm(hidden_after_res)
            logits = F.linear(normed, lm_head_w)
        torch.cuda.synchronize()

        captured_tensors["moe_out"] = moe_out.detach().clone()
        captured_tensors["normed"] = normed.detach().clone()
        captured_tensors["logits"] = logits.detach().clone()

        trace["moe_sum_tok0"] = tensor_stats(moe_out[0])
        trace["moe_sum_other_tokens"] = tensor_stats(moe_out[1:])
        trace["rmsnorm_tok0"] = tensor_stats(normed[0])
        trace["rmsnorm_other_tokens"] = tensor_stats(normed[1:])
        trace["logits_tok0"] = tensor_stats(logits[0])
        trace["logits_other_tokens"] = tensor_stats(logits[1:])
        trace["hashes"] = {
            "moe_out_sha256": sha256_tensor(moe_out),
            "normed_sha256": sha256_tensor(normed),
            "logits_sha256": sha256_tensor(logits),
        }
        if trace["logits_tok0"]["finite"] == VOCAB:
            trace["logits_tok0_argmax"] = int(logits[0].float().argmax().item())
        else:
            trace["logits_tok0_argmax"] = None
    finally:
        triton_moe._silu_mul_quant_sorted_kernel = orig_silu_kernel
        fused_moe_mod.enable_swap_ab = orig_swap_fn

    return trace, captured_tensors


def main() -> None:
    t_start = time.perf_counter()
    torch.set_default_device("cuda")
    init_workspace_manager(torch.device("cuda"))
    torch.manual_seed(20261223)

    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version,name,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()
    dev_name = torch.cuda.get_device_name(0)
    cc = list(torch.cuda.get_device_capability(0))

    triton_moe_src = Path(inspect.getsourcefile(triton_moe)).read_bytes()
    fused_moe_src = Path(inspect.getsourcefile(fused_moe_mod)).read_bytes()

    env_info = {
        "device_name": dev_name,
        "compute_capability": cc,
        "nvidia_smi": driver,
        "vllm_version": getattr(vllm, "__version__", "unknown"),
        "torch_version": torch.__version__,
        "triton_version": triton.__version__,
        "cuda_version": torch.version.cuda,
        "is_deep_gemm_e8m0_used": bool(is_deep_gemm_e8m0_used()),
        "VLLM_USE_DEEP_GEMM_E8M0": os.environ.get("VLLM_USE_DEEP_GEMM_E8M0"),
        "enable_swap_ab_64_128": bool(fused_moe_mod.enable_swap_ab(64, 128)),
        "triton_moe_py_sha256": hashlib.sha256(triton_moe_src).hexdigest(),
        "fused_moe_py_sha256": hashlib.sha256(fused_moe_src).hexdigest(),
        "shape": {
            "M": M,
            "E": E,
            "hidden": HIDDEN,
            "local_intermediate": INTER,
            "top_k": TOPK,
            "vocab": VOCAB,
            "block_shape": BLOCK_SHAPE,
            "dtype": "bfloat16",
        },
    }
    print("ENV:", json.dumps(env_info, indent=2), file=sys.stderr)

    # Shared deterministic tensors
    gen = torch.Generator(device="cuda").manual_seed(42)
    x_norm = (torch.randn((M, HIDDEN), generator=gen, device="cuda", dtype=torch.float32) * 0.1).to(torch.bfloat16)
    residual = (torch.randn((M, HIDDEN), generator=gen, device="cuda", dtype=torch.float32) * 0.1).to(torch.bfloat16)

    # Realistic weights (std = 0.02, DeepSeek-V3 style) quantized to 128x128 FP8
    w1_fp32 = torch.randn((E, 2 * INTER, HIDDEN), generator=gen, device="cuda", dtype=torch.float32) * 0.02
    w1_real, w1_scale_real = quantize_weights_block_fp8(w1_fp32)
    del w1_fp32
    w2_fp32 = torch.randn((E, HIDDEN, INTER), generator=gen, device="cuda", dtype=torch.float32) * 0.02
    w2_real, w2_scale_real = quantize_weights_block_fp8(w2_fp32)
    del w2_fp32

    env_info["realistic_w2_scale_stats"] = {
        "min": float(w2_scale_real.min().item()),
        "median": float(w2_scale_real.median().item()),
        "max": float(w2_scale_real.max().item()),
    }

    # Deterministic routing: token 0 slot 0 goes to expert 0 with distinct experts for slots 0..7
    topk_ids = torch.randint(0, E, (M, TOPK), generator=gen, device="cuda", dtype=torch.int32)
    topk_ids[0] = torch.arange(TOPK, device="cuda", dtype=torch.int32)
    router_logits = torch.randn((M, E), generator=gen, device="cuda", dtype=torch.float32)
    topk_weights = torch.softmax(router_logits[:, :TOPK], dim=-1).to(torch.float32).contiguous()

    with set_current_vllm_config(VllmConfig()):
        rms_norm = RMSNorm(HIDDEN, eps=1e-6).to(device="cuda", dtype=torch.bfloat16)
    lm_head_w = (torch.randn((VOCAB, HIDDEN), generator=gen, device="cuda", dtype=torch.float32) * 0.02).to(torch.bfloat16)

    results: dict = {"environment": env_info, "scenarios": {}, "scale_sweep": {}, "swap_ab_control": {}, "determinism_check": {}}

    # 1) Normal realistic inputs: v0.35.0 vs PR #76940 parity
    s1_base, t1_base = run_single_scenario(
        scenario_name="normal_realistic",
        variant="v0.35.0",
        x=x_norm, residual=residual, w1=w1_real, w1_scale=w1_scale_real,
        w2=w2_real, w2_scale=w2_scale_real, topk_weights=topk_weights, topk_ids=topk_ids,
        rms_norm=rms_norm, lm_head_w=lm_head_w,
    )
    s1_pr, t1_pr = run_single_scenario(
        scenario_name="normal_realistic",
        variant="pr76940",
        x=x_norm, residual=residual, w1=w1_real, w1_scale=w1_scale_real,
        w2=w2_real, w2_scale=w2_scale_real, topk_weights=topk_weights, topk_ids=topk_ids,
        rms_norm=rms_norm, lm_head_w=lm_head_w,
    )
    results["scenarios"]["normal_realistic"] = {
        "v0.35.0": s1_base,
        "pr76940": s1_pr,
        "bitwise_equal": {
            "moe_out": bool(torch.equal(t1_base["moe_out"], t1_pr["moe_out"])),
            "normed": bool(torch.equal(t1_base["normed"], t1_pr["normed"])),
            "logits": bool(torch.equal(t1_base["logits"], t1_pr["logits"])),
        },
    }
    print("S1 normal_realistic done:", results["scenarios"]["normal_realistic"]["bitwise_equal"], file=sys.stderr)

    # 2) Extreme gate=up=2e19 injected into cache1 + REALISTIC w2 (std=0.02, w2_scale ~ 1e-4)
    s2_base, _ = run_single_scenario(
        scenario_name="extreme_injected_realistic_w2",
        variant="v0.35.0",
        x=x_norm, residual=residual, w1=w1_real, w1_scale=w1_scale_real,
        w2=w2_real, w2_scale=w2_scale_real, topk_weights=topk_weights, topk_ids=topk_ids,
        rms_norm=rms_norm, lm_head_w=lm_head_w, inject_cache1_extreme=True,
    )
    s2_pr, _ = run_single_scenario(
        scenario_name="extreme_injected_realistic_w2",
        variant="pr76940",
        x=x_norm, residual=residual, w1=w1_real, w1_scale=w1_scale_real,
        w2=w2_real, w2_scale=w2_scale_real, topk_weights=topk_weights, topk_ids=topk_ids,
        rms_norm=rms_norm, lm_head_w=lm_head_w, inject_cache1_extreme=True,
    )
    results["scenarios"]["extreme_injected_realistic_w2"] = {"v0.35.0": s2_base, "pr76940": s2_pr}
    print("S2 extreme_injected_realistic_w2 done", file=sys.stderr)

    # 3) End-to-end GEMM1-driven extreme (NO injection into cache1):
    # Drive expert 0 gate[0] and up[0] to ~2e19 directly from x[0, 0] via real GEMM1!
    x_e2e = x_norm.clone()
    x_e2e[0, :128] = 0.0
    x_e2e[0, 0] = torch.tensor(2.0e21, dtype=torch.bfloat16, device="cuda")
    w1_e2e = w1_real.clone()
    w1_scale_e2e = w1_scale_real.clone()
    # Expert 0, block (0, 0) for gate row 0 and block (2, 0) for up row 256:
    # Make column 0 produce ~2e19 when multiplied by x_e2e[0, 0]=2e21 (factor ~0.01)
    w1_e2e[0, 0, :128] = 0.0
    w1_e2e[0, 0, 0] = torch.tensor(1.0, dtype=torch.float8_e4m3fn, device="cuda")
    w1_scale_e2e[0, 0, 0] = 0.01
    w1_e2e[0, INTER, :128] = 0.0
    w1_e2e[0, INTER, 0] = torch.tensor(1.0, dtype=torch.float8_e4m3fn, device="cuda")
    w1_scale_e2e[0, INTER // 128, 0] = 0.01
    s3_base, _ = run_single_scenario(
        scenario_name="extreme_e2e_gemm1_realistic_w2",
        variant="v0.35.0",
        x=x_e2e, residual=residual, w1=w1_e2e, w1_scale=w1_scale_e2e,
        w2=w2_real, w2_scale=w2_scale_real, topk_weights=topk_weights, topk_ids=topk_ids,
        rms_norm=rms_norm, lm_head_w=lm_head_w, inject_cache1_extreme=False,
    )
    s3_pr, _ = run_single_scenario(
        scenario_name="extreme_e2e_gemm1_realistic_w2",
        variant="pr76940",
        x=x_e2e, residual=residual, w1=w1_e2e, w1_scale=w1_scale_e2e,
        w2=w2_real, w2_scale=w2_scale_real, topk_weights=topk_weights, topk_ids=topk_ids,
        rms_norm=rms_norm, lm_head_w=lm_head_w, inject_cache1_extreme=False,
    )
    results["scenarios"]["extreme_e2e_gemm1_realistic_w2"] = {"v0.35.0": s3_base, "pr76940": s3_pr}
    print("S3 extreme_e2e_gemm1_realistic_w2 done", file=sys.stderr)

    # 4) Induced unit w2 (+1.0, scale=1.0) on expert 0
    w2_unit_pos = w2_real.clone()
    w2_unit_pos[0, :, :128] = torch.tensor(1.0, dtype=torch.float8_e4m3fn, device="cuda")
    w2_scale_unit = w2_scale_real.clone()
    w2_scale_unit[0, :, 0] = 1.0
    s4_base, _ = run_single_scenario(
        scenario_name="extreme_injected_unit_w2_pos",
        variant="v0.35.0",
        x=x_norm, residual=residual, w1=w1_real, w1_scale=w1_scale_real,
        w2=w2_unit_pos, w2_scale=w2_scale_unit, topk_weights=topk_weights, topk_ids=topk_ids,
        rms_norm=rms_norm, lm_head_w=lm_head_w, inject_cache1_extreme=True,
    )
    s4_pr, _ = run_single_scenario(
        scenario_name="extreme_injected_unit_w2_pos",
        variant="pr76940",
        x=x_norm, residual=residual, w1=w1_real, w1_scale=w1_scale_real,
        w2=w2_unit_pos, w2_scale=w2_scale_unit, topk_weights=topk_weights, topk_ids=topk_ids,
        rms_norm=rms_norm, lm_head_w=lm_head_w, inject_cache1_extreme=True,
    )
    results["scenarios"]["extreme_injected_unit_w2_pos"] = {"v0.35.0": s4_base, "pr76940": s4_pr}
    print("S4 extreme_injected_unit_w2_pos done", file=sys.stderr)

    # 5) Induced unit w2 mixed signs (+1.0 even channels, -1.0 odd channels, scale=1.0)
    w2_unit_mix = w2_unit_pos.clone()
    w2_unit_mix[0, 1::2, :128] = torch.tensor(-1.0, dtype=torch.float8_e4m3fn, device="cuda")
    s5_base, _ = run_single_scenario(
        scenario_name="extreme_injected_unit_w2_mixed",
        variant="v0.35.0",
        x=x_norm, residual=residual, w1=w1_real, w1_scale=w1_scale_real,
        w2=w2_unit_mix, w2_scale=w2_scale_unit, topk_weights=topk_weights, topk_ids=topk_ids,
        rms_norm=rms_norm, lm_head_w=lm_head_w, inject_cache1_extreme=True,
    )
    s5_pr, _ = run_single_scenario(
        scenario_name="extreme_injected_unit_w2_mixed",
        variant="pr76940",
        x=x_norm, residual=residual, w1=w1_real, w1_scale=w1_scale_real,
        w2=w2_unit_mix, w2_scale=w2_scale_unit, topk_weights=topk_weights, topk_ids=topk_ids,
        rms_norm=rms_norm, lm_head_w=lm_head_w, inject_cache1_extreme=True,
    )
    results["scenarios"]["extreme_injected_unit_w2_mixed"] = {"v0.35.0": s5_base, "pr76940": s5_pr}
    print("S5 extreme_injected_unit_w2_mixed done", file=sys.stderr)

    # 6) w2_scale sweep on PR #76940 (w2 = +1.0 on expert 0, gate=up=2e19)
    # Pinpoints exact overflow boundary in real GEMM2 on H200!
    for exp_pow in (-24, -16, -10, -8, -4, -1, 0):
        sc_val = float(2.0 ** exp_pow)
        w2_s = w2_scale_real.clone()
        w2_s[0, :, 0] = sc_val
        tr, _ = run_single_scenario(
            scenario_name=f"sweep_w2_scale_2e{exp_pow}",
            variant="pr76940",
            x=x_norm, residual=residual, w1=w1_real, w1_scale=w1_scale_real,
            w2=w2_unit_pos, w2_scale=w2_s, topk_weights=topk_weights, topk_ids=topk_ids,
            rms_norm=rms_norm, lm_head_w=lm_head_w, inject_cache1_extreme=True,
        )
        results["scale_sweep"][f"2^{exp_pow}"] = {
            "w2_scale": sc_val,
            "swap_ab_used": tr["swap_ab_used"],
            "gemm2_tok0_slot0": tr["gemm2_tok0_slot0"],
            "moe_sum_tok0": tr["moe_sum_tok0"],
            "rmsnorm_tok0": tr["rmsnorm_tok0"],
            "logits_tok0": tr["logits_tok0"],
        }
    print("S6 scale_sweep done", file=sys.stderr)

    # 7) Causal SWAP_AB control at w2_scale = 2^-16 (realistic magnitude ~1.5e-5) with w2 = +1.0
    w2_s_ctrl = w2_scale_real.clone()
    w2_s_ctrl[0, :, 0] = float(2.0 ** -16)
    for swap_val in (False, True):
        tr, _ = run_single_scenario(
            scenario_name=f"swap_ab_control_{swap_val}",
            variant="pr76940",
            x=x_norm, residual=residual, w1=w1_real, w1_scale=w1_scale_real,
            w2=w2_unit_pos, w2_scale=w2_s_ctrl, topk_weights=topk_weights, topk_ids=topk_ids,
            rms_norm=rms_norm, lm_head_w=lm_head_w, inject_cache1_extreme=True,
            force_swap_ab=swap_val,
        )
        results["swap_ab_control"][f"SWAP_AB={swap_val}"] = {
            "w2_scale": float(2.0 ** -16),
            "gemm2_tok0_slot0": tr["gemm2_tok0_slot0"],
            "moe_sum_tok0": tr["moe_sum_tok0"],
            "rmsnorm_tok0": tr["rmsnorm_tok0"],
            "logits_tok0": tr["logits_tok0"],
        }
    print("S7 swap_ab_control done", file=sys.stderr)

    # 8) Determinism check: second independent pass of S1 & S2 on PR #76940
    s1_pr_r2, _ = run_single_scenario(
        scenario_name="normal_realistic_repeat",
        variant="pr76940",
        x=x_norm, residual=residual, w1=w1_real, w1_scale=w1_scale_real,
        w2=w2_real, w2_scale=w2_scale_real, topk_weights=topk_weights, topk_ids=topk_ids,
        rms_norm=rms_norm, lm_head_w=lm_head_w,
    )
    s2_pr_r2, _ = run_single_scenario(
        scenario_name="extreme_injected_realistic_w2_repeat",
        variant="pr76940",
        x=x_norm, residual=residual, w1=w1_real, w1_scale=w1_scale_real,
        w2=w2_real, w2_scale=w2_scale_real, topk_weights=topk_weights, topk_ids=topk_ids,
        rms_norm=rms_norm, lm_head_w=lm_head_w, inject_cache1_extreme=True,
    )
    results["determinism_check"] = {
        "normal_realistic_hashes_match": s1_pr["hashes"] == s1_pr_r2["hashes"],
        "extreme_realistic_w2_hashes_match": s2_pr["hashes"] == s2_pr_r2["hashes"],
    }
    results["elapsed_sec"] = round(time.perf_counter() - t_start, 2)

    out_path = Path("gpu.json")
    out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"DONE in {results['elapsed_sec']}s -> gpu.json", file=sys.stderr)


if __name__ == "__main__":
    main()
