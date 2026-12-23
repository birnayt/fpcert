# vLLM BF16 MoE overflow propagation on H200

**Yes, under induced extreme BF16 inputs (`gate = up = 2e19`), `+inf` reaches GEMM2, `moe_sum`, `RMSNorm`, and turns all 4,096 logits of the affected token into `NaN` on real NVIDIA H200 `vLLM v0.35.0`, even with PR #76940 applied and even with realistic weight scales (`std = 0.02`, `w2_scale ~ 1.8e-4`).**

The root cause is the left-associative scale multiplication order inside `fused_moe_kernel` when `SWAP_AB=False`: `tl.dot(a, b) * a_scale[:, None] * b_scale` evaluates `(tl.dot(a, b) * 2^120)` before multiplying by `b_scale`. Flipping only the order (`SWAP_AB=True`, which multiplies by `b_scale` first) keeps all 7,168 GEMM2 channels, `moe_sum`, `RMSNorm`, and all 4,096 logits finite at `w2_scale = 2^-16`.

## Environment and automatic dispatch

- Hardware: one NVIDIA H200 (`143771 MiB`, SM 9.0, driver `620.70.10`), Docker image `vllm/vllm-openai:v0.35.0`.
- Software: `vllm 0.35.0` (`4cc0dd4cb95e7cbe783e2532778520cfda95b914`), `torch 2.14.0+cu132`, `triton 3.8.0`, `VLLM_USE_DEEP_GEMM_E8M0=1` (`is_deep_gemm_e8m0_used() == True`).
- Shape: `M = 1024` tokens, `E = 256` experts, `top_k = 8`, local intermediate `256`, hidden `7168`, BF16 activations, `128x128` FP8 E4M3FN weight blocks, `vLLM RMSNorm(7168, eps=1e-6)`, and a `(4096, 7168)` BF16 LM head.
- On this H200 shape, `TritonExperts.apply()` automatically selects `E=256,N=256,device_name=NVIDIA_H200,dtype=fp8_w8a8,block_shape=[128,128]_down.json` (`"1024"` entry: `BLOCK_SIZE_M=64, BLOCK_SIZE_N=128, BLOCK_SIZE_K=128, USE_TMA=true`), sets `use_sorted_a = True`, invokes `_silu_mul_quant_sorted_kernel`, and runs GEMM2 with `A_is_sorted=True` and `enable_swap_ab(64, 128) == False`.
- All hashes matched across repeated passes (`determinism_check`: `True` for both normal and extreme cases). The other 1,023 tokens stayed 100% finite (`4,190,208 / 4,190,208` logits) in every scenario.

## Results: v0.35.0 vs PR #76940

| Scenario | Variant | `_silu_mul_quant_sorted` (lane 0, scale) | GEMM2 tok0 slot0 (7168 ch) | `moe_sum` tok0 | `RMSNorm` tok0 | Logits tok0 (4096) |
| --- | --- | --- | --- | --- | --- | --- |
| Normal realistic (`N(0,0.1)`, `w2 std=0.02`) | `v0.35.0` | `0x35`, `2^-12` | `7168` finite | `7168` finite | `7168` finite | `4096` finite (`argmax=1555`) |
| Normal realistic (`N(0,0.1)`, `w2 std=0.02`) | `PR #76940` | `0x35`, `2^-12` | `7168` finite | `7168` finite | `7168` finite | `4096` finite (bitwise identical) |
| Induced `gate=up=2e19` + realistic `w2` (`scale ~1.8e-4`) | `v0.35.0` | `0xfe (-448)`, `+inf` | `3638 +inf`, `3530 -inf` | `3638 +inf`, `3530 -inf` | `7168 NaN` | `4096 NaN` |
| Induced `gate=up=2e19` + realistic `w2` (`scale ~1.8e-4`) | `PR #76940` | `0x78 (+256)`, `2^120` | `61` fin, `3502 +inf`, `3605 -inf` | `61` fin, `3502 +inf`, `3605 -inf` | `61` zero, `7107 NaN` | `4096 NaN` |
| End-to-end GEMM1 (`x[0,0]=2e21`) + realistic `w2` | `v0.35.0` | `0xfe`, `+inf` | `1834 +inf`, `1759 -inf`, `3575 NaN` | `7168 NaN` | `7168 NaN` | `4096 NaN` |
| End-to-end GEMM1 (`x[0,0]=2e21`) + realistic `w2` | `PR #76940` | `0x78`, `2^120` | `1746 +inf`, `1826 -inf`, `3596 NaN` | `7168 NaN` | `7168 NaN` | `4096 NaN` |
| Induced `gate=up=2e19` + unit `w2=+1.0` (`scale=1.0`) | `v0.35.0` | `0xfe (-448)`, `+inf` | `7168 -inf` (sign flip) | `7168 -inf` | `7168 NaN` | `4096 NaN` |
| Induced `gate=up=2e19` + unit `w2=+1.0` (`scale=1.0`) | `PR #76940` | `0x78 (+256)`, `2^120` | `7168 +inf` (sign kept) | `7168 +inf` | `7168 NaN` | `4096 NaN` |

## Causal check: why realistic `w2_scale` still overflowed

In `vllm/model_executor/layers/fused_moe/fused_moe.py` (`v0.35.0`, lines 615 to 619), block-scaled FP8 GEMM2 executes:

```python
if SWAP_AB:
    accumulator += tl.dot(b, a) * b_scale * a_scale[None, :]
else:
    accumulator += tl.dot(a, b) * a_scale[:, None] * b_scale
```

Because `enable_swap_ab(64, 128)` is `False` on H200, Python/Triton parses `tl.dot(a, b) * a_scale[:, None] * b_scale` left-to-right as `(tl.dot(a, b) * a_scale[:, None]) * b_scale`. With `q = 256.0` (`0x78`), any weight `|w2| >= 1.0` makes `|tl.dot(a, b)| >= 256.0`, so `256.0 * 2^120 = 2^128` overflows FP32 to `+/-inf` before `b_scale` is ever applied.

Sweeping `w2_scale` from `2^-24` (`5.96e-8`) to `1.0` with `w2 = +1.0` confirmed `7168 / 7168 +inf` in GEMM2 and `4096 / 4096 NaN` logits at every single scale under `SWAP_AB=False`. Forcing only `SWAP_AB=True` at `w2_scale = 2^-16` (`1.53e-5`, realistic magnitude) flipped the result completely:

| Diagnostic control (`PR #76940`, `w2=+1.0`, `w2_scale=2^-16`) | GEMM2 tok0 slot0 | `moe_sum` tok0 | `RMSNorm` tok0 | Logits tok0 |
| --- | --- | --- | --- | --- |
| `SWAP_AB=False` (stock H200 `v0.35.0`) | `7168 +inf` | `7168 +inf` | `7168 NaN` | `4096 NaN` |
| `SWAP_AB=True` (`b_scale` applied before `a_scale`) | `7168` finite (`max 5.30e32`) | `7168` finite (`max 5.30e32`) | `7168` finite (`0.0`) | `4096` finite (`0.0`) |

*(Note: under `SWAP_AB=True`, `RMSNorm` still squares `5.30e32` to `+inf` in FP32 variance, so `x / sqrt(inf)` produces finite `0.0` rather than `NaN`.)*

## Distinguishing realistic weights, induced inputs, and production evidence

- **Realistic weights:** `w1`, `w2`, and `lm_head` in `normal_realistic`, `extreme_injected_realistic_w2`, and `extreme_e2e_gemm1_realistic_w2` are sampled from `N(0, 0.02)` and quantized in `128x128` FP8 blocks (`w2_scale` median `1.83e-4`). Normal inputs (`N(0, 0.1)`) match bit-for-bit between `v0.35.0` and `PR #76940` with zero `inf` or `NaN`.
- **Induced extreme inputs:** triggering `gate = up = 2e19` in BF16 requires either injecting `2e19` into `intermediate_cache1` or feeding a `2e21` BF16 outlier into `hidden_states`. Both are artificial stress inputs, not activations observed from a trained checkpoint.
- **Production evidence:** no trained LLM checkpoint or serving workload was loaded. This experiment proves an architectural mechanism in the real `vLLM v0.35.0` H200 Triton path: PR #76940 eliminates the FP16 overflow sign-flip, the `NaN`-swallowing clamp, and the `127/128` quantizer `NaN` poisoning, but for BF16 `2e19` overflow specifically, left-associative `(dot * a_scale) * b_scale` in H200 GEMM2 still turns the `2^120` activation scale into `+/-inf` and downstream `RMSNorm` / logit `NaN`s even with realistic weight scales.

## Reproduce

```bash
# Offline CPU check (runs in CI without a GPU): validates gpu.json hashes, binary32 scale-order math, and 3 tamper controls.
python3 verification/vllm_bf16/check.py

# Fresh live capture on an already provisioned NVIDIA H200 running vllm/vllm-openai:v0.35.0:
python3 verification/vllm_bf16/live.py /tmp/fresh-vllm-h200 --ssh my-h200
```

Omit `--ssh` to run directly inside the `vllm/vllm-openai:v0.35.0` container on an H200. Provisioning and billing stay with the operator. These results are empirical GPU observations plus a pure binary32 replay check; they are separate from the Lean 4 proofs in [`../quant/README.md`](../quant/README.md).
