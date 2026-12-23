# vLLM BF16 MoE overflow propagation and 3-stage composition verification on H200

**Under induced extreme BF16 inputs (`gate = up = 2e19`), `+inf` propagates through `vLLM v0.35.0` H200 GEMM2, `moe_sum`, and `RMSNorm`, turning all 4,096 logits of the affected token into `NaN` even with PR #76940 applied. Fixing only GEMM2 scale associativity (`tl.dot(a, b) * (a_scale[:, None] * b_scale)`) removes every `NaN` and `+inf`, but stock `RMSNorm` then squares `2.035e36` to `+inf` and silently collapses all 4,096 logits to `0.0` (`rel_l2_err = 1.0`). Composing all three fixes (PR #76940 quantizer + combined-scale GEMM2 + max-scaled `RMSNorm`) restores exact FP64 direction (`cosine_sim = 0.9999973`, `rel_l2_err = 0.00233`, exact `argmax = 3943`).**

At the same time, auditing real trained weights from `deepseek-ai/DeepSeek-V3` (MoE Layer 3 and Layer 60) via exact Cauchy-Schwarz bounds proves that `gate = up = 2e19` is unreachable after a finite `post_attention_layernorm` on the audited experts (`sup |silu(gate) * up| <= 16,163.8`, 34 orders of magnitude below BF16 max), while the real `down_proj` scales (`max 7.50e-4 < 2^-10`) satisfy the weight-scale hypothesis of the formal composition proof.

## 1. Real `deepseek-ai/DeepSeek-V3` reachability audit (`dsv3_bounds.json`)

Using HTTP Range reads of the published FP8 safetensors from `deepseek-ai/DeepSeek-V3` (`hidden_dim = 7168`, `intermediate = 2048`), we computed exact Cauchy-Schwarz upper bounds on `|gate|`, `|up|`, and `|silu(gate) * up|` for any finite hidden state entering `post_attention_layernorm` (`||RMSNorm(h)||_2 <= sqrt(7168) * max|gamma|`), together with the empirical distribution of real `down_proj.weight_scale_inv` across 4 experts per layer:

| Layer (MoE) | `max \|gamma\|` | `\|\|RMSNorm(h)\|\|_2` upper | `sup \|gate\|` (Expert 0) | `sup \|up\|` (Expert 0) | `sup \|silu(gate) * up\|` | Real `down_proj` `w2_scale_inv` (median / max) |
| - | - | - | - | - | - | - |
| Layer 3 | `0.310547` | `26.2922` | `15.2078` | `13.5311` | `205.78` | `9.28e-5` / `5.10e-4` |
| Layer 60 | `0.523438` | `44.3163` | `114.2025` | `141.5362` | `16,163.79` | `1.39e-4` / `7.50e-4` |

- **Reachability boundary:** on these trained DeepSeek-V3 experts after a finite `post_attention_layernorm`, neither FP16 max (`65,504`) nor BF16 max (`3.39e38`) is reachable. The `gate = up = 2e19` case tested below is therefore an induced stress input (relevant for corrupted/unnormalized activations, adversarial inputs, or untrained/diverging checkpoints), not an activation observed during normal DeepSeek-V3 inference.
- **Weight scale grounding:** real trained `down_proj` scales have median `1.39e-4` and max `7.50e-4 < 2^-10` (`9.77e-4`), which directly grounds the `w2_scale` calibration in `composition_gpu.py` and the `b_scale <= 2^-10` hypothesis in `Composition.lean`.

## 2. Four-composition H200 comparison against FP64 (`composition_h200.json`)

The initial propagation study (`gpu.py`, `gpu.json`) reproduced the arithmetic of PR #76940 on an H200 (`vllm/vllm-openai:v0.35.0`) and isolated `SWAP_AB=False` left-associativity as the cause of GEMM2 overflow. To remove any fidelity gap against upstream PR #76940 and measure whether `SWAP_AB` / combined-scale preserves actual numerical values rather than collapsing silently to zero, `composition_gpu.py` patches the **literal installed `v0.35.0` Triton kernel source** directly (exact single-occurrence replacement, SHA-256 `bef28389...` for PR #76940 `_silu_mul_quant_sorted_kernel` and `053c3e94...` for combined-scale `fused_moe_kernel`) and compares all four compositions against an exact FP64 reference on an NVIDIA H200 (`143771 MiB`, SM 9.0, driver `595.91.07`, `vllm 0.35.0`, `torch 2.14.0+cu132`, `triton 3.8.0`, `w2_scale` calibrated to DeepSeek-V3 Layer 60 `median = 1.42e-4`):

| Composition | Quantizer (`lane0`, `scale`) | GEMM2 tok0 slot0 (7,168 ch) | `RMSNorm` tok0 | Logits tok0 (4,096) | vs FP64 logits (`cos` / `rel_l2` / `argmax`) |
| - | - | - | - | - | - |
| `C0` stock `v0.35.0` | `0xfe (-448)`, `+inf` | `3,638 +inf`, `3,530 -inf` | `7,168 NaN` | `4,096 NaN` | `NaN` (`argmax = None`, ref `3943`) |
| `C1` literal PR #76940 + stock GEMM2 + stock `RMSNorm` | `0x78 (+256)`, `2^120` | `61` fin, `3,502 +inf`, `3,605 -inf` | `7,107 NaN`, `61` zero | `4,096 NaN` | `NaN` (`argmax = None`, ref `3943`) |
| `C2` literal PR #76940 + combined-scale GEMM2 + stock `RMSNorm` | `0x78 (+256)`, `2^120` | `7,168` fin (`max 2.035e36`) | `7,168` silent `0.0` | `4,096` silent `0.0` | `rel_l2 = 1.000` (`argmax = 0` WRONG) |
| `C3` literal PR #76940 + combined-scale GEMM2 + max-scaled `RMSNorm` | `0x78 (+256)`, `2^120` | `7,168` fin (`max 2.035e36`) | `7,168` fin (`max 2.3125`) | `4,096` fin (`max 3.21875`) | `cos = 0.9999973` / `rel_l2 = 0.00233` / `argmax = 3943` (EXACT) |

- **Normal realistic inputs (`N(0, 0.1)`):** all four compositions (`C0..C3`) stay 100% finite and match FP64 `argmax = 745`. `C0`, `C1`, and `C2` are bitwise identical (`max_abs_diff = 0.0`); `C3` matches FP64 slightly closer than stock (`cosine_sim = 0.9999961`, `rel_l2_err = 0.00281` vs `0.00322` for `C0`). All other 1,023 tokens (`4,190,208` logits) stay 100% finite in every composition.
- **Why `C2` failed silently:** in `vllm/model_executor/layers/fused_moe/fused_moe.py` (`v0.35.0`, lines 615 to 619), changing `tl.dot(a, b) * a_scale[:, None] * b_scale` to `tl.dot(a, b) * (a_scale[:, None] * b_scale)` prevents the intermediate `256 * 2^120 = 2^128` FP32 overflow and keeps GEMM2 finite (`max 2.035e36`). However, stock `RMSNorm` computes `mean(x^2)` directly in FP32; `(2.035e36)^2 = 4.14e72 > FLT_MAX`, so `rsqrt(+inf) = 0.0` erases the entire hidden vector silently without emitting a single `NaN`.
- **Why `C3` recovered FP64 accuracy:** max-scaled `RMSNorm` computes `m = max_i |x_i|`, normalizes `u_i = x_i / m in [-1, 1]`, and evaluates `u_i / sqrt(mean(u^2) + (eps / m) / m)`. Because `u_i^2 <= 1`, the sum of squares is bounded by `d = 7168` regardless of `m`, preserving the exact unit direction and matching FP64 `argmax = 3943`.

### Paired H200 latency and measurement caveats

- **Full MoE layer (40 paired AB/BA rounds, stock vs combined-scale GEMM2):** `1.01302 ms` vs `1.01229 ms`, median paired delta `-0.211%` (IQR `[-2.09%, +2.02%]`). Parenthesizing `(a_scale[:, None] * b_scale)` adds no measurable latency overhead.
- **`RMSNorm` caveat (`1024x7168`, 60 rounds):** the script measured `0.15024 ms` vs `0.06110 ms` (`-59.9%`), **but** `vLLM` logged `Priority not set for op rms_norm, using native implementation`, meaning the baseline was PyTorch eager `RMSNorm`, not `vLLM`'s fused CUDA C++ `rms_norm` kernel. Do not cite `-59.9%` as a speedup over fused CUDA `RMSNorm`; max-scaling in a fused CUDA kernel adds one extra reduction pass over the row (or register cache pass).
- **Triton register count caveat:** `triton_register_counts` in `composition_h200.json` is empty (`[]`) because `triton 3.8.0` changed the internal `JITFunction.cache` layout inspected by the script.

## 3. Lean 4 + independent `nanoda_bin` composition certification (`Composition.lean`)

`Composition.lean` (zero Mathlib, Lean `v4.34.1`, axioms strictly within `{propext, Quot.sound}`) proves 8 machine-checked theorems over the exact scaled-integer / exponent arithmetic model of the 3-stage pipeline (`Quant -> GEMM2 -> RMSNorm`) and exports `composition.ndjson` for independent verification by `nanoda_bin` on a second clean CI runner without Lean, Z3, or `fpcert`:

| Theorem (`Composition.*`) | Axioms | What it proves |
| - | - | - |
| `quant_outlier_scale_overflows_isolated` | none | `2^8 * 2^120 = 2^128` exceeds binary32 max exponent `127` |
| `gemm2_left_assoc_overflows_any_weight_scale` | none | Left-associative `(256 * 2^120) * b_scale` overflows before `b_scale` is applied |
| `gemm2_combined_scale_stays_finite` | `propext` | Combined scale `256 * (2^120 * b_scale)` stays below `2^127` for all `b_scale <= 2^-10` |
| `rmsnorm_unscaled_squares_overflow` | none | Squaring `O(2^118)` GEMM2 outputs produces `2^236 >= 2^128` (FP32 overflow -> silent zero) |
| `rmsnorm_max_scaled_bounded` | `propext, Quot.sound` | After dividing by `m = max |x_i|`, `sum (x_i / m)^2 <= d` (`7168 << 2^128`) |
| `rmsnorm_scale_invariance_exact` | `propext` | Exact algebraic identity: max-scaled `RMSNorm` with `eps / m^2` equals unscaled `RMSNorm` |
| `composition_end_to_end_safe` | `propext, Quot.sound` | End-to-end 3-stage safety: combined-scale GEMM2 stays finite AND max-scaled `RMSNorm` stays bounded without overflow |
| `deepseek_v3_cauchy_schwarz_gap` | none | Audited DeepSeek-V3 Layer 60 ceiling (`16,164`) stays strictly below FP16 max (`65,504`) and `2e19` |

**Scope boundary:** these theorems certify the exact mathematical scaling and exponent bounds of the 3-stage composition model, not whole-binary CUDA/PTX compiler correctness or arbitrary FP32 rounding error inside tensor-core MMA units.

## 4. Initial propagation capture (`gpu.py`, `gpu.json`)

The initial H200 capture (`gpu.json`, driver `620.70.10`) also documents:
- End-to-end GEMM1-driven extreme (`x[0,0] = 2e21` with no `intermediate_cache1` edit): `4,096 / 4,096` NaN logits in both `v0.35.0` and PR #76940.
- `w2_scale` sweep from `2^-24` to `2^0` under `SWAP_AB=False`: `7,168 / 7,168 +inf` in GEMM2 at every scale.
- Causal `SWAP_AB` control at `w2_scale = 2^-16`: `SWAP_AB=False` gives `7,168 +inf` and `4,096 NaN` logits; `SWAP_AB=True` keeps GEMM2 finite (`max 5.30e32`), where stock `RMSNorm` silently collapses to `0.0`.

## Reproduce

```bash
# Offline CPU check (runs in CI without a GPU): validates pinned SHA-256s, gpu.json,
# composition_h200.json (C0..C3 vs FP64), dsv3_bounds.json, binary32 math, and 5 tamper controls.
python3 verification/vllm_bf16/check.py

# Build Lean 4 composition certificate + run nanoda_bin + deny-all-axioms + tamper controls:
python3 verification/vllm_bf16/cert_build.py /tmp/composition-cert

# Independent replay (stdlib Python + nanoda_bin only, no Lean / Z3 / fpcert):
python3 verification/vllm_bf16/cert_replay.py /tmp/composition-cert

# Fresh live capture on an already provisioned NVIDIA H200 running vllm/vllm-openai:v0.35.0:
python3 verification/vllm_bf16/live.py /tmp/fresh-vllm-h200 --ssh my-h200
```

Omit `--ssh` to run directly inside the `vllm/vllm-openai:v0.35.0` container on an H200. Provisioning and billing stay with the operator.
