# Upstream Engineering and Review Lessons

This log captures empirical lessons from real maintainer reviews on production numerical and GPU kernel repositories. These observations directly shaped `fpcert`'s register-pressure checks, witness severity triage, and verification workflow.

## 1. Register Pressure in Hot Attention and GEMM Kernels

In GPU attention and GEMM kernels (where warp or threadgroup occupancy already operates near the register-file limit), adding live register arrays inside an inner loop to handle a rare edge case (such as an all-masked softmax row) risks occupancy drops and spills in production, even when short microbenchmarks show neutral or slightly faster latency.

Engineering guidelines and whole-kernel checks supported by `fpcert verify-ir`:
1. Avoid introducing extra live registers inside hot inner loops of attention (`SDPA`, `FlashAttention`, `MLA`), `GEMM`/`MMA`/`WGMMA`, and tiled reductions; move edge-case guards to the epilogue or use branchless instructions (`selp`, `clamp`, reused buffers) that preserve or reduce register count.
2. Compile both original and patched kernels with `ptxas -v` and pass the logs to `fpcert verify-ir --orig-ptxas-v ... --patched-ptxas-v ...` to check whole-kernel deltas (`regs_delta <= 0`, `spill_stores_delta == 0`, `stack_frame_delta == 0`). Note that `fpcert` compares whole-kernel register and spill counts from PTX and user-supplied `ptxas -v` logs rather than performing per-loop register liveness analysis.
3. When physical registers, spills, or stack-frame bytes increase in a hot attention/GEMM kernel, `fpcert` raises `REGISTER_PRESSURE_RISK` (`requires_mandatory_human_review = true`); when `ptxas -v` data is missing for a hot attention/GEMM kernel, `fpcert` fails closed with `REGISTER_PRESSURE_UNVERIFIED`.

## 2. Patterns from Upstream PRs (as of 2026-12-23)

| Public PR | Status (as of 2026-12-23) | Key Engineering Properties |
|---|---|---|
| [`uxlfoundation/oneDNN#6896`](https://github.com/uxlfoundation/oneDNN/pull/6896) | OPEN (approved by a maintainer, not yet merged) | Algebraic rewrite of x64 `gelu_erf` with zero extra registers, identical JIT code size (`1760 B`), and compute-bound fused `matmul`/`conv` post-op validation on AVX-512 and AVX2. |
| [`NVIDIA/TensorRT-LLM#24462`](https://github.com/NVIDIA/TensorRT-LLM/pull/24462) | OPEN (approved by a maintainer, not yet merged) | Single `selp` guard per 16-element FP4 block outside the per-element loop (`SFValue != 0.0f ? ... : 0.0f`), zero extra physical registers in `ptxas -v` on the full upstream kernel, zero spills, and regression test covering adjacent zero and nonzero blocks with swizzled scales. |
| [`vllm-project/vllm#76940`](https://github.com/vllm-project/vllm/pull/76940) and [`sgl-project/sglang#60620`](https://github.com/sgl-project/sglang/pull/60620) | OPEN | Compile-time dtype-conditional finite clamp (avoiding runtime branches and never clipping BF16 at `65504`) paired with `tl.PropagateNan.ALL` so real input `NaN` values propagate. |
| [`sgl-project/sglang#60334`](https://github.com/sgl-project/sglang/pull/60334) | OPEN (reproduced and verified by a reviewer on 8x H20) | Matches sibling CUDA negative-tail guard (`x < -15.0 -> exp(0.5 * x)`) and `routed_sum > 0` check, verified across FP32/BF16/FP16 + NCCL. |
| [`NVIDIA/TransformerEngine#4180`](https://github.com/NVIDIA/TransformerEngine/pull/4180) | OPEN | Guards equal `+/-inf` subtraction in `LseCorrectionFunctor` (`13 -> 13` physical regs in `ptxas -v`, `0` spills) and preserves `NaN` propagation matching `torch.logaddexp`. |
| [`flashinfer-ai/flashinfer#11234`](https://github.com/flashinfer-ai/flashinfer/pull/11234) | OPEN | Replaces negative-tail collapse in shared Mamba-2 `softplus` (`10 -> 10` physical regs, `0` spills) with an independent FP64 regression test. |
| [`pytorch/FBGEMM#7088`](https://github.com/pytorch/FBGEMM/pull/7088) | OPEN | Compile-time dtype guard + `tl.PropagateNan.ALL` fixing BF16 overflow sign-flip, `127/128` neighbor `NaN` poisoning, and `NaN` masking in `_fbgemm_silu_mul_quant`. |
| [`deepseek-ai/DeepGEMM#593`](https://github.com/deepseek-ai/DeepGEMM/pull/593) | OPEN | Unified single-`expf` negative-tail `sqrt_softplus` reusing the `exponentials` buffer in the vectorized `vec4` overload (`25 -> 20` physical regs when compiled for `sm_120`, `-5` registers, `0` spills). |

Earlier motivating Rust SIMD review lessons (outside `fpcert`'s GPU/LLVM IR pipeline): [`Lokathor/wide#415`](https://github.com/Lokathor/wide/pull/415) (MERGED, avoiding premature `sinh`/`cosh` overflow) and [`Lokathor/wide#417`](https://github.com/Lokathor/wide/pull/417) (MERGED, subnormal handling in `ln`/`log2`/`log10` while keeping the fast path free of unnecessary selects).

## 3. Contract-Aware Severity Triage

Finding a mathematically valid counterexample is necessary but not sufficient for an upstream PR:
- Inputs outside a library's documented contract (for example, subnormals or `NaN` under explicit fast-math modes) must be separated from contract-admitted inputs (`P0_FINITE_NORMAL_INPUT`, which covers finite inputs including `0.0` as well as inputs explicitly admitted by caller flags such as `--allow-neginf` for empty attention partitions).
- Every actionable bug report benefits from a minimal standalone reproducer, concrete bit-exact hex witness, zero-regression evidence on clean inputs, and register/latency verification.
