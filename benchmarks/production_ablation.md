# Production IR Corpus Ablation (270 Real GPU IR Units)

This document summarizes an apples-to-apples ablation across three development iterations of `fpcert` (leading up to release `0.1.0`) measured on the same fixed corpus of **270 compiled GPU IR units** extracted from production inference and training kernels (zero synthetic lit fixtures):

- **129 Triton `.ttir` units** compiled offline to MLIR for `sm_90` and `gfx942`
- **81 CUDA C++ `.ptx` units** compiled with `nvcc`
- **60 Triton-lowered `.sm90.ptx` units** (compiled PTX lowerings of a subset of the Triton kernels above)

All runs were executed under identical per-target Z3 timeouts and identical safety property sets. Note that because the corpus spans third-party repositories at pinned commits and some findings remain under coordinated disclosure or are duplicates, this file reports aggregate precision and engineering metrics while five standalone public examples are bundled directly under `examples/`.

## Summary Table

| Metric | Iteration 1 (baseline) | Iteration 2 (cone slicing) | Iteration 3 (`fpcert 0.1.0`) |
|---|---:|---:|---:|
| PTX Stage B resolved | `0 / 147` (`0.0%`) | `141 / 141` (`100%`) | `141 / 141` (`100%`) |
| PTX `SIGKILL` timeouts | `64` | `0` | `0` |
| `OverflowError` crashes | `3` | `0` | `0` |
| `Z3Exception` errors | `1` | `1` | `0` |
| Triton `.ttir` genuine / total SAT | `0 / 21` (`0.0%` precision) | `4 / 13` (`30.8%` precision) | **`11 / 16` (`68.8%` precision)** |
| CUDA C++ `.ptx` genuine / total SAT | `0 / 0` (not resolved) | `6 / 16` (`37.5%` precision) | **`6 / 6` (`100.0%` precision)** |
| Triton `.ptx` genuine / total SAT | `0 / 0` (not resolved) | `0 / 10` (`0.0%` precision, `100%` FP) | **`0 / 6` (`0.0%` precision, `100%` FP)** |
| Triton `.ptx` raw-bit `NaN` FPs (subset of above) | `0` (not resolved) | `8` | **`0`** |
| **Overall genuine / total SAT** | `0 / 21` (`0.0%`) | `10 / 39` (`25.6%`) | **`17 / 28` (`60.7%`)** |
| **Overall false-positive rate** | `100.0%` | `74.4%` | **`39.3%`** |
| **Known-target rediscovery (5 target bug classes)** | `0 / 5` | `3 / 5` | **`5 / 5`** |

## What Drove Each Jump

### Iteration 1 -> Iteration 2: Solving Production PTX Scaling and Cancellation Noise
1. **Per-target backward cone slicing (`slice_function_to_roots`):** Production PTX functions contain hundreds of unrelated pointer-arithmetic, address-calculation, and warp-coordination instructions. In Iteration 1, across 147 PTX targets, `64` timed out with `SIGKILL`, `3` crashed with `OverflowError`, `1` raised `Z3Exception`, and `79` returned `UNKNOWN` without resolving. Slicing each Z3 query to the transitive backward cone of a single hazardous target eliminated all `64` `SIGKILL` timeouts and resolved all `141 / 141` modeled PTX targets (`6` targets with unmodeled ops were filtered out prior to Stage B in Iterations 2 and 3).
2. **Safe concrete integer coercion (`_safe_int`):** Prevented Python `OverflowError` on `+/-inf` and `NaN` bit-conversions during concrete witness replay (`3` -> `0` crashes).
3. **Log-gated cancellation detection + Pattern C (`fma(h, tanh(h), h)`):** Restricted `1 + exp(x)` cancellation alarms to nodes actually feeding `LOG`/`LOG2` (eliminating false alarms on clean sigmoids) while adding Pattern C detection for factored `fma(h, tanh(h), h)` negative-tail collapse.

### Iteration 2 -> Iteration 3 (`fpcert 0.1.0`): Eliminating Raw-Bit `NaN` Noise and Closing Width Bugs
1. **Finite float-bit input contract (`_infer_float_bit_load_types`, enabled by default; pass `--allow-raw-bit-nan` to disable):** Untyped PTX `ld.global.b16`/`b32`/`b64` loads that flow exclusively into float `BITCAST` or lane-unpack instructions are constrained to finite IEEE-754 bit patterns, while loads also used in integer arithmetic, bitmasks, or sub-8-bit packed casts (`e4m3x2`/`e2m1x2`) remain unconstrained. This eliminated all `8 / 8` raw-bit `NaN` false positives on Triton-lowered `.ptx` and `3` raw-bit `NaN` false positives on CUDA C++ `.ptx`. Combined with tightening log-consumer gating on `1 + exp` patterns (`7` additional CUDA C++ `.ptx` FPs removed), CUDA C++ `.ptx` precision rose from `6 / 16` (`37.5%`) to `6 / 6` (`100.0%`).
2. **Multi-arg `BITCAST` width guard:** Fixed `Z3Exception: invalid extract application` on packed 16-bit lane bitcasts (`1` -> `0` Z3 exceptions across all 270 units).
3. **Stage A `maxnum`/`minnum` clamp-to-narrow routing + realistic `*eps*` defaults:** Routed `maxnum`/`minnum` clamps feeding narrow casts (`FP8`/`FP4`) to `NO_SILENT_SATURATION_CORRUPTION` and gave Triton offline extraction realistic epsilon defaults (`1e-6` when omitted). All `5 / 5` known target bug classes in the corpus were rediscovered automatically in batch mode without manual slicing (note: this measures rediscovery of known target classes, not a false-negative audit over all 270 units). Enabling clamp-to-narrow routing also surfaced `4` new non-raw-NaN false positives on Triton-lowered `.ptx` (`10 - 8 + 4 = 6` total Triton `.ptx` FPs). Note also that because the `60` `.sm90.ptx` units are lowerings of a subset of the `.ttir` kernels, "Overall" totals count compiled IR units rather than distinct source kernels.

## Breakdown of the 11 Remaining False Positives

Across all 270 IR units in Iteration 3 (`fpcert 0.1.0`), `11` of the `28` SAT findings (`5` in Triton `.ttir`, `6` in Triton `.ptx`, `0` in CUDA C++ `.ptx`) are false positives:

- **10 of 11** stem from runtime or cross-kernel preconditions not encoded inside single-kernel IR:
  - **5**: Host-guaranteed positive runtime scalar arguments (for example, nonzero `eps` or positive scale arguments supplied by the caller).
  - **3**: Cross-kernel data invariants (for example, non-negative variance or normalized probabilities produced by an upstream kernel).
  - **2**: Compile-time shape or grid invariants enforced only in Python launcher wrappers.
- **1 of 11** is a current `fpcert` abstraction gap:
  - **1**: A multi-dimensional masked store predicate over-approximated by Stage A/B.

Notably, Triton-lowered `.sm90.ptx` still has `0 / 6` genuine findings (`100%` FP) because Triton's PTX lowering strips high-level mask and tensor-layout semantics that remain visible in `.ttir`. Auditing Triton kernels at the `.ttir` level is strongly preferred whenever `.ttir` is available.

## Bundled Public Examples vs. Corpus Results

The 17 genuine findings in Iteration 3 include issues already reported publicly as well as findings under coordinated disclosure or duplicates of upstream issues. Four GPU examples from our public upstream PRs plus one x64 CPU LLVM IR example (`uxlfoundation/oneDNN#6896`, outside the GPU-only 270-unit corpus) are bundled directly under `examples/` for immediate reproduction with `fpcert verify-ir`:

- `examples/trtllm_fp4_converter/` (`NVIDIA/TensorRT-LLM#24462`, PTX)
- `examples/vllm_silu_mul_quant/` (`vllm-project/vllm#76940`, Triton `.ttir`)
- `examples/sglang_hash_topk/` (`sgl-project/sglang#60334`, Triton `.ttir`)
- `examples/transformer_engine_lse/` (`NVIDIA/TransformerEngine#4180`, PTX + `ptxas -v`)
- `examples/onednn_gelu_erf/` (`uxlfoundation/oneDNN#6896`, x64 LLVM `.ll`, outside the GPU corpus)
