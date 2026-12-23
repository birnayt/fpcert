# fpcert

**Find floating-point counterexamples in PTX, Triton MLIR and LLVM IR.** Run the analysis on a CPU, inspect inputs in hexadecimal and compare a candidate fix under the same numerical property.

When every selected logit is `-17`, a router can produce `NaN` even though all inputs are finite. In FP32, `1 + exp(-17)` rounds to `1`. Each `sqrt(log(1 + exp(x)))` score becomes zero, and normalization divides zero by zero.

![SGLang reduced TTIR example. Input -17 (0xc1880000) leads to NaN. Z3 finds no violation of NO_UNEXPECTED_NAN in the patched model.](docs/assets/demo.gif)

[Reproduce vLLM and TensorRT-LLM on Blackwell](verification/quant/README.md). Two RTX 5090 runs checked pinned upstream kernels and converter specializations. The vLLM patch removed all 127 NaN neighbors in the BF16 overflow test, while the extreme lane still reconstructed to infinity. In the TensorRT-LLM test, a nonzero maximum of 2⁻¹⁰ yielded a zero scale. The PR and fixture guards then produced different packed bytes. [Replay the checked IR slices and numerical results](https://github.com/birnayt/fpcert/actions/workflows/quant.yml).

[TensorRT-LLM dispatch on a B200](verification/fused/README.md). The fused add + RMSNorm + NVFP4 kernel preserved −6 in both supported input types. The PyTorch operator rejected FP32. Forcing a float converter in an experimental build changed −6 to negative zero.

## Quickstart

Requires **Python >= 3.11**. On Linux, if `gmpy2` builds from source or you pass `.c` files to `scan-ir`, install `clang`, `libgmp-dev`, `libmpfr-dev`, and `libmpc-dev`.

```bash
git clone https://github.com/birnayt/fpcert.git fpcert
cd fpcert
pip install -e ".[smt]"
```

*(A zero-dependency core install `pip install -e .` runs Stage A abstract interpretation via `fpcert scan-ir --stage-a-only` without `z3-solver` or `gmpy2`. `verify-ir`, `certify-ir`, and Stage B SMT require `.[smt]`.)*

### 1. Reproduce the SGLang routing failure on CPU

```bash
fpcert verify-ir \
  --orig examples/sglang_hash_topk/orig.ttir \
  --patched examples/sglang_hash_topk/patched.ttir \
  --property NO_UNEXPECTED_NAN
```

Example output (solver witnesses may vary):

```text
fpcert verify-ir: verdict=PATCH_VERIFIED_FIX
  orig    [NO_UNEXPECTED_NAN]: SAT sev=P0_FINITE_NORMAL_INPUT witness={'load_6': '0xc1880000'} obs=nan
  patched [NO_UNEXPECTED_NAN]: UNSAT sev=SAFE witness={} obs=None
```

`0xc1880000` is FP32 `-17`. The [reduced TTIR example](examples/sglang_hash_topk/) uses one score divided by itself to isolate the zero denominator. Its patch uses a negative-tail branch and a safe denominator. [SGLang #60334](https://github.com/sgl-project/sglang/pull/60334) uses a compensated formula and adds an epsilon to the sum. A [reviewer reproduced the upstream failure and checked the patch on eight H20 GPUs](https://github.com/sgl-project/sglang/pull/60334#pullrequestreview-6457076991) with synthetic inputs.

[Replay the SGLang normalization proof and GPU experiment](verification/sglang/README.md). Directly invoking the pinned upstream Triton wrapper on an RTX 5090 gave eight NaNs at `-17` on the base and eight weights of `0.125` on the patch. At `-100`, the patched weights were finite but summed to `0.1336742`. The proof checks the score and normalization slices of the captured TTIR, the exact epsilon mass formula and the recorded FP32 words. [CI rebuilds the two Triton modules and independently checks the export](https://github.com/birnayt/fpcert/actions/workflows/sglang.yml).

**Reading the verdict.** `SAT` gives a counterexample replayed in the model. `UNSAT` applies to the selected property on the extracted slice under its input assumptions. `UNKNOWN` is inconclusive. `PATCH_VERIFIED_FIX` does not establish full kernel equivalence, hardware behavior or performance. The Python API can request a separate clean-domain comparison. The CLI leaves `clean_domain_equivalence` null. Inspect `--json` for details and register warnings.

### 2. Inspect a noncanonical NVFP4 payload in a reduced PTX model

```bash
fpcert verify-ir \
  --orig examples/trtllm_fp4_converter/orig.ptx \
  --patched examples/trtllm_fp4_converter/patched.ptx \
  --property NO_SILENT_SATURATION_CORRUPTION \
  --bound ld_2=1.0,100.0
```

Output:
```text
fpcert verify-ir: verdict=PATCH_VERIFIED_FIX
  orig    [NO_SILENT_SATURATION_CORRUPTION]: SAT sev=P0_FINITE_NORMAL_INPUT witness={'ld_1': '0x00000000', 'ld_2': '0x3f800000'} obs=6.0
  patched [NO_SILENT_SATURATION_CORRUPTION]: UNSAT sev=SAFE witness={} obs=None
  register_pressure: register_delta=4 ptxas_regs_delta=None spill_stores_delta=None risk=False
```

With `ld_1 = 0` and global scale `ld_2 = 1` the local E4M3 scale becomes zero. The reciprocal is infinite and `0 * inf` produces NaN. The E2M1 conversion maps NaN to `+6` (`0x7`). The model observes the conversion, with packing outside the checked cone. [TensorRT-LLM #24462](https://github.com/NVIDIA/TensorRT-LLM/pull/24462) reports `0x77` for two packed values instead of `0x00` on Blackwell. **Both payloads dequantize to zero with a zero scale.** The issue here is canonical encoding.

The [PR](https://github.com/NVIDIA/TensorRT-LLM/pull/24462/files) tests `vecMax != 0`. This [example](examples/trtllm_fp4_converter/patched.ptx) tests `SFValue != 0` **after** E4M3 narrowing. A zero lane next to `2^-10` with global scale `1` distinguishes the guards in the model. The maximum is positive while the narrowed scale is zero. The stronger example guard selects zero. This check covers the example and makes no claim about reachability of that mixed case in the upstream kernel. The `+4` delta counts virtual PTX declarations. No physical register logs were supplied.

### 3. Reproduce a positive FP16 product turning into negative FP8

```bash
fpcert verify-ir \
  --orig examples/vllm_silu_mul_quant/orig.ttir \
  --patched examples/vllm_silu_mul_quant/patched.ttir \
  --property NO_SILENT_SATURATION_CORRUPTION \
  --bound load_8=1.0,500.0 --bound load_9=1.0,500.0
```

Output:
```text
fpcert verify-ir: verdict=PATCH_VERIFIED_FIX
  orig    [NO_SILENT_SATURATION_CORRUPTION]: SAT sev=P0_FINITE_NORMAL_INPUT witness={'load_8': '0x5eae', 'load_9': '0x5be0'} obs=-448.0
  patched [NO_SILENT_SATURATION_CORRUPTION]: UNSAT sev=SAFE witness={} obs=None
```

This [scalar reduction of the vLLM failure](examples/vllm_silu_mul_quant/) uses `load_8` and `load_9` in **both** files. Bounds refer to parsed node IDs. Check both files if you change the IR. The example isolates multiplication, narrowing and the clamp. It omits SiLU, the group reduction and power-of-two scale selection. [vLLM #76940](https://github.com/vllm-project/vllm/pull/76940) separately reports a BF16 production path and 127 finite neighbors becoming NaN **on dequantization** in a 128-element group.

Here both FP16 inputs are strictly positive (`load_8 = 0x5eae = +427.5`, `load_9 = 0x5be0 = +252.0`). Their product `+107730.0` overflows FP16 (`max = 65504.0`) to `+inf`, yielding `scale = +inf`, `val / scale = +inf / +inf = NaN`, and `maxnum(NaN, -448.0)` silently swallows `NaN` into `-448.0` (flipping the sign of a positive overflow). Clamping before the FP16 downcast eliminates the violation (`UNSAT`).

### 4. Verify `(-inf) - (-inf) = NaN` fix with user-supplied `ptxas -v` register-pressure gating (`NVIDIA/TransformerEngine#4180`)

```bash
fpcert verify-ir \
  --orig examples/transformer_engine_lse/orig.ptx \
  --patched examples/transformer_engine_lse/patched.ptx \
  --property NO_UNEXPECTED_NAN \
  --allow-neginf ld_4 --allow-neginf ld_5 \
  --kernel-category attention \
  --orig-ptxas-v examples/transformer_engine_lse/orig.ptxas_v.txt \
  --patched-ptxas-v examples/transformer_engine_lse/patched.ptxas_v.txt
```

Output:
```text
fpcert verify-ir: verdict=PATCH_VERIFIED_FIX
  orig    [NO_UNEXPECTED_NAN]: SAT sev=P0_FINITE_NORMAL_INPUT witness={'ld_3': '0x0', 'ctaid_x_1': '0x00000000', 'ntid_x_1': '0x00000000', 'tid_x_1': '0x00000000', 'ld_4': '0xff800000', 'ld_5': '0xff800000'} obs=nan
  patched [NO_UNEXPECTED_NAN]: UNSAT sev=SAFE witness={} obs=None
  register_pressure: register_delta=2 ptxas_regs_delta=0 spill_stores_delta=0 risk=False
```

*(Here `--allow-neginf ld_4 --allow-neginf ld_5` models empty context-parallel LSE partitions. Physical `ptxas -v` counts `ptxas_regs_delta=0`, `spill_stores_delta=0` override the virtual `.reg` delta `+2`.)*

### 5. Optional: emit and independently verify a Lean 4 structural model certificate (`certify-ir`)

For supported patterns, `certify-ir` combines the SMT result with Lean theorems about an extracted arithmetic model. The independent typechecker checks those theorems. Z3 and the translation from IR remain trusted. The zero-block dequantization theorem alone cannot distinguish the two payloads above. The [FP4 certification workflow](https://github.com/birnayt/fpcert/actions/workflows/certification.yml) requires five checks without skips and runs nanoda on a second runner. It exports a separate proof that an all-zero block produces the canonical byte `0x00` in the quantizer model. [Replay both exports or run the standalone RTX 5090 probe](verification/README.md).

**Prerequisites for this step**
1. Install [elan](https://github.com/leanprover/elan) and build the zero-Mathlib Lean 4 library (`lean/lean-toolchain` pins `leanprover/lean4:v4.34.1`, zero packages in `lean/lake-manifest.json`, builds in ~15 seconds):
   ```bash
   cd lean && lake build microscaling kernel_proofs && cd ..
   ```
   `fpcert` locates `lean/` via `$FPCERT_LEAN_ROOT`, then `<repo>/lean`, then `./lean`.
2. With Rust installed via rustup, run the [pinned build](verification/tools.sh) from the repository root.
   ```bash
   tools=$(mktemp -d)
   bash verification/tools.sh all "$tools"
   export PATH="$tools/bin:$PATH" ELAN_TOOLCHAIN="$(cat lean/lean-toolchain)"
   ```

```bash
fpcert certify-ir examples/trtllm_fp4_converter/patched.ptx \
  --property NO_SILENT_SATURATION_CORRUPTION \
  --bound ld_2=1.0,100.0
```

Output:
```text
fpcert certify-ir: certified=True scope=Z3_IR_UNSAT_PLUS_LEAN4_STRUCTURAL_MODEL_THEOREMS stage_b=UNSAT stage_c=NANODA_VERIFIED nanoda_decls=2230
  assumptions: arch=sm_120a property=NO_SILENT_SATURATION_CORRUPTION bounds={'ld_2': [1.0, 100.0]} allow_neginf=[] allow_raw_bit_nan=False inferred_finite_bit_loads={}
  axioms: {'FpCert.AutoCert_fp4_converter_patched_sfvalue_31f57cfc.ir_guarded_scale_zero_safe': ['propext', 'Quot.sound'], 'FpCert.AutoCert_fp4_converter_patched_sfvalue_31f57cfc.ir_nvfp4_zero_block_no_silent_saturation': ['propext', 'Quot.sound'], 'FpCert.AutoCert_fp4_converter_patched_sfvalue_31f57cfc.ir_nvfp4_elem_quant_error_bound': ['propext', 'Quot.sound']}
```

---

## CLI Reference

| Command | Purpose | Exit Codes |
|---|---|---|
| `fpcert scan-ir <file>` | Scan `.ptx`, `.ttir`/`.ttgir`, `.ll`/`.air`, or `.c` (via `clang`) with Stage A (`--stage-a-only`) or Stage A + Stage B Z3 + MPFR | `0` no SAT reported, `2` SAT found, `3` input/parse error |
| `fpcert verify-ir --orig A --patched B` | Differential verification (`orig` SAT -> `patched` UNSAT), witness replay, and PTX / user-supplied `ptxas -v` register-pressure check | `0` `PATCH_VERIFIED_FIX`, `2` unverified/regression, `3` input/path error |
| `fpcert certify-ir <file> --property P` | Stage B Z3 UNSAT -> Lean 4 structural model theorem emission -> `Lean.collectAxioms` audit -> `lean4export` -> `nanoda_bin` | `0` certified, `2` not certified/unsupported cone, `3` input/error |
| `fpcert scan-wheel <artifact>` | Extract PTX from `.whl`, `.so`, `.cubin`, `.ptx`, or directory (requires `cuobjdump` for compiled binaries containing embedded PTX) and run Stage A + Stage B | `0` no P0 SAT reported, `2` P0 SAT found, `3` extraction/error |

Only `--orig` and `--patched` are required for `verify-ir`. By default it checks five properties. Input bounds constrain the named nodes. Check the IDs in both parsed graphs before reusing them.

`scan-wheel` requires extractable PTX. Compiled members require `cuobjdump`, SASS-only binaries provide no PTX and failed member extractions can be skipped. Check `kernels_extracted` and `stage_b_checked`. Stage B examines up to 30 suspects by default (`--smt-top`). Zero findings can mean zero coverage.

---

## Upstream Bug Reports and Patches (as of 2026-12-23)

These nine reports document different kinds of evidence, including standalone CUDA tests, upstream kernel runs and CPU benchmarks. The five bundled examples are reduced models. Hardware results and resource counts apply only to the configurations described in each PR.

| Repository & PR | IR Format | Reported behavior | Status (2026-12-23) | Bundled Example |
|---|---|---|---|---|
| [`NVIDIA/TensorRT-LLM#24462`](https://github.com/NVIDIA/TensorRT-LLM/pull/24462) | PTX (`sm_120a`) | All-zero block, noncanonical FP4 payload with zero scale. Example guard differs from PR. | OPEN (reviewer-approved) | [`examples/trtllm_fp4_converter/`](examples/trtllm_fp4_converter/) |
| [`uxlfoundation/oneDNN#6896`](https://github.com/uxlfoundation/oneDNN/pull/6896) | LLVM IR (C reference model of x64 JIT) | Negative-tail catastrophic cancellation in x64 `gelu_erf` (`1 + erf(-x)` -> `0.0`) | OPEN (reviewer-approved) | [`examples/onednn_gelu_erf/`](examples/onednn_gelu_erf/) |
| [`vllm-project/vllm#76940`](https://github.com/vllm-project/vllm/pull/76940) | Triton `.ttir` | FP16 overflow -> `+inf` -> `div(+inf,+inf) = NaN` -> sign-flip `-448.0` and 127 neighbors becoming NaN on dequantization | OPEN | [`examples/vllm_silu_mul_quant/`](examples/vllm_silu_mul_quant/) |
| [`sgl-project/sglang#60334`](https://github.com/sgl-project/sglang/pull/60334) | Triton `.ttir` | FP32 rounding collapses `sqrt(softplus(x))` to `0.0` for `x <= -16.64` -> `0/0 = NaN` in DeepSeek-V4 router | OPEN (reproduced and verified by a reviewer on 8x H20) | [`examples/sglang_hash_topk/`](examples/sglang_hash_topk/) |
| [`NVIDIA/TransformerEngine#4180`](https://github.com/NVIDIA/TransformerEngine/pull/4180) | PTX (`sm_90a` PTX, tested on `sm_120`) | `(-inf) - (-inf) = NaN` in context-parallel `LseCorrectionFunctor` (`13 -> 13` physical regs, `0` spills) | OPEN | [`examples/transformer_engine_lse/`](examples/transformer_engine_lse/) |
| [`sgl-project/sglang#60620`](https://github.com/sgl-project/sglang/pull/60620) | Triton `.ttir` | FP16 overflow sign-flip, 127 neighbors becoming NaN on dequantization, and `NaN` masking in `silu_and_mul_block_quant` | OPEN | related case, no dedicated fixture |
| [`flashinfer-ai/flashinfer#11234`](https://github.com/flashinfer-ai/flashinfer/pull/11234) | PTX (`sm_90a` PTX, tested on `sm_120`) | Negative-tail cancellation (`x <= -16.64 -> 0.0`) in shared Mamba-2 `softplus` (`10 -> 10` physical regs) | OPEN | see [`docs/upstream_lessons.md`](docs/upstream_lessons.md) |
| [`pytorch/FBGEMM#7088`](https://github.com/pytorch/FBGEMM/pull/7088) | Triton `.ttir` | FP32 product overflow on BF16 inputs, infinite inverse scale, sign-flip, 127 neighbors becoming NaN on dequantization, and `NaN` masking in `_fbgemm_silu_mul_quant` | OPEN | related case, no dedicated fixture |
| [`deepseek-ai/DeepGEMM#593`](https://github.com/deepseek-ai/DeepGEMM/pull/593) | PTX (`sm_120`) | Negative-tail `expf` underflow in `sm100_mega_gate` `sqrt_softplus` (`25 -> 20` physical regs in `vec4` overload on `sm_120`, `-5` regs) | OPEN | see [`docs/upstream_lessons.md`](docs/upstream_lessons.md) |

*(Note: `examples/onednn_gelu_erf/` is compiled with `clang -S -emit-llvm -O2` from a C reference model of the x64 Xbyak JIT `gelu_erf` polynomial because Xbyak emits machine code directly rather than LLVM IR. Additional earlier Rust SIMD PRs that informed our register-pressure and contract-triage rules, outside the GPU/LLVM IR pipeline, are recorded in [`docs/upstream_lessons.md`](docs/upstream_lessons.md).)*

---

## Results on 270 compiled GPU IR units

The [development comparison](benchmarks/production_ablation.md) covers 129 Triton TTIR units, 81 CUDA C++ PTX units and 60 PTX lowerings of a subset of the Triton kernels. The counts include multiple representations of the same source. The public data are aggregate results. The complete corpus, per-alert labels and historical runs are unavailable for independent reproduction.

![Stage B resolved 141 of 147 PTX targets. Of 28 SAT alerts, 17 were judged genuine and 11 false.](docs/assets/ablation_270.png)

| IR | Genuine alerts / SAT alerts | False alerts |
|---|---:|---:|
| CUDA C++ PTX | 6/6 | 0 |
| Triton TTIR | 11/16 | 5 |
| Triton PTX | 0/6 | 6 |
| **Total** | **17/28 (60.7%)** | **11/28 (39.3%)** |

**141/147 PTX targets resolved (95.9%)** across the original target set. Six were excluded before Stage B for unsupported operations. SIGKILL timeouts fell from 64 to zero across iterations that changed multiple settings.

The false discovery proportion is the fraction of reported SAT alerts judged false. The corpus lacks the true-negative and false-negative counts needed to estimate a false-positive rate or recall. Ten false alerts involved host or cross-kernel assumptions and one involved a masked store. Prefer TTIR for Triton when available.

## Scope and Limitations

Stage A tracks intervals, nine IEEE value classes, FTZ and guards. Stage B slices dependencies for each target, queries Z3 using floating-point and bit-vector constraints, then replays candidate witnesses. MPFR provides high-precision references for selected operations, including cancellation checks. See [architecture](docs/architecture.md) for the optional Stage C and trust assumptions.

- **Single-kernel IR boundary:** `fpcert` analyzes one kernel IR unit at a time without whole-program host launcher or cross-kernel invariants. Supplying known preconditions via `--bound` and `--allow-neginf` can eliminate many caller-contract false positives.
- **Finite float-bit input contract:** By default, untyped PTX `b16`/`b32`/`b64` loads feeding only float `BITCAST` or lane-unpack instructions are constrained to finite IEEE-754 bits (never suppressing packed FP8/FP4 casts or integer-used loads). Pass `--allow-raw-bit-nan` to disable this contract.
- **Bounded loop slices:** Stage B analyzes straight-line and finite-unrolled SSA cones; loop-carried values without unrolling are over-approximated as fresh symbolic inputs, so `UNSAT` / `PATCH_VERIFIED_FIX` is relative to the extracted slice and explicit input contracts.
- **Approximate and transcendental instructions:** `fp.sqrt` is native in SMT-LIB FP, while transcendental ops (`exp`, `log`, `tanh`, `erf`) and `.approx` PTX ops (`rcp.approx`, `ex2.approx`, `lg2.approx`, `rsqrt.approx`) use piecewise/rational SMT encodings and concrete replay in the CPU model. Unsupported operations relevant to the goal can yield `UNKNOWN`. Inspect out-of-cone exclusions in the JSON report.
- **Lean 4 structural model scope:** `certify-ir` proves exact-rational / bit-vector safety theorems over an extracted guarded structural model (not a mechanized semantics of the full PTX/Triton/LLVM ISA). The IR frontends, cone slicer, Z3 solver, and guard extractor remain in the trusted computing base.
- **Register pressure scope:** `verify-ir` parses PTX `.reg` declarations and user-supplied `ptxas -v` logs for whole-kernel deltas; it does not invoke `ptxas` itself or perform per-loop liveness analysis.

---

## Running Tests

```bash
pip install -e ".[smt,dev]"
pytest -v

# Require real Lean 4.34.1 + lean4export + nanoda_bin (fail instead of skipping if absent):
cd lean && lake build microscaling kernel_proofs && cd ..
FPCERT_REQUIRE_LEAN=1 pytest -v
```

---

## Documentation

- [`docs/architecture.md`](docs/architecture.md): NumIR, Stage A/B/C pipeline, hardware semantics, Lean 4 trusted computing base, and register-pressure rules.
- [`docs/upstream_lessons.md`](docs/upstream_lessons.md): Empirical upstream review lessons and register-pressure guidelines.
- [`benchmarks/production_ablation.md`](benchmarks/production_ablation.md): Aggregate results across three development iterations and false-positive breakdown.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
