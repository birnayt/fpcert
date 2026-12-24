# fpcert

**Find floating-point counterexamples in PTX, Triton MLIR and LLVM IR on a CPU.** Compare two versions of a kernel and get the input bits that trigger a numerical failure.

Give the [SGLang Triton router](verification/sglang/README.md) eight selected logits of `-17` and the base version returns eight NaNs. Why? In FP32, `1 + exp(-17)` rounds to `1`. Each `sqrt(log(1 + exp(x)))` score becomes zero. Normalizing the scores divides zero by zero.

![Eight equal logits of -17 produce eight NaNs. A reduced CPU model yields 0xc1880000. In a separate RTX 5090 replay the proposed upstream patch returns eight weights of 0.125.](docs/assets/demo.gif)

[CPU examples](#quickstart) · [Hardware replays](#hardware-replays) · [Upstream PRs](#upstream-pull-requests) · [Results](#results-on-270-compiled-gpu-ir-units) · [Limitations](#scope-and-limitations)

## Quickstart

Python 3.11+ on Linux or macOS. The bundled IR files need no GPU, CUDA toolkit or Triton installation. On Debian or Ubuntu, install `libgmp-dev libmpfr-dev libmpc-dev` if `gmpy2` builds from source. Scanning C source also requires `clang`.

```bash
git clone https://github.com/birnayt/fpcert.git
cd fpcert
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[smt]"
```

### 1. Find the SGLang counterexample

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

`0xc1880000` is FP32 `-17`. This [scalar TTIR example](examples/sglang_hash_topk/) divides one score by itself to isolate the zero denominator. Its patch uses a negative-tail branch and a safe denominator. [SGLang #60334](https://github.com/sgl-project/sglang/pull/60334) uses a compensated formula and adds an epsilon to the sum.

**Read the verdict within the input contract.** `SAT` gives a counterexample replayed in the model. `UNSAT` rules out the selected violation on the extracted slice under its assumptions. `UNKNOWN` is inconclusive. `PATCH_VERIFIED_FIX` leaves full equivalence, hardware behavior and performance open. A separate clean-domain comparison is available in the Python API. The CLI leaves `clean_domain_equivalence` null.

## Hardware replays

These experiments use synthetic inputs and pinned source revisions. Each link includes the harness, recorded outputs and scope.

| Experiment | Observation |
|---|---|
| [SGLang on two RTX 5090s](verification/sglang/README.md) | Calling the Triton wrapper directly at `-17` gave eight NaNs on the base and eight weights of `0.125` on the proposed patch. The patched weights summed to `0.1336742` at `-100` and zero at `-250`. |
| [vLLM on RTX 5090](verification/quant/README.md) | With a synthetic BF16 outlier, 127 neighbors went from NaN to zero in explicit FP32 reconstruction. The outlier still reconstructed to `+inf`. This test ends before the next layer. |
| [vLLM on H200](verification/vllm_bf16/README.md) | With induced extreme inputs and synthetic weights, the quantizer patch alone left 4,096 NaN logits on the affected token. Regrouping the GEMM2 scales yielded 4,096 zeros. Adding max-scaled RMSNorm recovered the downstream FP64 argmax. The DeepSeek-V3 bounds for expert 0 in layers 3 and 60 rule out this input under the audited assumptions. |
| [TensorRT-LLM on B200](verification/fused/README.md) | In the fused RMSNorm + NVFP4 test, FP16 and BF16 preserved `-6`. The operator rejected FP32. Forcing a float converter in a modified build yielded negative zero. |
| [Infer-climb softmax on RTX 4090](verification/infer_climb/README.md) | With a leading block of 8,192 `-inf` logits on `(4096, 393216)` FP32, the retained Triton kernel produced 1,610,612,736 NaNs. Guarding the shift eliminated all NaNs with 0 register delta, bitwise-identical finite outputs, and `+0.041%` median paired latency delta. |

The SGLang replay bypasses default CUDA C++ dispatch. A [reviewer also reproduced the failure and checked the patch on eight H20 GPUs](https://github.com/sgl-project/sglang/pull/60334#pullrequestreview-6457076991). These are kernel experiments with no LLM loaded.

[CI checks selected SGLang theorems and recorded words](https://github.com/birnayt/fpcert/actions/workflows/sglang.yml). For an exact score sum `S`, the patched mass is `S / (S + eps)`. At `-100` the fallback factor `exp(-50)` is normal but tiny compared with the epsilon. At `-250` even `exp(-125)` rounds to zero in FP32. The exact identity alone cannot model underflow. The Lean proofs and independent checker cover specific arithmetic models and captures. The compiler and GPU execution remain outside the proof.

## More CPU examples

<details>
<summary>2. TensorRT-LLM · Noncanonical NVFP4 payload</summary>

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

The [PR](https://github.com/NVIDIA/TensorRT-LLM/pull/24462/files) tests `vecMax != 0`. This [example](examples/trtllm_fp4_converter/patched.ptx) tests `SFValue != 0` **after** E4M3 narrowing. A zero lane next to `2^-10` with global scale `1` distinguishes the guards in the model. The maximum is positive while the narrowed scale is zero. The stronger example guard selects zero. The [converter replay](verification/quant/README.md) compares both guards on hardware. See the [fused operator](verification/fused/README.md) for dispatch constraints. The `+4` delta counts virtual PTX declarations. No physical register logs were supplied.

</details>

<details>
<summary>3. vLLM · A positive FP16 product becomes negative FP8</summary>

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

This [scalar reduction of the vLLM failure](examples/vllm_silu_mul_quant/) uses `load_8` and `load_9` in **both** files. Bounds refer to parsed node IDs. Check both files if you change the IR. The example isolates multiplication, narrowing and the clamp. It omits SiLU, the group reduction and power-of-two scale selection. [vLLM #76940](https://github.com/vllm-project/vllm/pull/76940) separately reports a BF16 kernel path and 127 finite neighbors becoming NaN **on dequantization** in a 128-element group.

Here both FP16 inputs are strictly positive (`load_8 = 0x5eae = +427.5`, `load_9 = 0x5be0 = +252.0`). Their product `+107730.0` overflows FP16 (`max = 65504.0`) to `+inf`, yielding `scale = +inf`, `val / scale = +inf / +inf = NaN`, and `maxnum(NaN, -448.0)` silently swallows `NaN` into `-448.0` (flipping the sign of a positive overflow). Clamping before the FP16 downcast eliminates the violation (`UNSAT`).

</details>

<details>
<summary>4. Transformer Engine · Empty LSE partitions and register counts</summary>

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

</details>

<details>
<summary>5. oneDNN · Cancellation in the negative tail of GELU</summary>

```bash
fpcert verify-ir \
  --orig examples/onednn_gelu_erf/orig.ll \
  --patched examples/onednn_gelu_erf/patched.ll \
  --property NO_CATASTROPHIC_CANCELLATION
```

At `arg_1 = 0xc0c00000` (FP32 `-6`), the original expression returns negative zero. The patched model yields `UNSAT` for this property. The [example](examples/onednn_gelu_erf/) uses LLVM IR from a C reference model of the x64 JIT polynomial. The actual Xbyak JIT emits machine code directly.

</details>

<details>
<summary>Optional · Independently check a Lean 4 model certificate</summary>

For supported patterns, `certify-ir` combines the SMT result with Lean theorems about an extracted arithmetic model. The independent typechecker checks those theorems. Z3 and the translation from IR remain trusted. The zero-block dequantization theorem alone cannot distinguish the two payloads above. The [FP4 certification workflow](https://github.com/birnayt/fpcert/actions/workflows/certification.yml) requires six checks without skips and runs nanoda on a second runner. It exports a separate proof that an all-zero block produces the canonical byte `0x00` in the quantizer model. [Replay both exports or run the standalone RTX 5090 probe](verification/README.md).

**Prerequisites for this step**
1. Install [elan](https://github.com/leanprover/elan) and build the zero-Mathlib Lean 4 library (`lean/lean-toolchain` pins `leanprover/lean4:v4.34.1`, zero packages in `lean/lake-manifest.json`):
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

</details>

## CLI Reference

| Command | Purpose | Exit Codes |
|---|---|---|
| `fpcert scan-ir <file>` | Scan `.ptx`, `.ttir`/`.ttgir`, `.ll`/`.air`, or `.c` (via `clang`) with Stage A (`--stage-a-only`) or Stage A + Stage B Z3 + MPFR | `0` no SAT reported, `2` SAT found, `3` input/parse error |
| `fpcert verify-ir --orig A --patched B` | Differential verification (`orig` SAT -> `patched` UNSAT), witness replay, and PTX / user-supplied `ptxas -v` register-pressure check | `0` `PATCH_VERIFIED_FIX`, `2` unverified/regression, `3` input/path error |
| `fpcert certify-ir <file> --property P` | Stage B Z3 UNSAT -> Lean 4 structural model theorem emission -> `Lean.collectAxioms` audit -> `lean4export` -> `nanoda_bin` | `0` certified, `2` not certified/unsupported cone, `3` input/error |
| `fpcert scan-wheel <artifact>` | Extract PTX from `.whl`, `.so`, `.cubin`, `.ptx`, or directory (requires `cuobjdump` for compiled binaries containing embedded PTX) and run Stage A + Stage B | `0` no P0 SAT reported, `2` P0 SAT found, `3` extraction/error |

Only `--orig` and `--patched` are required for `verify-ir`. By default `scan-ir` and `verify-ir` check five properties (`NO_UNEXPECTED_NAN`, `NO_ZERO_DIV_OR_RCP_INF`, `NO_SILENT_SATURATION_CORRUPTION`, `NO_SHIFT_UB`, `NO_CATASTROPHIC_CANCELLATION`). Pass `--prop NO_UNEXPECTED_INF` to enable the optional sixth property when `-inf` masks are not expected. Input bounds constrain the named nodes. Check the IDs in both parsed graphs before reusing them.

`scan-wheel` requires extractable PTX. Compiled members require `cuobjdump`, SASS-only binaries provide no PTX and failed member extractions can be skipped. Check `kernels_extracted` and `stage_b_checked`. Stage B examines up to 30 suspects by default (`--smt-top`). Zero findings can mean zero coverage.

A core install (`pip install -e .`) supports `fpcert scan-ir --stage-a-only` without solver dependencies. Install `.[smt]` for Stage B, `verify-ir` and `certify-ir`.

## Upstream pull requests

All nine were open on 2026-12-24. The links distinguish reduced examples, reviewer observations and experiments reported in each PR. An approving review can apply to a specific revision while more reviews are required.

| PR | Reported behavior | Evidence or example |
|---|---|---|
| [`sgl-project/sglang#60334`](https://github.com/sgl-project/sglang/pull/60334) | Zero scores lead to NaN routing weights | [Reviewer replay on 8× H20](https://github.com/sgl-project/sglang/pull/60334#pullrequestreview-6457076991) · [TTIR](examples/sglang_hash_topk/) |
| [`vllm-project/vllm#76940`](https://github.com/vllm-project/vllm/pull/76940) | Overflow in SiLU × up projection and group quantization | [FP16 TTIR](examples/vllm_silu_mul_quant/) · [BF16 reconstruction](verification/quant/README.md) |
| [`NVIDIA/TensorRT-LLM#24462`](https://github.com/NVIDIA/TensorRT-LLM/pull/24462) | Noncanonical FP4 encoding for an all-zero block | [Approving review on an earlier revision](https://github.com/NVIDIA/TensorRT-LLM/pull/24462#pullrequestreview-6457341418) · [PTX with a different guard](examples/trtllm_fp4_converter/) |
| [`uxlfoundation/oneDNN#6896`](https://github.com/uxlfoundation/oneDNN/pull/6896) | Negative-tail cancellation in x64 GELU | [Approving review on the current revision](https://github.com/uxlfoundation/oneDNN/pull/6896#pullrequestreview-6470532903) · [C model](examples/onednn_gelu_erf/) |
| [`NVIDIA/TransformerEngine#4180`](https://github.com/NVIDIA/TransformerEngine/pull/4180) | Negative infinity minus negative infinity in LSE correction | [PTX and assembler logs](examples/transformer_engine_lse/) |
| [`sgl-project/sglang#60620`](https://github.com/sgl-project/sglang/pull/60620) | FP16 overflow and NaN masking in block quantization | PR reproducer |
| [`flashinfer-ai/flashinfer#11234`](https://github.com/flashinfer-ai/flashinfer/pull/11234) | Cancellation in Mamba-2 softplus | [Independent RTX 3090 (SM86) replay](https://github.com/flashinfer-ai/flashinfer/pull/11234#issuecomment-8013360188) · [Upstream notes](docs/upstream_lessons.md) |
| [`pytorch/FBGEMM#7088`](https://github.com/pytorch/FBGEMM/pull/7088) | FP32 product overflow with BF16 inputs in fused quantization | PR reproducer |
| [`deepseek-ai/DeepGEMM#593`](https://github.com/deepseek-ai/DeepGEMM/pull/593) | Exponential underflow in `sqrt_softplus` | [Upstream notes](docs/upstream_lessons.md) |

## Results on 270 compiled GPU IR units

The [development comparison](benchmarks/production_ablation.md) covers 129 Triton TTIR units, 81 CUDA C++ PTX units and 60 PTX lowerings of a subset of the Triton kernels. The counts include multiple representations of the same source. The author manually classified the alerts. Only aggregate results are public. The complete corpus, per-alert labels and historical runs are unavailable for independent reproduction.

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

CI runs the suite on Linux x86-64 and ARM64. Use Linux for the complete offline Triton tests. On macOS, `uvx` can be detected even when no compatible Triton wheel exists. The five CPU examples above use precompiled files.

```bash
python -m pip install -e ".[smt,dev]" uv
pytest -v

# Run the soundness audit gate (real pairs, adversarial controls, and differential fuzzing across LLVM/TTIR/PTX):
python scripts/soundness_benchmark.py --fuzz-cases-per-backend 50 --seed 20260401

# Require real Lean 4.34.1 + lean4export + nanoda_bin (fail instead of skipping if absent):
cd lean && lake build microscaling kernel_proofs && cd ..
FPCERT_REQUIRE_LEAN=1 pytest -v
```

The [soundness workflow](https://github.com/birnayt/fpcert/actions/workflows/soundness.yml) runs the differential fuzzer and soundness gate on every push and on a weekly schedule, failing CI if any generated program produces a concrete NaN that Stage A or Stage B marks safe.

---

## Documentation

- [`docs/architecture.md`](docs/architecture.md): NumIR, Stage A/B/C pipeline, hardware semantics, Lean 4 trusted computing base, and register-pressure rules.
- [`docs/upstream_lessons.md`](docs/upstream_lessons.md): Empirical upstream review lessons and register-pressure guidelines.
- [`benchmarks/production_ablation.md`](benchmarks/production_ablation.md): Aggregate results across three development iterations and false alert breakdown.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
