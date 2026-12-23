# fpcert

`fpcert` is a static and symbolic verifier for compiled GPU and CPU numerical intermediate representations (**PTX**, **Triton MLIR**, and **LLVM IR**). It targets floating-point, IEEE-754 special-value, and sub-8-bit microscaling bugs (**NVFP4**, **MXFP4**, **FP8 E4M3FN/FNUZ**, **E8M0**) in AI inference and training kernels.

Given compiled kernel IR, `fpcert`:
1. Runs fast abstract interpretation (**Stage A**, `< 5 ms/kernel`) over extended intervals, a 9-bit IEEE special-value domain, FTZ tracking, and control-flow guards.
2. Slices each suspicious target cone backward and runs **Z3 `QF_FP`/`QF_BV` + 200-bit MPFR** (**Stage B**) to synthesize concrete bit-exact counterexample inputs or prove `UNSAT` over the extracted NumIR slice.
3. Compares `orig` vs. `patched` IR differentially (`verify-ir`), parses user-supplied `ptxas -v` register/spill logs alongside PTX `.reg` declarations, and emits standalone **Lean 4 theorems over an extracted guarded arithmetic model** (`certify-ir`) independently typechecked by `nanoda_bin`.

![fpcert terminal demo showing differential verification of Blackwell NVFP4, Triton FP8, and Ring-Attention LSE kernels](docs/assets/demo.gif)

---

## Quickstart

Requires **Python >= 3.11**. On Linux, if `gmpy2` builds from source or you pass `.c` files to `scan-ir`, install `clang`, `libgmp-dev`, `libmpfr-dev`, and `libmpc-dev`.

```bash
git clone https://github.com/birnayt/fpcert.git fpcert
cd fpcert
pip install -e ".[smt]"
```

*(A zero-dependency core install `pip install -e .` runs Stage A abstract interpretation via `fpcert scan-ir --stage-a-only` without `z3-solver` or `gmpy2`. `verify-ir`, `certify-ir`, and Stage B SMT require `.[smt]`.)*

### 1. Prove a real Blackwell FP4 silent saturation bug and verify the patch (`NVIDIA/TensorRT-LLM#24462`)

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

On the all-zero FP4 block (`ld_1 = 0.0`, `ld_2 = 1.0`), `orig.ptx` computes `rcp(0.0) = +inf`, `0.0 * +inf = NaN`, and `cvt.rn.satfinite.e2m1x2.f32` silently converts `NaN` into `+6.0` (`obs=6.0`). Guarding on the post-narrowing `SFValue != 0.0f` eliminates the bug (`UNSAT`). *(In this minimal standalone PTX fixture, `register_delta=4` counts virtual `.reg` declarations; compiling the full upstream `FP4Converter` kernel with `ptxas -v` showed `0` extra physical registers and `0` spills.)*

### 2. Prove FP16 positive-overflow sign-flip and NaN swallowing in Triton MLIR (`vllm-project/vllm#76940`)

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

Here both FP16 inputs are strictly positive (`load_8 = 0x5eae = +427.5`, `load_9 = 0x5be0 = +252.0`). Their product `+107730.0` overflows FP16 (`max = 65504.0`) to `+inf`, yielding `scale = +inf`, `val / scale = +inf / +inf = NaN`, and `maxnum(NaN, -448.0)` silently swallows `NaN` into `-448.0` (flipping the sign of a positive overflow). Clamping before the FP16 downcast eliminates the violation (`UNSAT`).

### 3. Verify `(-inf) - (-inf) = NaN` fix with user-supplied `ptxas -v` register-pressure gating (`NVIDIA/TransformerEngine#4180`)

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

### 4. Emit and independently verify a Lean 4 structural model certificate (`certify-ir`)

**Prerequisites (optional, only needed for `certify-ir`):**
1. Install [elan](https://github.com/leanprover/elan) and build the zero-Mathlib Lean 4 library (`lean/lean-toolchain` pins `leanprover/lean4:v4.34.1`, zero packages in `lean/lake-manifest.json`, builds in ~15 seconds):
   ```bash
   cd lean && lake build microscaling kernel_proofs && cd ..
   ```
   `fpcert` locates `lean/` via `$FPCERT_LEAN_ROOT`, then `<repo>/lean`, then `./lean`.
2. Install [`lean4export`](https://github.com/leanprover/lean4export) built against `v4.34.1` and [`nanoda_bin`](https://github.com/ammkrn/nanoda_lib) (`cargo install --git https://github.com/ammkrn/nanoda_lib --bin nanoda_bin`) on `PATH`.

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
| `fpcert scan-ir <file>` | Scan `.ptx`, `.ttir`/`.ttgir`, `.ll`/`.air`, or `.c` (via `clang`) with Stage A (`--stage-a-only`) or Stage A + Stage B Z3 + MPFR | `0` clean, `2` SAT found, `3` input/parse error |
| `fpcert verify-ir --orig A --patched B` | Differential verification (`orig` SAT -> `patched` UNSAT), clean-domain equivalence check, and PTX / user-supplied `ptxas -v` register-pressure check | `0` `PATCH_VERIFIED_FIX`, `2` unverified/regression, `3` input/path error |
| `fpcert certify-ir <file> --property P` | Stage B Z3 UNSAT -> Lean 4 structural model theorem emission -> `Lean.collectAxioms` audit -> `lean4export` -> `nanoda_bin` | `0` certified, `2` not certified/unsupported cone, `3` input/error |
| `fpcert scan-wheel <artifact>` | Extract PTX from `.whl`, `.so`, `.cubin`, `.ptx`, or directory (requires `cuobjdump` for compiled binaries containing embedded PTX) and run Stage A + Stage B | `0` no P0 SAT, `2` P0 SAT found, `3` extraction/error |

*(Note: to discover input node IDs such as `ld_2` or `ld_4` for `--bound` / `--allow-neginf`, run `fpcert scan-ir <file> --stage-a-only --json` and inspect the `load` node IDs. Compiled `.cubin` or wheel binaries containing only SASS without embedded PTX yield zero PTX kernels under `cuobjdump -ptx`.)*

---

## Upstream Bug Reports and Patches (as of 2026-12-23)

All 9 GPU and CPU pull requests below were discovered or verified with `fpcert`'s IR pipeline and validated on real hardware (GPU PRs executed on an RTX 5090 `sm_120`, with `sglang#60334` also reproduced by an upstream reviewer on 8x H20; `oneDNN#6896` benchmarked on Intel AVX-512 and AVX2):

| Repository & PR | IR Format | Bug Class Verified | Status (2026-12-23) | Bundled Example |
|---|---|---|---|---|
| [`NVIDIA/TensorRT-LLM#24462`](https://github.com/NVIDIA/TensorRT-LLM/pull/24462) | PTX (`sm_120a`) | Zero/underflowed NVFP4 block scale `rcp(0) -> NaN -> +6.0` silent saturation + `UE8M0` `2^-127` FTZ | OPEN (approved by a maintainer, not yet merged) | [`examples/trtllm_fp4_converter/`](examples/trtllm_fp4_converter/) |
| [`uxlfoundation/oneDNN#6896`](https://github.com/uxlfoundation/oneDNN/pull/6896) | LLVM IR (C reference model of x64 JIT) | Negative-tail catastrophic cancellation in x64 `gelu_erf` (`1 + erf(-x)` -> `0.0`) | OPEN (approved by a maintainer, not yet merged) | [`examples/onednn_gelu_erf/`](examples/onednn_gelu_erf/) |
| [`vllm-project/vllm#76940`](https://github.com/vllm-project/vllm/pull/76940) | Triton `.ttir` | FP16 overflow -> `+inf` -> `div(+inf,+inf) = NaN` -> sign-flip `-448.0` and `127/128` neighbor `NaN` poisoning | OPEN | [`examples/vllm_silu_mul_quant/`](examples/vllm_silu_mul_quant/) |
| [`sgl-project/sglang#60334`](https://github.com/sgl-project/sglang/pull/60334) | Triton `.ttir` | `sqrt(softplus(x))` underflow to `0.0` for `x <= -16.64` -> `0/0 = NaN` in DeepSeek-V4 router | OPEN (reproduced and verified by a reviewer on 8x H20) | [`examples/sglang_hash_topk/`](examples/sglang_hash_topk/) |
| [`NVIDIA/TransformerEngine#4180`](https://github.com/NVIDIA/TransformerEngine/pull/4180) | PTX (`sm_90a` PTX, tested on `sm_120`) | `(-inf) - (-inf) = NaN` in context-parallel `LseCorrectionFunctor` (`13 -> 13` physical regs, `0` spills) | OPEN | [`examples/transformer_engine_lse/`](examples/transformer_engine_lse/) |
| [`sgl-project/sglang#60620`](https://github.com/sgl-project/sglang/pull/60620) | Triton `.ttir` | FP16 overflow sign-flip, `127/128` neighbor `NaN` poisoning, and `NaN` masking in `silu_and_mul_block_quant` | OPEN | same pattern as `vllm_silu_mul_quant` |
| [`flashinfer-ai/flashinfer#11234`](https://github.com/flashinfer-ai/flashinfer/pull/11234) | PTX (`sm_90a` PTX, tested on `sm_120`) | Negative-tail cancellation (`x <= -16.64 -> 0.0`) in shared Mamba-2 `softplus` (`10 -> 10` physical regs) | OPEN | see [`docs/upstream_lessons.md`](docs/upstream_lessons.md) |
| [`pytorch/FBGEMM#7088`](https://github.com/pytorch/FBGEMM/pull/7088) | Triton `.ttir` | BF16 overflow sign-flip, `127/128` neighbor `NaN` poisoning, and `NaN` masking in `_fbgemm_silu_mul_quant` | OPEN | same pattern as `vllm_silu_mul_quant` |
| [`deepseek-ai/DeepGEMM#593`](https://github.com/deepseek-ai/DeepGEMM/pull/593) | PTX (`sm_120`) | Negative-tail `expf` underflow in `sm100_mega_gate` `sqrt_softplus` (`25 -> 20` physical regs in `vec4` overload on `sm_120`, `-5` regs) | OPEN | see [`docs/upstream_lessons.md`](docs/upstream_lessons.md) |

*(Note: `examples/onednn_gelu_erf/` is compiled with `clang -S -emit-llvm -O2` from a C reference model of the x64 Xbyak JIT `gelu_erf` polynomial because Xbyak emits machine code directly rather than LLVM IR. Additional earlier Rust SIMD PRs that informed our register-pressure and contract-triage rules, outside the GPU/LLVM IR pipeline, are recorded in [`docs/upstream_lessons.md`](docs/upstream_lessons.md).)*

---

## Production Corpus Ablation (270 Real GPU IR Units)

Measured apples-to-apples across three development iterations on a fixed corpus of **270 compiled GPU IR units** (**129 Triton `.ttir`** across `sm_90`/`gfx942`, **81 CUDA C++ `.ptx`**, **60 Triton-lowered `.sm90.ptx`** subsets of the Triton kernels; **0 synthetic lit fixtures**). Full metrics and root-cause breakdown are in [`benchmarks/production_ablation.md`](benchmarks/production_ablation.md).

![fpcert 270-unit production GPU IR corpus ablation](docs/assets/ablation_270.png)

| Metric | Iteration 1 (baseline) | Iteration 2 (cone slicing) | Iteration 3 (`fpcert 0.1.0`) |
|---|---:|---:|---:|
| PTX Stage B resolved | `0 / 147` (`0.0%`) | `141 / 141` (`100%`) | `141 / 141` (`100%`) |
| PTX `SIGKILL` timeouts | `64` | `0` | `0` |
| `OverflowError` / `Z3Exception` crashes | `3` / `1` | `0` / `1` | `0` / `0` |
| Triton `.ttir` genuine / total SAT | `0 / 21` (`0.0%`) | `4 / 13` (`30.8%`) | **`11 / 16` (`68.8%`)** |
| CUDA C++ `.ptx` genuine / total SAT | `0 / 0` (not resolved) | `6 / 16` (`37.5%`) | **`6 / 6` (`100.0%`)** |
| Triton `.ptx` genuine / total SAT | `0 / 0` (not resolved) | `0 / 10` (`0.0%`, `100%` FP) | **`0 / 6` (`0.0%`, `100%` FP)** |
| Triton `.ptx` raw-bit `NaN` FPs (subset of above) | `0` (not resolved) | `8` | **`0`** |
| **Overall genuine / total SAT** | `0 / 21` (`0.0%`) | `10 / 39` (`25.6%`) | **`17 / 28` (`60.7%`)** |
| **Overall false-positive rate** | `100.0%` | `74.4%` | **`39.3%`** |
| **Known-target rediscovery (5 target classes)** | `0 / 5` | `3 / 5` | **`5 / 5`** |

Of the `11` remaining false positives across 270 IR units (`5` in `.ttir`, `6` in Triton `.ptx`, `0` in CUDA C++ `.ptx`), **10** arise from host or cross-kernel invariants outside single-kernel IR (`5` unmodeled positive scalar preconditions, `3` pre-normalized upstream tensor invariants, `2` launcher shape invariants), and **1** is an `fpcert` abstraction gap (a multi-dimensional masked store predicate). Auditing Triton kernels at the `.ttir` level is strongly preferred over Triton-lowered `.ptx`.

---

## Scope and Limitations

- **Single-kernel IR boundary:** `fpcert` analyzes one kernel IR unit at a time without whole-program host launcher or cross-kernel invariants. Supplying known preconditions via `--bound` and `--allow-neginf` can eliminate many caller-contract false positives.
- **Finite float-bit input contract:** By default, untyped PTX `b16`/`b32`/`b64` loads feeding only float `BITCAST` or lane-unpack instructions are constrained to finite IEEE-754 bits (never suppressing packed FP8/FP4 casts or integer-used loads). Pass `--allow-raw-bit-nan` to disable this contract.
- **Bounded loop slices:** Stage B analyzes straight-line and finite-unrolled SSA cones; loop-carried values without unrolling are over-approximated as fresh symbolic inputs, so `UNSAT` / `PATCH_VERIFIED_FIX` is relative to the extracted slice and explicit input contracts.
- **Approximate and transcendental instructions:** `fp.sqrt` is native in SMT-LIB FP, while transcendental ops (`exp`, `log`, `tanh`, `erf`) and `.approx` PTX ops (`rcp.approx`, `ex2.approx`, `lg2.approx`, `rsqrt.approx`) use piecewise/rational SMT encodings and concrete IEEE/MPFR-200 replay (not live GPU execution). Unmodeled opcodes fail closed (`UNKNOWN`).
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
- [`benchmarks/production_ablation.md`](benchmarks/production_ablation.md): Full 270-unit production IR ablation and false-positive breakdown.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
