# fpcert Architecture

`fpcert` analyzes compiled GPU and CPU intermediate representations in a shared IR and three analysis stages:

```text
  PTX (.ptx) / Triton MLIR (.ttir, .ttgir) / LLVM IR (.ll, .air, .c)
                                |
                                v
                      [1] NumIR SSA Graph
         (hardware semantics: FTZ, satfinite, E4M3FN/FNUZ, E2M1, E8M0)
                                |
                                v
              [2] Stage A: Fast Abstract Interpretation
        (9-bit IEEE special-value mask + intervals + guard refinement)
                                |
                                v
      [3] Stage B: Per-Target Backward-Sliced Z3 QF_FP/QF_BV + MPFR
     (concrete witnesses, CPU replay, heuristic simplification)
                                |
               +----------------+----------------+
               |                                 |
               v                                 v
   [4a] Register Pressure Check     [4b] Stage C: Lean 4 Structural Model
  (PTX .reg + user ptxas -v logs)     (emitted .lean + lean4export + nanoda)
```

---

## 1. Unified Numerical IR (`NumIR`) and Hardware Semantics

All three frontends lower into a compact, immutable SSA graph (`src/fpcert/numir.py`) with a canonical structural SHA-256 digest (`canonical_sha256()`).

- **PTX frontend (`ptx_frontend.py`):** Parses NVIDIA PTX (`.visible .entry` / `.func`), preserving `.ftz`, `.rn`/`.rz`/`.rm`/`.rp`, `.approx`, `.satfinite`, warp shuffles (`shfl.sync.bfly`), reductions, `setp`/`selp` control-flow guards, `@%p bra` path predicates, and address provenance (`ld.param` -> `ld.global`) for differential load matching.
- **Triton MLIR frontend (`triton_frontend.py`):** Parses `.ttir` and `.ttgir`, distinguishing `arith.maximumf` (NaN-propagating) from `arith.maxnumf` (NaN-swallowing), `tt.fp_to_fp`, `tt.reduce`, `tt.make_range`, and `arith.select`/`scf.if` guards.
- **LLVM IR frontend (`llvm_frontend.py`):** Parses LLVM `.ll` text (x86/ARM64 CPU, AMDGCN LLVM, and textual Metal AIR) and `.c`/`.cpp` via `clang -S -emit-llvm -O2`, preserving fast-math flags (`fast`, `nnan`, `ninf`, `nsz`, `arcp`, `reassoc`) and denormal attributes.

`hw_semantics.py` encodes IEEE-754 and microscaling format tables (`FP4_E2M1`, `FP8_E4M3FN`, `FP8_E4M3FNUZ`, `FP8_E5M2`, `E8M0`, `BF16`, `F16`, `F32`, `F64`), plus hardware-documented saturation quirks from the NVIDIA PTX ISA and AMD CDNA3 manuals:
- NVIDIA PTX `cvt.rn.satfinite.e2m1x2.f32`: `NaN -> +6.0` (`0x7`) on Blackwell (`sm_100a`/`sm_120a`)
- NVIDIA PTX `cvt.rn.satfinite.e4m3x2.f32`: `NaN -> 0x7f` (canonical NaN) while `+/-inf -> +/-448.0`
- AMD CDNA3 `E4M3FNUZ` (`gfx942`): bias `8`, max `240.0`, `0x80` is `NaN` (no `-0.0`), diverging from NVIDIA `E4M3FN` (bias `7`, max `448.0`, `0x7f`/`0xff` are `NaN`)
- PTX `rcp.approx.ftz.f32`: flushes subnormals (`|x| < 2^-126`) to `0.0` before computing `1/0 = +inf`

---

## 2. Stage A: Fast Abstract Interpretation

`abstract_interp.py` executes an abstract interpretation pass using a product abstract domain:
1. Extended real interval `[lo, hi]`
2. 9-bit IEEE-754 special-value bitmask `{+0, -0, +sub, -sub, +fin, -fin, +inf, -inf, NaN}`
3. Subnormal FTZ tracking and exact integer intervals `[ilo, ihi]`
4. Guard and `SELECT` predicate refinement (`setp`/`selp`/`cmpf`/`@%p bra`)
5. Zero-provenance tracking (`zero_sources`) to avoid false alarms on properly guarded zero blocks (`SFValue != 0.0f ? rcp(SFValue) : 0.0f`)

`scan-wheel` ranks suspect kernels and sends up to 30 to Stage B by default. `scan-ir` can run Stage B independently of the Stage A result. `verify-ir` checks the requested property directly on both parsed functions. Input bounds use node IDs, which must match the intended loads in each file.

Stage A emits structured `HazardFinding` cones (`ZERO_DIV_OR_RCP_INF`, `UNEXPECTED_NAN`, `SILENT_SATURATION_CORRUPTION`, `SHIFT_UB`, `CATASTROPHIC_CANCELLATION`) that prioritize Stage B queries. Zero-dependency installations (`pip install -e .`) run Stage A via `fpcert scan-ir --stage-a-only`.

---

## 3. Stage B: Backward-Sliced Z3 `QF_FP` / `QF_BV` + selective MPFR

`smt_encoder.py` and `witness_minimizer.py` verify five safety properties over each suspicious target cone:

| Property | Violation Condition |
|---|---|
| `NO_UNEXPECTED_NAN` | A finite (or allowed `-inf` mask) input produces `NaN` at an output or hazardous sink. |
| `NO_ZERO_DIV_OR_RCP_INF` | Division or reciprocal denominator evaluates to `+/-0.0` (or subnormal under `.ftz`). |
| `NO_SILENT_SATURATION_CORRUPTION` | A `NaN` or overflowed value is silently converted into a finite value (e.g. `NaN -> +6.0` in `cvt.rn.satfinite.e2m1x2.f32`, or `maxnum(NaN, -448.0) -> -448.0` feeding FP8). |
| `NO_SHIFT_UB` | An integer shift amount falls outside `[0, bitwidth - 1]` (undefined behavior in C/C++/CUDA and poison value in LLVM IR; PTX shifts clamp in hardware and are checked against C/CUDA source semantics). |
| `NO_CATASTROPHIC_CANCELLATION` | Finite normal input causes severe precision loss verified against an independent 400-bit MPFR (`gmpy2`) oracle (e.g. `log(1 + exp(x))` or `fma(h, tanh(h), h)` collapsing to `0.0` in the negative tail). |

Key design invariants and soundness boundaries in Stage B:
- **Per-target backward cone slicing (`slice_function_to_roots`):** Isolates the transitive backward data-flow and path-predicate cone of each target node, preventing large pointer-arithmetic functions from stalling Z3.
- **Finite float-bit input contract (enabled by default; `--allow-raw-bit-nan` to disable):** Untyped `ld.global.b16`/`b32`/`b64` loads whose sole consumers are float `BITCAST` or lane-unpack ops are constrained to finite IEEE-754 bit patterns. Loads also consumed by integer ops, bitmasks, or packed FP8/FP4 casts remain unconstrained. In `verify-ir`, differential comparisons intersect the inferred finite load sets across `orig` and `patched` by address provenance so both sides are checked over the exact same input domain.
- **Model assumptions and fail-closed boundaries:**
  - *Unknown / unmodeled opcodes:* Nodes whose semantics are not modeled fail closed (returning `UNKNOWN` rather than `UNSAT` when reachable in the target cone).
  - *Approximate and transcendental instructions:* `fp.sqrt` is native in SMT-LIB FP; transcendental ops (`exp`, `log`, `tanh`, `erf`) and `.approx` PTX ops (`rcp.approx`, `ex2.approx`, `lg2.approx`, `rsqrt.approx`) are modeled via piecewise/rational encodings or explicit error bounds, and candidate witnesses are replayed with `eval_concrete_ieee` on CPU. The FMA path uses a 200-bit MPFR context. Cancellation checks can also use `eval_mpfr200`, which uses a 400-bit context. Other witnesses can have a null MPFR reference.
  - *Loops and CFG:* Analysis operates on straight-line and finite-unrolled SSA slices; loop-carried values without unrolling are over-approximated as fresh symbolic inputs. Consequently, `UNSAT` / `PATCH_VERIFIED_FIX` is relative to the extracted NumIR slice and explicit input contracts (`--bound`, `--allow-neginf`, finite float-bit contract).

---

## 4. Stage C: Lean 4 Structural Model Certification + `nanoda`

When Stage B proves `UNSAT` on a patched kernel, `lean_cert_emitter.py` inspects the NumIR def-use graph for supported guarded structural families (such as guarded FP4/FP8 reciprocal scale `SFValue != 0.0f`, scaled positive-floor reciprocal `max(|x|, eps) * c`, masked shift width, or finite-input `NaN`-free conversion):

1. Emits a standalone Lean 4 module importing the bundled zero-Mathlib `lean/microscaling/` library (`E2M1`, `FP8`, `E8M0`, `Blocks`, exact rational `Q`).
2. Compiles the module against the prebuilt `lean/.lake/build/lib/lean/microscaling.olean` (`Lean 4.34.1`).
3. Audits every emitted theorem with `Lean.collectAxioms`, rejecting any `sorry`, `sorryAx`, `native_decide`, or `Lean.ofReduceBool` (only standard axioms `propext`, `Classical.choice`, `Quot.sound` are permitted).
4. Exports the compiled environment with `lean4export` and independently typechecks all exported declarations with the Rust verifier `nanoda_bin`.
5. Prints `scope`, `assumptions` (`arch`, `property`, `bounds`, `allow_neginf`, `allow_raw_bit_nan`, `inferred_finite_bit_loads`), and verified `axioms` in the CLI summary, and embeds all of those fields plus the full `trusted_computing_base` list in `ir_safety_certificate.json` (written when `--out-dir` is supplied).

### Bundled Standalone Lean 4 Libraries (`lean/`)
- `lean/microscaling/`: Zero-Mathlib Lean 4 (`v4.34.1`) formalization of `E2M1` (FP4), `E4M3FN` / `E4M3FNUZ` (FP8), `E8M0` (OCP MX shared exponent), `NVFP4`/`MXFP4` blocks, and exact rational arithmetic (`Q.lean`).
- `lean/kernel_proofs/`: Four standalone proof subdirectories (`nvfp4_block_bounds_and_scale_safe`, `fp8_e4m3fn_vs_fnuz_and_reciprocal_scale`, `onednn_v4_gelu_erf_algebraic_safe`, `online_softmax_and_rmsnorm_fp_safe`), each containing `Defs.lean`, `Challenge.lean`, `Solution.lean`, `comparator.json`, and `dag.json`. All four compile with `cd lean && lake build microscaling kernel_proofs` using zero Mathlib dependencies.

### Trusted Computing Base for `certify-ir`
`certify-ir` explicitly reports `scope=Z3_IR_UNSAT_PLUS_LEAN4_STRUCTURAL_MODEL_THEOREMS`. The Lean 4 + `nanoda_bin` step independently verifies the extracted arithmetic safety theorems over the rational/bit-vector model in `lean/microscaling/`, NOT a full mechanized semantics of PTX/CUDA/Triton hardware. The Python frontends, Stage A/B cone slicer, Z3 solver, and def-use guard extractor remain part of the trusted computing base.

---

## 5. Register Pressure Analysis (`register_pressure.py`)

`fpcert verify-ir` compares whole-kernel register usage between `orig` and `patched`:
- **PTX virtual declarations:** Parses `.reg .f32/.b32/.b64/.pred ...` counts directly from `.ptx` files (`register_delta`).
- **Physical `ptxas -v` logs (user-supplied):** When `--orig-ptxas-v` and `--patched-ptxas-v` are provided (`fpcert` parses these logs and does not invoke `ptxas` itself), physical `Used N registers` (`regs_delta`), `spill stores` (`spill_stores_delta`), `spill loads` (`spill_loads_delta`), and `stack frame` (`stack_frame_delta`) take precedence over virtual `.reg` declarations.
- **Hot attention/GEMM gating:** Kernels identified as attention/GEMM (by `--kernel-category attention|gemm` or name/path patterns) report `REGISTER_PRESSURE_UNVERIFIED` when physical `ptxas -v` logs are absent, and raise `REGISTER_PRESSURE_RISK` (`requires_mandatory_human_review = true`) when physical registers, spills, or stack-frame bytes increase (or when virtual registers increase and no `ptxas -v` logs override them). Register warnings and optional Python API clean-domain equivalence results are separate from the property verdict. Foreign callee spills inside `ptxas -v` logs raise `CALLEE_SPILLS_PRESENT`.
