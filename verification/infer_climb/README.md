# Infer-climb Inkling Triton softmax audit and RTX 4090 confirmation

This directory records an independent audit of the retained Triton online-softmax kernel from `Sudhendra/infer-climb` (Apache-2.0, commit `b1f69fe6bb4076e0a3e5e8156f8ff1a2e9597105`, `results/verifier_audit/softmax_v4_repro.json`, field `original_retained_triton_kernel.code`).

## Finding and domain boundary

The kernel passed the repository's `v5` and `v5_invariants` checks, which generate finite inputs. When a leading block of `BLOCK = 8192` logits is masked with `-inf` (common in causal or block-masked attention) while the rest of the row is finite (`0.0`), the first tile reduction returns `m_new = -inf`, so `m - m_new` evaluates `(-inf) - (-inf) = NaN` and poisons the entire `393,216`-column row.

- When presented with that masked input explicitly, the `v5` comparator rejects the original kernel output (`rel_err = inf`, `rel_l2 = inf`).
- Guarding only the shift (`shift = tl.where(m_new == -float('inf'), 0.0, m_new)`) eliminates all NaNs with zero register increase and zero measurable latency overhead.

## Real GPU confirmation (NVIDIA GeForce RTX 4090, SM 8.9)

Executed natively with `TRITON_INTERPRET=0` on `NVIDIA GeForce RTX 4090` (`sm_89`, CUDA `12.4`, PyTorch `2.5.1+cu124`, Triton `3.1.0`, driver `595.112.07`):

| Test case (`393,216` columns, `BLOCK=8192`, `num_warps=8`) | Original (`NaN`s / `v5`) | Patched (`NaN`s / `v5`) |
| - | - | - |
| Finite probes (`uniform_0..2`, `signed_wide`, `axis_asymmetric`, `zeros`, `-250`, `grouped`, `-1e9`, `FLT_MIN`) | `0` / PASS | `0` / PASS |
| `prefix_8191` (`8,191` `-inf`, rest `0.0`) | `0` / PASS | `0` / PASS |
| `prefix_8192` (`8,192` `-inf`, rest `0.0`) | `393,216` / REJECT | `0` (`max_abs = 0.0`) / PASS |
| `prefix_8193` and `prefix_393215` | `393,216` / REJECT | `0` (`max_abs = 0.0`) / PASS |
| `suffix_8192` (trailing `-inf` block) | `0` / PASS | `0` / PASS |
| Full KernelBench shape `(4096, 393216)` with `prefix_8192` | `1,610,612,736 / 1,610,612,736` (`100%` NaN) | `0` (`unequal_to_ref = 0`, `max_abs = 0.0`) |
| Normal finite `(4096, 393216)` `randn` parity | baseline | bitwise identical (`max_abs_diff = 0.0`) |

- **Paired AB/BA latency on `(4096, 393216)` FP32 (30 rounds):** `21.2004 ms` vs `21.2055 ms`, median paired delta `+0.041%` (IQR `[-0.30%, +0.38%]`).
- **`ptxas -v -arch=sm_89`:** `48` registers and `0` spill bytes before and after (`regs_delta = 0`, `spills_delta = 0`).

## Static IR verification in `fpcert` (TTIR and PTX)

Inspecting this kernel exposed an MLIR frontend limitation in `fpcert` where multi-result `scf.for` projections (`%9#0`, `%9#1`) lost their `#index` suffix and merged into a single implicit input. Fixing `src/fpcert/triton_frontend.py` to preserve `#index` projections and bind `scf.for` `iter_args` / `scf.yield` allows `fpcert` to catch and verify the bug directly on both GPU-compiled IR artifacts:

- **TTIR (`original.gpu.ttir` vs `fixed.gpu.ttir`):** Stage A flags `MASKED_REDUCTION_NAN` on `arith.subf %arg5, %22` (`m - m_new`) and clears it after the patch; Stage B SMT proves `UNSAT` under finite inputs, `SAT` (`load_24 = 0xff800000`, `obs = nan`) under `--allow-neginf` on the original kernel, and `UNSAT` under `--allow-neginf` on the patched kernel.
- **PTX (`original.gpu.ptx` vs `fixed.gpu.ptx`):** Stage A `MASKED_REDUCTION_NAN` alerts drop from `1` (`sub.f32 %f154, %f364, %f3`) to `0`.

## Reproduce on CPU

```bash
python3 verification/infer_climb/check.py
```
