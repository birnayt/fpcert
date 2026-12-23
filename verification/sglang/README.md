# SGLang hash top-k normalization

[CI and proof artifacts](https://github.com/birnayt/fpcert/actions/workflows/sglang.yml) · [Lean definitions](Router.lean) · [Recorded FP32 words](gpu.json)

The CPU fixture finds `0xc1880000` (−17). The GPU harness feeds that value to eight selected experts and calls `hash_topk_triton` directly from the pinned [base](https://github.com/sgl-project/sglang/blob/71351b31834c18d7b1cfbade97fe9d976b823b24/python/sglang/kernels/ops/moe/triton_hash_topk.py) and [PR #60334 revision](https://github.com/sgl-project/sglang/blob/700c2a0c812faa36e83f3b1a6b0fda780e08d63a/python/sglang/kernels/ops/moe/triton_hash_topk.py). Both files are SHA-256 checked before import. The upstream module describes a HIP fallback. This experiment invokes that Triton path on NVIDIA hardware. It does not exercise the default CUDA C++ dispatch or load an LLM.

## Observations

RTX 5090, PyTorch 2.7.1+cu128, Triton 3.3.1, FP32 inputs, eight routed experts, no shared experts, routing scale 1. Each revision ran twice on the same ten synthetic rows. Both launches had identical weights and expert IDs within each revision. A [second RTX 5090](gpu-second.json) with driver 595.99.02 reproduced both normalized TTIR modules, all expert IDs and all 160 weight words from driver 610.57.04. Both cubin hashes differed. The ten synthetic rows provide regression coverage only.

| Eight selected logits | Base weights | Patched weight per lane | Patched sum |
| --- | --- | --- | --- |
| −17 | NaN | 0.125 | 1 |
| −22 | NaN | 0.125 | 1 |
| −100 | NaN | 0.0167092755 | 0.13367420435 |
| −250 | NaN | 0 | 0 |
| +1 | 0.125 | 0.125 | 1 |

All ten patched rows had finite nonnegative outputs. Eight had mass within `10⁻⁵` of one. The other two conform to epsilon regularization. A caller requiring a probability distribution must handle that case explicitly. The harness also checks −16, 0, +100 and two heterogeneous rows against a binary64 reference with the same epsilon. The reference uses the negative-tail asymptote below −40. See [the numerical checks and tolerances](gpu.py).

### Why −100 and −250 differ

For a negative logit, the compensated score uses `exp(x/2)` when `1 + exp(x)` rounds to one. At −100, correctly rounded `exp(−100)` is subnormal in binary32 and may flush to zero. The relevant factor `exp(−50)` is **normal** (about 1.93 × 10⁻²²). Eight such scores total about 1.54 × 10⁻²¹, so adding 10⁻²⁰ to the denominator explains the mass near 0.133674 even with no underflow of the scores. At −250, `exp(−125)` itself lies below half the smallest binary32 subnormal and rounds to zero. The rational mass theorem takes scores as inputs. It does not derive these transcendental results. [A separate Triton probe](../quant/gpu.py) records both exponentials under the same compiler.

The [PR's test](https://github.com/sgl-project/sglang/pull/60334/files) includes −250 and computes the reference with the same epsilon. A [reviewer](https://github.com/sgl-project/sglang/pull/60334#pullrequestreview-6457076991) also observed zero weights. [Earlier CUDA work](https://github.com/sgl-project/sglang/pull/34459) records the zero-underflow behavior. A unit-sum requirement would be a separate routing contract.

## What the proof checks

1. [Two captured TTIR modules](patch.ttir) have their source locations stripped. [capture.py](capture.py) quotes every line and the recorded words into Lean. The small Lean decoder checks the masks, reduction, denominator, broadcast, division, selection and stored value at the pinned SSA positions. It accepts only the two known normalization patterns. A separate decoder and register interpreter cover the active lane from the loaded logit to the score. Lean checks eight base assignments and eighteen patch assignments against the two formulas. For a nonpositive logit with a rounded sum of one and the stated elementary identities, the base score collapses to zero and the patch score simplifies to exp(x/2). This conditional result permits underflow in exp(x/2). The decoder trusts well-formed SSA, the external quotation, and the mapping of TTIR operations to the listed semantics.
2. For arbitrary implementations of reduction, addition and division, the decoded slices compute `xᵢ / S` and `xᵢ / (S + ε)` respectively. Each operation is a parameter. This preserves the operation structure without assuming floating-point associativity.
3. In an exact interpretation, scores are nonnegative integers in units of `2⁻¹⁴⁹`. Fractions are numerator-denominator pairs. Lean checks the rounding interval for `ε = 0x1e3ce508`, the zero-row outcomes, a positive patched denominator, and total mass `S/(S+ε)`. The mass deficit is at most `10⁻⁵` exactly when `S ≥ 99999 ε`. Intermediate FP32 rounding is outside that theorem.
4. A separate theorem checks the stored GPU output words with integer arithmetic. It checks which rows are all NaN on the base, all patched rows for nonnegative finite outputs, three exact patched rows, and the ten mass tests. The proof assumes the recorded bits. It does not authenticate the device or derive those bits from PTX.

The SMT check uses the [reduced scalar fixture](../../examples/sglang_hash_topk/). It supplies the witness. The theorem covers the normalization slice of the actual Triton specialization. Correctness of the parameterized transcendental and rounding operations, general MLIR semantics, machine-code lowering, the scalar SMT result, memory accesses and end-to-end equivalence remain outside the proof.

## Reproduce

Run from the repository root. CI rebuilds the two JIT functions for sm_120 on Linux with Triton 3.3.1, compares normalized TTIR byte for byte, and generates a new proof from the archived capture. For offline compilation only, the unused Torch import is removed while preserving line numbers. CI uses no GPU credentials. Live runs are explicit and use an already provisioned GPU.

### Independent replay

With Git, Python 3, rustup and a linker, use the matching Git revision and the extracted `sglang-cert-<commit>` artifact. The checker uses its own pinned hashes and accepts only `propext` and `Quot.sound`. A changed proof requires a reviewed update to [the pins](expected.sha256).

```bash
tmp=$(mktemp -d)
bash verification/tools.sh checker "$tmp/tools"
PATH="$tmp/tools/bin:$PATH" python3 verification/sglang/replay.py /path/to/extracted-artifact
```

### Rebuild with the captured GPU data

Use the [FP4 setup](../README.md#regenerate-from-a-clean-checkout) through the PATH and ELAN_TOOLCHAIN exports. Then run

```bash
python verification/sglang/build.py "$tmp/sglang"
python verification/sglang/controls.py "$tmp/sglang"
python verification/sglang/replay.py "$tmp/sglang"
```

The controls mutate the witness, the −100 row, proof bytes and manifest. They also recompile a modified quotation in which the divisor bypasses the epsilon. A second mutation changes the half-logit multiply to a multiply by one. Lean must establish that the respective decoders reject both changes.

### New GPU run

Install fpcert with the SMT extra on the control machine. Use a disposable GPU environment with `pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel` and an RTX 5090. With a trusted SSH config alias and verified host key, one command regenerates the witness, transfers the public files, runs both kernels and compares both TTIR modules and all 160 output words to the capture.

```bash
python verification/sglang/live.py /tmp/new-sglang-run --ssh my-gpu
```

Omit `--ssh my-gpu` to run locally on the GPU. Use a fresh output directory each time. The command records environment details and retains differing results for inspection. Provisioning and billing stay with the operator. Destroy a rented instance after use. To regenerate proofs from a fresh matching run, pass `--capture /tmp/new-sglang-run/capture` to `build.py`. Independent replay pins the full reference record, including hardware metadata. A different driver or cubin hash may therefore produce a distinct bundle even with identical TTIR and weights.
