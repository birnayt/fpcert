# vLLM and TensorRT-LLM quantization replay

[CI runs and downloadable proof bundles](https://github.com/birnayt/fpcert/actions/workflows/quant.yml) · [Upstream source locks](pins.json) · [Lean definitions](Quant.lean) · [Recorded words](gpu.json)

Two separate RTX 5090 rentals ran the same cases with driver 595.112.07, PyTorch 2.7.1+cu128, Triton 3.3.1 and nvcc 12.8.61. Every vLLM specialization and converter entry ran twice per capture. The two records, including the IR hashes, are byte-identical. They are regression observations on the same software stack. Device provenance is external to the proof.

## vLLM

The harness extracts the complete decorated `_silu_mul_quant_sorted_kernel` definition from [base](https://github.com/vllm-project/vllm/blob/1962218ab44de15dace87130f2fe6274eec0ed51/vllm/model_executor/layers/fused_moe/experts/triton_moe.py) and [PR #76940](https://github.com/vllm-project/vllm/blob/237144100459ea95dc4d861af79f33fd7b352f2e/vllm/model_executor/layers/fused_moe/experts/triton_moe.py). Direct invocation uses 16 rows, one 128-element group per row, and no padding. Production dispatch and the surrounding MoE are outside this run. The FP16 case uses the two values from the scalar SMT witness. The BF16 case uses the PR's separate stress input. Each of the 127 adjacent lanes uses gate 4 and up 1.

| First lane | Base | PR | NaN neighbors after FP32 reconstruction |
| --- | --- | --- | --- |
| FP16 gate 427.5, up 252 | `0xfe`, scale +∞ | `0x78`, scale 256 | 127 → 0 |
| BF16 gate and up 2e19, rounded to BF16 | `0xfe`, scale +∞ | `0x78`, scale 2¹²⁰ | 127 → 0 |
| Real NaN in up, both dtypes | `0xfe` (−448) | `0x7f` (NaN) | 0 → 0 |

**The BF16 outlier still reconstructs to +∞.** E4M3FN `0x78` represents 256. At scale 2¹²⁰ the exact product 2¹²⁸ exceeds FP32 range. The 127 ordinary neighbors quantize to zero under this extreme scale. The patch stops them becoming NaN. It cannot preserve their original magnitudes at that scale. FP16 reconstructs to 65536 in FP32, distinct from the pre-narrowing cap of 65504. Negative overflow, infinity and ordinary rows are also retained in [the results](gpu.json). Reconstruction here is an explicit FP32 multiply outside the upstream kernel. The [H200 composition study](../vllm_bf16/README.md) tests GEMM2, `moe_sum`, RMSNorm and a synthetic output projection with random block-FP8 weights. A separate audit examines trained DeepSeek-V3 weights.

## TensorRT-LLM

[Base](https://github.com/NVIDIA/TensorRT-LLM/blob/6708dbd2c850b5b1db62ec358a3616a249918f81/cpp/tensorrt_llm/kernels/fusedLayernormKernels/fp4_converter.cuh) and [PR #24462](https://github.com/NVIDIA/TensorRT-LLM/blob/6aa770a98ef5c38793df7157b0442ef70f81fd15/cpp/tensorrt_llm/kernels/fusedLayernormKernels/fp4_converter.cuh) supply the two `FP4Converter` definitions. [kernels.py](kernels.py) copies the definitions and four pinned conversion and addressing helpers into a standalone CUDA translation unit. The driver loads the [emitted PTX](converter.ptx). The third variant `sf` changes only the two guard operands in the PR for comparison.

For each type, one warp processes 16 blocks of 16 values, global scale 1, E4M3 local scale. Only the even thread receives a valid scale pointer from the upstream offset helper. The harness therefore enables stores on even lanes and uses two passes swapping the eight-value halves to reconstruct each payload. Both lanes participate in the shuffle. The experiment excludes full fused RMSNorm, production memory layout validation and end-to-end inference.

| Input | Base payload | PR guarding `vecMax` | Control guarding `SFValue` |
| --- | --- | --- | --- |
| 16 positive zeros | `77` × 8 | `00` × 8 | `00` × 8 |
| 15 zeros and 2⁻¹⁰ | `77` × 8 | `77` × 8 | `00` × 8 |
| 15 zeros and 3/512 | `77` × 8 | `77` × 8 | `00` × 8 |

These rows have scale zero. Both representations dequantize to zero. A nonzero maximum can produce a rounded zero scale. At global scale one, exact division by six and E4M3 round-to-nearest-even give a zero-scale boundary of 3/512. The GPU uses an approximate reciprocal. Both the boundary and the next tested point 3/512 + 2⁻¹⁴ were measured.

**The float specialization uses a signed maximum.** With 15 zeros and −6, both half types returned scale 1 and final nibble `0xf`. The float PR entry returned scale 0 and final nibble `0x8` (negative zero). Changing only the denominator guard leaves that result unchanged. This behavior is specific to the tested specialization. The [B200 fused-kernel test](../fused/README.md) traced the upstream operator to half and BF16 only. The signed-maximum failure required an experimental float epilogue.

## Scope of verification

- The CLI regenerates both reduced counterexamples and checks the corresponding reduced patches. The TensorRT fixture guards the rounded scale. The upstream PR guards the maximum.
- The [quotation](capture.py) projects fixed TTIR and PTX slices into Lean strings. The narrow decoders check concrete operands, conversion order and branch destinations. The vLLM model treats the already rounded SiLU value and the computed group scale as inputs. The PTX model distinguishes the reciprocal paths. The arithmetic lemmas check format thresholds, a reconstruction overflow and selected captured words. The [SGLang tail probe](../sglang/README.md#why-100-and-250-differ) uses a separate Triton function.
- The checker accepts only `propext` and `Quot.sound`. A second runner checks the locked export independently. Controls bypass the pre-narrowing clamp, change the PTX predicate register, alter recorded outputs and tamper with the proof and its manifest.
- The proofs rely on the quotation, instruction interpretations, SMT frontends and solver, ownership of the captured data, and compiler and hardware behavior. They do not model general CUDA execution, the full reductions, arbitrary numerical intrinsics, or model quality.

## Reproduce

From the repository root at the exact Actions commit, use an extracted `quant-cert-<commit>` artifact. The checker build needs Git, rustup, a system linker and network access. The replay itself needs Python 3 and nanoda only.

```bash
tmp=$(mktemp -d)
bash verification/tools.sh checker "$tmp/tools"
PATH="$tmp/tools/bin:$PATH" python3 verification/quant/replay.py /path/to/extracted-artifact
```

To regenerate the export, follow the [pinned FP4 setup](../README.md#regenerate-from-a-clean-checkout) through the PATH and ELAN_TOOLCHAIN exports. Then run

```bash
python verification/quant/build.py "$tmp/quant"
python verification/quant/controls.py "$tmp/quant"
python verification/quant/replay.py "$tmp/quant"
```

To run the upstream code again, use an already provisioned RTX 5090 with `pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel`. Install `pip install -e ".[smt]" z3-solver==5.5.0.0 gmpy2==2.3.2` on the control machine. Supply a trusted SSH config alias with a verified host key or omit `--ssh` to run locally.

```bash
python verification/quant/live.py /tmp/new-quant-capture --ssh my-gpu
```

The output path must be fresh. This command checks the source hashes, obtains the witnesses, executes the kernels and compares the complete captured numerical data and IR hashes. It sends only the selected source files and witness data over SSH. Provisioning and billing stay with the operator. Release rented capacity after use. CI [recompiles all four TTIR modules and nine PTX entries](../../.github/workflows/quant.yml) without a GPU. It never leases hardware.

The compiler outputs originate from the linked Apache-2.0 vLLM and NVIDIA TensorRT-LLM sources. The harness and the experimental guard are local changes.
