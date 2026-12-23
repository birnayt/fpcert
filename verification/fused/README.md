# TensorRT-LLM fused RMSNorm and NVFP4 on B200

**The upstream operator rejects FP32 input.** Both supported input types preserve the −6 in this test. A modified build that sends normalized values to `FP4Converter<float>` loses the negative outlier. This is a latent arithmetic issue. We found no evidence of model corruption from that specialization in the inspected dispatch path.

## Which converter runs?

- The [main snapshot](https://github.com/NVIDIA/TensorRT-LLM/blob/0977ede9c7ee8bb202092994d63c72e1766883a4/tensorrt_llm/_torch/modules/rms_norm.py#L263-L287) gates the warp-specialized NVFP4 route on residual addition, contiguity, M ≥ 4096 and 2048 ≤ N ≤ 16384 with N divisible by 16. It excludes SM 12.x, including the 5090. The [v1.3.0 predicate](https://github.com/NVIDIA/TensorRT-LLM/blob/c66df86d8aab46949d25e072edce20a541f7aea6/tensorrt_llm/_torch/modules/rms_norm.py#L215-L237) lacks this last exclusion. Both allow the B200 test shape when the surrounding NVFP4 prerequisites hold.
- The [PyTorch wrapper](https://github.com/NVIDIA/TensorRT-LLM/blob/0977ede9c7ee8bb202092994d63c72e1766883a4/cpp/tensorrt_llm/thop/fusedAddRMSNormQuant.cpp#L175-L191) accepts half and BF16. The [traits](https://github.com/NVIDIA/TensorRT-LLM/blob/0977ede9c7ee8bb202092994d63c72e1766883a4/cpp/tensorrt_llm/kernels/fusedLayernormKernels/ws_layernorm_fp4_traits.cu#L36-L51) select the converter with the input type. FP32 accumulation and the optional high-precision output do not select a float converter.
- Instantiating the ordinary traits with FP32 directly also fails compilation. The 16-byte pack has four floats. A scale covers 16 values, requiring four threads. The [float converter](https://github.com/NVIDIA/TensorRT-LLM/blob/6aa770a98ef5c38793df7157b0442ef70f81fd15/cpp/tensorrt_llm/kernels/fusedLayernormKernels/fp4_converter.cuh#L190-L215) asserts two threads, then uses a signed maximum.
- A textual search for `FP4Converter` or `fp4_converter.cuh` in 2,409 C/C++ and CUDA files on the main snapshot, 2,335 on [PR #24462](https://github.com/NVIDIA/TensorRT-LLM/pull/24462) and 1,574 on v1.3.0 found the same four paths. Only the traits selected a converter. To repeat, pass `--repo /path/to/TensorRT-LLM` to `audit.py` with the three [commits](pins.json) available locally. This scan excludes external consumers, submodules and generated code.

## Measurement

One NVIDIA B200, 148 SMs, driver 580.126.09, PyTorch 2.7.1+cu128, NVCC 12.8.61. Two independent builds on that card gave identical [records](gpu.json). Each build ran four variants, both half types, two launches each. Every wrapper also rejected a separate FP32 call. Only one capture is stored.

The [harness](prepare.py) compiles the upstream PyTorch operator body and registration with minimal headers, a device-property query and the original shape and type checks. It builds the complete [warp-specialized kernel](https://github.com/NVIDIA/TensorRT-LLM/blob/0977ede9c7ee8bb202092994d63c72e1766883a4/cpp/tensorrt_llm/kernels/fusedLayernormKernels/ws_layernorm.cuh), including scheduling, residual addition, RMSNorm, gamma, FP4 conversion, both half-block stores and the swizzled scale layout. The launcher retains upstream selection and rejects all but the tested persistent 4 × 2048 tile with three stages, RMSNorm and auxiliary normalized output enabled. Logging and CUDA error reporting use local adapters. This is a focused PyTorch extension, outside the installed TensorRT-LLM wheel. The Python routing predicate runs separately on shape stubs. No model was loaded.

Each 4096 × 2048 input plus a residual of ones gives exactly one ±4 in each group of 16. The position rotates through all lanes. Mean square is one and adding 10⁻⁸ rounds to one in binary32. Gamma is 1.5, 0 or 2⁻¹², giving ±6, zero or 2⁻¹⁰. Global scale is one. For the negative sample at zero-based row 15, group 1, the last element is −6.

| Variant | Scale byte for −6 | Last nibble | Decoded value | Zero block byte | Tiny block byte |
| --- | --- | --- | --- | --- | --- |
| Main snapshot | 0x38 | 0xf | −6 | 0x77 | 0x77 |
| PR #24462 | 0x38 | 0xf | −6 | 0x00 | 0x77 |
| PR with float epilogue forced | 0x00 | 0x8 | −0 | 0x00 | 0x77 |
| Forced with absolute maximum | 0x38 | 0xf | −6 | 0x00 | 0x77 |

In the forced build only the normalized output type and converter change to float. Input and residual remain FP16 or BF16, keeping eight values per thread. The final control applies `fabsf` to each operand of the local maximum. The zero and tiny groups have scale zero in every variant. Their different packed representations dequantize to zero.

## Reproduce from the fpcert root

```bash
# Offline, standard Python only. Reconstruct the expected bytes and check their SHA-256 digests.
python3 verification/fused/check.py

# Fetch hash-pinned sources, test the predicates, regenerate translation units and reject mutations.
python3 verification/fused/audit.py

# Optional Linux x86-64 build without a GPU, using the CUDA components pinned in CI.
d=$(mktemp -d)
bash verification/quant/cuda.sh "$d/cuda"
PATH="$d/cuda/bin:$PATH" python3 verification/fused/audit.py --compile

# Fresh capture on an already provisioned B200 with a verified SSH host key.
python3 verification/fused/live.py "$d/fresh" --ssh my-b200
```

Use `pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel` on the GPU. Omit `--ssh` when running inside that environment. Choose a fresh output directory. SSH sends only generated sources and the runner. Provisioning and billing stay with the operator. [CI](../../.github/workflows/quant.yml) needs no GPU credentials. It compiles four CUDA objects, checks the expected FP32 compilation failure and validates complete output hashes for the residual sum, normalized tensor, payload and scales. Building the PyTorch binding and executing the GPU code are live-only steps.

These are empirical checks, separate from the [Lean results for selected instructions](../quant/README.md). The CPU reference verifies the recorded observations for this fixture. It does not authenticate the device, prove equivalence of the kernel, or establish which binaries third parties deploy.

The generated translation units incorporate NVIDIA TensorRT-LLM source under Apache-2.0. See the [source manifest](pins.json), [generated file hashes](generated.json) and [upstream license](https://github.com/NVIDIA/TensorRT-LLM/blob/0977ede9c7ee8bb202092994d63c72e1766883a4/LICENSE).
