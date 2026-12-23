# Replaying the reduced FP4 case

The [certification workflow](https://github.com/birnayt/fpcert/actions/workflows/certification.yml) runs on pull requests, pushes to main and manual dispatch. The first runner builds the evidence. A second runner builds the Rust checker and replays both exports. The GPU experiment is manual and separate.

## What each result means

| Evidence | Claim and boundary |
| --- | --- |
| `differential.json` | Z3 finds a violation in [orig.ptx](../examples/trtllm_fp4_converter/orig.ptx) and returns UNSAT for `NO_SILENT_SATURATION_CORRUPTION` in [patched.ptx](../examples/trtllm_fp4_converter/patched.ptx) with `ld_2` in [1, 100]. The patch guards the rounded scale. |
| `model.ndjson` | Three theorems about the extracted arithmetic model cover the zero-scale guard, zero-block dequantization and a conditional quantization error bound. |
| `payload.ndjson` | [Two additional theorems](Payload.lean) show that for a 16-element all-zero rational block, finite E4M3FN local scale and arbitrary rational global scale, `NVFP4Block.quantize` gives every lane nibble `0x0` and any pair packed as `0x00`. This checks a stronger observable than dequantization alone. |
| [CUDA results](rtx5090.txt) | Four input tuples exercise selected operations on a single RTX 5090. The routing example has no Lean certificate here. |

The checker validates Lean declarations. Trust in the IR parser, slicing, guard extraction, mapping to the model and the SMT result remains necessary. The extra payload proof is about the library quantizer. The connection from emitted machine instructions to this model has no formal refinement proof. These checks leave full-kernel equivalence, performance and model quality open.

## Check a downloaded artifact

Use a trusted checkout at the exact commit from the Actions run. Download the matching `fp4-cert-<commit>` artifact and extract it to an empty directory. Actions retains these artifacts for 30 days. Run the following in the repository root with Git, Python 3, Rust via rustup and a working system linker. Building the checker requires a network connection. Replay itself needs only Python's standard library and `nanoda_bin`.

```bash
tmp=$(mktemp -d)
bash verification/tools.sh checker "$tmp/tools"
export PATH="$tmp/tools/bin:$PATH"
python3 verification/replay.py /path/to/extracted-artifact
```

Expected output for the pinned exports

```text
model Checked 2230 declarations with no errors
payload Checked 1957 declarations with no errors
```

The two environments share dependencies. The counts include library declarations. The replay script checks the bundle manifest and compares the two PTX inputs, both theorem sources and both exports with [hashes in the checkout](expected.sha256). It sets its own axiom policy allowing only `propext` and `Quot.sound`. A digest inside the bundle alone cannot authenticate its origin. Inspect the reference commit and any changes to the pins. Reports contain run-specific timing and platform data. Rebuild to check the SMT result.

## Regenerate from a clean checkout

Use Python 3.12 and elan in addition to the checker prerequisites. On Linux, install GMP, MPFR and MPC development headers if gmpy2 needs a source build.

```bash
tmp=$(mktemp -d)
python3.12 -m venv "$tmp/env"
. "$tmp/env/bin/activate"
python -m pip install -e ".[smt]" z3-solver==5.5.0.0 gmpy2==2.3.2 pytest==9.2.0
bash verification/tools.sh all "$tmp/tools"
export PATH="$tmp/tools/bin:$PATH" ELAN_TOOLCHAIN="$(cat lean/lean-toolchain)"
python verification/build.py . "$tmp/evidence"
python verification/replay.py "$tmp/evidence"
```

The build checks source and NumIR identity, audits theorem dependencies, and requires the checker to reject both exports when the allowed axiom list is emptied. The [CI job](../.github/workflows/certification.yml) also requires five tests with no skips, including rejection of unsafe IR and a proof containing `sorry`.

## Repeat the hardware probe

The recorded run used `nvidia/cuda:12.8.1-devel-ubuntu22.04` on an RTX 5090. From the repository root on an sm_120a-capable GPU, run

```bash
nvcc -O3 -arch=sm_120a -Xptxas=-v verification/blackwell.cu -o /tmp/fpcert-blackwell
/tmp/fpcert-blackwell
```

[The probe](blackwell.cu) supplies a block maximum and a lane directly, fixes the global scale at 1 and packs the same lane twice. For an all-zero block the unguarded path produced `0x77` and both guards produced `0x00`. Both payloads dequantize to zero at zero scale. At maximum `2^-10` with a zero lane the scale rounded to zero. The `vecMax != 0` guard produced `0x77` while `SFValue != 0` produced `0x00`. This distinction matters when comparing the fixture to [TensorRT-LLM #24462](https://github.com/NVIDIA/TensorRT-LLM/pull/24462).

The second calculation models eight identical selected router logits. At `-17` and `-22` the original yielded NaN and the compensated expression returned `0.125`. At `-250` it returned zero, which is finite but does not restore a normalized distribution. The normal case `+1` returned `0.125` in both paths. This standalone probe runs neither upstream project nor the PTX fixtures as complete kernels.
