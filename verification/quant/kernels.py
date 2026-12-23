"""Build the pinned vLLM JIT function and TensorRT-LLM converter specializations."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess as sp
import tempfile
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
PINS = json.loads((HERE / "pins.json").read_text())
REVS = ("base", "head")
TYPES = ("fp16", "bf16", "fp32")
VARIANTS = (*REVS, "sf")
IR = [f"vllm_{rev}_{dtype}.ttir" for rev in REVS for dtype in TYPES[:2]] + ["converter.ptx"]


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sources(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in PINS.items():
        p = folder / name
        if not p.exists():
            with urlopen(url, timeout=60) as f:
                p.write_bytes(f.read())
        require(sha(p) == digest, f"Source mismatch: {name}")


def jit_fn(folder, rev):
    import triton
    require(triton.__version__ == "3.3.1", "Use Triton 3.3.1")
    src = (folder / f"vllm_{rev}.py").read_text()
    start = src.index("@triton.jit\ndef _silu_mul_quant_sorted_kernel(")
    end = src.index("\n\nclass TritonExperts", start)
    path = folder / f"sorted_{rev}.py"
    path.write_text("import triton\nimport triton.language as tl\nimport triton.language.extra.cuda.libdevice\n\n"
                    + src[start:end])
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._silu_mul_quant_sorted_kernel


def normalize(text):
    loc = r' loc\((?:#loc\d*|"[^"]*":\d+:\d+|callsite\(#[^()]*\))\)'
    lines = [re.sub(loc, "", line).rstrip() for line in text.splitlines()
             if not line.startswith("#loc") and line.strip()]
    require(any("%arg3" in line and "tt.func" in line for line in lines)
            and not any(" loc(" in line for line in lines), "Unrecognized TTIR locations")
    return ("\n".join(lines) + "\n").encode()


def function(src, prefix):
    start = src.index(prefix)
    return src[start:src.index("\n}", start)+2]


def cuda_source(folder):
    # The converter definitions and four numerical/addressing helpers are copied verbatim.
    helpers = (folder / "helpers_base.cuh").read_text()
    require(helpers == (folder / "helpers_head.cuh").read_text(), "Helper sources diverged")
    code = """#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <type_traits>
#include <optional>
#include <cstdint>
enum class QuantizationSFLayout { SWIZZLED, LINEAR };
struct Params { const float* sf_scale; int n; uint32_t* sf_out; uint32_t* normed_output; };
template <typename T> struct Vec { T array[8]; };
"""
    for start in ("inline __device__ uint32_t fp32_vec_to_e2m1(float2 (&array)[4])",
                  "inline __device__ float reciprocal_approximate_ftz(float a)",
                  "inline __host__ __device__ int64_t get_sf_out_offset_128x4(",
                  "template <class SFType, int CVT_NUM_THREADS_PER_SF, int SF_REPLICATION = 1>"):
        code += function(helpers, start) + "\n"
    for variant in VARIANTS:
        rev = "base" if variant == "base" else "head"
        src = (folder / f"trt_{rev}.cuh").read_text()
        body = src[src.index("template <typename T, bool UE8M0_SF = false"):src.index("} // namespace kernels")]
        if variant == "sf":
            # Experimental comparison only. The actual head guards vecMax.
            require(body.count("vecMax != 0.0f ?") == 2, "Unrecognized PR")
            body = body.replace("vecMax != 0.0f ?", "SFValue != 0.0f ?")
        code += f"namespace {variant} {{\n" + body + "\n}\n"
        for name, typ in zip(TYPES, ("half", "__nv_bfloat16", "float")):
            code += f"""
extern "C" __global__ void {variant}_{name}(const float* x, uint32_t* payload, uint32_t* scales,
                                         const float* global_scale) {{
    Params params{{global_scale, 256, scales, payload}};
    {variant}::FP4Converter<{typ}, false> converter(params);
    Vec<{typ}> v;
    int lane = threadIdx.x;
    int pass = blockIdx.x;
    for (int i = 0; i < 8; ++i) v.array[i] = ({typ})x[(lane ^ pass) * 8 + i];
    // Both lanes participate in the shuffle. Only the even lane gets a valid
    // scale pointer. Swap inputs in pass 1 to observe the other eight nibbles.
    converter.post_process<8>(pass, lane * 8, v, (lane & 1) == 0);
}}
"""
    return code


def build_ptx(folder):
    src = folder / "converter.cu"
    src.write_text(cuda_source(folder))
    sp.run(["nvcc", "-O3", "-std=c++17", "--expt-relaxed-constexpr", "-arch=sm_120a",
            "-ptx", src.name, "-o", "converter.ptx"], cwd=folder, check=True, timeout=120)
    raw = (folder / "converter.ptx").read_text()
    require(raw.count(".visible .entry ") == 9, "Missing converter kernels")
    return raw.encode()


def offline(folder):
    import triton
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget

    sources(folder)
    for rev in REVS:
        fn = jit_fn(folder, rev)
        for dtype in TYPES[:2]:
            sig = dict(zip(fn.arg_names, ["*" + dtype, "*fp8e4nv", "*fp32", "*i32",
                                          "constexpr", "constexpr", "constexpr"], strict=True))
            attrs = {(i,): [["tt.divisibility", 16]] for i in range(4)}
            const = dict(intermediate=128, BLOCK_M=16, GROUP_K=128)
            kernel = triton.compile(ASTSource(fn, sig, constexprs=const, attrs=attrs),
                                    target=GPUTarget("cuda", 120, 32))
            filename = f"vllm_{rev}_{dtype}.ttir"
            require(normalize(kernel.asm["ttir"]) == (HERE / filename).read_bytes(), filename)
            print(filename, "matches")
    require(build_ptx(folder) == (HERE / "converter.ptx").read_bytes(), "PTX mismatch")
    print("All nine converter entries match")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        offline(Path(td))
