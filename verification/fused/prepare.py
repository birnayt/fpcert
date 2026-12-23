"""Build a narrow translation unit from immutable upstream blobs, without TRT dependencies."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess as sp
import sys
import time
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
PINS = json.loads((HERE / "pins.json").read_text())
MODES = ("main", "pr", "forced", "absolute")
NVCC = ["nvcc", "-std=c++17", "-arch=sm_100a", "--expt-relaxed-constexpr",
        "--extra-device-vectorization", "-O3", "-Xcompiler=-fPIC", "-Xcompiler=-Wno-psabi"]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sources(cache):
    cache.mkdir(exist_ok=True, parents=True)

    def fetch(name):
        rev, path, digest = PINS[name]
        dest = cache / name
        if not dest.exists():
            for i in range(3):
                try:
                    with urlopen(f"https://raw.githubusercontent.com/NVIDIA/TensorRT-LLM/{rev}/{path}",
                                 timeout=45) as stream:
                        data = stream.read()
                    require(sha256(data).hexdigest() == digest, name)
                    dest.write_bytes(data)
                    break
                except OSError:
                    if i == 2:
                        raise
                    time.sleep(i + 1)
        data = dest.read_bytes()
        require(sha256(data).hexdigest() == digest, name)
        return name, data.decode()

    with ThreadPoolExecutor(5) as pool:
        return dict(pool.map(fetch, PINS))


def part(s, start, end):
    i = s.index(start)
    return s[i:s.index(end, i + len(start))] + "\n"


def once(s, before, after):
    require(s.count(before) == 1, before)
    return s.replace(before, after)


def headers(src):
    base = """#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cassert>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <algorithm>
#include <stdexcept>
#define ENABLE_BF16
#define TRTLLM_NAMESPACE_BEGIN namespace tensorrt_llm {
#define TRTLLM_NAMESPACE_END }
"""
    for name in ("layernorm_param.h", "ws_layernorm.h"):
        base += src[name][src[name].index("TRTLLM_NAMESPACE_BEGIN"):] + "\n"
    return base + part(src["quantization.h"], "TRTLLM_NAMESPACE_BEGIN", "namespace kernels") + "}\n"


def binding(src):
    # The checks, allocation, dtype switch, invocation and PyTorch registration stay together.
    th = src["thUtils.h"]
    return headers(src) + """
#include <torch/types.h>
#include <torch/library.h>
#include <ATen/cuda/Exceptions.h>
namespace tensorrt_llm {
namespace common {
int getMultiProcessorCount() {
    int dev, sms;
    AT_CUDA_CHECK(cudaGetDevice(&dev));
    AT_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    return sms;
}
}
namespace torch_ext {
constexpr auto SF_DTYPE = torch::ScalarType::Byte;
}
}
""" + part(th, "#define CHECK_TYPE(", "#define CHECK_CPU_INPUT(") + \
        src["fusedAddRMSNormQuant.cpp"].split('#include "tensorrt_llm/thop/thUtils.h"')[1]


def devices(src):
    fp = src["cudaFp8Utils.h"]
    code = headers(src) + """
#include <cuda.h>
#include <cuda_fp8.h>
#include <cstdio>
#define FINAL_MASK 0xffffffff
#define TLLM_LOG_DEBUG(...) ((void)0)
#define CUDA_CALL(expr) do { auto err = (expr); if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err)); } while(0)
namespace tensorrt_llm::common {
"""
    code += part(fp, "// Packed Data Type", "#ifdef ENABLE_FP8")
    code += part(fp, "template <typename T, int PACK_SIZE>", "#ifdef ENABLE_FP8")
    code += part(src["cudaUtils.h"], 'extern "C"\n{\n    __device__ uint32_t __nvvm_get_smem_pointer',
                 "template <typename T>\nstruct TmaDescType")
    code += part(src["cudaBufferUtils.cuh"], "template <int DEPTH>\nstruct CircularBufferBarriers",
                 "// Multi Producer")
    code += part(src["cudaTypeUtils.cuh"], "template <typename T>\ninline __device__ T add(T a, T b)", "template <>")
    code += part(src["reduceKernelUtils.cuh"], "template <typename T, int SZ>\n__inline__ __device__ typename PackType",
                 "template <typename T, int NUM>")
    code += "}\n"
    for name in ("archCondition.h", "ws_layernorm.cuh", "low_latency_layernorm.cuh"):
        code += "using namespace tensorrt_llm::common;\n"
        code += src[name][src[name].index("TRTLLM_NAMESPACE_BEGIN"):] + "\n"
    code += "namespace tensorrt_llm::kernels {\n"
    q = src["quantization.cuh"]
    for prefix in ("inline __device__ uint32_t fp32_vec_to_e2m1(float2 (&array)[4])",
                   "inline __device__ float reciprocal_approximate_ftz(float a)",
                   "inline __host__ __device__ int64_t get_sf_out_offset_128x4(",
                   "template <class SFType, int CVT_NUM_THREADS_PER_SF, int SF_REPLICATION = 1>"):
        code += part(q, prefix, "\n}") + "}\n"
    return code + "}\n"


def kernel(src, mode):
    require(mode in (*MODES, "natural"), mode)
    conv = src[("pr_" if mode != "main" else "") + "fp4_converter.cuh"]
    traits = src["ws_layernorm_fp4_traits.cu"]
    if mode in ("forced", "absolute"):
        # Keep production input size and pack width. Only change the epilogue type.
        traits = once(traits, "FP4Converter<_InputType>", "FP4Converter<float>")
        traits = once(traits, "using OutputType = _InputType;", "using OutputType = float;")
    if mode == "absolute":
        conv = once(conv, "float localMax = packed_input.array[0];",
                    "float localMax = fabsf(packed_input.array[0]);")
        conv = once(conv, "max(localMax, packed_input.array[i])",
                    "max(localMax, fabsf(packed_input.array[i]))")
    if mode == "natural":
        traits = traits[:traits.index("template <>\nvoid invokeWSLayerNorm")] + """
template void invokeWSLayerNormImpl<float>(
    WarpSpecializedParam<GeneralFP4AddBiasResidualPreLayerNormParam<float>>,bool,int,bool);
} }
"""
    # Keep upstream tile selection. Refuse every launch except the measured shape.
    traits = once(traits, "using Traits = decltype(traits);", """using Traits = decltype(traits);
        if constexpr (Traits::N_BLOCK == 2048 && Traits::M_BLOCK == 4 && Traits::RMS_NORM
            && Traits::STAGES == 3 && Traits::PERSISTENT_MODE && !Traits::LOW_LATENCY_MODE
            && Traits::HIGH_PRECISION_NORMED_OUTPUT) {
        if (param.m != 4096 || param.n != 2048) throw std::runtime_error("wrong shape");""")
    traits = once(traits, "N_THREADS>, param));", """N_THREADS>, param));
        } else { throw std::runtime_error("unmeasured tile"); }""")
    return (devices(src) + conv[conv.index("using namespace tensorrt_llm::common;"):] + "\n"
            + traits[traits.index("using namespace tensorrt_llm::kernels;"):])


def generate(src, folder):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "binding.cpp").write_text(binding(src))
    for mode in (*MODES, "natural"):
        (folder / f"{mode}.cu").write_text(kernel(src, mode))


def negative(folder):
    run = sp.run([*NVCC, "-c", "natural.cu", "-o", "natural.o"], cwd=folder,
                 capture_output=True, text=True, timeout=150)
    require(run.returncode and "static assertion failed" in run.stderr
            and "NUM_THREADS_PER_SF" in run.stderr, "unexpected FP32 compile result\n" + run.stderr[:900])
    print("Rejected natural FP32 instantiation at the scale-factor width assertion.")


if __name__ == "__main__":
    generate(sources(Path(sys.argv[1])), Path(sys.argv[2]))
