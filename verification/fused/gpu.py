"""Compile the PyTorch wrapper and run the complete WS kernel on a B200."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess as sp
import sys
import torch
from torch.utils.cpp_extension import include_paths, library_paths
from prepare import MODES, NVCC, negative, require

M, N = 4096, 2048


def digest(x):
    return sha256(x.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def compile_all():
    inc = ["-I" + p for p in include_paths("cuda")]
    libs = ["-L" + p for p in library_paths("cuda")]
    abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)

    def build(mode):
        if mode == "binding":
            cmd = ["g++", "-std=c++17", "-fPIC", "-O0", f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
                   *inc, "-c", "binding.cpp", "-o", "binding.o"]
        elif mode == "natural":
            return negative(Path.cwd())
        else:
            cmd = [*NVCC, "-c", mode + ".cu", "-o", mode + ".o"]
        sp.run(cmd, check=True, timeout=160)

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(build, ["binding", "natural", *MODES]))
    for mode in MODES:
        sp.run(["g++", "-shared", "binding.o", mode + ".o", *libs, "-lcudart", "-ltorch",
                "-ltorch_cpu", "-ltorch_cuda", "-lc10", "-lc10_cuda", "-o", mode + ".so"], check=True)


def inputs(dtype):
    # Every 16-vector has one +/-4 after the add. RMS = 1. Positions cover both threads.
    # Rotate the four cases by row and position by block to exercise the scale layout.
    row = torch.arange(M, device="cuda")[:, None]
    col = torch.arange(N // 16, device="cuda")[None, :]
    pos = (col // 4 + row) % 16
    data = torch.zeros((M, N // 16, 16), dtype=dtype, device="cuda")
    value = torch.where((col + row) % 4 == 0, -4., 4.).to(dtype)
    data.scatter_(2, pos.unsqueeze(2), value.unsqueeze(2))
    data = data.view(M, N)
    gamma = torch.full((N // 16, 16), 1.5, dtype=dtype, device="cuda")
    gamma[2::4] = 0.
    gamma[3::4] = 2.**-12
    # Ensure zero and tiny groups always have a positive nonzero input.
    data.view(M, N // 16, 16)[:, 2::4].abs_()
    data.view(M, N // 16, 16)[:, 3::4].abs_()
    residual = torch.ones_like(data)
    return data - residual, residual, gamma.flatten(), torch.ones(1, device="cuda")


def run(mode):
    torch.ops.load_library(str(Path(mode + ".so").resolve()))
    op = torch.ops.trtllm.fused_add_rms_norm_quant
    results = {}
    try:
        op(*inputs(torch.float32), True, 1.e-8, True)
    except NotImplementedError as e:
        require("only supports input tensor with dtypes fp16/bf16" in str(e), str(e))
        results["fp32"] = "rejected by dtype switch"
    else:
        raise RuntimeError("Unexpected FP32 acceptance")
    for name, dtype in (("fp16", torch.half), ("bf16", torch.bfloat16)):
        args = inputs(dtype)
        for rep in range(2):
            q, pre, s, hp = op(*args, True, 1.e-8, True)
            torch.cuda.synchronize()
            require(torch.equal(pre, args[0] + args[1]), "residual")
            require(torch.equal(hp, pre * args[2]), "normalization")
            # Invert [M/128, K/4, outerRow, innerRow, innerCol].
            sf = s.view(M//128, N//64, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(M, N//16)
            raw = q.view(torch.uint8).reshape(M, N//16, 8)
            row, col = 15, 1  # -6 at index 15
            obs = {"payload": digest(raw), "scales": digest(s), "sum": digest(pre), "hp": digest(hp),
                   "samples": {key: [sf[r,c].item(), bytes(raw[r,c].tolist()).hex()]
                               for key, r, c in [("negative", row, col), ("positive", 0, 1),
                                                 ("zero", 0, 2), ("tiny", 0, 3)]}}
            if rep:
                require(results[name] == obs, "different launches")
            results[name] = obs
    print(json.dumps(results))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run(sys.argv[1])
    else:
        require(torch.cuda.get_device_capability() == (10, 0), "SM100 required")
        report = {"gpu": torch.cuda.get_device_name(), "sms": torch.cuda.get_device_properties(0).multi_processor_count,
                  "driver": sp.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader",
                                             "-i", "0"], text=True).strip(),
                  "torch": str(torch.__version__), "nvcc": sp.check_output(["nvcc", "--version"],
                  text=True).splitlines()[-1], "shape": [M, N], "launches_per_case": 2}
        print(report, flush=True)
        compile_all()
        for mode in MODES:
            data = sp.check_output([sys.executable, __file__, mode], text=True, timeout=100)
            report[mode] = json.loads(data)
            print(mode, report[mode]["fp16"]["samples"], flush=True)
        Path("gpu.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
