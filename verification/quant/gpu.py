"""Execute the upstream specializations on Blackwell. No network needed with a source cache."""
import ctypes as C
import json
from pathlib import Path
import struct
import subprocess as sp
import sys
import torch
import triton
import triton.language as tl
from kernels import REVS, TYPES, VARIANTS, IR, build_ptx, jit_fn, normalize, require, sha, sources


def vllm(folder, out, diff):
    bits = diff["fixed_properties"][0]["orig_witness_hex"]
    pair = [struct.unpack(">e", bytes.fromhex(bits[k][2:]))[0] for k in ("load_8", "load_9")]
    require(pair == [427.5, 252.0], "Unexpected FP16 witness")
    result = {}
    for dtype, typ in zip(TYPES, (torch.float16, torch.bfloat16)):
        gate, up = pair if dtype == "fp16" else (2e19, 2e19)
        x = torch.ones((16, 256), device="cuda", dtype=typ)
        x[:, :128] = 4
        for i, (g, u) in enumerate([(gate, up), (gate, -up), (4, float("nan")), (4, 1),
                                     (0, 0), (12, -9), (300, 300), (4, float("inf"))]):
            x[i, 0] = g
            x[i, 128] = u
        x[8:, :128] = torch.arange(8, device="cuda", dtype=typ)[:, None]
        count = torch.tensor([16], device="cuda", dtype=torch.int32)
        for rev in REVS:
            fn = jit_fn(folder, rev)
            rows = []
            key = f"vllm_{rev}_{dtype}"
            for _ in range(2):
                y = torch.empty((16, 128), device="cuda", dtype=torch.float8_e4m3fn)
                scale = torch.empty(16, device="cuda", dtype=torch.float32)
                kernel = fn[(1, 1)](x, y, scale, count, 128, BLOCK_M=16, GROUP_K=128)
                dq = y.float() * scale[:, None]
                rows.append(dict(payload=[bytes(r).hex() for r in y.view(torch.uint8).cpu().tolist()],
                                 scale=[f"{n & 0xffffffff:08x}" for n in scale.view(torch.int32).cpu().tolist()],
                                 nan_neighbors=torch.isnan(dq[:, 1:]).sum(1).cpu().tolist(),
                                 dq_first=[f"{n & 0xffffffff:08x}" for n in
                                           dq[:, 0].contiguous().view(torch.int32).cpu().tolist()]))
            require(rows[0] == rows[1], f"{key} repeat failed")
            (out / (key + ".ttir")).write_bytes(normalize(kernel.asm["ttir"]))
            result[key] = rows[0]
    return result


def converter(folder, out, diff):
    w = diff["fixed_properties"][0]["orig_witness_hex"]
    require(w == {"ld_1": "0x00000000", "ld_2": "0x3f800000"}, "Unexpected PTX witness")
    ptx = build_ptx(folder)
    (out / "converter.ptx").write_bytes(ptx)
    lib = C.CDLL("libcuda.so.1")
    ptr = C.c_void_p

    def driver(func, *args):
        rc = getattr(lib, func)(*args)
        require(rc == 0, f"{func} returned {rc}")

    module = ptr()
    driver("cuModuleLoadData", C.byref(module), C.c_char_p(ptx))
    x = torch.zeros((16, 16), device="cuda", dtype=torch.float32)
    x[0].fill_(struct.unpack(">f", bytes.fromhex(w["ld_1"][2:]))[0])
    x[1:, 15] = torch.tensor([2**-10, 6, -6, 3/512, 3/512 + 2**-14, 1/128, 12,
                              1, -1, 0, 6, 4, 2, 0.5, 3], device="cuda")
    x[8, 0] = -6
    x[9, :15] = -6
    x[10].fill_(-6)
    x[11].fill_(6)
    sf = torch.tensor([struct.unpack(">f", bytes.fromhex(w["ld_2"][2:]))[0]], device="cuda")
    result = {}
    for variant in VARIANTS:
        for dtype in TYPES:
            key = f"{variant}_{dtype}"
            fn = ptr()
            driver("cuModuleGetFunction", C.byref(fn), module, key.encode())
            records = []
            for _ in range(2):
                y = torch.full((2, 32), -1, device="cuda", dtype=torch.int32)
                scales = torch.full((2048,), 255, device="cuda", dtype=torch.uint8)
                args = [ptr(t.data_ptr()) for t in (x, y, scales, sf)]
                argv = (ptr * 4)(*[C.addressof(a) for a in args])
                torch.cuda.synchronize()
                driver("cuLaunchKernel", fn, 2, 1, 1, 32, 1, 1, 0, ptr(), argv, ptr())
                torch.cuda.synchronize()
                packed = y.cpu().tolist()
                s = scales.cpu().tolist()
                offsets = [512 * (k // 4) + k % 4 for k in range(16)]
                require(all(s[i] == s[16+i] and s[i] != 255 for i in offsets), "Scale writes")
                records.append(dict(scale=[s[i] for i in offsets], payload=[
                    struct.pack("<II", *(r[2*k] & 0xffffffff for r in packed)).hex() for k in range(16)]))
            require(records[0] == records[1], f"{key} repeat failed")
            result[key] = records[0]
    driver("cuModuleUnload", module)
    return result


@triton.jit
def _tail(x, z, half):
    i = tl.arange(0, 4)
    a = tl.load(x + i)
    tl.store(z + i, tl.exp(-tl.abs(a)))
    tl.store(half + i, tl.exp(0.5 * a))


def tail():
    x = torch.tensor([-17., -22., -100., -250.], device="cuda")
    z, h = torch.empty_like(x), torch.empty_like(x)
    _tail[(1,)](x, z, h, num_warps=1)
    return [[f"{n & 0xffffffff:08x}" for n in t.view(torch.int32).cpu().tolist()] for t in (z, h)]


if __name__ == "__main__":
    folder, out, witness = map(Path, sys.argv[1:])
    sources(folder)
    out.mkdir()
    d = json.loads(witness.read_text())
    require(torch.cuda.get_device_capability() == (12, 0), "Expected sm_120")
    report = dict(gpu=torch.cuda.get_device_name(), driver=sp.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i", "0"], text=True).strip(),
        torch=str(torch.__version__), triton=triton.__version__, nvcc=sp.check_output(
            ["nvcc", "--version"], text=True).splitlines()[-1], launches=2)
    report["vllm"] = vllm(folder, out, d["vllm"])
    report["trt"] = converter(folder, out, d["trt"])
    report["tail"] = tail()
    report["hashes"] = {name: sha(out / name) for name in IR}
    (out / "gpu.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["gpu"], report["driver"], report["tail"])
