"""Independent CPU reconstruction of every output byte. No GPU or PyTorch."""
from functools import lru_cache
import hashlib
import json
import struct
from prepare import HERE, MODES, require


def digest(b):
    return hashlib.sha256(b).hexdigest()


def vector(dtype, pos, number):
    word = struct.pack("<e", number) if dtype == "fp16" else struct.pack("<f", number)[2:]
    return bytes(2*pos) + word + bytes(30-2*pos)


@lru_cache(None)
def expected(mode, dtype):
    # Rows repeat after 16. The scale layout repeats after 128.
    data, norm, packed, sf = bytearray(), bytearray(), bytearray(), bytearray(128*128)
    samples = {}
    for r in range(128):
        for k in range(128):
            lane = (r + k//4) % 16
            negative = k % 4 < 2 and (r + k) % 4 == 0
            x = -4 if negative else 4
            y = (-6 if negative else 6) if k % 4 < 2 else (0 if k % 4 == 2 else 2**-10)
            data.extend(vector(dtype, lane, x))
            norm.extend(vector(dtype, lane, y))
            # E4M3 0x38 = 1. E2M1 0xf = -6, 0x8 = -0.
            if y == 0 or y == 2**-10:
                code = 0 if y == 0 and mode != "main" else 0x7777777777777777
                scale = 0
            else:
                lost = negative and mode == "forced"
                scale = 0 if lost else 0x38
                code = (8 if lost else 15 if negative else 7) << (lane * 4)
            word = code.to_bytes(8, "little")
            packed.extend(word)
            sf[(k//4)*512 + (r%32)*16 + (r//32)*4 + k%4] = scale
            sample = {(15, 1): "negative", (0, 1): "positive", (0, 2): "zero", (0, 3): "tiny"}.get((r, k))
            if sample:
                samples[sample] = [scale, word.hex()]
    return {"sum": digest(data*32), "hp": digest(norm*32), "payload": digest(packed*32),
            "scales": digest(sf*32), "samples": samples}


def verify(report):
    require(report["shape"] == [4096, 2048] and report["launches_per_case"] == 2, "launches")
    require("B200" in report["gpu"] and report["torch"] == "2.7.1+cu128"
            and report["nvcc"] == "Build cuda_12.8.r12.8/compiler.35404655_0", "software or hardware mismatch")
    for mode in MODES:
        obs = report[mode]
        require(obs["fp32"] == "rejected by dtype switch", "FP32 should be rejected")
        for dtype in ("fp16", "bf16"):
            spec = expected(mode, dtype)
            for key, value in spec.items():
                require(obs[dtype][key] == value, f"{mode} {dtype} {key} mismatch")
    print("Both dtypes and four builds match the CPU reference. FP32 was rejected.")


if __name__ == "__main__":
    verify(json.loads((HERE / "gpu.json").read_text()))
