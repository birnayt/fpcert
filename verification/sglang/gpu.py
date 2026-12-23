"""Run the pinned upstream Triton wrapper twice per revision. No SGLang installation needed."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import tempfile
from urllib.request import urlopen

PINS = {
    "base": ("71351b31834c18d7b1cfbade97fe9d976b823b24",
             "ad764744fb1b569717dc6f6d2952326dc41a8fc05637c9d2232627e5907fb17d"),
    "patch": ("700c2a0c812faa36e83f3b1a6b0fda780e08d63a",
              "6229f63d04053032e609ea357494bb3048483854ce01f5bf1a9089d563d78d3a"),
}
SOURCE = "python/sglang/kernels/ops/moe/triton_hash_topk.py"
EPS = 1e-20


def require(ok, message):
    if not ok:
        raise ValueError(message)


def inputs(diff):
    prop, = diff["fixed_properties"]
    bits = prop["orig_witness_hex"]["load_6"]
    require(prop["property"] == "NO_UNEXPECTED_NAN" and bits == "0xc1880000"
            and prop["patched_status"] == "UNSAT" and diff["orig_results"][0]["status"] == "SAT"
            and diff["verdict"] == "PATCH_VERIFIED_FIX", "Unexpected scalar witness")
    witness, = struct.unpack(">f", bytes.fromhex(bits[2:]))
    return [[x]*8 for x in (witness, -22, -100, -250, 1, -16, 0, 100)] + [
        [-250, -100, -22, -17, -16, 0, 1, 100], [-22, -17, -18, -20, -23, -25, -30, -40]]


def score(x):
    return math.exp(0.5*x) if x < -40 else math.sqrt(max(x, 0) + math.log1p(math.exp(-abs(x))))


def floats(row):
    return [struct.unpack(">f", bytes.fromhex(word))[0] for word in row]


def check(data, diff):
    rows = inputs(diff)
    require(data["logits"] == rows and data["pins"] == {k: list(v) for k, v in PINS.items()},
            "Inputs or upstream revisions changed")
    for key in PINS:
        run = data[key]
        require(run["ids"] == [list(range(8))]*len(rows) and run["launches"] == 2, "Bad ids or count")
        require(len(run["bits"]) == len(rows) and all(len(r) == 8 for r in run["bits"]), "Bad shape")
    summary = []
    for i, row in enumerate(rows):
        base, patch = (floats(data[k]["bits"][i]) for k in PINS)
        original_nan = i in (0, 1, 2, 3, 9)
        require(all(math.isnan(w) if original_nan else math.isfinite(w) for w in base), f"base row {i}")
        values = list(map(score, row))
        total = math.fsum(values)
        target = [v/(total + EPS) for v in values]
        require(all(math.isfinite(w) and w >= 0 and math.isclose(w, ref, rel_tol=5e-6, abs_tol=1e-30)
                    for w, ref in zip(patch, target)), f"weight mismatch at {i}")
        if i in (0, 1, 4):
            require(patch == [0.125]*8, "Unexpected uniform weight")
        if i == 3:
            require(patch == [0.0]*8, "Expected underflow")
        mass = math.fsum(patch)
        require(math.isclose(mass, total/(total + EPS), rel_tol=5e-6, abs_tol=1e-30), f"mass {i}")
        summary.append({"row": i, "base_nan": original_nan, "mass": mass,
                        "unit_within_1e-5": abs(mass-1) <= 1e-5})
    return summary


def get_module(name, tmp, sources, *, kernel_only=False):
    pin, sha = PINS[name]
    if sources:
        code = (sources / (pin + ".py")).read_bytes()
    else:
        with urlopen(f"https://raw.githubusercontent.com/sgl-project/sglang/{pin}/{SOURCE}", timeout=30) as f:
            code = f.read()
    require(hashlib.sha256(code).hexdigest() == sha, "Upstream digest mismatch")
    if kernel_only:
        # Keep the JIT source and line numbers. Annotations in the unused wrapper are deferred.
        code = code.replace(b"import torch\n", b"\n", 1)
    path = tmp / (name + ".py")
    path.write_bytes(code)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def normalize(raw):
    # MLIR prints inline file locations and nested block-argument callsites too.
    loc = r' loc\((?:#loc\d*|"[^"]*":\d+:\d+|callsite\(#[^()]*\))\)'
    lines = [re.sub(loc, "", line).rstrip() for line in raw.splitlines()
             if not line.startswith("#loc") and line.strip()]
    require(any("%arg5" in line and "tt.func" in line for line in lines)
            and any("%arg7" in line and "^bb0" in line for line in lines)
            and not any(" loc(" in line for line in lines), "Incomplete TTIR arguments or locations")
    return ("\n".join(lines) + "\n").encode()


def launch(mod, rows, out, name):
    import torch

    # Observe the CompiledKernel returned by Triton without changing the wrapper or kernel body.
    kernel = mod._hash_topk_triton_kernel
    original_run = kernel.run
    compiled = []

    def observe(*args, **kwargs):
        result = original_run(*args, **kwargs)
        compiled.append(result)
        return result

    kernel.run = observe
    x = torch.tensor(rows, device="cuda", dtype=torch.float32)
    tokens = torch.arange(len(rows), device="cuda", dtype=torch.int64)
    experts = torch.arange(8, device="cuda", dtype=torch.int32).repeat(len(rows), 1)
    runs = []
    for _ in range(2):
        weights, ids = mod.hash_topk_triton(x, tokens, experts, 0, 1.0, "sqrtsoftplus")
        runs.append((weights.view(torch.int32).cpu().tolist(), ids.cpu().tolist()))
    require(len(compiled) == 2 and runs[0] == runs[1], "Different launches")
    raw, ids = runs[0]
    bits = [[f"{word & 0xffffffff:08x}" for word in row] for row in raw]
    asm = compiled[0].asm
    # Strip source locations, which contain absolute temporary paths.
    ttir = normalize(asm["ttir"])
    (out / (name + ".ttir")).write_bytes(ttir)
    return {"bits": bits, "ids": ids, "launches": len(runs),
            "ttir_sha256": hashlib.sha256(ttir).hexdigest(),
            "cubin_sha256": hashlib.sha256(asm["cubin"]).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diff", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--sources", type=Path)
    args = parser.parse_args()
    import torch
    import triton
    rows = inputs(json.loads(args.diff.read_text()))
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    data = {"logits": rows, "pins": {k: list(v) for k, v in PINS.items()}, "torch": torch.__version__,
            "triton": triton.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
            "driver": subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                                "--format=csv,noheader", "-i", "0"], text=True).strip()}
    with tempfile.TemporaryDirectory() as td:
        for name in PINS:
            data[name] = launch(get_module(name, Path(td), args.sources), rows, out, name)
    (out / "gpu.json").write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(check(data, json.loads(args.diff.read_text())), indent=2))


if __name__ == "__main__":
    main()
