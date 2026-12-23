"""Replay both fpcert witnesses locally or on one already-provisioned disposable GPU."""
import argparse
import io
import json
from pathlib import Path
import re
import subprocess as sp
import sys
import tarfile
import tempfile
from kernels import HERE, PINS, IR, require, sources, sha


def witnesses():
    results = {}
    for case, folder, ext, bounds in [
        ("vllm", "vllm_silu_mul_quant", "ttir", ["load_8=1.0,500.0", "load_9=1.0,500.0"]),
        ("trt", "trtllm_fp4_converter", "ptx", ["ld_2=1.0,100.0"]),
    ]:
        root = Path("examples") / folder
        cmd = ["fpcert", "verify-ir", "--orig", root / ("orig." + ext), "--patched", root / ("patched." + ext),
               "--property", "NO_SILENT_SATURATION_CORRUPTION", "--json"]
        for bound in bounds:
            cmd.extend(["--bound", bound])
        diff = json.loads(sp.check_output(cmd, cwd=HERE.parents[1], timeout=120))
        require(diff["verdict"] == "PATCH_VERIFIED_FIX" and diff["orig_results"][0]["status"] == "SAT"
                and diff["patched_results"][0]["status"] == "UNSAT" and not diff["replay_contradictions"],
                "Unexpected SMT verdict")
        results[case] = diff
    return results


def remote(host, diff, out, config, cache):
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", host), "Use an SSH config alias")
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as archive:
        for name in ("gpu.py", "kernels.py", "pins.json"):
            archive.add(HERE / name, arcname=name)
        archive.add(diff, arcname="diff.json")
        for name in PINS:
            archive.add(cache / name, arcname="inputs/" + name)
    cmd = """set -eu
d=$(mktemp -d)
cd "$d"
tar xf -
python gpu.py inputs results diff.json >&2
tar cf - -C results gpu.json converter.ptx vllm_base_fp16.ttir vllm_head_fp16.ttir vllm_base_bf16.ttir vllm_head_bf16.ttir"""
    ssh = ["ssh", "-F", str(config)] if config else ["ssh"]
    p = sp.run([*ssh, "-T", "-o", "BatchMode=yes", "-o", "ForwardAgent=no",
                "-o", "StrictHostKeyChecking=yes", host, cmd], input=stream.getvalue(),
               stdout=sp.PIPE, check=True, timeout=360)
    out.mkdir()
    with tarfile.open(fileobj=io.BytesIO(p.stdout), mode="r:") as archive:
        for name in ("gpu.json", *IR):
            f = archive.getmember(name)
            require(f.isfile() and f.size < 2000000, "Invalid remote file")
            (out / name).write_bytes(archive.extractfile(f).read())


def compare(out, reference):
    data = json.loads((out / "gpu.json").read_text())
    for name in IR:
        require(sha(out / name) == data["hashes"][name], name)
    for k in ("vllm", "trt", "hashes", "tail", "launches"):
        require(data[k] == reference[k], f"Different {k}. Inspect the fresh capture.")
    print("Both upstream cases and the tail probe match the pinned run.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--ssh")
    parser.add_argument("--ssh-config", type=Path)
    parser.add_argument("--sources", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    diff = args.out / "differential.json"
    diff.write_text(json.dumps(witnesses(), indent=2) + "\n")
    folder = args.out / "capture"
    with tempfile.TemporaryDirectory() as td:
        cache = args.sources or Path(td)
        sources(cache)
        if args.ssh:
            remote(args.ssh, diff, folder, args.ssh_config, cache)
        else:
            sp.run([sys.executable, HERE / "gpu.py", cache, folder, diff], check=True, timeout=360)
    compare(folder, json.loads((HERE / "gpu.json").read_text()))
