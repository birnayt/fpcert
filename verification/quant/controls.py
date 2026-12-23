"""Exercise semantic controls behind the digest gate as well as file integrity."""
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import tempfile

from capture import quote
from kernels import require
from replay import observations, sha, validate

folder = Path(sys.argv[1]).resolve()
validate(folder)


def reject(fn, x):
    try:
        fn(x)
    except ValueError as exc:
        print("Rejected:", exc)
    else:
        raise AssertionError("Invalid evidence accepted")


data = json.loads((folder / "gpu.json").read_text())
data["vllm"]["vllm_head_bf16"]["dq_first"][0] = "7f7fffff"
reject(observations, data)
data = json.loads((folder / "gpu.json").read_text())
data["trt"]["head_fp16"]["payload"][1] = "00"*8
reject(observations, data)

with tempfile.TemporaryDirectory() as td:
    tmp = Path(td)
    copy = tmp / "bundle"
    shutil.copytree(folder, copy)
    exp = copy / "quant.ndjson"
    old = sha(exp)
    exp.write_bytes(exp.read_bytes() + b"\n")
    reject(validate, copy)
    sums = copy / "SHA256SUMS"
    sums.write_text(sums.read_text().replace(old, sha(exp)))
    reject(validate, copy)
    # Modify real instructions, then re-quote them. Neither changed slice
    # should decode as the original.
    for name, old, new in [
        ("vllm_head_fp16.ttir", "arith.truncf %36", "arith.truncf %34"),
        ("converter.ptx", "%p2, %f15, 0f00000000;", "%p2, %f20, 0f00000000;"),
    ]:
        path = copy / name
        text = path.read_text()
        require(old in text, "Missing mutation site")
        path.write_text(text.replace(old, new, 1))
    (tmp / "Captured.lean").write_text(quote(copy))
    env = dict(os.environ, LEAN_PATH=str(tmp))
    sp.run(["lean", "-o", "Captured.olean", "Captured.lean"], env=env, cwd=tmp, check=True, timeout=180)
    source = (copy / "Quant.lean").read_text()
    decoder = source.split("theorem vllm_slice")[0]
    decoder += source[source.index("inductive Guard"):source.index("theorem trt_slice")]
    (tmp / "Negative.lean").write_text(decoder + """
theorem rejects_bypass : halfIR vllm_head_fp16 = none := by decide +kernel
theorem detects_guard_change : readGuard head_fp16 false "3" = some .rounded := by decide +kernel
end Quant
""")
    sp.run(["lean", "Negative.lean"], env=env, cwd=tmp, check=True, timeout=180)
    print("Lean detected the narrowing bypass and the changed guard register")
