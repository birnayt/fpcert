"""Adversarial controls for the checker, with no paid GPU or network."""
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import tempfile

from gpu import check, require
from replay import validate, sha

bundle = Path(sys.argv[1]).resolve()
validate(bundle)
diff = json.loads((bundle / "differential.json").read_text())
data = json.loads((bundle / "gpu.json").read_text())


def reject(fn, *args):
    try:
        fn(*args)
    except ValueError as exc:
        print("Rejected:", exc)
    else:
        raise AssertionError("Invalid input accepted")


bad = copy.deepcopy(diff)
bad["fixed_properties"][0]["orig_witness_hex"]["load_6"] = "0xc1880001"
reject(check, data, bad)
bad = copy.deepcopy(data)
bad["patch"]["bits"][2] = ["3e000000"] * 8
reject(check, bad, diff)
with tempfile.TemporaryDirectory() as td:
    tmp = Path(td)
    copy_dir = tmp / "bundle"
    shutil.copytree(bundle, copy_dir)
    f = copy_dir / "router.ndjson"
    before = sha(f)
    f.write_bytes(f.read_bytes() + b"\n")
    reject(validate, copy_dir)
    sums = copy_dir / "SHA256SUMS"
    sums.write_text(sums.read_text().replace(before, sha(f)))
    reject(validate, copy_dir)

    # Bypass the outer digest gate to test the Lean decoder itself. Rewire
    # the denominator around the epsilon and expect a semantic rejection.
    src = (bundle / "Captured.lean").read_text()
    require(src.count("tt.splat %37 : f32") == 1, "Missing mutation site")
    src = src.replace("tt.splat %37 : f32", "tt.splat %35 : f32")
    require(src.count("arith.mulf %15, %cst_0") == 1, "Missing half-logit multiply")
    src = src.replace("arith.mulf %15, %cst_0", "arith.mulf %15, %cst_1")
    (tmp / "Captured.lean").write_text(src)
    env = dict(os.environ, LEAN_PATH=str(tmp))
    sp.run(["lean", "-o", "Captured.olean", "Captured.lean"], env=env, cwd=tmp, check=True, timeout=180)
    source = (bundle / "Router.lean").read_text()
    decoder = source.split("theorem decodePatch")[0]
    decoder += source[source.index("/- One active lane."):source.index("def scalarStep")]
    (tmp / "Negative.lean").write_text(decoder + """
theorem rejects_bypass : decode patchIR = none := by decide +kernel
theorem rejects_changed_score : decodeScore patchIR = none := by decide +kernel
end SGL
""")
    sp.run(["lean", "Negative.lean"], env=env, cwd=tmp, check=True, timeout=180)
    print("Lean rejected both the bypass of %37 and the changed score operand")
