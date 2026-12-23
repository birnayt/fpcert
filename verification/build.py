"""Build the reduced FP4 evidence bundle from the pinned fpcert checkout."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import tempfile

root = Path(__file__).resolve().parent
repo = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve()
out.mkdir(parents=True, exist_ok=True)
if any(out.iterdir()):
    raise RuntimeError("Choose an empty output directory")


def require(cond, message):
    if not cond:
        raise RuntimeError(message)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(cmd, cwd=repo, env=None):
    return sp.run(cmd, cwd=cwd, env=env, check=True, stdout=sp.PIPE, timeout=240).stdout


pin = run(["git", "rev-parse", "HEAD"]).decode().strip()
require(not run(["git", "status", "--porcelain", "--untracked-files=no"]), "Modified tracked sources")
case = Path("examples/trtllm_fp4_converter")
for name in ["patched.ptx", "orig.ptx"]:
    shutil.copyfile(repo / case / name, out / name)
args = ["--timeout-ms", "60000", "--property", "NO_SILENT_SATURATION_CORRUPTION", "--bound", "ld_2=1.0,100.0"]
diff = json.loads(
    run(
        [
            "fpcert",
            "verify-ir",
            "--orig",
            str(case / "orig.ptx"),
            "--patched",
            str(case / "patched.ptx"),
            "--json",
            *args,
        ]
    )
)
require(
    diff["verdict"] == "PATCH_VERIFIED_FIX"
    and diff["orig_results"][0]["status"] == "SAT"
    and diff["patched_results"][0]["status"] == "UNSAT",
    "Differential check failed",
)
(out / "differential.json").write_text(json.dumps(diff, indent=2) + "\n")
with tempfile.TemporaryDirectory() as td:
    tmp = Path(td)
    run(["fpcert", "certify-ir", str(case / "patched.ptx"), *args, "--out-dir", td])
    cert = json.loads((tmp / "ir_safety_certificate.json").read_text())
    sc = cert["stage_c_lean_nanoda"]
    require(
        cert["certified"] and cert["stage_b_smt"]["status"] == "UNSAT" and sc["status"] == "NANODA_VERIFIED",
        "Missing real certificate",
    )
    require(cert["target"]["source_file_sha256"] == digest(out / "patched.ptx"), "Input hash mismatch")
    require(
        cert["target"]["numir_canonical_sha256"] == sc["ir_sha256"] == diff["patched_ir_sha256"],
        "NumIR mismatch",
    )
    module = sc["module_name"]
    src = out / (module + ".lean")
    shutil.copyfile(Path(cert["lean_file_path"]), src)
    require(digest(src) == sc["lean_sha256"], "Generated theorem source changed")
    cert["lean_file_path"] = src.name
    cert["certificate_json_path"] = "ir_safety_certificate.json"
    (out / "ir_safety_certificate.json").write_text(json.dumps(cert, indent=2) + "\n")
    env = dict(os.environ, LEAN_PATH=os.pathsep.join([str(tmp), str(repo / "lean/.lake/build/lib/lean")]))
    shutil.copyfile(root / "Payload.lean", out / "Payload.lean")
    import fpcert.lean_cert_emitter as emitter

    (tmp / "Audit.lean").write_text(emitter._AXIOM_AUDIT_LEAN)
    summaries = {}
    for mod, thms, stem in [
        (module, sc["theorem_names"], "model"),
        ("Payload", ["FpcertReplay.canonical_zero_nibble", "FpcertReplay.canonical_zero_byte"], "payload"),
    ]:
        shutil.copyfile(out / (mod + ".lean"), tmp / (mod + ".lean"))
        run(["lean", "-o", mod + ".olean", mod + ".lean"], tmp, env)
        ax = run(["lean", "--run", "Audit.lean", mod, ",".join(thms)], tmp, env).decode()
        (out / (stem + ".axioms.txt")).write_text(ax)
        records = {
            line.split(":")[1]: line.split(":")[2].split(",")
            for line in ax.splitlines()
            if line.startswith("AXIOMS:")
        }
        require(
            set(records) == set(thms)
            and all(set(xs) <= {"propext", "Quot.sound", ""} for xs in records.values()),
            "Axiom policy failed",
        )
        export = run(["lean4export", mod, "--", *thms], tmp, env)
        require(len(export) > 0, "Empty export")
        (out / (stem + ".ndjson")).write_bytes(export)
        cfg = {
            "export_file_path": stem + ".ndjson",
            "use_stdin": False,
            "permitted_axioms": ["propext", "Quot.sound"],
            "unpermitted_axiom_hard_error": True,
            "nat_extension": True,
            "string_extension": True,
            "print_axioms": False,
            "print_success_message": True,
        }
        cfg_name = stem + ".nanoda.json"
        (out / cfg_name).write_text(json.dumps(cfg, indent=2) + "\n")
        check = run(["nanoda_bin", cfg_name], out).decode().strip()
        require(
            "declarations with no errors" in check and "Checked 0 " not in check, "No checked declarations"
        )
        # Negative control: remove the allowed axioms. The checker must reject the same export.
        bad = tmp / "deny.json"
        bad.write_text(json.dumps(dict(cfg, permitted_axioms=[])))
        denied = sp.run(["nanoda_bin", str(bad)], cwd=out, capture_output=True, timeout=120)
        require(
            denied.returncode != 0 and b"axiom" in (denied.stderr + denied.stdout).lower(),
            "Negative control failed",
        )
        summaries[stem] = {
            "theorems": thms,
            "check": check,
            "strict_negative_control": "rejected",
            "export_sha256": digest(out / (stem + ".ndjson")),
        }
        print(stem, check, flush=True)
(out / "report.json").write_text(
    json.dumps(
        {"fpcert": pin, "lean": run(["lean", "--version"]).decode().strip(), "certificates": summaries},
        indent=2,
    )
    + "\n"
)
(out / "SHA256SUMS").write_text(
    "".join(
        f"{digest(f)}  {f.name}\n" for f in sorted(out.iterdir()) if f.is_file() and f.name != "SHA256SUMS"
    )
)
