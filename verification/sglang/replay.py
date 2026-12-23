"""Replay a pinned SGLang bundle. Only stdlib Python and nanoda_bin are required."""
import hashlib
import json
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

from capture import quote
from gpu import check, require

HERE = Path(__file__).resolve().parent
THEOREMS = ["SGL." + name for name in
            ("base_refines", "patch_refines", "epsilon_rounding", "base_zero", "patch_zero", "mass", "deficit_bound", "observations",
             "score_base", "score_patch", "rounded_tail")]
PINNED = {"Captured.lean", "Router.lean", "gpu.json", "gpu-second.json", "base.ttir", "patch.ttir", "orig.ttir",
          "patched.ttir", "router.ndjson", "axioms.txt"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(p):
    items = {}
    for line in p.read_text().splitlines():
        digest, name = line.split("  ", 1)
        require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name) and name not in items, "Bad manifest")
        items[name] = digest
    return items


def verify_proof(folder, deny=False):
    with tempfile.TemporaryDirectory() as td:
        cfg = Path(td) / "checker.json"
        cfg.write_text(json.dumps({
            "export_file_path": str((folder / "router.ndjson").resolve()),
            "use_stdin": False, "permitted_axioms": [] if deny else ["propext", "Quot.sound"],
            "unpermitted_axiom_hard_error": True, "nat_extension": True, "string_extension": True,
            "print_axioms": False, "print_success_message": True,
        }))
        p = sp.run(["nanoda_bin", str(cfg)], cwd=td, text=True, capture_output=True, timeout=300)
        msg = (p.stdout + p.stderr).strip()
        if deny:
            require(p.returncode != 0 and "axiom" in msg.lower(), "Missing rejection of forbidden axioms")
        else:
            require(p.returncode == 0 and re.search(r"Checked [1-9]\d* declarations with no errors", msg),
                    f"Proof rejected: {msg[-500:]}")
            return msg


def validate(folder):
    expected = manifest(HERE / "expected.sha256")
    actual = manifest(folder / "SHA256SUMS")
    require(expected.keys() == PINNED and actual.keys() == PINNED | {"differential.json", "report.json"},
            "Incomplete evidence")
    for name, digest in actual.items():
        p = folder / name
        require(not p.is_symlink() and p.is_file() and sha(p) == digest, f"Corrupt {name}")
        require(name not in expected or digest == expected[name], f"Unpinned {name}")
    require((folder / "Captured.lean").read_text() == quote(folder), "Quotation mismatch")
    data = json.loads((folder / "gpu.json").read_text())
    for name in ("base", "patch"):
        require(sha(folder / (name + ".ttir")) == data[name]["ttir_sha256"], "TTIR mismatch")
    diff = json.loads((folder / "differential.json").read_text())
    require(diff["orig_ir_sha256"] == "bb1306ad950a99cb48cd9345343b067ea10ad60e113f15392579acd437dddce7"
            and diff["patched_ir_sha256"] == "7db68c240e6b042c7d13888d1ab0f357f04cda0f53703d723d306ebeee1318ec",
            "Wrong NumIR identity")
    orig, = diff["orig_results"]
    patched, = diff["patched_results"]
    require(orig["witness_hex"] == {"load_6": "0xc1880000"} and orig["observed_output"] == "nan"
            and orig["property_name"] == patched["property_name"] == "NO_UNEXPECTED_NAN"
            and patched["status"] == "UNSAT" and not diff["replay_contradictions"], "Scalar verdict changed")
    stats = check(data, diff)
    second = json.loads((folder / "gpu-second.json").read_text())
    require(check(second, diff) == stats, "Second capture differs")
    for name in ("base", "patch"):
        for key in ("bits", "ids", "ttir_sha256"):
            require(second[name][key] == data[name][key], f"Second {name} differs in {key}")
    report = json.loads((folder / "report.json").read_text())
    require(report["rows"] == stats and report["theorems"] == THEOREMS, "Report mismatch")
    return stats


if __name__ == "__main__":
    path = Path(sys.argv[1]).resolve()
    stats = validate(path)
    print(verify_proof(path))
    print("Recorded patched rows within 1e-5 of unit mass:", sum(r["unit_within_1e-5"] for r in stats),
          "/", len(stats))
