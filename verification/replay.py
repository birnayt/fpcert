"""Replay both exported proof environments using only Python and nanoda_bin."""

import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def manifest(path):
    entries = {}
    for line in path.read_text().splitlines():
        sha, name = line.split("  ", 1)
        if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", name) or name in entries:
            raise ValueError(f"Invalid manifest entry in {path.name}")
        entries[name] = sha
    return entries


folder = Path(sys.argv[1]).resolve()
files = manifest(folder / "SHA256SUMS")
expected = manifest(Path(__file__).with_name("expected.sha256"))
if not {"model.ndjson", "payload.ndjson", "orig.ptx", "patched.ptx"} <= expected.keys():
    raise ValueError("Missing proof or input pins")
for name, sha in expected.items():
    if files.get(name) != sha:
        raise ValueError(f"Bundle differs from the checked-out reference for {name}")
required = {"report.json", "differential.json", "ir_safety_certificate.json"}
required.update(s + ext for s in ("model", "payload") for ext in (".axioms.txt", ".nanoda.json"))
if not required <= files.keys():
    raise ValueError("Incomplete manifest")
for name, sha in files.items():
    path = folder / name
    if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"Digest mismatch for {name}")

# Fix checker options locally instead of accepting checker policy from the bundle.
with tempfile.TemporaryDirectory() as td:
    for name in ("model", "payload"):
        export = folder / (name + ".ndjson")
        cfg = Path(td) / "nanoda.json"
        cfg.write_text(
            json.dumps(
                {
                    "export_file_path": str(export),
                    "use_stdin": False,
                    "permitted_axioms": ["propext", "Quot.sound"],
                    "unpermitted_axiom_hard_error": True,
                    "nat_extension": True,
                    "string_extension": True,
                    "print_axioms": False,
                    "print_success_message": True,
                }
            )
        )
        result = subprocess.run(
            ["nanoda_bin", str(cfg)], cwd=td, check=True, text=True, capture_output=True, timeout=120
        )
        output = result.stdout + result.stderr
        if not re.search(r"Checked\s+[1-9]\d*\s+declarations with no errors", output):
            raise RuntimeError(f"No successful check for {name}")
        print(name, output.strip())
