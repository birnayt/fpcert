"""Replay both exported proof environments using only Python and nanoda_bin."""

import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

folder = Path(sys.argv[1]).resolve()
for line in (folder / "SHA256SUMS").read_text().splitlines():
    sha, name = line.split("  ", 1)
    if Path(name).name != name or name in (".", ".."):
        raise ValueError("Invalid manifest entry")
    if hashlib.sha256((folder / name).read_bytes()).hexdigest() != sha:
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
