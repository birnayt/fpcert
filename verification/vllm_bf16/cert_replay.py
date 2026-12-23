"""Independent replay of the Lean 4 3-stage composition proof bundle using only Python stdlib and nanoda_bin."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

THEOREMS = [
    "Composition." + t
    for t in (
        "quant_outlier_scale_overflows_isolated",
        "gemm2_left_assoc_overflows_any_weight_scale",
        "gemm2_combined_scale_stays_finite",
        "rmsnorm_unscaled_squares_overflow",
        "rmsnorm_max_scaled_bounded",
        "rmsnorm_scale_invariance_exact",
        "composition_end_to_end_safe",
        "deepseek_v3_cauchy_schwarz_gap",
    )
]

REQUIRED_FILES = {
    "Composition.lean",
    "composition.ndjson",
    "axioms.txt",
    "dsv3_bounds.json",
    "composition_h200.json",
    "report.json",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_nanoda(folder: Path, *, deny: bool = False) -> str:
    with tempfile.TemporaryDirectory() as td:
        cfg = Path(td) / "checker.json"
        cfg.write_text(
            json.dumps({
                "export_file_path": str((folder / "composition.ndjson").resolve()),
                "use_stdin": False,
                "permitted_axioms": [] if deny else ["propext", "Quot.sound"],
                "unpermitted_axiom_hard_error": True,
                "nat_extension": True,
                "string_extension": True,
                "print_axioms": False,
                "print_success_message": True,
            }),
            encoding="utf-8",
        )
        p = sp.run(["nanoda_bin", str(cfg)], cwd=td, text=True, capture_output=True, timeout=300)
        msg = (p.stdout + p.stderr).strip()
        if deny:
            if p.returncode == 0 or "axiom" not in msg.lower():
                raise RuntimeError(f"Expected forbidden-axiom rejection, got rc={p.returncode}: {msg[-400:]}")
            return msg
        if p.returncode != 0 or not re.search(r"Checked [1-9]\d* declarations with no errors", msg):
            raise RuntimeError(f"nanoda_bin rejected proof (rc={p.returncode}): {msg[-500:]}")
        return msg


def validate_bundle(folder: Path) -> dict:
    sums_path = folder / "SHA256SUMS"
    if not sums_path.is_file():
        raise ValueError("Missing SHA256SUMS")
    manifest: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name) or name in manifest:
            raise ValueError(f"Invalid manifest entry: {name}")
        manifest[name] = digest
    if set(manifest.keys()) != REQUIRED_FILES:
        raise ValueError(f"Manifest mismatch: {set(manifest.keys())} != {REQUIRED_FILES}")
    for name, digest in manifest.items():
        p = folder / name
        if p.is_symlink() or not p.is_file() or sha(p) != digest:
            raise ValueError(f"Corrupt artifact: {name}")
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    if report.get("theorems") != THEOREMS:
        raise ValueError("Theorem list mismatch in report.json")
    return report


def main() -> None:
    folder = Path(sys.argv[1]).resolve()
    report = validate_bundle(folder)
    msg = verify_nanoda(folder, deny=False)
    verify_nanoda(folder, deny=True)
    print(json.dumps({"theorems": len(report["theorems"]), "nanoda_check": msg, "deny_all_axioms": "rejected"}))


if __name__ == "__main__":
    main()
