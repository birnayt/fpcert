"""Build, axiom-audit, export, and verify the Lean 4 3-stage composition proof (Quant -> GEMM2 -> RMSNorm)."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import tempfile

from cert_replay import THEOREMS, verify_nanoda

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(*cmd: str, cwd: Path = ROOT, env: dict | None = None) -> bytes:
    return sp.run(cmd, cwd=cwd, env=env, check=True, stdout=sp.PIPE, timeout=360).stdout


def load_axiom_audit_lean() -> str:
    tree = ast.parse((ROOT / "src" / "fpcert" / "lean_cert_emitter.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "_AXIOM_AUDIT_LEAN":
                    return ast.literal_eval(node.value)
    raise RuntimeError("Could not locate _AXIOM_AUDIT_LEAN")


def prove(out: Path) -> str:
    with tempfile.TemporaryDirectory() as wd:
        tmp = Path(wd)
        env = dict(os.environ, LEAN_PATH=str(tmp))

        def local(*cmd: str) -> bytes:
            return run(*cmd, cwd=tmp, env=env)

        (tmp / "Audit.lean").write_text(load_axiom_audit_lean(), encoding="utf-8")
        shutil.copyfile(out / "Composition.lean", tmp / "Composition.lean")
        local("lean", "-o", "Composition.olean", "Composition.lean")
        audit = local("lean", "--run", "Audit.lean", "Composition", ",".join(THEOREMS)).decode()
        entries = {
            line.split(":")[1]: [x for x in line.split(":")[2].split(",") if x]
            for line in audit.splitlines()
            if line.startswith("AXIOMS:")
        }
        if set(entries.keys()) != set(THEOREMS):
            raise RuntimeError(f"Missing theorem axioms: {set(THEOREMS) - set(entries.keys())}")
        for name, axs in entries.items():
            if not set(axs) <= {"propext", "Quot.sound"}:
                raise RuntimeError(f"Disallowed axioms on {name}: {axs}")
        (out / "axioms.txt").write_text(audit, encoding="utf-8")
        (out / "composition.ndjson").write_bytes(local("lean4export", "Composition", "--", *THEOREMS))

        msg = verify_nanoda(out, deny=False)
        verify_nanoda(out, deny=True)
        # Negative tamper control: altering a numeric literal in composition.ndjson must fail nanoda_bin typechecking.
        with tempfile.TemporaryDirectory() as td_bad:
            bad = Path(td_bad)
            raw = (out / "composition.ndjson").read_bytes()
            mutated = raw.replace(b'"natVal":"120"', b'"natVal":"119"', 1)
            if mutated == raw:
                mutated = raw.replace(b'"120"', b'"119"', 1)
            assert mutated != raw, "Could not locate literal 120 in composition.ndjson for tamper control"
            (bad / "composition.ndjson").write_bytes(mutated)
            try:
                verify_nanoda(bad, deny=False)
            except (RuntimeError, ValueError):
                pass
            else:
                raise RuntimeError("Tamper control failed: mutated composition.ndjson was accepted")
        return msg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)

    for fname in ("Composition.lean", "dsv3_bounds.json", "composition_h200.json"):
        shutil.copyfile(HERE / fname, out / fname)

    msg = prove(out)
    print(msg, flush=True)
    report = {
        "fpcert": run("git", "rev-parse", "HEAD").decode().strip(),
        "lean": run("lean", "--version").decode().strip(),
        "theorems": THEOREMS,
        "nanoda_check": msg,
        "deny_all_axioms": "rejected",
        "tamper_control": "rejected",
        "scope": "3-stage composition arithmetic (Quant -> GEMM2 scale order -> max-scaled RMSNorm) + DeepSeek-V3 Cauchy-Schwarz bounds",
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out / "SHA256SUMS").write_text(
        "".join(f"{sha(p)}  {p.name}\n" for p in sorted(out.iterdir())),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
