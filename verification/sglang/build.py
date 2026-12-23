"""Produce a complete SGLang replay bundle. Run from a clean Git checkout."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import tempfile

from capture import quote
from gpu import check, require
from replay import HERE, THEOREMS, sha, verify_proof

ROOT = HERE.parents[1]
CASE = ROOT / "examples/sglang_hash_topk"


def run(*cmd, cwd=ROOT, env=None):
    return sp.run(cmd, cwd=cwd, env=env, check=True, stdout=sp.PIPE, timeout=360).stdout


def witness():
    diff = json.loads(run("fpcert", "verify-ir", "--orig", CASE / "orig.ttir",
                         "--patched", CASE / "patched.ttir", "--property", "NO_UNEXPECTED_NAN", "--json"))
    require(diff["orig_results"][0]["observed_output"] == "nan" and not diff["replay_contradictions"],
            "Expected the original scalar NaN")
    return diff


def prove(out):
    import fpcert.lean_cert_emitter as emitter

    with tempfile.TemporaryDirectory() as wd:
        tmp = Path(wd)
        env = dict(os.environ, LEAN_PATH=str(tmp))

        def local(*cmd):
            return run(*cmd, cwd=tmp, env=env)

        (tmp / "Audit.lean").write_text(emitter._AXIOM_AUDIT_LEAN)
        for mod in ("Captured", "Router"):
            shutil.copyfile(out / (mod + ".lean"), tmp / (mod + ".lean"))
            local("lean", "-o", mod + ".olean", mod + ".lean")
        audit = local("lean", "--run", "Audit.lean", "Router", ",".join(THEOREMS)).decode()
        entries = {line.split(":")[1]: line.split(":")[2].split(",")
                   for line in audit.splitlines() if line.startswith("AXIOMS:")}
        require(entries.keys() == set(THEOREMS)
                and all(set(x) <= {"propext", "Quot.sound", ""} for x in entries.values()), "Axiom policy")
        (out / "axioms.txt").write_text(audit)
        (out / "router.ndjson").write_bytes(local("lean4export", "Router", "--", *THEOREMS))
        result = verify_proof(out)
        verify_proof(out, deny=True)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--capture", type=Path, default=HERE, help="directory written by gpu.py")
    args = parser.parse_args()
    require(not run("git", "status", "--porcelain", "--untracked-files=no"), "Dirty checkout")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    diff = witness()
    (out / "differential.json").write_text(json.dumps(diff, indent=2) + "\n")
    for f in ("orig.ttir", "patched.ttir"):
        shutil.copyfile(CASE / f, out / f)
    for f in ("gpu.json", "base.ttir", "patch.ttir"):
        shutil.copyfile(args.capture / f, out / f)
    shutil.copyfile(HERE / "gpu-second.json", out / "gpu-second.json")
    data = json.loads((out / "gpu.json").read_text())
    for name in ("base", "patch"):
        require(sha(out / (name + ".ttir")) == data[name]["ttir_sha256"], "Capture digest mismatch")
    stats = check(data, diff)
    shutil.copyfile(HERE / "Router.lean", out / "Router.lean")
    (out / "Captured.lean").write_text(quote(out))
    result = prove(out)
    print(result, flush=True)
    report = {"fpcert": run("git", "rev-parse", "HEAD").decode().strip(),
              "lean": run("lean", "--version").decode().strip(), "rows": stats, "theorems": THEOREMS,
              "check": result, "deny_all_axioms": "rejected",
              "scope": "two pinned TTIR score and normalization slices, exact mass and recorded binary32 words"}
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "SHA256SUMS").write_text("".join(f"{sha(p)}  {p.name}\n" for p in sorted(out.iterdir())))


if __name__ == "__main__":
    main()
