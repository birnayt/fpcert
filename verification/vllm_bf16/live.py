"""Replay the vLLM v0.35.0 vs PR #76940 H200 capture on an already provisioned GPU. No rental actions."""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise SystemExit(msg)


def capture(directory: Path, ssh: str | None, config: Path | None) -> None:
    shutil.copyfile(HERE / "gpu.py", directory / "gpu.py")
    if not ssh:
        sp.run(
            [sys.executable, "gpu.py"],
            cwd=directory,
            env={**__import__("os").environ, "VLLM_USE_DEEP_GEMM_E8M0": "1"},
            check=True,
            timeout=600,
        )
        return

    require(bool(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", ssh)), "Use an SSH config alias")
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as archive:
        archive.add(directory / "gpu.py", arcname="gpu.py")
    cmd = """set -eu
d=$(mktemp -d)
cd "$d"
trap 'rm -rf -- "$d"' EXIT
tar xf -
VLLM_USE_DEEP_GEMM_E8M0=1 python3 gpu.py >&2
cat gpu.json"""
    args = ["ssh", "-T", "-oBatchMode=yes", "-oForwardAgent=no", "-oStrictHostKeyChecking=yes"]
    if config:
        args += ["-F", str(config)]
    data = sp.check_output([*args, ssh, cmd], input=stream.getvalue(), timeout=600)
    require(len(data) < 250000, "Unexpected response size")
    (directory / "gpu.json").write_text(json.dumps(json.loads(data), sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--ssh")
    parser.add_argument("--ssh-config", type=Path)
    args = parser.parse_args()
    args.out.mkdir()
    with tempfile.TemporaryDirectory() as work:
        run = Path(work)
        capture(run, args.ssh, args.ssh_config)
        shutil.copyfile(run / "gpu.json", args.out / "gpu.json")
    from check import verify
    verify(json.loads((args.out / "gpu.json").read_text()), check_pin=False)
