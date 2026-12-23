"""Recompile and replay on one already provisioned SM100 GPU. No rental actions."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tarfile
import tempfile
from prepare import HERE, generate, sources, require


def capture(directory, ssh, config):
    generate(sources(directory / "inputs"), directory)
    for name, digest in json.loads((HERE / "generated.json").read_text()).items():
        require(sha256((directory / name).read_bytes()).hexdigest() == digest, name)
    for name in ("gpu.py", "prepare.py", "pins.json"):
        shutil.copyfile(HERE / name, directory / name)
    if not ssh:
        sp.run([sys.executable, "gpu.py"], cwd=directory, check=True, timeout=600)
        return
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", ssh), "Use an SSH config alias")
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as archive:
        for p in directory.iterdir():
            if p.is_file():
                archive.add(p, arcname=p.name)
    cmd = """set -eu
d=$(mktemp -d)
cd "$d"
trap 'rm -rf -- "$d"' EXIT
tar xf -
python gpu.py >&2
cat gpu.json"""
    args = ["ssh", "-T", "-oBatchMode=yes", "-oForwardAgent=no", "-oStrictHostKeyChecking=yes"]
    if config:
        args += ["-F", str(config)]
    data = sp.check_output([*args, ssh, cmd], input=stream.getvalue(), timeout=600)
    require(len(data) < 100000, "Unexpected response size")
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
    verify(json.loads((args.out / "gpu.json").read_text()))
