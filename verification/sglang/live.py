"""Reproduce the CPU witness and run it on a local GPU or trusted SSH target."""
import argparse
import io
import json
from pathlib import Path
import re
import subprocess as sp
import sys
import tarfile
import tempfile
from urllib.request import urlopen

from build import witness
from gpu import check, PINS, require, SOURCE
from replay import HERE, sha


def remote(host, diff, out, config):
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", host), "Use a simple SSH config alias")
    # Send only the public source files and witness. No checkout or API keys.
    stream = io.BytesIO()
    with tempfile.TemporaryDirectory() as td, tarfile.open(fileobj=stream, mode="w") as archive:
        archive.add(HERE / "gpu.py", arcname="gpu.py")
        archive.add(diff, arcname="diff.json")
        for rev, digest in PINS.values():
            path = Path(td) / (rev + ".py")
            with urlopen(f"https://raw.githubusercontent.com/sgl-project/sglang/{rev}/{SOURCE}",
                         timeout=30) as f:
                path.write_bytes(f.read())
            require(sha(path) == digest, "Bad upstream digest")
            archive.add(path, arcname=path.name)
    cmd = """set -eu
d=$(mktemp -d)
cd "$d"
tar xf -
python gpu.py diff.json results --sources . >&2
tar cf - -C results gpu.json base.ttir patch.ttir"""
    ssh = ["ssh", "-F", str(config)] if config else ["ssh"]
    p = sp.run([*ssh, "-T", "-o", "BatchMode=yes", "-o", "ForwardAgent=no",
                "-o", "StrictHostKeyChecking=yes", host, cmd], input=stream.getvalue(),
               stdout=sp.PIPE, check=True, timeout=300)
    out.mkdir()
    with tarfile.open(fileobj=io.BytesIO(p.stdout), mode="r:") as archive:
        for name in ("gpu.json", "base.ttir", "patch.ttir"):
            item = archive.getmember(name)
            require(item.isfile() and item.size < 1000000, "Invalid remote file")
            (out / name).write_bytes(archive.extractfile(item).read())


def compare(out, diff):
    data = json.loads((out / "gpu.json").read_text())
    reference = json.loads((HERE / "gpu.json").read_text())
    stats = check(data, diff)
    for name in PINS:
        f = name + ".ttir"
        require(sha(out / f) == data[name]["ttir_sha256"] == sha(HERE / f), f"New {name} TTIR")
        require(data[name]["bits"] == reference[name]["bits"], f"New {name} FP32 results")
    print("Both TTIR modules and all output words match the pinned capture.")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--ssh", help="Already provisioned GPU, using a local SSH config alias")
    parser.add_argument("--ssh-config", type=Path, help="Optional per-test SSH config file")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    diff = witness()
    path = args.out / "differential.json"
    path.write_text(json.dumps(diff, indent=2) + "\n")
    folder = args.out / "capture"
    if args.ssh:
        remote(args.ssh, path, folder, args.ssh_config)
    else:
        sp.run([sys.executable, HERE / "gpu.py", path, folder], check=True, timeout=300)
    (args.out / "rows.json").write_text(json.dumps(compare(folder, diff), indent=2) + "\n")
