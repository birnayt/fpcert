"""Automatic PTX Extractor from `.so`, `.cubin`, `.whl`, `.ptx`, and `.cu` artifacts (v3.0).

Auto-discovers `cuobjdump` (from PATH or cached Triton `backends/nvidia/bin/cuobjdump`),
`nvcc`, and `c++filt`, streams real PTX kernels out of compiled CUDA binaries, and
produces an indexed catalog of kernels with demangled names, SHA-256 hashes, and
fast numerical-risk signature flags.
"""
from __future__ import annotations

import glob
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple


_RE_FATBIN_HEADER = re.compile(r"^Fatbin\s+ptx\s+code:", re.IGNORECASE)
_RE_ARCH = re.compile(r"arch\s*=\s*(sm_[0-9a-zA-Z]+)")
_RE_PTX_TARGET = re.compile(r"^\s*\.target\s+([a-zA-Z0-9_]+)")
_RE_PTX_ENTRY = re.compile(
    r"^\s*(?:\.visible\s+|\.weak\s+)*\.(?:entry|func)\s+(?:\([^)]*\)\s*)?([A-Za-z0-9_$.]+)"
)


@dataclass(frozen=True)
class ExtractedPTXKernel:
    name: str
    demangled_name: str
    arch: str
    source_artifact: str
    ptx_text: str
    ptx_sha256: str
    line_count: int
    has_rcp_ftz: bool
    has_div: bool
    has_satfinite_fp4: bool
    has_satfinite_fp8: bool
    has_ex2_or_lg2: bool
    has_rsqrt: bool
    has_shift: bool

    def to_catalog_entry(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "demangled_name": self.demangled_name,
            "arch": self.arch,
            "source_artifact": self.source_artifact,
            "ptx_sha256": self.ptx_sha256,
            "line_count": self.line_count,
            "signals": {
                "rcp_ftz": self.has_rcp_ftz,
                "div": self.has_div,
                "satfinite_fp4": self.has_satfinite_fp4,
                "satfinite_fp8": self.has_satfinite_fp8,
                "ex2_or_lg2": self.has_ex2_or_lg2,
                "rsqrt": self.has_rsqrt,
                "shift": self.has_shift,
            },
        }


def find_cuobjdump() -> Optional[str]:
    p = shutil.which("cuobjdump")
    if p:
        return p
    # Check standard CUDA paths and cached Triton nvidia/bin bundles
    candidates = [
        "/usr/local/cuda/bin/cuobjdump",
        *glob.glob("/usr/local/cuda-*/bin/cuobjdump"),
        *glob.glob(os.path.expanduser("~/.cache/uv/archive-v0/*/triton/backends/nvidia/bin/cuobjdump")),
        *glob.glob(os.path.expanduser("~/.cache/uv/archive-v0/*/lib/python*/site-packages/triton/backends/nvidia/bin/cuobjdump")),
    ]
    for c in candidates:
        if os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


def find_nvcc() -> Optional[str]:
    p = shutil.which("nvcc")
    if p:
        return p
    for c in ("/usr/local/cuda/bin/nvcc", *glob.glob("/usr/local/cuda-*/bin/nvcc")):
        if os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


def demangle_names(names: Sequence[str]) -> Dict[str, str]:
    if not names:
        return {}
    cfilt = shutil.which("c++filt")
    if not cfilt:
        return {n: n for n in names}
    try:
        proc = subprocess.run(
            [cfilt],
            input="\n".join(names) + "\n",
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode == 0:
            lines = proc.stdout.splitlines()
            if len(lines) == len(names):
                return dict(zip(names, lines))
    except Exception:
        pass
    return {n: n for n in names}


def _make_kernel_record(
    name: str,
    demangled: str,
    arch: str,
    source_artifact: str,
    ptx_lines: List[str],
) -> ExtractedPTXKernel:
    text = f".version 8.7\n.target {arch}\n.address_size 64\n\n" + "\n".join(ptx_lines) + "\n"
    low = text.lower()
    return ExtractedPTXKernel(
        name=name,
        demangled_name=demangled,
        arch=arch,
        source_artifact=source_artifact,
        ptx_text=text,
        ptx_sha256=hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest(),
        line_count=len(ptx_lines),
        has_rcp_ftz=("rcp.approx.ftz" in low or "rcp.rn" in low),
        has_div=("div.approx" in low or "div.rn" in low or "div.full" in low),
        has_satfinite_fp4=("e2m1" in low and "satfinite" in low),
        has_satfinite_fp8=(("e4m3" in low or "e5m2" in low or "ue8m0" in low) and "satfinite" in low),
        has_ex2_or_lg2=("ex2.approx" in low or "lg2.approx" in low),
        has_rsqrt=("rsqrt.approx" in low),
        has_shift=("shl." in low or "shr." in low),
    )


def split_ptx_kernels(
    ptx_stream: Iterator[str],
    source_artifact: str,
    max_kernels: int = 500,
    name_filter: Optional[str] = None,
) -> List[ExtractedPTXKernel]:
    """Stream-split a PTX file or `cuobjdump --dump-ptx` output into per-kernel records."""
    arch = "sm_90"
    raw_kernels: List[Tuple[str, str, List[str]]] = []
    in_fn = False
    fn_name = ""
    fn_lines: List[str] = []
    brace_depth = 0
    seen_brace = False
    filter_re = re.compile(name_filter, re.IGNORECASE) if name_filter else None

    for raw in ptx_stream:
        line = raw.rstrip("\r\n")
        if not in_fn:
            ma = _RE_ARCH.search(line)
            if ma and "Fatbin" not in line and "arch" in line:
                arch = ma.group(1)
            mt = _RE_PTX_TARGET.match(line)
            if mt:
                arch = mt.group(1)
                continue
            me = _RE_PTX_ENTRY.match(line)
            if me:
                cand_name = me.group(1)
                # Ignore forward declarations that end with ';' on the same line
                if line.strip().endswith(";") and "{" not in line:
                    continue
                in_fn = True
                fn_name = cand_name
                fn_lines = [line]
                brace_depth = line.count("{") - line.count("}")
                seen_brace = "{" in line
                if seen_brace and brace_depth <= 0:
                    in_fn = False
                    if filter_re is None or filter_re.search(fn_name):
                        raw_kernels.append((fn_name, arch, fn_lines))
                        if len(raw_kernels) >= max_kernels:
                            break
        else:
            fn_lines.append(line)
            if not seen_brace and line.strip().endswith(";") and "{" not in line:
                # Multi-line forward declaration
                in_fn = False
                fn_lines = []
                continue
            if "{" in line:
                seen_brace = True
            brace_depth += line.count("{") - line.count("}")
            if seen_brace and brace_depth <= 0:
                in_fn = False
                if filter_re is None or filter_re.search(fn_name):
                    raw_kernels.append((fn_name, arch, fn_lines))
                    if len(raw_kernels) >= max_kernels:
                        break

    demangled_map = demangle_names([k[0] for k in raw_kernels])
    return [
        _make_kernel_record(name, demangled_map.get(name, name), k_arch, source_artifact, lines)
        for name, k_arch, lines in raw_kernels
    ]


def extract_ptx_from_binary(
    binary_path: str,
    max_kernels: int = 500,
    name_filter: Optional[str] = None,
    cuobjdump_bin: Optional[str] = None,
    timeout_s: int = 120,
) -> List[ExtractedPTXKernel]:
    """Extract PTX kernels from a compiled `.so` / `.cubin` / `.a` / `.o` binary via `cuobjdump`."""
    p = Path(binary_path)
    if not p.is_file():
        raise FileNotFoundError(f"Binary not found: {binary_path}")

    if p.suffix == ".ptx":
        with p.open("r", encoding="utf-8", errors="replace") as f:
            return split_ptx_kernels(iter(f), str(p), max_kernels=max_kernels, name_filter=name_filter)

    tool = cuobjdump_bin or find_cuobjdump()
    if not tool:
        raise RuntimeError(
            "cuobjdump not found in PATH or Triton cache. Install CUDA toolkit or Triton."
        )

    def _run_dump(args: List[str]) -> List[ExtractedPTXKernel]:
        proc = subprocess.Popen(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
        )
        assert proc.stdout is not None and proc.stderr is not None
        try:
            return split_ptx_kernels(
                iter(proc.stdout),
                str(p),
                max_kernels=max_kernels,
                name_filter=name_filter,
            )
        finally:
            proc.stdout.close()
            proc.stderr.close()
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                proc.kill()

    kernels = _run_dump([tool, "--dump-ptx", str(p)])
    if not kernels:
        kernels = _run_dump([tool, "--dump-ptx", "-all", str(p)])
    return kernels


def extract_ptx_from_cu(
    cu_path: str,
    arch: str = "sm_90",
    extra_flags: Sequence[str] = (),
    nvcc_bin: Optional[str] = None,
    timeout_s: int = 120,
) -> List[ExtractedPTXKernel]:
    tool = nvcc_bin or find_nvcc()
    if not tool:
        raise RuntimeError("nvcc not found in PATH.")
    with tempfile.TemporaryDirectory(prefix="fpcert_nvcc_ptx_") as tmpdir:
        out_ptx = os.path.join(tmpdir, "out.ptx")
        cmd = [tool, "--ptx", "-O3", f"-arch={arch}", *extra_flags, str(cu_path), "-o", out_ptx]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        if res.returncode != 0:
            raise RuntimeError(f"nvcc --ptx failed ({res.returncode}): {res.stderr[:1200]}")
        with open(out_ptx, "r", encoding="utf-8", errors="replace") as f:
            return split_ptx_kernels(iter(f), str(cu_path), max_kernels=500)


def extract_ptx_from_target(
    target_path: str,
    max_kernels: int = 500,
    name_filter: Optional[str] = None,
) -> List[ExtractedPTXKernel]:
    """Extract PTX kernels from a `.ptx`, `.so`, `.cubin`, `.whl`, or directory."""
    p = Path(target_path)
    if p.is_file():
        if p.suffix == ".whl":
            results: List[ExtractedPTXKernel] = []
            with tempfile.TemporaryDirectory(prefix="fpcert_whl_ptx_") as tmpdir:
                with zipfile.ZipFile(p, "r") as zf:
                    for member in zf.namelist():
                        if member.endswith((".so", ".cubin", ".ptx")):
                            extracted = zf.extract(member, tmpdir)
                            rem = max_kernels - len(results)
                            if rem <= 0:
                                break
                            try:
                                results.extend(
                                    extract_ptx_from_binary(
                                        extracted, max_kernels=rem, name_filter=name_filter
                                    )
                                )
                            except Exception:
                                continue
            return results
        return extract_ptx_from_binary(str(p), max_kernels=max_kernels, name_filter=name_filter)

    if p.is_dir():
        results = []
        for root, _, files in os.walk(p):
            for fn in sorted(files):
                if fn.endswith((".ptx", ".so", ".cubin")):
                    rem = max_kernels - len(results)
                    if rem <= 0:
                        return results
                    full = os.path.join(root, fn)
                    try:
                        results.extend(
                            extract_ptx_from_binary(full, max_kernels=rem, name_filter=name_filter)
                        )
                    except Exception:
                        continue
        return results

    raise FileNotFoundError(f"Target not found: {target_path}")
