"""Offline CPU Triton Compiler Helper (`.ttir`, `.ttgir`, `.llir`, `.ptx`, `.amdgcn`) (v3.0).

Compiles any `@triton.jit` kernel **100% on CPU (zero GPU required)** targeting
NVIDIA Hopper (`sm_90`), Blackwell (`sm_100`/`sm_120`), or AMD CDNA3 (`gfx942`).
Runs in-process when `triton` is installed, or transparently delegates to a cached
`uvx --from python --with triton --with torch` subprocess when the host `.venv`
keeps dependencies lightweight.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class OfflineTritonArtifacts:
    kernel_name: str
    backend: str
    arch: str
    ttir: str
    ttgir: str
    llir: str
    ptx: str
    amdgcn: str

    def to_summary(self) -> Dict[str, object]:
        return {
            "kernel_name": self.kernel_name,
            "backend": self.backend,
            "arch": self.arch,
            "ttir_bytes": len(self.ttir),
            "ttgir_bytes": len(self.ttgir),
            "llir_bytes": len(self.llir),
            "ptx_bytes": len(self.ptx),
            "amdgcn_bytes": len(self.amdgcn),
        }


_SUBPROCESS_DRIVER = r"""
import importlib.util, json, sys, triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile as triton_compile

cfg = json.loads(sys.stdin.read())
spec = importlib.util.spec_from_file_location("_offline_triton_mod", cfg["py_file"])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
fn = getattr(mod, cfg["kernel_name"])

arch = cfg["arch"]
if isinstance(arch, str) and arch.isdigit():
    arch = int(arch)
target = GPUTarget(cfg["backend"], arch, int(cfg["warp_size"]))
src = ASTSource(fn=fn, signature=cfg["signature"], constexprs=cfg["constexprs"])
compiled = triton_compile(src, target=target)
out = {
    "ttir": str(compiled.asm.get("ttir", "")),
    "ttgir": str(compiled.asm.get("ttgir", "")),
    "llir": str(compiled.asm.get("llir", "")),
    "ptx": str(compiled.asm.get("ptx", "")),
    "amdgcn": str(compiled.asm.get("amdgcn", "")),
}
with open(cfg["out_json"], "w", encoding="utf-8") as f:
    json.dump(out, f)
"""


def _find_uvx() -> Optional[str]:
    for cand in ("/opt/pipx/bin/uvx", shutil.which("uvx")):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


_UNAMBIGUOUS_BOOL_PREFIXES = (
    "is_", "has_", "use_", "enable_", "apply_", "do_", "return_", "store_",
    "need_", "allow_", "skip_", "in_place", "inplace", "save_", "fuse_",
    "causal", "reverse", "head_first",
)
_BOOL_EPS_FLAG_PREFIXES = (
    "is_", "has_", "use_", "enable_", "apply_", "add_", "with_", "div_",
)


def infer_triton_constexpr_default(name: str, default_val: Any = None) -> Any:
    """Infer a realistic offline constexpr default for Triton kernel harvesting (v3.2, B6-safe).

    Priority contract:
      1. Explicit boolean defaults ALWAYS win (`USE_EPS=False` stays `False`).
      2. Explicit non-None defaults (including explicit `eps=0.0`!) are preserved verbatim so
         a real default-config divide-by-zero is never silently masked.
      3. Unambiguous boolean predicate prefixes (`IS_*`, `HAS_*`, `USE_*`, `ENABLE_*`,
         `APPLY_*`, `ADD_EPS`, etc.) default to `False` (never overriding integer sizing
         names like `MAX_SEQLEN`, `MIN_BLOCK`, `SCALE_BLOCK`, `PER_TOKEN_GROUP_SIZE`).
      4. Missing-default epsilon parameters (`eps`, `epsilon`, `*_eps`, `*_epsilon`) default
         to `1e-6`.
      5. Integer tile/block/group sizing heuristics.
    """
    if isinstance(default_val, bool):
        return default_val
    if default_val is not None:
        return default_val

    low = (name or "").lower()
    is_eps_name = low in ("eps", "epsilon") or low.endswith(("_eps", "_epsilon"))
    if any(low.startswith(p) for p in _UNAMBIGUOUS_BOOL_PREFIXES):
        return False
    if is_eps_name and any(low.startswith(p) for p in _BOOL_EPS_FLAG_PREFIXES):
        return False
    if is_eps_name:
        return 1e-6
    if "group" in low:
        return 32
    if "num_stages" in low:
        return 2
    if "num_warps" in low:
        return 4
    if any(k in low for k in ("block", "tile", "chunk", "dim", "size", "hidden", "seqlen")):
        return 64
    return 16


def compile_triton_kernel_offline(
    py_file: str,
    kernel_name: str,
    signature: Dict[str, str],
    constexprs: Optional[Dict[str, Any]] = None,
    backend: str = "cuda",
    arch: Any = 90,
    warp_size: Optional[int] = None,
    timeout_s: int = 120,
) -> OfflineTritonArtifacts:
    """Compile a `@triton.jit` function from `py_file` offline on CPU."""
    ws = warp_size if warp_size is not None else (64 if backend == "hip" else 32)
    consts = dict(constexprs or {})

    # Fast in-process path if triton is available in current Python environment
    try:
        import importlib.util
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource, compile as triton_compile

        spec = importlib.util.spec_from_file_location("_offline_triton_mod", py_file)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fn = getattr(mod, kernel_name)
        arch_arg = int(arch) if (isinstance(arch, str) and arch.isdigit()) else arch
        compiled = triton_compile(
            ASTSource(fn=fn, signature=signature, constexprs=consts),
            target=GPUTarget(backend, arch_arg, ws),
        )
        return OfflineTritonArtifacts(
            kernel_name=kernel_name,
            backend=backend,
            arch=str(arch),
            ttir=str(compiled.asm.get("ttir", "")),
            ttgir=str(compiled.asm.get("ttgir", "")),
            llir=str(compiled.asm.get("llir", "")),
            ptx=str(compiled.asm.get("ptx", "")),
            amdgcn=str(compiled.asm.get("amdgcn", "")),
        )
    except ImportError:
        pass

    # Lightweight subprocess fallback via uvx (keeps core .venv dependency-free)
    uvx = _find_uvx()
    if not uvx:
        raise RuntimeError(
            "triton is not installed in current venv and uvx was not found for offline compilation."
        )

    with tempfile.TemporaryDirectory(prefix="fpcert_triton_off_") as tmpdir:
        out_json = os.path.join(tmpdir, "compiled.json")
        cfg = {
            "py_file": os.path.abspath(py_file),
            "kernel_name": kernel_name,
            "signature": signature,
            "constexprs": consts,
            "backend": backend,
            "arch": arch,
            "warp_size": ws,
            "out_json": out_json,
        }
        proc = subprocess.run(
            [uvx, "--from", "python", "--with", "triton", "--with", "torch", "python", "-c", _SUBPROCESS_DRIVER],
            input=json.dumps(cfg),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Offline Triton compile failed ({proc.returncode}): {proc.stderr[-1500:]}"
            )
        with open(out_json, "r", encoding="utf-8") as f:
            data = json.load(f)

    return OfflineTritonArtifacts(
        kernel_name=kernel_name,
        backend=backend,
        arch=str(arch),
        ttir=data.get("ttir", ""),
        ttgir=data.get("ttgir", ""),
        llir=data.get("llir", ""),
        ptx=data.get("ptx", ""),
        amdgcn=data.get("amdgcn", ""),
    )
