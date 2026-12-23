"""Recompile the pinned JIT functions for sm_120 on Linux without a GPU or Torch."""
from pathlib import Path
import tempfile

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from gpu import get_module, normalize, PINS, require

HERE = Path(__file__).resolve().parent
require(triton.__version__ == "3.3.1", "Use the same compiler as the recorded run")
with tempfile.TemporaryDirectory() as td:
    for name in PINS:
        fn = get_module(name, Path(td), None, kernel_only=True)._hash_topk_triton_kernel
        signature = dict(zip(fn.arg_names, ["*fp32", "*i64", "*i32", "*fp32", "*i32",
                                            "constexpr", "constexpr", "constexpr", "fp32", "constexpr"],
                             strict=True))
        attrs = {(i,): [["tt.divisibility", 16]] for i in range(5)}
        constants = {n: 8 for n in ("num_routed_experts", "topk_routed", "topk_fused", "BLOCK_K")}
        src = ASTSource(fn, signature, constexprs=constants, attrs=attrs)
        kernel = triton.compile(src, target=GPUTarget("cuda", 120, 32), options={"num_warps": 1})
        expected = (HERE / (name + ".ttir")).read_bytes()
        actual = normalize(kernel.asm["ttir"])
        if actual != expected:
            from difflib import unified_diff
            print("".join(unified_diff(expected.decode().splitlines(True), actual.decode().splitlines(True))))
            raise RuntimeError(f"{name} TTIR differs from recorded launch")
        print(name, "TTIR matches the captured launch")
