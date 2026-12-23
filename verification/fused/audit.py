"""Audit pinned dispatch and the B200 record, optionally rebuilding all CUDA objects."""
import argparse
import ast
import copy
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess as sp
import tempfile
from check import verify
from prepare import HERE, MODES, NVCC, PINS, generate, negative, require, sources


class Tensor:
    def __init__(self, m=4096, n=2048, contiguous=True):
        self.shape = (m, n)
        self.contiguous = contiguous

    def is_contiguous(self):
        return self.contiguous


def eligible(source, sm):
    # Evaluate only the pinned predicate and its three integer constants with shape stubs.
    tree = ast.parse(source)
    func, = [f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name == "_ws_kernel_eligible"]
    env = {"get_sm_version": lambda: sm, "__builtins__": {}}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("_WS_MIN_N", "_WS_MAX_N", "_WS_M_THRESHOLD"):
                env[name] = ast.literal_eval(node.value)
    for arg in func.args.args:
        arg.annotation = None
    func.returns = None
    exec(compile(ast.Module(body=[func], type_ignores=[]), "<pinned WS gate>", "exec"), env)
    return lambda x, residual: env["_ws_kernel_eligible"](None, x, residual)


def dispatch(s):
    for name in ("fp4_converter.cuh", "ws_layernorm_fp4_traits.cu",
                 "ws_layernorm.cuh", "fusedAddRMSNormQuant.cpp"):
        require(s[name] == s["release_" + name], f"release drift in {name}")
    for prefix in ("", "release_"):
        source = s[prefix + "rms_norm.py"]
        gate = eligible(source, 100)
        require(gate(Tensor(), Tensor()) and not gate(Tensor(), None), "residual")
        for t in (Tensor(4095), Tensor(n=2047), Tensor(n=2050), Tensor(n=16400), Tensor(contiguous=False)):
            require(not gate(t, t), t.shape)
        require(eligible(source, 120)(Tensor(), Tensor()) == bool(prefix), "SM12 gate")
        require("torch.ops.trtllm.fused_add_rms_norm_quant(" in source, "WS binding")
    op = s["fusedAddRMSNormQuant.cpp"]
    require(re.findall(r"^\s+LAUNCH_FUSED_ADD_RMS_NORM_QUANT\((\w+)\);", op, re.M)
            == ["half", "__nv_bfloat16"], "unexpected input type")
    traits = s["ws_layernorm_fp4_traits.cu"]
    require("using FusedOperator = FP4Converter<_InputType>;" in traits
            and "using OutputType = _InputType;" in traits
            and re.findall(r"void invokeWSLayerNorm<GeneralFP4AddBiasResidualPreLayerNormParam<(\w+)>>",
                           traits) == ["half", "__nv_bfloat16"], "converter selection")
    require("16 / sizeof(InputType)" in traits and "static_assert(NUM_THREADS_PER_SF == 2);"
            in s["fp4_converter.cuh"], "pack width constraint")
    print("Release and main gates, wrapper, input types and pack width match.")


def tree_scan(repo):
    exts = ["cu", "cuh", "h", "cpp", "hpp", "cxx", "inl", "cc", "ipp", "hxx", "inc"]
    for key in ["fp4_converter.cuh", "pr_fp4_converter.cuh", "release_fp4_converter.cuh"]:
        rev = PINS[key][0]
        def git(*args):
            return sp.check_output(["git", "-C", repo, *args], text=True).splitlines()
        paths = git("ls-tree", "-r", "--name-only", rev)
        hits = git("grep", "-lE", r"FP4Converter|fp4_converter\.cuh", rev, "--", *["*."+e for e in exts])
        wanted = ["fp4_converter.cuh", "low_latency_layernorm.cuh", "ws_layernorm.cuh", "ws_layernorm_fp4_traits.cu"]
        require(set(hits) == {rev + ":" + PINS[n][1] for n in wanted}, hits)
        print(rev, sum(p.endswith(tuple("." + e for e in exts)) for p in paths), "files, four hits")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--repo", type=Path, help="Local TensorRT-LLM Git checkout containing all three commits")
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    report = json.loads((HERE / "gpu.json").read_text())
    verify(report)
    for key in ("payload", "scales", "sum", "hp", "samples"):
        bad = copy.deepcopy(report)
        bad["pr"]["fp16"][key] = bad["forced"]["bf16"][key] if key != "sum" else "0"*64
        try:
            verify(bad)
        except ValueError as error:
            require(str(error) == f"pr fp16 {key} mismatch", error)
        else:
            raise ValueError(f"accepted corrupted {key}")
    if args.repo:
        tree_scan(args.repo)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        src = sources(args.cache or folder / "inputs")
        dispatch(src)
        generate(src, folder)
        for name, digest in json.loads((HERE / "generated.json").read_text()).items():
            require(sha256((folder / name).read_bytes()).hexdigest() == digest, name)
        if args.compile:
            negative(folder)
            for mode in MODES:
                sp.run([*NVCC, "-c", mode + ".cu", "-o", mode + ".o"], cwd=folder, check=True, timeout=160)
                print("Compiled sm_100a", mode)


if __name__ == "__main__":
    main()
