"""fpcert: Static and symbolic IEEE-754 and microscaling verifier for GPU and CPU IR.

Supports PTX (SM80/SM90/SM100/SM120), Triton MLIR (.ttir/.ttgir), and LLVM IR (.ll),
with Stage A abstract interpretation, optional Stage B Z3 QF_FP/QF_BV + MPFR-200
verification, Stage C Lean 4 + nanoda certificate emission, and register-pressure checks.
"""
from __future__ import annotations

from typing import Any

__version__ = "0.1.0"

from .abstract_interp import (
    AbsVal,
    HazardFinding,
    SpecFlags,
    StageAResult,
    run_stage_a,
)
from .certificate_bundle import (
    ALL_KNOWN_SAFETY_PROPERTIES,
    ALL_SAFETY_PROPERTIES,
    OPTIONAL_SAFETY_PROPERTIES,
    build_certificate_bundle,
    parse_ir_file,
    scan_ir_module,
    verify_orig_vs_patched_ir,
)
from .hw_semantics import (
    APPROX_OPS,
    FORMAT_SPECS,
    HW_SEMANTICS_VERSION,
    SATFINITE_QUIRKS,
)
from .llvm_frontend import parse_llvm_ir, parse_llvm_ir_file
from .numir import (
    NumFlags,
    NumFunction,
    NumModule,
    NumNode,
    NumOp,
    NumType,
    PathGuard,
    extract_cone,
    sha256_text,
    summarize_ops,
)
from .ptx_frontend import parse_ptx, parse_ptx_file
from .register_pressure import (
    analyze_register_pressure,
    is_hot_attention_or_gemm_kernel,
    parse_ptx_declared_registers,
    parse_ptxas_v_output,
)
from .triton_frontend import parse_triton_mlir, parse_triton_mlir_file
from .wheel_ptx_extractor import (
    ExtractedPTXKernel,
    extract_ptx_from_binary,
    extract_ptx_from_cu,
    extract_ptx_from_target,
    find_cuobjdump,
    find_nvcc,
    split_ptx_kernels,
)

_LAZY_EXPORTS = {
    "SMTCheckResult": "smt_encoder",
    "classify_witness_severity": "smt_encoder",
    "eval_concrete_ieee": "smt_encoder",
    "eval_mpfr200": "smt_encoder",
    "float_to_hex": "smt_encoder",
    "hex_to_float": "smt_encoder",
    "verify_cross_backend_equivalence": "smt_encoder",
    "verify_function_all_properties": "smt_encoder",
    "verify_functions_parallel": "smt_encoder",
    "verify_property_smt": "smt_encoder",
    "minimize_witness": "witness_minimizer",
    "CERTIFICATION_SCOPE": "lean_cert_emitter",
    "HARD_PERMITTED_AXIOMS": "lean_cert_emitter",
    "LEAN_MODEL_BINDING_NOTE": "lean_cert_emitter",
    "LeanVerificationOutcome": "lean_cert_emitter",
    "certify_numir_function": "lean_cert_emitter",
    "OfflineTritonArtifacts": "compile_triton_offline",
    "compile_triton_kernel_offline": "compile_triton_offline",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        import importlib

        mod = importlib.import_module(f".{_LAZY_EXPORTS[name]}", __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "__version__",
    "HW_SEMANTICS_VERSION",
    "FORMAT_SPECS",
    "SATFINITE_QUIRKS",
    "APPROX_OPS",
    "NumFlags",
    "NumFunction",
    "NumModule",
    "NumNode",
    "NumOp",
    "NumType",
    "PathGuard",
    "extract_cone",
    "sha256_text",
    "summarize_ops",
    "parse_ptx",
    "parse_ptx_file",
    "parse_triton_mlir",
    "parse_triton_mlir_file",
    "parse_llvm_ir",
    "parse_llvm_ir_file",
    "ExtractedPTXKernel",
    "extract_ptx_from_binary",
    "extract_ptx_from_cu",
    "extract_ptx_from_target",
    "find_cuobjdump",
    "find_nvcc",
    "split_ptx_kernels",
    "AbsVal",
    "HazardFinding",
    "SpecFlags",
    "StageAResult",
    "run_stage_a",
    "analyze_register_pressure",
    "is_hot_attention_or_gemm_kernel",
    "parse_ptx_declared_registers",
    "parse_ptxas_v_output",
    "ALL_SAFETY_PROPERTIES",
    "OPTIONAL_SAFETY_PROPERTIES",
    "ALL_KNOWN_SAFETY_PROPERTIES",
    "parse_ir_file",
    "scan_ir_module",
    "verify_orig_vs_patched_ir",
    "build_certificate_bundle",
    *_LAZY_EXPORTS.keys(),
]
