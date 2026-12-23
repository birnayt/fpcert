"""Stage C: Automatic Lean 4 Structural Model Certificate Emitter + Real `nanoda_bin` Verifier (v3.0).

After Stage B Z3 (`QF_FP`/`QF_BV`) proves `UNSAT` on a `NumFunction` cone, Stage C verifies
that EVERY hazardous operation in the function satisfies strict def-use guard invariants,
extracts exact IR guard parameters (guard kind, bitwidth, mask/clamp bounds, exact binary
rational floor constant), emits standalone modular Lean 4 theorems over the extracted guarded
arithmetic model (importing `lean/microscaling/`, zero Mathlib, zero `sorry`,
zero `native_decide`, zero `Lean.ofReduceBool`), audits axioms via `Lean.collectAxioms`,
exports via `lean4export`, and verifies independently with the real `nanoda_bin` external
kernel checker.

Honest scope disclosure (`Z3_IR_UNSAT_PLUS_LEAN4_STRUCTURAL_MODEL_THEOREMS`):
  - The IR-level soundness gate is Stage B Z3 (`UNSAT`) + the Python structural def-use check.
  - Lean 4 + `nanoda_bin` independently certify the arithmetic safety theorems for the
    extracted guarded model and exact extracted parameters; Lean does not parse raw PTX/LLVM IR.

Zero-trust invariants:
  1. Fails closed (`REFUSED_IR_NOT_SAFE`) if Stage B Z3 does NOT return `UNSAT` on the IR.
  2. Fails closed (`UNSUPPORTED_CONE_FAMILY`) if ANY hazardous op in the IR lacks a verified
     def-use guard — never emits certificates for partially guarded kernels.
  3. NEVER mocks `lean`, `lake`, `lean4export`, or `nanoda_bin`.
  4. Hard-caps permitted axioms to `{"propext", "Classical.choice", "Quot.sound"}`.
  5. Sanitizes all attacker-controlled IR identifiers before interpolation into Lean comments
     or output file paths.
  6. Never modifies any pinned v1 `.lean` file or `lean/lake-manifest.json`.
"""
from __future__ import annotations

import fractions
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from .numir import NumFunction, NumNode, NumOp, NumType
from .smt_encoder import SMTCheckResult, verify_property_smt


HARD_PERMITTED_AXIOMS: FrozenSet[str] = frozenset({"propext", "Classical.choice", "Quot.sound"})
CERTIFICATION_SCOPE = "Z3_IR_UNSAT_PLUS_LEAN4_STRUCTURAL_MODEL_THEOREMS"
LEAN_MODEL_BINDING_NOTE = (
    "Stage B Z3 (QF_FP/QF_BV) verifies UNSAT over the full extracted NumIR SSA graph. "
    "Stage C verifies strict def-use guard coverage over every hazardous op in the function, "
    "extracts exact guard parameters, and emits standalone Lean 4 theorems over the extracted "
    "guarded arithmetic model checked by Lean.collectAxioms + lean4export + nanoda_bin. "
    "The IR-to-model soundness gate is Stage B Z3 plus the structural def-use extractor; "
    "Lean does not parse raw PTX/LLVM IR directly."
)
def _resolve_lean_root() -> Path:
    env_root = os.environ.get("FPCERT_LEAN_ROOT")
    if env_root:
        return Path(env_root).resolve()
    cand = Path(__file__).resolve().parents[2] / "lean"
    if (cand / "microscaling.lean").is_file():
        return cand
    cwd_cand = Path.cwd() / "lean"
    if (cwd_cand / "microscaling.lean").is_file():
        return cwd_cand
    return cand

MICROSCALING_ROOT = _resolve_lean_root()

_AXIOM_AUDIT_LEAN = r"""
import Lean

open Lean

private def parseName (s : String) : Name :=
  s.splitOn "." |>.foldl (fun acc part => Name.str acc part) Name.anonymous

def main (args : List String) : IO UInt32 := do
  if args.length < 2 then
    IO.eprintln "Usage: axiom_audit <modName> <thm1,thm2,...>"
    return 2
  let modName := parseName args[0]!
  let thmNames := (args[1]!.splitOn ",").filter (fun s => !s.isEmpty)
  initSearchPath (← findSysroot)
  let env ← importModules #[{ module := modName }] {}
  let mut bad := false
  for thmStr in thmNames do
    let nm := parseName thmStr
    match env.find? nm with
    | none =>
      IO.println s!"MISSING:{thmStr}"
      bad := true
    | some info =>
      match info with
      | .thmInfo _ =>
        let act : CoreM (Array Name) := Lean.collectAxioms nm
        let (axs, _) ← act.toIO
          { fileName := "<axiom_audit>", fileMap := default }
          { env := env }
        let axStrs := axs.toList.map (fun a => a.toString)
        IO.println s!"AXIOMS:{thmStr}:{String.intercalate "," axStrs}"
      | _ =>
        IO.println s!"NOT_THEOREM:{thmStr}"
        bad := true
  return if bad then 1 else 0
"""


@dataclass(frozen=True)
class EmittedLeanCert:
    family: str
    function_name: str
    ir_sha256: str
    property_name: str
    module_name: str
    lean_source: str
    lean_sha256: str
    theorem_names: Tuple[str, ...]
    extracted_params: Dict[str, Any] = field(default_factory=dict)
    certification_scope: str = CERTIFICATION_SCOPE


@dataclass(frozen=True)
class LeanVerificationOutcome:
    verified: bool
    status: str
    family: str
    function_name: str
    property_name: str
    ir_sha256: str
    lean_sha256: str
    module_name: str
    theorem_names: Tuple[str, ...]
    axioms_by_theorem: Dict[str, List[str]]
    nanoda_checked_declarations: int
    nanoda_stdout: str
    elapsed_ms: float
    lean_source: str
    error: Optional[str] = None
    extracted_params: Dict[str, Any] = field(default_factory=dict)
    certification_scope: str = CERTIFICATION_SCOPE
    lean_model_binding_note: str = LEAN_MODEL_BINDING_NOTE

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verified": self.verified,
            "status": self.status,
            "certification_scope": self.certification_scope,
            "lean_model_binding_note": self.lean_model_binding_note,
            "family": self.family,
            "function_name": self.function_name,
            "property_name": self.property_name,
            "ir_sha256": self.ir_sha256,
            "lean_sha256": self.lean_sha256,
            "module_name": self.module_name,
            "theorem_names": list(self.theorem_names),
            "axioms_by_theorem": self.axioms_by_theorem,
            "nanoda_checked_declarations": self.nanoda_checked_declarations,
            "nanoda_stdout": self.nanoda_stdout,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "error": self.error,
            "extracted_params": self.extracted_params,
        }


def _find_lean_env() -> Dict[str, str]:
    env = dict(os.environ)
    elan_bin = os.path.expanduser("~/.elan/bin")
    local_bin = os.path.expanduser("~/.local/bin")
    extra = [p for p in (elan_bin, local_bin) if os.path.isdir(p)]
    if extra:
        env["PATH"] = ":".join(extra) + ":" + env.get("PATH", "")
    return env


def find_nanoda_bin() -> Optional[str]:
    env = _find_lean_env()
    p = shutil.which("nanoda_bin", path=env["PATH"])
    if p:
        return p
    for cand in (
        os.path.expanduser("~/.local/bin/nanoda_bin"),
        "/usr/local/bin/nanoda_bin",
    ):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _sanitize_ident(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", str(name))
    if not cleaned or cleaned[0].isdigit():
        cleaned = "K_" + cleaned
    return cleaned[:48]


def _sanitize_doc_text(text: str, max_len: int = 96) -> str:
    """Sanitize attacker-controlled IR names/triples before embedding in Lean doc comments.

    Strips comment delimiters (`/-`, `-/`), newlines, control chars, and backticks so an
    adversarial LLVM/PTX name cannot break out of a Lean comment block or inject code.
    """
    s = str(text)
    s = s.replace("/-", "_").replace("-/", "_").replace("--", "_")
    s = re.sub(r"[\r\n\t`\\\x00-\x1f\x7f]", "_", s)
    s = re.sub(r"[^A-Za-z0-9_.:/@+()\[\] -]", "_", s)
    return s[:max_len]


def _float_to_pos_rational(val: float) -> Tuple[int, int]:
    """Convert a positive finite IEEE float to its EXACT positive binary rational `(p, q)`.

    Never approximates via `limit_denominator` or decimal fallback: `fractions.Fraction(float(val))`
    gives the exact `m / 2^k` value represented by the IEEE float.
    """
    fv = float(val)
    if not math.isfinite(fv) or fv <= 0.0:
        raise ValueError(f"Expected strictly positive finite float, got {val!r}")
    frac = fractions.Fraction(fv)
    return int(frac.numerator), int(frac.denominator)


def _build_uses_map(fn: NumFunction) -> Dict[str, List[NumNode]]:
    uses: Dict[str, List[NumNode]] = {n.id: [] for n in fn.nodes}
    for n in fn.nodes:
        for a in n.args:
            uses.setdefault(a, []).append(n)
    return uses


def _const_float(node: Optional[NumNode]) -> Optional[float]:
    if node is None or node.op != NumOp.CONST:
        return None
    if node.const_val is not None:
        return float(node.const_val)
    if node.const_int is not None:
        return float(node.const_int)
    return None


def _const_int(node: Optional[NumNode]) -> Optional[int]:
    if node is None or node.op != NumOp.CONST:
        return None
    if node.const_int is not None:
        return int(node.const_int)
    return None


def _is_zero_const(node: Optional[NumNode]) -> bool:
    v = _const_float(node)
    return v is not None and math.isfinite(v) and v == 0.0


def _is_nonzero_finite_const(node: Optional[NumNode]) -> bool:
    v = _const_float(node)
    return v is not None and math.isfinite(v) and v != 0.0


def _is_provably_nonneg(node_id: str, nmap: Dict[str, NumNode], depth: int = 0) -> bool:
    """Return True only when the SSA value is structurally guaranteed >= 0 (if finite)."""
    if depth > 12:
        return False
    node = nmap.get(node_id)
    if node is None:
        return False
    if node.op == NumOp.CONST:
        v = _const_float(node)
        return v is not None and math.isfinite(v) and v >= 0.0
    if node.op in (NumOp.ABS, NumOp.SQRT, NumOp.EXP, NumOp.EXP2):
        return True
    if node.op == NumOp.MUL and len(node.args) >= 2:
        if node.args[0] == node.args[1]:
            return True
        return _is_provably_nonneg(node.args[0], nmap, depth + 1) and _is_provably_nonneg(node.args[1], nmap, depth + 1)
    if node.op == NumOp.ADD and len(node.args) >= 2:
        return _is_provably_nonneg(node.args[0], nmap, depth + 1) and _is_provably_nonneg(node.args[1], nmap, depth + 1)
    if node.op == NumOp.MAX and len(node.args) >= 2:
        return _is_provably_nonneg(node.args[0], nmap, depth + 1) or _is_provably_nonneg(node.args[1], nmap, depth + 1)
    if node.op in (NumOp.CAST, NumOp.SAT_CAST) and len(node.args) >= 1:
        return _is_provably_nonneg(node.args[0], nmap, depth + 1)
    return False


def _is_provably_bounded_nonzero(
    node_id: str,
    nmap: Dict[str, NumNode],
    input_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    depth: int = 0,
) -> bool:
    """Return True iff `node_id` is structurally guaranteed finite and strictly nonzero."""
    if depth > 6:
        return False
    node = nmap.get(node_id)
    if node is None:
        return False
    if node.op == NumOp.CONST:
        return _is_nonzero_finite_const(node)
    if input_bounds and node_id in input_bounds:
        lo, hi = input_bounds[node_id]
        if math.isfinite(lo) and math.isfinite(hi) and (lo > 0.0 or hi < 0.0):
            return True
    if node.op == NumOp.INPUT and node.dtype == NumType.E8M0:
        return True
    if node.op in (NumOp.RCP, NumOp.ABS, NumOp.NEG, NumOp.SQRT) and len(node.args) >= 1:
        return _is_provably_bounded_nonzero(node.args[0], nmap, input_bounds, depth + 1)
    if node.op == NumOp.MUL and len(node.args) >= 2:
        return (
            _is_provably_bounded_nonzero(node.args[0], nmap, input_bounds, depth + 1)
            and _is_provably_bounded_nonzero(node.args[1], nmap, input_bounds, depth + 1)
        )
    return False


def _equivalent_nonzero_sources(
    node_id: str,
    nmap: Dict[str, NumNode],
    input_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    depth: int = 0,
) -> Set[str]:
    """Collect SSA IDs that are nonzero iff `node_id` is nonzero (e.g. `s`, `s * bounded_nonzero`, `cast(s)`)."""
    out: Set[str] = {node_id}
    if depth > 6:
        return out
    node = nmap.get(node_id)
    if node is None:
        return out
    if node.op == NumOp.MUL and len(node.args) >= 2:
        a0, a1 = node.args[0], node.args[1]
        if _is_provably_bounded_nonzero(a0, nmap, input_bounds):
            out |= _equivalent_nonzero_sources(a1, nmap, input_bounds, depth + 1)
        if _is_provably_bounded_nonzero(a1, nmap, input_bounds):
            out |= _equivalent_nonzero_sources(a0, nmap, input_bounds, depth + 1)
    elif node.op in (NumOp.SQRT, NumOp.ABS, NumOp.NEG) and len(node.args) >= 1:
        out |= _equivalent_nonzero_sources(node.args[0], nmap, input_bounds, depth + 1)
    elif node.op in (NumOp.CAST, NumOp.SAT_CAST) and len(node.args) >= 1:
        # Widening casts preserve non-zeroness; narrowing casts can underflow to 0 so do NOT climb past narrowing!
        src = nmap.get(node.args[0])
        if src is not None and src.dtype.bitwidth <= node.dtype.bitwidth and src.dtype.is_float and node.dtype.is_float:
            out |= _equivalent_nonzero_sources(node.args[0], nmap, input_bounds, depth + 1)
    return out


def _cond_implies_nonzero(cond_node: Optional[NumNode], target_sources: Set[str], expected: bool, nmap: Dict[str, NumNode]) -> bool:
    """Return True iff `cond_node == expected` implies some ID in `target_sources` is != 0."""
    if cond_node is None or len(cond_node.args) < 2:
        return False
    lhs, rhs = cond_node.args[0], cond_node.args[1]
    lhs_n, rhs_n = nmap.get(lhs), nmap.get(rhs)
    op = cond_node.op

    # Normalize so target is on left and zero-const is on right
    if lhs in target_sources and _is_zero_const(rhs_n):
        t_op = op
    elif rhs in target_sources and _is_zero_const(lhs_n):
        flip = {
            NumOp.CMP_EQ: NumOp.CMP_EQ,
            NumOp.CMP_NE: NumOp.CMP_NE,
            NumOp.CMP_LT: NumOp.CMP_GT,
            NumOp.CMP_LE: NumOp.CMP_GE,
            NumOp.CMP_GT: NumOp.CMP_LT,
            NumOp.CMP_GE: NumOp.CMP_LE,
        }
        t_op = flip.get(op)
        if t_op is None:
            return False
    else:
        return False

    if expected:
        return t_op in (NumOp.CMP_NE, NumOp.CMP_GT, NumOp.CMP_LT)
    else:
        return t_op in (NumOp.CMP_EQ, NumOp.CMP_LE, NumOp.CMP_GE)


def _extract_positive_floor_for_den(den_id: str, nmap: Dict[str, NumNode], depth: int = 0) -> Optional[Dict[str, Any]]:
    """Verify that THIS SPECIFIC divisor `den_id` is strictly floored by a positive constant `eps > 0`."""
    if depth > 6:
        return None
    node = nmap.get(den_id)
    if node is None:
        return None
    if node.op in (NumOp.SQRT, NumOp.SPLAT) and len(node.args) >= 1:
        return _extract_positive_floor_for_den(node.args[0], nmap, depth + 1)
    if node.op == NumOp.MUL and len(node.args) >= 2:
        # GAP-08 / N4: Propagate strict positive floor through `max(x, eps) * pos_const`
        # ONLY when the product stays strictly >= F32 FLT_MIN (1.17549435e-38) so FTZ cannot flush it to 0.0!
        a0, a1 = node.args[0], node.args[1]
        for const_id, var_id in ((a0, a1), (a1, a0)):
            c = _const_float(nmap.get(const_id))
            if c is not None and math.isfinite(c) and c > 0.0:
                inner = _extract_positive_floor_for_den(var_id, nmap, depth + 1)
                if inner is not None:
                    eff_f = inner["eps_float"] * c
                    if math.isfinite(eff_f) and eff_f >= 1.1754943508222875e-38:
                        pc, qc = _float_to_pos_rational(c)
                        p_eff = int(inner["eps_num"]) * pc
                        q_eff = int(inner["eps_den"]) * qc
                        g = math.gcd(p_eff, q_eff)
                        p_eff //= g
                        q_eff //= g
                        return {
                            "floor_mode": "SCALED_MAX_FLOOR" if inner["floor_mode"] in ("MAX_FLOOR", "SCALED_MAX_FLOOR") else inner["floor_mode"],
                            "eps_float": eff_f,
                            "eps_num": p_eff,
                            "eps_den": q_eff,
                            "inner_eps_float": inner["eps_float"],
                            "inner_eps_num": int(inner["eps_num"]),
                            "inner_eps_den": int(inner["eps_den"]),
                            "scale_float": c,
                            "scale_num": pc,
                            "scale_den": qc,
                            "floor_node_id": node.id,
                            "scaled_from_node_id": inner["floor_node_id"],
                        }
        return None
    if node.op == NumOp.CONST:
        v = _const_float(node)
        if v is not None and math.isfinite(v) and abs(v) > 0.0:
            p, q = _float_to_pos_rational(abs(v))
            return {"floor_mode": "CONST_NONZERO", "eps_float": abs(v), "eps_num": p, "eps_den": q, "floor_node_id": node.id}
        return None
    if node.op == NumOp.MAX and len(node.args) >= 2:
        # N4: `maximumf` (`propagate_nan=True`) turns `max(NaN, eps)` into `NaN`; only non-NaN-propagating
        # IEEE `maxnum` (`not propagate_nan`) unconditionally guarantees a positive floor.
        if node.flags.propagate_nan:
            return None
        for i, a_id in enumerate(node.args[:2]):
            v = _const_float(nmap.get(a_id))
            if v is not None and math.isfinite(v) and v > 0.0:
                p, q = _float_to_pos_rational(v)
                return {
                    "floor_mode": "MAX_FLOOR",
                    "eps_float": v,
                    "eps_num": p,
                    "eps_den": q,
                    "floor_node_id": node.id,
                }
        return None
    if node.op == NumOp.ADD and len(node.args) >= 2:
        a0, a1 = node.args[0], node.args[1]
        v0 = _const_float(nmap.get(a0))
        v1 = _const_float(nmap.get(a1))
        # MUST prove the other operand is nonnegative! Signed `x + eps` is REJECTED (x = -eps -> 0).
        if v0 is not None and math.isfinite(v0) and v0 > 0.0 and _is_provably_nonneg(a1, nmap):
            p, q = _float_to_pos_rational(v0)
            return {
                "floor_mode": "ADD_NONNEG_FLOOR",
                "eps_float": v0,
                "eps_num": p,
                "eps_den": q,
                "floor_node_id": node.id,
            }
        if v1 is not None and math.isfinite(v1) and v1 > 0.0 and _is_provably_nonneg(a0, nmap):
            p, q = _float_to_pos_rational(v1)
            return {
                "floor_mode": "ADD_NONNEG_FLOOR",
                "eps_float": v1,
                "eps_num": p,
                "eps_den": q,
                "floor_node_id": node.id,
            }
        return None
    return None


def _is_op_zero_guarded(
    op_node: NumNode,
    den_id: str,
    fn: NumFunction,
    nmap: Dict[str, NumNode],
    uses_map: Dict[str, List[NumNode]],
    input_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Optional[str]:
    """Verify THIS SPECIFIC `RCP`/`DIV`/`RSQRT` node is def-use guarded against `den == 0`."""
    if _is_provably_bounded_nonzero(den_id, nmap, input_bounds):
        return "BOUNDED_NONZERO_INPUT"

    target_sources = _equivalent_nonzero_sources(den_id, nmap, input_bounds)
    out_set = set(fn.outputs)

    # 1. Path predicate directly dominating `op_node` proves `den != 0`
    for pred in op_node.path_preds:
        cnode = nmap.get(pred.pred_id)
        if _cond_implies_nonzero(cnode, target_sources, pred.expected_truth, nmap):
            return "PATH_PRED_GUARD"

    # 2. Divisor itself is `SELECT(den_zero_cond, nonzero_const, s)` (pre-guarded divisor)
    den_node = nmap.get(den_id)
    if den_node is not None and den_node.op == NumOp.SELECT and len(den_node.args) >= 3:
        cnode = nmap.get(den_node.args[0])
        t_id, f_id = den_node.args[1], den_node.args[2]
        t_srcs = _equivalent_nonzero_sources(t_id, nmap, input_bounds)
        f_srcs = _equivalent_nonzero_sources(f_id, nmap, input_bounds)
        if _cond_implies_nonzero(cnode, t_srcs, True, nmap) and _is_nonzero_finite_const(nmap.get(f_id)):
            return "PRE_DIV_SELECT_GUARD"
        if _cond_implies_nonzero(cnode, f_srcs, False, nmap) and _is_nonzero_finite_const(nmap.get(t_id)):
            return "PRE_DIV_SELECT_GUARD"

    # 3. EVERY consumer of `op_node` (and `op_node` itself must NOT escape directly as an output!)
    #    is a `SELECT` whose condition checks `den != 0` and only picks the `op_node` arm when nonzero.
    if op_node.id in out_set:
        return None
    consumers = uses_map.get(op_node.id, [])
    if not consumers:
        return None
    for cons in consumers:
        if cons.op != NumOp.SELECT or len(cons.args) < 3:
            return None
        cnode = nmap.get(cons.args[0])
        t_id, f_id = cons.args[1], cons.args[2]
        if t_id == op_node.id and f_id != op_node.id:
            if not _cond_implies_nonzero(cnode, target_sources, True, nmap):
                return None
        elif f_id == op_node.id and t_id != op_node.id:
            if not _cond_implies_nonzero(cnode, target_sources, False, nmap):
                return None
        else:
            return None
    return "ALL_USES_SELECT_GUARD"


def _extract_single_shift_guard(node: NumNode, nmap: Dict[str, NumNode]) -> Optional[Dict[str, Any]]:
    """Extract a verified structural bound for ONE shift node (`AND_MASK` or `CLAMP_BOUNDS`)."""
    bw = node.dtype.bitwidth
    if bw not in (8, 16, 32, 64) or len(node.args) < 2:
        return None
    sh_id = node.args[1]
    sh_node = nmap.get(sh_id)
    if sh_node is None:
        return None

    # Pattern 0: Constant shift amount in `[0, bw - 1]`
    c_sh = _const_int(sh_node)
    if c_sh is not None and 0 <= c_sh < bw:
        return {
            "kind": "CLAMP_BOUNDS",
            "bitwidth": bw,
            "lo": c_sh,
            "hi": c_sh,
            "shift_op": node.op.value,
            "node_id": node.id,
        }

    # Pattern 1: Bitwise AND mask `(raw & M)` with `0 <= M < bw`
    if sh_node.op == NumOp.AND and len(sh_node.args) >= 2:
        for a_id in sh_node.args[:2]:
            mask = _const_int(nmap.get(a_id))
            if mask is not None and 0 <= mask < bw:
                return {
                    "kind": "AND_MASK",
                    "bitwidth": bw,
                    "mask": mask,
                    "shift_op": node.op.value,
                    "node_id": node.id,
                }

    # Pattern 2: Strict compositional clamp bounds (only valid MIN/MAX or verified clamp SELECT!)
    def _derive_bounds(nid: str, depth: int = 0) -> Tuple[Optional[int], Optional[int]]:
        if depth > 8:
            return None, None
        cur = nmap.get(nid)
        if cur is None:
            return None, None
        ci = _const_int(cur)
        if ci is not None:
            return ci, ci
        if cur.op == NumOp.AND and len(cur.args) >= 2:
            for a_id in cur.args[:2]:
                m = _const_int(nmap.get(a_id))
                if m is not None and m >= 0:
                    return 0, m
            return None, None
        if cur.op == NumOp.MAX and len(cur.args) >= 2:
            lo0, hi0 = _derive_bounds(cur.args[0], depth + 1)
            lo1, hi1 = _derive_bounds(cur.args[1], depth + 1)
            lo = max(x for x in (lo0, lo1) if x is not None) if (lo0 is not None or lo1 is not None) else None
            hi = max(hi0, hi1) if (hi0 is not None and hi1 is not None) else None
            return lo, hi
        if cur.op == NumOp.MIN and len(cur.args) >= 2:
            lo0, hi0 = _derive_bounds(cur.args[0], depth + 1)
            lo1, hi1 = _derive_bounds(cur.args[1], depth + 1)
            lo = min(lo0, lo1) if (lo0 is not None and lo1 is not None) else None
            hi = min(x for x in (hi0, hi1) if x is not None) if (hi0 is not None or hi1 is not None) else None
            return lo, hi
        if cur.op == NumOp.SELECT and len(cur.args) >= 3:
            # Verify exact clamp SELECT structure:
            #   SELECT(v < c, c, v) or SELECT(v <= c, c, v) -> lower bound c
            #   SELECT(v > c, c, v) or SELECT(v >= c, c, v) -> upper bound c
            #   and mirror forms SELECT(v >= c, v, c) etc.
            cond = nmap.get(cur.args[0])
            t_id, f_id = cur.args[1], cur.args[2]
            if cond is None or len(cond.args) < 2:
                return None, None
            cl, cr = cond.args[0], cond.args[1]
            c_rhs = _const_int(nmap.get(cr))
            c_lhs = _const_int(nmap.get(cl))
            # Normalize comparison to `var <op> const_val`
            if c_rhs is not None:
                var_id, cval, cop = cl, c_rhs, cond.op
            elif c_lhs is not None:
                flip = {
                    NumOp.CMP_LT: NumOp.CMP_GT,
                    NumOp.CMP_LE: NumOp.CMP_GE,
                    NumOp.CMP_GT: NumOp.CMP_LT,
                    NumOp.CMP_GE: NumOp.CMP_LE,
                }
                if cond.op not in flip:
                    return None, None
                var_id, cval, cop = cr, c_lhs, flip[cond.op]
            else:
                return None, None

            t_const = _const_int(nmap.get(t_id))
            f_const = _const_int(nmap.get(f_id))
            v_lo, v_hi = _derive_bounds(var_id, depth + 1)

            # Lower-clamp: picks cval when var < cval (or <=), picks var otherwise
            if (cop in (NumOp.CMP_LT, NumOp.CMP_LE) and t_const == cval and f_id == var_id) or (
                cop in (NumOp.CMP_GE, NumOp.CMP_GT) and f_const == cval and t_id == var_id
            ):
                new_lo = max(v_lo, cval) if v_lo is not None else cval
                new_hi = max(v_hi, cval) if v_hi is not None else None
                return new_lo, new_hi

            # Upper-clamp: picks cval when var > cval (or >=), picks var otherwise
            if (cop in (NumOp.CMP_GT, NumOp.CMP_GE) and t_const == cval and f_id == var_id) or (
                cop in (NumOp.CMP_LE, NumOp.CMP_LT) and f_const == cval and t_id == var_id
            ):
                new_lo = min(v_lo, cval) if v_lo is not None else None
                new_hi = min(v_hi, cval) if v_hi is not None else cval
                return new_lo, new_hi

            return None, None
        return None, None

    lo_b, hi_b = _derive_bounds(sh_id)
    if lo_b is not None and hi_b is not None and 0 <= lo_b <= hi_b < bw:
        return {
            "kind": "CLAMP_BOUNDS",
            "bitwidth": bw,
            "lo": lo_b,
            "hi": hi_b,
            "shift_op": node.op.value,
            "node_id": node.id,
        }
    return None


def _detect_shift_guard(fn: NumFunction) -> Optional[Dict[str, Any]]:
    """Inspect ALL shift SSA nodes; certify ONLY if EVERY shift in `fn` is structurally bounded."""
    nmap = fn.node_map()
    shift_nodes = [n for n in fn.nodes if n.op in (NumOp.SHL, NumOp.LSHR, NumOp.ASHR)]
    if not shift_nodes:
        return None
    extracted: List[Dict[str, Any]] = []
    for sn in shift_nodes:
        info = _extract_single_shift_guard(sn, nmap)
        if info is None:
            return None  # Fail closed: at least one shift is NOT structurally bounded!
        extracted.append(info)
    # Require uniform guard kind/params across shifts or take primary + report all checked_shifts
    primary = dict(extracted[0])
    primary["checked_shifts"] = extracted
    return primary


def _detect_all_rcp_div_guards(
    fn: NumFunction,
    input_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Optional[Dict[str, Any]]:
    """Verify that EVERY `RCP`/`DIV`/`RSQRT` in `fn` has a concrete def-use zero/floor guard."""
    nmap = fn.node_map()
    uses_map = _build_uses_map(fn)
    ops = [n for n in fn.nodes if n.op in (NumOp.RCP, NumOp.DIV, NumOp.RSQRT)]
    if not ops:
        return None

    checked_ops: List[Dict[str, Any]] = []
    floor_infos: List[Dict[str, Any]] = []
    zero_guards: List[Dict[str, Any]] = []

    for op_node in ops:
        if op_node.op == NumOp.DIV:
            if len(op_node.args) < 2:
                return None
            den_id = op_node.args[1]
        else:
            if len(op_node.args) < 1:
                return None
            den_id = op_node.args[0]

        fl = _extract_positive_floor_for_den(den_id, nmap)
        if fl is not None:
            entry = {"node_id": op_node.id, "op": op_node.op.value, "den_id": den_id, "guard": fl["floor_mode"], **fl}
            checked_ops.append(entry)
            floor_infos.append(entry)
            continue

        zg = _is_op_zero_guarded(op_node, den_id, fn, nmap, uses_map, input_bounds=input_bounds)
        if zg is not None:
            entry = {"node_id": op_node.id, "op": op_node.op.value, "den_id": den_id, "guard": zg}
            checked_ops.append(entry)
            zero_guards.append(entry)
            continue

        # Fail closed: at least one RCP/DIV/RSQRT in the function is NOT def-use guarded!
        return None

    return {
        "checked_ops": checked_ops,
        "floor_ops": floor_infos,
        "zero_guarded_ops": zero_guards,
    }


def _detect_nvfp4_guarded_converter(
    fn: NumFunction,
    input_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Optional[Dict[str, Any]]:
    has_e2m1 = any(
        n.op in (NumOp.SAT_CAST, NumOp.CAST) and (n.target_dtype == NumType.FP4_E2M1)
        for n in fn.nodes
    )
    if not has_e2m1:
        return None
    guard_info = _detect_all_rcp_div_guards(fn, input_bounds=input_bounds)
    if guard_info is None:
        return None
    has_fp8_scale = any(
        n.op in (NumOp.SAT_CAST, NumOp.CAST) and (n.target_dtype in (NumType.FP8_E4M3FN, NumType.FP8_E4M3FNUZ))
        for n in fn.nodes
    )
    return {
        "has_fp8_scale": has_fp8_scale,
        "backend": fn.backend,
        "arch": fn.target_arch,
        "checked_ops": guard_info["checked_ops"],
    }


def _detect_guarded_rcp_or_div(
    fn: NumFunction,
    input_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Optional[Dict[str, Any]]:
    guard_info = _detect_all_rcp_div_guards(fn, input_bounds=input_bounds)
    if guard_info is None:
        return None
    if guard_info["floor_ops"] and not guard_info["zero_guarded_ops"]:
        # All divisions are floored; pick the tightest (minimum) positive floor constant!
        min_fl = min(guard_info["floor_ops"], key=lambda e: fractions.Fraction(e["eps_num"], e["eps_den"]))
        res: Dict[str, Any] = {
            "guard_kind": "POSITIVE_FLOOR",
            "floor_mode": min_fl["floor_mode"],
            "eps_float": min_fl["eps_float"],
            "eps_num": min_fl["eps_num"],
            "eps_den": min_fl["eps_den"],
            "node_id": min_fl["node_id"],
            "checked_ops": guard_info["checked_ops"],
        }
        for extra_k in ("inner_eps_float", "inner_eps_num", "inner_eps_den", "scale_float", "scale_num", "scale_den"):
            if extra_k in min_fl:
                res[extra_k] = min_fl[extra_k]
        return res
    return {
        "guard_kind": "ZERO_SELECT_OR_BRANCH",
        "backend": fn.backend,
        "arch": fn.target_arch,
        "checked_ops": guard_info["checked_ops"],
    }


def translate_numir_cone_to_lean(
    fn: NumFunction,
    property_name: str,
    module_name: Optional[str] = None,
    input_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
) -> EmittedLeanCert:
    """Emit standalone Lean 4 structural model theorems for a verified `UNSAT` `NumFunction` cone."""
    ir_hash = fn.canonical_sha256()
    mod_name = module_name or f"AutoCert_{_sanitize_ident(fn.name)}_{ir_hash[:8]}"
    ns = f"FpCert.{mod_name}"
    safe_fn_name = _sanitize_doc_text(fn.name)
    safe_backend = _sanitize_doc_text(fn.backend)
    safe_arch = _sanitize_doc_text(fn.target_arch)
    safe_prop = _sanitize_doc_text(property_name)

    # 1. NVFP4 guarded scale + E2M1 converter family
    nvfp4_info = _detect_nvfp4_guarded_converter(fn, input_bounds=input_bounds)
    if nvfp4_info is not None and property_name in ("NO_SILENT_SATURATION_CORRUPTION", "NO_UNEXPECTED_NAN", "NO_ZERO_DIV_OR_RCP_INF"):
        src = f"""import microscaling.Blocks
import microscaling.E2M1
import microscaling.FP8
import microscaling.Q

/-!
# fpcert Structural Model Certificate
- Scope: `{CERTIFICATION_SCOPE}`
- Target Kernel: `{safe_fn_name}` (`{safe_backend}` / `{safe_arch}`)
- NumIR Canonical SHA-256: `{ir_hash}`
- Verified Property: `{safe_prop}`
- Family: `GUARDED_NVFP4_SCALE_CONVERTER` (all {len(nvfp4_info["checked_ops"])} rcp/div ops def-use guarded)
- Note: Stage B Z3 verifies UNSAT over the full NumIR SSA graph; this Lean 4 module
  independently certifies the extracted guarded arithmetic model via `nanoda_bin`.
- Axioms policy: standard Lean 4 core only (`propext`, `Classical.choice`, `Quot.sound`);
  zero `sorry`, zero `native_decide`, zero `Lean.ofReduceBool`.
-/

namespace {ns}

open Microscaling

/-- Extracted guarded reciprocal-scale model matching the post-patch IR zero-scale guard. -/
def irGuardedInvScale (localScale : BitVec 8) : Q :=
  if E4M3FN.isNaN localScale then (0 : Q)
  else if (0 : Q) < E4M3FN.decode localScale then Q.inv (E4M3FN.decode localScale)
  else (0 : Q)

/-- Theorem 1: Any finite zero `E4M3FN` scale (`0x00` or `0x80`) triggers the safe zero guard,
    preventing `rcp(0) = +Inf` -> `0 * Inf = NaN` -> Blackwell `E2M1 +6.0` silent corruption. -/
theorem ir_guarded_scale_zero_safe (b : BitVec 8)
    (hfin : E4M3FN.isNaN b = false)
    (hz : E4M3FN.decode b ≈ (0 : Q)) :
    irGuardedInvScale b = (0 : Q) := by
  unfold irGuardedInvScale
  simp only [hfin, Bool.false_eq_true, ↓reduceIte]
  have hnotpos : ¬((0 : Q) < E4M3FN.decode b) := by
    rw [Q.zero_lt_iff]
    have h0 : (E4M3FN.decode b).num = 0 := (Q.eqv_zero_iff (E4M3FN.decode b)).mp hz
    omega
  simp only [hnotpos, ↓reduceIte]

/-- Theorem 2: All-zero 16-element NVFP4 block under any finite `E4M3FN` scale dequantizes
    to exact zero (never silently saturating to `+6.0` / `0x7`). -/
theorem ir_nvfp4_zero_block_no_silent_saturation
    (xs : Fin 16 → Q) (localScale : BitVec 8) (globalScale : Q)
    (hfin : E4M3FN.isNaN localScale = false)
    (hz : ∀ i, xs i ≈ (0 : Q)) :
    ∀ i : Fin 16,
      ∃ q : Q, NVFP4Block.dequantElemOpt (NVFP4Block.quantize xs localScale globalScale) i = some q ∧ q ≈ (0 : Q) :=
  NVFP4Block.zero_block_exact xs localScale globalScale hfin hz

/-- Theorem 3: For any positive finite `E4M3FN` local scale and `globalScale > 0`,
    every in-range NVFP4 quantized element satisfies `|dequant_i - x_i| ≤ effScale`. -/
theorem ir_nvfp4_elem_quant_error_bound
    (xs : Fin 16 → Q) (localScale : BitVec 8) (globalScale : Q)
    (hfin : E4M3FN.isNaN localScale = false)
    (hloc : (0 : Q) < E4M3FN.decode localScale)
    (hglob : (0 : Q) < globalScale)
    (hrange : ∀ i : Fin 16, (xs i).abs ≤ Q.ofNat 6 * (E4M3FN.decode localScale * globalScale)) :
    ∀ i : Fin 16,
      (NVFP4Block.dequantElem (NVFP4Block.quantize xs localScale globalScale) i - xs i).abs ≤
        E4M3FN.decode localScale * globalScale :=
  NVFP4Block.elem_error_bound xs localScale globalScale hfin hloc hglob hrange

end {ns}
"""
        thms = (
            f"{ns}.ir_guarded_scale_zero_safe",
            f"{ns}.ir_nvfp4_zero_block_no_silent_saturation",
            f"{ns}.ir_nvfp4_elem_quant_error_bound",
        )
        return EmittedLeanCert(
            family="GUARDED_NVFP4_SCALE_CONVERTER",
            function_name=fn.name,
            ir_sha256=ir_hash,
            property_name=property_name,
            module_name=mod_name,
            lean_source=src,
            lean_sha256=hashlib.sha256(src.encode("utf-8")).hexdigest(),
            theorem_names=thms,
            extracted_params=nvfp4_info,
        )

    # 2. Guarded bitvector shift UB-free family (ALL shifts bounded by `AND_MASK` or `CLAMP_BOUNDS`)
    shift_info = _detect_shift_guard(fn)
    if shift_info is not None and property_name == "NO_SHIFT_UB":
        checked_shifts = shift_info["checked_shifts"]
        body_blocks: List[str] = []
        thms_list: List[str] = []
        for idx, sh in enumerate(checked_shifts):
            bw = int(sh["bitwidth"])
            sfx = "" if idx == 0 else f"_{idx}"
            if sh["kind"] == "AND_MASK":
                mask = int(sh["mask"])
                body_blocks.append(f"""/-- Extracted bitvector shift-amount mask (`raw &&& {mask}`, bitwidth={bw}). -/
def irShiftAmount{sfx} (raw : BitVec {bw}) : BitVec {bw} :=
  raw &&& BitVec.ofNat {bw} {mask}

/-- For EVERY {bw}-bit integer input `raw`, the masked shift amount is `< {bw}`. -/
theorem ir_shift_ub_impossible{sfx} (raw : BitVec {bw}) :
    (irShiftAmount{sfx} raw).toNat < {bw} := by
  unfold irShiftAmount{sfx}
  rw [BitVec.toNat_and]
  have hle : raw.toNat &&& (BitVec.ofNat {bw} {mask}).toNat ≤ (BitVec.ofNat {bw} {mask}).toNat :=
    Nat.and_le_right
  have hm : (BitVec.ofNat {bw} {mask}).toNat = {mask} := by decide
  omega
""")
                thms_list.append(f"{ns}.ir_shift_ub_impossible{sfx}")
            else:
                lo = int(sh["lo"])
                hi = int(sh["hi"])
                body_blocks.append(f"""/-- Extracted clamped shift-amount expression (`clamp(raw, {lo}, {hi})`, bitwidth={bw}). -/
def irShiftAmount{sfx} (raw : Int) : Int :=
  if raw < ({lo} : Int) then ({lo} : Int)
  else if raw > ({hi} : Int) then ({hi} : Int)
  else raw

/-- For EVERY integer exponent delta `raw`, `0 ≤ irShiftAmount{sfx} raw < {bw}`. -/
theorem ir_shift_ub_impossible{sfx} (raw : Int) :
    (0 : Int) ≤ irShiftAmount{sfx} raw ∧ irShiftAmount{sfx} raw < ({bw} : Int) := by
  unfold irShiftAmount{sfx}
  split
  · omega
  · split
    · omega
    · omega

/-- The clamped shift amount lies inside the exact extracted guard interval `[{lo}, {hi}]`. -/
theorem ir_shift_within_extracted_clamp{sfx} (raw : Int) :
    ({lo} : Int) ≤ irShiftAmount{sfx} raw ∧ irShiftAmount{sfx} raw ≤ ({hi} : Int) := by
  unfold irShiftAmount{sfx}
  split
  · omega
  · split
    · omega
    · omega
""")
                thms_list.append(f"{ns}.ir_shift_ub_impossible{sfx}")
                thms_list.append(f"{ns}.ir_shift_within_extracted_clamp{sfx}")

        src = f"""/-!
# fpcert Structural Model Certificate
- Scope: `{CERTIFICATION_SCOPE}`
- Target Kernel: `{safe_fn_name}` (`{safe_backend}` / `{safe_arch}`)
- NumIR Canonical SHA-256: `{ir_hash}`
- Verified Property: `{safe_prop}`
- Family: `GUARDED_SHIFT_BITWIDTH_SAFE` ({len(checked_shifts)} shift op(s) structurally bounded)
- Note: Stage B Z3 verifies UNSAT over the full NumIR SSA graph; this Lean 4 module
  independently certifies the extracted shift-bound model via `nanoda_bin`.
-/

namespace {ns}

{chr(10).join(body_blocks)}
end {ns}
"""
        return EmittedLeanCert(
            family="GUARDED_SHIFT_BITWIDTH_SAFE",
            function_name=fn.name,
            ir_sha256=ir_hash,
            property_name=property_name,
            module_name=mod_name,
            lean_source=src,
            lean_sha256=hashlib.sha256(src.encode("utf-8")).hexdigest(),
            theorem_names=tuple(thms_list),
            extracted_params=shift_info,
        )

    # 3. Guarded FP8 / Reciprocal scale / Floored denominator family (ALL rcp/div ops guarded)
    rcp_info = _detect_guarded_rcp_or_div(fn, input_bounds=input_bounds)
    if rcp_info is not None and property_name in ("NO_ZERO_DIV_OR_RCP_INF", "NO_UNEXPECTED_NAN"):
        if rcp_info["guard_kind"] == "POSITIVE_FLOOR":
            p = int(rcp_info["eps_num"])
            q = int(rcp_info["eps_den"])
            fmode = _sanitize_doc_text(rcp_info.get("floor_mode", "POSITIVE_FLOOR"))
            if rcp_info.get("floor_mode") == "SCALED_MAX_FLOOR" and "scale_num" in rcp_info:
                pi = int(rcp_info["inner_eps_num"])
                qi = int(rcp_info["inner_eps_den"])
                ps = int(rcp_info["scale_num"])
                qs = int(rcp_info["scale_den"])
                src = f"""import microscaling.FP8
import microscaling.Q

/-!
# fpcert Structural Model Certificate
- Scope: `{CERTIFICATION_SCOPE}`
- Target Kernel: `{safe_fn_name}` (`{safe_backend}` / `{safe_arch}`)
- NumIR Canonical SHA-256: `{ir_hash}`
- Verified Property: `{safe_prop}`
- Family: `GUARDED_FP8_RECIPROCAL_SCALE` (`SCALED_MAX_FLOOR`, inner eps = {pi}/{qi}, scale = {ps}/{qs}, product = {p}/{q})
- Note: Stage B Z3 verifies UNSAT over the full NumIR SSA graph; this Lean 4 module
  independently certifies the extracted exact-rational scaled-floor model `c * max(x, eps) > 0` via `nanoda_bin`.
-/

namespace {ns}

open Microscaling

/-- Exact positive binary rational inner floor constant extracted from compiled IR (`{rcp_info["inner_eps_float"]!r}`). -/
def irInnerFloorEps : Q := Q.mk' {pi} {qi} (by omega)

/-- Exact positive binary rational scale multiplier extracted from compiled IR (`{rcp_info["scale_float"]!r}`). -/
def irScaleConst : Q := Q.mk' {ps} {qs} (by omega)

/-- Extracted inner floored denominator `max(x, eps)`. -/
def irInnerFlooredDen (x : Q) : Q :=
  if x ≤ irInnerFloorEps then irInnerFloorEps else x

/-- Extracted scaled floored denominator `c * max(x, eps)`. -/
def irScaledFlooredDen (x : Q) : Q :=
  irScaleConst * irInnerFlooredDen x

/-- Theorem 1: Both extracted constants (`eps > 0` and `c > 0`) are strictly positive. -/
theorem ir_scaled_floor_consts_pos : (0 : Q) < irInnerFloorEps ∧ (0 : Q) < irScaleConst := by
  constructor
  · unfold irInnerFloorEps Q.mk'
    rw [Q.zero_lt_iff]
    simp only []
    omega
  · unfold irScaleConst Q.mk'
    rw [Q.zero_lt_iff]
    simp only []
    omega

/-- Theorem 2: For EVERY rational input `x`, `c * max(x, eps) > 0`, ruling out `1/0 = +Inf` and `0/0 = NaN`. -/
theorem ir_scaled_floored_den_strictly_pos (x : Q) : (0 : Q) < irScaledFlooredDen x := by
  unfold irScaledFlooredDen
  have hinner : (0 : Q) < irInnerFlooredDen x := by
    unfold irInnerFlooredDen
    split
    · exact ir_scaled_floor_consts_pos.1
    · rename_i hnotle
      have heps : (0 : Q) < irInnerFloorEps := ir_scaled_floor_consts_pos.1
      change ¬(x.num * irInnerFloorEps.denInt ≤ irInnerFloorEps.num * x.denInt) at hnotle
      have hgt : irInnerFloorEps < x := by
        change irInnerFloorEps.num * x.denInt < x.num * irInnerFloorEps.denInt
        omega
      exact Q.lt_of_lt_of_le heps (Q.le_of_lt hgt)
  have hcn : 0 < irScaleConst.num := (Q.zero_lt_iff irScaleConst).mp ir_scaled_floor_consts_pos.2
  have hin : 0 < (irInnerFlooredDen x).num := (Q.zero_lt_iff (irInnerFlooredDen x)).mp hinner
  rw [Q.zero_lt_iff]
  change 0 < irScaleConst.num * (irInnerFlooredDen x).num
  exact Int.mul_pos hcn hin

/-- Theorem 3: All finite NVIDIA `E4M3FN` scale values are bounded by `448`. -/
theorem ir_fp8_scale_bounded :
    ∀ b : BitVec 8, E4M3FN.isNaN b = false → (E4M3FN.decode b).abs ≤ Q.ofNat 448 :=
  E4M3FN.max_finite_448

end {ns}
"""
                thms = (
                    f"{ns}.ir_scaled_floor_consts_pos",
                    f"{ns}.ir_scaled_floored_den_strictly_pos",
                    f"{ns}.ir_fp8_scale_bounded",
                )
            else:
                src = f"""import microscaling.FP8
import microscaling.Q

/-!
# fpcert Structural Model Certificate
- Scope: `{CERTIFICATION_SCOPE}`
- Target Kernel: `{safe_fn_name}` (`{safe_backend}` / `{safe_arch}`)
- NumIR Canonical SHA-256: `{ir_hash}`
- Verified Property: `{safe_prop}`
- Family: `GUARDED_FP8_RECIPROCAL_SCALE` (`POSITIVE_FLOOR`, mode=`{fmode}`, exact eps = {p}/{q})
- Note: Stage B Z3 verifies UNSAT over the full NumIR SSA graph; this Lean 4 module
  independently certifies the extracted exact-rational floor model via `nanoda_bin`.
-/

namespace {ns}

open Microscaling

/-- Exact positive binary rational floor constant extracted from compiled IR (`{rcp_info["eps_float"]!r}`). -/
def irFloorEps : Q := Q.mk' {p} {q} (by omega)

/-- Extracted floored denominator `max(x, eps)` (valid for any rational `x`, not only `|x|`). -/
def irFlooredDen (x : Q) : Q :=
  if x ≤ irFloorEps then irFloorEps else x

/-- Extracted nonnegative-sum denominator `nonneg + eps` for `ADD(nonneg, eps)`. -/
def irNonnegPlusEps (x : Q) : Q := x + irFloorEps

/-- Theorem 1: The exact extracted floor constant is strictly positive. -/
theorem ir_floor_eps_pos : (0 : Q) < irFloorEps := by
  unfold irFloorEps Q.mk'
  rw [Q.zero_lt_iff]
  simp only []
  omega

/-- Theorem 2: For EVERY rational input `x`, `max(x, eps) > 0`, ruling out `1/0 = +Inf` and `0/0 = NaN`. -/
theorem ir_floored_den_strictly_pos (x : Q) : (0 : Q) < irFlooredDen x := by
  unfold irFlooredDen
  split
  · exact ir_floor_eps_pos
  · rename_i hnotle
    have heps : (0 : Q) < irFloorEps := ir_floor_eps_pos
    change ¬(x.num * irFloorEps.denInt ≤ irFloorEps.num * x.denInt) at hnotle
    have hgt : irFloorEps < x := by
      change irFloorEps.num * x.denInt < x.num * irFloorEps.denInt
      omega
    exact Q.lt_of_lt_of_le heps (Q.le_of_lt hgt)

/-- Theorem 3: For EVERY nonnegative rational `x ≥ 0`, `x + eps > 0`. -/
theorem ir_nonneg_plus_eps_strictly_pos (x : Q) (hx : (0 : Q) ≤ x) :
    (0 : Q) < irNonnegPlusEps x := by
  unfold irNonnegPlusEps
  have hxn : 0 ≤ x.num := by
    change (0 : Int) * x.denInt ≤ x.num * (1 : Int) at hx
    omega
  have heps : 0 < irFloorEps.num := (Q.zero_lt_iff irFloorEps).mp ir_floor_eps_pos
  have hxd : 0 < x.denInt := Q.denInt_pos x
  have hed : 0 < irFloorEps.denInt := Q.denInt_pos irFloorEps
  rw [Q.zero_lt_iff]
  change 0 < x.num * irFloorEps.denInt + irFloorEps.num * x.denInt
  have h1 : 0 ≤ x.num * irFloorEps.denInt := Int.mul_nonneg hxn (Int.le_of_lt hed)
  have h2 : 0 < irFloorEps.num * x.denInt := Int.mul_pos heps hxd
  omega

/-- Theorem 4: All finite NVIDIA `E4M3FN` scale values are bounded by `448`. -/
theorem ir_fp8_scale_bounded :
    ∀ b : BitVec 8, E4M3FN.isNaN b = false → (E4M3FN.decode b).abs ≤ Q.ofNat 448 :=
  E4M3FN.max_finite_448

end {ns}
"""
                thms = (
                    f"{ns}.ir_floor_eps_pos",
                    f"{ns}.ir_floored_den_strictly_pos",
                    f"{ns}.ir_nonneg_plus_eps_strictly_pos",
                    f"{ns}.ir_fp8_scale_bounded",
                )
        else:
            src = f"""import microscaling.FP8
import microscaling.E8M0
import microscaling.Q

/-!
# fpcert Structural Model Certificate
- Scope: `{CERTIFICATION_SCOPE}`
- Target Kernel: `{safe_fn_name}` (`{safe_backend}` / `{safe_arch}`)
- NumIR Canonical SHA-256: `{ir_hash}`
- Verified Property: `{safe_prop}`
- Family: `GUARDED_FP8_RECIPROCAL_SCALE` (`ZERO_SELECT_OR_BRANCH`, all {len(rcp_info["checked_ops"])} rcp/div ops def-use guarded)
- Note: Stage B Z3 verifies UNSAT over the full NumIR SSA graph; this Lean 4 module
  independently certifies the extracted zero-guarded reciprocal model via `nanoda_bin`.
-/

namespace {ns}

open Microscaling

/-- Extracted zero-guarded reciprocal scale (`scale == 0 ? 0 : 1 / scale`). -/
def irGuardedRcp (s : Q) : Q :=
  if s ≈ (0 : Q) then (0 : Q) else Q.inv s

/-- Theorem 1: A zero scale returns exact `0` instead of `1/0 = +Inf`. -/
theorem ir_guarded_rcp_zero_safe (s : Q) (hz : s ≈ (0 : Q)) :
    irGuardedRcp s = (0 : Q) := by
  unfold irGuardedRcp
  simp only [hz, ↓reduceIte]

/-- Theorem 2: For any strictly positive scale `s > 0`, `irGuardedRcp s` is strictly positive
    and satisfies `s * irGuardedRcp s ≈ 1`. -/
theorem ir_guarded_rcp_pos_exact (s : Q) (hp : (0 : Q) < s) :
    (0 : Q) < irGuardedRcp s ∧ s * irGuardedRcp s ≈ (1 : Q) := by
  have hsn : 0 < s.num := (Q.zero_lt_iff s).mp hp
  have hnz : ¬(s ≈ (0 : Q)) := by
    rw [Q.eqv_zero_iff]
    omega
  unfold irGuardedRcp
  simp only [hnz, ↓reduceIte]
  unfold Q.inv
  have hnum_ne : s.num ≠ 0 := by omega
  simp only [hnum_ne, ↓reduceDIte, hsn, ↓reduceIte]
  constructor
  · rw [Q.zero_lt_iff]
    exact Q.denInt_pos s
  · change (s.num * s.denInt) * (1 : Int) = (1 : Int) * ((s.den * s.num.natAbs : Nat) : Int)
    have hna : (s.num.natAbs : Int) = s.num := Int.ofNat_natAbs_of_nonneg (Int.le_of_lt hsn)
    simp only [Int.natCast_mul, Q.denInt, hna]
    rw [Int.mul_one, Int.one_mul, Int.mul_comm]

/-- Theorem 3: Every positive nonzero NVIDIA `E4M3FN` scale bit pattern satisfies `0 < decode b`
    and `|decode b| ≤ 448`. -/
theorem ir_fp8_positive_scales_safe :
    ∀ b : BitVec 8, E4M3FN.sign b = false → E4M3FN.isNaN b = false → b ≠ 0x00#8 →
      (0 : Q) < E4M3FN.decode b ∧ (E4M3FN.decode b).abs ≤ Q.ofNat 448 := by
  intro b hs hfin hnz
  exact ⟨E4M3FN.positive_nonzero_gt_zero b hs hfin hnz, E4M3FN.max_finite_448 b hfin⟩

end {ns}
"""
            thms = (
                f"{ns}.ir_guarded_rcp_zero_safe",
                f"{ns}.ir_guarded_rcp_pos_exact",
                f"{ns}.ir_fp8_positive_scales_safe",
            )
        return EmittedLeanCert(
            family="GUARDED_FP8_RECIPROCAL_SCALE",
            function_name=fn.name,
            ir_sha256=ir_hash,
            property_name=property_name,
            module_name=mod_name,
            lean_source=src,
            lean_sha256=hashlib.sha256(src.encode("utf-8")).hexdigest(),
            theorem_names=thms,
            extracted_params=rcp_info,
        )

    raise ValueError(
        f"UNSUPPORTED_CONE_FAMILY: cannot emit structural model Lean 4 certificate for '{fn.name}' "
        f"under property '{property_name}' (all hazardous ops must have verified def-use guards)."
    )


def verify_lean_source_with_nanoda(
    lean_source: str,
    module_name: str,
    theorem_names: Sequence[str],
    family: str = "CUSTOM",
    function_name: str = "custom",
    property_name: str = "CUSTOM",
    ir_sha256: str = "",
    extracted_params: Optional[Dict[str, Any]] = None,
    timeout_s: int = 120,
) -> LeanVerificationOutcome:
    """Compile a Lean 4 source file in an isolated temp workspace, audit axioms, and verify via real `nanoda_bin`."""
    t0 = time.perf_counter()
    lean_sha = hashlib.sha256(lean_source.encode("utf-8")).hexdigest()
    env = _find_lean_env()
    nanoda = find_nanoda_bin()
    lake = shutil.which("lake", path=env["PATH"])
    if not lake:
        return LeanVerificationOutcome(
            verified=False, status="LEAN_TOOLCHAIN_MISSING", family=family, function_name=function_name,
            property_name=property_name, ir_sha256=ir_sha256, lean_sha256=lean_sha,
            module_name=module_name, theorem_names=tuple(theorem_names), axioms_by_theorem={},
            nanoda_checked_declarations=0, nanoda_stdout="", elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            lean_source=lean_source, error="lake binary not found in PATH or ~/.elan/bin",
            extracted_params=extracted_params or {},
        )
    if not nanoda:
        return LeanVerificationOutcome(
            verified=False, status="NANODA_MISSING", family=family, function_name=function_name,
            property_name=property_name, ir_sha256=ir_sha256, lean_sha256=lean_sha,
            module_name=module_name, theorem_names=tuple(theorem_names), axioms_by_theorem={},
            nanoda_checked_declarations=0, nanoda_stdout="", elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            lean_source=lean_source, error="nanoda_bin not found; external verification never mocked",
            extracted_params=extracted_params or {},
        )

    toolchain_file = MICROSCALING_ROOT / "lean-toolchain"
    toolchain_str = toolchain_file.read_text(encoding="utf-8").strip() if toolchain_file.is_file() else "leanprover/lean4:v4.34.1"

    with tempfile.TemporaryDirectory(prefix="fpcert_lean_") as tmpdir:
        tmp = Path(tmpdir)
        (tmp / "lean-toolchain").write_text(toolchain_str + "\n", encoding="utf-8")
        mod_file = tmp / f"{module_name}.lean"
        mod_file.write_text(lean_source, encoding="utf-8")

        kp_dir = _resolve_lean_root()
        kp_olean_dir = kp_dir / ".lake" / "build" / "lib" / "lean"
        if not (kp_olean_dir / "microscaling.olean").is_file():
            # Ensure microscaling is compiled once in kernel_proofs
            subprocess.run([lake, "build", "microscaling"], cwd=str(kp_dir), env=env, capture_output=True, text=True, timeout=timeout_s)

        lean_bin = shutil.which("lean", path=env["PATH"])
        lean4export_bin = shutil.which("lean4export", path=env["PATH"])
        if not lean_bin or not lean4export_bin:
            return LeanVerificationOutcome(
                verified=False, status="LEAN_TOOLCHAIN_MISSING", family=family, function_name=function_name,
                property_name=property_name, ir_sha256=ir_sha256, lean_sha256=lean_sha,
                module_name=module_name, theorem_names=tuple(theorem_names), axioms_by_theorem={},
                nanoda_checked_declarations=0, nanoda_stdout="", elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                lean_source=lean_source, error="lean or lean4export binary missing",
                extracted_params=extracted_params or {},
            )

        run_env = dict(env)
        existing_lp = run_env.get("LEAN_PATH", "")
        lp_parts = [str(tmp), str(kp_olean_dir)]
        if existing_lp:
            lp_parts.append(existing_lp)
        run_env["LEAN_PATH"] = ":".join(lp_parts)

        # 1. Compile emitted Lean 4 module directly against prebuilt `microscaling` oleans (~1.5s!)
        build_proc = subprocess.run(
            [lean_bin, "-o", str(tmp / f"{module_name}.olean"), str(mod_file)],
            cwd=str(tmp),
            env=run_env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if build_proc.returncode != 0:
            return LeanVerificationOutcome(
                verified=False, status="LAKE_BUILD_FAILED", family=family, function_name=function_name,
                property_name=property_name, ir_sha256=ir_sha256, lean_sha256=lean_sha,
                module_name=module_name, theorem_names=tuple(theorem_names), axioms_by_theorem={},
                nanoda_checked_declarations=0, nanoda_stdout="", elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                lean_source=lean_source,
                error=f"lean build failed ({build_proc.returncode}): {(build_proc.stdout + build_proc.stderr)[:1200]}",
                extracted_params=extracted_params or {},
            )

        # 2. Strict `Lean.collectAxioms` audit (zero sorryAx, zero native_decide/ofReduceBool, zero custom axioms)
        audit_script = tmp / "_axiom_audit.lean"
        audit_script.write_text(_AXIOM_AUDIT_LEAN, encoding="utf-8")
        ax_proc = subprocess.run(
            [lean_bin, "--run", str(audit_script), module_name, ",".join(theorem_names)],
            cwd=str(tmp),
            env=run_env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        axioms_by_thm: Dict[str, List[str]] = {}
        bad_axioms: List[str] = []
        for line in ax_proc.stdout.splitlines():
            if line.startswith("AXIOMS:"):
                _, tname, ax_csv = line.split(":", 2)
                axs = [a for a in ax_csv.split(",") if a]
                axioms_by_thm[tname] = axs
                disallowed = [a for a in axs if a not in HARD_PERMITTED_AXIOMS]
                if disallowed:
                    bad_axioms.append(f"{tname}: {disallowed}")
            elif line.startswith("MISSING:") or line.startswith("NOT_THEOREM:"):
                bad_axioms.append(line)

        if ax_proc.returncode != 0 or bad_axioms or len(axioms_by_thm) != len(theorem_names):
            return LeanVerificationOutcome(
                verified=False, status="AXIOM_POLICY_VIOLATION", family=family, function_name=function_name,
                property_name=property_name, ir_sha256=ir_sha256, lean_sha256=lean_sha,
                module_name=module_name, theorem_names=tuple(theorem_names), axioms_by_theorem=axioms_by_thm,
                nanoda_checked_declarations=0, nanoda_stdout="", elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                lean_source=lean_source,
                error=f"Axiom audit failed: {bad_axioms or ax_proc.stderr[:600]}",
                extracted_params=extracted_params or {},
            )

        # 3. `lean4export <module_name> -- <theorems...>`
        export_path = tmp / f"{module_name}.export"
        exp_proc = subprocess.run(
            [lean4export_bin, module_name, "--", *theorem_names],
            cwd=str(tmp),
            env=run_env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if exp_proc.returncode != 0 or not exp_proc.stdout.strip():
            return LeanVerificationOutcome(
                verified=False, status="LEAN4EXPORT_FAILED", family=family, function_name=function_name,
                property_name=property_name, ir_sha256=ir_sha256, lean_sha256=lean_sha,
                module_name=module_name, theorem_names=tuple(theorem_names), axioms_by_theorem=axioms_by_thm,
                nanoda_checked_declarations=0, nanoda_stdout="", elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                lean_source=lean_source,
                error=f"lean4export failed ({exp_proc.returncode}): {exp_proc.stderr[:800]}",
                extracted_params=extracted_params or {},
            )
        export_path.write_text(exp_proc.stdout, encoding="utf-8")

        # 4. Real `nanoda_bin` external typechecker with strict hard error on any unpermitted axiom!
        nanoda_cfg = tmp / "nanoda_config.json"
        nanoda_cfg.write_text(
            json.dumps({
                "export_file_path": str(export_path),
                "use_stdin": False,
                "permitted_axioms": sorted(HARD_PERMITTED_AXIOMS),
                "unpermitted_axiom_hard_error": True,
                "nat_extension": True,
                "string_extension": True,
                "print_axioms": False,
                "print_success_message": True,
            }, indent=2) + "\n",
            encoding="utf-8",
        )
        nan_proc = subprocess.run(
            [nanoda, str(nanoda_cfg)],
            cwd=str(tmp),
            env=run_env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        nan_out = (nan_proc.stdout + "\n" + nan_proc.stderr).strip()
        m_chk = re.search(r"Checked\s+(\d+)\s+declarations\s+with\s+no\s+errors", nan_out)
        if nan_proc.returncode != 0 or not m_chk:
            return LeanVerificationOutcome(
                verified=False, status="NANODA_REJECTED", family=family, function_name=function_name,
                property_name=property_name, ir_sha256=ir_sha256, lean_sha256=lean_sha,
                module_name=module_name, theorem_names=tuple(theorem_names), axioms_by_theorem=axioms_by_thm,
                nanoda_checked_declarations=0, nanoda_stdout=nan_out,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                lean_source=lean_source,
                error=f"nanoda_bin rejected export (rc={nan_proc.returncode}): {nan_out[:800]}",
                extracted_params=extracted_params or {},
            )

        return LeanVerificationOutcome(
            verified=True,
            status="NANODA_VERIFIED",
            family=family,
            function_name=function_name,
            property_name=property_name,
            ir_sha256=ir_sha256,
            lean_sha256=lean_sha,
            module_name=module_name,
            theorem_names=tuple(theorem_names),
            axioms_by_theorem=axioms_by_thm,
            nanoda_checked_declarations=int(m_chk.group(1)),
            nanoda_stdout=nan_out,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            lean_source=lean_source,
            error=None,
            extracted_params=extracted_params or {},
        )


def certify_numir_function(
    fn: NumFunction,
    property_name: str,
    input_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    allow_neginf_inputs: Optional[Sequence[str]] = None,
    smt_timeout_ms: int = 15000,
    lean_timeout_s: int = 120,
    save_lean_path: Optional[str] = None,
    allow_raw_bit_nan: bool = False,
) -> Tuple[SMTCheckResult, Optional[LeanVerificationOutcome]]:
    """End-to-end Stage B + Stage C certification: Z3 `UNSAT` gate -> Lean 4 emit -> real `nanoda_bin`."""
    smt_res = verify_property_smt(
        fn,
        property_name,
        timeout_ms=smt_timeout_ms,
        input_bounds=input_bounds,
        allow_neginf_inputs=allow_neginf_inputs,
        allow_raw_bit_nan=allow_raw_bit_nan,
    )
    if smt_res.status == "UNSAT" and not allow_raw_bit_nan and (smt_res.details or {}).get("inferred_finite_bit_loads"):
        # Stage C Lean theorems do not encode inferred bit-load finiteness hypotheses:
        # fail closed unless UNSAT also holds unconditionally with `allow_raw_bit_nan=True`!
        uncond_res = verify_property_smt(
            fn,
            property_name,
            timeout_ms=smt_timeout_ms,
            input_bounds=input_bounds,
            allow_neginf_inputs=allow_neginf_inputs,
            allow_raw_bit_nan=True,
        )
        if uncond_res.status != "UNSAT":
            return smt_res, LeanVerificationOutcome(
                verified=False,
                status="REFUSED_REQUIRES_INFERRED_BIT_LOAD_ASSUMPTIONS",
                family="NONE",
                function_name=fn.name,
                property_name=property_name,
                ir_sha256=fn.canonical_sha256(),
                lean_sha256="",
                module_name="",
                theorem_names=(),
                axioms_by_theorem={},
                nanoda_checked_declarations=0,
                nanoda_stdout="",
                elapsed_ms=smt_res.elapsed_ms + uncond_res.elapsed_ms,
                lean_source="",
                error=(
                    "Refused unconditional Lean certification: Stage B UNSAT depended on inferred finite "
                    f"bit-load assumptions {smt_res.details.get('inferred_finite_bit_loads')} "
                    f"(unconditional allow_raw_bit_nan=True returned {uncond_res.status})."
                ),
            )
        smt_res = uncond_res
    if smt_res.status != "UNSAT":
        return smt_res, LeanVerificationOutcome(
            verified=False,
            status="REFUSED_IR_NOT_SAFE",
            family="NONE",
            function_name=fn.name,
            property_name=property_name,
            ir_sha256=fn.canonical_sha256(),
            lean_sha256="",
            module_name="",
            theorem_names=(),
            axioms_by_theorem={},
            nanoda_checked_declarations=0,
            nanoda_stdout="",
            elapsed_ms=smt_res.elapsed_ms,
            lean_source="",
            error=f"Refused Lean certification because Stage B returned {smt_res.status} (severity={smt_res.severity}).",
        )

    try:
        emitted = translate_numir_cone_to_lean(fn, property_name, input_bounds=input_bounds)
    except ValueError as exc:
        return smt_res, LeanVerificationOutcome(
            verified=False,
            status="UNSUPPORTED_CONE_FAMILY",
            family="NONE",
            function_name=fn.name,
            property_name=property_name,
            ir_sha256=fn.canonical_sha256(),
            lean_sha256="",
            module_name="",
            theorem_names=(),
            axioms_by_theorem={},
            nanoda_checked_declarations=0,
            nanoda_stdout="",
            elapsed_ms=smt_res.elapsed_ms,
            lean_source="",
            error=str(exc),
        )

    if save_lean_path:
        p = Path(save_lean_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(emitted.lean_source, encoding="utf-8")

    outcome = verify_lean_source_with_nanoda(
        lean_source=emitted.lean_source,
        module_name=emitted.module_name,
        theorem_names=emitted.theorem_names,
        family=emitted.family,
        function_name=emitted.function_name,
        property_name=emitted.property_name,
        ir_sha256=emitted.ir_sha256,
        extracted_params=emitted.extracted_params,
        timeout_s=lean_timeout_s,
    )
    return smt_res, outcome
