"""Replay a pinned vLLM and TensorRT-LLM bundle. Only stdlib Python and nanoda_bin are required."""
import hashlib
import json
from pathlib import Path
import re
import subprocess as sp
import sys
import tempfile

from capture import quote
from kernels import IR, HERE, require

THEOREMS = ["Quant." + t for t in (
    "witness_half", "clamp_safe", "e4_boundary", "guard_gap", "signed_max_gap",
    "vllm_slice", "vllm_model", "trt_slice", "tiny_guard", "vllm_words", "reconstruction", "trt_words", "tail_words")]
PINNED = {"Captured.lean", "Quant.lean", "gpu.json", "gpu-second.json", "pins.json", *IR,
          "vllm_orig.ttir", "vllm_patched.ttir", "trt_orig.ptx", "trt_patched.ptx",
          "quant.ndjson", "axioms.txt"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(p):
    items = {}
    for line in p.read_text().splitlines():
        digest, name = line.split("  ", 1)
        require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name) and name not in items, "Bad manifest")
        items[name] = digest
    return items


def verify_proof(folder, deny=False):
    with tempfile.TemporaryDirectory() as td:
        cfg = Path(td) / "checker.json"
        cfg.write_text(json.dumps({
            "export_file_path": str((folder / "quant.ndjson").resolve()),
            "use_stdin": False, "permitted_axioms": [] if deny else ["propext", "Quot.sound"],
            "unpermitted_axiom_hard_error": True, "nat_extension": True, "string_extension": True,
            "print_axioms": False, "print_success_message": True,
        }))
        p = sp.run(["nanoda_bin", str(cfg)], cwd=td, text=True, capture_output=True, timeout=300)
        msg = (p.stdout + p.stderr).strip()
        if deny:
            require(p.returncode != 0 and "axiom" in msg.lower(), "Missing rejection of forbidden axioms")
        else:
            require(p.returncode == 0 and re.search(r"Checked [1-9]\d* declarations with no errors", msg),
                    f"Proof rejected: {msg[-500:]}")
            return msg


def validate(folder):
    expected = manifest(HERE / "expected.sha256")
    actual = manifest(folder / "SHA256SUMS")
    require(expected.keys() == PINNED and actual.keys() == PINNED | {"differential.json", "report.json"},
            "Incomplete evidence")
    for name, digest in actual.items():
        p = folder / name
        require(not p.is_symlink() and p.is_file() and sha(p) == digest, f"Corrupt {name}")
        require(name not in expected or digest == expected[name], f"Unpinned {name}")
    require((folder / "Captured.lean").read_text() == quote(folder), "Quotation mismatch")
    report = json.loads((folder / "report.json").read_text())
    require(report["theorems"] == THEOREMS and report["observations"] == validate_data(folder),
            "Wrong report")
    return report["observations"]


def validate_data(folder):
    data = json.loads((folder / "gpu.json").read_text())
    second = json.loads((folder / "gpu-second.json").read_text())
    require(data["launches"] == 2, "Repeats")
    for k in ("vllm", "trt", "hashes", "tail", "launches"):
        require(data[k] == second[k], f"Different {k}")
    for f in IR:
        require(sha(folder / f) == data["hashes"][f], f)
    diffs = json.loads((folder / "differential.json").read_text())
    for case, (before, after, witness) in SCALARS.items():
        d = diffs[case]
        orig, = d["orig_results"]
        patch, = d["patched_results"]
        prop, = d["fixed_properties"]
        require(d["orig_ir_sha256"] == before and d["patched_ir_sha256"] == after
                and prop["orig_witness_hex"] == orig["witness_hex"] == witness
                and prop["property"] == orig["property_name"] == patch["property_name"]
                == "NO_SILENT_SATURATION_CORRUPTION"
                and d["verdict"] == "PATCH_VERIFIED_FIX" and not d["replay_contradictions"]
                and orig["status"] == "SAT" and patch["status"] == prop["patched_status"] == "UNSAT",
                f"Wrong scalar case {case}")
    return observations(data)


SCALARS = {'trt': ('ee97c91ce66d3c4f64e236d75b86a4b053ba12e853d58c79401d8abd3cac4598',
         '31f57cfca16b88e24534b189b52d6d70ee72c392299373ee71bed97ec9f96439',
         {'ld_1': '0x00000000', 'ld_2': '0x3f800000'}),
 'vllm': ('24a584e336be7b32c57c6d22af355b875b1f9d852fd1e06886ed63f5a9453f79',
          'b112a7a926b696cd69ae46eae0ad9d5e813a27b38b8b6cc7a774ebb3f2a65e77',
          {'load_8': '0x5eae', 'load_9': '0x5be0'})}

def observations(data):
    summary = {}
    for dtype in ("fp16", "bf16"):
        base = data["vllm"]["vllm_base_" + dtype]
        patch = data["vllm"]["vllm_head_" + dtype]
        for r in (base, patch):
            require(len(r["payload"]) == 16 and all(len(bytes.fromhex(t)) == 128 for t in r["payload"]),
                    "Expected 16 groups of 128 lanes")
        for idx in (0, 1):
            require(base["scale"][idx] == "7f800000" and base["payload"][idx] == "fe" + "00"*127
                    and base["nan_neighbors"][idx] == 127, "Original overflow")
            expected = "43800000" if dtype == "fp16" else "7b800000"
            first = ("47800000", "c7800000") if dtype == "fp16" else ("7f800000", "ff800000")
            require(patch["scale"][idx] == expected and patch["nan_neighbors"][idx] == 0
                    and patch["payload"][idx][:2] == ("78", "f8")[idx]
                    and patch["dq_first"][idx] == first[idx], "Patched reconstruction")
        require(base["payload"][2][:2] == "fe" and patch["payload"][2][:2] == "7f", "NaN propagation")
        for idx in (3, 4, 5, *range(8, 16)):
            require(all(base[k][idx] == patch[k][idx] for k in base), f"Finite control {idx}")
        summary[dtype] = {"nan_neighbors": [base["nan_neighbors"][0], patch["nan_neighbors"][0]],
                          "positive_dq_first": patch["dq_first"][0]}
    for dtype in ("fp16", "bf16", "fp32"):
        base, head, sf = [data["trt"][k + "_" + dtype] for k in ("base", "head", "sf")]
        require(base["scale"] == head["scale"] == sf["scale"], "Scale changed")
        require(len(head["scale"]) == 16 and head["scale"][:3] == [0, 0, 56], "Scale rows")
        require([r["payload"][0] for r in (base, head, sf)] == ["77"*8, "00"*8, "00"*8], "Zero block")
        for i in (1, 4):
            require(head["scale"][i] == 0 and head["payload"][i] == "77"*8
                    and sf["payload"][i] == "00"*8, "Tiny maximum")
        for i, scale in enumerate(head["scale"]):
            if scale != 0:
                require(base["payload"][i] == head["payload"][i] == sf["payload"][i], "Nonzero control")
        require(head["scale"][3] == (0 if dtype == "fp32" else 56), "Signed maximum")
        require(head["payload"][3] == "00"*7 + ("80" if dtype == "fp32" else "f0"), "Negative lane")
    require(data["tail"][0][2:] == ["0000001b", "00000000"]
            and data["tail"][1][2:] == ["1b692bfc", "00000000"], "Tail probe")
    summary["trt"] = {"zero": "77 -> 00", "tiny": "77 -> 77 (SF control 00)", "float_negative_scale_byte": 0}
    summary["tail"] = data["tail"]
    return summary


if __name__ == "__main__":
    path = Path(sys.argv[1]).resolve()
    print(json.dumps(validate(path)))
    print(verify_proof(path))
