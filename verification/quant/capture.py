"""Quote the relevant TTIR and PTX slices, plus designated observations, into Lean."""
import json
from kernels import IR, require


def quote(folder):
    data = json.loads((folder / "gpu.json").read_text())
    output = ["namespace Quant"]

    def emit(name, typ, values):
        output.append(f"def {name} : List {typ} := " + json.dumps(values))

    for f in IR[:-1]:
        name = f.split(".")[0]
        lines = [line.strip() for line in (folder / f).read_text().splitlines()]
        start = next(i for i, s in enumerate(lines) if s.startswith("%34 = arith.mulf"))
        end = next(i for i, s in enumerate(lines) if "tt.fp_to_fp" in s)
        constants = 6 if "head" in name else 4
        emit(name, "String", lines[2:2+constants] + lines[start:end+1])
        r = data["vllm"][name]
        emit(name + "_sample", "Nat",
             [int(r["payload"][0][:2], 16), int(r["scale"][0], 16), r["nan_neighbors"][0],
              int(r["dq_first"][0], 16), int(r["payload"][2][:2], 16)])

    modules = (folder / "converter.ptx").read_text().split(".visible .entry ")[1:]
    require(len(modules) == 9, "Converter count")
    for entry in modules:
        name = entry.split("(")[0]
        require(name in data["trt"] and name.isidentifier(), "Unknown entry")
        lines = [" ".join(s.split()) for s in entry.splitlines() if s.strip() and not s.strip().startswith("//")]
        first = next(i for i, s in enumerate(lines) if "0f40C00000" in s)
        last = max(i for i, s in enumerate(lines) if s.startswith("rcp.approx."))
        emit(name, "String", lines[first:last + (1 if name.startswith("base") else 2)])
        r = data["trt"][name]
        emit(name + "_sample", "Nat", [x for i in [0, 1, 3, 4, 5]
                                       for x in [r["scale"][i], int(r["payload"][i], 16)]])
    emit("tailZ", "Nat", [int(x, 16) for x in data["tail"][0]])
    emit("tailHalf", "Nat", [int(x, 16) for x in data["tail"][1]])
    return "\n\n".join(output + ["end Quant", ""])
