"""Lossless quotation of TTIR lines and recorded binary32 words into Lean constants."""
import json
from pathlib import Path


def quote(folder: Path) -> str:
    data = json.loads((folder / "gpu.json").read_text())
    lines = ["namespace SGL", ""]
    for name in ("base", "patch"):
        raw = (folder / (name + ".ttir")).read_text().splitlines()
        lines.append(f"def {name}IR : List String := [")
        lines.append(",\n".join("  " + json.dumps(s) for s in raw) + "]\n")
        rows = [[int(w, 16) for w in row] for row in data[name]["bits"]]
        lines.append(f"def {name}Words : List (List Nat) := {rows}\n")
    return "\n".join(lines + ["end SGL", ""])


if __name__ == "__main__":
    print(quote(Path(__file__).parent), end="")
