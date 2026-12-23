# Contributing to fpcert

Bug reports, reduced kernel IR edge cases, and pull requests are welcome.

## Local setup

Requires Python 3.11 or newer:

```bash
pip install -e ".[smt,dev]"
pytest -v
ruff check src tests
```

To run the optional Lean 4 and `nanoda_bin` checks locally, follow the pinned toolchain steps in `verification/README.md` and run:

```bash
FPCERT_REQUIRE_LEAN=1 pytest -v
```

## Guidelines

- Sign off commits with DCO (`git commit -s`).
- When reporting a false positive, false negative, or solver timeout, include a minimal self-contained `.ptx`, `.ttir`, or `.ll` slice and the exact `fpcert` command.
- Keep verification claims explicit about input contracts (`--bound`, `--allow-neginf`, `--allow-raw-bit-nan`) and what remains in the trusted computing base.
