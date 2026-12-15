#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Default-graph snapshot test.

The activation-tap facility must be inert when no tap is selected: no tensor
registered as a graph output, no host segment, and therefore no change in the
graph the scheduler sees. `tests/test-dump-capture.cpp` proves the numerics are
unchanged; this proves the *topology* is.

The comparison is against `tests/graph-snapshots/stories15M.schema`, produced by
`test-export-graph-ops`, which serializes per unique op: op id, type, the four
`ne[]` dimensions, the five `nb[]` strides, and the node names that use it.

Note: `tests/snapshots/*.schema` (12 files) are a *different* fixture -- the
quantization-type baselines read by `test-quant-type-selection.cpp`. They are not
graph dumps and this test must not touch them.

Usage:
    test-graph-ops-static.py --bin build/bin/test-export-graph-ops \\
        --model build/tinyllamas/stories15M-q4_0.gguf

Regenerating the baseline (only when a graph change is intended):
    test-graph-ops-static.py ... --update
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "tests" / "graph-snapshots" / "stories15M.schema"


def run(binary: Path, model: Path, out: Path) -> subprocess.CompletedProcess:
    return subprocess.run([str(binary), "-m", str(model), "-o", str(out)],
                          capture_output=True, text=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="build/bin/test-export-graph-ops")
    ap.add_argument("--model", default="build/tinyllamas/stories15M-q4_0.gguf")
    ap.add_argument("--baseline", default=str(BASELINE))
    ap.add_argument("--update", action="store_true",
                    help="rewrite the baseline from the current graph")
    args = ap.parse_args()

    binary = Path(args.bin)
    model = Path(args.model)
    baseline = Path(args.baseline)

    if not binary.is_file():
        print(f"test-graph-ops-static: {binary} does not exist", file=sys.stderr)
        return 1
    if not model.is_file():
        print(f"test-graph-ops-static: {model} does not exist", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(prefix="graph-ops-") as tmp:
        out = Path(tmp) / "current.schema"
        proc = run(binary, model, out)

        if proc.returncode != 0 or not out.is_file():
            print(f"test-graph-ops-static: export failed ({proc.returncode})\n"
                  f"{proc.stdout[-800:]}\n{proc.stderr[-800:]}", file=sys.stderr)
            return 1

        current = out.read_text(encoding="utf-8")

    if args.update:
        baseline.parent.mkdir(parents=True, exist_ok=True)
        baseline.write_text(current, encoding="utf-8")
        print(f"test-graph-ops-static: baseline updated at {baseline.relative_to(ROOT)}")
        return 0

    if not baseline.is_file():
        print(f"test-graph-ops-static: baseline {baseline} is missing; run with --update",
              file=sys.stderr)
        return 1

    expected = baseline.read_text(encoding="utf-8")

    if current == expected:
        print(f"test-graph-ops-static: the default graph matches "
              f"{baseline.relative_to(ROOT)} ({len(expected.splitlines())} lines)")
        return 0

    # a line diff, so the failure says which op or name changed
    exp_lines = expected.splitlines()
    cur_lines = current.splitlines()

    print("FAIL: the default graph changed with no tap selected", file=sys.stderr)

    import difflib
    diff = list(difflib.unified_diff(exp_lines, cur_lines,
                                     fromfile="baseline", tofile="current", lineterm=""))
    for line in diff[:60]:
        print(f"       {line}", file=sys.stderr)
    if len(diff) > 60:
        print(f"       ... {len(diff) - 60} more line(s)", file=sys.stderr)

    print("\n       if this change is intended, regenerate with --update and review the diff",
          file=sys.stderr)

    return 1


if __name__ == "__main__":
    sys.exit(main())
