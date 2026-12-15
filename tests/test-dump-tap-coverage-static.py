#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Coverage ratchets for the activation-tap facility.

Three properties are checked against src/models/*.cpp:

  1. tap annotations
     every `cb(<expr>, "ffn_norm", il)` (and the other builder-named tap sites)
     either passes a tap to the 4-argument overload, or the file is listed in
     tests/dump-tap-allowlist.txt. A new builder that names a tap without
     annotating it fails here, which is the point: an unannotated site means the
     tap is silently absent for that architecture.

  2. full-row support
     every builder that truncates the last layer before its FFN
     (`if (il == n_layer - 1 && inp_out_ids ...)`) either guards that condition
     with `!cparams.dump.full_rows`, or the file is listed in
     tests/dump-full-rows-allowlist.txt. Without the guard, ffn_norm of the last
     layer is 1 row on the final chunk of a document.

  3. the allowlist may only shrink
     an entry that is no longer needed fails the test with the line to delete.

No model, no build: this reads the sources.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# cb(<expr>, "<name>", il);  -- the 3-argument form, i.e. no tap
RE_CB = re.compile(r'cb\([^;]*?"(?P<name>ffn_norm[a-z_0-9]*|attn_norm|ffn_inp|l_out)"\s*,\s*il\s*\)\s*;')

# the same call with a tap argument
RE_CB_TAP = re.compile(r'cb\([^;]*?"(?P<name>ffn_norm[a-z_0-9]*|attn_norm|ffn_inp|l_out)"\s*,\s*il\s*,\s*LLAMA_DUMP_TAP_')

# last-layer truncation: the condition and the body that truncates
RE_TRUNC = re.compile(r'il\s*==\s*n_layer\s*-\s*1\s*&&\s*inp_out_ids')

RE_TAP_TAPES = re.compile(r'res->t_layer_inp\[il\]\s*=\s*inpL')

failures = 0


def fail(msg: str) -> None:
    global failures
    print(f"FAIL: {msg}", file=sys.stderr)
    failures += 1


def load_allowlist(path: Path) -> set[str]:
    if not path.is_file():
        return set()

    out = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.add(line)
    return out


def model_files() -> list[Path]:
    return sorted((ROOT / "src" / "models").glob("*.cpp"))


def check_taps() -> set[str]:
    unannotated: set[str] = set()

    for f in model_files():
        rel = f.relative_to(ROOT).as_posix()

        text = f.read_text(encoding="utf-8")

        for m in RE_CB.finditer(text):
            # commented-out call sites are not coverage
            line_start = text.rfind("\n", 0, m.start()) + 1
            if text[line_start:m.start()].lstrip().startswith("//"):
                continue

            # only the sites whose name identifies the tap unambiguously.
            # "ffn_out" is deliberately absent: in most builders that name marks
            # the value *after* the residual add, i.e. the layer output, so
            # annotating it as the FFN output would record the wrong tensor.
            if m.group("name") not in ("ffn_norm", "ffn_norm_1", "ffn_norm_2",
                                       "ffn_norm_exps", "attn_norm", "ffn_inp", "l_out"):
                continue
            unannotated.add(rel)

    return unannotated


def check_full_rows() -> set[str]:
    missing: set[str] = set()

    for f in model_files():
        rel = f.relative_to(ROOT).as_posix()

        text = f.read_text(encoding="utf-8")

        for m in RE_TRUNC.finditer(text):
            # the condition runs to the end of that line
            end = text.find("\n", m.end())
            line = text[text.rfind("\n", 0, m.start()) + 1:end]

            if "!cparams.dump.full_rows" not in line:
                missing.add(rel)

    return missing


def check_layer_inp() -> set[str]:
    missing: set[str] = set()

    for f in model_files():
        rel = f.relative_to(ROOT).as_posix()

        text = f.read_text(encoding="utf-8")

        # a builder without a layer loop has nothing to record
        if not re.search(r'for\s*\(\s*int\s+il\s*=\s*0;\s*il\s*<\s*n_layer', text):
            continue

        if not RE_TAP_TAPES.search(text) and "res->t_layer_inp[il]" not in text:
            missing.add(rel)

    return missing


def report(kind: str, needs: set[str], allow: set[str], allowlist: Path, hint: str) -> None:
    uncovered = needs - allow
    if uncovered:
        fail(f"{kind}: {len(uncovered)} file(s) not covered and not allowed:")
        for rel in sorted(uncovered):
            print(f"       {rel}", file=sys.stderr)
        print(f"       {hint}", file=sys.stderr)

    stale = allow - needs
    if stale:
        fail(f"{kind}: {len(stale)} allowlist entr(ies) are no longer needed; delete them from "
             f"{allowlist.relative_to(ROOT).as_posix()}:")
        for rel in sorted(stale):
            print(f"       {rel}", file=sys.stderr)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tap-allowlist", default="tests/dump-tap-allowlist.txt")
    ap.add_argument("--full-rows-allowlist", default="tests/dump-full-rows-allowlist.txt")
    ap.add_argument("--layer-inp-allowlist", default="tests/dump-layer-inp-allowlist.txt")
    args = ap.parse_args()

    tap_allow = load_allowlist(ROOT / args.tap_allowlist)
    rows_allow = load_allowlist(ROOT / args.full_rows_allowlist)
    inp_allow = load_allowlist(ROOT / args.layer_inp_allowlist)

    report("tap annotations", check_taps(), tap_allow,
           ROOT / args.tap_allowlist,
           "annotate the cb() call with a LLAMA_DUMP_TAP_* argument, or add the file to the allowlist")

    report("full-row support", check_full_rows(), rows_allow,
           ROOT / args.full_rows_allowlist,
           "add && !cparams.dump.full_rows to the condition, or add the file to the allowlist")

    report("layer-input taps", check_layer_inp(), inp_allow,
           ROOT / args.layer_inp_allowlist,
           "add res->t_layer_inp[il] = inpL; at the top of the layer loop, or add the file to the allowlist")

    if failures:
        print(f"{failures} check(s) failed", file=sys.stderr)
        return 1

    print("test-dump-tap-coverage-static: all checks passed "
          f"({len(tap_allow)} tap, {len(rows_allow)} full-row, {len(inp_allow)} layer-input allowlisted file(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
