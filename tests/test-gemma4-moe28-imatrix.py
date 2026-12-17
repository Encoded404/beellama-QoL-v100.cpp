#!/usr/bin/env python3
"""Tiered MoE expert banks must reach the imatrix collector.

The range op stores lo/hi/n_expert at int32 indices 0/4/8 of op_params. A reader
that treats those as packed bytes sees n_expert == 0 and silently skips every
routed pair, so the tiered banks end up with no importance data at all. This
test runs llama-imatrix on a tiny tiered model and requires nonzero counts for
every bank tensor.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gguf-py"))

_spec = importlib.util.spec_from_file_location(
    "gemma4_moe28_parity", ROOT / "tests" / "test-gemma4-moe28-parity.py")
parity = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(parity)

import gguf  # noqa: E402


def read_counts(dat: Path) -> dict[str, float]:
    reader = gguf.GGUFReader(str(dat))
    out: dict[str, float] = {}
    for t in reader.tensors:
        if not t.name.endswith(".counts"):
            continue
        name = t.name[: -len(".counts")]
        out[name] = float(np.asarray(t.data, dtype=np.float64).sum())
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--imatrix", type=Path, default=ROOT / "build" / "bin" / "llama-imatrix")
    args = ap.parse_args()

    if not args.imatrix.is_file():
        print(f"SKIP: {args.imatrix} not found; build llama-imatrix first")
        return 0

    gate, up, down = parity.dense_weights()
    zeros = np.zeros((parity.N_EXPERT, parity.N_EMBD), dtype=np.float32)
    orders = {"gate": [3, 0, 2, 1], "up": [1, 3, 0, 2], "down": [2, 1, 3, 0]}

    ok = True
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        text = tmp / "text.txt"
        text.write_text("the quick brown fox jumps over the lazy dog\n" * 4, encoding="utf-8")
        model = tmp / "tiered.gguf"
        parity.write_moe28_tiered(
            model, top_k=[2] * parity.N_LAYER, weight_scale=2.0, gating="softmax",
            routers=[zeros] * parity.N_LAYER, biases=[None] * parity.N_LAYER,
            gate=gate, up=up, down=down, orders=orders, cuts=[0, 2, 4])

        dat = tmp / "tiered.dat"
        import subprocess
        proc = subprocess.run(
            [str(args.imatrix), "-m", str(model), "-f", str(text), "-o", str(dat),
             "-c", "64", "-b", "64", "-ub", "64", "--chunks", "3", "-t", "1", "-ngl", "0"],
            capture_output=True, text=True)
        if proc.returncode != 0 or not dat.is_file():
            sys.stderr.write(proc.stdout[-4000:])
            sys.stderr.write(proc.stderr[-4000:])
            print("FAIL: llama-imatrix did not produce an imatrix")
            return 1

        counts = read_counts(dat)
        for il in range(parity.N_LAYER):
            for proj in ("gate", "up", "down"):
                for tier in range(2):
                    suffix = "" if tier == 0 else f"_t{tier}"
                    name = f"blk.{il}.ffn_{proj}_exps{suffix}.weight"
                    got = counts.get(name, 0.0)
                    good = got > 0.0
                    ok &= good
                    print(f"[{name}] counts = {got:g} {'PASS' if good else 'FAIL'}")

    # All-experts unit-weight SUM uses the dense gate/up path (flattened bank
    # weight in a regular MUL_MAT). Its per-expert imatrix stats must still be
    # recorded under the bank tensor name.
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        text = tmp / "text.txt"
        text.write_text("the quick brown fox jumps over the lazy dog\n" * 4, encoding="utf-8")
        model = tmp / "all-experts.gguf"
        id_orders = {proj: [0, 1, 2, 3] for proj in ("gate", "up", "down")}
        parity.write_moe28_tiered(
            model, top_k=[parity.N_EXPERT] * parity.N_LAYER, weight_scale=2.0, gating="sum",
            routers=[zeros] * parity.N_LAYER, biases=[None] * parity.N_LAYER,
            gate=gate, up=up, down=down, orders=id_orders, cuts=[0, 4])
        dat = tmp / "all.dat"
        import subprocess
        proc = subprocess.run(
            [str(args.imatrix), "-m", str(model), "-f", str(text), "-o", str(dat),
             "-c", "64", "-b", "64", "-ub", "64", "--chunks", "3", "-t", "1", "-ngl", "0"],
            capture_output=True, text=True)
        if proc.returncode != 0 or not dat.is_file():
            sys.stderr.write(proc.stdout[-4000:])
            sys.stderr.write(proc.stderr[-4000:])
            print("FAIL: llama-imatrix did not produce an imatrix for all-experts")
            return 1
        counts = read_counts(dat)
        for il in range(parity.N_LAYER):
            for proj in ("gate", "up", "down"):
                name = f"blk.{il}.ffn_{proj}_exps.weight"
                got = counts.get(name, 0.0)
                good = got > 0.0
                ok &= good
                print(f"[{name} all-experts] counts = {got:g} {'PASS' if good else 'FAIL'}")

    print("all cases passed" if ok else "some cases failed")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
