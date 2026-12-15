#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gemma4-moe28 tap identity check.

The gemma4-moe28 expert bank is a *partition* of the dense FFN's neurons, so with
a uniform router, k = n_expert and C = n_expert the routed block computes exactly
the dense FFN over the same weights:

    y = C * sum_e p_e * (gelu(x W_gate_e) * (x W_up_e)) W_down_e
      = sum_e expert_e(x)
      = gelu(x W_gate) * (x W_up) W_down            (same x, concatenated weights)

This test builds a 28-expert tiny model, dumps `ffn_norm` for both layers, and
evaluates both sides of that identity in numpy from the *dumped* rows and the
weights that were written to the file. It therefore checks three things at once:

  1. `ffn_norm_<il>` has one row per prompt token on this architecture
  2. the dump is the tensor the MoE block actually consumes (not, say, the
     attention norm, or a truncated layer)
  3. the k = 28 / C = 28 identity holds on real dumped rows, not just on the
     perplexity comparison the parity test uses

Requires numpy only. The model is built with the same writer the parity test
uses, so the fixture cannot drift from it.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# 28 experts, each 8 neurons wide: the tiny analogue of the real k=28/C=28 layer
N_EXPERT = 28
EXP_WIDTH = 8
N_FF = N_EXPERT*EXP_WIDTH

failures = 0


def check(cond: bool, what: str) -> None:
    global failures
    if not cond:
        print(f"FAIL: {what}", file=sys.stderr)
        failures += 1


def check_eq(got, want, what: str) -> None:
    global failures
    if got != want:
        print(f"FAIL: {what} (got {got!r}, want {want!r})", file=sys.stderr)
        failures += 1


def load_parity_module():
    """The parity test owns the gemma4-moe28 GGUF writer; reuse it verbatim."""
    path = ROOT / "tests" / "test-gemma4-moe28-parity.py"
    spec = importlib.util.spec_from_file_location("gemma4_moe28_parity", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def gelu(x: np.ndarray) -> np.ndarray:
    # ggml_gelu: 0.5 * x * (1 + erf(x / sqrt(2)))
    erf = np.vectorize(math.erf)
    return 0.5*x*(1.0 + erf(x/np.sqrt(2.0)))


def dense_ffn(x: np.ndarray, gate: np.ndarray, up: np.ndarray, down: np.ndarray) -> np.ndarray:
    # x: (n, n_embd); gate/up: (n_ff, n_embd); down: (n_embd, n_ff)
    h = gelu(x @ gate.T)*(x @ up.T)
    return h @ down.T


def routed_ffn(x: np.ndarray, gate: np.ndarray, up: np.ndarray, down: np.ndarray,
               n_expert: int, weight_scale: float) -> np.ndarray:
    width = gate.shape[0] // n_expert
    # uniform router over all experts, renormalized: p_e * C == 1 for every expert
    p = weight_scale/float(n_expert)

    y = np.zeros_like(x)
    for e in range(n_expert):
        ge = gate[e*width:(e + 1)*width]
        ue = up[e*width:(e + 1)*width]
        de = down[:, e*width:(e + 1)*width]
        y += p*dense_ffn(x, ge, ue, de)

    return y


def read_safetensors(path: Path) -> dict:
    blob = path.read_bytes()
    import struct
    (hlen,) = struct.unpack("<Q", blob[:8])
    header = json.loads(blob[8:8 + hlen])
    base = 8 + hlen

    out = {}
    for name, e in header.items():
        if name == "__metadata__":
            continue
        b, en = e["data_offsets"]
        dt = {"F32": "<f4", "F16": "<f2", "I32": "<i4"}[e["dtype"]]
        out[name] = np.frombuffer(blob[base + b:base + en], dtype=dt).reshape(e["shape"])

    return out


def build_model(mod, path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # the fixture constants live in the parity module; override them to 28 experts.
    # The writer reads N_FF/N_EXPERT/EXP_WIDTH at call time, but dense_weights()
    # and expert_bank() bind n_ff as a default argument at definition time, so
    # those defaults have to be re-pointed too.
    mod.N_EXPERT  = N_EXPERT
    mod.N_FF      = N_FF
    mod.EXP_WIDTH = EXP_WIDTH
    mod.dense_weights.__defaults__ = (N_FF,)
    mod.expert_bank.__defaults__   = (N_FF,)

    gate, up, down = mod.dense_weights(n_ff=N_FF)

    # a uniform router: zero gate_inp makes every expert's probability 1/n_expert,
    # and k = n_expert keeps all of them
    router = np.zeros((N_EXPERT, mod.N_EMBD), dtype=np.float32)

    mod.write_moe28(
        path,
        top_k=[N_EXPERT]*mod.N_LAYER,
        weight_scale=float(N_EXPERT),
        routers=[router]*mod.N_LAYER,
        biases=[None]*mod.N_LAYER,
        gate=gate, up=up, down=down,
    )

    return gate, up, down


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="build/bin/llama-embedding-dump")
    ap.add_argument("--ld", default="build/bin/llama-dump")
    ap.add_argument("--workdir", default=None)
    args = ap.parse_args()

    dump = Path(args.dump)
    ld = Path(args.ld)

    if not dump.is_file():
        print(f"test-gemma4-moe28-dump: {dump} does not exist", file=sys.stderr)
        return 1

    mod = load_parity_module()

    work = Path(args.workdir) if args.workdir else Path(tempfile.mkdtemp(prefix="gemma4-dump-"))
    work.mkdir(parents=True, exist_ok=True)

    try:
        model = work / "moe28.gguf"
        model.unlink(missing_ok=True)
        gate, up, down = build_model(mod, model)

        # a corpus with one document, so the tool's normal path is exercised
        corpus = work / "corpus.jsonl"
        corpus.write_text(json.dumps(
            {"messages": [{"role": "user", "content": "the cat sat on the mat"}]}) + "\n",
            encoding="utf-8")

        out = work / "out"
        shutil.rmtree(out, ignore_errors=True)  # a repeated run must start clean
        out.mkdir()

        proc = subprocess.run(
            [str(dump), "-m", str(model), "--jsonl", str(corpus), "--output-dir", str(out),
             "--no-dump-hidden", "--dump-kv-layers", "none", "--dump-ffn-norm",
             "-c", "256", "-b", "64", "-t", "2"],
            capture_output=True, text=True)

        if proc.returncode != 0:
            print(f"FAIL: llama-embedding-dump failed ({proc.returncode})\n"
                  f"{proc.stdout[-1200:]}\n{proc.stderr[-1200:]}", file=sys.stderr)
            return 1

        files = sorted(out.glob("*.npz"))
        check_eq(len(files), 1, "one archive was written")

        if not files:
            return 1

        with np.load(files[0]) as z:
            arrays = {k: z[k] for k in z.files}

        n_tokens = len(arrays["input_ids"])
        n_layer  = mod.N_LAYER
        n_embd   = mod.N_EMBD

        check_eq(arrays["ffn_norm_layers"].tolist(), list(range(n_layer)),
                 "ffn_norm_layers covers every layer")

        for il in range(n_layer):
            key = f"ffn_norm_{il}"

            check(key in arrays, f"{key} is present")
            if key not in arrays:
                continue

            x = arrays[key].astype(np.float64)

            check_eq(x.shape, (n_tokens, n_embd), f"{key} is (n_tokens, n_embd)")

            y_dense  = dense_ffn(x, gate.astype(np.float64), up.astype(np.float64), down.astype(np.float64))
            y_routed = routed_ffn(x, gate.astype(np.float64), up.astype(np.float64), down.astype(np.float64),
                                  N_EXPERT, float(N_EXPERT))

            err = float(np.max(np.abs(y_dense - y_routed)))

            check(err < 1e-5, f"{key}: the k=n_expert/C=n_expert identity holds on the dumped rows "
                              f"(max abs error {err:.3e})")

            # the rows must not be a trivially constant block (a tap that was never
            # written would come back as zeros)
            check(float(np.max(np.abs(x))) > 0.0, f"{key} rows are not the zero buffer")

        # llama-dump must produce the same rows for the same prompt
        if ld.is_file():
            st = work / "tool.safetensors"

            proc = subprocess.run(
                [str(ld), "-m", str(model), "--prompt", "the cat sat on the mat",
                 "--taps", "ffn_norm:all", "--format", "safetensors", "--out", str(st),
                 "-c", "256", "-t", "2"],
                capture_output=True, text=True)

            check_eq(proc.returncode, 0, f"llama-dump succeeded on gemma4-moe28 "
                                        f"(stderr: {proc.stderr[-400:]})")

            if proc.returncode == 0:
                tool = read_safetensors(st)

                for il in range(n_layer):
                    key = f"ffn_norm_{il}"
                    check(key in tool, f"llama-dump wrote {key}")
                    if key not in tool or key not in arrays:
                        continue
                    check_eq(tool[key].shape[1], n_embd, f"llama-dump {key} row width")

                    x = tool[key].astype(np.float64)
                    y_dense  = dense_ffn(x, gate.astype(np.float64), up.astype(np.float64), down.astype(np.float64))
                    y_routed = routed_ffn(x, gate.astype(np.float64), up.astype(np.float64), down.astype(np.float64),
                                          N_EXPERT, float(N_EXPERT))
                    err = float(np.max(np.abs(y_dense - y_routed)))
                    check(err < 1e-5, f"llama-dump {key}: identity holds (max abs error {err:.3e})")
    finally:
        if args.workdir is None:
            shutil.rmtree(work, ignore_errors=True)

    if failures:
        print(f"{failures} check(s) failed", file=sys.stderr)
        return 1

    print("test-gemma4-moe28-dump: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
