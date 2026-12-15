#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
End-to-end parity tests for the gemma4-moe28 architecture.

Because the expert bank is a partition of the dense neurons rather than a new
function, these identities hold and can be checked without the real checkpoint:

  1. uniform router, k = n_expert, C = n_expert (softmax gating)
     => y = sum_e expert_e(x) = the dense FFN over the same weights

  2. any router, k = 1, C = 2 (softmax gating)
     => y = 2 * expert_selected(x), i.e. the selected expert with its down projection
        scaled by 2

  3. mixed per-layer k, C = 2 (softmax gating)
     => layer 0 (k = 1) is 2 * expert_selected(x) while layer 1 (k = n_expert) is
        0.5 * sum_e expert_e(x); the equivalent dense model needs two different FFN
        widths and two different down scalings, so a runtime that used one k for every
        layer cannot match it

  4. unit-weight (sum) gating, saturated router, k = 2
     => y = sum of the two experts the router ranks first, each with weight 1. The
        router logits here are far enough apart that softmax underflows every expert
        but the argmax to exactly zero, which is the regime where a top-k taken on
        probabilities is decided by argsort tie order instead of by the router.

  5. unit-weight gating, same ranking with 100x smaller logits
     => the same answer: a router that only ranks cannot depend on its logit scale.

  6. unit-weight gating with per-layer k, and 7. with k = n_expert
     => each layer is the dense FFN restricted to its own selected experts, with no
        mixture scale in the file at all.

Each case builds two tiny models that differ only in their FFN and requires
llama-perplexity to score them identically. Together they cover the tensor layout
[out, in] -> {in, out, expert}, the GELU placement, the down-projection orientation, the
per-layer k metadata, the router bias, both gating functions (softmax/top-k/renormalise
and rank/unit-weight), the weight scale C, and the position of the FFN inside the layer
(ffn_norm in, shared post-FFN norm out).

Only numpy is required; no torch, no checkpoint.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gguf-py"))
import gguf  # noqa: E402


# tiny but structurally faithful: two layers, one sliding and one full attention
N_LAYER    = 2
N_EMBD     = 64
N_HEAD     = 4
N_HEAD_KV  = 2
N_HEAD_DIM = 16
N_FF       = 128
N_EXPERT   = 4
EXP_WIDTH  = N_FF // N_EXPERT
N_VOCAB    = 259  # <unk>, <s>, </s> and 256 byte fallback pieces
RNG_SEED   = 1234


def shared_tensors() -> dict[str, np.ndarray]:
    """
    Everything except the FFN, identical in every model here.

    Tensors are given in checkpoint order [out, in]: gguf-py reverses the dimensions
    when writing, so this becomes {in, out} in the file.
    """
    g = np.random.default_rng(RNG_SEED)
    t: dict[str, np.ndarray] = {}

    t["token_embd.weight"]  = g.normal(0.0, 0.05, (N_VOCAB, N_EMBD)).astype(np.float32)
    t["output_norm.weight"] = np.ones(N_EMBD, dtype=np.float32)
    t["rope_freqs.weight"]  = np.ones(N_HEAD_DIM // 2, dtype=np.float32)

    for il in range(N_LAYER):
        p = f"blk.{il}."
        t[p + "attn_norm.weight"]           = np.ones(N_EMBD, dtype=np.float32)
        t[p + "attn_q.weight"]              = g.normal(0.0, 0.05, (N_HEAD * N_HEAD_DIM, N_EMBD)).astype(np.float32)
        t[p + "attn_k.weight"]              = g.normal(0.0, 0.05, (N_HEAD_KV * N_HEAD_DIM, N_EMBD)).astype(np.float32)
        t[p + "attn_v.weight"]              = g.normal(0.0, 0.05, (N_HEAD_KV * N_HEAD_DIM, N_EMBD)).astype(np.float32)
        t[p + "attn_output.weight"]         = g.normal(0.0, 0.05, (N_EMBD, N_HEAD * N_HEAD_DIM)).astype(np.float32)
        t[p + "attn_q_norm.weight"]         = np.ones(N_HEAD_DIM, dtype=np.float32)
        t[p + "attn_k_norm.weight"]         = np.ones(N_HEAD_DIM, dtype=np.float32)
        t[p + "post_attention_norm.weight"] = np.ones(N_EMBD, dtype=np.float32)
        t[p + "ffn_norm.weight"]            = np.ones(N_EMBD, dtype=np.float32)
        t[p + "post_ffw_norm.weight"]       = np.ones(N_EMBD, dtype=np.float32)

    return t


def dense_weights(n_ff: int = N_FF) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A dense FFN in checkpoint order: gate/up [n_ff, n_embd], down [n_embd, n_ff]."""
    g = np.random.default_rng(RNG_SEED + 1)
    gate = g.normal(0.0, 0.05, (n_ff, N_EMBD)).astype(np.float32)
    up   = g.normal(0.0, 0.05, (n_ff, N_EMBD)).astype(np.float32)
    down = g.normal(0.0, 0.05, (N_EMBD, n_ff)).astype(np.float32)
    return gate, up, down


def expert_bank(w: np.ndarray, n_ff: int = N_FF) -> np.ndarray:
    """
    Split a dense [out, in] weight into the llama.cpp expert layout [n_expert, out, in].

    gguf-py reverses this to {in, out, n_expert}, which is what the runtime loads.
    """
    width = n_ff // N_EXPERT
    if w.shape[0] == n_ff:
        # gate/up: the expert's neurons are rows
        return np.stack([w[e * width:(e + 1) * width] for e in range(N_EXPERT)], axis=0)
    # down: the expert's neurons are columns
    return np.stack([w[:, e * width:(e + 1) * width] for e in range(N_EXPERT)], axis=0)


def new_writer(path: Path, arch: gguf.MODEL_ARCH, n_ff: int | list[int]) -> gguf.GGUFWriter:
    writer = gguf.GGUFWriter(path, arch=gguf.MODEL_ARCH_NAMES[arch])
    writer.add_name(f"{gguf.MODEL_ARCH_NAMES[arch]}-tiny")
    writer.add_context_length(256)
    writer.add_embedding_length(N_EMBD)
    writer.add_block_count(N_LAYER)
    writer.add_feed_forward_length(n_ff)
    writer.add_head_count(N_HEAD)
    writer.add_head_count_kv(N_HEAD_KV)
    writer.add_key_length(N_HEAD_DIM)
    writer.add_value_length(N_HEAD_DIM)
    writer.add_rope_dimension_count(N_HEAD_DIM)
    writer.add_rope_freq_base(10000.0)
    writer.add_sliding_window(8)
    writer.add_sliding_window_pattern([True, False])
    writer.add_key_length_swa(N_HEAD_DIM)
    writer.add_value_length_swa(N_HEAD_DIM)
    writer.add_embedding_length_per_layer_input(0)
    writer.add_layer_norm_rms_eps(1e-6)
    writer.add_final_logit_softcapping(30.0)

    writer.add_tokenizer_model("llama")
    tokens = [b"<unk>", b"<s>", b"</s>"] + [f"<0x{b:02X}>".encode() for b in range(256)]
    types = [gguf.TokenType.UNKNOWN, gguf.TokenType.CONTROL, gguf.TokenType.CONTROL] + \
            [gguf.TokenType.BYTE] * 256
    writer.add_token_list(tokens)
    writer.add_token_scores([0.0] * N_VOCAB)
    writer.add_token_types(types)
    writer.add_bos_token_id(1)
    writer.add_eos_token_id(2)
    writer.add_unk_token_id(0)
    return writer


def write_moe28(path: Path, *, top_k: list[int], weight_scale: float | None = None,
                gating: str = "softmax",
                routers: list[np.ndarray], biases: list[np.ndarray | None],
                gate: np.ndarray, up: np.ndarray, down: np.ndarray) -> None:
    """
    Write one gemma4-moe28 GGUF.

    gating = "softmax" writes expert_weights_scale and expects weight_scale;
    gating = "sum" writes no scale at all, because the unit-weight sum has none and the
    loader rejects a file that states both.
    """
    writer = new_writer(path, gguf.MODEL_ARCH.GEMMA4_MOE28, [EXP_WIDTH] * N_LAYER)
    writer.add_expert_count(N_EXPERT)
    writer.add_expert_used_count(top_k)
    writer.add_expert_feed_forward_length(EXP_WIDTH)

    if gating == "sum":
        if weight_scale is not None and weight_scale not in (0.0, 1.0):
            raise ValueError("sum gating takes no mixture scale")
        writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SUM)
    else:
        if weight_scale is None:
            raise ValueError("softmax gating needs a weight_scale")
        writer.add_expert_weights_scale(float(weight_scale))
        writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SOFTMAX)

    tensors = shared_tensors()
    for il in range(N_LAYER):
        p = f"blk.{il}."
        tensors[p + "ffn_gate_inp.weight"]  = routers[il]                 # [n_expert, n_embd]
        tensors[p + "ffn_gate_exps.weight"] = expert_bank(gate)
        tensors[p + "ffn_up_exps.weight"]   = expert_bank(up)
        tensors[p + "ffn_down_exps.weight"] = expert_bank(down)
        if biases[il] is not None:
            tensors[p + "ffn_gate_inp.bias"] = biases[il]

    for name, data in tensors.items():
        writer.add_tensor(name, data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def expert_subset_dense(gate: np.ndarray, up: np.ndarray, down: np.ndarray,
                        experts: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    A dense FFN whose neurons are exactly the union of `experts`, in that order.

    A dense gated MLP sums over its neurons, so taking gate/up rows together with the
    matching down columns preserves the output. That lets one dense model stand for the
    *sum* of an arbitrary (non-contiguous) subset of the partition, which is what the
    unit-weight gating mode computes.
    """
    rows = np.concatenate([np.arange(e * EXP_WIDTH, (e + 1) * EXP_WIDTH) for e in experts])
    return gate[rows], up[rows], down[:, rows]


def write_dense(path: Path, *, gates: list[np.ndarray], ups: list[np.ndarray],
                downs: list[np.ndarray]) -> None:
    """One dense FFN per layer, so the layers may have different widths."""
    n_ff = [g.shape[0] for g in gates]
    writer = new_writer(path, gguf.MODEL_ARCH.GEMMA4, n_ff if len(set(n_ff)) > 1 else n_ff[0])

    tensors = shared_tensors()
    for il in range(N_LAYER):
        p = f"blk.{il}."
        tensors[p + "ffn_gate.weight"] = gates[il]
        tensors[p + "ffn_up.weight"]   = ups[il]
        tensors[p + "ffn_down.weight"] = downs[il]

    for name, data in tensors.items():
        writer.add_tensor(name, data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


PPL_RE = re.compile(r"Final estimate: PPL = ([0-9.]+)")


def run_perplexity(binary: Path, model: Path, text: Path) -> float:
    cmd = [str(binary), "-m", str(model), "-f", str(text),
           "-c", "64", "-b", "64", "-ub", "64", "--chunks", "1", "-t", "1", "-ngl", "0"]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout[-8000:])
        sys.stderr.write(proc.stderr[-8000:])
        raise SystemExit(f"llama-perplexity failed for {model}")
    m = PPL_RE.search(proc.stdout + proc.stderr)
    if m is None:
        sys.stderr.write(proc.stdout[-8000:])
        sys.stderr.write(proc.stderr[-8000:])
        raise SystemExit(f"no perplexity estimate in the output for {model}")
    return float(m.group(1))


def compare(binary: Path, text: Path, label: str, moe: Path, dense: Path) -> bool:
    ppl_moe = run_perplexity(binary, moe, text)
    ppl_dense = run_perplexity(binary, dense, text)
    rel = abs(ppl_moe - ppl_dense) / max(abs(ppl_dense), 1e-12)
    print(f"[{label}] moe28 PPL = {ppl_moe:.6f}  equivalent PPL = {ppl_dense:.6f}  rel = {rel:.3e}")
    # the two computations group the same products differently at most, so they must
    # agree to floating-point reassociation rather than merely approximately
    ok = rel <= 1e-4
    print(f"[{label}] {'PASS' if ok else 'FAIL'}")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--perplexity", type=Path, default=ROOT / "build" / "bin" / "llama-perplexity")
    args = ap.parse_args()

    if not args.perplexity.is_file():
        print(f"SKIP: {args.perplexity} not found; build llama-perplexity first")
        return

    gate, up, down = dense_weights()
    selected = 2
    sl = slice(selected * EXP_WIDTH, (selected + 1) * EXP_WIDTH)

    zeros = np.zeros((N_EXPERT, N_EMBD), dtype=np.float32)
    pinned_bias = np.full(N_EXPERT, -100.0, dtype=np.float32)
    pinned_bias[selected] = 100.0

    ok = True
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        text = tmp / "text.txt"
        text.write_text("the quick brown fox jumps over the lazy dog\n" * 4, encoding="utf-8")

        # case 1: k = n_expert, C = n_expert, uniform router => the dense FFN
        write_moe28(tmp / "case1-moe28.gguf", top_k=[N_EXPERT] * N_LAYER, weight_scale=float(N_EXPERT),
                    routers=[zeros] * N_LAYER, biases=[None] * N_LAYER, gate=gate, up=up, down=down)
        write_dense(tmp / "case1-dense.gguf",
                    gates=[gate] * N_LAYER, ups=[up] * N_LAYER, downs=[down] * N_LAYER)
        ok &= compare(args.perplexity, text, "k=n_expert C=n_expert",
                      tmp / "case1-moe28.gguf", tmp / "case1-dense.gguf")

        # case 2: k = 1, C = 2, router bias pinned to expert 2 => that expert, scaled by 2
        write_moe28(tmp / "case2-moe28.gguf", top_k=[1] * N_LAYER, weight_scale=2.0,
                    routers=[zeros] * N_LAYER, biases=[pinned_bias] * N_LAYER,
                    gate=gate, up=up, down=down)
        write_dense(tmp / "case2-dense.gguf",
                    gates=[gate[sl]] * N_LAYER, ups=[up[sl]] * N_LAYER,
                    downs=[2.0 * down[:, sl]] * N_LAYER)
        ok &= compare(args.perplexity, text, "k=1 C=2 single expert",
                      tmp / "case2-moe28.gguf", tmp / "case2-dense.gguf")

        # case 3: k differs per layer (1 then n_expert), C = 2 => the two layers need two
        # different dense FFNs, so a single global k cannot reproduce this model
        write_moe28(tmp / "case3-moe28.gguf", top_k=[1, N_EXPERT], weight_scale=2.0,
                    routers=[zeros] * N_LAYER, biases=[pinned_bias, None],
                    gate=gate, up=up, down=down)
        write_dense(tmp / "case3-dense.gguf",
                    gates=[gate[sl], gate], ups=[up[sl], up],
                    downs=[2.0 * down[:, sl], 0.5 * down])
        ok &= compare(args.perplexity, text, "mixed per-layer k",
                      tmp / "case3-moe28.gguf", tmp / "case3-dense.gguf")

        # --- unit-weight (sum) gating -------------------------------------------
        # The router bias pins the top-2 to experts {1, 3} for every token. Under the
        # softmax path this same router collapses to softmax = [0, 1, 0, 0], so top-k
        # becomes {1, 0}: the second slot is decided by argsort tie order on exact
        # zeros, not by the router. Under sum gating the router still ranks and both
        # selected experts add with weight 1.
        hot_bias = np.array([0.0, 400.0, 0.0, 100.0], dtype=np.float32)
        g_13, u_13, d_13 = expert_subset_dense(gate, up, down, [1, 3])

        # case 4: saturated router, k = 2 => expert 1 + expert 3
        write_moe28(tmp / "case4-moe28.gguf", top_k=[2] * N_LAYER, gating="sum",
                    routers=[zeros] * N_LAYER, biases=[hot_bias] * N_LAYER,
                    gate=gate, up=up, down=down)
        write_dense(tmp / "case4-dense.gguf",
                    gates=[g_13] * N_LAYER, ups=[u_13] * N_LAYER, downs=[d_13] * N_LAYER)
        ok &= compare(args.perplexity, text, "sum: saturated router, k=2",
                      tmp / "case4-moe28.gguf", tmp / "case4-dense.gguf")

        # case 5: the same ranking with 100x smaller logits must give the same answer:
        # a router that only ranks cannot depend on its own logit scale
        cool_bias = (hot_bias / 100.0).astype(np.float32)
        write_moe28(tmp / "case5-moe28.gguf", top_k=[2] * N_LAYER, gating="sum",
                    routers=[zeros] * N_LAYER, biases=[cool_bias] * N_LAYER,
                    gate=gate, up=up, down=down)
        ok &= compare(args.perplexity, text, "sum: router scale invariance",
                      tmp / "case5-moe28.gguf", tmp / "case4-dense.gguf")

        # case 6: sum gating with per-layer k (2 then n_expert) => each layer is the
        # dense FFN restricted to its own selected experts
        write_moe28(tmp / "case6-moe28.gguf", top_k=[2, N_EXPERT], gating="sum",
                    routers=[zeros] * N_LAYER, biases=[hot_bias, None],
                    gate=gate, up=up, down=down)
        write_dense(tmp / "case6-dense.gguf",
                    gates=[g_13, gate], ups=[u_13, up], downs=[d_13, down])
        ok &= compare(args.perplexity, text, "sum: mixed per-layer k",
                      tmp / "case6-moe28.gguf", tmp / "case6-dense.gguf")

        # case 7: k = n_expert under sum gating is the whole partition, with no mixture
        # scale anywhere in the file
        write_moe28(tmp / "case7-moe28.gguf", top_k=[N_EXPERT] * N_LAYER, gating="sum",
                    routers=[zeros] * N_LAYER, biases=[None] * N_LAYER,
                    gate=gate, up=up, down=down)
        ok &= compare(args.perplexity, text, "sum: full partition",
                      tmp / "case7-moe28.gguf", tmp / "case1-dense.gguf")

    if not ok:
        raise SystemExit("FAIL: gemma4-moe28 does not reproduce the equivalent dense FFN")


if __name__ == "__main__":
    main()
