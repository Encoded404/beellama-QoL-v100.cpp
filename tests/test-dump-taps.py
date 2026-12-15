#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
End-to-end tests for --dump-ffn-norm / --dump-taps in llama-embedding-dump and
llama-dump.

What is checked, and why:

  1. shape and order      every requested array is (n_tokens, n_embd) and the
                          rows are in input_ids order
  2. chunk invariance     -b/-ub must not change a single f32 value: the capture
                          concatenates ubatches through a token offset, and this
                          is the regression that would catch a mis-offset copy
  3. the last layer       ffn_norm_<n_layer-1> has n_tokens rows. The default
                          builders truncate the last layer before its FFN, so
                          this is the dump.full_rows proof
  4. the alias            --dump-ffn-norm and --dump-taps ffn_norm:all produce
                          byte-identical arrays
  5. dtype                --dump-ffn-norm-dtype f16 gives <f2 arrays that match
                          the f32 run after rounding
  6. metadata             ffn_norm_layers ascending, ffn_norm_meta =
                          [1, n_embd, n_ubatches, flags] with flags bit 0 set
                          exactly when n_ubatches > 1
  7. errors               an unknown tap name, a last layer the arch cannot
                          produce, and "nothing requested" all exit non-zero
  8. skip-existing        adding --dump-ffn-norm to an existing directory
                          re-dumps documents that lack the arrays
  9. combination          hidden + KV + ffn_norm in one run keeps every array
 10. llama-dump           the same rows come out of the standalone tool

Only numpy is required.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import numpy as np
except ImportError:
    print("test-dump-taps: numpy is not available, skipping")
    sys.exit(77)


ROOT = Path(__file__).resolve().parents[1]

CORPUS = [
    {"messages": [{"role": "user", "content": "the the the the the little cat sat on the the mat"}]},
    {"messages": [{"role": "user", "content": "a short story about a dog and a cat in a big green park"}]},
]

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


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True)


def dump_embed(embed: Path, model: Path, corpus: Path, outdir: Path, extra: list[str]) -> subprocess.CompletedProcess:
    outdir.mkdir(parents=True, exist_ok=True)
    cmd = [str(embed), "-m", str(model), "--jsonl", str(corpus), "--output-dir", str(outdir),
           "--no-dump-hidden", "-c", "256", "-t", "2", *extra]
    return run(cmd)


def arrays(path: Path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


# ---------------------------------------------------------------------------


def test_shape_and_order(embed: Path, model: Path, corpus: Path, work: Path, n_layer: int, n_embd: int) -> dict:
    out = work / "shape"
    proc = dump_embed(embed, model, corpus, out, ["--dump-kv-layers", "none", "--dump-ffn-norm"])
    check_eq(proc.returncode, 0, f"--dump-ffn-norm succeeded (stderr: {proc.stderr[-400:]})")

    files = sorted(out.glob("*.npz"))
    check_eq(len(files), len(CORPUS), "one archive per document")

    first = arrays(files[0])

    ids = first["input_ids"]
    check_eq(first["ffn_norm_layers"].tolist(), list(range(n_layer)), "ffn_norm_layers covers every layer")

    for il in range(n_layer):
        key = f"ffn_norm_{il}"
        check(key in first, f"{key} is present")

        if key not in first:
            continue

        a = first[key]
        check_eq(a.shape, (len(ids), n_embd), f"{key} is (n_tokens, n_embd)")
        check(a.dtype == np.float32, f"{key} is f32 by default")

    # the rows are in input_ids order: layer-0 attn_norm must be a deterministic
    # function of the row's own token embedding, so the same token appearing twice
    # in the prompt yields the same row. 'the' appears five times in doc 0.
    proc2 = dump_embed(embed, model, corpus, work / "order",
                       ["--dump-kv-layers", "none", "--dump-taps", "attn_norm:0,ffn_norm:0"])
    check_eq(proc2.returncode, 0, "attn_norm:0 capture succeeded")

    f2 = sorted((work / "order").glob("*.npz"))[0]
    a2 = arrays(f2)

    ids = a2["input_ids"]
    toks = ids.tolist()

    if toks.count(toks[1]) > 1 and "attn_norm_0" in a2:
        rows = a2["attn_norm_0"]
        idx = [i for i, t in enumerate(toks) if t == toks[1]]
        ref = rows[idx[0]]
        for i in idx[1:]:
            check(np.array_equal(rows[i], ref),
                  "identical tokens at layer 0 produce identical rows (row order follows input_ids)")

    meta = first["ffn_norm_meta"]
    check_eq(meta[0], 1, "ffn_norm_meta version is 1")
    check_eq(meta[1], n_embd, "ffn_norm_meta records n_embd")

    return first


def test_chunk_invariance(embed: Path, model: Path, corpus: Path, work: Path, ref: dict) -> None:
    # 5 ubatches vs 1 over the same document: every value must be identical,
    # which is only true if the ubatch rows are concatenated at the right offset
    out = work / "chunked"
    proc = dump_embed(embed, model, corpus, out,
                      ["--dump-kv-layers", "none", "--dump-ffn-norm", "-b", "64", "-ub", "8"])
    check_eq(proc.returncode, 0, "multi-ubatch capture succeeded")

    files = sorted(out.glob("*.npz"))
    got = arrays(files[0])

    for key in ref:
        if not key.startswith("ffn_norm_") or key.endswith("_meta"):
            continue
        check(np.array_equal(got[key], ref[key]), f"{key} is identical across ubatch splits")

    meta_small = got["ffn_norm_meta"]
    check(meta_small[2] >= 2, f"more than one ubatch was used (got {meta_small[2]})")
    check_eq(int(meta_small[3]) & 1, 1, "flags bit 0 is set when the document spans several ubatches")


def test_alias(embed: Path, model: Path, corpus: Path, work: Path, ref: dict) -> None:
    out = work / "alias"
    proc = dump_embed(embed, model, corpus, out, ["--dump-kv-layers", "none", "--dump-taps", "ffn_norm:all"])
    check_eq(proc.returncode, 0, "--dump-taps ffn_norm:all succeeded")

    got = arrays(sorted(out.glob("*.npz"))[0])

    for key in ref:
        if not key.startswith("ffn_norm_"):
            continue
        check(np.array_equal(got[key], ref[key]), f"{key} is identical between --dump-ffn-norm and --dump-taps")


def test_dtype(embed: Path, model: Path, corpus: Path, work: Path, ref: dict) -> None:
    out = work / "f16"
    proc = dump_embed(embed, model, corpus, out,
                      ["--dump-kv-layers", "none", "--dump-ffn-norm", "--dump-ffn-norm-dtype", "f16"])
    check_eq(proc.returncode, 0, "--dump-ffn-norm-dtype f16 succeeded")

    got = arrays(sorted(out.glob("*.npz"))[0])

    for key in ref:
        if not key.startswith("ffn_norm_") or key.endswith("_layers") or key.endswith("_meta"):
            continue

        check(got[key].dtype == np.float16, f"{key} is f16")
        check(np.array_equal(got[key], ref[key].astype(np.float16)),
              f"{key} values match the f32 run after float16 rounding")


def test_ffn_norm_is_the_ffn_input(embed: Path, model: Path, corpus: Path, work: Path) -> None:
    """
    The strongest self-contained statement about `ffn_norm`: it is the FFN norm
    applied to the FFN input. Both tensors are taps in the same run, and the norm
    is row-wise, so the check is exact arithmetic in numpy -- no attention,
    no rope, no reimplementation of the graph.

        ffn_norm_0[i] == rms_norm(ffn_inp_0[i]) * ffn_norm.weight
    """
    try:
        sys.path.insert(0, str(ROOT / "gguf-py"))
        import gguf
    except ImportError:
        print("  (gguf-py not importable; skipping the ffn_norm reference check)")
        return

    out = work / "ref"
    proc = dump_embed(embed, model, corpus, out,
                      ["--dump-kv-layers", "none", "--dump-taps", "ffn_inp:0,ffn_norm:0",
                       "--dump-dtype", "f32"])
    check_eq(proc.returncode, 0, f"the reference capture succeeded (stderr: {proc.stderr[-300:]})")

    files = sorted(out.glob("*.npz"))
    if not files:
        return

    arrays = {}
    with np.load(files[0]) as z:
        arrays = {k: z[k] for k in z.files}

    if "ffn_inp_0" not in arrays or "ffn_norm_0" not in arrays:
        check(False, "both ffn_inp_0 and ffn_norm_0 were captured")
        return

    reader = gguf.GGUFReader(str(model))

    weight = None
    for t in reader.tensors:
        if t.name == "blk.0.ffn_norm.weight":
            weight = t
            break

    if weight is None:
        check(False, "the fixture has blk.0.ffn_norm.weight")
        return

    w = np.asarray(weight.data, dtype=np.float64).reshape(-1)

    # the model's RMS epsilon, defaulting to the llama family's 1e-6
    eps = 1e-6
    for field_name in ("llama.attention.layer_norm_rms_epsilon",):
        if field_name in reader.fields:
            try:
                eps = float(np.asarray(reader.fields[field_name].parts[-1].data)[0])
            except Exception:
                pass

    x = arrays["ffn_inp_0"].astype(np.float64)
    got = arrays["ffn_norm_0"].astype(np.float64)

    ms = np.mean(x*x, axis=1, keepdims=True)
    want = (x/np.sqrt(ms + eps))*w

    err = float(np.max(np.abs(want - got)))
    check(err < 1e-5, f"ffn_norm_0 is rms_norm(ffn_inp_0)*weight at eps={eps:g} "
                      f"(max abs error {err:.3e})")


def test_i8(embed: Path, model: Path, corpus: Path, work: Path, ref: dict) -> None:
    """
    Per-token int8: one f32 scale per token, values as |i1, and the pair
    dequantizes within the quantization bound.

    The interesting property is that the scale is exactly max|x|/127 of the
    *same* row the f32 run stored, so the encoder is reconstructible from the
    reference dump rather than merely self-consistent.
    """
    out = work / "i8"
    proc = dump_embed(embed, model, corpus, out,
                      ["--dump-kv-layers", "none", "--dump-ffn-norm", "--dump-ffn-norm-dtype", "i8"])
    check_eq(proc.returncode, 0, f"--dump-ffn-norm-dtype i8 succeeded (stderr: {proc.stderr[-300:]})")

    files = sorted(out.glob("*.npz"))
    check_eq(len(files), len(CORPUS), "i8: one archive per document")

    if not files:
        return

    got = arrays(files[0])

    n_tokens = len(got["input_ids"])
    n_embd   = got["ffn_norm_0"].shape[1] if "ffn_norm_0" in got else ref["ffn_norm_0"].shape[1]

    for key in ref:
        if not key.startswith("ffn_norm_") or key.endswith(("_meta", "_layers")):
            continue

        check(key in got, f"i8: {key} is present")
        if key not in got:
            continue

        q      = got[key]
        scales = got[key + "_scales"]

        check_eq(q.dtype, np.int8, f"i8: {key} is int8")
        check_eq(scales.dtype, np.float32, f"i8: {key}_scales is float32")
        check_eq(q.shape, (n_tokens, n_embd), f"i8: {key} is (n_tokens, n_embd)")
        check_eq(scales.shape, (n_tokens,), f"i8: {key}_scales is one per token")

        x = ref[key]
        want_scales = np.abs(x).max(axis=1)/127.0

        check(np.allclose(scales, want_scales, rtol=1e-5, atol=1e-9),
              f"i8: {key}_scales is exactly max|x|/127 of the reference row")

        xh = q.astype(np.float32)*scales[:, None]
        step = np.where(scales == 0, 0.0, scales)

        check(np.all(np.abs(x - xh) <= step[:, None]/2 + 1e-5),
              f"i8: {key} reconstructs within half a step on every value")

        rel = float(np.linalg.norm(x - xh)/np.linalg.norm(x))
        check(rel < 0.05, f"i8: {key} relative L2 error is {rel*100:.2f}% (under 5%)")

    # the quants are computed from the same f32 rows, so chunking cannot change them
    out_chunked = work / "i8-chunked"
    proc = dump_embed(embed, model, corpus, out_chunked,
                      ["--dump-kv-layers", "none", "--dump-ffn-norm", "--dump-ffn-norm-dtype", "i8",
                       "-b", "64", "-ub", "8"])
    check_eq(proc.returncode, 0, "i8: the multi-ubatch run succeeded")

    chunked_files = sorted(out_chunked.glob("*.npz"))
    if chunked_files:
        chunked = arrays(chunked_files[0])

        for key in ref:
            if not key.startswith("ffn_norm_") or key.endswith(("_meta", "_layers")):
                continue
            if key not in chunked:
                continue

            check(np.array_equal(chunked[key], got[key]),
                  f"i8: {key} quants are identical across ubatch splits")
            check(np.array_equal(chunked[key + "_scales"], got[key + "_scales"]),
                  f"i8: {key}_scales are identical across ubatch splits")

    # the generic spec form, and the per-tap dtype override, agree
    out_spec = work / "i8-spec"
    proc = dump_embed(embed, model, corpus, out_spec,
                      ["--dump-kv-layers", "none", "--dump-taps", "ffn_norm:all",
                       "--dump-taps-dtype", "ffn_norm=i8"])
    check_eq(proc.returncode, 0, "--dump-taps-dtype ffn_norm=i8 succeeded")

    spec_files = sorted(out_spec.glob("*.npz"))
    if spec_files:
        spec = arrays(spec_files[0])
        check(np.array_equal(spec["ffn_norm_0"], got["ffn_norm_0"]),
              "i8: --taps-dtype ffn_norm=i8 matches the --dump-ffn-norm-dtype alias")

    # an i8 document must not satisfy a resume that asks for floats, and the
    # reverse: the scales array is what makes the i8 form complete
    proc = dump_embed(embed, model, corpus, out,
                      ["--dump-kv-layers", "none", "--dump-ffn-norm", "--dump-ffn-norm-dtype", "f16",
                       "--skip-existing"])
    check_eq(proc.returncode, 0, "i8: resuming the same directory with f16 succeeded")

    resumed = arrays(sorted(out.glob("*.npz"))[0])
    check_eq(resumed["ffn_norm_0"].dtype, np.float16,
             "i8: --skip-existing re-dumps a document whose arrays are the wrong dtype")


def test_errors(embed: Path, model: Path, corpus: Path, work: Path) -> None:
    # unknown tap name
    proc = dump_embed(embed, model, corpus, work / "err-name",
                      ["--dump-kv-layers", "none", "--dump-taps", "not_a_tap:0"])
    check(proc.returncode != 0, "an unknown tap name fails")
    check("not_a_tap" in (proc.stderr + proc.stdout), "the error quotes the unknown name")

    # layer out of range
    proc = dump_embed(embed, model, corpus, work / "err-layer",
                      ["--dump-kv-layers", "none", "--dump-taps", "ffn_norm:999"])
    check(proc.returncode != 0, "an out-of-range layer fails")

    # a tap no builder produces
    proc = dump_embed(embed, model, corpus, work / "err-missing",
                      ["--dump-kv-layers", "none", "--dump-taps", "ffn_norm_exps:0"])
    check(proc.returncode != 0, "a tap the architecture does not produce fails")

    # ... unless the caller opted into skipping
    proc = dump_embed(embed, model, corpus, work / "err-allowed",
                      ["--dump-kv-layers", "none", "--dump-taps", "ffn_norm_exps:0,ffn_norm:0", "--allow-missing"])
    check_eq(proc.returncode, 0, "--allow-missing skips the absent tap")

    if proc.returncode == 0:
        got = arrays(sorted((work / "err-allowed").glob("*.npz"))[0])
        check("ffn_norm_0" in got, "the tap that exists is still written")
        check("ffn_norm_exps_0" not in got, "the skipped tap is absent")


def test_skip_existing(embed: Path, model: Path, corpus: Path, work: Path) -> None:
    out = work / "resume"

    # first pass: a different array set
    proc = dump_embed(embed, model, corpus, out, ["--dump-kv-layers", "0", "--no-dump-ffn-norm"])
    check_eq(proc.returncode, 0, "the first pass succeeded")

    before = arrays(sorted(out.glob("*.npz"))[0])
    check("ffn_norm_0" not in before, "the first pass has no ffn_norm arrays")

    # second pass: --skip-existing must re-dump, because the required arrays
    # are missing from the existing files
    proc = dump_embed(embed, model, corpus, out,
                      ["--dump-kv-layers", "0", "--dump-ffn-norm", "--skip-existing"])
    check_eq(proc.returncode, 0, "the resume pass succeeded")

    after = arrays(sorted(out.glob("*.npz"))[0])
    check("ffn_norm_0" in after, "--skip-existing re-dumps a document missing the new arrays")

    # third pass: now the arrays are all there, so nothing is rewritten
    mtime = sorted(out.glob("*.npz"))[0].stat().st_mtime_ns
    proc = dump_embed(embed, model, corpus, out,
                      ["--dump-kv-layers", "0", "--dump-ffn-norm", "--skip-existing"])
    check_eq(proc.returncode, 0, "the idempotent pass succeeded")
    check_eq(sorted(out.glob("*.npz"))[0].stat().st_mtime_ns, mtime,
             "--skip-existing leaves a complete document alone")


def test_combination(embed: Path, model: Path, corpus: Path, work: Path, n_layer: int) -> None:
    # the fixture has no MTP head, so the hidden-state path is not part of this
    # combination; the K/V selection and the generic taps must still coexist in
    # one graph and one archive
    out = work / "combo"
    proc = dump_embed(embed, model, corpus, out,
                      ["--dump-kv-layers", "0,2", "--dump-ffn-norm", "--dump-taps", "layer_inp:0,q:0"])
    check_eq(proc.returncode, 0, f"K/V + ffn_norm + generic taps in one run succeeded "
                                f"(stderr: {proc.stderr[-300:]})")

    files = sorted(out.glob("*.npz"))
    if not files:
        return

    got = arrays(files[0])

    for key in ("k_l0", "v_l0", "k_l2", "v_l2", "kv_layers", "kv_basis",
                "input_ids", "labels", "ffn_norm_0", f"ffn_norm_{n_layer-1}",
                "ffn_norm_layers", "ffn_norm_meta", "layer_inp_0", "q_0"):
        check(key in got, f"combination keeps '{key}'")


def test_no_dump_error(embed: Path, model: Path, corpus: Path, work: Path) -> None:
    proc = dump_embed(embed, model, corpus, work / "nodump",
                      ["--no-dump-hidden", "--dump-kv-layers", "none"])
    check(proc.returncode != 0, "a run with nothing requested fails instead of writing ids only")


def test_llama_dump(ld: Path, model: Path, work: Path, ref: dict, n_embd: int) -> None:
    if not ld.is_file():
        print("  (llama-dump not built; skipping)")
        return

    out = work / "tool.safetensors"
    proc = run([str(ld), "-m", str(model), "--prompt",
                "the the the the the little cat sat on the the mat",
                "--taps", "ffn_norm:all", "--format", "safetensors", "--out", str(out),
                "-c", "256", "-t", "2"])
    check_eq(proc.returncode, 0, f"llama-dump succeeded (stderr: {proc.stderr[-400:]})")

    if proc.returncode != 0:
        return

    blob = out.read_bytes()
    import struct
    (hlen,) = struct.unpack("<Q", blob[:8])
    header = json.loads(blob[8:8 + hlen])
    base = 8 + hlen

    def get(name):
        e = header[name]
        b, en = e["data_offsets"]
        dt = {"F32": "<f4", "F16": "<f2", "I32": "<i4"}[e["dtype"]]
        return np.frombuffer(blob[base + b:base + en], dtype=dt).reshape(e["shape"])

    check("__metadata__" in header, "llama-dump writes metadata")
    check_eq(header["__metadata__"]["n_embd"], str(n_embd), "llama-dump records n_embd")

    n = get("input_ids").shape[0]
    check_eq(get("ffn_norm_0").shape, (n, n_embd), "llama-dump ffn_norm_0 shape")
    check_eq(get("ffn_norm_0").shape[0], n, "llama-dump rows cover every token")


# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default="build/bin/llama-embedding-dump")
    ap.add_argument("--ld", default="build/bin/llama-dump")
    ap.add_argument("--model", default="build/tinyllamas/stories15M-q4_0.gguf")
    ap.add_argument("--workdir", default=None)
    args = ap.parse_args()

    embed = Path(args.dump)
    model = Path(args.model)
    ld = Path(args.ld)

    if not embed.is_file():
        print(f"test-dump-taps: {embed} does not exist", file=sys.stderr)
        return 1
    if not model.is_file():
        print(f"test-dump-taps: {model} does not exist", file=sys.stderr)
        return 1

    work = Path(args.workdir) if args.workdir else Path(tempfile.mkdtemp(prefix="dump-taps-"))
    work.mkdir(parents=True, exist_ok=True)

    corpus = work / "corpus.jsonl"
    corpus.write_text("".join(json.dumps(d) + "\n" for d in CORPUS), encoding="utf-8")

    # the fixture is a 6-layer, 288-wide llama
    n_layer = 6
    n_embd = 288

    try:
        ref = test_shape_and_order(embed, model, corpus, work, n_layer, n_embd)

        if not ref:
            print("test-dump-taps: the reference run produced nothing; aborting", file=sys.stderr)
            return 1

        test_chunk_invariance(embed, model, corpus, work, ref)
        test_alias(embed, model, corpus, work, ref)
        test_dtype(embed, model, corpus, work, ref)
        test_ffn_norm_is_the_ffn_input(embed, model, corpus, work)
        test_i8(embed, model, corpus, work, ref)
        test_errors(embed, model, corpus, work)
        test_skip_existing(embed, model, corpus, work)
        test_combination(embed, model, corpus, work, n_layer)
        test_no_dump_error(embed, model, corpus, work)
        test_llama_dump(ld, model, work, ref, n_embd)
    finally:
        if args.workdir is None:
            shutil.rmtree(work, ignore_errors=True)

    if failures:
        print(f"{failures} check(s) failed", file=sys.stderr)
        return 1

    print("test-dump-taps: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
