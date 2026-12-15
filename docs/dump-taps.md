# Activation taps

A **tap** is one semantic activation kind, captured per layer, at the point in
the graph where it is produced. The tap facility is the single way to get
per-token activations out of a `llama_context`: the per-layer inputs, the K/V
rows, the Q/attention output and the feed-forward tensors all go through it, so
one selection call, one graph-output registration, one host buffer and one
extraction path serve every consumer.

This document is the user-facing contract. The design and its rationale are in
`plans/activation-dump-facility.md`.

## The taps

| name | row width | what it is |
| --- | --- | --- |
| `layer_inp` | `n_embd` | input of the layer block, before its first norm. Also accepts layer `n_layer`, the output of the last layer |
| `attn_norm` | `n_embd` | output of the attention norm |
| `q` | `n_embd_head_k × n_head` | query as attention consumes it (post-rope) |
| `k` | `n_embd_k_gqa(il)` | key as the KV cache stores it (post-rope, pre-quantization) |
| `v` | `n_embd_v_gqa(il)` | value as the KV cache stores it (pre-quantization) |
| `attn_out` | `n_embd_head_v × n_head` | attention output before the output projection |
| `ffn_inp` | `n_embd` | residual entering the feed-forward block |
| `ffn_norm` | `n_embd` | output of the feed-forward norm — the tensor the FFN consumes |
| `ffn_norm_exps` | `n_embd` | routed branch of a dual-FFN architecture (gemma4 non-moe28, arctic) |
| `ffn_out` | `n_embd` | feed-forward output before the residual add (only where a builder hands over that tensor) |
| `l_out` | `n_embd` | layer output after the residual add |

Every array is `(n_tokens, row_width)` in `f32` on the host, regardless of the
dtype it is written with. The final hidden state is **not** a tap: it has no layer
dimension and keeps its own path (`--dump-hidden`, `llama_set_embeddings_nextn`).

## Selecting taps

```
--taps ffn_norm:all
--taps ffn_norm:all=i8
--taps ffn_norm:all=f16,layer_inp:0,attn_norm:0-3
--taps k:all,v:all --taps-dtype k=f16,v=f16
--taps k:0+2+4,layer_inp:0
```

```
taps   := entry ("," entry)*
entry  := name [":" layers] ["=" dtype]
layers := "all" | "none" | N | N "-" M | N ("+" N)*
dtype  := f32 | f16
```

- `layers` defaults to `all`.
- Layer indices are `0 .. n_layer-1`, plus `n_layer` for `layer_inp` only.
- Duplicate `(tap, layer)` pairs are de-duplicated; an unknown name, a negative
  layer, or an out-of-range layer is an error quoting the offending token.
- `--taps-dtype` overrides the dtype of a tap already selected by `--taps`.

`--dump-ffn-norm` is a thin alias of `--taps ffn_norm:all`, and
`--dump-ffn-norm-dtype` of `--taps-dtype ffn_norm=…`. The alias exists because
the FFN-norm capture is the common case; both produce byte-identical output, and
both accept `f32`, `f16` and `i8`.

### Archive layout

Taps are written as:

| entry | dtype | shape |
| --- | --- | --- |
| `<tap>_<il>` | `<f4` / `<f2` / `\|i1` | `(n_tokens, row_width)` |
| `<tap>_<il>_scales` | `<f4` | `(n_tokens,)`, present only when the dtype is `i8` |
| `<tap>_layers` | `<i4` | `(n_layers_captured,)`, ascending |
| `<tap>_meta` | `<i4` | `(4,)` = `[version=1, row_width, n_ubatches, flags]` |

### Per-token int8

`i8` stores each row of `row_width` values as signed bytes with **one f32 scale
per token**, the cheapest of the dtypes:

```
s      = max|x| / 127          one scale for the whole row
q[i]   = round(x[i] / s)       clamped to [-127, 127]
x_hat  = q[i] * s
```

The values are written as `<tap>_<il>` (`|i1`) and the scales as
`<tap>_<il>_scales` (`<f4`, one per token), so a reader dequantizes with

```python
q = d["ffn_norm_12"]; s = d["ffn_norm_12_scales"]
x = q.astype(np.float32) * s[:, None]
```

Rounding is **half-to-even**, the same tie-breaking `np.round` uses, so this
reproduces the encoder exactly. A row that is entirely zero has no range and is
stored as `scale = 0` with zero quants; a reader must not divide by that scale.

Accuracy, measured over a corpus against the f32 dump: relative L2 of
`0.94 % - 1.54 %` per layer, against the bound `(max|x|/rms(x)) / (127*sqrt(12))`.
That is ~55x the error of `f16` at half the bytes, and ~1.7x the error of a
per-32-value scale (ggml's `q8_0` layout) for 5 % fewer bytes. The two are close
enough that either is defensible; `i8` wins when the consumer expects one scale
per token.

`flags` bit 0 is set when the document was split over more than one ubatch, i.e.
when its rows come from more than one graph evaluation. `n_ubatches` is the sum
over the `llama_process()` calls of that document.

K and V keep the short names (`k_<il>`, `v_<il>`). The legacy
`--dump-kv-layers` selection keeps its own `k_l<il>`/`v_l<il>` names, its
`kv_layers` and `kv_basis` arrays, and honours `--dump-dtype` (including `q8_0`).

## The two tools

`llama-embedding-dump` records a JSONL corpus, with chat templating and optional
distillation targets. `llama-dump` records one prompt or a text file, with no
corpus machinery:

```sh
# the requested feature: ffn_norm of every layer, per document
llama-embedding-dump -m model.gguf --jsonl corpus.jsonl --output-dir out \
    --no-dump-hidden --dump-kv-layers none --dump-ffn-norm

# ad hoc, streaming safetensors
llama-dump -m model.gguf --prompt "Once upon a time" \
    --taps ffn_norm:all,attn_norm:0 --out acts.safetensors
```

`llama-dump` writes `safetensors` by default (no CRC pass, no 4 GiB limit,
mmap-friendly) and also supports `npz` and `dir`. `llama-embedding-dump` keeps
NPZ for compatibility; both writers now emit ZIP64 records when an entry or the
archive passes 4 GiB.

## Full rows and the last layer

The default builders truncate the last layer to the batch's output rows *before*
its feed-forward block, because only the last token's logits are needed. A tap
captured there would be one row instead of `n_tokens` — the single most common
way an activation dump goes wrong.

Enabling any tap switches the graph into **full-row mode**: the truncation moves
to just before the LM head, so every layer's taps see the whole prompt while the
vocabulary projection still runs over the output rows only. The cost is one
layer's feed-forward over the prompt, roughly `1/n_layer` of prefill.

Architectures with full-row support today: `llama`, `gemma4`, `qwen3`,
`qwen3moe`, `qwen3next`, `qwen35`, `qwen35moe`, `deepseek2`, `deepseek32`,
`deepseek4`, `step35`, `hy-v3`. Every other builder reports the short tap as a
**hard error naming the architecture** — never a silently short array. Pass
`--allow-missing` to skip such taps instead, and the skip is left out of the
archive rather than padded.

`tests/dump-full-rows-allowlist.txt` lists the architectures that are still in
that state; the list may only shrink.

## The whole-model hidden state is not a tap

The final hidden state has no layer dimension, and it has two semantics (raw
pre-output-norm vs post-norm) plus a masked variant, so it is not part of the tap
taxonomy. It keeps its own path:

```sh
--dump-hidden                  # the hidden state the LM head consumes
--dump-hidden-raw              # the pre-output-norm form instead
```

Both are backed by `llama_set_embeddings_nextn()` /
`llama_get_embeddings_nextn_ith()`, and the array is `hidden`, one row per token.
The two compose with taps in the same run: enabling a post-FFN tap switches the
graph into full-row mode, and the masked form still publishes exactly the output
rows because the reduction is applied before the hidden state is published.

If what you want is a per-layer hidden state, use a tap: `l_out:<il>` is the
layer output after the residual add and `layer_inp:<il>` is the layer input.

### gemma4 notes

- `ffn_norm` is annotated in both branches: the single `ffn_norm` of the
  `gemma4-moe28` routed bank, and `ffn_norm_1` (shared MLP) / `ffn_norm_2`
  (expert branch) of the dual-FFN `gemma4`, mapped to `ffn_norm` and
  `ffn_norm_exps` respectively.
- `ffn_inp` is **not** produced by gemma4: the builder names the FFN input
  `attn_out`, and that node is the post-attention residual, not the attention
  output, so annotating it would record the wrong tensor. Requesting `ffn_inp`
  there reports the tap as absent. Use `ffn_norm` (the tensor the FFN actually
  consumes) or `attn_norm`.
- `layer_inp:0 .. n_layer-1` works; `layer_inp:n_layer` (the head input) is not
  written by this builder and is reported as absent.

## Memory

Let `W = Σ width(tap, il)` over the selected taps.

| what | size | knob |
| --- | --- | --- |
| context compute buffer | `W × n_ubatch × 4 B` | `-ub` |
| context host buffer | `W × n_batch × 4 B` | `-b` |
| one document's archive | `W × n_tokens × dtype_bytes` | `--max-doc-bytes` |

Tap tensors are pinned graph outputs, so the compute allocator never frees them
and each enabled tap permanently grows the compute buffer. `--max-ctx-bytes`
caps both context-side figures: the check runs in `graph_reserve()` *before* the
scheduler allocates and in `output_reserve()` for the host segment, and reports
the sizes that would fit instead of running out of memory. `--max-ctx-bytes 0`
(unlimited) is the default.

`-ub` matters as much as `-b`: the compute cost is per ubatch, so lowering `-ub`
is the cheapest way to fit many taps.

## Guarantees

- **The default path is unchanged.** With no tap selected, `cparams.dump.any()`
  is false: no tensor is registered, no graph output is added, no host segment is
  reserved (`llama_get_dump_ctx_bytes()` returns 0), and the graph, its node
  names, dtypes, shapes and numerics are identical. `tests/test-dump-capture.cpp`
  asserts the logits are bit-identical with taps on and off.
- **Never silent.** A tap the builder does not produce, a short row block, a
  wrong dtype, or a buffer overrun is reported with the tap, the layer, the
  architecture and the counts.
- **Token order.** Rows are in `input_ids` order, and the same document captured
  with `-ub 8` and with `-ub 512` produces bit-identical f32 arrays.
- **Single sequence.** Rows would interleave across sequences, so a context with
  `n_seq_max > 1` is rejected by the setter.

## C API

```c
void        llama_set_dump_taps(struct llama_context *, const enum llama_dump_tap * taps, const int32_t * layers, size_t n);
void        llama_clear_dump_taps(struct llama_context *);
void        llama_set_dump_budget(struct llama_context *, size_t max_ctx_bytes);
size_t      llama_get_dump_ctx_bytes(const struct llama_context *);
bool        llama_get_dump_tap_n_embd(const struct llama_context *, enum llama_dump_tap, int32_t layer, uint32_t * n_embd);
size_t      llama_get_dump_n_tokens(const struct llama_context *);
size_t      llama_get_dump_n_ubatches(const struct llama_context *);
const float * llama_get_dump_tap_data(struct llama_context *, enum llama_dump_tap, int32_t layer);
const char * llama_dump_tap_name(enum llama_dump_tap);
```

Declared in `src/llama-ext.h`; the enum is in `include/llama.h`. The selection is
a replacement, `llama_get_dump_tap_data()` synchronizes and returns the rows of
the last call (nullptr when that call produced no full block), and the rows are
valid until the next decode.

## Tests

| test | what it covers |
| --- | --- |
| `test-dump-spec` | the selection bitmap, the name table, generation, bounds |
| `test-dump-io` | writer offsets, out-of-order rows, f16 conversion, atomic rename |
| `test-dump-format` | NPZ/CRC/ZIP64 and safetensors bytes, read back with numpy |
| `test-dump-capture` | API level: full rows, empty disabled layout, logits invariance, budget, chunking |
| `test-dump-taps` | the tools end to end: shapes, chunk invariance, alias, dtype, errors, `--skip-existing` |
| `test-dump-tap-coverage-static` | builder coverage ratchets |
