# MoE expert types and banks

BeeLlama's per-expert MoE quantization lets each projection of a routed expert
bank (`gate`, `up`, `down`) have its own expert order and per-expert
quantization type, while physically storing one GGUF tensor per distinct type
in that projection.  The assignment is produced **outside this repository**;
the repo validates the plan, writes the banked GGUF and checks the artifact.  It
does not compute sensitivities, choose an assignment, or run KLD/PPL/benchmark
sweeps for the plan.

The input contract is implemented in `conversion/expert_tiers.py`; the
converter plumbing is in `convert_hf_to_gguf.py` and `conversion/gemma.py`
(`Gemma4Moe28Model`).

## Tier-plan schema (v3)

```json
{
  "format": "beellama.expert-tiers.v3",
  "n_expert": 6,
  "layers": {
    "0": {
      "gate": {"order": [3, 0, 5, 2, 4, 1], "cuts": [0, 2, 4, 6]},
      "up":   {"order": [1, 4, 0, 3, 5, 2], "cuts": [0, 2, 4, 6]},
      "down": {"order": [5, 2, 4, 0, 3, 1], "cuts": [0, 2, 4, 6]}
    }
  },
  "palette": {
    "gate": ["q4_K", "iq3_xxs", "iq2_s"],
    "up":   ["q4_K", "iq3_xxs", "iq2_s"],
    "down": ["q4_K", "iq3_xxs", "iq2_s"]
  }
}
```

- `format` is required and must be `beellama.expert-tiers.v3` (or the
  normalized v2/v4 formats below).  Unknown major versions are rejected.
- `n_expert` must match the model config.
- `layers` must cover every layer; each layer must contain all three
  projections.
- `order` is a **bijection** over `[0, n_expert)`: slot `i` holds original
  expert `order[i]`.  The converter computes `perm = inverse(order)`, i.e.
  `perm[router_id] = slot`, independently for each projection.  In the example
  above each order has six entries and the cuts partition that same six-expert
  space.
- `cuts` are cumulative slot offsets: start at `0`, end at `n_expert`, strictly
  increasing.  `K = len(cuts) - 1` is the bank count; `K <= 8` (bank 0 is
  unsuffixed, later banks are `_t1` … `_t7`).  Every projection can have a
  different `order`, `K` and `cuts`.
- `palette` is **required**.  It is file-global, so all layers of one projection
  share that projection's `K` and type list; the palette's length for a
  projection must equal its `K`.  Types are the gguf-py
  `GGMLQuantizationType` names (`q4_K`, `q6_K`, `iq2_s`, `iq3_xxs`, …,
  case-insensitive) and each type's block size must divide the bank's `ne[0]`.
  For a K-family type that is 256, so both contraction widths must be multiples
  of 256 (`hidden_size` for gate/up, `expert_intermediate_size` for down).
- `budget`, `metrics` and `source` are optional and ignored by the converter.
  Unknown optional fields are warned about, not rejected.

## Per-expert type plan (v4)

v4 removes the tier vocabulary from plan authoring: each projection names the
type of every router expert directly.  There is no `palette` requirement and no
`cuts` field.

```json
{
  "format": "beellama.expert-tiers.v4",
  "n_expert": 28,
  "layers": {
    "0": {
      "gate": {"types": ["q4_K", "q4_K", "iq2_s", "iq4_xs", "..."]},
      "up":   {"types": ["q4_K", "iq2_s", "q4_K", "..."]},
      "down": {"types": ["q4_K", "..."]}
    }
  }
}
```

`types[r]` is the quantization type for router expert `r`; the length must
equal `n_expert`.  The optional `order` (`[0, n_expert)` permutation) controls
the order of experts within each type bank.  The validator normalizes v4 to
the same `order` / `cuts` / `palette` representation as v3:

- distinct types become banks in order of first occurrence in `types`;
- within a bank, experts follow `order` when given, otherwise ascending router
  id;
- `cuts` are the cumulative bank sizes and the number of distinct types must
  not exceed `MAX_TIERS` (8).

The emitted GGUF tensors, `.perm` and masked-mode tables are the same layout as
a v3 plan with the equivalent banks.  The `model.tier-report.json` sidecar keeps
the v4 format/recipe and additionally includes the per-router `types` list.
The `moe.tier_recipe` value is `v4:<sha256>`.  Plan-schema v4 is a converter
authoring format only; the GGUF tensor format does not change.

## v2 normalization

A v2 plan uses per-projection `tiers` arrays instead of `order`/`cuts`.  Each
tier lists the original expert ids it stores; concatenating the tiers gives
`order` and the cumulative lengths give `cuts`:

```json
"gate": {"tiers": [[3, 0], [5, 2], [4, 1]]}
```

The normalized plan, recipe and byte report are identical to the equivalent v3
plan.  A v1 plan with a single shared `tiers` shorthand is **rejected**: it
cannot express independent per-projection orders.

## Validation

Validation runs before any output is produced.  It checks:

- the format and major version, `n_expert`, and every layer/projection;
- each `order` is a bijection and each `cuts` is a non-empty, monotonic
  sequence from `0` to `n_expert` (v3/v2);
- v4 `types` length and names, and that the number of distinct types is <= 8;
- `K <= 8`, palette length equals `K`, and every palette type is known;
- each type's block size divides the corresponding bank `ne[0]`.

Unknown optional fields produce warnings; unknown required data, unknown major
versions and malformed values fail closed with a message naming the layer,
projection and field.

### Dry run

```bash
python3 convert_hf_to_gguf.py <hf-dir> \
    --expert-tiers expert_tiers.json --validate-tiers
```

This reads the model config and the plan, prints per-projection bank counts,
`cuts`, palette, quantized byte estimate and the computed `perm` bijection
check, then exits **without creating a GGUF or sidecar file**.

## Conversion

```bash
python3 convert_hf_to_gguf.py <hf-dir> --outfile model-f16.gguf --outtype f16 \
    --expert-tiers expert_tiers.json
```

For each projection, independently:

- experts are grouped by type (v4) or by the plan's `order`/`cuts` (v3) and
  stacked in that order;
- bank 0 keeps `blk.L.ffn_<P>_exps.weight`; later banks use
  `blk.L.ffn_<P>_exps_t1.weight`, `_t2`, … (the converter writes the banks in
  the run's normal output type, F16/BF16 for the documented flow; the palette
  is applied by the separate quantize step);
- `blk.L.ffn_<P>_exps.perm` is written as `I32[1, n_expert]`, router id → global
  bank slot;
- per-bank masked-mode tables are written from router-order ids:
  `blk.L.ffn_<P>_exps.map` / `.mask` for bank 0 and
  `blk.L.ffn_<P>_exps_tN.map` / `.mask` for later banks;
- the file-global `moe.tier_recipe` is set to `v3:<sha256>` or `v4:<sha256>`.
  The hash covers the normalized canonical plan (`format`, `n_expert`, and
  per-layer per-projection `order`/`cuts`/`palette`, sorted keys), so equivalent
  v2/v3 plans share a recipe and v4 has its own recipe version.

The router (`ffn_gate_inp.weight` / `.bias`) stays in checkpoint order.  The
`ffn_*_exps_s` tensor is not permuted (this architecture has no such routed
scale).  Gate, up and down have independent bank orders; the banked op writes
at the router pair index, so gate/up stay paired per router expert.

Without `--expert-tiers`, the converter writes one unsuffixed bank per
projection and no tier metadata, byte-identical to the pre-tier output.

Two sidecars are emitted next to the output GGUF:

- `model.tensor-types.txt` — one anchored quantizer rule per bank, e.g.
  `blk\.0\.ffn_gate_exps_t1\.weight$=iq3_xxs`;
- `model.tier-report.json` — the normalized plan with per-projection
  order/perm/cuts/counts/palette, per-bank tensor names and byte estimates;
  v4 plans also include the per-router `types` array.

## Runtime: heterogeneous banks

`GGML_OP_MUL_MAT_ID_BANKS` (one op per projection) takes the type banks plus the
activation, `ids` and the existing `perm` tensor.  The banks are contiguous
ranges of one global expert slot space; the sum of their `ne[2]` is
`n_expert` and no format or metadata change is required.

On CUDA the op:

1. runs one range-aware ID compaction over the concatenated slot space (the
   banks are contiguous ranges, so each bank's compact pairs are a subrange of
   one `expert_bounds` array) and zeroes invalid pair columns once;
2. quantizes the activation once per required layout instead of once per bank
   (MMVQ decode shares one q8_1 buffer across every bank; MMQ prefill groups
   banks by their q8_1 layout);
3. launches each bank's existing type-optimal MMVQ/MMQ kernel over only that
   bank's owned pairs, writing the destination pair directly.  There is no
   per-bank `map_ids`/scatter/zero fill, no full-size scratch result and no
   accumulation chain;
4. handles duplicate and invalid ids, and is graph-capture safe (no host
   synchronization on the fast path).

The MMVQ grouped kernel is also used for ordinary multi-token `MUL_MAT_ID`
(T=2..8): pairs are grouped by expert so weights are reused across the tokens
selecting that expert instead of being read once per slot.  T=1 and ungrouped
paths keep the existing kernels.

When gate and up are both quantized tiered banks with at most four banks each,
the graph uses `GGML_OP_MUL_MAT_ID_BANKS_GATE_UP`: one op computes both
projections with independent perms/types, shares the per-token activation
quantization on decode, and writes `[2*ff, k, T]` (gate rows first) so the
existing views, biases and GLU path are unchanged.  MMQ prefill keeps separate
compactions because different permutations produce different compact row
orders.  The fused op does not depend on the two projections sharing an order.

The CPU backend runs the same banked and fused-bank ops with per-bank work
lists (the tiled K-quant kernel is enabled for routed experts as well).

For general MoE models the CUDA backend also fuses the unit-weight SUM
reduction chain (no router-weight MUL, k up to the model's k) and the
SUM-gating `ARGSORT -> VIEW` top-k pattern into the top-k kernel, and skips the
router/top-k for unit-weight layers that select every expert (`k == n_expert`).
The range/banked op keeps the forced-MMQ prefill path because its shared
compaction is device-resident; the non-banked `MUL_MAT_ID` heuristic still
chooses between MMQ and dequant+cuBLAS.

## Runtime modes and backend matrix

| Backend | `native` | Notes |
| --- | --- | --- |
| CPU | yes | banked core with per-expert work lists and routed tiled K-quant; fused gate/up bank op |
| CUDA | yes | banked MMVQ decode / MMQ prefill with shared compaction; grouped multi-token MMVQ; fused gate/up bank op; unit-weight reduction and SUM top-k fusions; conservative `supports_op`. The sm_70 CUDA library and test binaries are compile-checked in the local container; runtime kernels require a GPU host. |
| Metal / Vulkan / SYCL / CANN / OpenCL / RPC | no | default-deny `supports_op`; use `--moe-tier-mode masked` or an unsupported file is refused |

`auto` selects native only when every bank's device supports the op; otherwise
context creation fails with a message naming `masked`. It never silently
schedules the op on the CPU. `masked` uses each bank's `.map`/`.mask` tables
and the existing `mul_mat_id`, so it runs on any backend that supports
`get_rows`; it is slower and is not for calibration. `refuse` rejects tiered
files.

Low-bit IQ formats reduce file size but should not be assumed to be faster per
expert pair than higher-bit formats on a given GPU. Treat the type choice as a
size/quality tradeoff and measure the actual assignment on the target hardware
before promoting a speed claim.

`GGML_OP_MUL_MAT_ID_BANKS` and `GGML_OP_MUL_MAT_ID_BANKS_GATE_UP` are appended to
the op enum (RPC op counts are updated) so existing wire values do not shift.
`GGML_OP_MUL_MAT_ID_RANGE` remains available for single-bank compatibility and
tests. The bank count per op is bounded by `GGML_MAX_SRC`: eight banks for the
single-projection op and four per projection for the fused gate/up op.

## Benchmark record

No tiered checkpoint is present in this workspace, so no performance or
quality claim is made for a real tiered file here. The local CUDA container is
used for compile/link validation only. When both files and a CUDA host are
available, record the tiered and baseline runs with:

```bash
scripts/bench-moe-expert-tiers.sh \
  --model tiered.gguf --baseline baseline.gguf --text test.txt \
  --out moe-tier-bench.md --ctx 4096 --batch 512 --ubatch 256 --gen 128 \
  --gpu-layers 99
```

The script records the commit (and dirty-file count), host, GPU/driver, exact
files, perplexity command and `llama-bench -p 512 -n 128 -r 3` output. A dirty
tree is not a release benchmark. Do not compare numbers from different
`-b`/`-ub` values.

## Producer / quality boundary

The external model-build pipeline owns:

- calibration data, per-expert usage (`freq[e] = counts[e] / Σ counts`) and
  measured output-space error per candidate type;
- the per-expert type assignment (or tier assignment), per-projection orders
  and palette;
- quality evidence: KLD, PPL, reference assignments, and benchmark tables.

Reproduce that report alongside the plan; it is not stored in the GGUF.  The
repo's contribution is provenance and artifact validation only:

- the converter's schema validation and `--validate-tiers` (v2/v3/v4);
- loader invariants (bank shapes, `.perm` bijections, bank counts);
- read-back verification (`scripts/verify_gguf_tensor_types.py`) and
  `--fail-on-fallback` in `llama-quantize`;
- parity tests for the banked and fused kernels.

`moe.tier_recipe` records the plan hash so a GGUF can be tied back to the
external assignment, but the hash is not quality evidence.
