# MoE expert tiers

BeeLlama's per-expert MoE quantization lets each projection of a routed expert
bank (`gate`, `up`, `down`) have its own expert order, tier cuts and per-tier
quantization types.  The tier assignment is produced **outside this
repository**; the repo validates the plan, writes the tiered GGUF and checks
the artifact.  It does not compute sensitivities, choose an assignment, or run
KLD/PPL/benchmark sweeps for the plan.

The input contract is implemented in `conversion/expert_tiers.py`; the
converter plumbing is in `convert_hf_to_gguf.py` and `conversion/gemma.py`
(`Gemma4Moe28Model`).

## Tier-plan schema (v3)

```json
{
  "format": "beellama.expert-tiers.v3",
  "n_expert": 28,
  "layers": {
    "0": {
      "gate": {"order": [3, 0, 5, 2, 4, 1], "cuts": [0, 12, 20, 28]},
      "up":   {"order": [1, 4, 0, 3, 5, 2], "cuts": [0, 10, 20, 28]},
      "down": {"order": [5, 2, 4, 0, 3, 1], "cuts": [0, 14, 20, 28]}
    }
  },
  "palette": {
    "gate": ["q4_K", "iq3_xxs", "iq2_s"],
    "up":   ["q4_K", "iq3_xxs", "iq2_s"],
    "down": ["q4_K", "iq3_xxs", "iq2_s"]
  },
  "budget": {"target_bpw": 3.1},
  "metrics": {"usage": "counts[e] / sum(counts)"},
  "source": "customtrainer"
}
```

- `format` is required and must be `beellama.expert-tiers.v3` (or the
  normalized v2 format below).  Unknown major versions are rejected.
- `n_expert` must match the model config.
- `layers` must cover every layer; each layer must contain all three
  projections.
- `order` is a **bijection** over `[0, n_expert)`: slot `i` holds original
  expert `order[i]`.  The converter computes `perm = inverse(order)`, i.e.
  `perm[router_id] = slot`, independently for each projection.
- `cuts` are cumulative slot offsets: start at `0`, end at `n_expert`, strictly
  increasing.  `K = len(cuts) - 1` is the tier count; `K <= 8` (tier 0 is
  unsuffixed, later tiers are `_t1` … `_t7`).  Every projection can have a
  different `order`, `K` and `cuts`.
- `palette` is **required**.  It is file-global, so all layers of one projection
  share that projection's `K` and type list; the palette's length for a
  projection must equal its `K`.  Types are the
  gguf-py `GGMLQuantizationType` names (`q4_K`, `q6_K`, `iq2_s`, `iq3_xxs`, …,
  case-insensitive) and each type's block size must divide the bank's `ne[0]`.
  For a K-family type that is 256, so both the contraction widths must be
  multiples of 256 (`hidden_size` for gate/up, `expert_intermediate_size` for
  down).
- `budget`, `metrics` and `source` are optional and ignored by the converter.
  Unknown optional fields are warned about, not rejected.

### v2 normalization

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
  sequence from `0` to `n_expert`;
- `K <= 8`, palette length equals `K`, and every palette type is known;
- each palette type's block size divides the corresponding bank `ne[0]`.

Unknown optional fields produce warnings; unknown required data, unknown major
versions and malformed values fail closed with a message naming the layer,
projection and field.

### Dry run

```bash
python3 convert_hf_to_gguf.py <hf-dir> \
    --expert-tiers expert_tiers.json --validate-tiers
```

This reads the model config and the plan, prints per-projection `K`, `cuts`,
`counts`, palette, quantized byte estimate and the computed `perm` bijection
check, then exits **without creating a GGUF or sidecar file**.

## Conversion

```bash
python3 convert_hf_to_gguf.py <hf-dir> --outfile model-f16.gguf --outtype f16 \
    --expert-tiers expert_tiers.json
```

For each projection, independently:

- the bank is stacked in that projection's `order`, then split by its `cuts`;
- tier 0 keeps `blk.L.ffn_<P>_exps.weight`; later tiers use
  `blk.L.ffn_<P>_exps_t1.weight`, `_t2`, … (the converter writes the banks in
  the run's normal output type, F16/BF16 for the documented flow; the palette
  is applied by the separate quantize step);
- `blk.L.ffn_<P>_exps.perm` is written as `I32[1, n_expert]`, router id → bank
  slot;
- per-bank masked-mode tables are written from router-order ids:
  `blk.L.ffn_<P>_exps.map` / `.mask` for tier 0 and
  `blk.L.ffn_<P>_exps_tN.map` / `.mask` for later tiers;
- the file-global `moe.tier_recipe` is set to `v3:<sha256>`.  The hash is over
  the normalized plan's canonical JSON (`format`, `n_expert`, and per-layer
  per-projection `order`/`cuts`/`palette`, sorted keys), so a v2 and v3 plan of
  the same assignment share a recipe.

The router (`ffn_gate_inp.weight` / `.bias`) stays in checkpoint order.  The
`ffn_*_exps_s` tensor is not permuted (this architecture has no such routed
scale).  Gate, up and down have independent bank orders; the range op writes
at the router pair index, so gate/up stay paired per router expert.

Without `--expert-tiers`, the converter writes one unsuffixed bank per
projection and no tier metadata, byte-identical to the pre-tier output.

Two sidecars are emitted next to the output GGUF:

- `model.tensor-types.txt` — one anchored quantizer rule per bank, e.g.
  `blk\.0\.ffn_gate_exps_t1\.weight$=iq3_xxs`;
- `model.tier-report.json` — the normalized plan with per-projection
  order/perm/cuts/counts/palette, per-tier tensor names and byte estimates.

## Runtime modes and backend matrix

| Backend | `native` | Notes |
| --- | --- | --- |
| CPU | yes | shared range core; per-expert work lists, no K-fold destination writes |
| CUDA | yes | range-aware MMVQ for decode, MMQ for larger batches, compact MMF for eligible F16/F32/BF16, and a device-side fallback; no host round-trip of the matmul; `supports_op` is conservative. The sm_70 CUDA library is compiled and linked in CI here; runtime kernels are hardware-unverified in this workspace. |
| Metal / Vulkan / SYCL / CANN / OpenCL / RPC | no | default-deny `supports_op`; use `--moe-tier-mode masked` or an unsupported file is refused |

`auto` selects native only when every bank's device supports the op; otherwise
context creation fails with a message naming `masked`. It never silently
schedules the op on the CPU. `masked` uses each tier's `.map`/`.mask` tables and
the existing `mul_mat_id`, so it runs on any backend that supports `get_rows`;
it is slower and is not for calibration. `refuse` rejects tiered files.

CUDA uses range-aware MMQ for larger batches, range-aware MMVQ for quantized
decode batches, and compact MMF for eligible non-quantized banks. Gate/up+GLU
is fused only when both range nodes select the same local slot (identical
permutation, lo/hi and n_expert); with independent per-projection orders the
two banks run separately and GLU remains a separate kernel. The fused path is
conditional, not assumed.

## Benchmark record

No tiered checkpoint or CUDA device exists in this development environment, so
this repository contains no performance or quality claim for a real tiered
file. When both files are available on the target host, record the tiered and
baseline runs with:

```bash
scripts/bench-moe-expert-tiers.sh \
  --model tiered.gguf --baseline baseline.gguf --text test.txt \
  --out moe-tier-bench.md --ctx 4096 --batch 512 --ubatch 256 --gen 64 \
  --gpu-layers 99
```

The script records the commit (and dirty-file count), host, GPU/driver, exact
files, perplexity command and `llama-bench` output. A dirty tree is not a
release benchmark. Do not compare numbers from different `-b`/`-ub` values.

## Producer / quality boundary

The external model-build pipeline owns:

- calibration data, per-expert usage (`freq[e] = counts[e] / Σ counts`) and
  measured output-space error per candidate type;
- the assignment of experts to tiers, the per-projection orders and the
  palette;
- quality evidence: KLD, PPL, reference assignments, and benchmark tables.

Reproduce that report alongside the plan; it is not stored in the GGUF.  The
repo's contribution is provenance and artifact validation only:

- the converter's schema validation and `--validate-tiers`;
- loader invariants (bank shapes, `.perm` bijections, tier counts);
- read-back verification (`scripts/verify_gguf_tensor_types.py`) and
  `--fail-on-fallback` in `llama-quantize`;
- parity tests for the tiered kernels.

`moe.tier_recipe` records the plan hash so a GGUF can be tied back to the
external assignment, but the hash is not quality evidence.
