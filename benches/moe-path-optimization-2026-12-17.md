# MoE path optimization validation — compile/test record (no GPU run)

- date: 2026-12-17
- commit: working tree (uncommitted); rerun `scripts/bench-moe-expert-tiers.sh`
  with the eventual commit for a performance record
- host: CPU-only development host; local CUDA container
  `beellama-sm70-build:latest` used for compile/link only
- target: V100 (sm_70)
- status: **no new performance or quality claim**

## Implemented in this change

- `GGML_OP_MUL_MAT_ID_BANKS`: shared pair compaction and activation
  quantization over the concatenated bank slot space; type-optimal owned-only
  MMVQ decode and MMQ prefill; device-side invalid zeroing; no per-bank
  map/scatter/scratch chain.
- `GGML_OP_MUL_MAT_ID_BANKS_GATE_UP`: fused gate/up bank projection with
  independent perms/types; shared decode activation quantization; gate rows
  first in `[2*ff, k, T]`.
- Range-aware MMVQ no longer uses the old map/scatter path; it uses compact
  pair bounds and per-token activation quantization.
- Grouped multi-token MMVQ for ordinary `MUL_MAT_ID` (T=2..8) groups pairs by
  expert.
- CUDA fusions for the unit-weight SUM reduction chain (arbitrary k, no router
  weight MUL) and the SUM-gating `ARGSORT -> VIEW` top-k pattern.
- All-experts unit-weight layers skip router/top-k in the graph builder.
- CPU banked/fused paths and routed tiled K-quant support.
- v4 per-router-expert `types` plan schema (`beellama.expert-tiers.v4`), with
  normalized v3-equivalent output and `v4:<sha256>` recipe.
- imatrix collection supports the banked op, fused gate/up, and the dense
  all-experts path.

## Validation performed

- CPU: `ctest --test-dir build -L main` — 126/126 tests passed (including
  `test-mul-mat-id-range`, `test-mul-mat-id-banks`,
  `test-gemma4-moe28-parity` and `test-gemma4-moe28-imatrix`).
- CUDA: `ggml-cuda` (sm_70) compiled and linked in the local container; test
  binaries were also compile-checked there. No CUDA driver/device is present, so
  GPU kernels were not executed.
- Tier plan: `python3 tests/test_tier_plan_validation.py` — v2/v3/v4 tests pass.

## Target-host record

When the tiered and baseline GGUFs and a V100 host are available:

```bash
scripts/bench-moe-expert-tiers.sh \
  --model tiered.gguf --baseline baseline.gguf --text test.txt \
  --out benches/moe-expert-tiers-<date>.md \
  --ctx 4096 --batch 512 --ubatch 256 --gen 128 --gpu-layers 99
```

The script records commit/dirty state, host, GPU/driver, exact files,
perplexity and `llama-bench -p 512 -n 128 -r 3` output.
