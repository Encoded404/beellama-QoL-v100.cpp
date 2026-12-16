# Tiered MoE benchmark record — not run

- date: 2026-12-16
- commit: working tree (uncommitted); record the eventual commit with the script
- host: CPU-only development host; no `nvidia-smi`, no CUDA device
- model: no `gemma4-moe28` checkpoint or tiered GGUF was available in this
  workspace
- CUDA: sm_70 `ggml-cuda` library compiled and linked; no device/driver, so kernels not executed
- status: **no performance or quality claim**

The synthetic parity fixtures in `tests/test-gemma4-moe28-parity.py` verify
numerical equivalence on a tiny model; they are not a quality or speed
benchmark. Per AGENTS.md, a real record needs the exact model files, command,
prompt, sampling settings, hardware and commit.

Run on the target host with:

```bash
scripts/bench-moe-expert-tiers.sh \
  --model tiered.gguf --baseline baseline.gguf --text test.txt \
  --out benches/moe-expert-tiers-<date>.md \
  --ctx 4096 --batch 512 --ubatch 256 --gen 64 --gpu-layers 99
```
