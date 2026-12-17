#!/usr/bin/env bash
# Record an exact tiered-vs-baseline MoE benchmark (pp512 + decode). Run on the target host with
# the final GGUF files; this script makes no claim by itself.
set -euo pipefail

MODEL=""
BASELINE=""
OUT=""
TEXT=""
CTX=4096
BATCH=512
UBATCH=256
GEN=64
THREADS=1
GPU_LAYERS=""

usage() {
    echo "usage: $0 --model tiered.gguf --baseline baseline.gguf --text test.txt --out bench.md [--ctx N] [--batch N] [--ubatch N] [--gen N] [--threads N] [--gpu-layers N]"
    exit 2
}
while [ $# -gt 0 ]; do
    case "$1" in
        --model) MODEL=$2; shift 2 ;;
        --baseline) BASELINE=$2; shift 2 ;;
        --text) TEXT=$2; shift 2 ;;
        --out) OUT=$2; shift 2 ;;
        --ctx) CTX=$2; shift 2 ;;
        --batch) BATCH=$2; shift 2 ;;
        --ubatch) UBATCH=$2; shift 2 ;;
        --gen) GEN=$2; shift 2 ;;
        --threads) THREADS=$2; shift 2 ;;
        --gpu-layers) GPU_LAYERS=$2; shift 2 ;;
        *) usage ;;
    esac
done
[ -n "$MODEL" ] && [ -n "$BASELINE" ] && [ -n "$TEXT" ] && [ -n "$OUT" ] || usage
[ -f "$MODEL" ] && [ -f "$BASELINE" ] && [ -f "$TEXT" ] || { echo "missing model/text" >&2; exit 2; }

ROOT=$(cd "$(dirname "$0")/.." && pwd)
COMMIT=$(git -C "$ROOT" rev-parse HEAD)
DIRTY=$(git -C "$ROOT" status --porcelain | wc -l | tr -d ' ')
NGL=()
[ -n "$GPU_LAYERS" ] && NGL=(-ngl "$GPU_LAYERS")

PPL_TIERED=$("$ROOT"/build/bin/llama-perplexity -m "$MODEL" -f "$TEXT" -c "$CTX" -b "$BATCH" -ub "$UBATCH" -t "$THREADS" "${NGL[@]}" 2>&1 | tee /tmp/moe-tier-ppl-tiered.log | sed -n 's/.*Final estimate: PPL = \([0-9.]*\).*/\1/p' | tail -1)
PPL_BASE=$("$ROOT"/build/bin/llama-perplexity -m "$BASELINE" -f "$TEXT" -c "$CTX" -b "$BATCH" -ub "$UBATCH" -t "$THREADS" "${NGL[@]}" 2>&1 | tee /tmp/moe-tier-ppl-base.log | sed -n 's/.*Final estimate: PPL = \([0-9.]*\).*/\1/p' | tail -1)
BENCH_TIERED=$("$ROOT"/build/bin/llama-bench -m "$MODEL" -p 512 -n "$GEN" -r 3 -t "$THREADS" "${NGL[@]}" 2>&1 | tail -20)
BENCH_BASE=$("$ROOT"/build/bin/llama-bench -m "$BASELINE" -p 512 -n "$GEN" -r 3 -t "$THREADS" "${NGL[@]}" 2>&1 | tail -20)
GPU=$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null || echo "no nvidia-smi")

cat > "$OUT" <<REPORT
# Tiered MoE benchmark record

- commit: \`$COMMIT\` (dirty files: $DIRTY)
- host: \`$(uname -srm)\`
- GPU/driver: \`$GPU\`
- tiered file: \`$MODEL\`
- baseline file: \`$BASELINE\`
- text: \`$TEXT\`
- perplexity: \`-c $CTX -b $BATCH -ub $UBATCH -t $THREADS ${NGL[*]:-}\`
- decode/prefill: \`llama-bench -p 512 -n $GEN -r 3 -t $THREADS ${NGL[*]:-}\`

## Perplexity

- tiered: ${PPL_TIERED:-MISSING}
- baseline: ${PPL_BASE:-MISSING}

## llama-bench: tiered

\`\`\`
$BENCH_TIERED
\`\`\`

## llama-bench: baseline

\`\`\`
$BENCH_BASE
\`\`\`

This record is valid only with the exact files, command, commit and hardware
above. A dirty tree ($DIRTY changed files) is not a release benchmark.
REPORT
echo "wrote $OUT"
