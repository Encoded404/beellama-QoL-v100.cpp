# BeeLlama v0.4.7 features

BeeLlama v0.4.7 keeps a small fork surface on top of upstream llama.cpp. Use
this page to choose a feature; use the [argument reference](beellama-args.md)
for exact names, environment variables, defaults, and validation ranges.

## KVarN target KV cache

### What it is

KVarN is Huawei's calibration-free, variance-normalized KV-cache quantizer,
adapted here for llama.cpp. It applies a per-head Hadamard rotation after RoPE,
normalizes both axes of each 128-token tile, and stores structured 2-, 3-, 4-,
5-, 6-, or 8-bit records with scale metadata. Logical 64-dimensional heads use
true rectangular K records (64 x 128) and V records (128 x 64); wider heads
retain the established 128 x 128 sliced-record ABI. K and V widths are independent,
and supported Qwen 3.6 and Gemma 4 SWA layers can use a separate KVarN pair.
Non-SWA layers keep the first 128 attention-sink tokens exact. Bee also keeps at
least the newest 128 tokens exact, unlike the reference implementation's
partially filled suffix. The physical ubatch controls only temporary workspace;
it never enlarges that logical exact suffix.

### When to use it

Use KVarN when persistent KV-cache memory is the limiting resource and the model
has a supported attention layout. The general benchmark ladder starts with
`kvarn5 / kvarn4` and a 1024-token tail as its balanced default, with
`kvarn6 / kvarn5` as the more conservative body and `kvarn4 / kvarn3` as the
smallest recommended tier. These presets come from Qwen 3.6 27B measurements,
not a universal model guarantee. Measure the quality, prefill speed, generation
speed, and memory use of the exact model, backend, and context you plan to
serve.

See [KVarN KV Cache: Implementation and Benchmarks](https://anbeeld.com/articles/kvarn-kv-cache-implementation-and-benchmarks) for the algorithm, Bee's exact-tail deviation, and matched-format comparisons. The current combined recommendation ladder is in the [README](../README.md#general-kv-cache-ladder).

### Key arguments

- [`--cache-type-k`](beellama-args.md#kvarn-cache-types-and-swa-overrides)
- [`--cache-type-v`](beellama-args.md#kvarn-cache-types-and-swa-overrides)
- [`--cache-type-k-swa`](beellama-args.md#kvarn-cache-types-and-swa-overrides)
- [`--cache-type-v-swa`](beellama-args.md#kvarn-cache-types-and-swa-overrides)
- [`--kv-tail-tokens`](beellama-args.md#kv-cache-precision-tail-for-quantized-caches)
- [`--kv-tail-type`](beellama-args.md#kv-cache-precision-tail-for-quantized-caches)

With KVarN, omitted `--kv-tail-tokens` and numeric `0` both retain the
intrinsic 128-token exact suffix. A positive request enlarges that suffix,
rounding upward to complete 128-token KVarN groups and capping at the group's
full or SWA visibility window. `auto`, positional lists, named roles, and
structural group IDs use the same group resolution as standard-cache tails.
F16 is the paper-faithful KVarN default. Standard quantized tails default to
BF16. Either cache family accepts an explicit F16 or BF16 override.
A request covering the whole group uses one native F16/BF16 cache instead of
allocating compressed records plus a redundant exact overlay. For SWA this is
a compact `W + R` ring; it does not retain the physical `W + U` execution
reserve as persistent exact payload.

KVarN durable prompt-cache reuse remains descriptor-group aligned: current G128
presets publish and restore checkpoints only at complete 128-token boundaries.
The bounded live exact frontier still supports the existing speculative
micro-rollback path, but sealed compressed history is never split into an
arbitrary-position record. Standard KV is not subject to this group boundary;
its precision-tail state can restore a validated logical position while a hot
partial checkpoint references the still-resident body instead of rereading it.

### Measurement and validation

Run KLD or perplexity with the same corpus, context, batch size, and cache pair
as the intended workload. Keep both `-b` and `-ub` identical between baseline
and candidate runs. Record the model file, command, prompt or corpus, sampling
settings, GPU, and commit with every result.

CUDA KVarN prefill uses direct records for supported shapes and transient F16
K/V windows for unsupported shapes. The
target-context default keeps one window through 65,536 active tokens to avoid an
additional partial-softmax merge. `--kvarn-window-chunk` and
`--spec-draft-kvarn-window-chunk` select positive token counts for the target
and owned draft contexts independently. The draft context defaults to `2048`,
which keeps its transient F16 workspace bounded for shallow speculative models;
the target context falls back to `GGML_KVARN_WINDOW_CHUNK`. The value does not
change the context size, retained cache, KVarN bit width, or precision-tail
length. Smaller windows remain mathematically online-softmax equivalent but
change floating-point reduction order, so KLD comparisons must record both
context settings.

The CUDA specialized split, SWA-vector, and tiled descriptor-native MMA routes
publish the same optional FP32 `(maximum, denominator)` metadata as upstream
FlashAttention. For 64-dimensional heads, query widths 1 through 16 are eligible
for split decode when the device and concrete geometry support it. Geometry
selection keeps the single-query KV partition so autoregressive generation and
speculative verification use the same online-softmax partitioning; if no valid
geometry exists, dispatch retains the portable or materialized fallback. Other
head dimensions keep their existing split limit of eight rows and generic-MMA
policy. Q9-Q16 batches with GQA above four use a fused 128-column tile when the
concrete kernel fits the device's opt-in shared-memory budget and has nonzero
measured occupancy; all other devices and shapes retain the regular tile
matrix. An attached precision tail therefore does not force KVarN away from its
shape-selected native route. `llama-bench` reports requested and effective
tail sizes plus split, vector, generic, and prefill route counts so this remains
observable.

The July 2026 RTX 3090 / CUDA 13.1 recovery run used the Qwen 3.6 27B Q5_K_S
and Gemma 4 31B Q5_K_S models, `-b 2048 -ub 512`, 128 decode tokens, and five
repetitions in the canonical 56-row matrix. Ratios below use each run's matched
BF16 median at the same depth:

| Model | Context | KVarN4 request 0 / effective 128 | KVarN4 request 1024 | 1024 versus default |
|---|---:|---:|---:|---:|
| Qwen 3.6 27B | 16K | 0.983x | 0.971x | 0.988x |
| Qwen 3.6 27B | 32K | 1.060x | 1.048x | 0.989x |
| Qwen 3.6 27B | 64K | 1.176x | 1.168x | 0.993x |
| Gemma 4 31B | 16K | 0.839x | 1.116x | 1.330x |

No accepted KVarN row used generic MMA fallback. Qwen used split decode;
Gemma request-zero exercised both D512 split and D256 SWA-vector decode. A
requested 1024-token tail covers Gemma's SWA group with native-exact storage.
These ratios predate compact current-source storage and are retained as baseline
evidence, not as a performance claim for the current implementation.

`llama-bench --kv-memory` enables synchronized CUDA checkpoints and cache-owned
component accounting. It is intentionally opt-in and excluded from speed runs.
The corresponding 18-row measurement found:

| Model / context | Request | Q4_0 KV-related peak | KVarN4 KV-related peak | KVarN4 difference |
|---|---:|---:|---:|---:|
| Qwen 16K | 0 | 292.50 MiB | 395.21 MiB | +35.1% |
| Qwen 16K | 1024 | 503.70 MiB | 447.71 MiB | -11.1% |
| Qwen 64K | 0 | 1156.50 MiB | 1253.35 MiB | +8.4% |
| Qwen 64K | 1024 | 1559.70 MiB | 1305.85 MiB | -16.3% |
| Gemma 16K | 0 | 703.12 MiB | 1683.66 MiB | +139.4% |
| Gemma 16K | 1024 | 1936.89 MiB | 1823.04 MiB | -5.9% |

Request-zero is an explicit architectural tradeoff rather than a hidden
regression: KVarN must retain its intrinsic F16 suffix and compression staging,
while Q4_0 request-zero has neither an exact overlay nor tail-merge scratch.
Removing those KVarN allocations merely to beat Q4_0 would violate the quality
and precision-tail contract. At matched 1024/2048 requests KVarN retains a peak
advantage because its tail-attention transient high-water is smaller. From
Qwen 16K to 64K, exact and staging residency stay constant, compressed K and V
each grow by 420 MiB, and transient high-water grows by only 18.14 MiB; no
full-context exact mirror or unexpected context-sized metadata was found.

Compact native-exact storage is reported separately from compact exact-overlay
bytes, including exact-history, rollback-reserve, and transient estimates.
CUDA allocation remainders are also reported with their sign: positive values
are non-KV scheduler/graph/backend reservations, while negative values denote
allocator reuse/overlap or driver-baseline release rather than negative cache
ownership. Repeated grouped contexts showed only bounded first-use CUDA
reservation and zero cumulative per-context growth.

### Backend support and limitations

KVarN supports target contexts and owned draft caches for draft-simple, EAGLE3,
Qwen3.5/Qwen3.6 dense and MoE MTP, standalone Qwen3.8/Qwen4Exp MTP sidecars,
DFlash1/DFlash2, and non-MLA DSpark. DSV4/MLA DSpark fails closed because its
latent cache is incompatible with KVarN's dense K/V records. DFlash-family modes
use one K/V pair for both full-attention and SWA sub-caches. On capable CUDA
backends, owned DFlash1/DFlash2 D128/D256/D512 non-causal block attention can
consume records directly for supported query/domain/tail shapes. Unqualified
shapes and other backends retain materialized attention; persistent K/V remains
compressed on either route. Multi-stream SWA (`--parallel 2` or higher without
unified draft storage) stays materialized because record-native multi-slot
parity is not qualified. Non-MLA DSpark remains materialized. Shared
Gemma 4 MTP reads the target cache representation and does not allocate an
independent draft record store. N-gram modes have no draft model cache and
reject explicit draft KVarN selections during argument validation.
CUDA selects specialized descriptor-native FlashAttention on Turing and newer
GPUs, then falls back to a portable
direct-record route when those matrix instructions are unavailable or the
complete body-plus-tail request does not fit a specialized route. The portable
CUDA route consumes rotated compressed records and attached F16 or BF16 tails
directly for D64, D128, D256, and D512 heads. CUDA D64 decode remains on that
direct route at every KV length. Query batches above the backend's native
rotated-query limit transiently materialize the rectangular records and use
tiled FlashAttention. Persistent KVarN storage remains compressed, and the
native exact-tail merge avoids a full F32 KQ tensor.

ROCm/HIP selects between record-tiled split decode, eligible descriptor-native
WMMA/MFMA, and the same portable direct-record kernel. Unsupported AMD matrix
shapes remain on portable native attention instead of materializing the cache.
CPU has a backend-native direct-record attention path, including D64. Vulkan directly consumes
KVarN records and exact tails for supported D128, D256, and D512 shapes; D64
remains fail-closed there pending rectangular shader qualification. Its
standard-cache segmented route likewise consumes a quantized body, F16/BF16
history, and current K/V with one online FP32 softmax. Explicit materialization
remains a fallback for unsupported placements or shapes. Matrix-capable HIP and
CUDA retain descriptor-native large-batch prefill. Other portable backends
retain their advertised query limits. Vulkan requires shader Int64 and
buffer-device-address support. CPU placement is valid with KV offload disabled.

| NVIDIA architecture | Toolkit and package | Native KVarN route | Qualification |
|---|---|---|---|
| Turing and newer, SM 7.5+ | CUDA 12.4 or 13.3 | Specialized MMA/split/vector routes with portable fallback | Current release tier; CUDA 13.3 requires preview qualification, while its CUDA 13.1 predecessor was locally exercised on SM 8.6 |
| Volta, SM 7.0/7.2 | CUDA 12.4 | Native KVarN MMA and vector decode (m8n8k4 fragments), quantized-KV vector decode, portable direct body-plus-tail attention | Explicit build target; real-device validation required |
| Pascal, SM 6.0/6.1/6.2 | CUDA 12.4 | Portable direct body-plus-tail attention | Priority compatibility target for issue #112; real-device validation required |
| Maxwell, SM 5.0/5.2/5.3 | CUDA 12.4 | Portable direct body-plus-tail attention | Experimental until an SM 5.2 device passes runtime gates |
| Kepler | Not in the CUDA 12.4/13.3 release lane | None | Unsupported |

Use the CUDA 12.4 release package for Maxwell, Pascal, or Volta. CUDA 13.3
does not contain device code for those architectures. Build coverage proves
that a translation unit accepts a target; it does not prove runtime
correctness, memory behavior, or performance on that GPU.

### Volta D256 split-D prefill (standard caches)

Separately from KVarN, Volta has its own D256 prefill route for ordinary
(non-KVarN) K/V caches. The stock `mma_f16` prefill configuration for that
geometry (`<256,256,32,2>`) holds the complete 256-wide PV accumulator in every
warp and spills; ptxas reports 496 bytes of stack at the 255-register cap. The
split-D kernel in `fattn-sm70-d256.cu` pairs two warps on the same Q rows
instead: the pair splits the KV columns for QK, passes the scores through a
pair-shared shared-memory tile, and then splits the output dimension for PV so
each warp accumulates only 128 of the 256 dims. Spill drops to 48 bytes of stack
at the same register budget. Two operand-path refinements keep the same
arithmetic but remove hot-path waste: the shared score tile is row-padded
(`32 + 1` floats) so the thread-local softmax reads do not all hit the same
shared-memory bank, and K/V are double buffered with the next KV tile
prefetched while the current one computes, which also drops the per-tile
barrier count from four to two. Upstream issue #28037 documents why this is the
remaining lever on Volta: the gap to Turing and newer is architectural (m8n8k4,
no `ldmatrix`, no `cp.async`) and cannot be closed by configuration tuning.

The route applies only when every one of these holds: Volta device, `head_dim`
256 for Q/K/V, prefill with `ne01 >= 256`, and no ALiBi, logit softcap, or
attention sinks. Everything else keeps the existing route, and a KVarN
FlashAttention op never reaches this code at all because KVarN is resolved
before the ordinary kernel selection.

**Mask handling.** The op carries no causality guarantee, so the additive mask is
authoritative and the kernel works for any mask. To avoid walking the whole cache for
every Q tile, the launcher scans the mask on the GPU for a per-(Q tile, sequence) KV
supremum and stops at it, reusing the same `flash_attn_mask_to_KV_max` pass the stock
tile and vector routes run; every KV block at or above the supremum is masked out for
all rows of its tile, so skipping it cannot change the output. When the mask does not
match what that scan needs (a KV length that is not a multiple of 256, a mask that is
not row-contiguous in half elements, or a tile whose rows would run past the mask), the
bound is dropped and the kernel scans every KV block, which is always correct.

The skip is only as large as the mask allows. For a causal mask with `q_len` Q rows and
`kv_len` KV columns it recovers roughly `50% * q_len / kv_len` of the KV block visits,
so a fresh equal-length prefill regains about half of them, while a prefill into a long
existing cache gains very little. That is a property of the mask, not of the bound: with
history present, the newest KV columns are visible to every Q row.

**Cache types.** The route accepts the same K/V type contract as the rest of
the CUDA FlashAttention path, and 256 is a multiple of every accepted block
size, so the whole quantized range is usable:

- **F16** is read directly from the cache.
- **Every other accepted type** (Q8_0, Q6_0/Q6_1, Q5_0/Q5_1, Q4_0/Q4_1,
  Q3_0/Q3_1, Q2_0S/Q2_1, BF16, IQ4_NL, F32) is materialized into the f16 mirror
  by the launcher, exactly as the stock `mma_f16` route does. K and V may use
  different types, so `-ctk q4_0 -ctv f16` works.
- The mirror is transient and sized to the visible `kv_len`. Its axis order is
  whatever the conversion the stock route picked produced: the strided walk
  (`to_fp16_nc`) emits a dense `[batch][head][kv][D]` mirror, but the whole-tensor
  convert is a linear copy that leaves the mirror in the source's memory order. The
  route therefore takes the mirror's strides from the source tensor, not from its
  shape. It is not free (~470 MB at a 229k context with a `q4_0` K and 4 KV heads)
  but the dequantization itself is a small fraction of prefill time, which is why
  in-kernel quantized loads are not worth it here: a hand-rolled q4-direct variant
  measured **3.6% slower** at 176k because the narrow per-block loads cost more than
  the bulk dequant pass they replace.

The 3-way KV split (SplitKV3) is still not part of this route.

The kernel is compiled by `-DGGML_CUDA_SM70_D256=ON` (the default). With the
option off, `fattn-sm70-d256.cu` stubs itself out and the route never selects.

| Env var | Default | Behavior |
|---|---|---|
| `LLAMA_SM70_D256` | unset | **Opt-in.** Only `1` (or any value other than `0`) enables it; unset or `0` keeps the stock kernel. It stays opt-in because it is at best at parity with the stock route on a V100 today, not because it is unvalidated: it now passes the `FLASH_ATTN_EXT` correctness suite on a Tesla V100-PCIE-32GB (see below). |
| `LLAMA_SM70_D256_DEBUG` | unset | `1` prints every route decision instead of only the first one |

The route is validated on a real V100 (Tesla V100-PCIE-32GB, driver
580.159.04) across `tests/test-backend-ops` `FLASH_ATTN_EXT`: F16 and quantized
KV caches, grouped-query shapes, multi-head prefill, arbitrary additive masks,
and every route-triggering geometry in the suite. Three contracts are worth
knowing about because getting any of them wrong produces silently wrong prefill
output, not a crash:

- `GGML_OP_FLASH_ATTN_EXT` returns `permute(0, 2, 1, 3)`, so `dst` is
  `[D][heads_q][q_len][batch]` while `Q` is `[D][q_len][heads_q][batch]`. For
  `dst`, `nb[2]` is the query-row stride and `nb[1]` is the head stride — the
  opposite of `Q`. The two coincide when `heads_q == 1`, so a swap is invisible
  on single-head shapes and scrambles every row on real models.
- Exact-tail FlashAttention (`dst->src[5..11]`) runs its body as a
  normal FlashAttention op with a per-(row, head) max/sum meta in `src[8]`,
  which the stock kernels publish and the merge consumes. This route now
  publishes the same final `(row_max, row_sum)` pair for every row it computes
  (in the flat `(sequence*rows + row)*heads + head` layout the merge reads), so
  it serves those body and tail passes directly when the meta is a contiguous
  `[2][heads_q][q_rows][sequences]` f32 tensor; only a meta with an unexpected
  layout keeps the pass on the stock MMA_F16 route.
- The f16 K/V mirror is **not** always `[batch][head][kv][D]`, because
  `ggml_is_contiguously_allocated()` compares the tensor's extent rather than its
  axis order: it is true for any gapless tensor, including the permuted KV cache
  view llama.cpp builds for FlashAttention, whose `nb[1]` spans all KV heads and
  whose `nb[2]` is one row. `launch_fattn` converts that case with the whole-tensor
  path and rescales the source strides into f16; taking the mirror strides from the
  shape instead reads it transposed and turns prefill into noise. The suite covers
  it with a `permute={0,2,1,3}`, `kv_view=0`, `D=256` quantized case; without it the
  bug is invisible because every other harness K/V is either F16 or a view that
  takes the `to_fp16_nc` branch.

| HIP architecture | Physical wave | Native KVarN route |
|---|---:|---|
| RDNA3, RDNA3.5 | 32 | WMMA generic/prefill (D256 on fp32-accumulator tiles, qualified on gfx1100) and occupancy-selected split decode |
| RDNA4 | 32 | WMMA generic/prefill up to D128; D256+ stays on portable direct-record attention until its fp32 tiles qualify |
| CDNA1-CDNA4 | 64 | MFMA generic/prefill and physical-wave split decode |
| Older GCN, RDNA1, RDNA2 | device default | Portable direct-record attention |

CDNA fast routing is compiled and selected by capability but remains
experimental until hardware parity and performance results are published.
MUSA explicitly remains on the portable route.

On HIP, Bee reports `integrated = false`, backing out the upstream APU
zero-copy host-buffer path after async-execution corruption was observed
(PPL 5.9243 -> 8.51+ without `HIP_LAUNCH_BLOCKING`). This changes APU
tensor placement off host-mapped memory and therefore VRAM headroom; the
trade-off is unmeasured (no APU hardware available).

Set `GGML_KVARN_DEBUG_ROUTES=1` to log the selected CUDA/HIP route, compute
capability, rotated/original domain, K/V bit widths, query and KV counts,
attached exact-tail rows and type for integrated entries, entry path, and
fallback reason. Startup tail-policy logs and `llama-bench --kv-memory` remain
the sources of requested and effective tail coverage for compact two-pass
entries.

Vulkan direct decode groups up to four GQA query heads per reconstructed K/V
head and uses split-K when the query/head grid alone cannot occupy the device.
Its split partials are reduced through the standard Vulkan FlashAttention
reducer, including attention sinks and exact-tail contributions.

For large dense prompt blocks, Vulkan validates per-stream record ownership on
the device and performs WHT, quantization, and record commit in parallel. The
route starts at 384 tokens per stream and reuses the cache conversion workspace
rather than adding a new peak allocation. Invalid or non-dense layouts use the
monolithic store fallback. Devices that permit 256- or 512-thread workgroups
use a full-head WHT shader; other devices keep the portable 128-thread path.
Both paths use physical subgroup operations and support subgroup widths 32 and
64. Vulkan materialization prepares the live history/current descriptor once
per stream before expanding output rows.

Set `GGML_KVARN_DEBUG_ROUTES=1` for bounded route diagnostics and
`GGML_VK_PERF_LOGGER=1` for synchronized per-operator Vulkan timestamps.
The route telemetry distinguishes native attention, explicit materialization,
parallel and monolithic stores, and rejected shapes.

`llama-bench --kv-memory` resolves route and transient-memory telemetry from the
configured benchmark device rather than the first loaded backend. Its JSONL
output includes the complete versioned route counters and synchronized device
allocation checkpoints. The historical `cuda_used_*` field names remain for
harness compatibility, but contain the selected device's values on Vulkan.
Vulkan reports backend-private KVarN workspace separately from graph-planned
transient bytes and clamps `VK_EXT_memory_budget` availability to the physical
heap, including the valid high-pressure case where reported usage exceeds the
current budget.

Each selected layer must be owned by a backend that implements KVarN store and
attention, or an explicitly supported materialization fallback. Unsupported
placements fail closed. Explicit draft KVarN requires exactly one model-backed
speculative mode with an owned draft cache; it never silently runs the ordinary
quantized backing cache. CUDA is runtime-qualified for draft-simple, EAGLE3,
audited Qwen MTP, DFlash1/DFlash2, and DSpark. DFlash is also qualified for
two-device tensor-parallel target, draft, and combined placements on RTX 3090.
HIP/ROCm, Vulkan, heterogeneous multi-GPU, and multimodal DFlash-family routes
remain unqualified.

## Standard low-bit KV caches

### What they are

Bee retains the standard cache types `q6_1`, `q6_0`, `q3_1`, `q3_0`, `q2_1`,
and `q2_0` across CPU and CUDA `SET_ROWS`/`GET_ROWS`, including CUDA
FlashAttention vector coverage. Cache-facing `q2_0` is internally
`GGML_TYPE_Q2_0S`, distinct from upstream's serialized Q2_0 weight format.

### When to use them

Use these types for shared or unsupported draft-cache routes, for target models
that cannot use KVarN, or when a
conventional quantized KV layout is easier to compare across backends.

### Key arguments

- [`--cache-type-k`](beellama-args.md#kvarn-cache-types-and-swa-overrides)
- [`--cache-type-v`](beellama-args.md#kvarn-cache-types-and-swa-overrides)
- `--spec-draft-type-k` (including `kvarn2`, `kvarn3`, `kvarn4`, `kvarn5`, `kvarn6`, and `kvarn8` for supported owned model-backed speculative contexts)
- `--spec-draft-type-v` (same values and routing rule)
- [`GGML_CUDA_FA_ALL_QUANTS`](beellama-args.md#cuda-flashattention-build-policy)
- [`GGML_CUDA_FA_NO_BF16`](beellama-args.md#cuda-flashattention-build-policy)

### Measurement and validation

Compare cache formats with identical model, context, corpus, `-b`, and `-ub`
values. A build with the default CUDA policy contains 50 standard vector pairs;
the ALL option contains 169. `GGML_CUDA_FA_NO_BF16=ON` drops every BF16 pair,
leaving 49 default or 144 with the ALL option.

### Known limitations

The user-facing `q2_0` cache name must not be treated as upstream's Q2_0 weight
format. A requested CUDA FlashAttention pair must be compiled by the selected
build tier.

## KV cache precision tails for quantized caches

### What it is

The KV cache precision tail (KVCPT), set with `--kv-tail-tokens`, makes the newest
attention-visible entries exact or near-exact in F16, BF16, or Q8_0 for standard
quantized caches, and exact in F16/BF16 for KVarN
target caches. A partial request overlays
a compact `N + R` exact-history ring while retaining the complete selected
quantized cache; current-ubatch K/V is a separate graph-local exact source.
A standard quantized tail defaults to BF16, while a KVarN tail defaults to F16;
`--kv-tail-type` can explicitly select F16, BF16, or Q8_0 for a standard cache and
F16/BF16 for a KVarN cache.
A request covering an SWA group's full visibility window uses a bodyless
compact-native `W + R` F16/BF16 ring when the segmented route is supported.
Non-SWA full-context groups keep their established representation. Source selection is
per query, so a 512-token prefill does not make the same 512 rows exact for
every query. Body and tail logits share one FP32 softmax; the runtime does not
normalize two attention results independently.

A standard cache can also store its exact-history ring in `q8_0`
(`--kv-tail-type q8_0`), halving the memory of an F16/BF16 tail at a small KLD
cost versus the exact representation. The stored tail stays quantized; only the
per-attention pack workspace reconstructs rows. The quantized tail always goes
through the packed FlashAttention vector path on CUDA (the F16/BF16-only
indexed-small kernel is skipped), and short quantized tails are padded to the
256-row kernel stride with the extra rows masked out. This makes `q8_0` a
practical middle ground between a full F16/BF16 tail and no tail at all for
VRAM-constrained Gemma 4 deployments on Volta, where the stored rows save memory
and decode still reads them natively. On backends without a complete quantized-tail
route (Metal, SYCL, Vulkan), the explicit `q8_0` request fails closed instead of
silently downgrading. `q8_0` is limited to standard caches: a KVarN tail lives
in the rotated WHT domain and must stay F16/BF16, so requesting `q8_0` with a
KVarN cache is rejected during context creation rather than failing later in
the graph.

Route selection also records whether each model layer supplies an explicit
self-attention bias. That capability is derived from loaded layer tensors, not
an architecture-name allowlist. A biased layer never selects a native route
that cannot consume its bias, and graph construction rejects any mismatch
between the recorded route and the actual bias tensor.

The exact-history pool is owned by the standard cache and identifies rows by
stream, physical cell, and generation. Sequence copies share exact rows within
one stream and copy them into context-local slots across streams. Position
shifts rotate exact K rows together with the quantized body. CUDA can read the
compact pool and current K/V directly through per-query descriptors and merge
against ordinary FlashAttention normalization metadata. Vulkan has a bounded
direct operation for standard quantized bodies plus F16/BF16 history and
current segments at head dimensions 128, 256, and 512. It evaluates the body,
history, and current keys with one online FP32 softmax and reports zero private
workspace for that route. The generic graph
composes persistent history and current K/V on the owning device, then gathers
the bounded per-query source union needed by the ordinary attention operators.
That fallback can duplicate graph-local source rows across a physical ubatch,
but never changes persistent capacity or materializes the full context.
Compact-native SWA allocates no compressed body.

Allocation, graph construction, graph identity, backend validation, and memory
telemetry consume one per-layer execution descriptor. It records the realized
body and exact types, body/bodyless representation, graph-local current
segment, padded body execution extent, explicit-bias requirement, owner device,
and selected route. A native route is checked against
`ggml_backend_dev_supports_op()` on the final fused operation, after all
descriptors and current sources are attached. Unsupported native shapes fail
closed before scheduling rather than appearing later as CPU/CUDA split
boundaries.

Exact overlays support both layer and tensor placement. Layer mode keeps each
body and K/V shadow on the device that owns the layer. Tensor mode projects the
body, standard shadow, KVarN records and staging, and exact history through one
typed cache-component split contract. Standard rows and exact tails split on
complete KV-head widths; KVarN records and staging split on their sliced-head
axis, so one head/group record never spans devices. A malformed split fails
during cache construction with the layer and component named in the error.

The local CUDA acceptance rows use two logical shards on one RTX 3090, including
`1,1` standard-tail and `3,1` KVarN-tail placement on Qwen3.6-27B at a 16K
context. Executable CPU/meta tests cover zero-head shards. This verifies local
projection and scheduling but not physical peer copies, NCCL, heterogeneous GPU
rollback, or per-device memory pressure; those remain external two-GPU gates.

KVarN differs from standard caches in three intentional ways. Its exact suffix
has a non-disableable 128-token floor, positive requests round upward to 128
tokens, and completed compressed records are written eagerly even while their
tokens coexist in the exact suffix. The KVarN body exports its FP32 row maximum
and denominator to the same tail merge used by ordinary FlashAttention. Sink,
body, and suffix masks therefore contribute each key exactly once. F16/BF16
canonical K/V rows are stored after RoPE for K and in the original V domain;
the compressed body retains KVarN's rotated-domain records.

Vulkan KVarN route reservation also queries the backend's own store and
split-K workspace planners. The resulting per-backend high-water is included in
the context compute breakdown before fit evaluates a candidate; runtime and
estimation therefore use the same sizing functions. With KVarN or a precision
tail active, fit performs an exact no-allocation validation of the upstream
candidate against the original device-memory snapshot. A measured shortfall is
fed back only as a guarded margin and upstream fit is restarted from pristine
inputs; repeated non-fitting candidates fail deterministically. Tail-disabled
ordinary caches take the unchanged single-call upstream fit path.

Standard unified and non-unified prompt caches preserve one continuous suffix
across requests and message boundaries. Unified KVarN uses the same shared
capacity model: completed 128-token record groups can be borrowed by any slot
instead of partitioning the context into fixed per-slot stripes. Only incomplete
record groups reserve cyclic F16 staging rows.

KVarN state is sequence-selective: live checkpoints retain only the selected
sequence's mutable frontier, exact-tail rows, and logical metadata, while
self-contained RAM state also owns that sequence's sealed record groups. Restore
validates the complete state before it publishes remapped destination records.
Other live sequences in a unified cache are neither gathered nor overwritten.

Prompt-cache planning distinguishes the lexical LCP, the boundary that all
target/draft/speculative components can restore, and the boundary actually
committed. Live slots and RAM entries are ranked by that safe restorable prefix,
not lexical similarity alone. KVarN durable checkpoints are eligible only on
complete descriptor boundaries; standard and recurrent caches retain upstream
batching and impose no Bee-specific 64-token cadence. `cache_prompt=false`,
slot eviction, corrupt or incompatible state, and the absence of one common
target/draft/speculative plan remain reason-coded misses.

RAM entries are immutable and repeatably restorable. Admission serializes a
self-contained target/draft/speculative candidate before publishing it and
clears an idle unified slot only after admission succeeds. Restore prepares and
validates every component without mutation, then commits the complete prepared
transaction; failed preparation leaves the destination unchanged without a
full-state preimage. Serialized checkpoint byte buffers use copy-on-write
sharing, but native KV blocks are not reference-counted or shared. Hot partial
state still emits logical-prefix manifests, so its work is not strictly
frontier-only. Accounted bytes include serialized entry payloads and count
shared immutable checkpoint buffers once; container capacity and allocator
overhead are intentionally excluded.

`--cache-disk` adds an opt-in automatic disk tier below the RAM cache. RAM
pressure demotes the oldest RAM-resident entry instead of dropping it: the
already-serialized self-contained payload plus its checkpoint appendix are
published to one swap file, the RAM buffers are handed to the writer so the
spill costs no copy, and the disk budget (`--cache-disk-mib`) evicts the oldest
disk entries independently. The entry keeps its tokens and checkpoint metadata
in RAM, so prefix planning and restorable-prefix ranking are unchanged; only the
payload moves. A restore materializes the payload, revalidates it, runs the
same prepared transaction as a RAM entry, and only then rehydrates the
checkpoint payloads, so the fail-closed contract is identical.

Files embed a layout identity fingerprint, a payload hash, and a token
correlation, and the directory is process-owned and session-scoped. Any
validation failure invalidates the entry and deletes the file rather than
reinterpreting state, and an entry whose only payload was lost this way is
removed from the cache. Spills are published before their bytes reach disk, so a
read that races the writer drains it; erasing an entry whose write is still in
flight removes the file once it lands. Payloads are mapped on read where the
platform supports it, so a restore faults reclaimable page cache instead of
allocating a second anonymous copy. The disk tier carries prompt-derived KV
state, so it is opt-in and should not point at shared or backed-up storage.

The tier is backend-neutral: it moves host-side serialized bytes and never
selects the device-resident state mode, so no CUDA/ROCm/Metal/Vulkan build is
required and behavior is identical on the CPU backend. Coverage is `main`-labeled
and needs no GPU: `test-server-prompt-checkpoint` (format, demotion, rejection,
budget, both read modes, deferred-write lifecycle), `test-kvarn-disk-swap-restore`
(bit-exact restore on in-process dense and hybrid tiny models),
`test-cache-disk-e2e` (real server: gating, a spill under RAM pressure, and a
restore served from disk), and `test-cache-disk-static` (wiring and
documentation invariants). Only the device-to-host copy of a real GPU KV cache is
left to hardware-backed runs.

`--cache-persist` adds an opt-in persistent tier above the swap tier: a clean
shutdown persists the whole prompt cache (RAM-resident and spilled entries) into
a separate directory, and the next startup rehydrates it when the identity
matches. The newest entries are materialized into RAM while they fit in
`--cache-ram`, so they behave like any other cache entry: they are counted
against the RAM budget and evicted as ordinary LRU candidates (an eviction frees
the RAM copy and leaves the file, which stays restorable lazily). Entries beyond
the budget stay metadata-only and are read from their files on demand. Spilled
entries are promoted by rename plus a 128-byte header re-stamp and their payload
is never read or rewritten; a sidecar `index.bin` carries the entry order,
serialized token sequences and checkpoint metadata. The identity fingerprint
additionally covers the model file itself (size, mtime, sampled content), so a
re-finetuned model with the same name but different content gets a fresh cache
instead of a state mix-up. Validation, fail-closed deletion and backend
neutrality follow the swap tier. Coverage: `test-cache-persist-e2e` (real
server: gating, a restart round trip with a spill promotion, and a
same-name/different-content rejection) and `test-cache-persist-static` (wiring
and fail-closed invariants).

For hybrid iSWA with multiple slots, eligible non-SWA layers keep KVarN while
SWA layers use the explicit, warned, bit-width-matched standard-cache fallback.
This is a supported hybrid placement rather than record reinterpretation;
single-slot layouts can retain KVarN in both groups when otherwise eligible.

Partial SWA storage retains its upstream-aligned compressed `W + U` body, but
its persistent exact history is `(N + R) * S` rows. Full-window SWA omits that
body and stores `(W + R) * S` exact rows. `U` controls only graph-local current
K/V and transient workspace; backend byte alignment does not add logical rows.
Unified ordinary body storage does not merge these logical exact histories.
Positive K-only MLA and DSA overlays are rejected during context creation.

### In-place SWA current segment (experimental, env-gated)

A sliding-window cache only needs to retain the window, but the default layout
retains `n_swa + n_ubatch` cells. The extra `n_ubatch` exists because the whole
ubatch is stored into the ring before attention reads it, so at that moment the
ring must hold both the old window and the new batch. Those rows are redundant:
the ubatch is already in the graph as `k_cur`/`v_cur`.

`LLAMA_SWA_INPLACE_CURRENT=1` removes the redundancy. The SWA attention becomes
a two-source operation — the window (body, in the cache) plus the ubatch
(current, in the graph) — and only the trailing window of the batch is written
back, after the attention, ordered by an explicit graph dependency. Backends run
both passes and merge the normalized partials with the same FP32 rescaling the
exact-tail route uses. Cells are addressed by `pos % size`, so the ring is the
window by construction.

Measured model, Gemma 4 31B, `-c 48000 -ub 4096`, `q8_0` K/V, 50 SWA + 10 full
layers, 8,192 (K+V) elements per SWA cell and 4,096 per full cell at 1.0625 B
per element:

| group | default | in-place current |
|---|---:|---:|
| full (10 x 48,128 cells) | 1,997.5 MiB | 1,997.5 MiB |
| SWA (50 layers) | 2,125.0 MiB (5,120 cells) | 425.0 MiB (1,024 cells) |
| **KV total** | **4,122.5 MiB** | **2,422.5 MiB** |

The 1,700 MiB difference is exactly `50 x 4,096 x 8,704 B`, i.e. `n_ubatch`
cells of dead weight. The mode is not free in every configuration: the exact-tail
route it generalises cost 1,405 MiB of transient workspace because it packed
`[history | current]` per layer, and this mode exists specifically to avoid that
by consuming both sources in place.

Constraints: single unified sequence, no precision tail on the SWA group, no
KVarN, no position shifts, CPU or CUDA backends. See
[`beellama-args.md`](beellama-args.md#in-place-swa-current-segment) for the
eligibility matrix.

### When to use it

Use the precision tail when a quantized cache saves needed context memory but
recent-token quantization changes quality. In the Qwen 3.6 27B measurements, a
1024-token tail captured most of the gain for low-bit bodies and was the balanced
starting point for both KVarN and standard caches. Prefer body precision when
old and recent tokens matter equally. A 2048-token tail is most persuasive when
the newest two thousand tokens are genuinely the privileged working set; larger
tails read more F16/BF16 data and are not performance-neutral.

Tail length is a quality, memory, and throughput choice. It is not a
prompt-cache correctness switch: state restore carries the exact rows and
coverage metadata required by the configured tail, including a zero-length
standard tail and KVarN's intrinsic minimum suffix.

Gemma 4 needs a separate policy. Its 1024-token sliding window makes a 1024 tail
exact across most layers, causing a sharp memory and throughput transition.
Standard q8 without a tail is the safer general default when throughput and
older-context coverage matter. When VRAM is the constraint and a small recency
edge is still useful, a short `q8_0` tail (128-256 tokens) lands between no tail
and a full F16/BF16 tail: it keeps the recent rows quantized at roughly half the
exact-tail memory and stays on the native decode path, while prefill follows the
same F16-materialization path any quantized body already uses. See [KV Cache Precision Tail: Implementation and Benchmarks](https://anbeeld.com/articles/kv-cache-precision-tail-implementation-and-benchmarks) and the [combined benchmark review](https://anbeeld.com/articles/kv-cache-quantization-benchmarks-kvarn-precision-tail) for the quality, memory, and throughput tradeoffs.

`auto` requests 1024 exact tokens for every applicable canonical target-cache
group and caps each request by that group's effective context or attention
window. It is deliberately architecture-agnostic and is not a claim that 1024
is the quality or performance optimum for a particular model.

### Key arguments and APIs

- [`--kv-tail-tokens`](beellama-args.md#kv-cache-precision-tail-for-quantized-caches)
- [`--kv-tail-type`](beellama-args.md#kv-cache-precision-tail-for-quantized-caches)
- `llama_kv_tail_config_*` for model-bound group discovery and overrides
- `llama_kv_tail_request_*` for immutable model-independent fit/final requests
- `llama_kv_tail_get_coverage` for per-sequence, per-group coverage
- `llama_kv_tail_get_coverage_aggregate` for context/server aggregation
- `LLAMA_STATE_SEQ_FLAGS_BODY_ONLY` for an intentional lower-precision state export

Implementation decisions and non-local hardware verification packages are in
[`development/std-quant-kv-precision-tail.md`](development/std-quant-kv-precision-tail.md) and
[`development/std-quant-kv-precision-tail-backend-verification.md`](development/std-quant-kv-precision-tail-backend-verification.md).
KVarN-specific workspace, attention, and state decisions are in
[`development/kvarn-precision-tail.md`](development/kvarn-precision-tail.md).

### State and compatibility

For standard caches, the default length is zero and preserves the ordinary
topology. KVarN always resolves at least its intrinsic 128-token suffix.
Sequence state writes validated KV-tail manifest version 5 and can
transfer tail tensors through host buffers or the on-device tensor protocol.
Version 5 records exact source cells and generations, local tail slots,
insertion order, and the per-sequence write cursor so selective unified-cache
restore cannot alias an unrelated sequence or reorder its exact frontier.
Overlay states reject a different structural group, resolved length,
representation, rollback horizon, KVarN preset, or F16/BF16 type before
mutation. Manifest version 2 remains readable for legacy non-compact layouts;
version 1 remains readable with conservative degraded provenance and cannot
upgrade incomplete historical evidence to exact. Native-exact state is already
present in the ordinary body and has no duplicate shadow section. Standard
body-only compatibility state and explicit body-only state begin with
observable degraded coverage and refill from original activations on later
writes. Sequence copies publish body membership and positions immediately;
deferred exact rows materialize in one batch when state data or another direct
consumer needs them. KVarN state version 15 stores sequence-selective logical
record groups, compact exact payloads, selected stage rows, and destination
record remapping independently of transient workspace. Partial live checkpoint
state omits sealed records already retained by the context; self-contained RAM
state owns them. Compatible version 12 and 13 state remains readable; version 11
is rejected because it serialized the old workspace-dependent layout. Dequantized
body rows are never labeled exact. Server metrics report requested and exact
tokens, coverage group states, and degraded sequences.

Completion timings expose `cache_lcp_n`, `cache_planned_n`,
`cache_reprocessed_n`, `cache_source`, and `cache_reason`; API cached-token usage
is the committed count. Prometheus metrics expose RAM admission/restore totals,
resident bytes, busy-slot overlap, and precision-tail coverage/degradation.

BeeLlama v0.3.x sessions and its v11 KVarN state are intentionally incompatible
with the v0.4.0 cache type IDs and logical-record format. Restore fails closed;
there is no compatibility reinterpretation or migration shim.

Restore is transactional for both host and on-device readers. Tensor writes and
KVarN metadata remain private until the complete frame, dimensions, layer set,
and payload lengths validate; any error cancels staged work and leaves the live
destination usable. Deferred standard-tail copy reports allocation/transfer
preparation and compute failures distinctly. A failed destination may be
evicted as cleanup, but state save, the next decode, sequence reuse, and server
handoff cannot observe it as a completed copy.

### Backend routes

CUDA, CPU, and Vulkan KVarN routes are hardware verified. The portable
CUDA/HIP implementation is also exercised on CUDA with the optimized paths
forcibly disabled. AMD WMMA/MFMA routing, physical-wave decode, and wave-aware
WHT are source-policy verified pending the configured ROCm CI build and AMD
hardware reports; no ROCm performance claim is made from CUDA results. Metal,
SYCL, and generic OpenCL contain the required generic operator
families but are not hardware-verified by this release. OpenCL's
Adreno-transformed weight layouts are rejected by these row operators; flat
standard-cache storage uses the generic kernels. CANN overlay contexts are
rejected at context creation because fused shadow `SET_ROWS` is not supported;
successful source classification is not an Ascend hardware claim. Startup
diagnostics name the selected native or generic route; generic long-context
attention can be substantially slower.

For compact current sources, CUDA and HIP share the segmented history/current
implementation. CPU has the dense one-softmax reference route. Vulkan consumes
the quantized body, compact history, and current buffers through buffer device
addresses, validates every source before native dispatch, and evaluates them
with one online FP32 softmax. Supported mixed and bodyless exact routes remain
native; unsupported shapes or source layouts fail closed or use the explicit
device materialization fallback instead of ignoring current rows or relying on
an accidental scheduler fallback.

### July 2026 compact-tail correction

The completion run used Gemma 4 31B Q5_K_S at context 16384, `-b 2048
-ub 512`, the persisted BF16 KLD baseline, and one repetition per requested
row. The GPU was concurrently occupied, so throughput was deliberately
excluded. Quality below is compared with the historical gain-curve article:

| Cache / tail | Result | Median KLD | Mean KLD | P99 KLD | P99.9 KLD | Maximum KLD | Same top |
|---|---|---:|---:|---:|---:|---:|---:|
| q5_0 / 0 | historical | 0.061747 | 0.626347 | 9.084101 | 18.731647 | 36.826859 | 76.802% |
| q5_0 / 0 | corrected | 0.061747 | 0.626347 | 9.084101 | 18.731647 | 36.826859 | 76.802% |
| q5_0 / 1024 | historical | 0.038569 | 0.469998 | 7.542499 | 16.978937 | 39.990627 | 79.989% |
| q5_0 / 1024 | corrected | 0.038596 | 0.462000 | 7.410694 | 16.760483 | 40.052086 | 80.185% |
| kvarn5 / 0 | historical | 0.041262 | 0.483087 | 7.594825 | 16.600363 | 33.928799 | 79.609% |
| kvarn5 / 0 | corrected | 0.041221 | 0.483046 | 7.608277 | 16.575455 | 33.928799 | 79.592% |
| kvarn5 / 1024 | historical | 0.036261 | 0.444201 | 7.325125 | 16.381313 | 38.840488 | 80.622% |
| kvarn5 / 1024 | corrected | 0.035761 | 0.445017 | 7.212839 | 16.502676 | 36.113117 | 80.590% |

The same corrected binary was measured in fresh processes with
`llama-bench --kv-memory --no-warmup -d 16384 -n 1`. These are cache-owned
bytes, not total-VRAM differences:

| Cache / tail | Persistent KV | Exact history + reserve | Staging | Persistent padding | Reusable transient high water | KV-related peak |
|---|---:|---:|---:|---:|---:|---:|
| q5_0 / 0 | 859.38 MiB | 0 | 0 | 0 | 0 | 859.38 MiB |
| q5_0 / 1024 | 1327.73 MiB | 880.86 MiB | 0 | 0 | 249.75 MiB | 1577.49 MiB |
| kvarn5 / 0 | 1170.70 MiB | 110.86 MiB | 220.00 MiB | 0 | 119.32 MiB | 1290.02 MiB |
| kvarn5 / 1024 | 1337.58 MiB | 880.86 MiB | 20.00 MiB | 0 | 126.06 MiB | 1463.64 MiB |

Gemma has 50 SWA and 10 global attention layers. At tail 1024, telemetry
records 50 native bodyless routes and 10 native mixed routes, with zero device
fallback and zero CPU layers. The q5_0 exact payload replaces 412.50 MiB of
SWA quantized body with 800 MiB of native-exact SWA rows and adds 80 MiB of
global exact overlay plus 0.86 MiB of rollback reserve. The resulting
468.36 MiB persistent delta is therefore fully reconciled. The previous
workspace-dependent persistent padding is zero; physical ubatch contributes
only to graph-local and reusable transient memory.

### Measurement and validation

Compare against the same ordinary cache pair with identical context, batch,
ubatch, prompt, and sampling settings. Record the selected representation,
persistent VRAM, and both prompt and generation speed as functions of tail
length. Treat the uniform capped-1024 `auto` setting as a starting policy and
measure the exact workload before deploying it.

## Upstream DFlash with profit adaptation

### What it is

Bee uses upstream `draft-dflash` for drafting and adds a server-side profit
controller for DFlash1. If the draft maximum is omitted, Bee reads
`dflash.block_size` and uses one less than the block size, normally 15; the
controller remains default-on and can select shallower DFlash1 depths at
runtime. DFlash2 uses its fixed trained block limit and selector confidence.

### When to use it

Use DFlash when you have an upstream-format drafter trained for the exact target
model. For DFlash1, let the metadata-derived maximum and profit controller
establish a baseline before pinning a smaller depth. For DFlash2, tune the
static maximum and selector confidence against the target workload.

### Key arguments

- [`--spec-type draft-dflash`](beellama-args.md#dflash-and-adaptive-draft-depth)
- [`--spec-draft-model`](beellama-args.md#dflash-and-adaptive-draft-depth)
- [`--spec-draft-n-max`](beellama-args.md#dflash-and-adaptive-draft-depth)
- [`--spec-draft-ubatch-size`, `-ubd`](beellama-args.md#dflash-and-adaptive-draft-depth)
- [`--spec-dm-controller`](beellama-args.md#dflash-and-adaptive-draft-depth)
- [`--spec-dm-profit-baseline-interval`](beellama-args.md#dflash-and-adaptive-draft-depth)

### Measurement and validation

Compare adaptive and fixed-depth runs with the same prompt, target and draft
files, cache types, sampling settings, and GPU. Report generated and accepted
draft tokens as well as wall-clock throughput; output bytes are not a stable
cross-build oracle for speculative decoding. Draft contexts inherit target `-b`,
while physical `-ubd` sets draft work per batch without changing target `-ub`.
Smaller draft ubatches can reduce draft graph and workspace memory at the cost
of prompt catch-up throughput.

### Known limitations

The drafter must expose upstream `dflash` architecture metadata and tensor
names. Other DFlash GGUF schemas are unsupported. The profit controls apply only
to DFlash1; DFlash2, upstream simple, EAGLE3, MTP, and n-gram modes keep their
own draft-depth behavior.

## Reasoning loop guard and realtime control

### What they are

The loop guard detects periodic repetition in hidden reasoning. Its default
`force-close` mode asks the reasoning sampler to end the hidden section; `stop`
ends generation. Separately, an opted-in streaming chat completion can receive
a `reasoning_end` action through `/v1/chat/completions/control`.

### When to use them

Use the guard for models that can become trapped in long repeated reasoning.
Use realtime control when an external client, rather than a repetition score,
should decide when the model moves to its final answer.

### Key arguments

- [`--reasoning-loop-guard`](beellama-args.md#reasoning-loop-guard)
- [`--reasoning-loop-min-tokens`](beellama-args.md#reasoning-loop-guard)
- [`--reasoning-loop-window`](beellama-args.md#reasoning-loop-guard)
- [`--reasoning-loop-interventions`](beellama-args.md#reasoning-loop-guard)
- [Request control fields](beellama-args.md#realtime-reasoning-control)

### Measurement and validation

Test against both repeated and normal reasoning traces. A useful guard test
records the detected period, repeated coverage, intervention count, final stop
reason, and whether a final answer was produced. For realtime control, keep the
SSE stream open, send its completion id to the control endpoint, and verify the
request transitions out of hidden reasoning.

### Known limitations

Force-close and realtime control require a chat template with a usable reasoning
end sequence. Realtime control is opt-in per request, accepts only
`reasoning_end`, and acts only on a live completion id.

## INI presets

### What they are

Presets store ordinary option names without leading dashes. Router mode can load
multiple named model sections, apply a shared `[*]` section, and optionally
autoload selected models.

### When to use them

Use presets to keep model paths, cache policy, DFlash configuration, and loop
guard settings together, especially when one router serves several models.

### Key arguments

- [`--models-preset`](beellama-args.md#presets)
- [Preset key `load-on-startup`](beellama-args.md#presets)
- [Preset key `stop-timeout`](beellama-args.md#presets)
- Upstream `--models-max`

### Measurement and validation

Start with `--models-preset FILE`, inspect the router's model list, and verify
that CLI overrides win over preset values. Treat remote presets as executable
configuration and use only repositories you trust.

### Known limitations

Preset-only keys are not command-line arguments. Earlier TurboQuant, fork
DFlash, tree, and HALF_QUANTS settings are invalid in v0.4.0 presets. See
[INI presets](preset.md) for syntax and examples.

## KLD tooling

### What it is

`llama-perplexity` can save compressed base-model log probabilities and compare
a second run with them, reporting KL divergence and probability differences.

### When to use it

Use KLD to measure the quality effect of a KV-cache format while holding the
model, corpus, context, and batching constant.

### Key arguments

- [`--save-all-logits`](beellama-args.md#kld-measurement)
- [`--kl-divergence`](beellama-args.md#kld-measurement)
- [`--kl-divergence-base`](beellama-args.md#kld-measurement)
- Upstream `-c`, `-b`, and `-ub`

### Measurement and validation

Generate the base file first, then run the candidate with `--kl-divergence` and
the same evaluation tokens, logical batch, and physical ubatch. Treat a nonzero
process exit as a failed measurement rather than a score.

### Known limitations

The base file is tied to its vocabulary, evaluation tokens, and context size.
It is a measurement artifact, not a portable model format.

## KQ mask origin (narrower FlashAttention mask)

The FlashAttention mask is a host-written graph input. Without a mask origin it
spans the full KV cache: at 48k context with `-ub 4096` the base mask alone is
48128x4096x2 = 376 MiB in device memory, again in the pinned `CUDA_Host`
compute buffer, plus a 376 MiB host-to-device copy per ubatch.

With a mask origin the leading `origin` K/V columns are known to carry one
uniform value (all visible), so the mask stores only `[origin, n_kv)`. For a
dense single-sequence causal prefill that is the batch itself: 32 MiB instead of
376 MiB, with the host fill and the copy shrinking by the same factor.

`origin` travels on the attention op as
`GGML_FLASH_ATTN_EXT_OP_PARAM_KQ_MASK_ORIGIN` (plus
`..._KQ_MASK_PREFIX_VISIBLE` for the uniform value), so the mask tensor is
narrower while the K/V sources keep their full length.

Enabled automatically when every precondition holds, and disabled (with one log
line naming the reason) otherwise:

- FlashAttention on, causal attention, a unified KV cache, one sequence per
  ubatch, contiguous ascending positions, one device, no layer split;
- a dense, single-sequence KV prefix whose cells hold positions `0..origin-1`;
- no sliding window, no SWA ring, no KV precision tail, no Alibi, no M-RoPE,
  no mixed token/embedding batch, no shared-cell cache;
- none of the MLA/indexer/MSA architectures that consume the body mask with
  absolute columns;
- a backend that implements the contract. CUDA (vector, tile, MMA-F16, the
  sm70-D256 split-D path, and the KVarN direct, portable and chunked-window
  routes) and the CPU reference do; Vulkan, Metal, the SpacemiT RVV CPU kernels
  and the other backends do not, so they keep the full-width mask.

Mask origin applies to prefill batches only; decode masks are a few hundred KiB
and stay as they are. Set `LLAMA_KQ_MASK_ORIGIN=0` to force the full-width mask,
for example to A/B the change.

Because the compute buffers are sized from a reserve graph that has no batch
positions, the reserve graph is built with a synthetic mask extent so the
reserved buffers shrink too. The reserve graphs are only sized and split, never
filled or computed, and the synthetic extent is always at least as large as any
runtime mask. The allocator never shrinks a chunk, so a later non-compact
prefill graph (for example a resumed multi-sequence batch) grows the buffers
back to the full-width size; the saving then returns only after a restart.

## Tiered MoE experts

`gemma4-moe28` can load per-expert quantized banks: each of gate, up and down
has its own expert order and per-type GGML banks (v3 tier plans, v2
normalization, or v4 per-router-expert `types`). The assignment is produced
outside the repo; the converter validates the plan and writes
`ffn_<P>_exps[_tN].weight`, a per-projection `.perm` (router id to global slot),
masked-mode `.map`/`.mask` tables and the file-global `moe.tier_recipe`
provenance key. Gate/up remain paired per router expert by the ids pair index
even when their bank orders differ.

Use `--moe-tier-mode auto|native|masked|refuse` (default `auto`). `auto` selects
the native banked op only when every bank's backend supports it; otherwise
context creation fails instead of silently falling back to CPU. Native uses
`GGML_OP_MUL_MAT_ID_BANKS` with one shared pair compaction and activation
quantization over the concatenated bank slot space, then type-optimal owned-only
MMVQ/MMQ launches; gate/up may use the fused banked gate/up op when both are
tiered quantized banks. `masked` uses the existing `mul_mat_id` plus the
per-bank tables and is slower. CPU and CUDA have native banked paths; other
backends default-deny. CUDA also groups multi-token decode by expert and fuses
the unit-weight SUM reduction/top-k paths. See
[moe-expert-tiers.md](moe-expert-tiers.md).

## Removed systems

TurboQuant/TCQ, DDTree, CopySpec, the fork DFlash ring/capture/tape and reduced
verifier, the fringe controller, and their private arguments are not maintained
in v0.4.0. See [Migration from earlier versions](beellama-args.md#migration-from-earlier-versions)
for redirects and replacements.
