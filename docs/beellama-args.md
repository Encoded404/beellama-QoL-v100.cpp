# BeeLlama v0.4.7 argument reference

This page covers Bee-owned arguments and the upstream arguments whose behavior
BeeLlama extends. Run `llama-server --help` or `llama-cli --help` for the full
upstream surface. See [BeeLlama features](beellama-features.md) for use cases,
limits, and measurement guidance.

## Tiered MoE experts

Per-expert 2/3/4-bit tiers for `gemma4-moe28` are opt-in by a tiered GGUF file
and by mode. The tier plan is produced outside the repo; see
[moe-expert-tiers.md](moe-expert-tiers.md) for the schema and conversion flow.

| Argument | Environment | Default | Description |
| --- | --- | --- | --- |
| `--moe-tier-mode MODE` | `LLAMA_ARG_MOE_TIER_MODE` | `auto` | `auto` uses the native range op when every bank's backend supports it and otherwise refuses (never a silent CPU fallback); `native` requires it; `masked` uses the per-tier `.map`/`.mask` fallback and warns; `refuse` rejects tiered files. |
| `--fail-on-fallback` (quantize) | — | off | Abort `llama-quantize` if any tensor requires a fallback type. |

A tiered file requires a tier-aware build. The converter writes one `.perm`
per projection (router id → bank slot), per-tier `.map`/`.mask` tables for
masked mode, and the file-global `moe.tier_recipe` provenance key. Gate, up and
down have independent orders, cuts and types; the range op writes at the ids
pair index, so gate/up stay paired without a shared permutation. The router is
never permuted. `--moe-tier-mode masked` is for bring-up and unsupported
backends, not for calibration.

## KVarN cache types and SWA overrides

KVarN values are `kvarn2`, `kvarn3`, `kvarn4`, `kvarn5`, `kvarn6`, and
`kvarn8`. K and V may use different bit widths. Logical 64-dimensional K/V heads are
supported on the qualified CPU and CUDA routes with rectangular 64 x 128 K and
128 x 64 V records. D128/D256/D512 retain their existing 128 x 128 record ABI.

CUDA, ROCm/HIP, Vulkan, and CPU consume compressed KVarN records directly in
native FlashAttention paths. Vulkan requires shader Int64 and
buffer-device-address support for its direct route. An explicitly supported
materialization fallback retains compressed persistent storage when a native
route is unavailable. Pre-Turing NVIDIA GPUs use CUDA's portable rotated-domain
body-plus-tail route and require a CUDA 12.4 build or release package. CUDA
13.3 packages target Turing and newer architectures.

| Argument | Env var | Default | Behavior |
|---|---|---|---|
| `-ctk TYPE`, `--cache-type-k TYPE` | `LLAMA_ARG_CACHE_TYPE_K` | `f16` | Selects the target K cache. Bee adds the six KVarN values and standard `q6_0`, `q6_1`, `q3_0`, `q3_1`, `q2_0`, and `q2_1`. If only K or V is KVarN, the other side is promoted to the same KVarN width with a warning. |
| `-ctv TYPE`, `--cache-type-v TYPE` | `LLAMA_ARG_CACHE_TYPE_V` | `f16` | Selects the target V cache with the same values and one-sided promotion rule as `--cache-type-k`. |
| `-ctkd TYPE`, `--spec-draft-type-k TYPE` | `LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K` | `f16` | Selects the draft K cache. Bee accepts the six KVarN values for draft-simple, EAGLE3, audited owned Qwen MTP, DFlash1/DFlash2, and non-MLA DSpark contexts. A one-sided KVarN selection promotes draft V to the same width with a warning. |
| `-ctvd TYPE`, `--spec-draft-type-v TYPE` | `LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V` | `f16` | Selects the draft V cache with the same values and one-sided promotion rule. Target and draft cache selections remain independent. |
| `--kvarn-window-chunk N` | `LLAMA_ARG_KVARN_WINDOW_CHUNK` | `GGML_KVARN_WINDOW_CHUNK` or `65536` | Sets the target context's CUDA KVarN prefill materialization window. |
| `--spec-draft-kvarn-window-chunk N` | `LLAMA_ARG_SPEC_DRAFT_KVARN_WINDOW_CHUNK` | `2048` | Sets an owned draft context's CUDA KVarN prefill materialization window independently. |
| `--cache-type-k-swa TYPE` | `LLAMA_ARG_CACHE_TYPE_K_SWA` | Same as `--cache-type-k` | Overrides KVarN K precision for SWA layers. Accepts only the six `kvarnN` values, requires target KVarN, and must be paired with the V override. |
| `--cache-type-v-swa TYPE` | `LLAMA_ARG_CACHE_TYPE_V_SWA` | Same as `--cache-type-v` | Overrides KVarN V precision for SWA layers. Accepts only the six `kvarnN` values, requires target KVarN, and must be paired with the K override. |

Draft KVarN is runtime-qualified on CUDA for draft-simple, EAGLE3, the owned
MTP allowlist, DFlash1/DFlash2, and non-MLA DSpark. The CPU reference route is qualified
for owned MTP. Owned DFlash1/DFlash2 non-causal KVarN blocks use direct records
on capable CUDA devices for supported D128/D256/D512 shapes; unsupported
shapes and non-CUDA backends materialize without changing persistent storage.
Multi-stream SWA draft caches also retain materialized attention. Non-MLA
DSpark remains on the materialized route.
DSV4/MLA DSpark is incompatible with KVarN's dense K/V representation and fails
closed. Shared Gemma 4 MTP and MTP architectures outside the allowlist fail closed. For
Gemma 4 MTP, select target KVarN with `--cache-type-k/v`; the assistant reads
that shared persistent cache. HIP/ROCm and Vulkan DFlash-family draft KVarN
remain unqualified until backend runtime tests pass. N-gram modes do not own a
KV context and reject explicit KVarN `--spec-draft-type-k/v` selections during
argument validation.

CUDA KVarN prefill uses direct records on supported shapes and transient F16
K/V materialization windows on unsupported shapes.
D64 uses this tiled route when a query batch exceeds the backend's native
rotated-query limit. Decode remains record-native at every KV length.
`--kvarn-window-chunk N` and `--spec-draft-kvarn-window-chunk N` independently
set the positive token count per window for the target and owned draft contexts.
The draft option is useful for shallow speculative models whose transient F16
materialization workspace can otherwise outweigh their persistent KVarN cache
saving. The draft context defaults to `2048`; the target context falls back to
`GGML_KVARN_WINDOW_CHUNK`, which defaults to `65536`. Missing, zero, and
negative environment values use that target default. Values above the active KV
length are capped to that length. A smaller value reduces peak transient scratch
but adds partial-softmax merges and changes floating-point reduction order. It
does not alter context or persistent KV-cache capacity.

On HIP/ROCm, KVarN prompt prefill defaults to the F32-accumulator WMMA route
on arches whose tiles accumulate in fp32 (RDNA3/gfx11); RDNA4 stays on the
portable route until its fp32 tiles qualify. `GGML_KVARN_AMD_PROMPT_PORTABLE`
opts a prompt back into portable-native direct-record attention: any nonzero
value (conventionally `1`) selects portable, while unset, `0`, or
non-numeric values keep the WMMA default. The check runs before the generic
probe, so opting in does not pay for a discarded WMMA pass.

## KV cache precision tail for quantized caches

The KV cache precision tail (KVCPT) makes the newest attention-visible entries exact in F16 or BF16 for
standard quantized and KVarN target caches. A partial tail keeps the complete
quantized body and adds a compact exact-history ring. The active ubatch remains
a separate graph-local exact source. A full-window SWA request uses a compact
native-exact ring and omits the unread compressed SWA body. Supported draft-owned
MTP and DFlash KVarN caches do not inherit the target
tail or expose a draft-tail argument: their explicit request remains zero,
while KVarN supplies an intrinsic exact suffix of up to 128 tokens. DFlash uses
the same K/V pair for full-attention and SWA sub-caches. Other draft and
auxiliary contexts remain on standard cache types.

| Argument | Env var | Default | Behavior |
|---|---|---|---|
| `--kv-tail-tokens SPEC` | `LLAMA_ARG_KV_TAIL_TOKENS` | `0` | For standard caches, `0` keeps the ordinary cache path. For KVarN, omitted or `0` retains the intrinsic 128-token exact suffix. A number applies to every canonical group; KVarN rounds positive values upward to complete 128-token groups. `N0,N1` follows canonical group order, while `full=N,swa=N` accepts unique role aliases or structural IDs such as `full@l0`. Invalid, duplicate, incomplete, ambiguous, or wrong-length specifications fail context creation. `auto` requests 1024 exact tokens per applicable target-cache group, capped by that group's effective context or attention window. |
| `--kv-tail-type TYPE` | `LLAMA_ARG_KV_TAIL_TYPE` | `bf16` for standard caches; `f16` for KVarN | Selects `f16`, `bf16`, or `q8_0` storage for the compact history and compact-native SWA of a standard cache, or `f16`/`bf16` for a KVarN cache. An explicit value overrides the cache-family default in either direction. The `q8_0` tail keeps the recent-token rows quantized at half the memory of `f16`/`bf16`; it is available for standard caches only and has no automatic fallback, so an unsupported route fails closed rather than changing representation. Requesting `q8_0` while a KVarN cache is active is rejected during context creation. Other types are rejected. |

An omitted tail type remains automatic until context placement. If the standard
BF16 default lacks a complete Metal or SYCL route but F16 is complete, automatic
selection warns and resolves once to F16. Explicit `--kv-tail-type bf16` fails
instead of changing the requested representation. An explicit `--kv-tail-type
q8_0` is never downgraded: it either finds a complete route (CUDA and CPU, via
the quantized FlashAttention vector pair and the row-convertible CPU reference)
or fails context creation so the requested representation is not silently
replaced. Because a KVarN tail lives in the rotated WHT domain, `q8_0` is
rejected outright for KVarN caches (including the model-bound
`--kv-tail-request` path); only F16/BF16 tails are valid there.

Explicit values are capped by the group's effective attention window and context
capacity. KVarN values are also rounded upward to 128-token groups. Startup logs
show raw, requested, effective, and window lengths, the structural group ID,
participating layers, selected compact-overlay or compact-native-exact
representation, actual body and exact types, logical history rows, rollback
rows, graph-local body execution rows, owner backend, current-segment
presence, transient estimate, and memory increments. Native routes are checked
again against the final constructed operation. A mismatch fails context/graph
construction instead of allowing the scheduler to move that layer silently.

Before caches are built, Bee also checks whether at least one device serving the
tail's layers advertises a native KV-tail attention entry point. If none does,
every layer would run the generic tail route, which costs several times more
than plain quantized attention, so the context warns and declines the request:
`--kv-tail-tokens` resolves to zero and KVarN keeps its intrinsic 128-token
exact suffix. Shared Gemma 4 MTP follows the target context's already-resolved
decision. Set `LLAMA_KV_TAIL_ALLOW_GENERIC=1` to keep the requested tail on the
slower generic route anyway; any value other than an empty string or `0` enables
it.

The CLI is parsed once into an immutable, model-independent request. Fit probes
and the final context bind that same request to the model's canonical cache
groups, so `auto`, positional, named, and KVarN-minimum policies cannot diverge
between estimation and allocation. Public callers that need the same behavior
can create a request with `llama_kv_tail_request_init`, keep it alive through
context creation, assign the borrowed pointer to
`llama_context_params::kv_tail_request`, and then free it with
`llama_kv_tail_request_free`.

Let `N` be the resolved exact length, `U` the physical ubatch limit, `R` the
advertised suffix-rollback horizon, and `S` the number of exact streams. Compact
persistent exact capacity is `(N + R) * S` rows and is independent of `U`.
`U` sizes only graph inputs and reusable transient workspace. Backend buffer
alignment may round bytes but does not add logical rows. Exact history remains
per logical sequence even with `--kv-unified`. Positive tails on K-only MLA or
DSA attention are rejected during context creation.

`R` comes from the context's rollback requirement. Contexts that otherwise
request no rollback retain one row for the common one-token capability probe;
it never defaults to `U`. The memory capability API reports this bound, and a
larger speculative removal must use the checkpoint/reprocess path before cache
metadata is mutated.

Partial exact overlays are compatible with `--split-mode layer` and
`--split-mode tensor`. Layer mode keeps each shadow with its ordinary K/V body.
Tensor mode shards standard body/shadow rows, KVarN records and staging, and
exact history at complete KV-head boundaries through the model's meta split
descriptor. Invalid or unsupported component splits fail during cache
construction rather than after graph execution starts.

KVarN's physical staging depth is independent of this logical policy. Increasing
`-ub` may increase transient work but never increases persistent exact coverage.
Completed 128-token records are committed eagerly for partial tails, while the
canonical exact history stores only `N + R` rows. A fully covered SWA group uses
`--kv-tail-type` for its `W + R` compact-native ring and allocates no SWA KVarN
records or stage; non-SWA and partially covered groups remain KVarN.

Partial SWA tails retain the upstream-aligned compressed `W + U` body because
older visible rows still use it. Full-window compact-native SWA has no body and
stores exactly `W + R` persistent rows. In both cases current K/V is consumed
directly by the same attention softmax before an explicitly ordered history
commit.

`llama-bench --kv-memory` reports cache-owned bytes directly. The
`kv_k_payload_bytes`, `kv_v_payload_bytes`, `kv_exact_history_bytes`,
`kv_rollback_reserve_bytes`, `kv_staging_bytes`, `kv_padding_bytes`, and
`kv_resident_bytes` fields describe persistent ownership.
`kv_transient_bytes` is the observed reusable CUDA-pool high water and
`kv_peak_bytes` is resident plus transient. The per-route layer counters show
native bodyless, native mixed, planned device-fallback, and CPU layers. These
fields are more precise than deriving cache memory from whole-process VRAM;
the separate CUDA/WDDM fields remain useful for reconciliation and spill
detection.

Overlay state uses a framed standard-memory section. Exact restore requires the
same structural group, resolved length, representation, and exact type. Native
exact state is carried by the ordinary body and does not serialize a duplicate
shadow. The extended full and sequence state APIs accept
`LLAMA_STATE_SEQ_FLAGS_BODY_ONLY` to deliberately omit overlay shadows; loading
that state into a tail-enabled context is valid, but the coverage API reports
`LLAMA_KV_TAIL_DEGRADED_BODY_ONLY_STATE` until new writes refill the recent
window. Server metrics expose requested/exact token totals, complete/partial/no
coverage group counts, and degraded-sequence counts.

KVarN state version 15 stores sequence-selective logical compressed record
groups, compact exact payloads, selected stage rows, and destination remapping
independently of ubatch workspace, so state may move between `ub=128` and
`ub=512`. Live checkpoint state may retain sealed history already owned by the
context; `LLAMA_STATE_SEQ_FLAGS_SELF_CONTAINED` exports every payload needed
after the source is removed. Compatible version 12 and 13 state remains
readable; version 11 is rejected rather than reinterpreting its old physical
workspace layout. Tail length, type, preset, rollback horizon, representation,
and structural-group mismatches fail closed.

Sequence state writes precision-tail manifest version 5, including exact source
cell/generation identities, exact-tail local slots, insertion order, the
per-sequence write cursor, the compact representation, and rollback horizon,
and supports host or on-device tensor transfer. Version 4 remains readable;
manifest version 2 remains readable for non-compact layouts, while version 1
restores conservative degraded provenance. Immediate body
membership and position changes after sequence copy are preserved; pending
exact rows materialize as one batch when state data is requested.

Restore publishes no tensor or metadata changes until the complete state frame
has validated. A truncated, corrupt, mismatched, or failed backend transfer is
cancelled. Deferred precision-tail copy failures propagate through immediate state
save and subsequent decode instead of being reported as successful.

Prompt-cache message boundaries do not reset the suffix. Standard and KVarN
state is sequence-selective in unified and non-unified layouts. The planner
records lexical, restorable, and committed token counts and restores target,
draft, and speculative state as one prepared transaction. Live slots and RAM
entries are compared by safe restorable tokens before existing tie-breaks.
Standard and recurrent caches keep upstream prompt batching; KVarN alone adds
its descriptor-boundary eligibility rule. RAM entries use self-contained
immutable state, are repeatably restorable, and clear an idle unified slot only
after successful admission. Tail length affects quality, memory, and transfer
cost, not logical prompt-cache eligibility.

KVarN durable prompt checkpoints remain on complete 128-token descriptor
boundaries for the current G128 presets. The transient live exact frontier may still service the
existing bounded speculative micro-rollback contract; it does not turn sealed
history into arbitrary-position records. Standard KV has no KVarN group
constraint and may restore any validated logical position. For standard caches
with a precision tail, a hot partial checkpoint references the still-live body
and transfers its logical manifest and exact overlay. The manifest remains
proportional to the logical prefix, so this is not a native sealed-block arena
or a strictly frontier-only operation. Copy-on-write sharing applies to
serialized checkpoint byte buffers, not native KV blocks. Self-contained RAM
state continues to own and transfer the body because it must survive source
removal.

`--cache-disk DIR` adds an automatic third tier below the RAM prompt cache and
requires `--cache-ram`. When `--cache-ram` pressure would otherwise drop the
oldest entry, the already-serialized self-contained target/draft/speculative
state and its serialized checkpoint appendix are published to a single swap file
instead, bounded by `--cache-disk-mib` (default 2048, `-1` no limit, `0`
disable). A later request whose prompt matches a demoted entry is restored from
disk, reported as `cache_source = "disk"`. The RAM payload is handed to the
writer instead of copied, and spills are published before their bytes land, so a
read arriving first drains the writer rather than failing. Spills run on a
dedicated writer thread; the cache work itself only happens at request
admission, never during a decode.

Every swap file is validated before a byte is used: file magic and version, a
layout identity fingerprint covering the model metadata, tensor byte count and
every setting that determines the serialized layout, the recorded prompt-token
correlation, the section layout, and a payload hash. A mismatch, truncation,
corruption, identity change, or write failure invalidates and deletes the entry
rather than reinterpreting state, and an entry left without a usable payload is
removed from the cache so it cannot be selected again. Files are staged and
published with a rename, the directory is owned by the process and wiped at
startup and shutdown, and the tier is session-scoped: it is not reused across
restarts. Because a spilled file holds prompt-derived KV state, enable the tier
only where that is acceptable and keep the directory out of shared backups.

The tier is backend-neutral. It moves only host-side serialized state and never
selects `LLAMA_STATE_SEQ_FLAGS_ON_DEVICE`, so it needs no CUDA, ROCm, Metal, or
Vulkan build and behaves identically on the CPU backend. A GPU build changes
only the device-to-host transfer underneath the spill and restore.

`--cache-persist DIR` (default: disabled; requires `--cache-ram`; must not be
the same directory as `--cache-disk`) adds a persistent tier on top: on a clean
shutdown the whole prompt cache is persisted there, and the next startup with
the same layout and models rehydrates it. At startup the newest entries are
materialized into RAM while they fit in `--cache-ram`; older entries stay
metadata-only and are read lazily if a request matches them. A materialized
entry is an ordinary RAM-resident cache entry: it counts against the RAM budget,
becomes a normal eviction candidate, and a restore serves it from RAM
(`cache_source = "ram"`). Its file stays in place as the crash fallback, so a
shutdown re-indexes it instead of rewriting the payload. An entry the session
swap tier already holds is promoted by a rename plus an in-place 128-byte header
re-stamp; the payload is never read or rewritten. A RAM-resident entry is
written once from its already-serialized buffers. A small sidecar `index.bin`
records the entry order, the serialized token sequences, and the checkpoint
metadata — the parts that live only in RAM otherwise. The index is published
atomically last, so an interrupted shutdown loses the save instead of leaving a
stale partial one, and leftover entry files without an index record are removed
at the next startup. Restores served lazily from a persisted entry file are
reported as `cache_source = "disk"`.

The persist tier reuses the swap file format and its full validation chain
(magic, version, identity, token correlation, section layout, payload hash), and
its identity additionally fingerprints the model file itself: file size,
last-write time, and content slices spread across the file. Restarting the same
server keeps the cache; a rebuilt fine-tune with the same name but different
content (new mtime, or contents changed inside a sampled region) produces a
different identity, so its cache is refused and deleted instead of restored.
Entries carrying mtmd media tokens require the `--mmproj` of the next run to be
present when they are rehydrated, and are dropped otherwise. Like the swap
tier, persist runs on the CPU backend unchanged and should point only at
storage where prompt-derived KV state is acceptable; the directory must be
owned by a single serving instance.

Completion timing JSON includes `cache_lcp_n`, `cache_planned_n`,
`cache_reprocessed_n`, `cache_source`, `cache_reason`, `cache_disk_save_ms`, and
`cache_disk_load_ms`. Prometheus exports
`prompt_cache_admission_*_total`, `prompt_cache_restore_*_total`,
`prompt_cache_accounted_bytes`, `prompt_cache_disk_spill_total`,
`prompt_cache_disk_restore_total`, `prompt_cache_disk_entries`,
`prompt_cache_disk_bytes`, `prompt_cache_persist_entries`,
`prompt_cache_persist_bytes`, `n_busy_slots_per_decode`, and the
`kv_tail_*` coverage/degradation gauges. A nonzero restore-failure or degraded
tail metric is actionable rather than silently counted as a hit. Accounted
bytes are serialized payload accounting, not exact process-resident memory; the
disk byte gauge counts published entries, including a spill whose bytes are
still being written.

## DFlash and adaptive draft depth

The first five rows are upstream speculative controls with Bee-specific DFlash
behavior. The `--spec-dm-*` rows are Bee server additions.

| Argument | Env var | Default | Behavior |
|---|---|---|---|
| `--spec-type draft-dflash` | `LLAMA_ARG_SPEC_TYPE` | `none` | Enables upstream DFlash. |
| `--spec-draft-model FNAME`, `-md FNAME` | `LLAMA_ARG_SPEC_DRAFT_MODEL` | Unused | Loads an upstream-format `dflash` draft GGUF. |
| `--spec-draft-n-max N` | `LLAMA_ARG_SPEC_DRAFT_N_MAX` | Upstream: `3`; omitted DFlash: `dflash.block_size - 1` | Sets the maximum draft depth. An explicit CLI or env value always wins; upstream clamps values above the drafter's trained limit. A block-16 drafter therefore defaults to 15 only when this setting is omitted. |
| `--spec-draft-n-min N` | `LLAMA_ARG_SPEC_DRAFT_N_MIN` | `0` | Sets the minimum number of draft tokens used by upstream speculation. |
| `--spec-draft-ubatch-size N`, `-ubd N` | `LLAMA_ARG_SPEC_DRAFT_UBATCH_SIZE` | `128` or larger for parallel DFlash/DSpark | Overrides the physical batch capacity of a model-backed draft context without changing target `-ub`. A smaller draft ubatch can reduce draft graph and workspace memory, but it can also reduce prompt catch-up throughput. |
| `--spec-draft-p-min P`, `--draft-p-min P` | `LLAMA_ARG_SPEC_DRAFT_P_MIN` | `0.0` | Stops an individual greedy draft when its probability falls below `P`; this is independent of the profit controller. |
| `--spec-dm-controller MODE` | `LLAMA_ARG_SPEC_DM_CONTROLLER` | `profit` | For DFlash1, `profit` adapts depth from measured cycle profit and `off` keeps the resolved or explicit maximum static. DFlash2 always uses its fixed trained block limit and selector confidence; other speculative modes are unchanged. |
| `--spec-dm-profit-min F` | `LLAMA_ARG_SPEC_DM_PROFIT_MIN` | `0.05` | Sets the minimum margin over the no-spec baseline before clearing disable dwell. Range: `0.0` to `0.50`. |
| `--spec-dm-profit-raise-margin F` | `LLAMA_ARG_SPEC_DM_PROFIT_RAISE_MARGIN` | `0.05` | Sets the relative profit margin required to raise draft depth. Range: `0.0` to `1.0`. |
| `--spec-dm-profit-lower-margin F` | `LLAMA_ARG_SPEC_DM_PROFIT_LOWER_MARGIN` | `0.05` | Sets the relative profit margin required to lower draft depth. Range: `0.0` to `1.0`. |
| `--spec-dm-profit-ewma-alpha F` | `LLAMA_ARG_SPEC_DM_PROFIT_EWMA_ALPHA` | `0.15` | Sets the EWMA weight for profit statistics. Range: `0.01` to `1.0`. |
| `--spec-dm-profit-min-samples N` | `LLAMA_ARG_SPEC_DM_PROFIT_MIN_SAMPLES` | `3` | Sets the samples required before a depth's profit statistics are ready. Range: `1` to `64`. |
| `--spec-dm-profit-warmup N` | `LLAMA_ARG_SPEC_DM_PROFIT_WARMUP` | `0` | Sets measured samples for each initial positive-depth probe. `0` uses `--spec-dm-profit-min-samples`; range: `0` to `64`. |
| `--spec-dm-profit-baseline-interval N` | `LLAMA_ARG_SPEC_DM_PROFIT_BASELINE_INTERVAL` | `1024` | Sets active controller cycles between no-spec baseline probes. `0` disables periodic probes; range: `0` to `4096`. |

Model-backed draft contexts inherit target `-b/--batch-size` as their logical
capacity. Without an explicit `--spec-draft-ubatch-size`, draft physical size
is 128; for DFlash/DSpark it grows to `max(128, parallel * (n_max + 1))`
to fit merged noise blocks. An explicit value is not raised automatically.
Existing context normalization caps it to the inherited logical size, so `-b`
must also fit a merged block. Target `-ub/--ubatch-size` remains independent.
N-gram-only modes do not create a draft context.
## MARS relaxed verification

MARS (margin-aware relaxed) verification is a lossy speculative acceptance
rule: when the draft token is not the target's sampled pick, it is accepted
anyway if it ranks within `--spec-verify-mars-topk` of the raw target logits
and its softmax-probability ratio vs the raw top-1 is at least
`--spec-verify-mars-theta`. Because the accepted token deviates from the
target's own distribution, use it when higher draft acceptance is worth a
measurable output-distribution change. It is temperature-invariant and works
with every draft type.

| Argument | Env var | Default | Behavior |
|---|---|---|---|
| `--spec-verify-mars`, `--no-spec-verify-mars` | `LLAMA_ARG_SPEC_VERIFY_MARS` | Disabled | Enables MARS relaxed verification. With target backend sampling (`-bs`) the per-row top-k stats are computed on the device by a `GGML_OP_MARS_STATS` backend sampler; otherwise the raw logits are scanned on the host. |
| `--spec-verify-mars-theta P` | `LLAMA_ARG_SPEC_VERIFY_MARS_THETA` | `0.9` | Accepts a draft token ranked within `--spec-verify-mars-topk` when `exp(z_draft - z_top1) >= theta` (temperature-invariant). Range: positive. |
| `--spec-verify-mars-topk N` | `LLAMA_ARG_SPEC_VERIFY_MARS_TOPK` | `2` | How far down the raw target logit ranking a draft token may sit to be eligible for relaxed acceptance. Ranks are internally capped at 8. Range: positive. |

## Reasoning loop guard

| Argument | Env var | Default | Behavior |
|---|---|---|---|
| `--reasoning-loop-guard MODE` | `LLAMA_ARG_REASONING_LOOP_GUARD` | `force-close` | `off` disables checks, `force-close` asks the reasoning sampler to end hidden reasoning, and `stop` ends generation when a loop triggers. |
| `--reasoning-loop-min-tokens N` | `LLAMA_ARG_REASONING_LOOP_MIN_TOKENS` | `512` | Delays hidden-reasoning checks until `N` reasoning tokens have been seen. Must be non-negative and at least the minimum coverage. |
| `--reasoning-loop-window N` | `LLAMA_ARG_REASONING_LOOP_WINDOW` | `1024` | Sets the token-tail window inspected for repetition. Must be positive and at least the minimum coverage. |
| `--reasoning-loop-max-period N` | `LLAMA_ARG_REASONING_LOOP_MAX_PERIOD` | `128` | Sets the longest periodic loop checked. Must be positive and no more than one third of the window. |
| `--reasoning-loop-min-coverage N` | `LLAMA_ARG_REASONING_LOOP_MIN_COVERAGE` | `256` | Sets the repeated-token coverage required to trigger. Must be positive. |
| `--reasoning-loop-check-interval N` | `LLAMA_ARG_REASONING_LOOP_CHECK_INTERVAL` | `64` | Runs a check after each `N` accepted reasoning tokens. Must be positive. |
| `--reasoning-loop-interventions N` | `LLAMA_ARG_REASONING_LOOP_INTERVENTIONS` | `2` | Sets the maximum successful force-close interventions before a later trigger stops generation. Must be non-negative. |

## Realtime reasoning control

| Argument | Env var | Default | Behavior |
|---|---|---|---|
| Chat request JSON `"reasoning_control": true` | — | `false` | Arms a live `/v1/chat/completions` request for external reasoning control. The chat template must expose a reasoning end sequence. |
| `POST /v1/chat/completions/control` with `{"id":"chatcmpl-...","action":"reasoning_end"}` | — | Disabled per request | Forces the armed completion's reasoning sampler toward its final-answer phase. Unknown or completed ids return a non-success result; `reasoning_end` is the only accepted action. |

## Presets

| Argument | Env var | Default | Behavior |
|---|---|---|---|
| `--models-preset PATH` | `LLAMA_ARG_MODELS_PRESET` | Disabled | Loads an INI file containing model presets for router-server mode. Command-line values override values loaded from a preset. |
| Preset key `load-on-startup` | Preset-only | False when absent | A truthy value autoloads that model when router mode starts; the number of startup models may not exceed `--models-max`. |
| Preset key `stop-timeout` | Preset-only | `10` seconds | Force-kills a child model process after this many seconds of graceful shutdown. Invalid values fall back to 10. |

`GET /models` lists model identity, status, source, aliases, tags, and
capabilities. Matching upstream, each entry's `status` exposes the child argv
(`status.args`) and, for preset-backed models, the resolved INI preset
(`status.preset`) with sensitive options stripped; these may contain local
paths for custom-path preset models. It ignores former reload query parameters.
Refresh model sources
with `POST /models/reload`; when `--api-key` is configured this mutation
requires the same `Authorization: Bearer ...` or `X-Api-Key` authentication as
other non-public routes. `--hf-token` is a sensitive option: router children
receive it through `HF_TOKEN`, never through argv or serialized presets.

See [INI presets](preset.md) for syntax, inheritance, remote presets, and a Bee
configuration example.

## KLD measurement

| Argument | Env var | Default | Behavior |
|---|---|---|---|
| `--save-all-logits FNAME`, `--kl-divergence-base FNAME` | — | Unused | Without `--kl-divergence`, writes the base run's compressed log probabilities to `FNAME`. |
| `--kl-divergence` | — | Off | Compares the current run with the file supplied by `--kl-divergence-base` and returns a nonzero exit code on read or evaluation failure. |

Use the same corpus, context, logical batch, and physical ubatch for both KLD legs.

## Control vector layer selection

`--layers` restricts `llama-cvector-generator` to a subset of the model's layers.
Reduction cost is per layer and identical for each, and a PCA null pass multiplies
it, so this is the main lever on extraction runtime. Layers left out are not
reduced and not written; the runtime loader reads an absent `direction.N` as a zero
vector, so a partial file applies cleanly and needs no placeholder tensors.

| Argument | Env var | Default | Behavior |
|---|---|---|---|
| `--layers SPEC` | — | Every captured layer | `SPEC` is a comma-separated list of inclusive layer-index ranges, for example `1-8`, `58-59`, or `1-8,58-59`. An open-ended `N-` means `N` through the last steerable layer. Layer 0 is rejected; the usable range is `[1, n_layer-1]`. |

Emitted vectors stay named `direction.N` with the true layer index, so a selected
subset still lands on the intended layers at inference. Because
`--control-vector-scaled` carries one scale per file and emitted vectors are
L2-normalized, bands that need different scales belong in different files: the same
numeric scale is a much larger perturbation at layer 2 than at layer 58. The
`controlvector.layer_scale` array records the per-emitted-layer eigenvalue (PCA) or
pre-normalization norm (mean) for choosing those scales. It is informational only —
no control-vector metadata is read at load time, so scaling is always manual.

See [cvector-generator](../tools/cvector-generator/README.md#layer-selection) for
how to pick bands and why the bands that carry signal are not the ones you would
guess.

## CUDA FlashAttention build policy

| Argument | Env var | Default | Behavior |
|---|---|---|---|
| `-DGGML_CUDA_FA_ALL_QUANTS=ON` | — | Off | Expands the CUDA vector matrix from 50 to all 169 standard cache pairs and, when `GGML_CUDA_KVARN=ON`, KVarN fast-decode instances from 15 balanced pairs to all 36 ordered bit pairs. Valid KVarN pairs outside the fast matrix use descriptor-native MMA. |
| `-DGGML_CUDA_FA_NO_BF16=ON` | — | Off | Skips every BF16 CUDA vector pair (BF16 hardware requires sm_80+): 49 pairs instead of 50 by default, 144 instead of 169 with `GGML_CUDA_FA_ALL_QUANTS=ON`. BF16 K/V then reports as uncompiled and KV tails automatically downgrade to F16. |
| `-DGGML_CUDA_KVARN=ON/OFF` | — | On | Compiles or omits the shared CUDA/HIP KVarN kernels and CUDA native-attention template instances. When enabled, `GGML_CUDA_FA_ALL_QUANTS` selects 15 default or all 36 CUDA fast-decode pairs. CUDA devices without the specialized Turing MMA contract use the portable direct-record route when their warp, thread-block, shared-memory, head-dimension, and tail-type capabilities pass. |
| `-DGGML_CUDA_SM70_D256=ON/OFF` | — | On | Compiles the Volta (sm_70) D256 split-D prefill FlashAttention kernel. With the option off, `fattn-sm70-d256.cu` is still built but stubs the route out, so the stock prefill kernel is used and no Volta-specific device code is emitted. |

Release packages are built with CUDA 12.4 and 13.3. CUDA 12.4 can emit the
Maxwell, Pascal, and Volta PTX targets used by the portable KVarN route; CUDA
13.3 covers Turing and newer architectures. The release workflow no longer has
an exhaustive per-architecture CUDA compile gate. For a local or CI build,
select the intended target explicitly with `CMAKE_CUDA_ARCHITECTURES` when the
build host cannot detect it. Pre-Turing support remains runtime-unqualified
until matching real devices pass the KVarN parity, memory, and model-smoke
tests.

## Volta (sm_70) CUDA decode tuning

On Volta, GQA decode keeps more HBM2 load streams in flight with two optional
behaviors, both off by default where the default is performance-neutral:

- `GGML_CUDA_FATTN_VEC_GQA_HEADS` — `1` (auto, default) lets the FlashAttention
  vector kernel process two Q heads that share one K/V pair per block, halving
  K reads and reusing every dequantized V row. The auto mode enables this only
  for contexts above 128K tokens, where the K/V re-read amortization outweighs
  the two-column block overhead; `0` forces it off and any value `>= 2` forces
  it on.
- `GGML_CUDA_FATTN_VEC_NTHREADS` — `128` or `256`. The default is 256 (8 warps)
  so the streaming quantized K/V loads have enough warps in flight on the
  4-scheduler SMs; `128` restores the legacy 4-warp behavior. D=512 f16/bf16 V
  instances keep 4 warps regardless to fit the shared staging buffer.
- `GGML_CUDA_FATTN_VEC_PREFETCH` — `1` (default) prefetches the next iteration's
  K/V rows into L2 from inside the vector kernel (Volta has no `cp.async`);
  `0` disables the `prefetch.global.L2` hints.
- `GGML_CUDA_MMVQ_GENERIC` — `1` reverts Volta's `mul_mat_vec_q` decode to the
  generic (Pascal-style) parameter table. The default Volta table uses 8-warp
  blocks via the `halve_iters` mechanism for the trivial vec-dot types
  (`q4_0`/`q4_1`/`q5_0`/`q5_1`/`q6_0`/`q6_1`/`q8_0`/`iq4_nl`) so more decode
  streams stay in flight; complex K/IQ vec-dots stay at 4 warps to limit
  register pressure.

## Volta (sm_70) D256 split-D prefill

Volta has a dedicated D256 prefill route for ordinary F16 K/V caches, separate
from KVarN. It pairs two warps on the same Q rows and splits the output
dimension so each warp accumulates half of it, which removes most of the
register spill in the stock `<256,256,32,2>` configuration. See
`docs/beellama-features.md` for the selection conditions and the design
rationale.

| Env var | Default | Behavior |
|---|---|---|
| `LLAMA_SM70_D256` | unset | Opt-in: only `1` (or any value other than `0`) enables it, and unset or `0` keeps the stock kernel. It stays opt-in because it is at best at parity with the stock route on a V100 today; it is no longer unvalidated there (the `FLASH_ATTN_EXT` suite passes on a Tesla V100-PCIE-32GB). |
| `LLAMA_SM70_D256_DEBUG` | unset | `1` prints every route decision (`ACCEPT`/`REJECT` with the reason and the shape) instead of only the first one. |

Build with `-DGGML_CUDA_SM70_D256=OFF` to omit the kernel entirely. The route
only engages for Volta, `head_dim` 256, prefill with `ne01 >= 256`, and
no ALiBi, logit softcap, or attention sinks. It accepts the same KV cache type
contract as the rest of the CUDA FlashAttention path: F16 is read directly and
every other accepted type (Q8_0 down to Q2_0S/Q2_1, BF16, IQ4_NL, F32) is
materialized into the f16 mirror. K and V may use different types. The additive
mask is authoritative, so any mask is correct: the KV tile bound comes from the
same on-GPU mask scan the stock tile and vector routes use, with a full-scan
fallback when that scan does not apply.
## In-place SWA current segment

Opt-in, experimental. By default the SWA cache is sized `n_swa + n_ubatch`
cells: the whole ubatch is written into the ring *before* attention runs, so it
has to be resident even though it is already in the graph as `k_cur`/`v_cur`.

With this mode the ring holds only the sliding window. The ubatch is attended
directly from the graph as a second K/V source, and only the trailing `n_swa`
rows are written back, after the attention. The cache therefore stops scaling
with `-ub`: on Gemma 4 31B with `q8_0` K/V, `-c 48000 -ub 4096`, the SWA group
drops from 2,125 MiB to 425 MiB (50 layers x 1,024 cells x 8,704 B).

| Env var | Default | Behavior |
|---|---|---|
| `LLAMA_SWA_INPLACE_CURRENT` | unset | `1` (or any value other than `0`) enables the mode. Unset or `0` keeps today's sizing and graph. |

The mode is refused, with a warning naming the reason, unless all of the
following hold: flash attention is on, `--swa-full` is off, the model uses
`LLAMA_SWA_TYPE_STANDARD` sliding windows, no precision tail is requested for
the SWA group, KVarN is disabled, the context is a single unified sequence
(`n_seq_max == 1`), and every SWA layer is on the CPU or CUDA backend.

Constraints of this cut:

- **No position shifts.** `pos % size` cell addressing cannot survive an
  in-place `seq_add`/`seq_div`, so both log once and are ignored rather than
  corrupting the ring. `llama_memory_seq_add` users (`--context-shift` style
  flows, the server's discard path) are therefore incompatible.
- **No speculative rollback across the ring.** Draft rejection relies on the
  reserved rows; a rollback that would need a row the ring already dropped must
  be refused by the caller.
- **Not bit-identical** to the flag-off path: the current rows are attended at
  graph precision (F32/F16) instead of the cache type. That is higher precision,
  but it is a different rounding.
- Backends other than CPU and CUDA do not advertise the route.

See `docs/beellama-features.md` for the memory model and the measurement that
motivates it.

## CUDA/HIP dequant matvec knobs

| Env var | Default | Behavior |
|---|---|---|
| `GGML_CUDA_DQ_MMV` | Arch default (on for RDNA3.5) | `0` forces the K-quant dequant-float matvec off, `1` forces it on. Unset or anything else warns (when set) and keeps the arch default. |
| `GGML_CUDA_DQ_Q6K` | Arch default (on for RDNA3.5) | Same `0`/`1`/arch-default semantics for the Q6_K dequant-float matvec arm. |
| `GGML_CUDA_DQ_ROWS` | `1` | Rows per block for the dequant matvec kernels. Only `1`/`2`/`4`/`8` are instantiated; anything else warns and uses `1`. |

## Activation taps

The per-token activation dump is one facility with one selection, shared by
`llama-embedding-dump` and the new `llama-dump` tool. Full documentation:
`docs/dump-taps.md`.

| option | tool | meaning |
| --- | --- | --- |
| `--taps SPEC` / `--dump-taps SPEC` | both | comma-separated `name[:layers][=dtype]`. names: `layer_inp`, `attn_norm`, `q`, `k`, `v`, `attn_out`, `ffn_inp`, `ffn_norm`, `ffn_norm_exps`, `ffn_out`, `l_out`. layers: `all` (default), `none`, `N`, `N-M`, `N+N+…`; `layer_inp` also accepts `n_layer` |
| `--taps-dtype SPEC` / `--dump-taps-dtype SPEC` | both | per-tap dtype, `tap=f32|f16|i8` (default `f32`) |
| `--dump-ffn-norm` | both | alias of `--taps ffn_norm:all`: one `ffn_norm_<il>` array of `(n_tokens, n_embd)` per layer, plus `ffn_norm_layers` and `ffn_norm_meta` |
| `--dump-ffn-norm-dtype {f32,f16,i8}` | both | alias of `--taps-dtype ffn_norm=…` (default `f32`) |
| `--allow-missing` | both | skip a tap the architecture does not produce instead of failing. The skip is left out of the archive, never padded |
| `--max-ctx-bytes N` | both | cap on the context-side tap memory; `0` (default) is unlimited. Checked in `graph_reserve()` before the scheduler allocates and in `output_reserve()` |
| `--max-doc-bytes N` | both | per-document output budget (default 8 GiB) |
| `--format {safetensors,npz,dir}` | `llama-dump` | container (default `safetensors`) |
| `--out PATH` | `llama-dump` | output file for a single document |
| `--prompt TEXT` / `--file PATH` / `--jsonl PATH` | `llama-dump` | input: one prompt, one text file, or `{"text": "..."}` per line |

The tap arrays are `<tap>_<il>` (`(n_tokens, row_width)`), `<tap>_layers`
(ascending) and `<tap>_meta` (`[version, row_width, n_ubatches, flags]`, flags
bit 0 = the document spanned more than one ubatch). K/V keep the short
`k_<il>`/`v_<il>` names.

`i8` is per-token symmetric int8: `s = max|x|/127`, `q = round(x/s)` in
`[-127, 127]`, one f32 scale per token in `<tap>_<il>_scales`, so a value array
dequantizes as `q.astype(f32) * scale[row]`. Rounding is half-to-even (as
`np.round`), and an all-zero row is stored with `scale = 0`. Measured relative L2
against the f32 dump is 0.94-1.54 % per layer, at 1 byte per value plus 4 bytes
per token. `--dump-kv-layers` keeps its `k_l<il>`/`v_l<il>`,
`kv_layers` and `kv_basis` arrays and now feeds the same registry.

With no tap selected nothing changes on the default path: no graph output, no
host segment, bit-identical logits.

## Migration from earlier versions

| Earlier spelling or surface | v0.4.0 behavior | Replacement |
|---|---|---|
| Target cache `turbo2`, `turbo3`, `turbo4`, or `_tcq` variants | Warns and redirects by width to `kvarn2`, `kvarn3`, or `kvarn4`. | Use the `kvarnN` name directly. |
| Draft cache `turbo2`, `turbo3`, `turbo4`, or `_tcq` variants | Warns and redirects by width to `kvarn2`, `kvarn3`, or `kvarn4`; runtime accepts them only on supported owned-MTP or DFlash1/DFlash2 routes. | Use the `kvarnN` name for a supported route, or an ordinary q-cache name for other draft modes. |
| TurboQuant/TCQ GGUF cache formats and TQ3/TQ4 weight formats | Unsupported; legacy TQ file-type ids fail with a re-quantization error. | Re-quantize from source into a retained format. |
| `--spec-type dflash` | Rejected as an unknown speculative type. | `--spec-type draft-dflash` |
| `copyspec`, `suffix`, or `recycle` speculative types | Rejected with a migration error. | Use `draft-dflash` or an upstream n-gram mode. |
| `--draft`, `--draft-n`, `--draft-max` | Rejected as removed. | `--spec-draft-n-max` or `--spec-ngram-mod-n-max` |
| `--draft-min`, `--draft-n-min` | Rejected as removed. | `--spec-draft-n-min` or `--spec-ngram-mod-n-min` |
| `--spec-dflash-default`, `--dflash-max-slots`, `--tree-budget`, `--draft-topk`, `--draft-model`, `--spec-replace`, `--spec-draft-replace` | Removed with the fork DFlash verifier and tree paths. | Use upstream `--spec-*` controls where an equivalent exists. |
| `--spec-dflash-cross-ctx`, `--spec-branch-budget`, `--spec-draft-temp`, `GGML_DFLASH_*` | Removed with the fork ring, capture, and verifier implementation. | No direct replacement. |
| `GGML_CUDA_FA_HALF_QUANTS` | Removed. | Use the default matrix or `GGML_CUDA_FA_ALL_QUANTS=ON`. |
| `GGML_CUDA_KVARN_FA`, `GGML_CUDA_KVARN_FAST_DECODE_ALL_PAIRS` | Removed. | Use the default-on `GGML_CUDA_KVARN`; `GGML_CUDA_FA_ALL_QUANTS` selects 15 or 36 fast-decode pairs. |
