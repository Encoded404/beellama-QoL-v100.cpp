#pragma once

// Internal representation of the activation-tap selection.
//
// Every capture path in the context (per-layer inputs, K/V rows, Q/attention
// output, and the builder-named taps such as ffn_norm) is expressed as a set of
// (tap, layer) pairs. The set is a plain bitmap so that it can live inside
// llama_cparams, be copied into llm_graph_params on every evaluation, and be
// compared with a single scalar when the graph-reuse question is asked.
//
// See plans/activation-dump-facility.md for the design.

#include "llama.h"
#include "llama-hparams.h"

#include <array>
#include <cstddef>
#include <cstdint>

// Layer indices run 0 .. n_layer() inclusive: the extra slot is the "output of
// the last layer" input tap that llama_set_embeddings_layer_inp() has always
// exposed. The bitmap is therefore sized for the largest model the backend
// supports plus that one slot.
#define LLAMA_DUMP_MAX_LAYERS (LLAMA_MAX_LAYERS + 1)

struct llama_dump_spec {
    static constexpr size_t N_TAPS   = (size_t) LLAMA_DUMP_TAP_COUNT;
    static constexpr size_t N_LAYERS = (size_t) LLAMA_DUMP_MAX_LAYERS;
    static constexpr size_t N_WORDS  = (N_TAPS * N_LAYERS + 63) / 64;

    std::array<uint64_t, N_WORDS> bits = {};

    // bumped whenever the selection changes. can_reuse() compares this and
    // nothing else, so a tap added to the enum can never reuse a stale graph.
    uint64_t generation = 1;

    // number of set bits, kept in sync so any() is O(1) on the hot paths
    uint32_t n_set = 0;

    // derived from any(); consumed by the model builders to decide whether the
    // last layer may keep all prompt rows instead of truncating before its FFN
    bool full_rows = false;

    // 0 = unlimited. When non-zero, the context rejects a selection whose
    // compute-buffer or host-buffer cost exceeds this many bytes.
    size_t max_ctx_bytes = 0;

    bool any() const { return n_set > 0; }

    // false when the tap or layer is out of range
    bool get(enum llama_dump_tap tap, int32_t il) const;

    // returns true when the bit changed; bumps generation and re-derives
    // full_rows when it does
    bool set(enum llama_dump_tap tap, int32_t il, bool on);

    void clear();

    // re-derive full_rows from the bits and bump generation
    void recompute();

    bool operator==(const llama_dump_spec & other) const;
    bool operator!=(const llama_dump_spec & other) const { return !(*this == other); }
};

// Stable lower-case name of a tap, e.g. "ffn_norm". Returns nullptr for
// LLAMA_DUMP_TAP_NONE and LLAMA_DUMP_TAP_COUNT. Never throws, never allocates.
LLAMA_API const char * llama_dump_tap_name(enum llama_dump_tap tap);

// Inverse of llama_dump_tap_name(). Returns false and leaves `out` untouched
// when the name is unknown.
bool llama_dump_tap_from_name(const char * name, enum llama_dump_tap & out);

// True for taps that only exist for some layers of some architectures, i.e. the
// ones a builder may legitimately never produce. Used by the diagnostics to
// choose between "not produced" and "bug".
bool llama_dump_tap_is_builder_named(enum llama_dump_tap tap);

// True for the taps that are captured *after* a builder truncates its rows, i.e.
// the ones inside or after the feed-forward block. Only these need full-row
// mode: the layer input, the attention norm and Q/K/V/attention output are all
// produced before the truncation point, so selecting one of those must not
// change the graph (and must not cost an extra layer of prefill).
bool llama_dump_tap_needs_full_rows(enum llama_dump_tap tap);
