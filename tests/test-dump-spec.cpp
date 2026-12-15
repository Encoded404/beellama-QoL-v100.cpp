// Unit tests for the activation-tap selection bitmap (src/llama-dump.h).
// No model, no context, no backend: this only pins the bookkeeping that every
// capture path depends on.

#include "../src/llama-dump.h"
#include "../src/llama-ext.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static int g_failures = 0;

static void check(bool cond, const std::string & what) {
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++g_failures;
    }
}

static void check_eq(size_t got, size_t want, const std::string & what) {
    if (got != want) {
        fprintf(stderr, "FAIL: %s (got %zu, want %zu)\n", what.c_str(), got, want);
        ++g_failures;
    }
}

// ---------------------------------------------------------------------------
// bitmap geometry and bounds
// ---------------------------------------------------------------------------

static void test_geometry() {
    // the bitmap has to cover the largest model the backend supports plus the
    // n_layer() slot that llama_set_embeddings_layer_inp() has always exposed
    check_eq(llama_dump_spec::N_LAYERS, LLAMA_MAX_LAYERS + 1, "N_LAYERS covers [0, LLAMA_MAX_LAYERS]");
    check_eq(llama_dump_spec::N_TAPS,   (size_t) LLAMA_DUMP_TAP_COUNT, "N_TAPS is the enum bound");
    check_eq(llama_dump_spec::N_WORDS,  (llama_dump_spec::N_TAPS*llama_dump_spec::N_LAYERS + 63)/64, "N_WORDS rounds up");

    // and it has to stay small enough to be copied into every llama_cparams
    check(sizeof(llama_dump_spec) < 1024, "spec stays under 1 KiB");
}

static void test_default_state() {
    llama_dump_spec spec;

    check(!spec.any(), "a fresh spec selects nothing");
    check(!spec.full_rows, "a fresh spec does not ask for full rows");
    check_eq(spec.max_ctx_bytes, 0, "a fresh spec has no budget");
    check_eq(spec.n_set, 0, "a fresh spec has no set bits");

    for (int tap = 0; tap < (int) LLAMA_DUMP_TAP_COUNT; ++tap) {
        check(!spec.get((enum llama_dump_tap) tap, 0), "fresh spec has no tap set");
    }
}

// ---------------------------------------------------------------------------
// set/get, generation, full_rows
// ---------------------------------------------------------------------------

static void test_set_get() {
    llama_dump_spec spec;

    const uint64_t gen0 = spec.generation;

    check(spec.set(LLAMA_DUMP_TAP_FFN_NORM, 7, true), "setting a fresh bit reports a change");
    check(spec.get(LLAMA_DUMP_TAP_FFN_NORM, 7), "the bit reads back");
    check(!spec.get(LLAMA_DUMP_TAP_FFN_NORM, 8), "a neighbouring layer is untouched");
    check(!spec.get(LLAMA_DUMP_TAP_FFN_INP, 7), "a neighbouring tap is untouched");
    check(spec.any(), "any() after one bit");
    check(spec.full_rows, "a feed-forward tap asks for full rows");
    check(spec.generation > gen0, "setting a bit bumps the generation");

    const uint64_t gen1 = spec.generation;

    check(!spec.set(LLAMA_DUMP_TAP_FFN_NORM, 7, true), "setting an already-set bit reports no change");
    check_eq(spec.generation, gen1, "a no-op set does not bump the generation");
    check_eq(spec.n_set, 1, "a no-op set does not change the population count");

    check(spec.set(LLAMA_DUMP_TAP_FFN_NORM, 7, false), "clearing a set bit reports a change");
    check(!spec.any(), "any() after clearing the only bit");
    check(!spec.full_rows, "full_rows follows the selection down");
    check_eq(spec.n_set, 0, "population count follows the bits down");
}

static void test_full_rows_scope() {
    // Only the taps captured inside or after the feed-forward block are affected
    // by a builder truncating its rows, so only they may change the graph. A K/V
    // or attention selection must not pay an extra layer of prefill.
    const enum llama_dump_tap pre_ffn[] = {
        LLAMA_DUMP_TAP_LAYER_INP, LLAMA_DUMP_TAP_ATTN_NORM, LLAMA_DUMP_TAP_Q,
        LLAMA_DUMP_TAP_K, LLAMA_DUMP_TAP_V, LLAMA_DUMP_TAP_ATTN_OUT,
    };
    const enum llama_dump_tap post_ffn[] = {
        LLAMA_DUMP_TAP_FFN_INP, LLAMA_DUMP_TAP_FFN_NORM, LLAMA_DUMP_TAP_FFN_NORM_EXPS,
        LLAMA_DUMP_TAP_FFN_OUT, LLAMA_DUMP_TAP_L_OUT,
    };

    for (enum llama_dump_tap tap : pre_ffn) {
        llama_dump_spec spec;
        spec.set(tap, 0, true);

        check(spec.any(), std::string("pre-FFN tap is selectable: ") + llama_dump_tap_name(tap));
        check(!spec.full_rows, std::string("pre-FFN tap does not ask for full rows: ") + llama_dump_tap_name(tap));
    }

    for (enum llama_dump_tap tap : post_ffn) {
        llama_dump_spec spec;
        spec.set(tap, 0, true);

        check(spec.full_rows, std::string("post-FFN tap asks for full rows: ") + llama_dump_tap_name(tap));
    }

    // ... and mixed selections follow the post-FFN member
    llama_dump_spec mixed;
    mixed.set(LLAMA_DUMP_TAP_K, 0, true);
    mixed.set(LLAMA_DUMP_TAP_V, 0, true);
    check(!mixed.full_rows, "a K/V-only selection does not ask for full rows");

    mixed.set(LLAMA_DUMP_TAP_FFN_NORM, 0, true);
    check(mixed.full_rows, "adding ffn_norm does ask for full rows");

    mixed.set(LLAMA_DUMP_TAP_FFN_NORM, 0, false);
    check(!mixed.full_rows, "removing the last post-FFN tap clears the request");
}

static void test_bounds() {
    llama_dump_spec spec;

    // layers: the valid range is [0, LLAMA_MAX_LAYERS]
    check(!spec.set(LLAMA_DUMP_TAP_LAYER_INP, -1, true), "layer -1 is rejected");
    check(!spec.set(LLAMA_DUMP_TAP_LAYER_INP, (int32_t) LLAMA_MAX_LAYERS + 1, true), "layer above the bound is rejected");
    check(spec.set(LLAMA_DUMP_TAP_LAYER_INP, (int32_t) LLAMA_MAX_LAYERS, true), "the last layer slot is accepted");
    check(spec.get(LLAMA_DUMP_TAP_LAYER_INP, (int32_t) LLAMA_MAX_LAYERS), "the last layer slot reads back");

    // taps
    check(!spec.set(LLAMA_DUMP_TAP_NONE, 0, true), "LLAMA_DUMP_TAP_NONE is rejected");
    check(!spec.set(LLAMA_DUMP_TAP_COUNT, 0, true), "LLAMA_DUMP_TAP_COUNT is rejected");
    check(!spec.get(LLAMA_DUMP_TAP_NONE, 0), "LLAMA_DUMP_TAP_NONE never reads back");
    check(!spec.get(LLAMA_DUMP_TAP_COUNT, 0), "LLAMA_DUMP_TAP_COUNT never reads back");

    // out-of-range reads never touch memory
    check(!spec.get((enum llama_dump_tap) 1000, 0), "an unknown tap id reads as off");
    check(!spec.get(LLAMA_DUMP_TAP_FFN_NORM, 1000000), "an absurd layer reads as off");
}

static void test_no_collision() {
    // every (tap, layer) pair maps to its own bit: setting all of them and then
    // clearing one at a time must reach zero exactly once
    llama_dump_spec spec;

    const int32_t n_layer = 96;

    size_t expected = 0;
    for (int tap = 0; tap < (int) LLAMA_DUMP_TAP_COUNT; ++tap) {
        for (int32_t il = 0; il < n_layer; ++il) {
            check(spec.set((enum llama_dump_tap) tap, il, true), "setting a distinct pair reports a change");
            ++expected;
        }
    }

    check_eq(spec.n_set, expected, "population count matches the number of distinct pairs");

    // spot-check that the bits did not alias: clearing one pair leaves its
    // neighbours set
    spec.set(LLAMA_DUMP_TAP_Q, 3, false);
    check(!spec.get(LLAMA_DUMP_TAP_Q, 3), "cleared pair is off");
    check(spec.get(LLAMA_DUMP_TAP_Q, 2), "pair before is still on");
    check(spec.get(LLAMA_DUMP_TAP_Q, 4), "pair after is still on");
    check(spec.get(LLAMA_DUMP_TAP_K, 3), "same layer of another tap is still on");

    // no word boundary aliasing: bit 63 and bit 64 of the flat index
    llama_dump_spec a;
    a.set((enum llama_dump_tap) 0, 63, true);
    check(!a.get((enum llama_dump_tap) 0, 64), "bit 63 and 64 of the flat index do not alias");
    a.set((enum llama_dump_tap) 0, 64, true);
    a.set((enum llama_dump_tap) 0, 63, false);
    check(!a.get((enum llama_dump_tap) 0, 63), "clearing bit 63 leaves bit 64 alone");
    check( a.get((enum llama_dump_tap) 0, 64), "bit 64 survives clearing bit 63");
}

static void test_clear() {
    llama_dump_spec spec;

    spec.set(LLAMA_DUMP_TAP_FFN_NORM, 0, true);
    spec.set(LLAMA_DUMP_TAP_L_OUT, 3, true);

    const uint64_t gen = spec.generation;

    spec.clear();

    check(!spec.any(), "clear() empties the selection");
    check_eq(spec.n_set, 0, "clear() resets the population count");
    check(spec.generation > gen, "clear() bumps the generation");

    // clearing an already-empty selection still invalidates a stale graph
    const uint64_t gen2 = spec.generation;
    spec.clear();
    check(spec.generation > gen2, "clearing an empty selection still bumps the generation");
}

static void test_equality() {
    llama_dump_spec a;
    llama_dump_spec b;

    check(a == b, "two fresh specs are equal");

    a.set(LLAMA_DUMP_TAP_FFN_NORM, 1, true);
    check(a != b, "a selection difference is visible");

    b.set(LLAMA_DUMP_TAP_FFN_NORM, 1, true);
    check(a == b, "the same selection compares equal");

    // generation is deliberately not part of equality: it is a change counter,
    // not state, and can_reuse() compares it separately
    a.set(LLAMA_DUMP_TAP_L_OUT, 2, true);
    a.set(LLAMA_DUMP_TAP_L_OUT, 2, false);
    check(a == b, "the two specs hold the same selection");
    check(a.generation > b.generation, "an extra round-trip bumped only the generation");

    // the budget is not part of equality either, it does not change the graph
    a.max_ctx_bytes = 1u << 20;
    check(a == b, "the budget does not affect spec equality");
}

// ---------------------------------------------------------------------------
// name table
// ---------------------------------------------------------------------------

static void test_names() {
    const char * expected[] = {
        "layer_inp",
        "attn_norm",
        "q",
        "k",
        "v",
        "attn_out",
        "ffn_inp",
        "ffn_norm",
        "ffn_norm_exps",
        "ffn_out",
        "l_out",
    };

    static_assert(sizeof(expected)/sizeof(expected[0]) == (size_t) LLAMA_DUMP_TAP_COUNT,
            "the expectation table must cover every tap");

    for (int tap = 0; tap < (int) LLAMA_DUMP_TAP_COUNT; ++tap) {
        const char * name = llama_dump_tap_name((enum llama_dump_tap) tap);

        check(name != nullptr, "every tap has a name");
        if (name == nullptr) {
            continue;
        }

        check(strcmp(name, expected[tap]) == 0, std::string("tap name matches the table: ") + expected[tap]);

        // round-trip
        enum llama_dump_tap back = LLAMA_DUMP_TAP_NONE;
        check(llama_dump_tap_from_name(name, back), std::string("name parses back: ") + name);
        check(back == (enum llama_dump_tap) tap, std::string("round-trip is stable: ") + name);
    }

    check(llama_dump_tap_name(LLAMA_DUMP_TAP_NONE)  == nullptr, "NONE has no name");
    check(llama_dump_tap_name(LLAMA_DUMP_TAP_COUNT) == nullptr, "COUNT has no name");
    check(llama_dump_tap_name((enum llama_dump_tap) -7) == nullptr, "a negative id has no name");

    enum llama_dump_tap out = LLAMA_DUMP_TAP_L_OUT;
    check(!llama_dump_tap_from_name("nope", out), "an unknown name is rejected");
    check(out == LLAMA_DUMP_TAP_L_OUT, "a rejected parse leaves the output untouched");
    check(!llama_dump_tap_from_name(nullptr, out), "a null name is rejected");

    // the on-disk format stores names, so two taps must never share one
    for (int i = 0; i < (int) LLAMA_DUMP_TAP_COUNT; ++i) {
        for (int j = i + 1; j < (int) LLAMA_DUMP_TAP_COUNT; ++j) {
            check(strcmp(llama_dump_tap_name((enum llama_dump_tap) i),
                         llama_dump_tap_name((enum llama_dump_tap) j)) != 0,
                    "tap names are unique");
        }
    }
}

static void test_builder_named() {
    // the diagnostics use this to tell "this architecture has no such tap" from
    // "this architecture should have it and did not"
    check( llama_dump_tap_is_builder_named(LLAMA_DUMP_TAP_FFN_NORM),      "ffn_norm is builder-named");
    check( llama_dump_tap_is_builder_named(LLAMA_DUMP_TAP_FFN_NORM_EXPS), "ffn_norm_exps is builder-named");
    check(!llama_dump_tap_is_builder_named(LLAMA_DUMP_TAP_LAYER_INP),     "layer_inp is not builder-named");
    check(!llama_dump_tap_is_builder_named(LLAMA_DUMP_TAP_K),             "K is not builder-named");
    check(!llama_dump_tap_is_builder_named(LLAMA_DUMP_TAP_ATTN_OUT),      "attn_out is not builder-named");
}

// ---------------------------------------------------------------------------

int main() {
    test_geometry();
    test_default_state();
    test_set_get();
    test_full_rows_scope();
    test_bounds();
    test_no_collision();
    test_clear();
    test_equality();
    test_names();
    test_builder_named();

    if (g_failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }

    printf("test-dump-spec: all checks passed\n");
    return 0;
}
