// Behavioural test for the activation-tap facility at the API level: no tool, no
// archive, just llama_set_dump_taps() + llama_get_dump_tap_data().
//
// The point of this test is the full-row contract. The default builders truncate
// the last layer to the output rows *before* its feed-forward block, so a tap
// captured there is 1 row (or 0) instead of n_tokens. dump.full_rows moves that
// truncation to the LM head. If that regresses, this test fails on the last
// layer before any tool or file format is involved.
//
// It also pins the two invariants that make the facility safe to ship:
//  - with no tap selected, the output layout is empty and the logits are
//    bit-identical to a run with taps enabled (taps must not perturb numerics)
//  - an over-budget selection fails the reserve instead of the allocation

#include "llama.h"
#include "../src/llama-ext.h"

#include <cmath>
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

struct fixture {
    llama_model   * model = nullptr;
    llama_context * ctx   = nullptr;

    ~fixture() {
        if (ctx)   { llama_free(ctx); }
        if (model) { llama_model_free(model); }
    }
};

static bool setup(fixture & f, const char * path, uint32_t n_ctx, uint32_t n_batch, uint32_t n_ubatch) {
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;

    f.model = llama_model_load_from_file(path, mparams);

    if (f.model == nullptr) {
        fprintf(stderr, "FAIL: could not load %s\n", path);
        ++g_failures;
        return false;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx            = n_ctx;
    cparams.n_batch          = n_batch;
    cparams.n_ubatch         = n_ubatch;
    cparams.n_seq_max        = 1;
    cparams.n_threads        = 2;
    cparams.n_threads_batch  = 2;
    cparams.embeddings       = false;

    f.ctx = llama_init_from_model(f.model, cparams);

    if (f.ctx == nullptr) {
        fprintf(stderr, "FAIL: could not create the context\n");
        ++g_failures;
        return false;
    }

    return true;
}

static std::vector<llama_token> tokenize(const llama_model * model, const std::string & text) {
    std::vector<llama_token> toks(text.size() + 8);

    const int n = llama_tokenize(llama_model_get_vocab(model), text.c_str(), (int) text.size(),
            toks.data(), (int) toks.size(), true, true);

    if (n < 0) {
        return {};
    }

    toks.resize(n);

    return toks;
}

static void all_layers(fixture & f, int n_layer, enum llama_dump_tap tap,
        std::vector<enum llama_dump_tap> & taps, std::vector<int32_t> & layers) {
    (void) f;

    for (int il = 0; il < n_layer; ++il) {
        taps.push_back(tap);
        layers.push_back(il);
    }
}

// ---------------------------------------------------------------------------
// 1. no tap selected: the tap segment is empty and logits are unaffected
// ---------------------------------------------------------------------------

static void test_disabled_layout_is_empty(const char * path) {
    const int n_layer = 0; // filled below

    (void) n_layer;

    const std::string prompt = "Once upon a time there was a little";

    std::vector<enum llama_dump_tap> taps;
    std::vector<int32_t> layers;

    std::vector<float> logits_off;
    std::vector<float> logits_on;

    // two independent contexts, so both see the same prefix at the same
    // positions: taps must not move a single value
    {
        fixture f;
        if (!setup(f, path, 64, 32, 32)) {
            return;
        }

        for (int il = 0; il < llama_model_n_layer(f.model); ++il) {
            taps.push_back(LLAMA_DUMP_TAP_FFN_NORM);
            layers.push_back(il);
        }

        const auto toks = tokenize(f.model, prompt);
        check(!toks.empty(), "tokenized the probe prompt");

        check_eq(llama_get_dump_ctx_bytes(f.ctx), 0, "before any decode the tap segment is empty");

        if (llama_decode(f.ctx, llama_batch_get_one(const_cast<llama_token *>(toks.data()), (int32_t) toks.size())) != 0) {
            check(false, "decode succeeded with no tap");
            return;
        }

        const float * lp = llama_get_logits(f.ctx);
        check(lp != nullptr, "logits available with no tap");
        if (lp != nullptr) {
            logits_off.assign(lp, lp + llama_vocab_n_tokens(llama_model_get_vocab(f.model)));
        }

        check_eq(llama_get_dump_ctx_bytes(f.ctx), 0, "no tap -> the tap segment stays empty");
        check_eq(llama_get_dump_n_tokens(f.ctx), 0, "no tap -> no rows reported");
    }

    {
        fixture f;
        if (!setup(f, path, 64, 32, 32)) {
            return;
        }

        llama_set_dump_taps(f.ctx, taps.data(), layers.data(), taps.size());

        const auto toks = tokenize(f.model, prompt);
        check(!toks.empty(), "tokenized the probe prompt (taps on)");

        if (llama_decode(f.ctx, llama_batch_get_one(const_cast<llama_token *>(toks.data()), (int32_t) toks.size())) != 0) {
            check(false, "decode succeeded with taps on");
            return;
        }

        check(llama_get_dump_ctx_bytes(f.ctx) > 0, "a tap selection reserves host bytes");

        const float * lp = llama_get_logits(f.ctx);
        check(lp != nullptr, "logits available with taps on");
        if (lp != nullptr) {
            logits_on.assign(lp, lp + llama_vocab_n_tokens(llama_model_get_vocab(f.model)));
        }
    }

    check_eq(logits_off.size(), logits_on.size(), "both runs produced the same number of logits");

    if (!logits_off.empty() && logits_off.size() == logits_on.size()) {
        size_t n_diff = 0;
        double max_abs = 0.0;

        for (size_t i = 0; i < logits_off.size(); ++i) {
            if (logits_off[i] != logits_on[i]) {
                ++n_diff;
                max_abs = std::max(max_abs, (double) std::fabs(logits_off[i] - logits_on[i]));
            }
        }

        // taps only mark existing tensors as graph outputs; they must not change
        // a single arithmetic operation
        check_eq(n_diff, 0, "taps on vs off produce bit-identical logits");
        if (n_diff != 0) {
            fprintf(stderr, "       max |diff| = %.6g over %zu values\n", max_abs, n_diff);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. the full-row contract: every layer reports n_tokens rows
// ---------------------------------------------------------------------------

static void test_full_rows(const char * path) {
    fixture f;
    if (!setup(f, path, 128, 64, 32)) {
        return;
    }

    const int n_layer = llama_model_n_layer(f.model);

    std::vector<enum llama_dump_tap> taps;
    std::vector<int32_t> layers;

    all_layers(f, n_layer, LLAMA_DUMP_TAP_FFN_NORM,   taps, layers);
    all_layers(f, n_layer, LLAMA_DUMP_TAP_ATTN_NORM,  taps, layers);
    all_layers(f, n_layer, LLAMA_DUMP_TAP_FFN_INP,    taps, layers);

    llama_set_dump_taps(f.ctx, taps.data(), layers.data(), taps.size());

    const auto toks = tokenize(f.model, "Once upon a time there was a little girl named Lily.");
    check(!toks.empty(), "tokenized the full-row prompt");

    if (llama_decode(f.ctx, llama_batch_get_one(const_cast<llama_token *>(toks.data()), (int32_t) toks.size())) != 0) {
        check(false, "decode succeeded for the full-row probe");
        return;
    }

    check_eq(llama_get_dump_n_tokens(f.ctx), toks.size(), "n_tokens rows captured");
    check(llama_get_dump_n_ubatches(f.ctx) >= 1, "at least one ubatch was extracted");

    const uint32_t n_embd = (uint32_t) llama_model_n_embd(f.model);

    for (int il = 0; il < n_layer; ++il) {
        for (enum llama_dump_tap tap : { LLAMA_DUMP_TAP_FFN_NORM, LLAMA_DUMP_TAP_ATTN_NORM, LLAMA_DUMP_TAP_FFN_INP }) {
            uint32_t width = 0;
            const std::string tag = std::string(llama_dump_tap_name(tap)) + " layer " + std::to_string(il);

            check(llama_get_dump_tap_n_embd(f.ctx, tap, il, &width), tag + ": reports a row width");
            check_eq(width, n_embd, tag + ": row width is n_embd");

            const float * data = llama_get_dump_tap_data(f.ctx, tap, il);
            check(data != nullptr, tag + ": rows are available");

            if (data == nullptr) {
                continue;
            }

            // the values must be finite and not the zero-filled host buffer: a
            // tap that was never written would come back as an all-zero block
            double sumsq = 0.0;
            bool finite = true;

            for (size_t i = 0; i < (size_t) width*toks.size(); ++i) {
                if (!std::isfinite(data[i])) {
                    finite = false;
                    break;
                }
                sumsq += (double) data[i]*data[i];
            }

            check(finite, tag + ": rows are finite");
            check(sumsq > 0.0, tag + ": rows are not the untouched zero buffer");
        }
    }

    // the last layer is the one the default builders truncate
    const float * last = llama_get_dump_tap_data(f.ctx, LLAMA_DUMP_TAP_FFN_NORM, n_layer - 1);
    check(last != nullptr, "the last layer's ffn_norm is captured (this is the full-rows regression)");
}

// ---------------------------------------------------------------------------
// 3. layer range and setter validation
// ---------------------------------------------------------------------------

static void test_validation(const char * path) {
    fixture f;
    if (!setup(f, path, 64, 32, 32)) {
        return;
    }

    const int n_layer = llama_model_n_layer(f.model);

    // layer n_layer is the legal extra slot of layer_inp only
    {
        std::vector<enum llama_dump_tap> taps = { LLAMA_DUMP_TAP_FFN_NORM };
        std::vector<int32_t> layers = { n_layer };

        bool threw = false;
        try {
            llama_set_dump_taps(f.ctx, taps.data(), layers.data(), taps.size());
        } catch (const std::exception &) {
            threw = true;
        }
        check(threw, "layer n_layer is rejected for ffn_norm");
    }

    {
        std::vector<enum llama_dump_tap> taps = { LLAMA_DUMP_TAP_LAYER_INP };
        std::vector<int32_t> layers = { n_layer };

        bool threw = false;
        try {
            llama_set_dump_taps(f.ctx, taps.data(), layers.data(), taps.size());
        } catch (const std::exception &) {
            threw = true;
        }
        check(!threw, "layer n_layer is accepted for layer_inp");
    }

    {
        std::vector<enum llama_dump_tap> taps = { LLAMA_DUMP_TAP_FFN_NORM };
        std::vector<int32_t> layers = { -1 };

        bool threw = false;
        try {
            llama_set_dump_taps(f.ctx, taps.data(), layers.data(), taps.size());
        } catch (const std::exception &) {
            threw = true;
        }
        check(threw, "a negative layer is rejected");
    }

    // duplicates are de-duplicated, not an error
    {
        std::vector<enum llama_dump_tap> taps = { LLAMA_DUMP_TAP_FFN_NORM, LLAMA_DUMP_TAP_FFN_NORM };
        std::vector<int32_t> layers = { 0, 0 };

        bool threw = false;
        try {
            llama_set_dump_taps(f.ctx, taps.data(), layers.data(), taps.size());
        } catch (const std::exception &) {
            threw = true;
        }
        check(!threw, "duplicate (tap, layer) pairs are de-duplicated");
    }

    // clearing returns to the disabled layout
    llama_clear_dump_taps(f.ctx);
    check_eq(llama_get_dump_ctx_bytes(f.ctx), 0, "clear_dump_taps frees the tap segment");

    // an empty set is the same as clearing
    llama_set_dump_taps(f.ctx, nullptr, nullptr, 0);
    check_eq(llama_get_dump_ctx_bytes(f.ctx), 0, "an empty set is the disabled layout");
}

// ---------------------------------------------------------------------------
// 3b. a tap the builder does not fill must not abort the graph build
// ---------------------------------------------------------------------------

// Regression: the layer-input slot is filled by most builders for layers
// 0..n_layer-1 but not for the extra n_layer slot, and by ~110 builders not at
// all. set_outputs() used to GGML_ASSERT on the null tensor, so selecting
// layer_inp there crashed the process instead of reporting the tap as absent.
static void test_unfilled_tap_slot(const char * path) {
    fixture f;
    if (!setup(f, path, 64, 32, 32)) {
        return;
    }

    const int n_layer = llama_model_n_layer(f.model);

    // the n_layer slot: legal to select, and this architecture does not fill it
    {
        std::vector<enum llama_dump_tap> taps = { LLAMA_DUMP_TAP_LAYER_INP };
        std::vector<int32_t> layers = { n_layer };

        llama_set_dump_taps(f.ctx, taps.data(), layers.data(), taps.size());

        const auto toks = tokenize(f.model, "one two three four");
        check(!toks.empty(), "tokenized the unfilled-slot prompt");

        // this is the line that used to abort
        const int rc = llama_decode(f.ctx, llama_batch_get_one(const_cast<llama_token *>(toks.data()), (int32_t) toks.size()));

        check(rc == 0, "decoding with a selected-but-unfilled tap does not abort the graph build");
        check(rc != 0 || llama_get_dump_tap_data(f.ctx, LLAMA_DUMP_TAP_LAYER_INP, n_layer) == nullptr,
              "the unfilled tap reports no rows instead of a short or zero block");

        uint32_t width = 0;
        check(!llama_get_dump_tap_n_embd(f.ctx, LLAMA_DUMP_TAP_LAYER_INP, n_layer, &width),
              "the unfilled tap reports no row width");
    }

    // and a filled slot on the same architecture still works
    {
        llama_clear_dump_taps(f.ctx);

        std::vector<enum llama_dump_tap> taps = { LLAMA_DUMP_TAP_LAYER_INP };
        std::vector<int32_t> layers = { 0 };

        llama_set_dump_taps(f.ctx, taps.data(), layers.data(), taps.size());

        const auto toks = tokenize(f.model, "one two three four");
        llama_memory_clear(llama_get_memory(f.ctx), true);

        const int rc = llama_decode(f.ctx, llama_batch_get_one(const_cast<llama_token *>(toks.data()), (int32_t) toks.size()));

        check(rc == 0, "a filled layer-input slot still decodes");
        check(llama_get_dump_tap_data(f.ctx, LLAMA_DUMP_TAP_LAYER_INP, 0) != nullptr,
              "the filled layer-input slot reports rows");
    }
}

// ---------------------------------------------------------------------------
// 4. admission budget
// ---------------------------------------------------------------------------

static void test_budget(const char * path) {
    fixture f;
    if (!setup(f, path, 256, 128, 64)) {
        return;
    }

    const int n_layer = llama_model_n_layer(f.model);

    std::vector<enum llama_dump_tap> taps;
    std::vector<int32_t> layers;
    all_layers(f, n_layer, LLAMA_DUMP_TAP_FFN_NORM, taps, layers);

    llama_set_dump_taps(f.ctx, taps.data(), layers.data(), taps.size());

    // a budget far below the compute cost of the selection: the reserve must
    // refuse rather than let the scheduler fail with a generic message
    llama_set_dump_budget(f.ctx, 1024);

    ggml_cgraph * gf = llama_graph_reserve(f.ctx, 64, 1, 1);
    check(gf == nullptr, "an over-budget tap selection fails the reserve");

    // and a generous budget must reserve normally
    llama_set_dump_budget(f.ctx, (size_t) 4*1024*1024*1024);
    gf = llama_graph_reserve(f.ctx, 64, 1, 1);
    check(gf != nullptr, "a generous budget reserves normally");

    // 0 means unlimited
    llama_set_dump_budget(f.ctx, 0);
    gf = llama_graph_reserve(f.ctx, 64, 1, 1);
    check(gf != nullptr, "budget 0 means unlimited");
}

// ---------------------------------------------------------------------------
// 5. the same prompt split across calls yields the same per-call rows
// ---------------------------------------------------------------------------

static void test_chunking(const char * path) {
    fixture f;
    if (!setup(f, path, 256, 64, 16)) {
        return;
    }

    const int n_layer = llama_model_n_layer(f.model);

    std::vector<enum llama_dump_tap> taps;
    std::vector<int32_t> layers;
    all_layers(f, n_layer, LLAMA_DUMP_TAP_FFN_NORM, taps, layers);

    llama_set_dump_taps(f.ctx, taps.data(), layers.data(), taps.size());

    const auto toks = tokenize(f.model, "The little girl went to the park with her friend and they played all day long.");
    if (toks.empty()) {
        check(false, "tokenized the chunking prompt");
        return;
    }

    size_t n_total = 0;
    size_t n_calls = 0;

    for (size_t off = 0; off < toks.size(); off += 16) {
        const size_t n = std::min<size_t>(16, toks.size() - off);

        if (llama_decode(f.ctx, llama_batch_get_one(const_cast<llama_token *>(toks.data() + off), (int32_t) n)) != 0) {
            check(false, "chunked decode succeeded");
            return;
        }

        ++n_calls;

        check_eq(llama_get_dump_n_tokens(f.ctx), n, "per-call row count matches the chunk size");
        n_total += llama_get_dump_n_tokens(f.ctx);

        for (int il = 0; il < n_layer; ++il) {
            if (llama_get_dump_tap_data(f.ctx, LLAMA_DUMP_TAP_FFN_NORM, il) == nullptr) {
                check(false, "chunk " + std::to_string(n_calls) + " layer " + std::to_string(il) + ": rows missing");
            }
        }
    }

    check_eq(n_total, toks.size(), "concatenated chunks cover the whole prompt");
}

// ---------------------------------------------------------------------------

int main(int argc, char ** argv) {
    const char * path = nullptr;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) {
            path = argv[++i];
        }
    }

    if (path == nullptr) {
        fprintf(stderr, "usage: %s -m model.gguf\n", argv[0]);
        return 1;
    }

    llama_backend_init();

    test_disabled_layout_is_empty(path);
    test_full_rows(path);
    test_validation(path);
    test_unfilled_tap_slot(path);
    test_budget(path);
    test_chunking(path);

    llama_backend_free();

    if (g_failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }

    printf("test-dump-capture: all checks passed\n");
    return 0;
}
