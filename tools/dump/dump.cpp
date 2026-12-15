// llama-dump: record the activations of one prompt (or a text corpus) as an
// array per layer per tap.
//
// This is the ad-hoc counterpart to llama-embedding-dump: no chat corpus, no
// distillation targets, just "give me the ffn_norm of every layer for this
// text". The capture itself goes through the same context facility
// (llama_set_dump_taps / llama_get_dump_tap_data) and the same streaming writers
// as everything else.

#include "arg.h"
#include "common.h"
#include "dump-session.h"
#include "dump-spec.h"
#include "log.h"

#include "../src/llama-ext.h"

#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

static void print_usage(int /* argc */, char ** argv) {
    printf("usage: %s [options]\n\n", argv[0]);
    printf("options:\n");
    printf("  -m, --model PATH                 model to load\n");
    printf("  --prompt TEXT                    text to record (required unless --file or --jsonl)\n");
    printf("  --file PATH                      read the text to record from a file\n");
    printf("  --jsonl PATH                     one document per line; {\"text\": \"...\"} or a bare string\n");
    printf("  --out PATH                       output file (--prompt/--file; default: dump.<format>)\n");
    printf("  --output-dir DIR                 output directory (--jsonl; default: .)\n");
    printf("  --format FMT                     safetensors (default), npz or dir\n");
    printf("%s", dump_taps_cli_help());
    printf("  -c, --ctx-size N                 context size (default: the model's training context)\n");
    printf("  -b N                             logical batch size\n");
    printf("  -ub N                            physical batch size\n");
    printf("  -ngl N                           layers to offload to the GPU\n");
    printf("  -t N                             threads\n");
}

static std::string read_text_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return {};
    }

    std::ostringstream ss;
    ss << f.rdbuf();

    return ss.str();
}

// One line of --jsonl: either {"text": "..."} or a bare JSON string.
static bool parse_jsonl_text(const std::string & line, std::string & out) {
    const size_t t = line.find("\"text\"");
    if (t != std::string::npos) {
        const size_t colon = line.find(':', t);
        if (colon == std::string::npos) {
            return false;
        }

        size_t q = line.find('"', colon);
        if (q == std::string::npos) {
            return false;
        }

        std::string s;
        for (size_t i = q + 1; i < line.size(); ++i) {
            const char c = line[i];

            if (c == '\\' && i + 1 < line.size()) {
                const char e = line[++i];
                s.push_back(e == 'n' ? '\n' : e == 't' ? '\t' : e);
                continue;
            }
            if (c == '"') {
                out = s;
                return true;
            }

            s.push_back(c);
        }

        return false;
    }

    const size_t q = line.find('"');
    if (q == std::string::npos) {
        return false;
    }

    const size_t e = line.rfind('"');
    if (e <= q) {
        return false;
    }

    out = line.substr(q + 1, e - q - 1);
    return true;
}

struct capture_result {
    std::vector<dump_tap_slot> slots;
    std::vector<llama_token>   tokens;
    size_t n_ubatches = 0;
    size_t ctx_bytes  = 0;
};

// Decode `tokens` in n_batch chunks and fill the tap rows.
static bool capture(llama_context * ctx,
        const std::vector<dump_tap_entry> & entries,
        const std::vector<llama_token> & tokens,
        bool allow_missing,
        capture_result & out,
        std::string & err) {
    out.tokens = tokens;

    if (tokens.empty()) {
        err = "the input tokenizes to nothing";
        return false;
    }

    llama_memory_clear(llama_get_memory(ctx), true);

    const size_t n_batch = llama_n_batch(ctx);

    bool pending = true;

    for (size_t offset = 0; offset < tokens.size(); ) {
        const size_t n_chunk = std::min(n_batch, tokens.size() - offset);

        llama_batch batch = llama_batch_get_one(
                const_cast<llama_token *>(tokens.data() + offset), (int32_t) n_chunk);

        if (llama_decode(ctx, batch) != 0) {
            err = "decode failed at token " + std::to_string(offset);
            return false;
        }

        if (pending) {
            if (!dump_slots_init(ctx, entries, tokens.size(), allow_missing, out.slots, err)) {
                return false;
            }
            pending = false;
        }

        if (!out.slots.empty()) {
            if (llama_get_dump_n_tokens(ctx) != n_chunk) {
                err = "captured " + std::to_string(llama_get_dump_n_tokens(ctx)) + " of " +
                      std::to_string(n_chunk) + " rows at token " + std::to_string(offset);
                return false;
            }

            if (!dump_slots_drain(ctx, out.slots, offset, allow_missing, err)) {
                return false;
            }

            out.n_ubatches += llama_get_dump_n_ubatches(ctx);
        }

        offset += n_chunk;
    }

    out.ctx_bytes = llama_get_dump_ctx_bytes(ctx);

    return true;
}

static bool write_capture(const std::string & path,
        const std::string & format,
        capture_result & result,
        const llama_model * model,
        const common_params & params,
        std::string & err) {
    std::vector<dump_array> extra;
    std::vector<const void *> extra_data;

    // the model inputs and the per-tap layer/meta records travel with the rows
    std::vector<int32_t> input_ids(result.tokens.begin(), result.tokens.end());

    dump_array ids;
    ids.name      = "input_ids";
    ids.dtype     = "i32";
    ids.n_rows    = (int64_t) input_ids.size();
    ids.n_per_row = 1;
    ids.n_dims    = 1;

    extra.push_back(ids);
    extra_data.push_back(input_ids.data());

    // one <tap>_layers and one <tap>_meta per tap, in first-seen order
    std::vector<std::pair<enum llama_dump_tap, std::vector<int32_t>>> layers;
    std::vector<int32_t> tap_meta_storage; // kept alive for the pointers below
    std::vector<int32_t> tap_width;

    for (const auto & slot : result.slots) {
        if (!slot.produced) {
            continue;
        }

        auto it = std::find_if(layers.begin(), layers.end(),
                [&](const auto & x) { return x.first == slot.tap; });

        if (it == layers.end()) {
            layers.emplace_back(slot.tap, std::vector<int32_t>{});
            tap_width.push_back((int32_t) slot.width);
            it = layers.end() - 1;
        }

        it->second.push_back(slot.layer);
    }

    // the meta arrays live in one buffer so their addresses stay stable
    tap_meta_storage.resize(layers.size()*4);

    for (size_t i = 0; i < layers.size(); ++i) {
        const std::string base = llama_dump_tap_name(layers[i].first);

        dump_array la;
        la.name      = base + "_layers";
        la.dtype     = "i32";
        la.n_rows    = (int64_t) layers[i].second.size();
        la.n_per_row = 1;
        la.n_dims    = 1;

        extra.push_back(la);
        extra_data.push_back(layers[i].second.data());

        tap_meta_storage[i*4 + 0] = 1;                       // version
        tap_meta_storage[i*4 + 1] = tap_width[i];            // n_embd
        tap_meta_storage[i*4 + 2] = (int32_t) result.n_ubatches;
        tap_meta_storage[i*4 + 3] = result.n_ubatches > 1 ? 1 : 0;

        dump_array ma;
        ma.name      = base + "_meta";
        ma.dtype     = "i32";
        ma.n_rows    = 4;
        ma.n_per_row = 1;
        ma.n_dims    = 1;

        extra.push_back(ma);
        extra_data.push_back(&tap_meta_storage[i*4]);
    }

    char arch[128] = {0};
    llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));

    std::map<std::string, std::string> metadata = {
        { "version",   "1" },
        { "arch",      arch },
        { "n_embd",    std::to_string(llama_model_n_embd(model)) },
        { "n_layer",   std::to_string(llama_model_n_layer(model)) },
        { "n_tokens",  std::to_string(result.tokens.size()) },
        { "n_ubatch",  std::to_string(result.n_ubatches) },
        { "taps",      params.dump_taps.empty() ? (params.dump_ffn_norm ? "ffn_norm" : "") : params.dump_taps },
    };

    return dump_write_document(path, format, result.slots, extra, extra_data, metadata, err);
}

int main(int argc, char ** argv) {
    common_params params;

    params.embedding = false;
    params.n_ctx = params.n_ctx == 0 ? 0 : params.n_ctx;

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_DUMP, print_usage)) {
        return 1;
    }

    common_init();

    if (params.model.path.empty()) {
        LOG_ERR("%s: --model is required\n", __func__);
        return 1;
    }

    // at least one input mode, and exactly one output shape
    const bool has_prompt = !params.prompt.empty();
    const bool has_file   = !params.prompt_file.empty();
    const std::string jsonl = params.jsonl_path;

    if (!has_prompt && !has_file && jsonl.empty()) {
        LOG_ERR("%s: pass --prompt, --file or --jsonl\n", __func__);
        return 1;
    }

    if ((int) has_prompt + (int) has_file + (int) !jsonl.empty() > 1) {
        LOG_ERR("%s: --prompt, --file and --jsonl are mutually exclusive\n", __func__);
        return 1;
    }

    if (params.dump_taps.empty() && !params.dump_ffn_norm) {
        LOG_ERR("%s: no dump requested (--taps or --dump-ffn-norm)\n", __func__);
        return 1;
    }

    const std::string format = params.dump_taps_format.empty() ? "safetensors" : params.dump_taps_format;

    if (!dump_writer_create(format)) {
        LOG_ERR("%s: unknown --format '%s' (safetensors, npz, dir)\n", __func__, format.c_str());
        return 1;
    }

    common_init_result_ptr init = common_init_from_params(params);

    llama_model   * model = init->model();
    llama_context * ctx   = init->context();

    if (model == nullptr || ctx == nullptr) {
        LOG_ERR("%s: could not load '%s'\n", __func__, params.model.path.c_str());
        return 1;
    }

    std::vector<dump_tap_entry> entries;

    {
        std::string taps_spec   = params.dump_taps;
        std::string dtypes_spec = params.dump_taps_dtype;

        if (params.dump_ffn_norm) {
            taps_spec = taps_spec.empty() ? "ffn_norm:all" : taps_spec + ",ffn_norm:all";
        }
        if (!params.dump_ffn_norm_dtype.empty()) {
            const std::string e = "ffn_norm=" + params.dump_ffn_norm_dtype;
            dtypes_spec = dtypes_spec.empty() ? e : dtypes_spec + "," + e;
        }

        std::string err;
        if (!dump_resolve_taps(model, taps_spec, dtypes_spec, entries, err)) {
            LOG_ERR("%s: %s\n", __func__, err.c_str());
            return 1;
        }
    }

    {
        std::string err;

        if (!dump_apply_taps(ctx, entries, err)) {
            LOG_ERR("%s: %s\n", __func__, err.c_str());
            return 1;
        }

        // 0 keeps the context default (unlimited)
        if (params.dump_max_ctx_bytes != 0) {
            llama_set_dump_budget(ctx, params.dump_max_ctx_bytes);
        }
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);

    // the documents to record
    std::vector<std::pair<std::string, std::string>> docs; // {label, text}

    if (has_prompt) {
        docs.emplace_back("prompt", params.prompt);
    } else if (has_file) {
        const std::string text = read_text_file(params.prompt_file);
        if (text.empty()) {
            LOG_ERR("%s: could not read '%s'\n", __func__, params.prompt_file.c_str());
            return 1;
        }
        docs.emplace_back(params.prompt_file, text);
    } else {
        std::ifstream f(jsonl);
        if (!f) {
            LOG_ERR("%s: could not read '%s'\n", __func__, jsonl.c_str());
            return 1;
        }

        std::string line;
        size_t n = 0;
        while (std::getline(f, line)) {
            if (line.find_first_not_of(" \t\r\n") == std::string::npos) {
                continue;
            }

            std::string text;
            if (!parse_jsonl_text(line, text)) {
                LOG_WRN("%s: line %zu has no text field; skipping\n", __func__, n + 1);
                continue;
            }

            docs.emplace_back(std::to_string(n), text);
            ++n;
        }
    }

    if (docs.empty()) {
        LOG_ERR("%s: nothing to record\n", __func__);
        return 1;
    }

    int rc = 0;

    for (size_t i = 0; i < docs.size(); ++i) {
        const auto & [label, text] = docs[i];

        std::vector<llama_token> tokens = common_tokenize(vocab, text, /*add_special=*/true, /*parse_special=*/true);

        if (tokens.empty()) {
            LOG_ERR("%s: '%s' tokenizes to nothing\n", __func__, label.c_str());
            rc = 1;
            break;
        }

        if (params.n_ctx > 0 && (int32_t) tokens.size() > params.n_ctx) {
            LOG_ERR("%s: '%s' has %zu tokens, which exceeds -c %d\n",
                    __func__, label.c_str(), tokens.size(), params.n_ctx);
            rc = 1;
            break;
        }

        capture_result result;
        std::string err;

        if (!capture(ctx, entries, tokens, params.dump_allow_missing, result, err)) {
            LOG_ERR("%s: '%s': %s\n", __func__, label.c_str(), err.c_str());
            rc = 1;
            break;
        }

        // --max-doc-bytes is a per-document *output* budget, so estimate the
        // archive from the row widths and the token count. The context host
        // buffer is a different quantity: it scales with -b, not with the
        // document, and is covered by --max-ctx-bytes.
        if (params.dump_max_doc_bytes != 0) {
            std::vector<dump_array> arrays;
            dump_slots_to_arrays(result.slots, arrays);

            const size_t projected = dump_estimate_bytes(params.dump_taps_format.empty() ? "safetensors" : params.dump_taps_format, arrays);

            if (projected > params.dump_max_doc_bytes) {
                LOG_ERR("%s: '%s': the output would be ~%zu bytes, over --max-doc-bytes %zu\n",
                        __func__, label.c_str(), projected, params.dump_max_doc_bytes);
                rc = 1;
                break;
            }
        }

        std::string path;

        if (!params.dump_out_path.empty() && docs.size() == 1) {
            path = params.dump_out_path;
        } else if (!jsonl.empty() || docs.size() > 1) {
            char name[64];
            if (docs.size() > 1) {
                snprintf(name, sizeof(name), "%06zu", i);
            } else {
                snprintf(name, sizeof(name), "%s", label.c_str());
            }
            path = params.dump_outdir + "/" + name + "." + format;
        } else {
            path = "dump." + format;
        }

        if (!write_capture(path, format, result, model, params, err)) {
            LOG_ERR("%s: '%s': %s\n", __func__, label.c_str(), err.c_str());
            rc = 1;
            break;
        }

        LOG_INF("%s: wrote %s (%zu tokens, %zu taps, %zu ubatches)\n",
                __func__, path.c_str(), result.tokens.size(), result.slots.size(), result.n_ubatches);
    }

    return rc;
}
