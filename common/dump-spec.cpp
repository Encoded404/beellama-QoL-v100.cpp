#include "dump-spec.h"

#include "../src/llama-dump.h" // llama_dump_tap_from_name / llama_dump_tap_name

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace {

std::string trim(const std::string & s) {
    size_t b = 0;
    size_t e = s.size();

    while (b < e && (s[b] == ' ' || s[b] == '\t')) {
        ++b;
    }
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t')) {
        --e;
    }

    return s.substr(b, e - b);
}

std::vector<std::string> split(const std::string & s, char sep) {
    std::vector<std::string> out;
    size_t pos = 0;

    for (;;) {
        const size_t next = s.find(sep, pos);
        out.push_back(trim(s.substr(pos, next == std::string::npos ? std::string::npos : next - pos)));
        if (next == std::string::npos) {
            break;
        }
        pos = next + 1;
    }

    return out;
}

bool parse_int(const std::string & s, int32_t & out) {
    if (s.empty()) {
        return false;
    }

    char * end = nullptr;
    errno = 0;
    const long v = strtol(s.c_str(), &end, 10);

    if (errno != 0 || end == nullptr || *end != '\0' || v < 0 || v > 1'000'000) {
        return false;
    }

    out = (int32_t) v;
    return true;
}

bool parse_dtype(const std::string & s, std::string & out) {
    // i8 is per-token symmetric int8 with a separate f32 scale array; see
    // dump_f32_to_i8_row()
    if (s == "f32" || s == "f16" || s == "i8") {
        out = s;
        return true;
    }
    return false;
}

} // namespace

bool dump_tap_name_is_valid(const std::string & name) {
    enum llama_dump_tap tap = LLAMA_DUMP_TAP_NONE;
    return llama_dump_tap_from_name(name.c_str(), tap);
}

bool dump_parse_taps(const std::string & spec, int32_t n_layer,
        std::vector<dump_tap_entry> & out, std::string & err) {
    out.clear();

    const std::string whole = trim(spec);

    if (whole.empty()) {
        err = "empty --taps value";
        return false;
    }

    for (const std::string & raw_entry : split(whole, ',')) {
        if (raw_entry.empty()) {
            err = "--taps: empty entry (stray comma?)";
            return false;
        }

        // name[:layers][=dtype]
        std::string entry = raw_entry;

        std::string dtype = "f32";
        const size_t eq = entry.find('=');
        if (eq != std::string::npos) {
            if (!parse_dtype(trim(entry.substr(eq + 1)), dtype)) {
                err = "--taps: '" + raw_entry + "': dtype must be f32, f16 or i8";
                return false;
            }
            entry = trim(entry.substr(0, eq));
        }

        std::string name = entry;
        std::string layer_spec = "all";

        const size_t colon = entry.find(':');
        if (colon != std::string::npos) {
            name       = trim(entry.substr(0, colon));
            layer_spec = trim(entry.substr(colon + 1));
        }

        enum llama_dump_tap tap = LLAMA_DUMP_TAP_NONE;
        if (!llama_dump_tap_from_name(name.c_str(), tap)) {
            err = "--taps: unknown tap '" + name + "'";
            return false;
        }

        const int32_t layer_max = tap == LLAMA_DUMP_TAP_LAYER_INP ? n_layer : n_layer - 1;

        if (layer_max < 0) {
            err = "--taps: '" + name + "': the model has no layers to tap";
            return false;
        }

        std::vector<int32_t> layers;

        const auto add_layer = [&](int32_t il, const std::string & token) -> bool {
            if (il < 0 || il > layer_max) {
                err = "--taps: '" + name + "': layer " + std::to_string(il) + " is outside [0, " +
                      std::to_string(layer_max) + "] (in '" + token + "')";
                return false;
            }
            layers.push_back(il);
            return true;
        };

        if (layer_spec == "all") {
            for (int32_t il = 0; il <= layer_max; ++il) {
                layers.push_back(il);
            }
        } else if (layer_spec == "none") {
            // explicitly selects nothing
        } else if (layer_spec.find('-') != std::string::npos) {
            const size_t dash = layer_spec.find('-');
            int32_t a = 0;
            int32_t b = 0;

            if (!parse_int(trim(layer_spec.substr(0, dash)), a) ||
                !parse_int(trim(layer_spec.substr(dash + 1)), b)) {
                err = "--taps: '" + raw_entry + "': range must be N-M with non-negative integers";
                return false;
            }
            if (a > b) {
                err = "--taps: '" + raw_entry + "': range " + std::to_string(a) + "-" + std::to_string(b) +
                      " is reversed";
                return false;
            }
            for (int32_t il = a; il <= b; ++il) {
                if (!add_layer(il, raw_entry)) {
                    return false;
                }
            }
        } else {
            for (const std::string & tok : split(layer_spec, '+')) {
                int32_t il = 0;
                if (!parse_int(tok, il)) {
                    err = "--taps: '" + raw_entry + "': '" + tok + "' is not a layer index";
                    return false;
                }
                if (!add_layer(il, raw_entry)) {
                    return false;
                }
            }
        }

        for (int32_t il : layers) {
            dump_tap_entry e;
            e.tap   = tap;
            e.layer = il;
            e.dtype = dtype;

            // de-duplicate (a layer listed twice is a user typo, not an error)
            const bool dup = std::any_of(out.begin(), out.end(), [&](const dump_tap_entry & x) {
                return x.tap == tap && x.layer == il;
            });

            if (!dup) {
                out.push_back(e);
            }
        }
    }

    if (out.empty()) {
        err = "--taps: the selection is empty";
        return false;
    }

    return true;
}

bool dump_parse_tap_dtypes(const std::string & spec, std::vector<dump_tap_entry> & entries, std::string & err) {
    const std::string whole = trim(spec);

    if (whole.empty()) {
        err = "empty --taps-dtype value";
        return false;
    }

    for (const std::string & raw : split(whole, ',')) {
        if (raw.empty()) {
            err = "--taps-dtype: empty entry (stray comma?)";
            return false;
        }

        const size_t eq = raw.find('=');
        if (eq == std::string::npos) {
            err = "--taps-dtype: '" + raw + "' must be tap=f32, tap=f16 or tap=i8";
            return false;
        }

        const std::string name = trim(raw.substr(0, eq));

        std::string dtype;
        if (!parse_dtype(trim(raw.substr(eq + 1)), dtype)) {
            err = "--taps-dtype: '" + raw + "': dtype must be f32, f16 or i8";
            return false;
        }

        enum llama_dump_tap tap = LLAMA_DUMP_TAP_NONE;
        if (!llama_dump_tap_from_name(name.c_str(), tap)) {
            err = "--taps-dtype: unknown tap '" + name + "'";
            return false;
        }

        bool seen = false;
        for (auto & e : entries) {
            if (e.tap == tap) {
                e.dtype = dtype;
                seen = true;
            }
        }

        if (!seen) {
            err = "--taps-dtype: '" + name + "' is not selected by --taps";
            return false;
        }
    }

    return true;
}

std::string dump_tap_array_name(enum llama_dump_tap tap, int32_t layer) {
    const char * name = llama_dump_tap_name(tap);

    if (name == nullptr) {
        return "<invalid>";
    }

    // K and V keep the short names the existing K/V arrays use
    if (tap == LLAMA_DUMP_TAP_K || tap == LLAMA_DUMP_TAP_V) {
        return std::string(name) + "_" + std::to_string(layer);
    }

    return std::string(name) + "_" + std::to_string(layer);
}

const char * dump_taps_cli_help() {
    return
        "  --taps SPEC                      activation taps to capture, as a comma-separated list of\n"
        "                                   name[:layers][=dtype]. names: layer_inp, attn_norm, q, k, v,\n"
        "                                   attn_out, ffn_inp, ffn_norm, ffn_norm_exps, ffn_out, l_out.\n"
        "                                   layers: all (default), none, N, N-M, N+N+... (layer_inp also\n"
        "                                   accepts n_layer, the output of the last layer).\n"
        "                                   example: --taps ffn_norm:all=f16,layer_inp:0,attn_norm:0-3\n"
        "  --taps-dtype SPEC                per-tap dtype override, tap=f32|f16|i8 (default f32)\n"
        "                                   i8 is per-token symmetric int8: one f32 scale per token,\n"
        "                                   written as <tap>_<il>_scales, and the values dequantize\n"
        "                                   as q.astype(f32) * scale\n"
        "  --allow-missing                  skip taps the architecture does not produce instead of failing\n"
        "  --max-ctx-bytes N                cap on the context-side tap memory (0 = unlimited)\n"
        "  --max-doc-bytes N                per-document output budget in bytes (default 8 GiB)\n";
}
