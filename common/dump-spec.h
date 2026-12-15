#pragma once

// Parsing for the --taps and --taps-dtype command line options.
//
// Grammar:
//
//   taps   := entry ("," entry)*
//   entry  := name [":" layers] ["=" dtype]
//   name   := layer_inp | attn_norm | q | k | v | attn_out | ffn_inp |
//             ffn_norm | ffn_norm_exps | ffn_out | l_out
//   layers := "all" | "none" | N | N "-" M | N ("+" N)*
//   dtype  := f32 | f16
//
// Splitting the parser out of the tools keeps the grammar in one place and lets
// it be tested without a model.

#include "llama.h"

#include <cstdint>
#include <string>
#include <vector>

struct dump_tap_entry {
    enum llama_dump_tap tap = LLAMA_DUMP_TAP_NONE;
    int32_t layer = 0;
    std::string dtype = "f32";
};

// Parse a --taps value. `n_layer` is the model's layer count; layer indices are
// validated against it, and `layer_inp` additionally accepts `n_layer` (the
// existing "output of the last layer" slot).
//
// Returns false and fills `err` with a message quoting the offending token.
bool dump_parse_taps(const std::string & spec, int32_t n_layer,
        std::vector<dump_tap_entry> & out, std::string & err);

// Apply a --taps-dtype value ("ffn_norm=f16,k=f16") to already parsed entries.
// Every name in the spec must appear in `entries`.
bool dump_parse_tap_dtypes(const std::string & spec, std::vector<dump_tap_entry> & entries, std::string & err);

// Archive key for a tap: "<name>_<layer>". K and V use the short "k_<layer>" /
// "v_<layer>" form, matching the existing K/V dump arrays.
std::string dump_tap_array_name(enum llama_dump_tap tap, int32_t layer);

// True when `name` is a tap name the parser accepts.
bool dump_tap_name_is_valid(const std::string & name);

// Help text for the two options, for the tools' usage blocks.
const char * dump_taps_cli_help();
