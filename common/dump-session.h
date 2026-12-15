#pragma once

// Shared plumbing for the tools that capture activation taps:
// resolving a --taps spec against a model, applying it to a context, and
// draining the per-call rows into a per-document buffer.
//
// The decode loop itself stays in the consumer, because the two consumers differ
// (a JSONL corpus with chat templating, and a single prompt), but everything
// between "here is a spec" and "here are n_tokens rows" is here.

#include "dump-io.h"
#include "dump-spec.h"

#include "llama.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

// One captured (tap, layer) in a document.
struct dump_tap_slot {
    enum llama_dump_tap tap = LLAMA_DUMP_TAP_NONE;
    int32_t layer = 0;
    std::string dtype = "f32";
    std::string name;      // archive key, e.g. "ffn_norm_5"
    uint32_t width = 0;    // values per token
    size_t n_rows = 0;     // rows captured so far in this document
    bool produced = false; // the architecture produced it at least once
    std::vector<float> rows; // n_rows * width
};

// Resolve --taps / --taps-dtype against a model. `extra` entries (for example the
// legacy --dump-kv-layers selection) are appended first so an explicit --taps
// entry wins on dtype.
bool dump_resolve_taps(
        const llama_model * model,
        const std::string & taps_spec,
        const std::string & dtypes_spec,
        std::vector<dump_tap_entry> & entries,
        std::string & err);

// Apply the entries to the context in one call.
bool dump_apply_taps(llama_context * ctx, const std::vector<dump_tap_entry> & entries, std::string & err);

// Query the row width of every entry and size its buffer for `n_tokens` rows.
// Entries the graph did not produce are reported: a hard error, or a warning and
// a skip when `allow_missing` is set. Returns false only on a hard error.
bool dump_slots_init(
        llama_context * ctx,
        const std::vector<dump_tap_entry> & entries,
        size_t n_tokens,
        bool allow_missing,
        std::vector<dump_tap_slot> & slots,
        std::string & err);

// Append the rows of the last decode call to every slot. `token_offset` is the
// position of the first row in the document.
bool dump_slots_drain(
        llama_context * ctx,
        std::vector<dump_tap_slot> & slots,
        size_t token_offset,
        bool allow_missing,
        std::string & err);

// Archive key of a slot's per-token int8 scale array ("<name>_scales"), or "" when
// the slot is stored as floats. A consumer that checks completeness or prints a
// manifest needs the same spelling the writer used.
std::string dump_slot_scale_name(const dump_tap_slot & slot);

// The arrays for one captured document: one or two entries per produced slot (a
// value array and, for i8, its scales) plus the rows, ready for a dump_writer.
// Pointers stay valid while `slots` lives.
void dump_slots_to_arrays(const std::vector<dump_tap_slot> & slots, std::vector<dump_array> & arrays);

// Write a fully captured document to `path` in `format`. Uses the streaming
// writer, so peak memory is the captured rows plus the mapped file.
bool dump_write_document(
        const std::string & path,
        const std::string & format,
        const std::vector<dump_tap_slot> & slots,
        const std::vector<dump_array> & extra_arrays,
        const std::vector<const void *> & extra_data,
        const std::map<std::string, std::string> & metadata,
        std::string & err);
