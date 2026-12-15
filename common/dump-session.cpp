#include "dump-session.h"

#include "../src/llama-ext.h"

#include <algorithm>
#include <cstring>

namespace {

// "general.architecture" as written in the GGUF, for messages
std::string model_arch(const llama_model * model) {
    char buf[128] = {0};

    if (llama_model_meta_val_str(model, "general.architecture", buf, sizeof(buf)) < 0) {
        return "unknown";
    }

    return buf;
}

} // namespace

bool dump_resolve_taps(
        const llama_model * model,
        const std::string & taps_spec,
        const std::string & dtypes_spec,
        std::vector<dump_tap_entry> & entries,
        std::string & err) {
    const int32_t n_layer = llama_model_n_layer(model);

    std::vector<dump_tap_entry> parsed;

    if (!taps_spec.empty()) {
        if (!dump_parse_taps(taps_spec, n_layer, parsed, err)) {
            return false;
        }
    }

    // the caller may have pre-filled entries (the legacy --dump-kv-layers path);
    // an explicit --taps entry for the same (tap, layer) replaces it
    for (const auto & e : parsed) {
        const bool dup = std::any_of(entries.begin(), entries.end(), [&](const dump_tap_entry & x) {
            return x.tap == e.tap && x.layer == e.layer;
        });

        if (!dup) {
            entries.push_back(e);
        }
    }

    if (!dtypes_spec.empty()) {
        if (!dump_parse_tap_dtypes(dtypes_spec, entries, err)) {
            return false;
        }
    }

    if (entries.empty()) {
        err = "no activation tap was selected";
        return false;
    }

    return true;
}

bool dump_apply_taps(llama_context * ctx, const std::vector<dump_tap_entry> & entries, std::string & err) {
    std::vector<enum llama_dump_tap> taps;
    std::vector<int32_t> layers;

    taps.reserve(entries.size());
    layers.reserve(entries.size());

    for (const auto & e : entries) {
        taps.push_back(e.tap);
        layers.push_back(e.layer);
    }

    try {
        llama_set_dump_taps(ctx, taps.data(), layers.data(), taps.size());
    } catch (const std::exception & ex) {
        err = ex.what();
        return false;
    }

    return true;
}

bool dump_slots_init(
        llama_context * ctx,
        const std::vector<dump_tap_entry> & entries,
        size_t n_tokens,
        bool allow_missing,
        std::vector<dump_tap_slot> & slots,
        std::string & err) {
    slots.clear();

    for (const auto & e : entries) {
        dump_tap_slot slot;
        slot.tap   = e.tap;
        slot.layer = e.layer;
        slot.dtype = e.dtype;
        slot.name  = dump_tap_array_name(e.tap, e.layer);

        uint32_t width = 0;

        if (!llama_get_dump_tap_n_embd(ctx, e.tap, e.layer, &width) || width == 0) {
            const std::string msg = std::string("tap '") + llama_dump_tap_name(e.tap) +
                    "' layer " + std::to_string(e.layer) +
                    " is not produced by architecture '" + model_arch(llama_get_model(ctx)) + "'";

            if (allow_missing) {
                fprintf(stderr, "warning: %s; skipping it\n", msg.c_str());
                continue;
            }

            err = msg + "; pass --allow-missing to skip it";
            return false;
        }

        slot.width  = width;
        slot.rows.assign(n_tokens*width, 0.0f);

        slots.push_back(std::move(slot));
    }

    if (slots.empty()) {
        err = "none of the requested taps is produced by this architecture";
        return false;
    }

    return true;
}

bool dump_slots_drain(
        llama_context * ctx,
        std::vector<dump_tap_slot> & slots,
        size_t token_offset,
        bool allow_missing,
        std::string & err) {
    const size_t n_rows = llama_get_dump_n_tokens(ctx);

    for (auto & slot : slots) {
        const float * data = llama_get_dump_tap_data(ctx, slot.tap, slot.layer);

        if (data == nullptr) {
            const std::string msg = std::string("tap '") + llama_dump_tap_name(slot.tap) +
                    "' layer " + std::to_string(slot.layer) + " produced no rows for tokens " +
                    std::to_string(token_offset) + ".." + std::to_string(token_offset + n_rows);

            if (allow_missing) {
                fprintf(stderr, "warning: %s; leaving that range empty\n", msg.c_str());
                continue;
            }

            err = msg + " (the builder truncates the layer before the tap; see docs/dump-taps.md)";
            return false;
        }

        const size_t dst = token_offset*slot.width;

        if (dst + n_rows*slot.width > slot.rows.size()) {
            err = "internal error: tap '" + std::string(llama_dump_tap_name(slot.tap)) + "' layer " +
                  std::to_string(slot.layer) + " overran its row buffer";
            return false;
        }

        memcpy(slot.rows.data() + dst, data, n_rows*slot.width*sizeof(float));

        slot.n_rows  = token_offset + n_rows;
        slot.produced = true;
    }

    return true;
}

// The archive key of a slot's per-token int8 scale array, or "" when the slot
// is stored as floats. Kept next to the slot naming so a reader, a writer and
// --skip-existing all agree on one spelling.
std::string dump_slot_scale_name(const dump_tap_slot & slot) {
    if (slot.dtype != "i8") {
        return "";
    }
    return slot.name + "_scales";
}

// Append a slot's array, plus its scale array for i8. One array per slot for
// every other dtype.
static void append_slot_arrays(const dump_tap_slot & slot, std::vector<dump_array> & arrays) {
    dump_array arr;
    arr.name      = slot.name;
    arr.dtype     = slot.dtype;
    arr.n_rows    = (int64_t) slot.n_rows;
    arr.n_per_row = (int64_t) slot.width;
    arr.n_dims    = 2;

    const std::string scale_name = dump_slot_scale_name(slot);

    if (!scale_name.empty()) {
        // one f32 per token, which is one per row of the value array
        dump_array sc;
        sc.name      = scale_name;
        sc.dtype     = "f32";
        sc.n_rows    = (int64_t) slot.n_rows;
        sc.n_per_row = 1;
        sc.n_dims    = 1;

        arr.scale_name = scale_name;

        arrays.push_back(arr);
        arrays.push_back(sc);
        return;
    }

    arrays.push_back(arr);
}

void dump_slots_to_arrays(const std::vector<dump_tap_slot> & slots, std::vector<dump_array> & arrays) {
    for (const auto & slot : slots) {
        if (!slot.produced) {
            continue;
        }

        append_slot_arrays(slot, arrays);
    }
}

bool dump_write_document(
        const std::string & path,
        const std::string & format,
        const std::vector<dump_tap_slot> & slots,
        const std::vector<dump_array> & extra_arrays,
        const std::vector<const void *> & extra_data,
        const std::map<std::string, std::string> & metadata,
        std::string & err) {
    auto writer = dump_writer_create(format);

    if (!writer) {
        err = "unknown output format '" + format + "'";
        return false;
    }

    std::vector<dump_array> arrays;
    std::vector<const float *> sources;

    // the array list may grow by one per i8 slot (its scales), while `sources`
    // stays one entry per slot, so record where each slot's array landed
    std::vector<size_t> slot_index;

    for (const auto & slot : slots) {
        if (!slot.produced) {
            continue;
        }

        slot_index.push_back(arrays.size());

        append_slot_arrays(slot, arrays);
        sources.push_back(slot.rows.data());
    }

    // the extra arrays follow, and remember where their data came from
    std::vector<size_t> extra_index;

    for (size_t i = 0; i < extra_arrays.size(); ++i) {
        extra_index.push_back(arrays.size());
        arrays.push_back(extra_arrays[i]);
    }

    writer->set_metadata(metadata);

    if (!writer->begin(path, arrays)) {
        err = "could not create '" + path + "'";
        return false;
    }

    for (size_t i = 0; i < sources.size(); ++i) {
        const size_t index = slot_index[i];

        if (!writer->write_rows(index, 0, (size_t) arrays[index].n_rows, sources[i])) {
            err = "could not write rows into '" + path + "'";
            return false;
        }
    }

    for (size_t i = 0; i < extra_arrays.size(); ++i) {
        const size_t index = extra_index[i];

        if (!writer->write_raw(index, 0, extra_data[i], extra_arrays[i].n_bytes())) {
            err = "could not write array '" + extra_arrays[i].name + "' into '" + path + "'";
            return false;
        }
    }

    if (!writer->finish()) {
        err = "could not finish '" + path + "'";
        return false;
    }

    return true;
}
