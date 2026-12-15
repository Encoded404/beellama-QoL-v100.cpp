#include "llama-dump.h"

#include <cstring>

static constexpr const char * LLAMA_DUMP_TAP_NAMES[(size_t) LLAMA_DUMP_TAP_COUNT] = {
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

static_assert(sizeof(LLAMA_DUMP_TAP_NAMES) / sizeof(LLAMA_DUMP_TAP_NAMES[0]) == (size_t) LLAMA_DUMP_TAP_COUNT,
        "the tap name table must cover every tap");

bool llama_dump_spec::get(enum llama_dump_tap tap, int32_t il) const {
    if (il < 0 || (size_t) il >= N_LAYERS || (int) tap < 0 || (size_t) tap >= N_TAPS) {
        return false;
    }

    const size_t idx = (size_t) tap * N_LAYERS + (size_t) il;

    return (bits[idx / 64] >> (idx % 64)) & 1u;
}

bool llama_dump_spec::set(enum llama_dump_tap tap, int32_t il, bool on) {
    if (il < 0 || (size_t) il >= N_LAYERS || (int) tap < 0 || (size_t) tap >= N_TAPS) {
        return false;
    }

    const size_t idx = (size_t) tap * N_LAYERS + (size_t) il;

    const uint64_t mask = 1ull << (idx % 64);
    const bool was_on = (bits[idx / 64] & mask) != 0;

    if (was_on == on) {
        return false;
    }

    bits[idx / 64] ^= mask;
    n_set = on ? n_set + 1 : n_set - 1;

    recompute();

    return true;
}

void llama_dump_spec::clear() {
    if (n_set == 0 && !full_rows) {
        // still bump the generation: clearing an empty selection must not be
        // able to leave a graph built for a previous generation reusable
        recompute();
        return;
    }

    bits.fill(0);
    n_set = 0;

    recompute();
}

void llama_dump_spec::recompute() {
    full_rows = false;

    for (size_t tap = 0; tap < N_TAPS; ++tap) {
        if (!llama_dump_tap_needs_full_rows((enum llama_dump_tap) tap)) {
            continue;
        }

        // is any layer of this tap selected?
        const size_t first_bit = tap*N_LAYERS;
        const size_t last_bit  = first_bit + N_LAYERS;

        for (size_t bit = first_bit; bit < last_bit && !full_rows; ++bit) {
            full_rows = (bits[bit / 64] >> (bit % 64)) & 1u;
        }

        if (full_rows) {
            break;
        }
    }

    ++generation;
}

bool llama_dump_spec::operator==(const llama_dump_spec & other) const {
    return bits       == other.bits       &&
           n_set      == other.n_set      &&
           full_rows  == other.full_rows;
}

const char * llama_dump_tap_name(enum llama_dump_tap tap) {
    if ((int) tap < 0 || (int) tap >= (int) LLAMA_DUMP_TAP_COUNT) {
        return nullptr;
    }

    return LLAMA_DUMP_TAP_NAMES[(size_t) tap];
}

bool llama_dump_tap_from_name(const char * name, enum llama_dump_tap & out) {
    if (name == nullptr) {
        return false;
    }

    for (size_t i = 0; i < (size_t) LLAMA_DUMP_TAP_COUNT; ++i) {
        if (strcmp(name, LLAMA_DUMP_TAP_NAMES[i]) == 0) {
            out = (enum llama_dump_tap) i;
            return true;
        }
    }

    return false;
}

bool llama_dump_tap_is_builder_named(enum llama_dump_tap tap) {
    switch (tap) {
        case LLAMA_DUMP_TAP_ATTN_NORM:
        case LLAMA_DUMP_TAP_FFN_INP:
        case LLAMA_DUMP_TAP_FFN_NORM:
        case LLAMA_DUMP_TAP_FFN_NORM_EXPS:
        case LLAMA_DUMP_TAP_FFN_OUT:
        case LLAMA_DUMP_TAP_L_OUT:
            return true;
        default:
            return false;
    }
}

bool llama_dump_tap_needs_full_rows(enum llama_dump_tap tap) {
    switch (tap) {
        case LLAMA_DUMP_TAP_FFN_INP:
        case LLAMA_DUMP_TAP_FFN_NORM:
        case LLAMA_DUMP_TAP_FFN_NORM_EXPS:
        case LLAMA_DUMP_TAP_FFN_OUT:
        case LLAMA_DUMP_TAP_L_OUT:
            return true;
        default:
            // layer_inp, attn_norm, q, k, v and attn_out are produced before any
            // builder truncates its rows
            return false;
    }
}
