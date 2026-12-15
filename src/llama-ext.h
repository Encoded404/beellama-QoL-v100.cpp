#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "llama.h"
#include "llama-kv-memory-stats.h"

#include <cstdint>
#include <map>

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
};

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);
LLAMA_API llama_kv_memory_stats llama_get_kv_memory_stats(const struct llama_context * ctx);

// Set whether the context outputs nextn embeddings or not
// If masked == true,  output the embeddings only for the tokens with batch.logits != 0
// If masked == false, output the embeddings for all tokens in the batch regardless of batch.logits
LLAMA_API void llama_set_embeddings_nextn(struct llama_context * ctx, bool value, bool masked);

// Select which hidden state llama_get_embeddings_nextn() returns. false (the
// default) is the post-output-norm hidden, i.e. the LM-head input, which is what
// the reference drafter consumes. true is the raw last-layer hidden before that
// norm, for drafters trained against the pre-norm form.
LLAMA_API void llama_set_embeddings_nextn_raw(struct llama_context * ctx, bool value);

// Select which appended NextN block the DECODER_MTP graph runs (offset past
// the trunk: il = n_layer() + offset). Used by the speculative NextN driver to
// chain multiple trained NextN heads. Default 0 (first head).
LLAMA_API void llama_set_nextn_layer_offset(struct llama_context * ctx, int32_t offset);

// Marks the entries that a joint decision head (clef) reads, the default is 0
// See https://github.com/ggml-org/llama.cpp/pull/29831 for details
// A run of entries with the same value is one span, spans must be separated by entries with value 0
// An option belongs to the last question before it
enum llama_decision_order {
    LLAMA_DECISION_ORDER_NONE            = 0, // not read by the head
    LLAMA_DECISION_ORDER_QUESTION_NOUL   = 1, // text of a question
    LLAMA_DECISION_ORDER_QUESTION_CHOICE = 2,
    LLAMA_DECISION_ORDER_QUESTION_SCORE  = 3,
    LLAMA_DECISION_ORDER_OPTION          = 4, // text of an option
};
// The embeddings output has one value per entry: row i is the score of option i
LLAMA_API bool llama_batch_ext_set_decision_order(struct llama_batch_ext * batch, int32_t idx, enum llama_decision_order order);

// mirrors:
// LLAMA_API float * llama_get_embeddings(struct llama_context * ctx);
LLAMA_API float * llama_get_embeddings_nextn(struct llama_context * ctx);

// LLAMA_API float * llama_get_embeddings_ith(struct llama_context * ctx, int32_t i);
LLAMA_API float * llama_get_embeddings_nextn_ith(struct llama_context * ctx, int32_t i);

// Set whether the context outputs the input embeddings of a specific layer
LLAMA_API void llama_set_embeddings_layer_inp(struct llama_context * ctx, uint32_t lid, bool value);

// mirrors:
// LLAMA_API float * llama_get_embeddings(struct llama_context * ctx);
LLAMA_API float * llama_get_embeddings_layer_inp(struct llama_context * ctx, uint32_t lid);

LLAMA_API llama_context * llama_get_ctx_other(struct llama_context * ctx);

//
// per-layer KV dumping
//
// When enabled, each decode copies the rows that the selected layers hand to
// their KV cache into host buffers: one row per token in the batch, holding the
// post-rope K and the post-norm V in the cache's own layout (but before any
// quantization implied by the cache type). Those rows are the attention inputs a
// shared-KV draft head consumes (for example the Gemma 4 MTP assistant), so a
// frozen target can be recorded once and replayed offline by a trainer.
//
// layers is a list of layer indices; they are validated against the model and
// de-duplicated, and the selection is kept in ascending order. An empty list
// disables dumping.
LLAMA_API void llama_set_kv_dump_layers(struct llama_context * ctx, const int32_t * layers, size_t n_layers);

// Select which basis the K/V dump records. false (the default) records the rows as
// they are stored, i.e. after any cache-domain transform. A quantized cache type
// rotates K/V into a basis that is cheaper to quantize; that rotation cancels out
// at attention time because the query is rotated with it, so the stored rows are
// correct for inspecting a cache, but they are not the rows a trainer or a draft
// head consumes. true records the model basis, i.e. the same rows from before the
// rotation. Layers whose attention route does not transform K/V are unaffected
// either way. Also settable with LLAMA_DUMP_KV_PRE_ROTATION.
LLAMA_API void llama_set_kv_dump_pre_rotation(struct llama_context * ctx, bool value);

// Which basis the K/V dump currently records: false for the rows as the cache
// stores them, true for the model basis. Set by llama_set_kv_dump_pre_rotation()
// or LLAMA_DUMP_KV_PRE_ROTATION. A consumer that labels a dump should read this
// instead of assuming which switch was used.
LLAMA_API bool llama_get_kv_dump_pre_rotation(struct llama_context * ctx);

// Number of layers currently selected for KV dumping.
LLAMA_API size_t llama_get_kv_dump_n_layers(struct llama_context * ctx);

// Layer index of the i-th selected layer, in ascending order.
LLAMA_API int32_t llama_get_kv_dump_layer(struct llama_context * ctx, size_t i);

// Per-token row width of the dumped K and V for the i-th selected layer.
LLAMA_API uint32_t llama_get_kv_dump_n_embd_k(struct llama_context * ctx, size_t i);
LLAMA_API uint32_t llama_get_kv_dump_n_embd_v(struct llama_context * ctx, size_t i);

// Host buffers holding n_tokens rows of n_embd_k/v floats for the i-th selected
// layer, in batch token order. Valid until the next decode.
// Returns nullptr for a layer that does not emit the requested tensor - V is
// absent for layers that cache K only and derive V from it.
LLAMA_API float * llama_get_kv_dump_k(struct llama_context * ctx, size_t i);
LLAMA_API float * llama_get_kv_dump_v(struct llama_context * ctx, size_t i);

//
// activation taps
//
// One facility for every per-token activation a context can expose: the layer
// input, the attention norm output, Q/K/V as attention consumes them, the
// attention output, and the feed-forward norm/in/out and layer output. A tap is
// selected per layer; the graph registers the tensor as an output and the
// context copies its rows to a host buffer per ubatch. See
// plans/activation-dump-facility.md and docs/dump-taps.md.
//
// The selection is a replacement, not an addition: the first call and every
// later call define exactly which (tap, layer) pairs are captured. Changing it
// after the first decode is supported and forces a graph rebuild.
//
// Contract:
//  - layer is 0 .. n_layer()-1 for every tap; llama_dump_tap layer_inp also
//    accepts n_layer(), the existing "output of the last layer" slot
//  - requires n_seq_max == 1: rows are in token order, which only holds for a
//    single sequence; a multi-sequence context is rejected at the setter
//  - a tap the architecture does not produce is reported, never silently
//    written as a short array
LLAMA_API void llama_set_dump_taps(
        struct llama_context * ctx,
        const enum llama_dump_tap * taps,
        const int32_t * layers,
        size_t n);

// Disable every tap. Equivalent to llama_set_dump_taps(ctx, nullptr, nullptr, 0).
LLAMA_API void llama_clear_dump_taps(struct llama_context * ctx);

// Admission budget for the context-side tap memory, in bytes; 0 means
// unlimited. The context checks the compute buffers in graph_reserve() (tap
// tensors are pinned graph outputs, so each one permanently grows the compute
// buffer) before the scheduler allocates, and the host segment in
// output_reserve(). Either check logs the required and allowed sizes and fails
// the decode instead of running out of memory. The setter requests a reserve, so
// the next decode applies the new value.
LLAMA_API void llama_set_dump_budget(struct llama_context * ctx, size_t max_ctx_bytes);

// Bytes of host buffer the tap segment took in the last output_reserve().
// Zero when no tap is enabled, which is also the assertion that the default
// output layout is unchanged.
LLAMA_API size_t llama_get_dump_ctx_bytes(const struct llama_context * ctx);

// Row width of a tap, as recorded by the last graph reserve. Returns false when
// the tap is not enabled for that layer or the builder did not produce it;
// *n_embd is left untouched in that case.
LLAMA_API bool llama_get_dump_tap_n_embd(
        const struct llama_context * ctx,
        enum llama_dump_tap tap,
        int32_t layer,
        uint32_t * n_embd);

// Rows the last llama_decode()/llama_encode() call captured, all ubatches
// concatenated. A consumer that processes a document in several calls sums this
// across them.
LLAMA_API size_t llama_get_dump_n_tokens(const struct llama_context * ctx);

// Number of ubatches the last call was split into. Per call: a consumer that
// processes a document in several calls sums this across the document.
LLAMA_API size_t llama_get_dump_n_ubatches(const struct llama_context * ctx);

// Host rows of a tap for the last call, in token order, f32 regardless of any
// file dtype. Synchronizes the context. Returns nullptr when the tap is not
// enabled or did not produce a full row block in that call. Valid until the next
// decode.
LLAMA_API const float * llama_get_dump_tap_data(
        struct llama_context * ctx,
        enum llama_dump_tap tap,
        int32_t layer);

// Stable lower-case name of a tap, for messages and archive keys. Returns
// nullptr for LLAMA_DUMP_TAP_NONE and LLAMA_DUMP_TAP_COUNT.
LLAMA_API const char * llama_dump_tap_name(enum llama_dump_tap tap);

//
// model/context data extraction
//

LLAMA_API int32_t llama_model_dflash_selector_top_k(const struct llama_model * model);

// returns pointer to the target-model layer indices
LLAMA_API const int32_t * llama_model_target_layer_ids  (const struct llama_model * model);
// returns the number of extracted layers from target model
LLAMA_API uint32_t        llama_model_target_layer_ids_n(const struct llama_model * model);

// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
LLAMA_API uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out);
