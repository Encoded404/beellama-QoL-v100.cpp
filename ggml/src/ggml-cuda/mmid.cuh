#pragma once

#include <cstdint>

// Device-side description of the expert bank selected by GGML_OP_MUL_MAT_ID_RANGE.
//
// A router-order expert id r is guarded (0 <= r < n_expert), mapped to a global bank
// slot with perm (identity when perm == nullptr) and then accepted by this bank only
// when lo <= slot < hi. Mapped slots outside [lo, hi) are skipped, i.e. they are not
// written by this node. is_range == false reproduces GGML_OP_MUL_MAT_ID exactly.
struct ggml_cuda_mmid_range {
    const int32_t * perm;
    int n_expert;
    int lo;
    int hi;
    bool is_range;
};

void ggml_cuda_launch_mm_ids_helper(
        const int32_t * ids, int32_t * ids_src1, int32_t * ids_dst, int32_t * expert_bounds,
        int n_experts, int n_tokens, int n_expert_used, int nchannels_y, int si1, int sis1, bool write_inverse, cudaStream_t stream);

// Same as above but maps router-order ids through range.perm into the local expert
// bank [range.lo, range.hi); ids that are invalid or land outside the bank are
// excluded from every expert list.
void ggml_cuda_launch_mm_ids_helper_range(
        const int32_t * ids, int32_t * ids_src1, int32_t * ids_dst, int32_t * expert_bounds,
        int n_experts, int n_tokens, int n_expert_used, int nchannels_y, int si1, int sis1, bool write_inverse,
        ggml_cuda_mmid_range range, cudaStream_t stream);

// Fill an int32 device array with a constant (used to point unowned ids pairs at a
// harmless scratch row before the inverse compaction map is built).
void ggml_cuda_mmid_fill_i32(int32_t * data, int32_t value, int64_t n, cudaStream_t stream);

// Writes zero to dst[:, id, token] for ids pairs whose router-order id is invalid.
// Pairs with a valid id are never touched, so this is idempotent across banks.
void ggml_cuda_mmid_range_zero_invalid(
        const int32_t * ids, ggml_cuda_mmid_range range, float * dst,
        int64_t n_expert_used, int64_t n_tokens, int64_t n_out,
        int64_t ids_nb0, int64_t ids_nb1, int64_t dst_nb1, int64_t dst_nb2, cudaStream_t stream);

// Maps every ids pair to a local expert index in [0, hi - lo). Pairs that this bank
// does not own are routed to local expert 0; the caller masks them out.
void ggml_cuda_mmid_range_map_ids(
        const int32_t * ids, ggml_cuda_mmid_range range, int32_t * local_ids,
        int64_t n_expert_used, int64_t n_tokens, int64_t ids_nb0, int64_t ids_nb1, cudaStream_t stream);

// Copies src[:, pair] into dst[:, pair] only for pairs owned by this bank and writes
// zero for invalid raw ids. src is the [out, n_expert_used, n_tokens] scratch result.
void ggml_cuda_mmid_range_scatter(
        const int32_t * ids, ggml_cuda_mmid_range range, const float * src, float * dst,
        int64_t n_expert_used, int64_t n_tokens, int64_t n_out,
        int64_t ids_nb0, int64_t ids_nb1, int64_t dst_nb1, int64_t dst_nb2, cudaStream_t stream);
