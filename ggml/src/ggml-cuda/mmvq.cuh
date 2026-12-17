#include "common.cuh"

#define MMVQ_MAX_BATCH_SIZE 8 // Max. batch size for which to use MMVQ kernels.

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11);

// Returns the maximum batch size for which MMVQ should be used for MUL_MAT_ID,
// based on the quantization type and GPU architecture (compute capability).
int get_mmvq_mmid_max_batch(ggml_type type, int cc);

void ggml_cuda_mul_mat_vec_q(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion = nullptr);

// Quantize a broadcast MoE activation (src1 [n_embd, 1, T]) once for all expert banks.
// The destination is a contiguous q8_1 buffer with one row per token; token_stride is
// the row stride in block_q8_1 units. Size in bytes: src1->ne[3]*src1->ne[2]*src1->ne[1]*
// ne10_padded*sizeof(block_q8_1)/QK8_1.
int64_t ggml_cuda_q8_1_activation_nbytes(const ggml_tensor * src1, int64_t ne10_padded);
void ggml_cuda_quantize_activation_q8_1(const ggml_tensor * src1, ggml_type type_x,
    int64_t ne10_padded, void * dst, int64_t * token_stride, cudaStream_t stream);

// Run a quantized MMVQ for one expert bank using precomputed, device-resident pair
// compaction sorted by global slot. expert_bounds is the bank's subarray (length
// bank_n_experts+1) whose values are absolute indices into ids_dst / the compact
// activation rows. Every compact pair is owned by exactly one bank and written once
// at dst[:, slot, token] (pair index from ids_dst).
void ggml_cuda_mul_mat_vec_q_bounds(ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const void * y_q8_1, int64_t y_token_stride,
    const int32_t * ids_dst, const int32_t * expert_bounds,
    ggml_tensor * dst, int64_t n_expert_used, cudaStream_t stream);

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);
