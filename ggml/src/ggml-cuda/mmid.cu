#include "common.cuh"
#include "mmid.cuh"

#include <climits>

// Maps a router-order expert id to a local expert channel in [0, hi - lo).
// Returns INT_MAX when the id is invalid or when another bank owns the mapped slot;
// both cases are simply excluded from this bank's expert lists.
__device__ __forceinline__ int mmid_range_map_id(int32_t id, const ggml_cuda_mmid_range range) {
    if (!range.is_range) {
        return id;
    }
    if (id < 0 || id >= range.n_expert) {
        return INT_MAX;
    }
    const int slot = range.perm ? range.perm[id] : id;
    if (slot < range.lo || slot >= range.hi) {
        return INT_MAX;
    }
    return slot - range.lo;
}

// To reduce shared memory use, store "it" and "iex_used" with 22/10 bits each.
struct mm_ids_helper_store {
    uint32_t data;

    __device__ mm_ids_helper_store(const uint32_t it, const uint32_t iex_used) {
        data = (it & 0x003FFFFF) | (iex_used << 22);
    }

    __device__ uint32_t it() const {
        return data & 0x003FFFFF;
    }

    __device__ uint32_t iex_used() const {
        return data >> 22;
    }
};
static_assert(sizeof(mm_ids_helper_store) == 4, "unexpected size for mm_ids_helper_store");

// the generic path passes 0, which needs no padding since it never groups lanes by token
template <int n> struct mm_ids_pow2 { static constexpr int value = 2*mm_ids_pow2<(n + 1)/2>::value; };
template <>      struct mm_ids_pow2<1> { static constexpr int value = 1; };
template <>      struct mm_ids_pow2<0> { static constexpr int value = 1; };

// Helper function for mul_mat_id, converts ids to a more convenient format.
// ids_src1 describes how to permute the flattened column indices of src1 in order to get a compact src1 tensor sorted by expert.
// ids_dst describes the same mapping but for the dst tensor.
// The upper and lower bounds for the ith expert in the compact src1 tensor are stored in expert_bounds[i:i+1].
template <int n_expert_used_template>
__launch_bounds__(ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mm_ids_helper(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_tokens, const int n_expert_used_var, const int nchannels_y, const int si1, const int sis1, const bool write_inverse,
        const ggml_cuda_mmid_range range) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int n_expert_used = n_expert_used_template == 0 ? n_expert_used_var : n_expert_used_template;
    const int expert = blockIdx.x;

    extern __shared__ char data_mm_ids_helper[];
    mm_ids_helper_store * store = (mm_ids_helper_store *) data_mm_ids_helper;

    int nex_prev   = 0; // Number of columns for experts with a lower index.
    int it_compact = 0; // Running index for the compact slice of this expert.

    if constexpr (n_expert_used_template == 0) {
        // Generic implementation:
        for (int it = 0; it < n_tokens; ++it) {
            int iex_used = -1; // The index at which the expert is used, if any.
            for (int iex = threadIdx.x; iex < n_expert_used; iex += warp_size) {
                const int expert_used = mmid_range_map_id(ids[it*si1 + iex], range);
                nex_prev += expert_used < expert;
                if (expert_used == expert) {
                    iex_used = iex;
                }
            }

            if (iex_used != -1) {
                store[it_compact] = mm_ids_helper_store(it, iex_used);
            }

            if (warp_reduce_any<warp_size>(iex_used != -1)) {
                it_compact++;
            }
        }
    } else {
        // Implementation optimized for specific numbers of experts used:
        // a warp holds a whole number of token slots, so the slot count is padded to a power of 2
        constexpr int neu_padded = mm_ids_pow2<n_expert_used_template>::value;
        static_assert(neu_padded <= warp_size && warp_size % neu_padded == 0, "bad n_expert_used");
        for (int it0 = 0; it0 < n_tokens; it0 += warp_size/neu_padded) {
            const int it = it0 + threadIdx.x / neu_padded;

            const int iex = threadIdx.x % neu_padded; // The index at which the expert is used, if any.
            const int expert_used_raw = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens ?
                ids[it*si1 + iex] : INT_MAX;
            const int expert_used = mmid_range_map_id(expert_used_raw, range);
            const int iex_used = expert_used == expert ? iex : -1;
            nex_prev += expert_used < expert;

            // Whether the threads at this token position have used the expert:
            const int it_compact_add_self = warp_reduce_any<neu_padded>(iex_used != -1);

            // Do a scan over threads at lower token positions in warp to get the correct index for writing data:
            int it_compact_add_lower = 0;
#pragma unroll
            for (int offset = neu_padded; offset < warp_size; offset += neu_padded) {
                const int tmp = __shfl_up_sync(0xFFFFFFFFULL, it_compact_add_self, offset, warp_size);
                if (threadIdx.x >= static_cast<unsigned int>(offset)) {
                    it_compact_add_lower += tmp;
                }
            }

            if (iex_used != -1) {
                store[it_compact + it_compact_add_lower] = mm_ids_helper_store(it, iex_used);
            }

            // The thread with the highest index in the warp always has the sum over the whole warp, use it to increment all threads:
            it_compact += __shfl_sync(0xFFFFFFFFULL, it_compact_add_lower + it_compact_add_self, warp_size - 1, warp_size);
        }
    }
    nex_prev = warp_reduce_sum<warp_size>(nex_prev);
    ggml_cuda_syncwarp();

    for (int itc = threadIdx.x; itc < it_compact; itc += warp_size) {
        const mm_ids_helper_store store_it = store[itc];
        const int it       = store_it.it();
        const int iex_used = store_it.iex_used();
        ids_dst[nex_prev + itc] = it*n_expert_used + iex_used;
        // ids_src1 holds the forward map, or the inverse map (token slot -> compact row) for quant dedup
        if (write_inverse) {
            ids_src1[it*n_expert_used + iex_used] = nex_prev + itc;
        } else {
            ids_src1[nex_prev + itc] = it*sis1 + iex_used % nchannels_y;
        }
    }

    if (threadIdx.x != 0) {
        return;
    }

    expert_bounds[expert] = nex_prev;

    if (expert < static_cast<int>(gridDim.x) - 1) {
        return;
    }

    expert_bounds[gridDim.x] = nex_prev + it_compact;
}

template <int n_expert_used_template>
static void launch_mm_ids_helper(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_experts, const int n_tokens, const int n_expert_used_var, const int nchannels_y, const int si1, const int sis1, const bool write_inverse,
        const ggml_cuda_mmid_range range, cudaStream_t stream) {
    GGML_ASSERT(n_tokens          < (1 << 22) && "too few bits in mm_ids_helper_store");
    GGML_ASSERT(n_expert_used_var < (1 << 10) && "too few bits in mm_ids_helper_store");

    const int id = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[id].warp_size;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
    CUDA_SET_SHARED_MEMORY_LIMIT(mm_ids_helper<n_expert_used_template>, smpbo);

    const dim3 num_blocks(n_experts, 1, 1);
    const dim3 block_size(warp_size, 1, 1);
    const size_t nbytes_shared = n_tokens*sizeof(mm_ids_helper_store);
    GGML_ASSERT(nbytes_shared <= smpbo);
    mm_ids_helper<n_expert_used_template><<<num_blocks, block_size, nbytes_shared, stream>>>
        (ids, ids_src1, ids_dst, expert_bounds, n_tokens, n_expert_used_var, nchannels_y, si1, sis1, write_inverse, range);
}

void ggml_cuda_launch_mm_ids_helper_range(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int si1, const int sis1, const bool write_inverse,
        const ggml_cuda_mmid_range range, cudaStream_t stream) {
    switch (n_expert_used) {
        case  2:
            launch_mm_ids_helper< 2>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, range, stream);
            break;
        case  4:
            launch_mm_ids_helper< 4>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, range, stream);
            break;
        case  6:
            launch_mm_ids_helper< 6>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, range, stream);
            break;
        case  8:
            launch_mm_ids_helper< 8>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, range, stream);
            break;
        case 10:
            launch_mm_ids_helper<10>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, range, stream);
            break;
        case 16:
            launch_mm_ids_helper<16>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, range, stream);
            break;
        case 32:
            launch_mm_ids_helper<32>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, range, stream);
            break;
        default:
            launch_mm_ids_helper< 0>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, range, stream);
            break;
    }
}

void ggml_cuda_launch_mm_ids_helper(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int si1, const int sis1, const bool write_inverse, cudaStream_t stream) {
    const ggml_cuda_mmid_range range = { nullptr, 0, 0, 0, false };
    ggml_cuda_launch_mm_ids_helper_range(ids, ids_src1, ids_dst, expert_bounds,
        n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, range, stream);
}

// Grid: one block per ids pair. Each block either zeroes or copies one dst column.
template <bool scatter>
__launch_bounds__(256, 1)
static __global__ void mmid_range_pair_kernel(
        const int32_t * __restrict__ ids, const ggml_cuda_mmid_range range,
        const float * __restrict__ src, float * __restrict__ dst,
        const int n_expert_used, const int n_tokens, const int n_out,
        const int64_t ids_nb0, const int64_t ids_nb1,
        const int64_t dst_nb1, const int64_t dst_nb2) {
    const int pair = blockIdx.x;
    if (pair >= n_expert_used*n_tokens) {
        return;
    }

    const int64_t it = pair / n_expert_used;
    const int64_t iex = pair % n_expert_used;

    const int32_t raw = *(const int32_t *) ((const char *) ids + it*ids_nb1 + iex*ids_nb0);
    float * dst_col = (float *) ((char *) dst + iex*dst_nb1 + it*dst_nb2);

    if (raw < 0 || raw >= range.n_expert) {
        // Invalid raw id: release safety net, idempotent across banks.
        for (int i = threadIdx.x; i < n_out; i += blockDim.x) {
            dst_col[i] = 0.0f;
        }
        return;
    }

    if (!scatter) {
        return;
    }

    const int slot = range.perm ? range.perm[raw] : raw;
    if (slot < range.lo || slot >= range.hi) {
        return; // owned by another bank, leave dst untouched
    }

    const float * src_col = src + pair*n_out;
    for (int i = threadIdx.x; i < n_out; i += blockDim.x) {
        dst_col[i] = src_col[i];
    }
}

// Grid: a flat pass over ids pairs.
__launch_bounds__(256, 1)
static __global__ void mmid_range_map_ids_kernel(
        const int32_t * __restrict__ ids, const ggml_cuda_mmid_range range, int32_t * __restrict__ local_ids,
        const int64_t n_pairs, const int64_t n_expert_used, const int64_t ids_nb0, const int64_t ids_nb1) {
    const int64_t pair = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (pair >= n_pairs) {
        return;
    }
    const int64_t t = pair / n_expert_used;
    const int64_t s = pair % n_expert_used;
    const int32_t raw = *(const int32_t *) ((const char *) ids + t*ids_nb1 + s*ids_nb0);
    const int mapped = mmid_range_map_id(raw, range);
    // Sink unowned pairs into local expert 0; the scatter kernel masks the result.
    local_ids[pair] = mapped == INT_MAX ? 0 : mapped;
}

void ggml_cuda_mmid_range_zero_invalid(
        const int32_t * ids, const ggml_cuda_mmid_range range, float * dst,
        const int64_t n_expert_used, const int64_t n_tokens, const int64_t n_out,
        const int64_t ids_nb0, const int64_t ids_nb1, const int64_t dst_nb1, const int64_t dst_nb2, cudaStream_t stream) {
    const int64_t n_pairs = n_expert_used*n_tokens;
    if (n_pairs == 0 || n_out == 0) {
        return;
    }
    GGML_ASSERT(n_pairs <= INT32_MAX);
    mmid_range_pair_kernel<false><<<(unsigned int) n_pairs, 256, 0, stream>>>(
        ids, range, nullptr, dst, (int) n_expert_used, (int) n_tokens, (int) n_out,
        ids_nb0, ids_nb1, dst_nb1, dst_nb2);
}

void ggml_cuda_mmid_range_map_ids(
        const int32_t * ids, const ggml_cuda_mmid_range range, int32_t * local_ids,
        const int64_t n_expert_used, const int64_t n_tokens, const int64_t ids_nb0, const int64_t ids_nb1, cudaStream_t stream) {
    const int64_t n_pairs = n_expert_used*n_tokens;
    if (n_pairs == 0) {
        return;
    }
    const int64_t nblocks = (n_pairs + 255) / 256;
    GGML_ASSERT(nblocks <= INT32_MAX);
    GGML_ASSERT(ids_nb1 % ids_nb0 == 0);
    mmid_range_map_ids_kernel<<<(unsigned int) nblocks, 256, 0, stream>>>(
        ids, range, local_ids, n_pairs, n_expert_used, ids_nb0, ids_nb1);
}

void ggml_cuda_mmid_range_scatter(
        const int32_t * ids, const ggml_cuda_mmid_range range, const float * src, float * dst,
        const int64_t n_expert_used, const int64_t n_tokens, const int64_t n_out,
        const int64_t ids_nb0, const int64_t ids_nb1, const int64_t dst_nb1, const int64_t dst_nb2, cudaStream_t stream) {
    const int64_t n_pairs = n_expert_used*n_tokens;
    if (n_pairs == 0 || n_out == 0) {
        return;
    }
    GGML_ASSERT(n_pairs <= INT32_MAX);
    mmid_range_pair_kernel<true><<<(unsigned int) n_pairs, 256, 0, stream>>>(
        ids, range, src, dst, (int) n_expert_used, (int) n_tokens, (int) n_out,
        ids_nb0, ids_nb1, dst_nb1, dst_nb2);
}
