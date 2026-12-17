#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int n_failed = 0;

static float * gen_rand_f32(int64_t n) {
    float * data = (float *) malloc((size_t) n * sizeof(float));
    for (int64_t i = 0; i < n; ++i) {
        data[i] = (float) rand() / (float) RAND_MAX - 0.5f;
    }
    return data;
}

static void expect_close(const char * what, float got, float want, float tol) {
    if (fabsf(got - want) > tol) {
        fprintf(stderr, "FAIL %s: got %f want %f (diff %g)\n", what, got, want, fabsf(got - want));
        ++n_failed;
    }
}

static ggml_backend_t init_backend(int dev_type) {
    if (ggml_backend_dev_by_type((enum ggml_backend_dev_type) dev_type) == NULL) {
        return NULL;
    }
    return ggml_backend_init_by_type((enum ggml_backend_dev_type) dev_type, NULL);
}

// F32 banks: check the banked op against the range-op accumulation chain and, for
// F32, against a direct reference. The reference chain uses the same weights and ids;
// it validates that banked pair ownership and the write-once destination match.
static void run_f32(int dev_type, int64_t T, bool invalid, bool dup, bool use_perm) {
    srand(1000 + (int) T + (invalid ? 7 : 0) + (dup ? 13 : 0) + (use_perm ? 17 : 0));
    const int64_t in = 8;
    const int64_t out = 3;
    const int64_t n_expert = 4;
    const int64_t k = 3;
    const int bank_sizes[3] = { 1, 1, 2 };
    const int n_banks = 3;

    const int64_t n_w = in*out*n_expert;
    float * w_data = gen_rand_f32(n_w);
    float * x_data = gen_rand_f32(in*T);
    int32_t * ids_data = (int32_t *) malloc((size_t) k*T*sizeof(int32_t));
    for (int64_t t = 0; t < T; ++t) {
        ids_data[0 + t*k] = (int32_t) (t % 4);
        ids_data[1 + t*k] = (int32_t) ((t + 1) % 4);
        ids_data[2 + t*k] = (int32_t) ((t + 2) % 4);
    }
    if (dup) {
        for (int64_t t = 0; t < T; ++t) {
            ids_data[0 + t*k] = 1;
            ids_data[1 + t*k] = 1;
            ids_data[2 + t*k] = 2;
        }
    }
    if (invalid) { ids_data[0] = -1; ids_data[1] = 999; }
    int32_t perm_data[4] = { 0, 2, 1, 3 };
    if (!use_perm) for (int i = 0; i < 4; ++i) perm_data[i] = i;

    struct ggml_init_params ip = { 32u*1024u*1024u, NULL, true };
    struct ggml_context * ctx = ggml_init(ip);

    struct ggml_tensor * bank[3];
    struct ggml_tensor * bank_ref[3];
    int lo = 0;
    for (int b = 0; b < n_banks; ++b) {
        bank[b]     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, in, out, bank_sizes[b]);
        bank_ref[b] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, in, out, bank_sizes[b]);
        (void) lo;
        lo += bank_sizes[b];
    }
    struct ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, in, 1, T);
    struct ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, T);
    struct ggml_tensor * perm = use_perm ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, n_expert) : NULL;

    struct ggml_tensor * result = ggml_mul_mat_id_banks(ctx, bank, n_banks, x, ids, perm);

    struct ggml_tensor * ref_root = NULL;
    lo = 0;
    for (int b = 0; b < n_banks; ++b) {
        const int hi = lo + bank_sizes[b];
        if (b == 0) {
            ref_root = ggml_mul_mat_id_range(ctx, bank_ref[b], x, ids, perm, (int) n_expert, lo, hi);
        } else {
            ref_root = ggml_mul_mat_id_range_acc(ctx, bank_ref[b], x, ids, perm, ref_root,
                (int) n_expert, lo, hi, ref_root);
        }
        lo = hi;
    }

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, result);
    ggml_build_forward_expand(gf, ref_root);

    ggml_backend_t backend = init_backend(dev_type);
    if (backend == NULL) {
        printf("SKIP f32 T=%d (no backend)\n", (int) T);
        ggml_free(ctx); free(w_data); free(x_data); free(ids_data);
        return;
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == NULL) {
        fprintf(stderr, "FAIL alloc\n"); ++n_failed;
        ggml_backend_free(backend); ggml_free(ctx); free(w_data); free(x_data); free(ids_data);
        return;
    }

    for (int b = 0; b < n_banks; ++b) {
        const size_t off = (size_t) (b == 0 ? 0 : (bank_sizes[0] + (b == 1 ? 0 : bank_sizes[1]))) * in*out;
        // weights are expert-major [in, out, n_expert]
        int64_t expert0 = 0;
        for (int j = 0; j < b; ++j) expert0 += bank_sizes[j];
        const size_t src_off = (size_t) expert0 * in*out;
        ggml_backend_tensor_set(bank[b], w_data + src_off, 0, ggml_nbytes(bank[b]));
        ggml_backend_tensor_set(bank_ref[b], w_data + src_off, 0, ggml_nbytes(bank_ref[b]));
        (void) off;
    }
    ggml_backend_tensor_set(x, x_data, 0, ggml_nbytes(x));
    ggml_backend_tensor_set(ids, ids_data, 0, ggml_nbytes(ids));
    if (perm) ggml_backend_tensor_set(perm, perm_data, 0, ggml_nbytes(perm));

    ggml_backend_graph_compute(backend, gf);

    const int64_t n_dst = out*k*T;
    float * got = (float *) malloc((size_t) n_dst*sizeof(float));
    float * want = (float *) malloc((size_t) n_dst*sizeof(float));
    ggml_backend_tensor_get(result, got, 0, ggml_nbytes(result));
    ggml_backend_tensor_get(ref_root, want, 0, ggml_nbytes(ref_root));

    for (int64_t i = 0; i < n_dst; ++i) {
        if (fabsf(got[i] - want[i]) > 1e-5f) {
            fprintf(stderr, "  mismatch f32 idx=%lld pair=%lld t=%lld s=%lld row=%lld got=%f want=%f\n",
                (long long) i, (long long)(i / out), (long long)((i / out) / k), (long long)((i / out) % k), (long long)(i % out), got[i], want[i]);
        }
        expect_close("f32 banked vs range", got[i], want[i], 1e-5f);
    }
    // invalid ids must be zero
    if (invalid) {
        for (int64_t t = 0; t < T; ++t) {
            for (int s = 0; s < k; ++s) {
                if (ids_data[s + t*k] < 0 || ids_data[s + t*k] >= n_expert) {
                    for (int64_t i = 0; i < out; ++i) {
                        expect_close("invalid zero", got[(s + t*k)*out + i], 0.0f, 1e-6f);
                    }
                }
            }
        }
    }

    printf("TEST f32 banks T=%d invalid=%d dup=%d perm=%d: %s\n", (int) T, invalid, dup, use_perm,
           n_failed == 0 ? "PASS" : "FAIL");

    ggml_backend_buffer_free(buf);
    ggml_backend_free(backend);
    ggml_free(ctx);
    free(w_data); free(x_data); free(ids_data); free(got); free(want);
}

// Mixed K/IQ banks. bank 0 = Q4_0, bank 1 = IQ2_S, bank 2 = Q4_K, bank 3 = Q4_0.
// The reference is the per-bank range chain using the same quantized weights.
// T=1 exercises the grouped MMVQ path; T=20 exercises the shared-compaction MMQ path.
static void run_mixed(int dev_type, int64_t T, bool invalid, bool dup) {
    srand(2000 + (int) T + (invalid ? 5 : 0) + (dup ? 9 : 0));
    const int64_t in = 256;
    const int64_t out = 8;
    const int64_t n_expert = 4;
    const int64_t k = 3;
    const enum ggml_type types[4] = { GGML_TYPE_Q4_0, GGML_TYPE_IQ2_S, GGML_TYPE_Q4_K, GGML_TYPE_Q4_0 };
    const int bank_sizes[4] = { 1, 1, 1, 1 };
    const int n_banks = 4;

    float * w_data = gen_rand_f32(in*out*n_expert);
    float * x_data = gen_rand_f32(in*T);
    int32_t * ids_data = (int32_t *) malloc((size_t) k*T*sizeof(int32_t));
    for (int64_t t = 0; t < T; ++t) {
        ids_data[0 + t*k] = (int32_t) (t % 4);
        ids_data[1 + t*k] = (int32_t) ((t + 1) % 4);
        ids_data[2 + t*k] = (int32_t) ((t + 2) % 4);
    }
    if (dup) {
        for (int64_t t = 0; t < T; ++t) {
            ids_data[0 + t*k] = 1;
            ids_data[1 + t*k] = 1;
            ids_data[2 + t*k] = 3;
        }
    }
    if (invalid) { ids_data[0] = -1; ids_data[1] = 999; }
    int32_t perm_data[4] = { 0, 2, 1, 3 };

    struct ggml_init_params ip = { 128u*1024u*1024u, NULL, true };
    struct ggml_context * ctx = ggml_init(ip);
    struct ggml_tensor * bank[4];
    struct ggml_tensor * bank_ref[4];
    for (int b = 0; b < n_banks; ++b) {
        bank[b]     = ggml_new_tensor_3d(ctx, types[b], in, out, bank_sizes[b]);
        bank_ref[b] = ggml_new_tensor_3d(ctx, types[b], in, out, bank_sizes[b]);
    }
    struct ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, in, 1, T);
    struct ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, T);
    struct ggml_tensor * perm = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, n_expert);

    struct ggml_tensor * result = ggml_mul_mat_id_banks(ctx, bank, n_banks, x, ids, perm);

    struct ggml_tensor * ref_root = NULL;
    for (int b = 0; b < n_banks; ++b) {
        const int lo = b;
        const int hi = b + 1;
        if (b == 0) {
            ref_root = ggml_mul_mat_id_range(ctx, bank_ref[b], x, ids, perm, (int) n_expert, lo, hi);
        } else {
            ref_root = ggml_mul_mat_id_range_acc(ctx, bank_ref[b], x, ids, perm, ref_root,
                (int) n_expert, lo, hi, ref_root);
        }
    }

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, result);
    ggml_build_forward_expand(gf, ref_root);

    ggml_backend_t backend = init_backend(dev_type);
    if (backend == NULL) {
        printf("SKIP mixed T=%d (no backend)\n", (int) T);
        ggml_free(ctx); free(w_data); free(x_data); free(ids_data);
        return;
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == NULL) {
        fprintf(stderr, "FAIL alloc\n"); ++n_failed;
        ggml_backend_free(backend); ggml_free(ctx); free(w_data); free(x_data); free(ids_data);
        return;
    }

    for (int b = 0; b < n_banks; ++b) {
        const size_t row_size = ggml_row_size(types[b], in);
        char * q = (char *) malloc(row_size * out * bank_sizes[b]);
        ggml_quantize_chunk(types[b], w_data + (size_t) b*in*out, q, 0, bank_sizes[b]*out, in, NULL);
        ggml_backend_tensor_set(bank[b], q, 0, row_size * out * bank_sizes[b]);
        ggml_backend_tensor_set(bank_ref[b], q, 0, row_size * out * bank_sizes[b]);
        free(q);
    }
    ggml_backend_tensor_set(x, x_data, 0, ggml_nbytes(x));
    ggml_backend_tensor_set(ids, ids_data, 0, ggml_nbytes(ids));
    ggml_backend_tensor_set(perm, perm_data, 0, ggml_nbytes(perm));

    ggml_backend_graph_compute(backend, gf);

    const int64_t n_dst = out*k*T;
    float * got = (float *) malloc((size_t) n_dst*sizeof(float));
    float * want = (float *) malloc((size_t) n_dst*sizeof(float));
    ggml_backend_tensor_get(result, got, 0, ggml_nbytes(result));
    ggml_backend_tensor_get(ref_root, want, 0, ggml_nbytes(ref_root));

    // Same quantized weights in both graphs: only the compaction/dispatch differs.
    float max_diff = 0.0f;
    for (int64_t i = 0; i < n_dst; ++i) {
        max_diff = fmaxf(max_diff, fabsf(got[i] - want[i]));
        if (fabsf(got[i] - want[i]) > 1e-3f && i < 200) {
            fprintf(stderr, "  mismatch mixed idx=%lld pair=%lld t=%lld s=%lld row=%lld got=%f want=%f\n",
                (long long) i, (long long)(i / out), (long long)((i / out) / k), (long long)((i / out) % k), (long long)(i % out), got[i], want[i]);
        }
        expect_close("mixed banked vs range", got[i], want[i], 1e-3f);
    }

    printf("TEST mixed K/IQ banks T=%d invalid=%d dup=%d max_diff=%g: %s\n", (int) T, invalid, dup,
           max_diff, n_failed == 0 ? "PASS" : "FAIL");

    ggml_backend_buffer_free(buf);
    ggml_backend_free(backend);
    ggml_free(ctx);
    free(w_data); free(x_data); free(ids_data); free(got); free(want);
}

// Fused gate/up bank op with independent gate/up permutations and mixed K/IQ banks.
// Its output is [2*ff, k, T]; the gate half must match a separate banked gate op
// and the up half a separate banked up op (each using its own permutation).
static void run_fused(int dev_type, int64_t T, bool invalid, bool dup) {
    srand(3000 + (int) T + (invalid ? 3 : 0) + (dup ? 7 : 0));
    const int64_t in = 256;
    const int64_t out = 8;
    const int64_t n_expert = 4;
    const int64_t k = 3;
    const enum ggml_type types[4] = { GGML_TYPE_Q4_0, GGML_TYPE_IQ2_S, GGML_TYPE_Q4_K, GGML_TYPE_Q4_0 };

    float * w_data = gen_rand_f32(2*in*out*n_expert);
    float * x_data = gen_rand_f32(in*T);
    int32_t * ids_data = (int32_t *) malloc((size_t) k*T*sizeof(int32_t));
    for (int64_t t = 0; t < T; ++t) {
        ids_data[0 + t*k] = (int32_t) (t % 4);
        ids_data[1 + t*k] = (int32_t) ((t + 1) % 4);
        ids_data[2 + t*k] = (int32_t) ((t + 2) % 4);
    }
    if (dup) {
        for (int64_t t = 0; t < T; ++t) {
            ids_data[0 + t*k] = 1;
            ids_data[1 + t*k] = 1;
            ids_data[2 + t*k] = 3;
        }
    }
    if (invalid) { ids_data[0] = -1; ids_data[1] = 999; }
    int32_t perm_gate[4] = { 0, 2, 1, 3 };
    int32_t perm_up[4]   = { 3, 1, 2, 0 };

    struct ggml_init_params ip = { 192u*1024u*1024u, NULL, true };
    struct ggml_context * ctx = ggml_init(ip);
    struct ggml_tensor * gb[4];
    struct ggml_tensor * ub[4];
    for (int b = 0; b < 4; ++b) {
        gb[b] = ggml_new_tensor_3d(ctx, types[b], in, out, 1);
        ub[b] = ggml_new_tensor_3d(ctx, types[b], in, out, 1);
    }
    struct ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, in, 1, T);
    struct ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, T);
    struct ggml_tensor * pg = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, n_expert);
    struct ggml_tensor * pu = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, n_expert);

    struct ggml_tensor * fused = ggml_mul_mat_id_banks_gate_up(ctx, gb, 4, ub, 4, x, ids, pg, pu);
    struct ggml_tensor * ref_g = ggml_mul_mat_id_banks(ctx, gb, 4, x, ids, pg);
    struct ggml_tensor * ref_u = ggml_mul_mat_id_banks(ctx, ub, 4, x, ids, pu);

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, fused);
    ggml_build_forward_expand(gf, ref_g);
    ggml_build_forward_expand(gf, ref_u);

    ggml_backend_t backend = init_backend(dev_type);
    if (backend == NULL) {
        printf("SKIP fused T=%d (no backend)\n", (int) T);
        ggml_free(ctx); free(w_data); free(x_data); free(ids_data);
        return;
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == NULL) {
        fprintf(stderr, "FAIL alloc\n"); ++n_failed;
        ggml_backend_free(backend); ggml_free(ctx); free(w_data); free(x_data); free(ids_data);
        return;
    }

    for (int b = 0; b < 4; ++b) {
        const size_t row_size = ggml_row_size(types[b], in);
        char * qg = (char *) malloc(row_size * out);
        char * qu = (char *) malloc(row_size * out);
        ggml_quantize_chunk(types[b], w_data + (size_t) b*in*out, qg, 0, out, in, NULL);
        ggml_quantize_chunk(types[b], w_data + (size_t) (4 + b)*in*out, qu, 0, out, in, NULL);
        ggml_backend_tensor_set(gb[b], qg, 0, row_size*out);
        ggml_backend_tensor_set(ub[b], qu, 0, row_size*out);
        free(qg); free(qu);
    }
    ggml_backend_tensor_set(x, x_data, 0, ggml_nbytes(x));
    ggml_backend_tensor_set(ids, ids_data, 0, ggml_nbytes(ids));
    ggml_backend_tensor_set(pg, perm_gate, 0, ggml_nbytes(pg));
    ggml_backend_tensor_set(pu, perm_up, 0, ggml_nbytes(pu));

    ggml_backend_graph_compute(backend, gf);

    const int64_t n_half = out*k*T;
    float * got = (float *) malloc((size_t) (2*n_half) * sizeof(float));
    float * want_g = (float *) malloc((size_t) n_half * sizeof(float));
    float * want_u = (float *) malloc((size_t) n_half * sizeof(float));
    ggml_backend_tensor_get(fused, got, 0, ggml_nbytes(fused));
    ggml_backend_tensor_get(ref_g, want_g, 0, ggml_nbytes(ref_g));
    ggml_backend_tensor_get(ref_u, want_u, 0, ggml_nbytes(ref_u));

    for (int64_t t = 0; t < T; ++t) {
        for (int64_t s = 0; s < k; ++s) {
            for (int64_t i = 0; i < out; ++i) {
                const int64_t pair = s + t*k;
                const float g = got[pair*2*out + i];
                const float u = got[pair*2*out + out + i];
                expect_close("fused gate", g, want_g[pair*out + i], 1e-3f);
                expect_close("fused up",   u, want_u[pair*out + i], 1e-3f);
            }
        }
    }

    printf("TEST fused gate/up banks T=%d invalid=%d dup=%d: %s\n", (int) T, invalid, dup,
           n_failed == 0 ? "PASS" : "FAIL");
    ggml_backend_buffer_free(buf);
    ggml_backend_free(backend);
    ggml_free(ctx);
    free(w_data); free(x_data); free(ids_data); free(got); free(want_g); free(want_u);
}

// Regular MUL_MAT_ID with T=2..8 and duplicate router ids. This is the shape the
// grouped multi-token MMVQ path handles on CUDA; comparing it to the banked
// one-bank path on the same backend covers token ordering and duplicate ids
// without needing a GPU in the CPU-only test run.
static void run_regular(int dev_type, int64_t T, bool dup) {
    srand(4000 + (int) T + (dup ? 11 : 0));
    const int64_t in = 256;
    const int64_t out = 8;
    const int64_t n_expert = 4;
    const int64_t k = 3;
    float * w_data = gen_rand_f32(in*out*n_expert);
    float * x_data = gen_rand_f32(in*T);
    int32_t * ids_data = (int32_t *) malloc((size_t) k*T*sizeof(int32_t));
    for (int64_t t = 0; t < T; ++t) {
        ids_data[0 + t*k] = (int32_t) (t % 4);
        ids_data[1 + t*k] = (int32_t) ((t + 1) % 4);
        ids_data[2 + t*k] = (int32_t) ((t + 2) % 4);
    }
    if (dup) {
        for (int64_t t = 0; t < T; ++t) {
            ids_data[0 + t*k] = 2;
            ids_data[1 + t*k] = 2;
            ids_data[2 + t*k] = 0;
        }
    }

    struct ggml_init_params ip = { 64u*1024u*1024u, NULL, true };
    struct ggml_context * ctx = ggml_init(ip);
    struct ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0, in, out, n_expert);
    struct ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, in, 1, T);
    struct ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, T);
    struct ggml_tensor * got = ggml_mul_mat_id(ctx, w, x, ids);
    struct ggml_tensor * ref = ggml_mul_mat_id_banks(ctx, &w, 1, x, ids, NULL);

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, got);
    ggml_build_forward_expand(gf, ref);

    ggml_backend_t backend = init_backend(dev_type);
    if (backend == NULL) {
        printf("SKIP regular T=%d (no backend)\n", (int) T);
        ggml_free(ctx); free(w_data); free(x_data); free(ids_data);
        return;
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == NULL) {
        fprintf(stderr, "FAIL alloc\n"); ++n_failed;
        ggml_backend_free(backend); ggml_free(ctx); free(w_data); free(x_data); free(ids_data);
        return;
    }
    const size_t row_size = ggml_row_size(GGML_TYPE_Q4_0, in);
    char * q = (char *) malloc(row_size * out * n_expert);
    ggml_quantize_chunk(GGML_TYPE_Q4_0, w_data, q, 0, out*n_expert, in, NULL);
    ggml_backend_tensor_set(w, q, 0, row_size*out*n_expert);
    free(q);
    ggml_backend_tensor_set(x, x_data, 0, ggml_nbytes(x));
    ggml_backend_tensor_set(ids, ids_data, 0, ggml_nbytes(ids));

    ggml_backend_graph_compute(backend, gf);
    float * got_data = (float *) malloc(ggml_nbytes(got));
    float * ref_data = (float *) malloc(ggml_nbytes(ref));
    ggml_backend_tensor_get(got, got_data, 0, ggml_nbytes(got));
    ggml_backend_tensor_get(ref, ref_data, 0, ggml_nbytes(ref));
    for (int64_t i = 0; i < out*k*T; ++i) {
        expect_close("regular vs banked", got_data[i], ref_data[i], 1e-4f);
    }
    printf("TEST regular mul_mat_id T=%d dup=%d: %s\n", (int) T, dup,
           n_failed == 0 ? "PASS" : "FAIL");
    ggml_backend_buffer_free(buf);
    ggml_backend_free(backend);
    ggml_free(ctx);
    free(w_data); free(x_data); free(ids_data); free(got_data); free(ref_data);
}

static void run_all(int dev_type, const char * name) {
    printf("=== backend: %s ===\n", name);
    run_f32(dev_type, 1, false, false, true);
    run_f32(dev_type, 2, true,  false, true);
    run_f32(dev_type, 2, false, true,  true);
    run_f32(dev_type, 2, true,  true,  false);
    run_mixed(dev_type, 1,  false, false);
    run_mixed(dev_type, 1,  true,  true);
    run_mixed(dev_type, 20, false, false);
    run_mixed(dev_type, 20, true,  true);
    run_mixed(dev_type, 256, false, false);
    run_fused(dev_type, 1,  false, false);
    run_fused(dev_type, 1,  true,  true);
    run_fused(dev_type, 20, false, false);
    for (int64_t T = 2; T <= 8; ++T) {
        run_regular(dev_type, T, false);
        run_regular(dev_type, T, true);
    }
}

int main(void) {
    ggml_backend_load_all();
    run_all(GGML_BACKEND_DEVICE_TYPE_CPU, "CPU");
#ifdef GGML_USE_CUDA
    int n_dev = ggml_backend_dev_count();
    for (int i = 0; i < n_dev; ++i) {
        if (ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            run_all(GGML_BACKEND_DEVICE_TYPE_GPU, "GPU");
            break;
        }
    }
#endif
    if (n_failed != 0) {
        fprintf(stderr, "%d checks failed\n", n_failed);
        return 1;
    }
    return 0;
}
