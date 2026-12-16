#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int n_failed = 0;

static float * gen_rand_f32(int64_t n) {
    float * data = (float *) malloc((size_t)n * sizeof(float));
    for (int64_t i = 0; i < n; ++i) {
        data[i] = (float) rand() / (float) RAND_MAX - 0.5f;
    }
    return data;
}

static void expect_close(const char * what, float got, float want, float tol) {
    if (fabsf(got - want) > tol) {
        fprintf(stderr, "FAIL %s: got %f want %f\n", what, got, want);
        ++n_failed;
    }
}

// Reference: dst[:, s, t] = as[:, :, slot - lo] @ b[:, s % b_ne1, t]
static void ref_range(
        float * dst, int64_t out, int64_t k, int64_t T,
        const float * as, int64_t in,
        const float * b, int64_t b_ne1,
        const int32_t * ids, const int32_t * perm,
        int n_expert, int lo, int hi, bool write_zeros) {
    const int64_t dst_pair = k;
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t s = 0; s < dst_pair; ++s) {
            const int32_t r = ids[s + t*k];
            float * col = dst + (s + t*dst_pair) * out;
            if (r < 0 || r >= n_expert) {
                if (write_zeros) memset(col, 0, (size_t)out * sizeof(float));
                continue;
            }
            const int32_t slot = perm ? perm[r] : r;
            if (slot < lo || slot >= hi) continue;
            const int64_t local = slot - lo;
            const float * bb = b + (s % b_ne1) * in + t * b_ne1 * in;
            for (int64_t i = 0; i < out; ++i) {
                float acc = 0.0f;
                for (int64_t j = 0; j < in; ++j) {
                    acc += as[local*out*in + i*in + j] * bb[j];
                }
                col[i] = acc;
            }
        }
    }
}

static ggml_backend_t init_backend(int dev_type) {
    if (ggml_backend_dev_by_type((enum ggml_backend_dev_type) dev_type) == NULL) {
        return NULL;
    }
    return ggml_backend_init_by_type((enum ggml_backend_dev_type) dev_type, NULL);
}

static void run_case(int dev_type, bool use_acc, int64_t b_ne1, bool invalid_id, bool use_perm,
                     bool dup_ids = false) {
    srand(1234 + (int) b_ne1 + (use_acc ? 3 : 0) + (invalid_id ? 7 : 0) + (dup_ids ? 11 : 0));

    const int64_t in = 8;
    const int64_t out = 3;
    const int64_t n_expert = 4;
    const int64_t n_local = 2; // slots 1..2
    const int64_t k = 3;
    const int64_t T = 2;

    float * as_data = gen_rand_f32(in * out * n_local);
    float * b_data = gen_rand_f32(in * b_ne1 * T);
    int32_t ids_data[3*2] = { 0, 1, 2, 0, 3, 1 };
    if (use_acc) {
        // keep every valid id inside the two banks [1,2) and [2,3)
        int32_t ids_acc[3*2] = { 2, 1, 1, 1, 2, 2 };
        memcpy(ids_data, ids_acc, sizeof(ids_data));
    }
    if (dup_ids) {
        // the same expert twice inside one token is legal for MUL_MAT_ID and for
        // the range op (a bank may own several of a token's selected experts)
        const int32_t ids_dup[3*2] = { 1, 1, 2, 2, 1, 2 };
        memcpy(ids_data, ids_dup, sizeof(ids_data));
    }
    int32_t perm_data[4] = { 0, 2, 1, 3 }; // inverse: slot -> expert 0,2,1,3
    if (invalid_id) ids_data[0] = -1;
    if (!use_perm) for (int i = 0; i < 4; ++i) perm_data[i] = i;

    const int lo = 1;
    const int hi = 3;

    struct ggml_init_params ip = { 16u*1024u*1024u, NULL, true };
    struct ggml_context * ctx = ggml_init(ip);

    struct ggml_tensor * as = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, in, out, use_acc ? 1 : n_local);
    struct ggml_tensor * as1 = use_acc ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, in, out, 1) : NULL;
    struct ggml_tensor * b  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, in, b_ne1, T);
    struct ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, T);
    struct ggml_tensor * perm = use_perm ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, n_expert) : NULL;

    struct ggml_tensor * root;
    struct ggml_tensor * result;
    if (!use_acc) {
        root = NULL;
        result = ggml_mul_mat_id_range(ctx, as, b, ids, perm, (int)n_expert, lo, hi);
    } else {
        root = ggml_mul_mat_id_range(ctx, as, b, ids, perm, (int)n_expert, 1, 2);
        result = ggml_mul_mat_id_range_acc(ctx, as1, b, ids, perm, root, (int)n_expert, 2, 3, root);
    }

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    if (root) ggml_build_forward_expand(gf, root);
    ggml_build_forward_expand(gf, result);

    ggml_backend_t backend = init_backend(dev_type);
    if (backend == NULL) {
        printf("SKIP %s b_ne1=%d invalid=%d perm=%d dup=%d (no backend)\n", use_acc ? "acc" : "single",
               (int) b_ne1, invalid_id, use_perm, dup_ids);
        ggml_free(ctx);
        free(as_data); free(b_data);
        return;
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == NULL) {
        fprintf(stderr, "FAIL alloc\n");
        ++n_failed;
        ggml_backend_free(backend);
        ggml_free(ctx);
        free(as_data); free(b_data);
        return;
    }

    ggml_backend_tensor_set(as, as_data, 0, ggml_nbytes(as));
    if (as1) ggml_backend_tensor_set(as1, as_data + in*out, 0, ggml_nbytes(as1));
    ggml_backend_tensor_set(b, b_data, 0, ggml_nbytes(b));
    ggml_backend_tensor_set(ids, ids_data, 0, ggml_nbytes(ids));
    if (perm) ggml_backend_tensor_set(perm, perm_data, 0, ggml_nbytes(perm));

    const int64_t n_dst = out * k * T;
    float * got = (float *) malloc((size_t)n_dst * sizeof(float));
    float * want = (float *) malloc((size_t)n_dst * sizeof(float));
    if (!use_acc) {
        // sentinel: pairs outside this bank must stay untouched
        for (int64_t i = 0; i < n_dst; ++i) got[i] = 12345.0f;
        ggml_backend_tensor_set(result, got, 0, ggml_nbytes(result));
        memset(want, 0x7f, (size_t)n_dst * sizeof(float)); // untouched sentinel is not compared
        ref_range(want, out, k, T, as_data, in, b_data, b_ne1, ids_data,
                  use_perm ? perm_data : NULL, (int)n_expert, lo, hi, true);
        // compare only pairs owned by this bank or invalid
        ggml_backend_graph_compute(backend, gf);
        ggml_backend_tensor_get(result, got, 0, ggml_nbytes(result));
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t s = 0; s < k; ++s) {
                const int32_t r = ids_data[s + t*k];
                const int32_t slot = r < 0 || r >= n_expert ? -1 : (use_perm ? perm_data[r] : r);
                const bool owned = (r < 0 || r >= n_expert) || (slot >= lo && slot < hi);
                if (!owned) {
                    expect_close("untouched", got[(s + t*k)*out], 12345.0f, 1e-6f);
                    continue;
                }
                for (int64_t i = 0; i < out; ++i) {
                    expect_close("range", got[(s + t*k)*out + i], want[(s + t*k)*out + i], 1e-5f);
                }
            }
        }
    } else {
        for (int64_t i = 0; i < n_dst; ++i) got[i] = -777.0f;
        ggml_backend_tensor_set(root, got, 0, ggml_nbytes(root));
        memset(want, 0, (size_t)n_dst * sizeof(float));
        // bank 0 writes slots [0,1), bank 1 writes [1,2); union covers all valid slots
        ref_range(want, out, k, T, as_data, in, b_data, b_ne1, ids_data,
                  use_perm ? perm_data : NULL, (int)n_expert, 1, 2, true);
        ref_range(want, out, k, T, as_data + in*out, in, b_data, b_ne1, ids_data,
                  use_perm ? perm_data : NULL, (int)n_expert, 2, 3, false);
        ggml_backend_graph_compute(backend, gf);
        ggml_backend_tensor_get(root, got, 0, ggml_nbytes(root));
        for (int64_t i = 0; i < n_dst; ++i) expect_close("acc-root", got[i], want[i], 1e-5f);
        ggml_backend_tensor_get(result, got, 0, ggml_nbytes(result));
        for (int64_t i = 0; i < n_dst; ++i) expect_close("acc-view", got[i], want[i], 1e-5f);
    }

    printf("TEST %s b_ne1=%d invalid=%d perm=%d dup=%d: %s\n", use_acc ? "acc" : "single",
           (int) b_ne1, invalid_id, use_perm, dup_ids, n_failed == 0 ? "PASS" : "FAIL");

    ggml_backend_buffer_free(buf);
    ggml_backend_free(backend);
    ggml_free(ctx);
    free(as_data); free(b_data); free(got); free(want);
}

// Quantized bank smoke test: exercises the range-aware MMQ path on CUDA. The
// reference uses the dequantized weights, so it validates the id mapping and the
// bank/perm contract rather than the quantization error of the bank itself.
static void run_case_quant(int dev_type, bool use_acc, int64_t T, bool invalid_id) {
    srand(4321 + (int) T + (use_acc ? 5 : 0) + (invalid_id ? 11 : 0));

    const int64_t in = 64;
    const int64_t out = 32;
    const int64_t n_expert = 4;
    const int64_t n_local = 2;
    const int64_t k = 3;
    const int lo = 1;
    const int hi = 3;
    const enum ggml_type bank_type = GGML_TYPE_Q4_0;

    const size_t row_size = ggml_row_size(bank_type, in);
    const size_t ts = ggml_type_size(bank_type);
    const size_t bs = ggml_blck_size(bank_type);
    const struct ggml_type_traits * tt = ggml_get_type_traits(bank_type);

    float * as_data = gen_rand_f32(in * out * n_local);
    float * b_data = gen_rand_f32(in * T);
    int32_t ids_data[3*20];
    int32_t perm_data[4] = { 0, 2, 1, 3 };
    if (use_acc) {
        // The union of [1,2) and [2,3) must cover every valid mapped slot.
        for (int64_t t = 0; t < T; ++t) {
            ids_data[0 + t*k] = 2;
            ids_data[1 + t*k] = 1;
            ids_data[2 + t*k] = (int32_t) (2 - (t % 2));
        }
    } else {
        for (int64_t t = 0; t < T; ++t) {
            ids_data[0 + t*k] = (int32_t) (t % 4);
            ids_data[1 + t*k] = (int32_t) ((t + 1) % 4);
            ids_data[2 + t*k] = (int32_t) ((t + 2) % 4);
        }
    }
    if (invalid_id) ids_data[0] = -1;

    char * as_q = (char *) malloc(row_size * out * n_local);
    ggml_quantize_chunk(bank_type, as_data, as_q, 0, n_local * out, in, NULL);

    float * as_ref = (float *) malloc((size_t)in * out * n_local * sizeof(float));
    for (int64_t r = 0; r < n_local * out; ++r) {
        for (int64_t i0 = 0; i0 < in; i0 += bs) {
            tt->to_float(as_q + r*row_size + (i0/bs)*ts, as_ref + r*in + i0, bs);
        }
    }

    struct ggml_init_params ip = { 16u*1024u*1024u, NULL, true };
    struct ggml_context * ctx = ggml_init(ip);

    struct ggml_tensor * as = ggml_new_tensor_3d(ctx, bank_type, in, out, use_acc ? 1 : n_local);
    struct ggml_tensor * as1 = use_acc ? ggml_new_tensor_3d(ctx, bank_type, in, out, 1) : NULL;
    struct ggml_tensor * b  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, in, 1, T);
    struct ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, T);
    struct ggml_tensor * perm = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, n_expert);

    struct ggml_tensor * root;
    struct ggml_tensor * result;
    if (!use_acc) {
        root = NULL;
        result = ggml_mul_mat_id_range(ctx, as, b, ids, perm, (int)n_expert, lo, hi);
    } else {
        root = ggml_mul_mat_id_range(ctx, as, b, ids, perm, (int)n_expert, 1, 2);
        result = ggml_mul_mat_id_range_acc(ctx, as1, b, ids, perm, root, (int)n_expert, 2, 3, root);
    }

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    if (root) ggml_build_forward_expand(gf, root);
    ggml_build_forward_expand(gf, result);

    ggml_backend_t backend = init_backend(dev_type);
    if (backend == NULL) {
        printf("SKIP quant %s T=%d invalid=%d (no backend)\n", use_acc ? "acc" : "single", (int) T, invalid_id);
        ggml_free(ctx);
        free(as_data); free(b_data); free(as_q); free(as_ref);
        return;
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == NULL) {
        fprintf(stderr, "FAIL alloc\n");
        ++n_failed;
        ggml_backend_free(backend);
        ggml_free(ctx);
        free(as_data); free(b_data); free(as_q); free(as_ref);
        return;
    }

    ggml_backend_tensor_set(as, as_q, 0, row_size * out * (use_acc ? 1 : n_local));
    if (as1) ggml_backend_tensor_set(as1, as_q + row_size * out, 0, row_size * out);
    ggml_backend_tensor_set(b, b_data, 0, ggml_nbytes(b));
    ggml_backend_tensor_set(ids, ids_data, 0, ggml_nbytes(ids));
    ggml_backend_tensor_set(perm, perm_data, 0, ggml_nbytes(perm));

    const int64_t n_dst = out * k * T;
    float * got = (float *) malloc((size_t)n_dst * sizeof(float));
    float * want = (float *) malloc((size_t)n_dst * sizeof(float));
    const float tol = 2e-2f;

    if (!use_acc) {
        for (int64_t i = 0; i < n_dst; ++i) got[i] = 12345.0f;
        ggml_backend_tensor_set(result, got, 0, ggml_nbytes(result));
        memset(want, 0, (size_t)n_dst * sizeof(float));
        ref_range(want, out, k, T, as_ref, in, b_data, 1, ids_data, perm_data, (int)n_expert, lo, hi, true);
        ggml_backend_graph_compute(backend, gf);
        ggml_backend_tensor_get(result, got, 0, ggml_nbytes(result));
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t s = 0; s < k; ++s) {
                const int32_t r = ids_data[s + t*k];
                const int32_t slot = r < 0 || r >= n_expert ? -1 : perm_data[r];
                const bool owned = (r < 0 || r >= n_expert) || (slot >= lo && slot < hi);
                if (!owned) {
                    expect_close("quant-untouched", got[(s + t*k)*out], 12345.0f, 1e-6f);
                    continue;
                }
                for (int64_t i = 0; i < out; ++i) {
                    expect_close("quant-range", got[(s + t*k)*out + i], want[(s + t*k)*out + i], tol);
                }
            }
        }
    } else {
        for (int64_t i = 0; i < n_dst; ++i) got[i] = -777.0f;
        ggml_backend_tensor_set(root, got, 0, ggml_nbytes(root));
        memset(want, 0, (size_t)n_dst * sizeof(float));
        ref_range(want, out, k, T, as_ref, in, b_data, 1, ids_data, perm_data, (int)n_expert, 1, 2, true);
        ref_range(want, out, k, T, as_ref + in*out, in, b_data, 1, ids_data, perm_data, (int)n_expert, 2, 3, false);
        ggml_backend_graph_compute(backend, gf);
        ggml_backend_tensor_get(root, got, 0, ggml_nbytes(root));
        for (int64_t i = 0; i < n_dst; ++i) expect_close("quant-acc-root", got[i], want[i], tol);
        ggml_backend_tensor_get(result, got, 0, ggml_nbytes(result));
        for (int64_t i = 0; i < n_dst; ++i) expect_close("quant-acc-view", got[i], want[i], tol);
    }

    printf("TEST quant %s T=%d invalid=%d: %s\n", use_acc ? "acc" : "single", (int) T, invalid_id,
           n_failed == 0 ? "PASS" : "FAIL");

    ggml_backend_buffer_free(buf);
    ggml_backend_free(backend);
    ggml_free(ctx);
    free(as_data); free(b_data); free(as_q); free(as_ref); free(got); free(want);
}

static void run_all(int dev_type, const char * name) {
    printf("=== backend: %s ===\n", name);
    run_case(dev_type, false, 1, false, false);
    run_case(dev_type, false, 1, false, true);
    run_case(dev_type, false, 1, true,  true);
    run_case(dev_type, false, 3, true,  true);
    run_case(dev_type, true,  1, false, true);
    run_case(dev_type, true,  3, true,  true);
    run_case_quant(dev_type, false, 3,  true);
    run_case_quant(dev_type, false, 20, false);
    run_case_quant(dev_type, true,  3,  true);
    // duplicate expert inside one token: the CUDA host-sort fallback and the
    // fallback's unowned-pair sink must both keep one destination per pair
    run_case(dev_type, false, 1, false, true, true);
    run_case(dev_type, true,  1, false, true, true);
    run_case(dev_type, false, 3, false, true, true);
}

int main(void) {
    ggml_backend_load_all();

    run_all(GGML_BACKEND_DEVICE_TYPE_CPU, "CPU");
    if (ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) != NULL) {
        run_all(GGML_BACKEND_DEVICE_TYPE_GPU, "GPU");
    } else {
        printf("SKIP GPU backend (not available)\n");
    }

    return n_failed == 0 ? 0 : 1;
}
