#include "sparse_cuda_engine.h"
#include "safetensors_loader.hpp"

#include <cblas.h>
#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

extern "C" void openblas_set_num_threads(int num_threads);

namespace {

static inline double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static inline __m256 avx2_exp_ps(__m256 x) {
    const __m256 max_val = _mm256_set1_ps(88.3762626647949f);
    const __m256 min_val = _mm256_set1_ps(-87.3365447505531f);
    x = _mm256_min_ps(max_val, _mm256_max_ps(min_val, x));

    const __m256 log2ef = _mm256_set1_ps(1.44269504088896341f);
    const __m256 half = _mm256_set1_ps(0.5f);
    __m256 fx = _mm256_floor_ps(_mm256_fmadd_ps(x, log2ef, half));

    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    x = _mm256_fnmadd_ps(fx, ln2_hi, x);
    x = _mm256_fnmadd_ps(fx, ln2_lo, x);

    const __m256 c0 = _mm256_set1_ps(1.9875691500e-4f);
    const __m256 c1 = _mm256_set1_ps(1.3981999507e-3f);
    const __m256 c2 = _mm256_set1_ps(8.3334519073e-3f);
    const __m256 c3 = _mm256_set1_ps(4.1665795894e-2f);
    const __m256 c4 = _mm256_set1_ps(1.6666665459e-1f);
    const __m256 c5 = _mm256_set1_ps(5.0000001201e-1f);
    const __m256 one = _mm256_set1_ps(1.0f);

    __m256 y = c0;
    y = _mm256_fmadd_ps(y, x, c1);
    y = _mm256_fmadd_ps(y, x, c2);
    y = _mm256_fmadd_ps(y, x, c3);
    y = _mm256_fmadd_ps(y, x, c4);
    y = _mm256_fmadd_ps(y, x, c5);
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), _mm256_add_ps(x, one));

    __m256i emm0 = _mm256_add_epi32(_mm256_cvttps_epi32(fx), _mm256_set1_epi32(0x7f));
    __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(emm0, 23));
    return _mm256_mul_ps(y, pow2n);
}

static inline __m256 avx2_gelu_exact_ps(__m256 x) {
    const __m256 inv_sqrt2 = _mm256_set1_ps(0.7071067811865475f);
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 p = _mm256_set1_ps(0.3275911f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 a1 = _mm256_set1_ps(0.254829592f);
    const __m256 a2 = _mm256_set1_ps(-0.284496736f);
    const __m256 a3 = _mm256_set1_ps(1.421413741f);
    const __m256 a4 = _mm256_set1_ps(-1.453152027f);
    const __m256 a5 = _mm256_set1_ps(1.061405429f);

    __m256 z = _mm256_mul_ps(x, inv_sqrt2);
    __m256 abs_z = _mm256_andnot_ps(sign_mask, z);
    __m256 sign_z = _mm256_and_ps(sign_mask, z);

    __m256 t = _mm256_div_ps(one, _mm256_fmadd_ps(p, abs_z, one));
    __m256 poly = a5;
    poly = _mm256_fmadd_ps(poly, t, a4);
    poly = _mm256_fmadd_ps(poly, t, a3);
    poly = _mm256_fmadd_ps(poly, t, a2);
    poly = _mm256_fmadd_ps(poly, t, a1);
    poly = _mm256_mul_ps(poly, t);

    __m256 neg_z2 = _mm256_mul_ps(_mm256_xor_ps(abs_z, sign_mask), abs_z);
    __m256 ex = avx2_exp_ps(neg_z2);
    __m256 erf_abs = _mm256_fnmadd_ps(poly, ex, one);
    __m256 erf_z = _mm256_or_ps(erf_abs, sign_z);
    return _mm256_mul_ps(_mm256_mul_ps(half, x), _mm256_add_ps(one, erf_z));
}

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static inline void layernorm_row_avx2(float* out, const float* in, const float* gamma, const float* beta, int H, float eps) {
    __m256 sum_v = _mm256_setzero_ps();
    for (int i = 0; i < H; i += 8) sum_v = _mm256_add_ps(sum_v, _mm256_loadu_ps(in + i));
    float mean = hsum256_ps(sum_v) / static_cast<float>(H);
    __m256 mean_v = _mm256_set1_ps(mean);
    __m256 var_v = _mm256_setzero_ps();
    for (int i = 0; i < H; i += 8) {
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(in + i), mean_v);
        var_v = _mm256_fmadd_ps(d, d, var_v);
    }
    float inv_std = 1.0f / std::sqrt(hsum256_ps(var_v) / static_cast<float>(H) + eps);
    __m256 inv_v = _mm256_set1_ps(inv_std);
    for (int i = 0; i < H; i += 8) {
        __m256 x = _mm256_sub_ps(_mm256_loadu_ps(in + i), mean_v);
        __m256 norm = _mm256_mul_ps(x, inv_v);
        _mm256_storeu_ps(out + i, _mm256_fmadd_ps(norm, _mm256_loadu_ps(gamma + i), _mm256_loadu_ps(beta + i)));
    }
}

enum EpilogueMode {
    EPILOGUE_NONE = 0,
    EPILOGUE_BIAS = 1,
    EPILOGUE_BIAS_GELU = 2,
    EPILOGUE_BIAS_RESIDUAL = 3,
};

// ---------------- Packed FP16 (F16C+FMA 6x16) ----------------
static void pack_f32_to_f16_16xK(const float* W, int N, int K, std::vector<uint16_t>& out, int& N16_out) {
    N16_out = ((N + 15) / 16) * 16;
    const int nb = N16_out / 16;
    out.assign(static_cast<size_t>(nb) * K * 16, 0);
    for (int p = 0; p < nb; ++p) {
        uint16_t* dst = out.data() + static_cast<size_t>(p) * K * 16;
        for (int k = 0; k < K; ++k) {
            for (int j = 0; j < 16; ++j) {
                int n = p * 16 + j;
                if (n < N) dst[k * 16 + j] = _cvtss_sh(W[static_cast<size_t>(n) * K + k], _MM_FROUND_TO_NEAREST_INT);
            }
        }
    }
}

static inline void gemm_f16w_f32a_6x16_team(
    int M, int N, int N16, int K,
    const float* A, int lda,
    const uint16_t* B_pack,
    const float* bias,
    const float* residual,
    float* C, int ldc,
    EpilogueMode epilogue
) {
    const int nb = N16 / 16;
    #pragma omp for schedule(static)
    for (int np = 0; np < nb; ++np) {
        const uint16_t* bp_base = B_pack + static_cast<size_t>(np) * K * 16;
        const int col = np * 16;
        const __m256 b_bias0 = bias ? _mm256_loadu_ps(bias + col + 0) : _mm256_setzero_ps();
        const __m256 b_bias1 = bias ? _mm256_loadu_ps(bias + col + 8) : _mm256_setzero_ps();
        const int valid = std::min(16, N - col);

        for (int m0 = 0; m0 < M; m0 += 6) {
            const int mr = std::min(6, M - m0);
            const float* a0 = A + static_cast<size_t>(m0 + 0) * lda;
            const float* a1 = (mr > 1) ? A + static_cast<size_t>(m0 + 1) * lda : a0;
            const float* a2 = (mr > 2) ? A + static_cast<size_t>(m0 + 2) * lda : a0;
            const float* a3 = (mr > 3) ? A + static_cast<size_t>(m0 + 3) * lda : a0;
            const float* a4 = (mr > 4) ? A + static_cast<size_t>(m0 + 4) * lda : a0;
            const float* a5 = (mr > 5) ? A + static_cast<size_t>(m0 + 5) * lda : a0;

            __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
            __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
            __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
            __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
            __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
            __m256 c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();

            const uint16_t* bp = bp_base;
            for (int k = 0; k < K; ++k) {
                __m256 b0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 0)));
                __m256 b1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 8)));
                bp += 16;

                __m256 va0 = _mm256_broadcast_ss(a0 + k);
                c00 = _mm256_fmadd_ps(va0, b0, c00); c01 = _mm256_fmadd_ps(va0, b1, c01);
                __m256 va1 = _mm256_broadcast_ss(a1 + k);
                c10 = _mm256_fmadd_ps(va1, b0, c10); c11 = _mm256_fmadd_ps(va1, b1, c11);
                __m256 va2 = _mm256_broadcast_ss(a2 + k);
                c20 = _mm256_fmadd_ps(va2, b0, c20); c21 = _mm256_fmadd_ps(va2, b1, c21);
                __m256 va3 = _mm256_broadcast_ss(a3 + k);
                c30 = _mm256_fmadd_ps(va3, b0, c30); c31 = _mm256_fmadd_ps(va3, b1, c31);
                __m256 va4 = _mm256_broadcast_ss(a4 + k);
                c40 = _mm256_fmadd_ps(va4, b0, c40); c41 = _mm256_fmadd_ps(va4, b1, c41);
                __m256 va5 = _mm256_broadcast_ss(a5 + k);
                c50 = _mm256_fmadd_ps(va5, b0, c50); c51 = _mm256_fmadd_ps(va5, b1, c51);
            }

            __m256* rows0[6] = {&c00, &c10, &c20, &c30, &c40, &c50};
            __m256* rows1[6] = {&c01, &c11, &c21, &c31, &c41, &c51};
            for (int r = 0; r < mr; ++r) {
                __m256 v0 = *rows0[r], v1 = *rows1[r];
                if (epilogue == EPILOGUE_BIAS) {
                    v0 = _mm256_add_ps(v0, b_bias0);
                    v1 = _mm256_add_ps(v1, b_bias1);
                } else if (epilogue == EPILOGUE_BIAS_GELU) {
                    v0 = avx2_gelu_exact_ps(_mm256_add_ps(v0, b_bias0));
                    v1 = avx2_gelu_exact_ps(_mm256_add_ps(v1, b_bias1));
                } else if (epilogue == EPILOGUE_BIAS_RESIDUAL) {
                    const float* res = residual + static_cast<size_t>(m0 + r) * ldc + col;
                    v0 = _mm256_add_ps(_mm256_add_ps(v0, b_bias0), _mm256_loadu_ps(res + 0));
                    v1 = _mm256_add_ps(_mm256_add_ps(v1, b_bias1), _mm256_loadu_ps(res + 8));
                }
                if (valid == 16) {
                    _mm256_storeu_ps(C + static_cast<size_t>(m0 + r) * ldc + col + 0, v0);
                    _mm256_storeu_ps(C + static_cast<size_t>(m0 + r) * ldc + col + 8, v1);
                } else {
                    alignas(32) float tmp[16];
                    _mm256_store_ps(tmp + 0, v0);
                    _mm256_store_ps(tmp + 8, v1);
                    for (int j = 0; j < valid; ++j) C[static_cast<size_t>(m0 + r) * ldc + col + j] = tmp[j];
                }
            }
        }
    }
}

// ---------------- Packed INT8 (U7 maddubs 4x24 & A13W8 maddwd 4x24) ----------------
struct Int8MatrixPack {
    int N = 0;
    int N24 = 0;
    int K = 0;
    std::vector<int8_t> packed;  // [N24/24, K/4, 96] (U7) or [N24/24, K/2, 48] (A13W8)
    std::vector<float> scale_w;  // [N24]
    std::vector<float> w_sum;    // [N24] (U7 only)
};

static void pack_f32_to_i8_24xK_4k(const float* W, int N, int K, Int8MatrixPack& out) {
    out.N = N; out.K = K; out.N24 = ((N + 23) / 24) * 24;
    const int nb = out.N24 / 24, kb = K / 4;
    out.packed.assign(static_cast<size_t>(nb) * kb * 96, 0);
    out.scale_w.assign(out.N24, 0.0f);
    out.w_sum.assign(out.N24, 0.0f);

    #pragma omp parallel for schedule(static)
    for (int n = 0; n < N; ++n) {
        const float* row = W + static_cast<size_t>(n) * K;
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(row[k]));
        float sw = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        float inv_sw = 1.0f / sw;
        int np = n / 24, j = n % 24, grp = j >> 3, c = j & 7;
        int32_t sum_q = 0;
        for (int k = 0; k < K; ++k) {
            int q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(row[k] * inv_sw))));
            sum_q += q;
            out.packed[(static_cast<size_t>(np) * kb + (k >> 2)) * 96 + grp * 32 + c * 4 + (k & 3)] = static_cast<int8_t>(q);
        }
        out.scale_w[n] = sw;
        out.w_sum[n] = sw * static_cast<float>(sum_q);
    }
}

// Pack [N24/24, K/2, 48] (each 16B = 8 cols x 2 K interleaved for _mm256_cvtepi8_epi16 + _mm256_madd_epi16)
static void pack_f32_to_i8_24xK_2k(const float* W, int N, int K, Int8MatrixPack& out) {
    out.N = N; out.K = K; out.N24 = ((N + 23) / 24) * 24;
    const int nb = out.N24 / 24, kb = K / 2;
    out.packed.assign(static_cast<size_t>(nb) * kb * 48, 0);
    out.scale_w.assign(out.N24, 0.0f);

    #pragma omp parallel for schedule(static)
    for (int n = 0; n < N; ++n) {
        const float* row = W + static_cast<size_t>(n) * K;
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(row[k]));
        float sw = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        float inv_sw = 1.0f / sw;
        int np = n / 24, j = n % 24, grp = j >> 3, c = j & 7;
        for (int k = 0; k < K; ++k) {
            int q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(row[k] * inv_sw))));
            out.packed[(static_cast<size_t>(np) * kb + (k >> 1)) * 48 + grp * 16 + c * 2 + (k & 1)] = static_cast<int8_t>(q);
        }
        out.scale_w[n] = sw;
    }
}

static inline void quantize_rows_u7_team(
    const float* X, int M, int K,
    uint8_t* out_u8, float* out_delta, float* out_xmin
) {
    #pragma omp for schedule(static)
    for (int m = 0; m < M; ++m) {
        const float* row = X + static_cast<size_t>(m) * K;
        __m256 vmin = _mm256_set1_ps(1e30f), vmax = _mm256_set1_ps(-1e30f);
        for (int k = 0; k < K; k += 8) {
            __m256 v = _mm256_loadu_ps(row + k);
            vmin = _mm256_min_ps(vmin, v);
            vmax = _mm256_max_ps(vmax, v);
        }
        alignas(32) float tmin[8], tmax[8];
        _mm256_store_ps(tmin, vmin);
        _mm256_store_ps(tmax, vmax);
        float xmin = tmin[0], xmax = tmax[0];
        for (int i = 1; i < 8; ++i) {
            if (tmin[i] < xmin) xmin = tmin[i];
            if (tmax[i] > xmax) xmax = tmax[i];
        }
        float range = std::max(xmax - xmin, 1e-12f);
        out_delta[m] = range / 127.0f;
        out_xmin[m] = xmin;

        const __m256 v_xmin = _mm256_set1_ps(xmin);
        const __m256 v_inv = _mm256_set1_ps(127.0f / range);
        const __m256i v_zero = _mm256_setzero_si256();
        const __m256i v_127 = _mm256_set1_epi32(127);
        uint8_t* dst = out_u8 + static_cast<size_t>(m) * K;

        for (int k = 0; k < K; k += 32) {
            __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(row + k + 0), v_xmin), v_inv));
            __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(row + k + 8), v_xmin), v_inv));
            __m256i q2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(row + k + 16), v_xmin), v_inv));
            __m256i q3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(row + k + 24), v_xmin), v_inv));

            q0 = _mm256_min_epi32(v_127, _mm256_max_epi32(v_zero, q0));
            q1 = _mm256_min_epi32(v_127, _mm256_max_epi32(v_zero, q1));
            q2 = _mm256_min_epi32(v_127, _mm256_max_epi32(v_zero, q2));
            q3 = _mm256_min_epi32(v_127, _mm256_max_epi32(v_zero, q3));

            __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
            __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xD8);
            __m256i u = _mm256_permute4x64_epi64(_mm256_packus_epi16(p01, p23), 0xD8);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k), u);
        }
    }
}

// Per-token symmetric quantization into int16 [-4095, 4095] (13-bit activation, guaranteed int32 safe for K<=3072)
static inline void quantize_rows_a13_team(
    const float* X, int M, int K,
    int16_t* out_s16, float* out_delta
) {
    #pragma omp for schedule(static)
    for (int m = 0; m < M; ++m) {
        const float* row = X + static_cast<size_t>(m) * K;
        const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
        __m256 vmax = _mm256_setzero_ps();
        for (int k = 0; k < K; k += 8) {
            vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(row + k), abs_mask));
        }
        alignas(32) float tmax[8];
        _mm256_store_ps(tmax, vmax);
        float amax = tmax[0];
        for (int i = 1; i < 8; ++i) amax = std::max(amax, tmax[i]);
        amax = std::max(amax, 1e-12f);
        out_delta[m] = amax / 4095.0f;

        const __m256 v_inv = _mm256_set1_ps(4095.0f / amax);
        const __m256i v_lo = _mm256_set1_epi32(-4095);
        const __m256i v_hi = _mm256_set1_epi32(4095);
        int16_t* dst = out_s16 + static_cast<size_t>(m) * K;

        for (int k = 0; k < K; k += 16) {
            __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(row + k + 0), v_inv));
            __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(row + k + 8), v_inv));
            q0 = _mm256_min_epi32(v_hi, _mm256_max_epi32(v_lo, q0));
            q1 = _mm256_min_epi32(v_hi, _mm256_max_epi32(v_lo, q1));
            __m256i p = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + k), p);
        }
    }
}

static inline void gemm_u7_i8_maddubs_4x24_team(
    int M, int N, int K,
    const uint8_t* A_u8, const float* A_delta, const float* A_xmin,
    const Int8MatrixPack& W, const float* bias, const float* residual,
    float* C, int ldc, EpilogueMode epilogue
) {
    const int nb = W.N24 / 24, kb = K / 4;
    const __m256i ones16 = _mm256_set1_epi16(1);

    #pragma omp for schedule(static)
    for (int np = 0; np < nb; ++np) {
        const int8_t* bp_base = W.packed.data() + static_cast<size_t>(np) * kb * 96;
        const int col = np * 24;
        const __m256 sw0 = _mm256_loadu_ps(W.scale_w.data() + col + 0);
        const __m256 sw1 = _mm256_loadu_ps(W.scale_w.data() + col + 8);
        const __m256 sw2 = _mm256_loadu_ps(W.scale_w.data() + col + 16);
        const __m256 ws0 = _mm256_loadu_ps(W.w_sum.data() + col + 0);
        const __m256 ws1 = _mm256_loadu_ps(W.w_sum.data() + col + 8);
        const __m256 ws2 = _mm256_loadu_ps(W.w_sum.data() + col + 16);
        const __m256 b0_v = bias ? _mm256_loadu_ps(bias + col + 0) : _mm256_setzero_ps();
        const __m256 b1_v = bias ? _mm256_loadu_ps(bias + col + 8) : _mm256_setzero_ps();
        const __m256 b2_v = bias ? _mm256_loadu_ps(bias + col + 16) : _mm256_setzero_ps();
        const int valid = std::min(24, N - col);

        for (int m0 = 0; m0 < M; m0 += 4) {
            const int mr = std::min(4, M - m0);
            const int32_t* a0 = reinterpret_cast<const int32_t*>(A_u8 + static_cast<size_t>(m0 + 0) * K);
            const int32_t* a1 = (mr > 1) ? reinterpret_cast<const int32_t*>(A_u8 + static_cast<size_t>(m0 + 1) * K) : a0;
            const int32_t* a2 = (mr > 2) ? reinterpret_cast<const int32_t*>(A_u8 + static_cast<size_t>(m0 + 2) * K) : a0;
            const int32_t* a3 = (mr > 3) ? reinterpret_cast<const int32_t*>(A_u8 + static_cast<size_t>(m0 + 3) * K) : a0;

            __m256i acc00 = _mm256_setzero_si256(), acc01 = _mm256_setzero_si256(), acc02 = _mm256_setzero_si256();
            __m256i acc10 = _mm256_setzero_si256(), acc11 = _mm256_setzero_si256(), acc12 = _mm256_setzero_si256();
            __m256i acc20 = _mm256_setzero_si256(), acc21 = _mm256_setzero_si256(), acc22 = _mm256_setzero_si256();
            __m256i acc30 = _mm256_setzero_si256(), acc31 = _mm256_setzero_si256(), acc32 = _mm256_setzero_si256();

            const int8_t* bp = bp_base;
            for (int k = 0; k < kb; ++k) {
                __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 0));
                __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 32));
                __m256i w2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 64));
                bp += 96;

                __m256i v0 = _mm256_set1_epi32(a0[k]);
                __m256i v1 = _mm256_set1_epi32(a1[k]);
                __m256i v2 = _mm256_set1_epi32(a2[k]);
                __m256i v3 = _mm256_set1_epi32(a3[k]);

                acc00 = _mm256_add_epi32(acc00, _mm256_madd_epi16(_mm256_maddubs_epi16(v0, w0), ones16));
                acc01 = _mm256_add_epi32(acc01, _mm256_madd_epi16(_mm256_maddubs_epi16(v0, w1), ones16));
                acc02 = _mm256_add_epi32(acc02, _mm256_madd_epi16(_mm256_maddubs_epi16(v0, w2), ones16));
                acc10 = _mm256_add_epi32(acc10, _mm256_madd_epi16(_mm256_maddubs_epi16(v1, w0), ones16));
                acc11 = _mm256_add_epi32(acc11, _mm256_madd_epi16(_mm256_maddubs_epi16(v1, w1), ones16));
                acc12 = _mm256_add_epi32(acc12, _mm256_madd_epi16(_mm256_maddubs_epi16(v1, w2), ones16));
                acc20 = _mm256_add_epi32(acc20, _mm256_madd_epi16(_mm256_maddubs_epi16(v2, w0), ones16));
                acc21 = _mm256_add_epi32(acc21, _mm256_madd_epi16(_mm256_maddubs_epi16(v2, w1), ones16));
                acc22 = _mm256_add_epi32(acc22, _mm256_madd_epi16(_mm256_maddubs_epi16(v2, w2), ones16));
                acc30 = _mm256_add_epi32(acc30, _mm256_madd_epi16(_mm256_maddubs_epi16(v3, w0), ones16));
                acc31 = _mm256_add_epi32(acc31, _mm256_madd_epi16(_mm256_maddubs_epi16(v3, w1), ones16));
                acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(_mm256_maddubs_epi16(v3, w2), ones16));
            }

            __m256i* r_arr[4][3] = {{&acc00,&acc01,&acc02},{&acc10,&acc11,&acc12},{&acc20,&acc21,&acc22},{&acc30,&acc31,&acc32}};
            for (int r = 0; r < mr; ++r) {
                __m256 d_v = _mm256_set1_ps(A_delta[m0 + r]);
                __m256 xm_v = _mm256_set1_ps(A_xmin[m0 + r]);
                __m256 f0 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(*r_arr[r][0]), d_v), sw0, _mm256_fmadd_ps(xm_v, ws0, b0_v));
                __m256 f1 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(*r_arr[r][1]), d_v), sw1, _mm256_fmadd_ps(xm_v, ws1, b1_v));
                __m256 f2 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(*r_arr[r][2]), d_v), sw2, _mm256_fmadd_ps(xm_v, ws2, b2_v));
                if (epilogue == EPILOGUE_BIAS_GELU) {
                    f0 = avx2_gelu_exact_ps(f0); f1 = avx2_gelu_exact_ps(f1); f2 = avx2_gelu_exact_ps(f2);
                } else if (epilogue == EPILOGUE_BIAS_RESIDUAL) {
                    const float* res = residual + static_cast<size_t>(m0 + r) * ldc + col;
                    f0 = _mm256_add_ps(f0, _mm256_loadu_ps(res + 0));
                    f1 = _mm256_add_ps(f1, _mm256_loadu_ps(res + 8));
                    f2 = _mm256_add_ps(f2, _mm256_loadu_ps(res + 16));
                }
                if (valid == 24) {
                    _mm256_storeu_ps(C + static_cast<size_t>(m0 + r) * ldc + col + 0, f0);
                    _mm256_storeu_ps(C + static_cast<size_t>(m0 + r) * ldc + col + 8, f1);
                    _mm256_storeu_ps(C + static_cast<size_t>(m0 + r) * ldc + col + 16, f2);
                } else {
                    alignas(32) float tmp[24];
                    _mm256_store_ps(tmp + 0, f0); _mm256_store_ps(tmp + 8, f1); _mm256_store_ps(tmp + 16, f2);
                    for (int j = 0; j < valid; ++j) C[static_cast<size_t>(m0 + r) * ldc + col + j] = tmp[j];
                }
            }
        }
    }
}

static inline void gemm_a13_i8_maddwd_4x24_team(
    int M, int N, int K,
    const int16_t* A_s16, const float* A_delta,
    const Int8MatrixPack& W, const float* bias, const float* residual,
    float* C, int ldc, EpilogueMode epilogue
) {
    const int nb = W.N24 / 24, kb = K / 2;

    #pragma omp for schedule(static)
    for (int np = 0; np < nb; ++np) {
        const int8_t* bp_base = W.packed.data() + static_cast<size_t>(np) * kb * 48;
        const int col = np * 24;
        const __m256 sw0 = _mm256_loadu_ps(W.scale_w.data() + col + 0);
        const __m256 sw1 = _mm256_loadu_ps(W.scale_w.data() + col + 8);
        const __m256 sw2 = _mm256_loadu_ps(W.scale_w.data() + col + 16);
        const __m256 b0_v = bias ? _mm256_loadu_ps(bias + col + 0) : _mm256_setzero_ps();
        const __m256 b1_v = bias ? _mm256_loadu_ps(bias + col + 8) : _mm256_setzero_ps();
        const __m256 b2_v = bias ? _mm256_loadu_ps(bias + col + 16) : _mm256_setzero_ps();
        const int valid = std::min(24, N - col);

        for (int m0 = 0; m0 < M; m0 += 4) {
            const int mr = std::min(4, M - m0);
            const int32_t* a0 = reinterpret_cast<const int32_t*>(A_s16 + static_cast<size_t>(m0 + 0) * K);
            const int32_t* a1 = (mr > 1) ? reinterpret_cast<const int32_t*>(A_s16 + static_cast<size_t>(m0 + 1) * K) : a0;
            const int32_t* a2 = (mr > 2) ? reinterpret_cast<const int32_t*>(A_s16 + static_cast<size_t>(m0 + 2) * K) : a0;
            const int32_t* a3 = (mr > 3) ? reinterpret_cast<const int32_t*>(A_s16 + static_cast<size_t>(m0 + 3) * K) : a0;

            __m256i acc00 = _mm256_setzero_si256(), acc01 = _mm256_setzero_si256(), acc02 = _mm256_setzero_si256();
            __m256i acc10 = _mm256_setzero_si256(), acc11 = _mm256_setzero_si256(), acc12 = _mm256_setzero_si256();
            __m256i acc20 = _mm256_setzero_si256(), acc21 = _mm256_setzero_si256(), acc22 = _mm256_setzero_si256();
            __m256i acc30 = _mm256_setzero_si256(), acc31 = _mm256_setzero_si256(), acc32 = _mm256_setzero_si256();

            const int8_t* bp = bp_base;
            for (int k = 0; k < kb; ++k) {
                __m256i w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 0)));
                __m256i w1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 16)));
                __m256i w2 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 32)));
                bp += 48;

                __m256i v0 = _mm256_set1_epi32(a0[k]);
                __m256i v1 = _mm256_set1_epi32(a1[k]);
                __m256i v2 = _mm256_set1_epi32(a2[k]);
                __m256i v3 = _mm256_set1_epi32(a3[k]);

                acc00 = _mm256_add_epi32(acc00, _mm256_madd_epi16(v0, w0));
                acc01 = _mm256_add_epi32(acc01, _mm256_madd_epi16(v0, w1));
                acc02 = _mm256_add_epi32(acc02, _mm256_madd_epi16(v0, w2));
                acc10 = _mm256_add_epi32(acc10, _mm256_madd_epi16(v1, w0));
                acc11 = _mm256_add_epi32(acc11, _mm256_madd_epi16(v1, w1));
                acc12 = _mm256_add_epi32(acc12, _mm256_madd_epi16(v1, w2));
                acc20 = _mm256_add_epi32(acc20, _mm256_madd_epi16(v2, w0));
                acc21 = _mm256_add_epi32(acc21, _mm256_madd_epi16(v2, w1));
                acc22 = _mm256_add_epi32(acc22, _mm256_madd_epi16(v2, w2));
                acc30 = _mm256_add_epi32(acc30, _mm256_madd_epi16(v3, w0));
                acc31 = _mm256_add_epi32(acc31, _mm256_madd_epi16(v3, w1));
                acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(v3, w2));
            }

            __m256i* r_arr[4][3] = {{&acc00,&acc01,&acc02},{&acc10,&acc11,&acc12},{&acc20,&acc21,&acc22},{&acc30,&acc31,&acc32}};
            for (int r = 0; r < mr; ++r) {
                __m256 d_v = _mm256_set1_ps(A_delta[m0 + r]);
                __m256 f0 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(*r_arr[r][0]), d_v), sw0, b0_v);
                __m256 f1 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(*r_arr[r][1]), d_v), sw1, b1_v);
                __m256 f2 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(*r_arr[r][2]), d_v), sw2, b2_v);
                if (epilogue == EPILOGUE_BIAS_GELU) {
                    f0 = avx2_gelu_exact_ps(f0); f1 = avx2_gelu_exact_ps(f1); f2 = avx2_gelu_exact_ps(f2);
                } else if (epilogue == EPILOGUE_BIAS_RESIDUAL) {
                    const float* res = residual + static_cast<size_t>(m0 + r) * ldc + col;
                    f0 = _mm256_add_ps(f0, _mm256_loadu_ps(res + 0));
                    f1 = _mm256_add_ps(f1, _mm256_loadu_ps(res + 8));
                    f2 = _mm256_add_ps(f2, _mm256_loadu_ps(res + 16));
                }
                if (valid == 24) {
                    _mm256_storeu_ps(C + static_cast<size_t>(m0 + r) * ldc + col + 0, f0);
                    _mm256_storeu_ps(C + static_cast<size_t>(m0 + r) * ldc + col + 8, f1);
                    _mm256_storeu_ps(C + static_cast<size_t>(m0 + r) * ldc + col + 16, f2);
                } else {
                    alignas(32) float tmp[24];
                    _mm256_store_ps(tmp + 0, f0); _mm256_store_ps(tmp + 8, f1); _mm256_store_ps(tmp + 16, f2);
                    for (int j = 0; j < valid; ++j) C[static_cast<size_t>(m0 + r) * ldc + col + j] = tmp[j];
                }
            }
        }
    }
}

struct BertLayerWeightsCPU {
    std::vector<float> qkv_weight, attn_o_w, ff1_w, ff2_w;
    std::vector<float> qkv_bias, attn_o_b, attn_ln_w, attn_ln_b, ff1_b, ff2_b, out_ln_w, out_ln_b;

    std::vector<uint16_t> qkv_w_f16, attn_o_w_f16, ff1_w_f16, ff2_w_f16;
    int qkv_n16 = 0, attn_o_n16 = 0, ff1_n16 = 0, ff2_n16 = 0;

    Int8MatrixPack qkv_i8, attn_o_i8, ff1_i8, ff2_i8;
};

struct TopKItem {
    float val;
    uint32_t id;
};

}  // namespace

struct sce_engine {
    sce::ModelConfig mcfg;
    sce_config_t cfg;
    sce_perf_stats_t last_stats{};
    std::string last_error;
    std::string backend_name;
    int precision_mode = 1; // 0=FP32, 1=FP16-F16C, 3=INT8-U7, 4=A13W8 (int16 x int8 maddwd)
    int num_threads = 6;
    int mlm_threads = 12;

    std::vector<float> pos_emb, type_emb, emb_ln_w, emb_ln_b;
    std::vector<BertLayerWeightsCPU> layers;
    std::vector<float> mlm_dense_w, mlm_dense_b, mlm_ln_w, mlm_ln_b, mlm_bias;
    std::vector<uint8_t> is_special;

    std::vector<float> word_emb;
    std::vector<uint16_t> word_emb_f16, mlm_dense_w_f16;
    int V16 = 0, mlm_dense_n16 = 0;
    Int8MatrixPack word_emb_i8, mlm_dense_i8;

    int32_t cap_tokens = 2048;
    int32_t cap_docs_per_micro = 32;
    int32_t cap_batch = 512;
    int32_t mlm_token_chunk = 512;
    int32_t vocab_tile = 4096;

    std::vector<float> hidden_a, hidden_b, qkv_buf, attn_out, ff_buf, mlm_logits, doc_scores;
    std::vector<uint8_t> act_u8;
    std::vector<int16_t> act_s16;
    std::vector<float> act_delta, act_xmin;

    // Pre-allocated per-thread attention scratchpads (zero runtime malloc!)
    int32_t max_threads_alloc = 16;
    std::vector<float> attn_scratch; // [max_threads_alloc, 3*512*64 + 512*512]
    std::vector<int32_t> tok_to_doc;
    std::vector<int32_t> tok_pos;
    std::vector<std::vector<TopKItem>> doc_heaps;

    uint64_t weights_bytes = 0;
    uint64_t workspace_bytes = 0;
};

namespace {

static inline void run_varlen_attention_team(
    sce_engine* eng,
    const float* qkv,
    const int32_t* cu_seqlens,
    int32_t doc_start,
    int32_t doc_end,
    int32_t tok_offset,
    int32_t num_heads,
    int32_t head_dim,
    float* out
) {
    const int H = num_heads * head_dim;
    const int stride_qkv = 3 * H;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int B_sub = doc_end - doc_start;
    const int total_tasks = B_sub * num_heads;
    const size_t stride_scr = 3 * 512 * 64 + 512 * 512;

    int tid = omp_get_thread_num();
    float* base = eng->attn_scratch.data() + static_cast<size_t>(tid) * stride_scr;
    float* q_loc = base;
    float* k_loc = base + 512 * 64;
    float* v_loc = base + 2 * 512 * 64;
    float* scores = base + 3 * 512 * 64;

    #pragma omp for schedule(dynamic, 1)
    for (int task = 0; task < total_tasks; ++task) {
        int b_rel = task / num_heads;
        int h = task % num_heads;
        int b = doc_start + b_rel;
        int s = cu_seqlens[b] - tok_offset;
        int e = cu_seqlens[b + 1] - tok_offset;
        int L = e - s;
        if (L <= 0) continue;

        const float* q_base = qkv + static_cast<size_t>(s) * stride_qkv + h * head_dim;
        const float* k_base = q_base + H;
        const float* v_base = q_base + 2 * H;
        for (int i = 0; i < L; ++i) {
            std::memcpy(q_loc + i * 64, q_base + static_cast<size_t>(i) * stride_qkv, 64 * sizeof(float));
            std::memcpy(k_loc + i * 64, k_base + static_cast<size_t>(i) * stride_qkv, 64 * sizeof(float));
            std::memcpy(v_loc + i * 64, v_base + static_cast<size_t>(i) * stride_qkv, 64 * sizeof(float));
        }

        for (int r0 = 0; r0 < L; r0 += 4) {
            int mr = std::min(4, L - r0);
            for (int c0 = 0; c0 < L; c0 += 4) {
                int nr = std::min(4, L - c0);
                if (mr == 4 && nr == 4) {
                    const float* qr0 = q_loc + (r0 + 0) * 64;
                    const float* qr1 = q_loc + (r0 + 1) * 64;
                    const float* qr2 = q_loc + (r0 + 2) * 64;
                    const float* qr3 = q_loc + (r0 + 3) * 64;
                    const float* kc0 = k_loc + (c0 + 0) * 64;
                    const float* kc1 = k_loc + (c0 + 1) * 64;
                    const float* kc2 = k_loc + (c0 + 2) * 64;
                    const float* kc3 = k_loc + (c0 + 3) * 64;
                    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
                    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
                    __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps(), a22 = _mm256_setzero_ps(), a23 = _mm256_setzero_ps();
                    __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps(), a32 = _mm256_setzero_ps(), a33 = _mm256_setzero_ps();
                    for (int d = 0; d < 64; d += 8) {
                        __m256 q0 = _mm256_loadu_ps(qr0 + d), q1 = _mm256_loadu_ps(qr1 + d);
                        __m256 q2 = _mm256_loadu_ps(qr2 + d), q3 = _mm256_loadu_ps(qr3 + d);
                        __m256 k0 = _mm256_loadu_ps(kc0 + d), k1 = _mm256_loadu_ps(kc1 + d);
                        __m256 k2 = _mm256_loadu_ps(kc2 + d), k3 = _mm256_loadu_ps(kc3 + d);
                        a00 = _mm256_fmadd_ps(q0, k0, a00); a01 = _mm256_fmadd_ps(q0, k1, a01);
                        a02 = _mm256_fmadd_ps(q0, k2, a02); a03 = _mm256_fmadd_ps(q0, k3, a03);
                        a10 = _mm256_fmadd_ps(q1, k0, a10); a11 = _mm256_fmadd_ps(q1, k1, a11);
                        a12 = _mm256_fmadd_ps(q1, k2, a12); a13 = _mm256_fmadd_ps(q1, k3, a13);
                        a20 = _mm256_fmadd_ps(q2, k0, a20); a21 = _mm256_fmadd_ps(q2, k1, a21);
                        a22 = _mm256_fmadd_ps(q2, k2, a22); a23 = _mm256_fmadd_ps(q2, k3, a23);
                        a30 = _mm256_fmadd_ps(q3, k0, a30); a31 = _mm256_fmadd_ps(q3, k1, a31);
                        a32 = _mm256_fmadd_ps(q3, k2, a32); a33 = _mm256_fmadd_ps(q3, k3, a33);
                    }
                    scores[(r0 + 0) * L + c0 + 0] = hsum256_ps(a00) * scale;
                    scores[(r0 + 0) * L + c0 + 1] = hsum256_ps(a01) * scale;
                    scores[(r0 + 0) * L + c0 + 2] = hsum256_ps(a02) * scale;
                    scores[(r0 + 0) * L + c0 + 3] = hsum256_ps(a03) * scale;
                    scores[(r0 + 1) * L + c0 + 0] = hsum256_ps(a10) * scale;
                    scores[(r0 + 1) * L + c0 + 1] = hsum256_ps(a11) * scale;
                    scores[(r0 + 1) * L + c0 + 2] = hsum256_ps(a12) * scale;
                    scores[(r0 + 1) * L + c0 + 3] = hsum256_ps(a13) * scale;
                    scores[(r0 + 2) * L + c0 + 0] = hsum256_ps(a20) * scale;
                    scores[(r0 + 2) * L + c0 + 1] = hsum256_ps(a21) * scale;
                    scores[(r0 + 2) * L + c0 + 2] = hsum256_ps(a22) * scale;
                    scores[(r0 + 2) * L + c0 + 3] = hsum256_ps(a23) * scale;
                    scores[(r0 + 3) * L + c0 + 0] = hsum256_ps(a30) * scale;
                    scores[(r0 + 3) * L + c0 + 1] = hsum256_ps(a31) * scale;
                    scores[(r0 + 3) * L + c0 + 2] = hsum256_ps(a32) * scale;
                    scores[(r0 + 3) * L + c0 + 3] = hsum256_ps(a33) * scale;
                } else {
                    for (int r = 0; r < mr; ++r) {
                        const float* qr = q_loc + (r0 + r) * 64;
                        for (int c = 0; c < nr; ++c) {
                            const float* kc = k_loc + (c0 + c) * 64;
                            __m256 acc = _mm256_setzero_ps();
                            for (int d = 0; d < 64; d += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(qr + d), _mm256_loadu_ps(kc + d), acc);
                            scores[(r0 + r) * L + c0 + c] = hsum256_ps(acc) * scale;
                        }
                    }
                }
            }
        }

        for (int r = 0; r < L; ++r) {
            float* row = scores + r * L;
            float mx = -1e30f;
            int c = 0;
            __m256 mx_v = _mm256_set1_ps(mx);
            for (; c + 8 <= L; c += 8) mx_v = _mm256_max_ps(mx_v, _mm256_loadu_ps(row + c));
            alignas(32) float tmp[8];
            _mm256_store_ps(tmp, mx_v);
            for (int k = 0; k < 8; ++k) mx = std::max(mx, tmp[k]);
            for (; c < L; ++c) mx = std::max(mx, row[c]);

            __m256 mx_b = _mm256_set1_ps(mx), sum_v = _mm256_setzero_ps();
            c = 0;
            for (; c + 8 <= L; c += 8) {
                __m256 e_v = avx2_exp_ps(_mm256_sub_ps(_mm256_loadu_ps(row + c), mx_b));
                _mm256_storeu_ps(row + c, e_v);
                sum_v = _mm256_add_ps(sum_v, e_v);
            }
            float sum = hsum256_ps(sum_v);
            for (; c < L; ++c) { float ev = std::exp(row[c] - mx); row[c] = ev; sum += ev; }
            float inv_sum = 1.0f / sum;
            __m256 inv_v = _mm256_set1_ps(inv_sum);
            for (c = 0; c + 8 <= L; c += 8) _mm256_storeu_ps(row + c, _mm256_mul_ps(_mm256_loadu_ps(row + c), inv_v));
            for (; c < L; ++c) row[c] *= inv_sum;

            __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps(), o2 = _mm256_setzero_ps(), o3 = _mm256_setzero_ps();
            __m256 o4 = _mm256_setzero_ps(), o5 = _mm256_setzero_ps(), o6 = _mm256_setzero_ps(), o7 = _mm256_setzero_ps();
            for (int j = 0; j < L; ++j) {
                __m256 p = _mm256_set1_ps(row[j]);
                const float* vj = v_loc + j * 64;
                o0 = _mm256_fmadd_ps(p, _mm256_loadu_ps(vj + 0), o0);
                o1 = _mm256_fmadd_ps(p, _mm256_loadu_ps(vj + 8), o1);
                o2 = _mm256_fmadd_ps(p, _mm256_loadu_ps(vj + 16), o2);
                o3 = _mm256_fmadd_ps(p, _mm256_loadu_ps(vj + 24), o3);
                o4 = _mm256_fmadd_ps(p, _mm256_loadu_ps(vj + 32), o4);
                o5 = _mm256_fmadd_ps(p, _mm256_loadu_ps(vj + 40), o5);
                o6 = _mm256_fmadd_ps(p, _mm256_loadu_ps(vj + 48), o6);
                o7 = _mm256_fmadd_ps(p, _mm256_loadu_ps(vj + 56), o7);
            }
            float* dst = out + static_cast<size_t>(s + r) * H + h * 64;
            _mm256_storeu_ps(dst + 0, o0); _mm256_storeu_ps(dst + 8, o1);
            _mm256_storeu_ps(dst + 16, o2); _mm256_storeu_ps(dst + 24, o3);
            _mm256_storeu_ps(dst + 32, o4); _mm256_storeu_ps(dst + 40, o5);
            _mm256_storeu_ps(dst + 48, o6); _mm256_storeu_ps(dst + 56, o7);
        }
    }
}

static void run_emb_ln(
    sce_engine* eng, const int32_t* token_ids, const int32_t* cu_seqlens,
    int32_t doc_start, int32_t doc_end, int32_t tok_offset, int32_t sub_T
) {
    const int H = eng->mcfg.hidden_size;
    const float eps = eng->mcfg.layer_norm_eps;
    const float* p_emb = eng->pos_emb.data();
    const float* t0_emb = eng->type_emb.data();
    const float* ln_w = eng->emb_ln_w.data();
    const float* ln_b = eng->emb_ln_b.data();

    for (int32_t b = doc_start; b < doc_end; ++b) {
        int32_t s = cu_seqlens[b] - tok_offset;
        int32_t e = cu_seqlens[b + 1] - tok_offset;
        for (int32_t p = 0; p < (e - s); ++p) eng->tok_pos[s + p] = p;
    }

    if (eng->precision_mode == 0) {
        const float* w_emb = eng->word_emb.data();
        #pragma omp parallel for num_threads(eng->num_threads) schedule(static)
        for (int32_t t = 0; t < sub_T; ++t) {
            int32_t tid = token_ids[tok_offset + t], pos = eng->tok_pos[t];
            const float* we = w_emb + static_cast<size_t>(tid) * H;
            const float* pe = p_emb + static_cast<size_t>(pos) * H;
            float* dst = eng->hidden_a.data() + static_cast<size_t>(t) * H;
            for (int i = 0; i < H; i += 8) {
                __m256 v = _mm256_add_ps(_mm256_loadu_ps(we + i), _mm256_loadu_ps(pe + i));
                _mm256_storeu_ps(dst + i, _mm256_add_ps(v, _mm256_loadu_ps(t0_emb + i)));
            }
            layernorm_row_avx2(dst, dst, ln_w, ln_b, H, eps);
        }
    } else if (eng->precision_mode == 1) {
        const uint16_t* we_p = eng->word_emb_f16.data();
        #pragma omp parallel for num_threads(eng->num_threads) schedule(static)
        for (int32_t t = 0; t < sub_T; ++t) {
            int32_t tid = token_ids[tok_offset + t], pos = eng->tok_pos[t];
            const uint16_t* panel = we_p + static_cast<size_t>(tid >> 4) * H * 16 + (tid & 15);
            const float* pe = p_emb + static_cast<size_t>(pos) * H;
            float* dst = eng->hidden_a.data() + static_cast<size_t>(t) * H;
            for (int k = 0; k < H; ++k) dst[k] = _cvtsh_ss(panel[k * 16]) + pe[k] + t0_emb[k];
            layernorm_row_avx2(dst, dst, ln_w, ln_b, H, eps);
        }
    } else {
        const Int8MatrixPack& we_i8 = eng->word_emb_i8;
        const int stride_k = (eng->precision_mode == 3) ? 96 : 48;
        const int k_blk_sz = (eng->precision_mode == 3) ? 4 : 2;
        const int kb = H / k_blk_sz;
        #pragma omp parallel for num_threads(eng->num_threads) schedule(static)
        for (int32_t t = 0; t < sub_T; ++t) {
            int32_t tid = token_ids[tok_offset + t], pos = eng->tok_pos[t];
            float sw = we_i8.scale_w[tid];
            int np = tid / 24, j = tid % 24, grp = j >> 3, c = j & 7;
            const int8_t* col_base = we_i8.packed.data() + static_cast<size_t>(np) * kb * stride_k + grp * (8 * k_blk_sz) + c * k_blk_sz;
            const float* pe = p_emb + static_cast<size_t>(pos) * H;
            float* dst = eng->hidden_a.data() + static_cast<size_t>(t) * H;
            for (int k_blk = 0; k_blk < kb; ++k_blk) {
                const int8_t* pk = col_base + k_blk * stride_k;
                int k = k_blk * k_blk_sz;
                for (int r = 0; r < k_blk_sz; ++r) dst[k + r] = static_cast<float>(pk[r]) * sw + pe[k + r] + t0_emb[k + r];
            }
            layernorm_row_avx2(dst, dst, ln_w, ln_b, H, eps);
        }
    }
}

static void run_bert_and_mlm_transform(
    sce_engine* eng, int32_t doc_start, int32_t doc_end, const int32_t* cu_seqlens, int32_t tok_offset, int32_t sub_T
) {
    const int H = eng->mcfg.hidden_size;
    const int I = eng->mcfg.intermediate_size;
    const int A = eng->mcfg.num_attention_heads;
    const int D = H / A;
    const float eps = eng->mcfg.layer_norm_eps;
    const int nt = eng->num_threads;

    if (eng->precision_mode == 0) {
        for (int l = 0; l < eng->mcfg.num_hidden_layers; ++l) {
            const auto& lw = eng->layers[l];
            openblas_set_num_threads(nt);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sub_T, 3 * H, H, 1.0f,
                        eng->hidden_a.data(), H, lw.qkv_weight.data(), H, 0.0f, eng->qkv_buf.data(), 3 * H);
            #pragma omp parallel num_threads(nt)
            {
                #pragma omp for schedule(static)
                for (int r = 0; r < sub_T; ++r) {
                    float* row = eng->qkv_buf.data() + static_cast<size_t>(r) * 3 * H;
                    for (int c = 0; c < 3 * H; c += 8) _mm256_storeu_ps(row + c, _mm256_add_ps(_mm256_loadu_ps(row + c), _mm256_loadu_ps(lw.qkv_bias.data() + c)));
                }
                run_varlen_attention_team(eng, eng->qkv_buf.data(), cu_seqlens, doc_start, doc_end, tok_offset, A, D, eng->attn_out.data());
            }
            openblas_set_num_threads(nt);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sub_T, H, H, 1.0f,
                        eng->attn_out.data(), H, lw.attn_o_w.data(), H, 0.0f, eng->hidden_b.data(), H);
            #pragma omp parallel for num_threads(nt) schedule(static)
            for (int r = 0; r < sub_T; ++r) {
                float* dr = eng->hidden_b.data() + static_cast<size_t>(r) * H;
                const float* rr = eng->hidden_a.data() + static_cast<size_t>(r) * H;
                for (int c = 0; c < H; c += 8) {
                    __m256 v = _mm256_add_ps(_mm256_loadu_ps(dr + c), _mm256_loadu_ps(lw.attn_o_b.data() + c));
                    _mm256_storeu_ps(dr + c, _mm256_add_ps(v, _mm256_loadu_ps(rr + c)));
                }
                layernorm_row_avx2(dr, dr, lw.attn_ln_w.data(), lw.attn_ln_b.data(), H, eps);
            }
            openblas_set_num_threads(nt);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sub_T, I, H, 1.0f,
                        eng->hidden_b.data(), H, lw.ff1_w.data(), H, 0.0f, eng->ff_buf.data(), I);
            #pragma omp parallel for num_threads(nt) schedule(static)
            for (int r = 0; r < sub_T; ++r) {
                float* row = eng->ff_buf.data() + static_cast<size_t>(r) * I;
                for (int c = 0; c < I; c += 8) _mm256_storeu_ps(row + c, avx2_gelu_exact_ps(_mm256_add_ps(_mm256_loadu_ps(row + c), _mm256_loadu_ps(lw.ff1_b.data() + c))));
            }
            openblas_set_num_threads(nt);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sub_T, H, I, 1.0f,
                        eng->ff_buf.data(), I, lw.ff2_w.data(), I, 0.0f, eng->hidden_a.data(), H);
            #pragma omp parallel for num_threads(nt) schedule(static)
            for (int r = 0; r < sub_T; ++r) {
                float* dr = eng->hidden_a.data() + static_cast<size_t>(r) * H;
                const float* rr = eng->hidden_b.data() + static_cast<size_t>(r) * H;
                for (int c = 0; c < H; c += 8) {
                    __m256 v = _mm256_add_ps(_mm256_loadu_ps(dr + c), _mm256_loadu_ps(lw.ff2_b.data() + c));
                    _mm256_storeu_ps(dr + c, _mm256_add_ps(v, _mm256_loadu_ps(rr + c)));
                }
                layernorm_row_avx2(dr, dr, lw.out_ln_w.data(), lw.out_ln_b.data(), H, eps);
            }
        }
        openblas_set_num_threads(nt);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sub_T, H, H, 1.0f,
                    eng->hidden_a.data(), H, eng->mlm_dense_w.data(), H, 0.0f, eng->hidden_b.data(), H);
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int r = 0; r < sub_T; ++r) {
            float* row = eng->hidden_b.data() + static_cast<size_t>(r) * H;
            for (int c = 0; c < H; c += 8) _mm256_storeu_ps(row + c, avx2_gelu_exact_ps(_mm256_add_ps(_mm256_loadu_ps(row + c), _mm256_loadu_ps(eng->mlm_dense_b.data() + c))));
            layernorm_row_avx2(row, row, eng->mlm_ln_w.data(), eng->mlm_ln_b.data(), H, eps);
        }
        return;
    }

    // Single persistent OpenMP thread team across ALL 12 layers + MLM transform (0 team resize, 0 malloc!)
    #pragma omp parallel num_threads(nt)
    {
        for (int l = 0; l < eng->mcfg.num_hidden_layers; ++l) {
            const auto& lw = eng->layers[l];
            if (eng->precision_mode == 1) {
                gemm_f16w_f32a_6x16_team(sub_T, 3 * H, lw.qkv_n16, H, eng->hidden_a.data(), H, lw.qkv_w_f16.data(),
                                         lw.qkv_bias.data(), nullptr, eng->qkv_buf.data(), 3 * H, EPILOGUE_BIAS);
            } else if (eng->precision_mode == 3) {
                quantize_rows_u7_team(eng->hidden_a.data(), sub_T, H, eng->act_u8.data(), eng->act_delta.data(), eng->act_xmin.data());
                gemm_u7_i8_maddubs_4x24_team(sub_T, 3 * H, H, eng->act_u8.data(), eng->act_delta.data(), eng->act_xmin.data(),
                                             lw.qkv_i8, lw.qkv_bias.data(), nullptr, eng->qkv_buf.data(), 3 * H, EPILOGUE_BIAS);
            } else {
                quantize_rows_a13_team(eng->hidden_a.data(), sub_T, H, eng->act_s16.data(), eng->act_delta.data());
                gemm_a13_i8_maddwd_4x24_team(sub_T, 3 * H, H, eng->act_s16.data(), eng->act_delta.data(),
                                             lw.qkv_i8, lw.qkv_bias.data(), nullptr, eng->qkv_buf.data(), 3 * H, EPILOGUE_BIAS);
            }

            run_varlen_attention_team(eng, eng->qkv_buf.data(), cu_seqlens, doc_start, doc_end, tok_offset, A, D, eng->attn_out.data());

            if (eng->precision_mode == 1) {
                gemm_f16w_f32a_6x16_team(sub_T, H, lw.attn_o_n16, H, eng->attn_out.data(), H, lw.attn_o_w_f16.data(),
                                         lw.attn_o_b.data(), eng->hidden_a.data(), eng->hidden_b.data(), H, EPILOGUE_BIAS_RESIDUAL);
            } else if (eng->precision_mode == 3) {
                quantize_rows_u7_team(eng->attn_out.data(), sub_T, H, eng->act_u8.data(), eng->act_delta.data(), eng->act_xmin.data());
                gemm_u7_i8_maddubs_4x24_team(sub_T, H, H, eng->act_u8.data(), eng->act_delta.data(), eng->act_xmin.data(),
                                             lw.attn_o_i8, lw.attn_o_b.data(), eng->hidden_a.data(), eng->hidden_b.data(), H, EPILOGUE_BIAS_RESIDUAL);
            } else {
                quantize_rows_a13_team(eng->attn_out.data(), sub_T, H, eng->act_s16.data(), eng->act_delta.data());
                gemm_a13_i8_maddwd_4x24_team(sub_T, H, H, eng->act_s16.data(), eng->act_delta.data(),
                                             lw.attn_o_i8, lw.attn_o_b.data(), eng->hidden_a.data(), eng->hidden_b.data(), H, EPILOGUE_BIAS_RESIDUAL);
            }
            #pragma omp for schedule(static)
            for (int r = 0; r < sub_T; ++r) {
                float* row = eng->hidden_b.data() + static_cast<size_t>(r) * H;
                layernorm_row_avx2(row, row, lw.attn_ln_w.data(), lw.attn_ln_b.data(), H, eps);
            }

            if (eng->precision_mode == 1) {
                gemm_f16w_f32a_6x16_team(sub_T, I, lw.ff1_n16, H, eng->hidden_b.data(), H, lw.ff1_w_f16.data(),
                                         lw.ff1_b.data(), nullptr, eng->ff_buf.data(), I, EPILOGUE_BIAS_GELU);
                gemm_f16w_f32a_6x16_team(sub_T, H, lw.ff2_n16, I, eng->ff_buf.data(), I, lw.ff2_w_f16.data(),
                                         lw.ff2_b.data(), eng->hidden_b.data(), eng->hidden_a.data(), H, EPILOGUE_BIAS_RESIDUAL);
            } else if (eng->precision_mode == 3) {
                quantize_rows_u7_team(eng->hidden_b.data(), sub_T, H, eng->act_u8.data(), eng->act_delta.data(), eng->act_xmin.data());
                gemm_u7_i8_maddubs_4x24_team(sub_T, I, H, eng->act_u8.data(), eng->act_delta.data(), eng->act_xmin.data(),
                                             lw.ff1_i8, lw.ff1_b.data(), nullptr, eng->ff_buf.data(), I, EPILOGUE_BIAS_GELU);
                quantize_rows_u7_team(eng->ff_buf.data(), sub_T, I, eng->act_u8.data(), eng->act_delta.data(), eng->act_xmin.data());
                gemm_u7_i8_maddubs_4x24_team(sub_T, H, I, eng->act_u8.data(), eng->act_delta.data(), eng->act_xmin.data(),
                                             lw.ff2_i8, lw.ff2_b.data(), eng->hidden_b.data(), eng->hidden_a.data(), H, EPILOGUE_BIAS_RESIDUAL);
            } else {
                quantize_rows_a13_team(eng->hidden_b.data(), sub_T, H, eng->act_s16.data(), eng->act_delta.data());
                gemm_a13_i8_maddwd_4x24_team(sub_T, I, H, eng->act_s16.data(), eng->act_delta.data(),
                                             lw.ff1_i8, lw.ff1_b.data(), nullptr, eng->ff_buf.data(), I, EPILOGUE_BIAS_GELU);
                quantize_rows_a13_team(eng->ff_buf.data(), sub_T, I, eng->act_s16.data(), eng->act_delta.data());
                gemm_a13_i8_maddwd_4x24_team(sub_T, H, I, eng->act_s16.data(), eng->act_delta.data(),
                                             lw.ff2_i8, lw.ff2_b.data(), eng->hidden_b.data(), eng->hidden_a.data(), H, EPILOGUE_BIAS_RESIDUAL);
            }
            #pragma omp for schedule(static)
            for (int r = 0; r < sub_T; ++r) {
                float* row = eng->hidden_a.data() + static_cast<size_t>(r) * H;
                layernorm_row_avx2(row, row, lw.out_ln_w.data(), lw.out_ln_b.data(), H, eps);
            }
        }

        if (eng->precision_mode == 1) {
            gemm_f16w_f32a_6x16_team(sub_T, H, eng->mlm_dense_n16, H, eng->hidden_a.data(), H, eng->mlm_dense_w_f16.data(),
                                     eng->mlm_dense_b.data(), nullptr, eng->hidden_b.data(), H, EPILOGUE_BIAS_GELU);
        } else if (eng->precision_mode == 3) {
            quantize_rows_u7_team(eng->hidden_a.data(), sub_T, H, eng->act_u8.data(), eng->act_delta.data(), eng->act_xmin.data());
            gemm_u7_i8_maddubs_4x24_team(sub_T, H, H, eng->act_u8.data(), eng->act_delta.data(), eng->act_xmin.data(),
                                         eng->mlm_dense_i8, eng->mlm_dense_b.data(), nullptr, eng->hidden_b.data(), H, EPILOGUE_BIAS_GELU);
        } else {
            quantize_rows_a13_team(eng->hidden_a.data(), sub_T, H, eng->act_s16.data(), eng->act_delta.data());
            gemm_a13_i8_maddwd_4x24_team(sub_T, H, H, eng->act_s16.data(), eng->act_delta.data(),
                                         eng->mlm_dense_i8, eng->mlm_dense_b.data(), nullptr, eng->hidden_b.data(), H, EPILOGUE_BIAS_GELU);
        }
        #pragma omp for schedule(static)
        for (int r = 0; r < sub_T; ++r) {
            float* row = eng->hidden_b.data() + static_cast<size_t>(r) * H;
            layernorm_row_avx2(row, row, eng->mlm_ln_w.data(), eng->mlm_ln_b.data(), H, eps);
        }
    }
}

static void run_mlm_pool_topk_fp32(
    sce_engine* eng, int32_t doc_start, int32_t doc_end, const int32_t* cu_seqlens, int32_t tok_offset, int32_t sub_T, int32_t top_k
) {
    const int H = eng->mcfg.hidden_size, V = eng->mcfg.vocab_size;
    const int B_sub = doc_end - doc_start, V_tile = eng->vocab_tile, T_chunk = eng->mlm_token_chunk, nt = eng->num_threads;

    std::vector<int32_t> doc_s(B_sub), doc_e(B_sub);
    for (int b = 0; b < B_sub; ++b) {
        doc_s[b] = cu_seqlens[doc_start + b] - tok_offset;
        doc_e[b] = cu_seqlens[doc_start + b + 1] - tok_offset;
    }
    auto cmp_min = [](const TopKItem& a, const TopKItem& b) { return a.val > b.val; };

    for (int v0 = 0; v0 < V; v0 += V_tile) {
        int v_cnt = std::min(V_tile, V - v0);
        std::fill(eng->doc_scores.begin(), eng->doc_scores.begin() + static_cast<size_t>(B_sub) * v_cnt, -1e30f);
        for (int t0 = 0; t0 < sub_T; t0 += T_chunk) {
            int t_cnt = std::min(T_chunk, sub_T - t0);
            openblas_set_num_threads(nt);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, t_cnt, v_cnt, H, 1.0f,
                        eng->hidden_b.data() + static_cast<size_t>(t0) * H, H,
                        eng->word_emb.data() + static_cast<size_t>(v0) * H, H,
                        0.0f, eng->mlm_logits.data(), v_cnt);

            #pragma omp parallel for num_threads(nt) schedule(dynamic, 1)
            for (int b = 0; b < B_sub; ++b) {
                int s = std::max(doc_s[b], t0), e = std::min(doc_e[b], t0 + t_cnt);
                if (s >= e) continue;
                float* drow = eng->doc_scores.data() + static_cast<size_t>(b) * v_cnt;
                for (int t = s; t < e; ++t) {
                    const float* lrow = eng->mlm_logits.data() + static_cast<size_t>(t - t0) * v_cnt;
                    int c = 0;
                    for (; c + 8 <= v_cnt; c += 8) _mm256_storeu_ps(drow + c, _mm256_max_ps(_mm256_loadu_ps(drow + c), _mm256_loadu_ps(lrow + c)));
                    for (; c < v_cnt; ++c) if (lrow[c] > drow[c]) drow[c] = lrow[c];
                }
            }
        }
        #pragma omp parallel for num_threads(nt) schedule(static)
        for (int b = 0; b < B_sub; ++b) {
            float* drow = eng->doc_scores.data() + static_cast<size_t>(b) * v_cnt;
            auto& heap = eng->doc_heaps[doc_start + b];
            for (int c = 0; c < v_cnt; ++c) {
                uint32_t vid = static_cast<uint32_t>(v0 + c);
                if (eng->is_special[vid]) continue;
                float x = drow[c] + eng->mlm_bias[vid];
                if (x <= 0.0f) continue;
                float w = std::log1pf(x);
                if (static_cast<int>(heap.size()) < top_k) {
                    heap.push_back({w, vid});
                    if (static_cast<int>(heap.size()) == top_k) std::make_heap(heap.begin(), heap.end(), cmp_min);
                } else if (w > heap[0].val) {
                    std::pop_heap(heap.begin(), heap.end(), cmp_min);
                    heap.back() = {w, vid};
                    std::push_heap(heap.begin(), heap.end(), cmp_min);
                }
            }
        }
    }
}

// Single-parallel-region zero-logit-buffer MLM + pool + Top-K merge across ALL vocab panels
static void run_mlm_pool_topk_tiled(
    sce_engine* eng, int32_t doc_start, int32_t doc_end, const int32_t* cu_seqlens, int32_t tok_offset, int32_t sub_T, int32_t top_k
) {
    const int H = eng->mcfg.hidden_size, V = eng->mcfg.vocab_size;
    const int B_sub = doc_end - doc_start;
    for (int b = 0; b < B_sub; ++b) {
        int s = cu_seqlens[doc_start + b] - tok_offset;
        int e = cu_seqlens[doc_start + b + 1] - tok_offset;
        for (int t = s; t < e; ++t) eng->tok_to_doc[t] = b;
    }

    auto cmp_min = [](const TopKItem& a, const TopKItem& b) { return a.val > b.val; };
    const int nt = eng->mlm_threads;

    #pragma omp parallel num_threads(nt)
    {
        if (eng->precision_mode == 1) {
            const int nb_total = eng->V16 / 16;
            const float* X = eng->hidden_b.data();
            const uint16_t* W_pack = eng->word_emb_f16.data();
            #pragma omp for schedule(static)
            for (int np = 0; np < nb_total; ++np) {
                const uint16_t* bp_base = W_pack + static_cast<size_t>(np) * H * 16;
                const int col = np * 16;
                float doc_max[32 * 16]; // B_sub <= 32 -> 2 KB in L1d!
                for (int i = 0; i < B_sub * 16; ++i) doc_max[i] = -1e30f;

                for (int m0 = 0; m0 < sub_T; m0 += 6) {
                    const int mr = std::min(6, sub_T - m0);
                    const float* a0 = X + static_cast<size_t>(m0 + 0) * H;
                    const float* a1 = (mr > 1) ? X + static_cast<size_t>(m0 + 1) * H : a0;
                    const float* a2 = (mr > 2) ? X + static_cast<size_t>(m0 + 2) * H : a0;
                    const float* a3 = (mr > 3) ? X + static_cast<size_t>(m0 + 3) * H : a0;
                    const float* a4 = (mr > 4) ? X + static_cast<size_t>(m0 + 4) * H : a0;
                    const float* a5 = (mr > 5) ? X + static_cast<size_t>(m0 + 5) * H : a0;

                    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
                    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
                    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
                    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
                    __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
                    __m256 c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();
                    const uint16_t* bp = bp_base;
                    for (int k = 0; k < H; ++k) {
                        __m256 b0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 0)));
                        __m256 b1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 8)));
                        bp += 16;
                        __m256 va0 = _mm256_broadcast_ss(a0 + k); c00 = _mm256_fmadd_ps(va0, b0, c00); c01 = _mm256_fmadd_ps(va0, b1, c01);
                        __m256 va1 = _mm256_broadcast_ss(a1 + k); c10 = _mm256_fmadd_ps(va1, b0, c10); c11 = _mm256_fmadd_ps(va1, b1, c11);
                        __m256 va2 = _mm256_broadcast_ss(a2 + k); c20 = _mm256_fmadd_ps(va2, b0, c20); c21 = _mm256_fmadd_ps(va2, b1, c21);
                        __m256 va3 = _mm256_broadcast_ss(a3 + k); c30 = _mm256_fmadd_ps(va3, b0, c30); c31 = _mm256_fmadd_ps(va3, b1, c31);
                        __m256 va4 = _mm256_broadcast_ss(a4 + k); c40 = _mm256_fmadd_ps(va4, b0, c40); c41 = _mm256_fmadd_ps(va4, b1, c41);
                        __m256 va5 = _mm256_broadcast_ss(a5 + k); c50 = _mm256_fmadd_ps(va5, b0, c50); c51 = _mm256_fmadd_ps(va5, b1, c51);
                    }
                    __m256* r0[6] = {&c00,&c10,&c20,&c30,&c40,&c50};
                    __m256* r1[6] = {&c01,&c11,&c21,&c31,&c41,&c51};
                    for (int r = 0; r < mr; ++r) {
                        float* dm = doc_max + eng->tok_to_doc[m0 + r] * 16;
                        _mm256_storeu_ps(dm + 0, _mm256_max_ps(_mm256_loadu_ps(dm + 0), *r0[r]));
                        _mm256_storeu_ps(dm + 8, _mm256_max_ps(_mm256_loadu_ps(dm + 8), *r1[r]));
                    }
                }
                const int valid = std::min(16, V - col);
                for (int b = 0; b < B_sub; ++b) {
                    float* dst = eng->doc_scores.data() + static_cast<size_t>(b) * V + col;
                    const float* src = doc_max + b * 16;
                    for (int j = 0; j < valid; ++j) dst[j] = src[j];
                }
            }
        } else if (eng->precision_mode == 3) {
            quantize_rows_u7_team(eng->hidden_b.data(), sub_T, H, eng->act_u8.data(), eng->act_delta.data(), eng->act_xmin.data());
            const Int8MatrixPack& W = eng->word_emb_i8;
            const int nb_total = W.N24 / 24, kb = H / 4;
            const __m256i ones16 = _mm256_set1_epi16(1);
            #pragma omp for schedule(static)
            for (int np = 0; np < nb_total; ++np) {
                const int8_t* bp_base = W.packed.data() + static_cast<size_t>(np) * kb * 96;
                const int col = np * 24;
                const __m256 sw0 = _mm256_loadu_ps(W.scale_w.data() + col + 0);
                const __m256 sw1 = _mm256_loadu_ps(W.scale_w.data() + col + 8);
                const __m256 sw2 = _mm256_loadu_ps(W.scale_w.data() + col + 16);
                const __m256 ws0 = _mm256_loadu_ps(W.w_sum.data() + col + 0);
                const __m256 ws1 = _mm256_loadu_ps(W.w_sum.data() + col + 8);
                const __m256 ws2 = _mm256_loadu_ps(W.w_sum.data() + col + 16);
                float doc_max[32 * 24];
                for (int i = 0; i < B_sub * 24; ++i) doc_max[i] = -1e30f;

                for (int m0 = 0; m0 < sub_T; m0 += 4) {
                    const int mr = std::min(4, sub_T - m0);
                    const int32_t* a0 = reinterpret_cast<const int32_t*>(eng->act_u8.data() + static_cast<size_t>(m0 + 0) * H);
                    const int32_t* a1 = (mr > 1) ? reinterpret_cast<const int32_t*>(eng->act_u8.data() + static_cast<size_t>(m0 + 1) * H) : a0;
                    const int32_t* a2 = (mr > 2) ? reinterpret_cast<const int32_t*>(eng->act_u8.data() + static_cast<size_t>(m0 + 2) * H) : a0;
                    const int32_t* a3 = (mr > 3) ? reinterpret_cast<const int32_t*>(eng->act_u8.data() + static_cast<size_t>(m0 + 3) * H) : a0;
                    __m256i acc00 = _mm256_setzero_si256(), acc01 = _mm256_setzero_si256(), acc02 = _mm256_setzero_si256();
                    __m256i acc10 = _mm256_setzero_si256(), acc11 = _mm256_setzero_si256(), acc12 = _mm256_setzero_si256();
                    __m256i acc20 = _mm256_setzero_si256(), acc21 = _mm256_setzero_si256(), acc22 = _mm256_setzero_si256();
                    __m256i acc30 = _mm256_setzero_si256(), acc31 = _mm256_setzero_si256(), acc32 = _mm256_setzero_si256();
                    const int8_t* bp = bp_base;
                    for (int k = 0; k < kb; ++k) {
                        __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 0));
                        __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 32));
                        __m256i w2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 64));
                        bp += 96;
                        __m256i v0 = _mm256_set1_epi32(a0[k]), v1 = _mm256_set1_epi32(a1[k]), v2 = _mm256_set1_epi32(a2[k]), v3 = _mm256_set1_epi32(a3[k]);
                        acc00 = _mm256_add_epi32(acc00, _mm256_madd_epi16(_mm256_maddubs_epi16(v0, w0), ones16));
                        acc01 = _mm256_add_epi32(acc01, _mm256_madd_epi16(_mm256_maddubs_epi16(v0, w1), ones16));
                        acc02 = _mm256_add_epi32(acc02, _mm256_madd_epi16(_mm256_maddubs_epi16(v0, w2), ones16));
                        acc10 = _mm256_add_epi32(acc10, _mm256_madd_epi16(_mm256_maddubs_epi16(v1, w0), ones16));
                        acc11 = _mm256_add_epi32(acc11, _mm256_madd_epi16(_mm256_maddubs_epi16(v1, w1), ones16));
                        acc12 = _mm256_add_epi32(acc12, _mm256_madd_epi16(_mm256_maddubs_epi16(v1, w2), ones16));
                        acc20 = _mm256_add_epi32(acc20, _mm256_madd_epi16(_mm256_maddubs_epi16(v2, w0), ones16));
                        acc21 = _mm256_add_epi32(acc21, _mm256_madd_epi16(_mm256_maddubs_epi16(v2, w1), ones16));
                        acc22 = _mm256_add_epi32(acc22, _mm256_madd_epi16(_mm256_maddubs_epi16(v2, w2), ones16));
                        acc30 = _mm256_add_epi32(acc30, _mm256_madd_epi16(_mm256_maddubs_epi16(v3, w0), ones16));
                        acc31 = _mm256_add_epi32(acc31, _mm256_madd_epi16(_mm256_maddubs_epi16(v3, w1), ones16));
                        acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(_mm256_maddubs_epi16(v3, w2), ones16));
                    }
                    __m256i* r_arr[4][3] = {{&acc00,&acc01,&acc02},{&acc10,&acc11,&acc12},{&acc20,&acc21,&acc22},{&acc30,&acc31,&acc32}};
                    for (int r = 0; r < mr; ++r) {
                        __m256 d_v = _mm256_set1_ps(eng->act_delta[m0 + r]), xm_v = _mm256_set1_ps(eng->act_xmin[m0 + r]);
                        __m256 f0 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(*r_arr[r][0]), d_v), sw0, _mm256_mul_ps(xm_v, ws0));
                        __m256 f1 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(*r_arr[r][1]), d_v), sw1, _mm256_mul_ps(xm_v, ws1));
                        __m256 f2 = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(*r_arr[r][2]), d_v), sw2, _mm256_mul_ps(xm_v, ws2));
                        float* dm = doc_max + eng->tok_to_doc[m0 + r] * 24;
                        _mm256_storeu_ps(dm + 0, _mm256_max_ps(_mm256_loadu_ps(dm + 0), f0));
                        _mm256_storeu_ps(dm + 8, _mm256_max_ps(_mm256_loadu_ps(dm + 8), f1));
                        _mm256_storeu_ps(dm + 16, _mm256_max_ps(_mm256_loadu_ps(dm + 16), f2));
                    }
                }
                const int valid = std::min(24, V - col);
                for (int b = 0; b < B_sub; ++b) {
                    float* dst = eng->doc_scores.data() + static_cast<size_t>(b) * V + col;
                    const float* src = doc_max + b * 24;
                    for (int j = 0; j < valid; ++j) dst[j] = src[j];
                }
            }
        } else {
            quantize_rows_a13_team(eng->hidden_b.data(), sub_T, H, eng->act_s16.data(), eng->act_delta.data());
            const Int8MatrixPack& W = eng->word_emb_i8;
            const int nb_total = W.N24 / 24, kb = H / 2;
            #pragma omp for schedule(static)
            for (int np = 0; np < nb_total; ++np) {
                const int8_t* bp_base = W.packed.data() + static_cast<size_t>(np) * kb * 48;
                const int col = np * 24;
                const __m256 sw0 = _mm256_loadu_ps(W.scale_w.data() + col + 0);
                const __m256 sw1 = _mm256_loadu_ps(W.scale_w.data() + col + 8);
                const __m256 sw2 = _mm256_loadu_ps(W.scale_w.data() + col + 16);
                float doc_max[32 * 24];
                for (int i = 0; i < B_sub * 24; ++i) doc_max[i] = -1e30f;

                for (int m0 = 0; m0 < sub_T; m0 += 4) {
                    const int mr = std::min(4, sub_T - m0);
                    const int32_t* a0 = reinterpret_cast<const int32_t*>(eng->act_s16.data() + static_cast<size_t>(m0 + 0) * H);
                    const int32_t* a1 = (mr > 1) ? reinterpret_cast<const int32_t*>(eng->act_s16.data() + static_cast<size_t>(m0 + 1) * H) : a0;
                    const int32_t* a2 = (mr > 2) ? reinterpret_cast<const int32_t*>(eng->act_s16.data() + static_cast<size_t>(m0 + 2) * H) : a0;
                    const int32_t* a3 = (mr > 3) ? reinterpret_cast<const int32_t*>(eng->act_s16.data() + static_cast<size_t>(m0 + 3) * H) : a0;
                    __m256i acc00 = _mm256_setzero_si256(), acc01 = _mm256_setzero_si256(), acc02 = _mm256_setzero_si256();
                    __m256i acc10 = _mm256_setzero_si256(), acc11 = _mm256_setzero_si256(), acc12 = _mm256_setzero_si256();
                    __m256i acc20 = _mm256_setzero_si256(), acc21 = _mm256_setzero_si256(), acc22 = _mm256_setzero_si256();
                    __m256i acc30 = _mm256_setzero_si256(), acc31 = _mm256_setzero_si256(), acc32 = _mm256_setzero_si256();
                    const int8_t* bp = bp_base;
                    for (int k = 0; k < kb; ++k) {
                        __m256i w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 0)));
                        __m256i w1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 16)));
                        __m256i w2 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bp + 32)));
                        bp += 48;
                        __m256i v0 = _mm256_set1_epi32(a0[k]), v1 = _mm256_set1_epi32(a1[k]), v2 = _mm256_set1_epi32(a2[k]), v3 = _mm256_set1_epi32(a3[k]);
                        acc00 = _mm256_add_epi32(acc00, _mm256_madd_epi16(v0, w0));
                        acc01 = _mm256_add_epi32(acc01, _mm256_madd_epi16(v0, w1));
                        acc02 = _mm256_add_epi32(acc02, _mm256_madd_epi16(v0, w2));
                        acc10 = _mm256_add_epi32(acc10, _mm256_madd_epi16(v1, w0));
                        acc11 = _mm256_add_epi32(acc11, _mm256_madd_epi16(v1, w1));
                        acc12 = _mm256_add_epi32(acc12, _mm256_madd_epi16(v1, w2));
                        acc20 = _mm256_add_epi32(acc20, _mm256_madd_epi16(v2, w0));
                        acc21 = _mm256_add_epi32(acc21, _mm256_madd_epi16(v2, w1));
                        acc22 = _mm256_add_epi32(acc22, _mm256_madd_epi16(v2, w2));
                        acc30 = _mm256_add_epi32(acc30, _mm256_madd_epi16(v3, w0));
                        acc31 = _mm256_add_epi32(acc31, _mm256_madd_epi16(v3, w1));
                        acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(v3, w2));
                    }
                    __m256i* r_arr[4][3] = {{&acc00,&acc01,&acc02},{&acc10,&acc11,&acc12},{&acc20,&acc21,&acc22},{&acc30,&acc31,&acc32}};
                    for (int r = 0; r < mr; ++r) {
                        __m256 d_v = _mm256_set1_ps(eng->act_delta[m0 + r]);
                        __m256 f0 = _mm256_mul_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(*r_arr[r][0]), d_v), sw0);
                        __m256 f1 = _mm256_mul_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(*r_arr[r][1]), d_v), sw1);
                        __m256 f2 = _mm256_mul_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(*r_arr[r][2]), d_v), sw2);
                        float* dm = doc_max + eng->tok_to_doc[m0 + r] * 24;
                        _mm256_storeu_ps(dm + 0, _mm256_max_ps(_mm256_loadu_ps(dm + 0), f0));
                        _mm256_storeu_ps(dm + 8, _mm256_max_ps(_mm256_loadu_ps(dm + 8), f1));
                        _mm256_storeu_ps(dm + 16, _mm256_max_ps(_mm256_loadu_ps(dm + 16), f2));
                    }
                }
                const int valid = std::min(24, V - col);
                for (int b = 0; b < B_sub; ++b) {
                    float* dst = eng->doc_scores.data() + static_cast<size_t>(b) * V + col;
                    const float* src = doc_max + b * 24;
                    for (int j = 0; j < valid; ++j) dst[j] = src[j];
                }
            }
        }

        // Now single pass over V per doc for bias + log1p(relu) + special mask + Top-K
        #pragma omp for schedule(static)
        for (int b = 0; b < B_sub; ++b) {
            const float* drow = eng->doc_scores.data() + static_cast<size_t>(b) * V;
            auto& heap = eng->doc_heaps[doc_start + b];
            for (int vid = 0; vid < V; ++vid) {
                if (eng->is_special[vid]) continue;
                float x = drow[vid] + eng->mlm_bias[vid];
                if (x <= 0.0f) continue;
                float w = std::log1pf(x);
                uint32_t uid = static_cast<uint32_t>(vid);
                if (static_cast<int>(heap.size()) < top_k) {
                    heap.push_back({w, uid});
                    if (static_cast<int>(heap.size()) == top_k) std::make_heap(heap.begin(), heap.end(), cmp_min);
                } else if (w > heap[0].val) {
                    std::pop_heap(heap.begin(), heap.end(), cmp_min);
                    heap.back() = {w, uid};
                    std::push_heap(heap.begin(), heap.end(), cmp_min);
                }
            }
        }
    }
}

}  // namespace

extern "C" {

void sce_config_init(sce_config_t* cfg) {
    if (!cfg) return;
    std::memset(cfg, 0, sizeof(*cfg));
    cfg->device_id = 0;
    cfg->max_batch_size = 512;
    cfg->max_total_tokens = 163840;
    cfg->max_seqlen = 512;
    cfg->precision_mode = 1; // 0=FP32 OpenBLAS, 1=FP16-F16C, 3=INT8-U7, 4=A13W8 (int16 x int8)
    cfg->vocab_tile_size = 0;
    cfg->mlm_token_chunk_size = 512;
    cfg->enable_cuda_graph = 0;
    cfg->num_streams = 0;
}

int sce_engine_create(const sce_config_t* cfg, sce_engine_t** out_engine) {
    if (!cfg || !cfg->model_dir || !out_engine) return SCE_ERR_INVALID_ARG;
    *out_engine = nullptr;
    if (cfg->precision_mode != 0 && cfg->precision_mode != 1 && cfg->precision_mode != 3 && cfg->precision_mode != 4) {
        return SCE_ERR_UNSUPPORTED;
    }

    auto eng = std::make_unique<sce_engine>();
    eng->cfg = *cfg;
    eng->precision_mode = cfg->precision_mode;
    std::string model_dir(cfg->model_dir);
    std::string err;

    if (!sce::load_model_config(model_dir, eng->mcfg, err)) return SCE_ERR_MODEL_FORMAT;
    if (cfg->special_token_ids && cfg->num_special_tokens > 0) {
        eng->mcfg.special_token_ids.assign(cfg->special_token_ids, cfg->special_token_ids + cfg->num_special_tokens);
    }

    int explicit_t = cfg->num_streams;
    if (explicit_t > 1) {
        eng->num_threads = explicit_t;
        eng->mlm_threads = explicit_t;
    } else {
        eng->num_threads = (eng->precision_mode >= 3) ? 12 : 6;
        eng->mlm_threads = (eng->precision_mode == 0) ? 6 : 12;
    }
    eng->max_threads_alloc = std::max(16, std::max(eng->num_threads, eng->mlm_threads));
    omp_set_num_threads(eng->num_threads);
    if (eng->precision_mode == 0) openblas_set_num_threads(eng->num_threads);

    sce::SafetensorsFile sf;
    if (!sf.open(model_dir + "/model.safetensors", err)) return SCE_ERR_IO;

    const int H = eng->mcfg.hidden_size, L = eng->mcfg.num_hidden_layers;
    const int I = eng->mcfg.intermediate_size, V = eng->mcfg.vocab_size;

    {
        std::vector<float> tmp_we;
        if (!sf.read_f32("bert.embeddings.word_embeddings.weight", tmp_we, err)) return SCE_ERR_MODEL_FORMAT;
        if (eng->precision_mode == 0) eng->word_emb = std::move(tmp_we);
        else if (eng->precision_mode == 1) pack_f32_to_f16_16xK(tmp_we.data(), V, H, eng->word_emb_f16, eng->V16);
        else if (eng->precision_mode == 3) pack_f32_to_i8_24xK_4k(tmp_we.data(), V, H, eng->word_emb_i8);
        else pack_f32_to_i8_24xK_2k(tmp_we.data(), V, H, eng->word_emb_i8);
    }

    if (!sf.read_f32("bert.embeddings.position_embeddings.weight", eng->pos_emb, err) ||
        !sf.read_f32("bert.embeddings.token_type_embeddings.weight", eng->type_emb, err) ||
        !sf.read_f32("bert.embeddings.LayerNorm.weight", eng->emb_ln_w, err) ||
        !sf.read_f32("bert.embeddings.LayerNorm.bias", eng->emb_ln_b, err)) return SCE_ERR_MODEL_FORMAT;

    eng->layers.resize(L);
    std::vector<float> q, k, v, tmp;
    for (int l = 0; l < L; ++l) {
        std::string pfx = "bert.encoder.layer." + std::to_string(l);
        auto& lw = eng->layers[l];
        if (!sf.read_f32(pfx + ".attention.self.query.weight", q, err) ||
            !sf.read_f32(pfx + ".attention.self.key.weight", k, err) ||
            !sf.read_f32(pfx + ".attention.self.value.weight", v, err)) return SCE_ERR_MODEL_FORMAT;
        tmp.resize(static_cast<size_t>(3 * H) * H);
        std::memcpy(tmp.data() + static_cast<size_t>(0) * H * H, q.data(), static_cast<size_t>(H) * H * sizeof(float));
        std::memcpy(tmp.data() + static_cast<size_t>(1) * H * H, k.data(), static_cast<size_t>(H) * H * sizeof(float));
        std::memcpy(tmp.data() + static_cast<size_t>(2) * H * H, v.data(), static_cast<size_t>(H) * H * sizeof(float));
        if (eng->precision_mode == 0) lw.qkv_weight = std::move(tmp);
        else if (eng->precision_mode == 1) pack_f32_to_f16_16xK(tmp.data(), 3 * H, H, lw.qkv_w_f16, lw.qkv_n16);
        else if (eng->precision_mode == 3) pack_f32_to_i8_24xK_4k(tmp.data(), 3 * H, H, lw.qkv_i8);
        else pack_f32_to_i8_24xK_2k(tmp.data(), 3 * H, H, lw.qkv_i8);

        if (!sf.read_f32(pfx + ".attention.self.query.bias", q, err) ||
            !sf.read_f32(pfx + ".attention.self.key.bias", k, err) ||
            !sf.read_f32(pfx + ".attention.self.value.bias", v, err)) return SCE_ERR_MODEL_FORMAT;
        lw.qkv_bias.resize(3 * H);
        std::memcpy(lw.qkv_bias.data() + 0 * H, q.data(), H * sizeof(float));
        std::memcpy(lw.qkv_bias.data() + 1 * H, k.data(), H * sizeof(float));
        std::memcpy(lw.qkv_bias.data() + 2 * H, v.data(), H * sizeof(float));

        if (!sf.read_f32(pfx + ".attention.output.dense.weight", tmp, err)) return SCE_ERR_MODEL_FORMAT;
        if (eng->precision_mode == 0) lw.attn_o_w = std::move(tmp);
        else if (eng->precision_mode == 1) pack_f32_to_f16_16xK(tmp.data(), H, H, lw.attn_o_w_f16, lw.attn_o_n16);
        else if (eng->precision_mode == 3) pack_f32_to_i8_24xK_4k(tmp.data(), H, H, lw.attn_o_i8);
        else pack_f32_to_i8_24xK_2k(tmp.data(), H, H, lw.attn_o_i8);

        if (!sf.read_f32(pfx + ".attention.output.dense.bias", lw.attn_o_b, err) ||
            !sf.read_f32(pfx + ".attention.output.LayerNorm.weight", lw.attn_ln_w, err) ||
            !sf.read_f32(pfx + ".attention.output.LayerNorm.bias", lw.attn_ln_b, err)) return SCE_ERR_MODEL_FORMAT;

        if (!sf.read_f32(pfx + ".intermediate.dense.weight", tmp, err)) return SCE_ERR_MODEL_FORMAT;
        if (eng->precision_mode == 0) lw.ff1_w = std::move(tmp);
        else if (eng->precision_mode == 1) pack_f32_to_f16_16xK(tmp.data(), I, H, lw.ff1_w_f16, lw.ff1_n16);
        else if (eng->precision_mode == 3) pack_f32_to_i8_24xK_4k(tmp.data(), I, H, lw.ff1_i8);
        else pack_f32_to_i8_24xK_2k(tmp.data(), I, H, lw.ff1_i8);

        if (!sf.read_f32(pfx + ".intermediate.dense.bias", lw.ff1_b, err)) return SCE_ERR_MODEL_FORMAT;

        if (!sf.read_f32(pfx + ".output.dense.weight", tmp, err)) return SCE_ERR_MODEL_FORMAT;
        if (eng->precision_mode == 0) lw.ff2_w = std::move(tmp);
        else if (eng->precision_mode == 1) pack_f32_to_f16_16xK(tmp.data(), H, I, lw.ff2_w_f16, lw.ff2_n16);
        else if (eng->precision_mode == 3) pack_f32_to_i8_24xK_4k(tmp.data(), H, I, lw.ff2_i8);
        else pack_f32_to_i8_24xK_2k(tmp.data(), H, I, lw.ff2_i8);

        if (!sf.read_f32(pfx + ".output.dense.bias", lw.ff2_b, err) ||
            !sf.read_f32(pfx + ".output.LayerNorm.weight", lw.out_ln_w, err) ||
            !sf.read_f32(pfx + ".output.LayerNorm.bias", lw.out_ln_b, err)) return SCE_ERR_MODEL_FORMAT;
    }

    if (!sf.read_f32("cls.predictions.transform.dense.weight", tmp, err)) return SCE_ERR_MODEL_FORMAT;
    if (eng->precision_mode == 0) eng->mlm_dense_w = std::move(tmp);
    else if (eng->precision_mode == 1) pack_f32_to_f16_16xK(tmp.data(), H, H, eng->mlm_dense_w_f16, eng->mlm_dense_n16);
    else if (eng->precision_mode == 3) pack_f32_to_i8_24xK_4k(tmp.data(), H, H, eng->mlm_dense_i8);
    else pack_f32_to_i8_24xK_2k(tmp.data(), H, H, eng->mlm_dense_i8);

    if (!sf.read_f32("cls.predictions.transform.dense.bias", eng->mlm_dense_b, err) ||
        !sf.read_f32("cls.predictions.transform.LayerNorm.weight", eng->mlm_ln_w, err) ||
        !sf.read_f32("cls.predictions.transform.LayerNorm.bias", eng->mlm_ln_b, err) ||
        !sf.read_f32("cls.predictions.bias", eng->mlm_bias, err)) return SCE_ERR_MODEL_FORMAT;

    eng->is_special.assign(V, 0);
    for (int32_t sid : eng->mcfg.special_token_ids) {
        if (sid >= 0 && sid < V) eng->is_special[sid] = 1;
    }

    eng->cap_batch = std::max(64, cfg->max_batch_size);
    eng->cap_tokens = (eng->precision_mode == 0) ? 4096 : 2048;
    eng->cap_docs_per_micro = (eng->precision_mode == 0) ? eng->cap_batch : 32;
    eng->vocab_tile = (cfg->vocab_tile_size > 0) ? cfg->vocab_tile_size : 2048;
    eng->mlm_token_chunk = (cfg->mlm_token_chunk_size > 0) ? cfg->mlm_token_chunk_size : 512;

    eng->hidden_a.resize(static_cast<size_t>(eng->cap_tokens) * H);
    eng->hidden_b.resize(static_cast<size_t>(eng->cap_tokens) * H);
    eng->qkv_buf.resize(static_cast<size_t>(eng->cap_tokens) * 3 * H);
    eng->attn_out.resize(static_cast<size_t>(eng->cap_tokens) * H);
    eng->ff_buf.resize(static_cast<size_t>(eng->cap_tokens) * I);
    if (eng->precision_mode == 0) {
        eng->mlm_logits.resize(static_cast<size_t>(eng->mlm_token_chunk) * eng->vocab_tile);
        eng->doc_scores.resize(static_cast<size_t>(eng->cap_batch) * eng->vocab_tile);
    } else {
        eng->doc_scores.resize(static_cast<size_t>(eng->cap_docs_per_micro) * V);
    }
    if (eng->precision_mode == 3) {
        eng->act_u8.resize(static_cast<size_t>(eng->cap_tokens) * I);
        eng->act_delta.resize(eng->cap_tokens);
        eng->act_xmin.resize(eng->cap_tokens);
    } else if (eng->precision_mode == 4) {
        eng->act_s16.resize(static_cast<size_t>(eng->cap_tokens) * I);
        eng->act_delta.resize(eng->cap_tokens);
    }
    eng->attn_scratch.resize(static_cast<size_t>(eng->max_threads_alloc) * (3 * 512 * 64 + 512 * 512));
    eng->tok_to_doc.resize(eng->cap_tokens);
    eng->tok_pos.resize(eng->cap_tokens);
    eng->doc_heaps.resize(eng->cap_batch);

    eng->weights_bytes = (eng->pos_emb.size() + eng->type_emb.size() +
                          eng->emb_ln_w.size() + eng->emb_ln_b.size() +
                          eng->mlm_dense_w.size() + eng->mlm_dense_b.size() +
                          eng->mlm_ln_w.size() + eng->mlm_ln_b.size() +
                          eng->mlm_bias.size() + eng->word_emb.size() +
                          eng->word_emb_i8.scale_w.size() + eng->word_emb_i8.w_sum.size() +
                          eng->mlm_dense_i8.scale_w.size() + eng->mlm_dense_i8.w_sum.size()) * sizeof(float) +
                         (eng->word_emb_f16.size() + eng->mlm_dense_w_f16.size()) * sizeof(uint16_t) +
                         eng->word_emb_i8.packed.size() + eng->mlm_dense_i8.packed.size();
    for (const auto& lw : eng->layers) {
        eng->weights_bytes += (lw.qkv_weight.size() + lw.qkv_bias.size() + lw.attn_o_w.size() +
                               lw.attn_o_b.size() + lw.attn_ln_w.size() + lw.attn_ln_b.size() +
                               lw.ff1_w.size() + lw.ff1_b.size() + lw.ff2_w.size() +
                               lw.ff2_b.size() + lw.out_ln_w.size() + lw.out_ln_b.size() +
                               lw.qkv_i8.scale_w.size() + lw.qkv_i8.w_sum.size() +
                               lw.attn_o_i8.scale_w.size() + lw.attn_o_i8.w_sum.size() +
                               lw.ff1_i8.scale_w.size() + lw.ff1_i8.w_sum.size() +
                               lw.ff2_i8.scale_w.size() + lw.ff2_i8.w_sum.size()) * sizeof(float) +
                              (lw.qkv_w_f16.size() + lw.attn_o_w_f16.size() +
                               lw.ff1_w_f16.size() + lw.ff2_w_f16.size()) * sizeof(uint16_t) +
                              lw.qkv_i8.packed.size() + lw.attn_o_i8.packed.size() +
                              lw.ff1_i8.packed.size() + lw.ff2_i8.packed.size();
    }
    eng->workspace_bytes = (eng->hidden_a.size() + eng->hidden_b.size() + eng->qkv_buf.size() +
                            eng->attn_out.size() + eng->ff_buf.size() + eng->mlm_logits.size() +
                            eng->doc_scores.size() + eng->act_delta.size() + eng->act_xmin.size() +
                            eng->attn_scratch.size()) * sizeof(float) +
                           eng->act_u8.size() + eng->act_s16.size() * sizeof(int16_t);

    if (eng->precision_mode == 0) {
        eng->backend_name = "cpu-avx2-fp32-iter1-varlen-openblas-nt" + std::to_string(eng->num_threads);
    } else if (eng->precision_mode == 1) {
        eng->backend_name = "cpu-avx2-fp16-iter2b-f16c-persistent-nt" + std::to_string(eng->num_threads) + "_" + std::to_string(eng->mlm_threads);
    } else if (eng->precision_mode == 3) {
        eng->backend_name = "cpu-avx2-int8-u7-iter3b-persistent-nt" + std::to_string(eng->num_threads) + "_" + std::to_string(eng->mlm_threads);
    } else {
        eng->backend_name = "cpu-avx2-a13w8-iter4-maddwd-persistent-nt" + std::to_string(eng->num_threads) + "_" + std::to_string(eng->mlm_threads);
    }
    *out_engine = eng.release();
    return SCE_OK;
}

int sce_engine_encode_packed_topk(
    sce_engine_t* engine,
    const int32_t* token_ids, const int32_t* cu_seqlens,
    int32_t batch_size, int32_t max_seqlen, int32_t top_k,
    uint32_t* out_term_ids, float* out_weights, int32_t* out_counts
) {
    if (!engine || !token_ids || !cu_seqlens || !out_term_ids || !out_weights || !out_counts) return SCE_ERR_INVALID_ARG;
    if (batch_size <= 0 || max_seqlen <= 0 || max_seqlen > engine->mcfg.max_position_embeddings || top_k <= 0) return SCE_ERR_INVALID_ARG;
    if (cu_seqlens[0] != 0) return SCE_ERR_INVALID_ARG;
    const int32_t total_tokens = cu_seqlens[batch_size];
    if (total_tokens <= 0) return SCE_ERR_INVALID_ARG;
    if (batch_size > engine->cap_batch) {
        engine->last_error = "batch_size exceeds pre-allocated cap_batch";
        return SCE_ERR_CAPACITY;
    }
    for (int32_t b = 0; b < batch_size; ++b) {
        int32_t len = cu_seqlens[b + 1] - cu_seqlens[b];
        if (len <= 0 || len > engine->mcfg.max_position_embeddings) return SCE_ERR_INVALID_ARG;
    }

    double t_start = now_ms(), emb_ms = 0.0, bert_ms = 0.0, mlm_ms = 0.0;
    for (int32_t b = 0; b < batch_size; ++b) {
        engine->doc_heaps[b].clear();
        engine->doc_heaps[b].reserve(top_k);
    }

    int32_t d0 = 0;
    while (d0 < batch_size) {
        int32_t tok0 = cu_seqlens[d0], d1 = d0;
        while (d1 < batch_size &&
               (d1 - d0) < engine->cap_docs_per_micro &&
               (cu_seqlens[d1 + 1] - tok0) <= engine->cap_tokens) {
            ++d1;
        }
        if (d1 == d0) d1 = d0 + 1;
        int32_t sub_T = cu_seqlens[d1] - tok0;

        double t0 = now_ms();
        run_emb_ln(engine, token_ids, cu_seqlens, d0, d1, tok0, sub_T);
        double t1 = now_ms();
        run_bert_and_mlm_transform(engine, d0, d1, cu_seqlens, tok0, sub_T);
        double t2 = now_ms();
        if (engine->precision_mode == 0) run_mlm_pool_topk_fp32(engine, d0, d1, cu_seqlens, tok0, sub_T, top_k);
        else run_mlm_pool_topk_tiled(engine, d0, d1, cu_seqlens, tok0, sub_T, top_k);
        double t3 = now_ms();

        emb_ms += (t1 - t0); bert_ms += (t2 - t1); mlm_ms += (t3 - t2);
        d0 = d1;
    }

    #pragma omp parallel for num_threads(engine->num_threads) schedule(static)
    for (int32_t b = 0; b < batch_size; ++b) {
        auto& h = engine->doc_heaps[b];
        std::sort(h.begin(), h.end(), [](const TopKItem& a, const TopKItem& b) {
            if (a.val != b.val) return a.val > b.val;
            return a.id < b.id;
        });
        int32_t cnt = static_cast<int32_t>(h.size());
        out_counts[b] = cnt;
        uint32_t* ids_dst = out_term_ids + static_cast<size_t>(b) * top_k;
        float* val_dst = out_weights + static_cast<size_t>(b) * top_k;
        for (int32_t j = 0; j < cnt; ++j) { ids_dst[j] = h[j].id; val_dst[j] = h[j].val; }
        for (int32_t j = cnt; j < top_k; ++j) { ids_dst[j] = 0; val_dst[j] = 0.0f; }
    }

    double t_end = now_ms();
    engine->last_stats.h2d_ms = 0.0;
    engine->last_stats.embedding_ms = emb_ms;
    engine->last_stats.bert_12l_ms = bert_ms;
    engine->last_stats.mlm_pool_topk_ms = mlm_ms;
    engine->last_stats.d2h_ms = 0.0;
    engine->last_stats.total_gpu_ms = (t_end - t_start);
    engine->last_stats.last_batch_size = batch_size;
    engine->last_stats.last_total_tokens = total_tokens;
    engine->last_stats.last_max_seqlen = max_seqlen;
    engine->last_stats.weights_vram_bytes = engine->weights_bytes;
    engine->last_stats.workspace_vram_bytes = engine->workspace_bytes;
    engine->last_stats.total_vram_bytes = engine->weights_bytes + engine->workspace_bytes;
    return SCE_OK;
}

int sce_engine_encode_packed_topk_pipelined(
    sce_engine_t* engine, const int32_t* token_ids, const int32_t* cu_seqlens,
    int32_t batch_size, int32_t max_seqlen, int32_t top_k, int32_t /*micro*/,
    uint32_t* out_term_ids, float* out_weights, int32_t* out_counts
) {
    return sce_engine_encode_packed_topk(engine, token_ids, cu_seqlens, batch_size, max_seqlen, top_k, out_term_ids, out_weights, out_counts);
}

int sce_engine_encode_packed_dense(sce_engine_t* engine, const int32_t*, const int32_t*, int32_t, int32_t, float*) {
    if (engine) engine->last_error = "dense output not supported on CPU tiled engine";
    return SCE_ERR_UNSUPPORTED;
}

int32_t sce_engine_vocab_size(const sce_engine_t* engine) { return engine ? engine->mcfg.vocab_size : 0; }
int32_t sce_engine_max_seqlen(const sce_engine_t* engine) { return engine ? engine->mcfg.max_position_embeddings : 0; }
const char* sce_engine_backend_name(const sce_engine_t* engine) { return engine ? engine->backend_name.c_str() : ""; }
int sce_engine_get_last_stats(const sce_engine_t* engine, sce_perf_stats_t* out_stats) {
    if (!engine || !out_stats) return SCE_ERR_INVALID_ARG;
    *out_stats = engine->last_stats;
    return SCE_OK;
}
const char* sce_engine_last_error(const sce_engine_t* engine) { return engine ? engine->last_error.c_str() : ""; }
const char* sce_status_string(int status) {
    switch (status) {
        case SCE_OK: return "SCE_OK"; case SCE_ERR_INVALID_ARG: return "SCE_ERR_INVALID_ARG";
        case SCE_ERR_IO: return "SCE_ERR_IO"; case SCE_ERR_MODEL_FORMAT: return "SCE_ERR_MODEL_FORMAT";
        case SCE_ERR_CUDA: return "SCE_ERR_CUDA"; case SCE_ERR_CUBLAS: return "SCE_ERR_CUBLAS";
        case SCE_ERR_OOM: return "SCE_ERR_OOM"; case SCE_ERR_CAPACITY: return "SCE_ERR_CAPACITY";
        case SCE_ERR_UNSUPPORTED: return "SCE_ERR_UNSUPPORTED"; default: return "SCE_ERR_UNKNOWN";
    }
}
void sce_engine_destroy(sce_engine_t* engine) { delete engine; }

}  // extern "C"
