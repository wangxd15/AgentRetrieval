#include "cuda_kernels.cuh"

#include <cfloat>
#include <cmath>

namespace sce {
namespace {

constexpr float kSqrt2Inv = 0.7071067811865475f;
constexpr float kLog2E = 1.4426950408889634f;
constexpr float kNegInf = -1.0e30f;

template <typename T>
__device__ __forceinline__ float to_f32(T x);
template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 x) {
    return __bfloat162float(x);
}
template <>
__device__ __forceinline__ float to_f32<__half>(__half x) {
    return __half2float(x);
}

template <typename T>
__device__ __forceinline__ T from_f32(float x);
template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float x) {
    return __float2bfloat16(x);
}
template <>
__device__ __forceinline__ __half from_f32<__half>(float x) {
    return __float2half_rn(x);
}

template <typename T>
__device__ __forceinline__ uint32_t pack_2(float a, float b);
template <>
__device__ __forceinline__ uint32_t pack_2<__nv_bfloat16>(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}
template <>
__device__ __forceinline__ uint32_t pack_2<__half>(float a, float b) {
    __half2 v = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&dst)[4], const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
        : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&dst)[4], const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
        : "r"(addr));
}

template <typename T>
__device__ __forceinline__ void mma_m16n8k16(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], const float (&c)[4]);

template <>
__device__ __forceinline__ void mma_m16n8k16<__nv_bfloat16>(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], const float (&c)[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

template <>
__device__ __forceinline__ void mma_m16n8k16<__half>(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], const float (&c)[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ int swz64(int r, int c) {
    return c ^ ((r & 7) << 3);
}

// ---------------------------------------------------------------------------
// 1. Convert F32 -> BF16 / FP16
// ---------------------------------------------------------------------------
template <typename T>
__global__ void convert_f32_to_t_kernel(const float* __restrict__ src, T* __restrict__ dst, int64_t n) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = from_f32<T>(src[idx]);
    }
}

// ---------------------------------------------------------------------------
// 2. Build pos_ids and doc_ids from cu_seqlens
// ---------------------------------------------------------------------------
__global__ void build_varlen_metadata_kernel(
    const int32_t* __restrict__ cu_seqlens,
    int32_t tok_base,
    int32_t batch_size,
    int32_t* __restrict__ pos_ids,
    int32_t* __restrict__ doc_ids) {
    int32_t b = blockIdx.x;
    if (b >= batch_size) return;
    int32_t start = cu_seqlens[b] - tok_base;
    int32_t len = cu_seqlens[b + 1] - cu_seqlens[b];
    for (int32_t i = threadIdx.x; i < len; i += blockDim.x) {
        pos_ids[start + i] = i;
        if (doc_ids) doc_ids[start + i] = b;
    }
}

// ---------------------------------------------------------------------------
// 3. Fused Embedding Lookup + Position + Type0 + LayerNorm (H = 768)
// ---------------------------------------------------------------------------
template <typename T>
__global__ void fused_embedding_ln_kernel(
    const int32_t* __restrict__ token_ids,
    const int32_t* __restrict__ pos_ids,
    const T* __restrict__ word_emb,
    const float* __restrict__ pos_emb,
    const float* __restrict__ type0_emb,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    float eps,
    int32_t total_tokens,
    int32_t hidden_size,
    float* __restrict__ out_x_f32,
    T* __restrict__ out_x_act) {
    int32_t t = blockIdx.x;
    if (t >= total_tokens) return;

    int32_t tid = threadIdx.x;
    int32_t col4 = tid * 4;
    int32_t tok = token_ids[t];
    int32_t pos = pos_ids[t];

    const uint2 w_packed = *reinterpret_cast<const uint2*>(word_emb + static_cast<int64_t>(tok) * hidden_size + col4);
    const T* w_el = reinterpret_cast<const T*>(&w_packed);
    const float4 p_val = *reinterpret_cast<const float4*>(pos_emb + static_cast<int64_t>(pos) * hidden_size + col4);
    const float4 t_val = *reinterpret_cast<const float4*>(type0_emb + col4);

    float v0 = to_f32<T>(w_el[0]) + p_val.x + t_val.x;
    float v1 = to_f32<T>(w_el[1]) + p_val.y + t_val.y;
    float v2 = to_f32<T>(w_el[2]) + p_val.z + t_val.z;
    float v3 = to_f32<T>(w_el[3]) + p_val.w + t_val.w;

    float local_sum = v0 + v1 + v2 + v3;
    float local_sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum += __shfl_xor_sync(0xffffffff, local_sum, offset);
        local_sq += __shfl_xor_sync(0xffffffff, local_sq, offset);
    }

    __shared__ float smem_sum[6];
    __shared__ float smem_sq[6];
    int warp_id = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) {
        smem_sum[warp_id] = local_sum;
        smem_sq[warp_id] = local_sq;
    }
    __syncthreads();

    __shared__ float s_mean, s_inv_std;
    if (tid == 0) {
        float tot_sum = 0.0f, tot_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 6; ++w) {
            tot_sum += smem_sum[w];
            tot_sq += smem_sq[w];
        }
        float mean = tot_sum / static_cast<float>(hidden_size);
        float var = fmaxf(0.0f, tot_sq / static_cast<float>(hidden_size) - mean * mean);
        s_mean = mean;
        s_inv_std = rsqrtf(var + eps);
    }
    __syncthreads();

    float mean = s_mean;
    float inv_std = s_inv_std;
    const float4 gw = *reinterpret_cast<const float4*>(ln_w + col4);
    const float4 gb = *reinterpret_cast<const float4*>(ln_b + col4);

    float4 out4;
    out4.x = (v0 - mean) * inv_std * gw.x + gb.x;
    out4.y = (v1 - mean) * inv_std * gw.y + gb.y;
    out4.z = (v2 - mean) * inv_std * gw.z + gb.z;
    out4.w = (v3 - mean) * inv_std * gw.w + gb.w;

    int64_t off = static_cast<int64_t>(t) * hidden_size + col4;
    *reinterpret_cast<float4*>(out_x_f32 + off) = out4;

    T out_el[4];
    out_el[0] = from_f32<T>(out4.x);
    out_el[1] = from_f32<T>(out4.y);
    out_el[2] = from_f32<T>(out4.z);
    out_el[3] = from_f32<T>(out4.w);
    *reinterpret_cast<uint2*>(out_x_act + off) = *reinterpret_cast<const uint2*>(out_el);
}

// ---------------------------------------------------------------------------
// 4. Varlen Tiled FlashAttention-2 with Tensor Core m16n8k16 (D=64, 12 heads)
// ---------------------------------------------------------------------------
template <typename T>
__global__ void __launch_bounds__(128) varlen_flash_attn_mma_kernel(
    const T* __restrict__ qkv,
    const int32_t* __restrict__ cu_seqlens,
    int32_t tok_base,
    int32_t batch_size,
    int32_t num_heads,
    int32_t head_dim,
    T* __restrict__ attn_out) {
    const int32_t q_tile_idx = blockIdx.x;
    const int32_t h = blockIdx.y;
    const int32_t b = blockIdx.z;
    if (b >= batch_size) return;

    const int32_t doc_start = cu_seqlens[b] - tok_base;
    const int32_t seqlen = cu_seqlens[b + 1] - cu_seqlens[b];
    const int32_t q_start = q_tile_idx * 64;
    if (q_start >= seqlen) return;

    const int32_t tid = threadIdx.x;
    const int32_t warp_id = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t group_id = lane >> 2;
    const int32_t tid_in_grp = lane & 3;
    const int32_t qkv_stride = 3 * num_heads * head_dim;
    const int32_t out_stride = num_heads * head_dim;
    const int32_t h_off = h * head_dim;

    __shared__ __align__(128) T smem_K[64][64];
    __shared__ __align__(128) T smem_V[64][64];

    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        int idx8 = tid + step * 128;
        int r = idx8 >> 3;
        int c = (idx8 & 7) << 3;
        int q_row = q_start + r;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (q_row < seqlen) {
            const T* gptr = qkv + static_cast<int64_t>(doc_start + q_row) * qkv_stride + h_off + c;
            val = *reinterpret_cast<const uint4*>(gptr);
        }
        *reinterpret_cast<uint4*>(&smem_K[r][swz64(r, c)]) = val;
    }
    __syncthreads();

    uint32_t R_Q[4][4];
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        int r = warp_id * 16 + (lane & 15);
        int c = kt * 16 + ((lane >> 4) << 3);
        ldmatrix_x4(R_Q[kt], &smem_K[r][swz64(r, c)]);
    }
    __syncthreads();

    float R_O[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        R_O[j][0] = 0.0f; R_O[j][1] = 0.0f; R_O[j][2] = 0.0f; R_O[j][3] = 0.0f;
    }
    float row_m0 = kNegInf, row_m1 = kNegInf;
    float row_l0 = 0.0f, row_l1 = 0.0f;

    const float scale_log2 = (1.0f / sqrtf(static_cast<float>(head_dim))) * kLog2E;
    const int32_t num_kv_tiles = (seqlen + 63) >> 6;

    for (int32_t kv_tile = 0; kv_tile < num_kv_tiles; ++kv_tile) {
        const int32_t k_start = kv_tile * 64;

        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int idx8 = tid + step * 128;
            int r = idx8 >> 3;
            int c = (idx8 & 7) << 3;
            int kv_row = k_start + r;
            uint4 vk = make_uint4(0, 0, 0, 0);
            uint4 vv = make_uint4(0, 0, 0, 0);
            if (kv_row < seqlen) {
                const T* base = qkv + static_cast<int64_t>(doc_start + kv_row) * qkv_stride + h_off + c;
                vk = *reinterpret_cast<const uint4*>(base + out_stride);
                vv = *reinterpret_cast<const uint4*>(base + 2 * out_stride);
            }
            *reinterpret_cast<uint4*>(&smem_K[r][swz64(r, c)]) = vk;
            *reinterpret_cast<uint4*>(&smem_V[r][swz64(r, c)]) = vv;
        }
        __syncthreads();

        float R_S[8][4];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            R_S[j][0] = 0.0f; R_S[j][1] = 0.0f; R_S[j][2] = 0.0f; R_S[j][3] = 0.0f;
        }

        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            #pragma unroll
            for (int j2 = 0; j2 < 8; j2 += 2) {
                uint32_t B_k[4];
                int r = j2 * 8 + (lane & 15);
                int c = kt * 16 + ((lane >> 4) << 3);
                ldmatrix_x4(B_k, &smem_K[r][swz64(r, c)]);
                uint32_t b0[2] = {B_k[0], B_k[2]};
                uint32_t b1[2] = {B_k[1], B_k[3]};
                mma_m16n8k16<T>(R_S[j2], R_Q[kt], b0, R_S[j2]);
                mma_m16n8k16<T>(R_S[j2 + 1], R_Q[kt], b1, R_S[j2 + 1]);
            }
        }

        float m0_tile = kNegInf, m1_tile = kNegInf;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int col_base = k_start + j * 8 + tid_in_grp * 2;
            float s0 = (col_base < seqlen) ? (R_S[j][0] * scale_log2) : kNegInf;
            float s1 = (col_base + 1 < seqlen) ? (R_S[j][1] * scale_log2) : kNegInf;
            float s2 = (col_base < seqlen) ? (R_S[j][2] * scale_log2) : kNegInf;
            float s3 = (col_base + 1 < seqlen) ? (R_S[j][3] * scale_log2) : kNegInf;
            R_S[j][0] = s0; R_S[j][1] = s1; R_S[j][2] = s2; R_S[j][3] = s3;
            m0_tile = fmaxf(m0_tile, fmaxf(s0, s1));
            m1_tile = fmaxf(m1_tile, fmaxf(s2, s3));
        }

        m0_tile = fmaxf(m0_tile, __shfl_xor_sync(0xffffffff, m0_tile, 1));
        m0_tile = fmaxf(m0_tile, __shfl_xor_sync(0xffffffff, m0_tile, 2));
        m1_tile = fmaxf(m1_tile, __shfl_xor_sync(0xffffffff, m1_tile, 1));
        m1_tile = fmaxf(m1_tile, __shfl_xor_sync(0xffffffff, m1_tile, 2));

        float m0_new = fmaxf(row_m0, m0_tile);
        float m1_new = fmaxf(row_m1, m1_tile);
        float alpha0 = exp2f(row_m0 - m0_new);
        float alpha1 = exp2f(row_m1 - m1_new);
        row_m0 = m0_new;
        row_m1 = m1_new;

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            R_O[j][0] *= alpha0;
            R_O[j][1] *= alpha0;
            R_O[j][2] *= alpha1;
            R_O[j][3] *= alpha1;
        }

        float l0_tile = 0.0f, l1_tile = 0.0f;
        uint32_t R_P[4][4];
        #pragma unroll
        for (int k_bc = 0; k_bc < 4; ++k_bc) {
            int j0 = k_bc * 2;
            int j1 = j0 + 1;
            float p00 = exp2f(R_S[j0][0] - m0_new);
            float p01 = exp2f(R_S[j0][1] - m0_new);
            float p10 = exp2f(R_S[j0][2] - m1_new);
            float p11 = exp2f(R_S[j0][3] - m1_new);
            float q00 = exp2f(R_S[j1][0] - m0_new);
            float q01 = exp2f(R_S[j1][1] - m0_new);
            float q10 = exp2f(R_S[j1][2] - m1_new);
            float q11 = exp2f(R_S[j1][3] - m1_new);

            l0_tile += p00 + p01 + q00 + q01;
            l1_tile += p10 + p11 + q10 + q11;

            R_P[k_bc][0] = pack_2<T>(p00, p01);
            R_P[k_bc][1] = pack_2<T>(p10, p11);
            R_P[k_bc][2] = pack_2<T>(q00, q01);
            R_P[k_bc][3] = pack_2<T>(q10, q11);
        }

        l0_tile += __shfl_xor_sync(0xffffffff, l0_tile, 1);
        l0_tile += __shfl_xor_sync(0xffffffff, l0_tile, 2);
        l1_tile += __shfl_xor_sync(0xffffffff, l1_tile, 1);
        l1_tile += __shfl_xor_sync(0xffffffff, l1_tile, 2);

        row_l0 = row_l0 * alpha0 + l0_tile;
        row_l1 = row_l1 * alpha1 + l1_tile;

        #pragma unroll
        for (int k_bc = 0; k_bc < 4; ++k_bc) {
            #pragma unroll
            for (int dt = 0; dt < 8; dt += 2) {
                uint32_t B_v[4];
                int r = k_bc * 16 + (lane & 15);
                int c = dt * 8 + ((lane >> 4) << 3);
                ldmatrix_x4_trans(B_v, &smem_V[r][swz64(r, c)]);
                uint32_t bv0[2] = {B_v[0], B_v[1]};
                uint32_t bv1[2] = {B_v[2], B_v[3]};
                mma_m16n8k16<T>(R_O[dt], R_P[k_bc], bv0, R_O[dt]);
                mma_m16n8k16<T>(R_O[dt + 1], R_P[k_bc], bv1, R_O[dt + 1]);
            }
        }
        __syncthreads();
    }

    float inv_l0 = (row_l0 > 0.0f) ? (1.0f / row_l0) : 0.0f;
    float inv_l1 = (row_l1 > 0.0f) ? (1.0f / row_l1) : 0.0f;
    int r0 = warp_id * 16 + group_id;
    int r1 = r0 + 8;

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tid_in_grp * 2;
        uint32_t o0 = pack_2<T>(R_O[j][0] * inv_l0, R_O[j][1] * inv_l0);
        uint32_t o1 = pack_2<T>(R_O[j][2] * inv_l1, R_O[j][3] * inv_l1);
        *reinterpret_cast<uint32_t*>(&smem_K[r0][swz64(r0, col)]) = o0;
        *reinterpret_cast<uint32_t*>(&smem_K[r1][swz64(r1, col)]) = o1;
    }
    __syncthreads();

    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        int idx8 = tid + step * 128;
        int r = idx8 >> 3;
        int c = (idx8 & 7) << 3;
        int q_row = q_start + r;
        if (q_row < seqlen) {
            uint4 val = *reinterpret_cast<const uint4*>(&smem_K[r][swz64(r, c)]);
            *reinterpret_cast<uint4*>(attn_out + static_cast<int64_t>(doc_start + q_row) * out_stride + h_off + c) = val;
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Fused Bias + Residual + LayerNorm (H = 768, 192 threads/block)
// ---------------------------------------------------------------------------
template <typename T>
__global__ void bias_residual_ln_kernel(
    const float* __restrict__ inp_f32,
    const float* __restrict__ bias,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    float eps,
    int32_t total_tokens,
    int32_t hidden_size,
    float* __restrict__ x_f32_inout,
    T* __restrict__ x_act_out) {
    int32_t t = blockIdx.x;
    if (t >= total_tokens) return;

    int32_t tid = threadIdx.x;
    int32_t col4 = tid * 4;
    int64_t off = static_cast<int64_t>(t) * hidden_size + col4;

    const float4 in4 = *reinterpret_cast<const float4*>(inp_f32 + off);
    const float4 res4 = *reinterpret_cast<const float4*>(x_f32_inout + off);
    const float4 b_val = *reinterpret_cast<const float4*>(bias + col4);

    float v0 = in4.x + b_val.x + res4.x;
    float v1 = in4.y + b_val.y + res4.y;
    float v2 = in4.z + b_val.z + res4.z;
    float v3 = in4.w + b_val.w + res4.w;

    float local_sum = v0 + v1 + v2 + v3;
    float local_sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum += __shfl_xor_sync(0xffffffff, local_sum, offset);
        local_sq += __shfl_xor_sync(0xffffffff, local_sq, offset);
    }

    __shared__ float smem_sum[6];
    __shared__ float smem_sq[6];
    int warp_id = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) {
        smem_sum[warp_id] = local_sum;
        smem_sq[warp_id] = local_sq;
    }
    __syncthreads();

    __shared__ float s_mean, s_inv_std;
    if (tid == 0) {
        float tot_sum = 0.0f, tot_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 6; ++w) {
            tot_sum += smem_sum[w];
            tot_sq += smem_sq[w];
        }
        float mean = tot_sum / static_cast<float>(hidden_size);
        float var = fmaxf(0.0f, tot_sq / static_cast<float>(hidden_size) - mean * mean);
        s_mean = mean;
        s_inv_std = rsqrtf(var + eps);
    }
    __syncthreads();

    float mean = s_mean;
    float inv_std = s_inv_std;
    const float4 gw = *reinterpret_cast<const float4*>(ln_w + col4);
    const float4 gb = *reinterpret_cast<const float4*>(ln_b + col4);

    float4 out4;
    out4.x = (v0 - mean) * inv_std * gw.x + gb.x;
    out4.y = (v1 - mean) * inv_std * gw.y + gb.y;
    out4.z = (v2 - mean) * inv_std * gw.z + gb.z;
    out4.w = (v3 - mean) * inv_std * gw.w + gb.w;

    *reinterpret_cast<float4*>(x_f32_inout + off) = out4;

    T out_el[4];
    out_el[0] = from_f32<T>(out4.x);
    out_el[1] = from_f32<T>(out4.y);
    out_el[2] = from_f32<T>(out4.z);
    out_el[3] = from_f32<T>(out4.w);
    *reinterpret_cast<uint2*>(x_act_out + off) = *reinterpret_cast<const uint2*>(out_el);
}

// ---------------------------------------------------------------------------
// 6. Fused In-place Bias + Exact GELU (dim = 3072, vectorized by 8 / 128-bit)
// ---------------------------------------------------------------------------
template <typename T>
__global__ void bias_gelu_inplace_kernel(
    T* __restrict__ data,
    const float* __restrict__ bias,
    int32_t total_tokens,
    int32_t dim) {
    int64_t idx8 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t cols8 = dim >> 3;
    int64_t total8 = static_cast<int64_t>(total_tokens) * cols8;
    if (idx8 >= total8) return;

    int32_t col8 = static_cast<int32_t>((idx8 % cols8) << 3);
    uint4 pk = *reinterpret_cast<const uint4*>(data + (idx8 << 3));
    const T* els = reinterpret_cast<const T*>(&pk);
    const float4 bv0 = *reinterpret_cast<const float4*>(bias + col8);
    const float4 bv1 = *reinterpret_cast<const float4*>(bias + col8 + 4);

    float v[8];
    v[0] = to_f32<T>(els[0]) + bv0.x;
    v[1] = to_f32<T>(els[1]) + bv0.y;
    v[2] = to_f32<T>(els[2]) + bv0.z;
    v[3] = to_f32<T>(els[3]) + bv0.w;
    v[4] = to_f32<T>(els[4]) + bv1.x;
    v[5] = to_f32<T>(els[5]) + bv1.y;
    v[6] = to_f32<T>(els[6]) + bv1.z;
    v[7] = to_f32<T>(els[7]) + bv1.w;

    T out_el[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float g = 0.5f * v[i] * (1.0f + erff(v[i] * kSqrt2Inv));
        out_el[i] = from_f32<T>(g);
    }
    *reinterpret_cast<uint4*>(data + (idx8 << 3)) = *reinterpret_cast<const uint4*>(out_el);
}

// ---------------------------------------------------------------------------
// 7. Fused MLM Transform Bias + Exact GELU + LayerNorm (H = 768, 192 threads)
// ---------------------------------------------------------------------------
template <typename T>
__global__ void mlm_transform_gelu_ln_kernel(
    const float* __restrict__ inp_f32,
    const float* __restrict__ bias,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    float eps,
    int32_t total_tokens,
    int32_t hidden_size,
    T* __restrict__ out_act) {
    int32_t t = blockIdx.x;
    if (t >= total_tokens) return;

    int32_t tid = threadIdx.x;
    int32_t col4 = tid * 4;
    int64_t off = static_cast<int64_t>(t) * hidden_size + col4;

    const float4 in4 = *reinterpret_cast<const float4*>(inp_f32 + off);
    const float4 bv = *reinterpret_cast<const float4*>(bias + col4);

    float v0 = in4.x + bv.x;
    float v1 = in4.y + bv.y;
    float v2 = in4.z + bv.z;
    float v3 = in4.w + bv.w;

    v0 = 0.5f * v0 * (1.0f + erff(v0 * kSqrt2Inv));
    v1 = 0.5f * v1 * (1.0f + erff(v1 * kSqrt2Inv));
    v2 = 0.5f * v2 * (1.0f + erff(v2 * kSqrt2Inv));
    v3 = 0.5f * v3 * (1.0f + erff(v3 * kSqrt2Inv));

    float local_sum = v0 + v1 + v2 + v3;
    float local_sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_sum += __shfl_xor_sync(0xffffffff, local_sum, offset);
        local_sq += __shfl_xor_sync(0xffffffff, local_sq, offset);
    }

    __shared__ float smem_sum[6];
    __shared__ float smem_sq[6];
    int warp_id = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) {
        smem_sum[warp_id] = local_sum;
        smem_sq[warp_id] = local_sq;
    }
    __syncthreads();

    __shared__ float s_mean, s_inv_std;
    if (tid == 0) {
        float tot_sum = 0.0f, tot_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 6; ++w) {
            tot_sum += smem_sum[w];
            tot_sq += smem_sq[w];
        }
        float mean = tot_sum / static_cast<float>(hidden_size);
        float var = fmaxf(0.0f, tot_sq / static_cast<float>(hidden_size) - mean * mean);
        s_mean = mean;
        s_inv_std = rsqrtf(var + eps);
    }
    __syncthreads();

    float mean = s_mean;
    float inv_std = s_inv_std;
    const float4 gw = *reinterpret_cast<const float4*>(ln_w + col4);
    const float4 gb = *reinterpret_cast<const float4*>(ln_b + col4);

    T out_el[4];
    out_el[0] = from_f32<T>((v0 - mean) * inv_std * gw.x + gb.x);
    out_el[1] = from_f32<T>((v1 - mean) * inv_std * gw.y + gb.y);
    out_el[2] = from_f32<T>((v2 - mean) * inv_std * gw.z + gb.z);
    out_el[3] = from_f32<T>((v3 - mean) * inv_std * gw.w + gb.w);
    *reinterpret_cast<uint2*>(out_act + off) = *reinterpret_cast<const uint2*>(out_el);
}

// ---------------------------------------------------------------------------
// 8. Segment-max + Bias + ReLU + log1p + Special Mask over [T_sub, logits_ld]
// ---------------------------------------------------------------------------
template <typename T>
__global__ void segment_max_bias_relu_log1p_kernel(
    const T* __restrict__ logits,
    int32_t logits_ld,
    const float* __restrict__ mlm_bias,
    const uint8_t* __restrict__ special_mask,
    const int32_t* __restrict__ cu_seqlens,
    int32_t tok_base,
    int32_t batch_sub,
    int32_t vocab_size,
    float* __restrict__ out_scores) {
    int32_t v = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (b >= batch_sub || v >= vocab_size) return;

    if (special_mask[v]) {
        out_scores[static_cast<int64_t>(b) * vocab_size + v] = 0.0f;
        return;
    }

    int32_t t0 = cu_seqlens[b] - tok_base;
    int32_t t1 = cu_seqlens[b + 1] - tok_base;
    float mx = -FLT_MAX;
    for (int32_t t = t0; t < t1; ++t) {
        float val = to_f32<T>(logits[static_cast<int64_t>(t) * logits_ld + v]);
        mx = fmaxf(mx, val);
    }
    out_scores[static_cast<int64_t>(b) * vocab_size + v] = log1pf(fmaxf(0.0f, mx + mlm_bias[v]));
}

// ---------------------------------------------------------------------------
// 9. Exact Row-wise Top-K (k <= 256/1024)
// ---------------------------------------------------------------------------
__device__ __forceinline__ bool is_better(float va, uint32_t ia, float vb, uint32_t ib) {
    if (va != vb) return va > vb;
    return ia < ib;
}

__device__ void block_bitonic_sort_desc(float* s_vals, uint32_t* s_ids, int32_t n_pow2) {
    int tid = threadIdx.x;
    for (int k = 2; k <= n_pow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n_pow2; i += blockDim.x) {
                int ixj = i ^ j;
                if (ixj > i) {
                    bool dir_desc = ((i & k) == 0);
                    float vi = s_vals[i], vj = s_vals[ixj];
                    uint32_t idi = s_ids[i], idj = s_ids[ixj];
                    bool better_ij = is_better(vi, idi, vj, idj);
                    bool swap_needed = dir_desc ? (!better_ij) : better_ij;
                    if (swap_needed) {
                        s_vals[i] = vj; s_vals[ixj] = vi;
                        s_ids[i] = idj; s_ids[ixj] = idi;
                    }
                }
            }
            __syncthreads();
        }
    }
}

constexpr int32_t kTopKCap = 2048;

__global__ void row_topk_kernel(
    const float* __restrict__ scores,
    int32_t batch_sub,
    int32_t vocab_size,
    int32_t top_k,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_counts) {
    int32_t b = blockIdx.x;
    if (b >= batch_sub) return;
    int32_t tid = threadIdx.x;
    const float* row = scores + static_cast<int64_t>(b) * vocab_size;

    __shared__ float s_vals[kTopKCap];
    __shared__ uint32_t s_ids[kTopKCap];
    __shared__ uint32_t s_hist[2048];
    __shared__ int32_t s_count;
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_thresh_bits;

    if (tid == 0) {
        s_count = 0;
        s_prefix = 0;
    }
    __syncthreads();

    for (int32_t v = tid; v < vocab_size; v += blockDim.x) {
        float val = row[v];
        if (val > 0.0f) {
            int pos = atomicAdd(&s_count, 1);
            if (pos < kTopKCap) {
                s_vals[pos] = val;
                s_ids[pos] = static_cast<uint32_t>(v);
            }
        }
    }
    __syncthreads();

    int32_t total_pos = s_count;
    if (total_pos <= kTopKCap) {
        if (total_pos == 0) {
            if (tid == 0) out_counts[b] = 0;
            for (int i = tid; i < top_k; i += blockDim.x) {
                out_ids[static_cast<int64_t>(b) * top_k + i] = 0;
                out_vals[static_cast<int64_t>(b) * top_k + i] = 0.0f;
            }
            return;
        }
        int32_t n_pow2 = 1;
        while (n_pow2 < total_pos) n_pow2 <<= 1;
        for (int i = total_pos + tid; i < n_pow2; i += blockDim.x) {
            s_vals[i] = -1.0f;
            s_ids[i] = 0xffffffffu;
        }
        __syncthreads();
        block_bitonic_sort_desc(s_vals, s_ids, n_pow2);
        int32_t valid_k = total_pos < top_k ? total_pos : top_k;
        if (tid == 0) out_counts[b] = valid_k;
        for (int i = tid; i < top_k; i += blockDim.x) {
            if (i < valid_k) {
                out_ids[static_cast<int64_t>(b) * top_k + i] = s_ids[i];
                out_vals[static_cast<int64_t>(b) * top_k + i] = s_vals[i];
            } else {
                out_ids[static_cast<int64_t>(b) * top_k + i] = 0;
                out_vals[static_cast<int64_t>(b) * top_k + i] = 0.0f;
            }
        }
        return;
    }

    int32_t rem_k = top_k;
    const int shifts[3] = {20, 9, 0};
    const int widths[3] = {11, 11, 9};
    for (int pass = 0; pass < 3; ++pass) {
        int nbins = 1 << widths[pass];
        int shift = shifts[pass];
        uint32_t mask = static_cast<uint32_t>(nbins - 1);
        uint32_t cur_prefix = s_prefix;
        for (int i = tid; i < nbins; i += blockDim.x) s_hist[i] = 0;
        __syncthreads();

        uint32_t prefix_mask = (pass == 0) ? 0u : (~((1u << (shifts[pass - 1])) - 1u));
        for (int32_t v = tid; v < vocab_size; v += blockDim.x) {
            float val = row[v];
            if (val > 0.0f) {
                uint32_t bits = __float_as_uint(val);
                if ((bits & prefix_mask) == cur_prefix) {
                    uint32_t bucket = (bits >> shift) & mask;
                    atomicAdd(&s_hist[bucket], 1);
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            int32_t acc = 0;
            int32_t chosen = 0;
            for (int32_t bk = nbins - 1; bk >= 0; --bk) {
                int32_t c = static_cast<int32_t>(s_hist[bk]);
                if (acc + c >= rem_k) {
                    chosen = bk;
                    rem_k -= acc;
                    break;
                }
                acc += c;
            }
            s_prefix = cur_prefix | (static_cast<uint32_t>(chosen) << shift);
            if (pass == 2) s_thresh_bits = s_prefix;
        }
        __syncthreads();
    }

    if (tid == 0) s_count = 0;
    __syncthreads();

    uint32_t thresh = s_thresh_bits;
    for (int32_t v = tid; v < vocab_size; v += blockDim.x) {
        float val = row[v];
        if (val > 0.0f && __float_as_uint(val) > thresh) {
            int pos = atomicAdd(&s_count, 1);
            if (pos < kTopKCap) {
                s_vals[pos] = val;
                s_ids[pos] = static_cast<uint32_t>(v);
            }
        }
    }
    __syncthreads();

    if (s_count < top_k) {
        for (int32_t v = tid; v < vocab_size; v += blockDim.x) {
            float val = row[v];
            if (val > 0.0f && __float_as_uint(val) == thresh) {
                int pos = atomicAdd(&s_count, 1);
                if (pos < top_k) {
                    s_vals[pos] = val;
                    s_ids[pos] = static_cast<uint32_t>(v);
                }
            }
        }
        __syncthreads();
    }

    int32_t n_collect = s_count < top_k ? s_count : top_k;
    int32_t n_pow2 = 1;
    while (n_pow2 < n_collect) n_pow2 <<= 1;
    for (int i = n_collect + tid; i < n_pow2; i += blockDim.x) {
        s_vals[i] = -1.0f;
        s_ids[i] = 0xffffffffu;
    }
    __syncthreads();
    block_bitonic_sort_desc(s_vals, s_ids, n_pow2);

    if (tid == 0) out_counts[b] = n_collect;
    for (int i = tid; i < top_k; i += blockDim.x) {
        if (i < n_collect) {
            out_ids[static_cast<int64_t>(b) * top_k + i] = s_ids[i];
            out_vals[static_cast<int64_t>(b) * top_k + i] = s_vals[i];
        } else {
            out_ids[static_cast<int64_t>(b) * top_k + i] = 0;
            out_vals[static_cast<int64_t>(b) * top_k + i] = 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// 10. L2-Resident Vocab-Tile Segment-Max + Bias + ReLU + log1p + Mask
// ---------------------------------------------------------------------------
template <typename T>
__global__ void vocab_tile_segment_max_pool_kernel(
    const T* __restrict__ tile_logits,
    int32_t v_tile_ld,
    const float* __restrict__ mlm_bias,
    const uint8_t* __restrict__ special_mask,
    const int32_t* __restrict__ cu_seqlens,
    int32_t tok_base,
    int32_t batch_chunk,
    int32_t v_start,
    int32_t v_tile_actual,
    int32_t vocab_size,
    float* __restrict__ out_scores) {
    int32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t b = blockIdx.y;
    if (b >= batch_chunk || col >= v_tile_actual) return;

    int32_t v = v_start + col;
    if (special_mask[v]) {
        out_scores[static_cast<int64_t>(b) * vocab_size + v] = 0.0f;
        return;
    }
    int32_t t0 = cu_seqlens[b] - tok_base;
    int32_t t1 = cu_seqlens[b + 1] - tok_base;
    float mx = -FLT_MAX;
    for (int32_t t = t0; t < t1; ++t) {
        float val = to_f32<T>(tile_logits[static_cast<int64_t>(t) * v_tile_ld + col]);
        mx = fmaxf(mx, val);
    }
    out_scores[static_cast<int64_t>(b) * vocab_size + v] = log1pf(fmaxf(0.0f, mx + mlm_bias[v]));
}

__global__ void __launch_bounds__(256) vocab_tile_pool_and_topk_merge_kernel(
    const __nv_bfloat16* __restrict__ tile_logits,
    int32_t v_tile_ld,
    const float* __restrict__ mlm_bias,
    const uint8_t* __restrict__ special_mask,
    const int32_t* __restrict__ cu_seqlens,
    int32_t tok_base,
    int32_t batch_chunk,
    int32_t v_start,
    int32_t v_tile_actual,
    int32_t top_k,
    uint32_t* __restrict__ running_ids,
    float* __restrict__ running_vals,
    int32_t is_first_tile,
    int32_t is_last_tile,
    int32_t* __restrict__ out_counts) {
    int32_t b = blockIdx.x;
    if (b >= batch_chunk) return;
    int32_t tid = threadIdx.x;

    int32_t t0 = cu_seqlens[b] - tok_base;
    int32_t t1 = cu_seqlens[b + 1] - tok_base;

    __shared__ float s_vals[2048];
    __shared__ uint32_t s_ids[2048];
    __shared__ int32_t s_tile_pos;
    if (tid == 0) s_tile_pos = 0;
    __syncthreads();

    float reg_mx[8];
    #pragma unroll
    for (int u = 0; u < 8; ++u) reg_mx[u] = -FLT_MAX;

    const int32_t cols_per_iter = blockDim.x;
    for (int32_t t = t0; t < t1; ++t) {
        const __nv_bfloat16* row = tile_logits + static_cast<int64_t>(t) * v_tile_ld;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            int32_t col = tid + u * cols_per_iter;
            if (col < v_tile_actual) {
                float val = __bfloat162float(row[col]);
                reg_mx[u] = fmaxf(reg_mx[u], val);
            }
        }
    }

    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int32_t col = tid + u * cols_per_iter;
        if (col < v_tile_actual) {
            int32_t v = v_start + col;
            if (!special_mask[v]) {
                float score = log1pf(fmaxf(0.0f, reg_mx[u] + mlm_bias[v]));
                if (score > 0.0f) {
                    int pos = atomicAdd(&s_tile_pos, 1);
                    s_vals[pos] = score;
                    s_ids[pos] = static_cast<uint32_t>(v);
                }
            }
        }
    }
    __syncthreads();

    int32_t n_tile = s_tile_pos;
    if (n_tile == 0) {
        if (is_first_tile) {
            for (int i = tid; i < top_k; i += blockDim.x) {
                running_ids[static_cast<int64_t>(b) * top_k + i] = 0;
                running_vals[static_cast<int64_t>(b) * top_k + i] = 0.0f;
            }
            if (is_last_tile && tid == 0) out_counts[b] = 0;
        } else if (is_last_tile && tid == 0) {
            int32_t cnt = 0;
            for (int i = 0; i < top_k; ++i) {
                if (running_vals[static_cast<int64_t>(b) * top_k + i] > 0.0f) ++cnt;
                else break;
            }
            out_counts[b] = cnt;
        }
        return;
    }

    if (n_tile > top_k) {
        int32_t p2 = 1;
        while (p2 < n_tile) p2 <<= 1;
        for (int i = n_tile + tid; i < p2; i += blockDim.x) {
            s_vals[i] = -1.0f;
            s_ids[i] = 0xffffffffu;
        }
        __syncthreads();
        block_bitonic_sort_desc(s_vals, s_ids, p2);
        n_tile = top_k;
    }

    int32_t n_total = n_tile;
    if (!is_first_tile) {
        for (int i = tid; i < top_k; i += blockDim.x) {
            float rv = running_vals[static_cast<int64_t>(b) * top_k + i];
            uint32_t rid = running_ids[static_cast<int64_t>(b) * top_k + i];
            s_vals[n_tile + i] = (rv > 0.0f) ? rv : -1.0f;
            s_ids[n_tile + i] = (rv > 0.0f) ? rid : 0xffffffffu;
        }
        n_total = n_tile + top_k;
    }

    int32_t p2 = 1;
    while (p2 < n_total) p2 <<= 1;
    for (int i = n_total + tid; i < p2; i += blockDim.x) {
        s_vals[i] = -1.0f;
        s_ids[i] = 0xffffffffu;
    }
    __syncthreads();
    block_bitonic_sort_desc(s_vals, s_ids, p2);

    for (int i = tid; i < top_k; i += blockDim.x) {
        float v = (i < n_total && s_vals[i] > 0.0f) ? s_vals[i] : 0.0f;
        uint32_t id = (v > 0.0f) ? s_ids[i] : 0u;
        running_vals[static_cast<int64_t>(b) * top_k + i] = v;
        running_ids[static_cast<int64_t>(b) * top_k + i] = id;
    }

    if (is_last_tile) {
        __syncthreads();
        if (tid == 0) {
            int32_t cnt = 0;
            for (int i = 0; i < top_k; ++i) {
                if (s_vals[i] > 0.0f) ++cnt;
                else break;
            }
            out_counts[b] = cnt;
        }
    }
}

}  // namespace

void launch_convert_f32_to_bf16(const float* src, __nv_bfloat16* dst, int64_t n, cudaStream_t stream) {
    int threads = 256;
    int blocks = static_cast<int>((n + threads - 1) / threads);
    convert_f32_to_t_kernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(src, dst, n);
}

void launch_convert_f32_to_fp16(const float* src, __half* dst, int64_t n, cudaStream_t stream) {
    int threads = 256;
    int blocks = static_cast<int>((n + threads - 1) / threads);
    convert_f32_to_t_kernel<__half><<<blocks, threads, 0, stream>>>(src, dst, n);
}

void launch_build_varlen_metadata(
    const int32_t* cu_seqlens, int32_t tok_base, int32_t batch_size, int32_t* pos_ids, int32_t* doc_ids, cudaStream_t stream) {
    build_varlen_metadata_kernel<<<batch_size, 256, 0, stream>>>(cu_seqlens, tok_base, batch_size, pos_ids, doc_ids);
}

template <typename T>
void launch_fused_embedding_ln_t(
    const int32_t* token_ids,
    const int32_t* pos_ids,
    const T* word_emb,
    const float* pos_emb,
    const float* type0_emb,
    const float* ln_w,
    const float* ln_b,
    float eps,
    int32_t total_tokens,
    int32_t hidden_size,
    float* out_x_f32,
    T* out_x_act,
    cudaStream_t stream) {
    fused_embedding_ln_kernel<T><<<total_tokens, 192, 0, stream>>>(
        token_ids, pos_ids, word_emb, pos_emb, type0_emb, ln_w, ln_b, eps, total_tokens, hidden_size, out_x_f32, out_x_act);
}

template <typename T>
void launch_varlen_flash_attn_t(
    const T* qkv,
    const int32_t* cu_seqlens,
    int32_t tok_base,
    int32_t batch_size,
    int32_t max_seqlen,
    int32_t num_heads,
    int32_t head_dim,
    T* attn_out,
    cudaStream_t stream) {
    int32_t q_tiles = (max_seqlen + 63) >> 6;
    dim3 grid(q_tiles, num_heads, batch_size);
    varlen_flash_attn_mma_kernel<T><<<grid, 128, 0, stream>>>(
        qkv, cu_seqlens, tok_base, batch_size, num_heads, head_dim, attn_out);
}

template <typename T>
void launch_bias_residual_ln_t(
    const float* inp_f32,
    const float* bias,
    const float* ln_w,
    const float* ln_b,
    float eps,
    int32_t total_tokens,
    int32_t hidden_size,
    float* x_f32_inout,
    T* x_act_out,
    cudaStream_t stream) {
    bias_residual_ln_kernel<T><<<total_tokens, 192, 0, stream>>>(
        inp_f32, bias, ln_w, ln_b, eps, total_tokens, hidden_size, x_f32_inout, x_act_out);
}

template <typename T>
void launch_bias_gelu_inplace_t(
    T* data, const float* bias, int32_t total_tokens, int32_t dim, cudaStream_t stream) {
    int64_t total8 = static_cast<int64_t>(total_tokens) * (dim >> 3);
    int threads = 256;
    int blocks = static_cast<int>((total8 + threads - 1) / threads);
    bias_gelu_inplace_kernel<T><<<blocks, threads, 0, stream>>>(data, bias, total_tokens, dim);
}

template <typename T>
void launch_mlm_transform_gelu_ln_t(
    const float* inp_f32,
    const float* bias,
    const float* ln_w,
    const float* ln_b,
    float eps,
    int32_t total_tokens,
    int32_t hidden_size,
    T* out_act,
    cudaStream_t stream) {
    mlm_transform_gelu_ln_kernel<T><<<total_tokens, 192, 0, stream>>>(
        inp_f32, bias, ln_w, ln_b, eps, total_tokens, hidden_size, out_act);
}

template <typename T>
void launch_segment_max_bias_relu_log1p_t(
    const T* logits,
    int32_t logits_ld,
    const float* mlm_bias,
    const uint8_t* special_mask,
    const int32_t* cu_seqlens,
    int32_t tok_base,
    int32_t batch_sub,
    int32_t vocab_size,
    float* out_scores,
    cudaStream_t stream) {
    dim3 block(256);
    dim3 grid((vocab_size + 255) / 256, batch_sub);
    segment_max_bias_relu_log1p_kernel<T><<<grid, block, 0, stream>>>(
        logits, logits_ld, mlm_bias, special_mask, cu_seqlens, tok_base, batch_sub, vocab_size, out_scores);
}

void launch_row_topk(
    const float* scores,
    int32_t batch_sub,
    int32_t vocab_size,
    int32_t top_k,
    uint32_t* out_ids,
    float* out_vals,
    int32_t* out_counts,
    cudaStream_t stream) {
    row_topk_kernel<<<batch_sub, 512, 0, stream>>>(
        scores, batch_sub, vocab_size, top_k, out_ids, out_vals, out_counts);
}

template <typename T>
void launch_vocab_tile_segment_max_pool_t(
    const T* tile_logits,
    int32_t v_tile_ld,
    const float* mlm_bias,
    const uint8_t* special_mask,
    const int32_t* cu_seqlens,
    int32_t tok_base,
    int32_t batch_chunk,
    int32_t v_start,
    int32_t v_tile_actual,
    int32_t vocab_size,
    float* out_scores,
    cudaStream_t stream) {
    dim3 block(256);
    dim3 grid((v_tile_actual + 255) / 256, batch_chunk);
    vocab_tile_segment_max_pool_kernel<T><<<grid, block, 0, stream>>>(
        tile_logits, v_tile_ld, mlm_bias, special_mask, cu_seqlens, tok_base, batch_chunk, v_start, v_tile_actual, vocab_size, out_scores);
}

void launch_vocab_tile_pool_and_topk_merge(
    const __nv_bfloat16* tile_logits,
    int32_t v_tile_ld,
    const float* mlm_bias,
    const uint8_t* special_mask,
    const int32_t* cu_seqlens,
    int32_t tok_base,
    int32_t batch_chunk,
    int32_t v_start,
    int32_t v_tile_actual,
    int32_t top_k,
    uint32_t* running_ids,
    float* running_vals,
    int32_t is_first_tile,
    int32_t is_last_tile,
    int32_t* out_counts,
    cudaStream_t stream) {
    vocab_tile_pool_and_topk_merge_kernel<<<batch_chunk, 256, 0, stream>>>(
        tile_logits, v_tile_ld, mlm_bias, special_mask, cu_seqlens, tok_base, batch_chunk, v_start, v_tile_actual,
        top_k, running_ids, running_vals, is_first_tile, is_last_tile, out_counts);
}

// Explicit template instantiations for BF16 and FP16
template void launch_fused_embedding_ln_t<__nv_bfloat16>(const int32_t*, const int32_t*, const __nv_bfloat16*, const float*, const float*, const float*, const float*, float, int32_t, int32_t, float*, __nv_bfloat16*, cudaStream_t);
template void launch_fused_embedding_ln_t<__half>(const int32_t*, const int32_t*, const __half*, const float*, const float*, const float*, const float*, float, int32_t, int32_t, float*, __half*, cudaStream_t);

template void launch_varlen_flash_attn_t<__nv_bfloat16>(const __nv_bfloat16*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, __nv_bfloat16*, cudaStream_t);
template void launch_varlen_flash_attn_t<__half>(const __half*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, __half*, cudaStream_t);

template void launch_bias_residual_ln_t<__nv_bfloat16>(const float*, const float*, const float*, const float*, float, int32_t, int32_t, float*, __nv_bfloat16*, cudaStream_t);
template void launch_bias_residual_ln_t<__half>(const float*, const float*, const float*, const float*, float, int32_t, int32_t, float*, __half*, cudaStream_t);

template void launch_bias_gelu_inplace_t<__nv_bfloat16>(__nv_bfloat16*, const float*, int32_t, int32_t, cudaStream_t);
template void launch_bias_gelu_inplace_t<__half>(__half*, const float*, int32_t, int32_t, cudaStream_t);

template void launch_mlm_transform_gelu_ln_t<__nv_bfloat16>(const float*, const float*, const float*, const float*, float, int32_t, int32_t, __nv_bfloat16*, cudaStream_t);
template void launch_mlm_transform_gelu_ln_t<__half>(const float*, const float*, const float*, const float*, float, int32_t, int32_t, __half*, cudaStream_t);

template void launch_segment_max_bias_relu_log1p_t<__nv_bfloat16>(const __nv_bfloat16*, int32_t, const float*, const uint8_t*, const int32_t*, int32_t, int32_t, int32_t, float*, cudaStream_t);
template void launch_segment_max_bias_relu_log1p_t<__half>(const __half*, int32_t, const float*, const uint8_t*, const int32_t*, int32_t, int32_t, int32_t, float*, cudaStream_t);

template void launch_vocab_tile_segment_max_pool_t<__nv_bfloat16>(const __nv_bfloat16*, int32_t, const float*, const uint8_t*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, float*, cudaStream_t);
template void launch_vocab_tile_segment_max_pool_t<__half>(const __half*, int32_t, const float*, const uint8_t*, const int32_t*, int32_t, int32_t, int32_t, int32_t, int32_t, float*, cudaStream_t);

}  // namespace sce
