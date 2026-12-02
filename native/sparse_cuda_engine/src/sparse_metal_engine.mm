#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "sparse_cuda_engine.h"
#include "safetensors_loader.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

inline double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static const char* kSparseMetalShaderSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

inline float fast_gelu_f32(float x) {
    // Abramowitz & Stegun erf approximation (max abs error <= 1.5e-7)
    constexpr float inv_sqrt2 = 0.7071067811865475f;
    float z = x * inv_sqrt2;
    float az = fabs(z);
    float t = 1.0f / (1.0f + 0.3275911f * az);
    float y = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float erf_abs = 1.0f - y * exp(-az * az);
    float erf_z = (z >= 0.0f) ? erf_abs : -erf_abs;
    return 0.5f * x * (1.0f + erf_z);
}

kernel void embedding_ln_f16(
    device const int32_t* token_ids [[buffer(0)]],
    device const int32_t* tok_pos [[buffer(1)]],
    device const half* word_emb [[buffer(2)]],
    device const float* pos_emb [[buffer(3)]],
    device const float* type_emb [[buffer(4)]],
    device const float* ln_w [[buffer(5)]],
    device const float* ln_b [[buffer(6)]],
    device half* out_f16 [[buffer(7)]],
    constant uint& H [[buffer(8)]],
    constant float& eps [[buffer(9)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float smem_sum[8];
    threadgroup float smem_sq[8];
    if (tid < 8) {
        smem_sum[tid] = 0.0f;
        smem_sq[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int32_t tok = token_ids[gid];
    int32_t pos = tok_pos[gid];
    uint we_base = uint(tok) * H;
    uint pe_base = uint(pos) * H;
    uint out_base = gid * H;

    float local_sum = 0.0f;
    float local_sq = 0.0f;
    for (uint i = tid; i < H; i += tg_size) {
        float v = float(word_emb[we_base + i]) + pos_emb[pe_base + i] + type_emb[i];
        local_sum += v;
        local_sq += v * v;
    }

    float s_sum = simd_sum(local_sum);
    float s_sq = simd_sum(local_sq);
    if (simd_lane == 0 && simd_id < 8) {
        smem_sum[simd_id] = s_sum;
        smem_sq[simd_id] = s_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float tot_s = 0.0f, tot_sq = 0.0f;
        for (uint k = 0; k < 8; ++k) {
            tot_s += smem_sum[k];
            tot_sq += smem_sq[k];
        }
        float mean = tot_s / float(H);
        float var = max(0.0f, tot_sq / float(H) - mean * mean);
        smem_sum[0] = mean;
        smem_sq[0] = rsqrt(var + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mean = smem_sum[0];
    float inv_std = smem_sq[0];
    for (uint i = tid; i < H; i += tg_size) {
        float v = float(word_emb[we_base + i]) + pos_emb[pe_base + i] + type_emb[i];
        float norm = (v - mean) * inv_std * ln_w[i] + ln_b[i];
        out_f16[out_base + i] = half(norm);
    }
}

kernel void varlen_attn_f16(
    device const half* qkv_f16 [[buffer(0)]],
    device const float* qkv_bias [[buffer(1)]],
    device const int32_t* tok_doc_start [[buffer(2)]],
    device const int32_t* tok_doc_end [[buffer(3)]],
    device half* attn_out_f16 [[buffer(4)]],
    constant uint& H [[buffer(5)]],
    constant uint& num_heads [[buffer(6)]],
    constant uint& head_dim [[buffer(7)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint2 d_vec [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    // Grid: (sub_T, num_heads); threads_per_threadgroup = head_dim (64)
    uint t_row = gid.x;
    uint h = gid.y;
    uint d = d_vec.x;
    uint h_off = h * head_dim + d;
    uint qkv_stride = 3 * H;

    float q_val = (float(qkv_f16[t_row * qkv_stride + h_off]) + qkv_bias[h_off]) * 0.125f;
    float qkv_b_k = qkv_bias[H + h_off];
    float qkv_b_v = qkv_bias[2 * H + h_off];

    int32_t ds = tok_doc_start[t_row];
    int32_t de = tok_doc_end[t_row];

    threadgroup float tg_dot[2];
    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc_o = 0.0f;

    for (int32_t k = ds; k < de; ++k) {
        uint k_idx = uint(k) * qkv_stride;
        float k_val = float(qkv_f16[k_idx + H + h_off]) + qkv_b_k;
        float part = simd_sum(q_val * k_val);
        if (simd_lane == 0) tg_dot[simd_id] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float score = tg_dot[0] + tg_dot[1];
        float m_new = max(m_i, score);
        float alpha = exp(m_i - m_new);
        float w = exp(score - m_new);

        float v_val = float(qkv_f16[k_idx + 2 * H + h_off]) + qkv_b_v;
        acc_o = acc_o * alpha + w * v_val;
        l_i = l_i * alpha + w;
        m_i = m_new;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    attn_out_f16[t_row * H + h_off] = half(acc_o / max(l_i, 1e-12f));
}

kernel void bias_residual_ln_f16(
    device const half* in_f16 [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device const half* res_f16 [[buffer(2)]],
    device const float* ln_w [[buffer(3)]],
    device const float* ln_b [[buffer(4)]],
    device half* out_f16 [[buffer(5)]],
    constant uint& H [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float smem_sum[8];
    threadgroup float smem_sq[8];
    if (tid < 8) {
        smem_sum[tid] = 0.0f;
        smem_sq[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row_base = gid * H;
    float local_sum = 0.0f;
    float local_sq = 0.0f;
    for (uint i = tid; i < H; i += tg_size) {
        float v = float(in_f16[row_base + i]) + bias[i] + float(res_f16[row_base + i]);
        local_sum += v;
        local_sq += v * v;
    }
    float s_sum = simd_sum(local_sum);
    float s_sq = simd_sum(local_sq);
    if (simd_lane == 0 && simd_id < 8) {
        smem_sum[simd_id] = s_sum;
        smem_sq[simd_id] = s_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float tot_s = 0.0f, tot_sq = 0.0f;
        for (uint k = 0; k < 8; ++k) {
            tot_s += smem_sum[k];
            tot_sq += smem_sq[k];
        }
        float mean = tot_s / float(H);
        float var = max(0.0f, tot_sq / float(H) - mean * mean);
        smem_sum[0] = mean;
        smem_sq[0] = rsqrt(var + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mean = smem_sum[0];
    float inv_std = smem_sq[0];
    for (uint i = tid; i < H; i += tg_size) {
        float v = float(in_f16[row_base + i]) + bias[i] + float(res_f16[row_base + i]);
        float norm = (v - mean) * inv_std * ln_w[i] + ln_b[i];
        out_f16[row_base + i] = half(norm);
    }
}

kernel void bias_gelu_f16(
    device half* buf [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant uint& cols [[buffer(2)]],
    constant uint& total [[buffer(3)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= total) return;
    uint c = idx % cols;
    float x = float(buf[idx]) + bias[c];
    buf[idx] = half(fast_gelu_f32(x));
}

kernel void bias_gelu_ln_f16(
    device const half* in_f16 [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device const float* ln_w [[buffer(2)]],
    device const float* ln_b [[buffer(3)]],
    device half* out_f16 [[buffer(4)]],
    constant uint& H [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float smem_sum[8];
    threadgroup float smem_sq[8];
    if (tid < 8) {
        smem_sum[tid] = 0.0f;
        smem_sq[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row_base = gid * H;
    float local_sum = 0.0f;
    float local_sq = 0.0f;
    for (uint i = tid; i < H; i += tg_size) {
        float v = fast_gelu_f32(float(in_f16[row_base + i]) + bias[i]);
        local_sum += v;
        local_sq += v * v;
    }
    float s_sum = simd_sum(local_sum);
    float s_sq = simd_sum(local_sq);
    if (simd_lane == 0 && simd_id < 8) {
        smem_sum[simd_id] = s_sum;
        smem_sq[simd_id] = s_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float tot_s = 0.0f, tot_sq = 0.0f;
        for (uint k = 0; k < 8; ++k) {
            tot_s += smem_sum[k];
            tot_sq += smem_sq[k];
        }
        float mean = tot_s / float(H);
        float var = max(0.0f, tot_sq / float(H) - mean * mean);
        smem_sum[0] = mean;
        smem_sq[0] = rsqrt(var + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mean = smem_sum[0];
    float inv_std = smem_sq[0];
    for (uint i = tid; i < H; i += tg_size) {
        float v = fast_gelu_f32(float(in_f16[row_base + i]) + bias[i]);
        float norm = (v - mean) * inv_std * ln_w[i] + ln_b[i];
        out_f16[row_base + i] = half(norm);
    }
}

kernel void mlm_tile_maxpool_f32(
    device const half* logits_f16 [[buffer(0)]],
    device const float* mlm_bias [[buffer(1)]],
    device const uint8_t* is_special [[buffer(2)]],
    device const int32_t* doc_s [[buffer(3)]],
    device const int32_t* doc_e [[buffer(4)]],
    device float* doc_scores [[buffer(5)]],
    constant uint& V_tile [[buffer(6)]],
    constant uint& v0 [[buffer(7)]],
    constant uint& v_cnt [[buffer(8)]],
    constant uint& V [[buffer(9)]],
    constant uint& V_pad [[buffer(10)]],
    constant uint& t0 [[buffer(11)]],
    constant uint& t_cnt [[buffer(12)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint b = gid.y;
    if (col >= v_cnt) return;
    uint vid = v0 + col;
    if (vid >= V) return;
    if (is_special[vid] != 0) {
        doc_scores[b * V_pad + vid] = 0.0f;
        return;
    }

    int32_t s = max(doc_s[b], int32_t(t0));
    int32_t e = min(doc_e[b], int32_t(t0 + t_cnt));
    if (s >= e) return;

    float mx = -1e30f;
    for (int32_t t = s; t < e; ++t) {
        float v = float(logits_f16[uint(t - int32_t(t0)) * V_tile + col]);
        if (v > mx) mx = v;
    }
    if (t0 > uint(doc_s[b])) {
        // Not the first token chunk for this doc: compare against stored max
        float prev = doc_scores[b * V_pad + vid];
        if (prev > mx) mx = prev;
    }
    // Store raw max during multi-chunk accumulation; finalize log1p in second pass
    doc_scores[b * V_pad + vid] = mx;
}

kernel void finalize_mlm_log1p_f32(
    device float* doc_scores [[buffer(0)]],
    device const float* mlm_bias [[buffer(1)]],
    device const uint8_t* is_special [[buffer(2)]],
    constant uint& V [[buffer(3)]],
    constant uint& V_pad [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint vid = gid.x;
    uint b = gid.y;
    if (vid >= V) return;
    if (is_special[vid] != 0) {
        doc_scores[b * V_pad + vid] = 0.0f;
        return;
    }
    float x = doc_scores[b * V_pad + vid] + mlm_bias[vid];
    doc_scores[b * V_pad + vid] = (x > 0.0f) ? log(1.0f + x) : 0.0f;
}
)MSL";

struct MetalLayerWeights {
    id<MTLBuffer> qkv_w = nil;
    id<MTLBuffer> qkv_b = nil;
    id<MTLBuffer> attn_o_w = nil;
    id<MTLBuffer> attn_o_b = nil;
    id<MTLBuffer> attn_ln_w = nil;
    id<MTLBuffer> attn_ln_b = nil;
    id<MTLBuffer> ff1_w = nil;
    id<MTLBuffer> ff1_b = nil;
    id<MTLBuffer> ff2_w = nil;
    id<MTLBuffer> ff2_b = nil;
    id<MTLBuffer> out_ln_w = nil;
    id<MTLBuffer> out_ln_b = nil;
};

id<MTLBuffer> makeSharedF16Buffer(id<MTLDevice> dev, const float* src, size_t count, size_t padded_rows, size_t cols) {
    size_t total = padded_rows * cols;
    id<MTLBuffer> buf = [dev newBufferWithLength:total * sizeof(__fp16) options:MTLResourceStorageModeShared];
    __fp16* dst = static_cast<__fp16*>([buf contents]);
    for (size_t i = 0; i < count; ++i) dst[i] = static_cast<__fp16>(src[i]);
    if (total > count) std::memset(dst + count, 0, (total - count) * sizeof(__fp16));
    return buf;
}

id<MTLBuffer> makeSharedF32Buffer(id<MTLDevice> dev, const float* src, size_t count) {
    id<MTLBuffer> buf = [dev newBufferWithLength:count * sizeof(float) options:MTLResourceStorageModeShared];
    std::memcpy([buf contents], src, count * sizeof(float));
    return buf;
}

struct TopKItem {
    float val;
    uint32_t id;
};

}  // namespace

struct sce_engine {
    sce_config_t cfg{};
    sce::ModelConfig mcfg{};
    std::string backend_name = "macos_metal_mps_fp16";
    std::string last_error;
    sce_perf_stats_t last_stats{};

    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    id<MTLComputePipelineState> pso_emb_ln = nil;
    id<MTLComputePipelineState> pso_varlen_attn = nil;
    id<MTLComputePipelineState> pso_bias_res_ln = nil;
    id<MTLComputePipelineState> pso_bias_gelu = nil;
    id<MTLComputePipelineState> pso_bias_gelu_ln = nil;
    id<MTLComputePipelineState> pso_mlm_pool = nil;
    id<MTLComputePipelineState> pso_mlm_log1p = nil;

    id<MTLBuffer> word_emb_f16 = nil;
    id<MTLBuffer> pos_emb_f32 = nil;
    id<MTLBuffer> type_emb_f32 = nil;
    id<MTLBuffer> emb_ln_w_f32 = nil;
    id<MTLBuffer> emb_ln_b_f32 = nil;
    std::vector<MetalLayerWeights> layers;
    id<MTLBuffer> mlm_dense_w_f16 = nil;
    id<MTLBuffer> mlm_dense_b_f32 = nil;
    id<MTLBuffer> mlm_ln_w_f32 = nil;
    id<MTLBuffer> mlm_ln_b_f32 = nil;
    id<MTLBuffer> mlm_bias_f32 = nil;
    id<MTLBuffer> is_special_u8 = nil;

    // Shared host/GPU input + activation workspace
    id<MTLBuffer> buf_token_ids = nil;
    id<MTLBuffer> buf_tok_pos = nil;
    id<MTLBuffer> buf_tok_doc_start = nil;
    id<MTLBuffer> buf_tok_doc_end = nil;
    id<MTLBuffer> buf_doc_s = nil;
    id<MTLBuffer> buf_doc_e = nil;
    id<MTLBuffer> buf_hidden_a = nil;
    id<MTLBuffer> buf_hidden_b = nil;
    id<MTLBuffer> buf_qkv = nil;
    id<MTLBuffer> buf_attn_out = nil;
    id<MTLBuffer> buf_ff = nil;
    id<MTLBuffer> buf_mlm_logits = nil;
    id<MTLBuffer> buf_doc_scores = nil;

    int cap_batch = 512;
    int cap_tokens = 4096;
    int vocab_tile = 4096;
    int mlm_token_chunk = 1024;
    int V_pad = 105888;
    size_t weights_bytes = 0;
    size_t workspace_bytes = 0;
    std::vector<uint8_t> is_special_host;
};

extern "C" {

void sce_config_init(sce_config_t* cfg) {
    if (!cfg) return;
    std::memset(cfg, 0, sizeof(*cfg));
    cfg->device_id = 0;
    cfg->max_batch_size = 512;
    cfg->max_total_tokens = 163840;
    cfg->max_seqlen = 512;
    cfg->precision_mode = SCE_PREC_FP16;
    cfg->vocab_tile_size = 4096;
    cfg->mlm_token_chunk_size = 1024;
    cfg->enable_cuda_graph = 0;
    cfg->num_streams = 1;
}

int sce_engine_create(const sce_config_t* cfg, sce_engine_t** out_engine) {
    if (!cfg || !cfg->model_dir || !out_engine) return SCE_ERR_INVALID_ARG;
    *out_engine = nullptr;

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return SCE_ERR_CUDA;

        auto eng = std::make_unique<sce_engine>();
        eng->cfg = *cfg;
        eng->device = dev;
        eng->queue = [dev newCommandQueue];
        if (!eng->queue) return SCE_ERR_CUDA;

        std::string model_dir(cfg->model_dir);
        std::string err;
        if (!sce::load_model_config(model_dir, eng->mcfg, err)) {
            return SCE_ERR_MODEL_FORMAT;
        }
        if (cfg->special_token_ids && cfg->num_special_tokens > 0) {
            eng->mcfg.special_token_ids.assign(
                cfg->special_token_ids, cfg->special_token_ids + cfg->num_special_tokens);
        }

        NSError* nsErr = nil;
        NSString* srcStr = [NSString stringWithUTF8String:kSparseMetalShaderSource];
        eng->library = [dev newLibraryWithSource:srcStr options:nil error:&nsErr];
        if (!eng->library) {
            std::fprintf(stderr, "[sparse_metal] newLibraryWithSource failed: %s\n",
                         nsErr ? [[nsErr localizedDescription] UTF8String] : "unknown");
            return SCE_ERR_CUDA;
        }

        auto makePso = [&](const char* fnName) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [eng->library newFunctionWithName:[NSString stringWithUTF8String:fnName]];
            if (!fn) {
                std::fprintf(stderr, "[sparse_metal] missing MSL function: %s\n", fnName);
                return nil;
            }
            NSError* psoErr = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&psoErr];
            if (!pso) {
                std::fprintf(stderr, "[sparse_metal] PSO %s failed: %s\n",
                             fnName, psoErr ? [[psoErr localizedDescription] UTF8String] : "unknown");
            }
            return pso;
        };
        eng->pso_emb_ln = makePso("embedding_ln_f16");
        eng->pso_varlen_attn = makePso("varlen_attn_f16");
        eng->pso_bias_res_ln = makePso("bias_residual_ln_f16");
        eng->pso_bias_gelu = makePso("bias_gelu_f16");
        eng->pso_bias_gelu_ln = makePso("bias_gelu_ln_f16");
        eng->pso_mlm_pool = makePso("mlm_tile_maxpool_f32");
        eng->pso_mlm_log1p = makePso("finalize_mlm_log1p_f32");
        if (!eng->pso_emb_ln || !eng->pso_varlen_attn || !eng->pso_bias_res_ln ||
            !eng->pso_bias_gelu || !eng->pso_bias_gelu_ln || !eng->pso_mlm_pool || !eng->pso_mlm_log1p) {
            return SCE_ERR_CUDA;
        }

        sce::SafetensorsFile sf;
        if (!sf.open(model_dir + "/model.safetensors", err)) return SCE_ERR_IO;

        const int H = eng->mcfg.hidden_size;
        const int L = eng->mcfg.num_hidden_layers;
        const int I = eng->mcfg.intermediate_size;
        const int V = eng->mcfg.vocab_size;
        eng->V_pad = ((V + 15) / 16) * 16;

        std::vector<float> tmp, q, k, v;
        if (!sf.read_f32("bert.embeddings.word_embeddings.weight", tmp, err)) return SCE_ERR_MODEL_FORMAT;
        eng->word_emb_f16 = makeSharedF16Buffer(dev, tmp.data(), tmp.size(), eng->V_pad, H);

        if (!sf.read_f32("bert.embeddings.position_embeddings.weight", tmp, err)) return SCE_ERR_MODEL_FORMAT;
        eng->pos_emb_f32 = makeSharedF32Buffer(dev, tmp.data(), tmp.size());
        if (!sf.read_f32("bert.embeddings.token_type_embeddings.weight", tmp, err)) return SCE_ERR_MODEL_FORMAT;
        eng->type_emb_f32 = makeSharedF32Buffer(dev, tmp.data(), tmp.size());
        if (!sf.read_f32("bert.embeddings.LayerNorm.weight", tmp, err)) return SCE_ERR_MODEL_FORMAT;
        eng->emb_ln_w_f32 = makeSharedF32Buffer(dev, tmp.data(), tmp.size());
        if (!sf.read_f32("bert.embeddings.LayerNorm.bias", tmp, err)) return SCE_ERR_MODEL_FORMAT;
        eng->emb_ln_b_f32 = makeSharedF32Buffer(dev, tmp.data(), tmp.size());

        eng->layers.resize(L);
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
            lw.qkv_w = makeSharedF16Buffer(dev, tmp.data(), tmp.size(), 3 * H, H);

            if (!sf.read_f32(pfx + ".attention.self.query.bias", q, err) ||
                !sf.read_f32(pfx + ".attention.self.key.bias", k, err) ||
                !sf.read_f32(pfx + ".attention.self.value.bias", v, err)) return SCE_ERR_MODEL_FORMAT;
            tmp.resize(3 * H);
            std::memcpy(tmp.data() + 0 * H, q.data(), H * sizeof(float));
            std::memcpy(tmp.data() + 1 * H, k.data(), H * sizeof(float));
            std::memcpy(tmp.data() + 2 * H, v.data(), H * sizeof(float));
            lw.qkv_b = makeSharedF32Buffer(dev, tmp.data(), tmp.size());

            auto loadF16 = [&](const std::string& name, int r, int c, id<MTLBuffer> __strong & dst) -> bool {
                if (!sf.read_f32(name, tmp, err)) return false;
                dst = makeSharedF16Buffer(dev, tmp.data(), tmp.size(), r, c);
                return true;
            };
            auto loadF32 = [&](const std::string& name, id<MTLBuffer> __strong & dst) -> bool {
                if (!sf.read_f32(name, tmp, err)) return false;
                dst = makeSharedF32Buffer(dev, tmp.data(), tmp.size());
                return true;
            };
            if (!loadF16(pfx + ".attention.output.dense.weight", H, H, lw.attn_o_w) ||
                !loadF32(pfx + ".attention.output.dense.bias", lw.attn_o_b) ||
                !loadF32(pfx + ".attention.output.LayerNorm.weight", lw.attn_ln_w) ||
                !loadF32(pfx + ".attention.output.LayerNorm.bias", lw.attn_ln_b) ||
                !loadF16(pfx + ".intermediate.dense.weight", I, H, lw.ff1_w) ||
                !loadF32(pfx + ".intermediate.dense.bias", lw.ff1_b) ||
                !loadF16(pfx + ".output.dense.weight", H, I, lw.ff2_w) ||
                !loadF32(pfx + ".output.dense.bias", lw.ff2_b) ||
                !loadF32(pfx + ".output.LayerNorm.weight", lw.out_ln_w) ||
                !loadF32(pfx + ".output.LayerNorm.bias", lw.out_ln_b)) {
                return SCE_ERR_MODEL_FORMAT;
            }
        }

        if (!sf.read_f32("cls.predictions.transform.dense.weight", tmp, err)) return SCE_ERR_MODEL_FORMAT;
        eng->mlm_dense_w_f16 = makeSharedF16Buffer(dev, tmp.data(), tmp.size(), H, H);
        if (!sf.read_f32("cls.predictions.transform.dense.bias", tmp, err)) return SCE_ERR_MODEL_FORMAT;
        eng->mlm_dense_b_f32 = makeSharedF32Buffer(dev, tmp.data(), tmp.size());
        if (!sf.read_f32("cls.predictions.transform.LayerNorm.weight", tmp, err)) return SCE_ERR_MODEL_FORMAT;
        eng->mlm_ln_w_f32 = makeSharedF32Buffer(dev, tmp.data(), tmp.size());
        if (!sf.read_f32("cls.predictions.transform.LayerNorm.bias", tmp, err)) return SCE_ERR_MODEL_FORMAT;
        eng->mlm_ln_b_f32 = makeSharedF32Buffer(dev, tmp.data(), tmp.size());
        if (!sf.read_f32("cls.predictions.bias", tmp, err)) return SCE_ERR_MODEL_FORMAT;
        eng->mlm_bias_f32 = makeSharedF32Buffer(dev, tmp.data(), tmp.size());

        eng->is_special_host.assign(V, 0);
        for (int32_t sid : eng->mcfg.special_token_ids) {
            if (sid >= 0 && sid < V) eng->is_special_host[sid] = 1;
        }
        eng->is_special_u8 = [dev newBufferWithBytes:eng->is_special_host.data()
                                              length:eng->is_special_host.size()
                                             options:MTLResourceStorageModeShared];

        eng->cap_batch = std::max(64, cfg->max_batch_size);
        eng->cap_tokens = 4096;
        eng->vocab_tile = 4096;
        eng->mlm_token_chunk = 1024;

        auto allocShared = [&](size_t bytes) -> id<MTLBuffer> {
            return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        };
        eng->buf_token_ids = allocShared(static_cast<size_t>(eng->cap_tokens) * sizeof(int32_t));
        eng->buf_tok_pos = allocShared(static_cast<size_t>(eng->cap_tokens) * sizeof(int32_t));
        eng->buf_tok_doc_start = allocShared(static_cast<size_t>(eng->cap_tokens) * sizeof(int32_t));
        eng->buf_tok_doc_end = allocShared(static_cast<size_t>(eng->cap_tokens) * sizeof(int32_t));
        eng->buf_doc_s = allocShared(static_cast<size_t>(eng->cap_batch) * sizeof(int32_t));
        eng->buf_doc_e = allocShared(static_cast<size_t>(eng->cap_batch) * sizeof(int32_t));

        eng->buf_hidden_a = allocShared(static_cast<size_t>(eng->cap_tokens) * H * sizeof(__fp16));
        eng->buf_hidden_b = allocShared(static_cast<size_t>(eng->cap_tokens) * H * sizeof(__fp16));
        eng->buf_qkv = allocShared(static_cast<size_t>(eng->cap_tokens) * 3 * H * sizeof(__fp16));
        eng->buf_attn_out = allocShared(static_cast<size_t>(eng->cap_tokens) * H * sizeof(__fp16));
        eng->buf_ff = allocShared(static_cast<size_t>(eng->cap_tokens) * I * sizeof(__fp16));
        eng->buf_mlm_logits = allocShared(static_cast<size_t>(eng->mlm_token_chunk) * eng->vocab_tile * sizeof(__fp16));
        eng->buf_doc_scores = allocShared(static_cast<size_t>(eng->cap_batch) * eng->V_pad * sizeof(float));

        size_t wb = [eng->word_emb_f16 length] + [eng->pos_emb_f32 length] + [eng->type_emb_f32 length] +
                    [eng->emb_ln_w_f32 length] + [eng->emb_ln_b_f32 length] + [eng->mlm_dense_w_f16 length] +
                    [eng->mlm_dense_b_f32 length] + [eng->mlm_ln_w_f32 length] + [eng->mlm_ln_b_f32 length] +
                    [eng->mlm_bias_f32 length];
        for (const auto& lw : eng->layers) {
            wb += [lw.qkv_w length] + [lw.qkv_b length] + [lw.attn_o_w length] + [lw.attn_o_b length] +
                  [lw.attn_ln_w length] + [lw.attn_ln_b length] + [lw.ff1_w length] + [lw.ff1_b length] +
                  [lw.ff2_w length] + [lw.ff2_b length] + [lw.out_ln_w length] + [lw.out_ln_b length];
        }
        eng->weights_bytes = wb;
        eng->workspace_bytes = [eng->buf_hidden_a length] + [eng->buf_hidden_b length] + [eng->buf_qkv length] +
                               [eng->buf_attn_out length] + [eng->buf_ff length] + [eng->buf_mlm_logits length] +
                               [eng->buf_doc_scores length];

        *out_engine = eng.release();
        return SCE_OK;
    }
}

int sce_engine_encode_packed_topk(
    sce_engine_t* engine, const int32_t* token_ids, const int32_t* cu_seqlens,
    int32_t batch_size, int32_t max_seqlen, int32_t top_k,
    uint32_t* out_term_ids, float* out_weights, int32_t* out_counts
) {
    if (!engine || !token_ids || !cu_seqlens || !out_term_ids || !out_weights || !out_counts) {
        return SCE_ERR_INVALID_ARG;
    }
    if (batch_size <= 0 || top_k <= 0 || max_seqlen <= 0 || max_seqlen > engine->mcfg.max_position_embeddings) {
        return SCE_ERR_INVALID_ARG;
    }
    if (batch_size > engine->cap_batch) return SCE_ERR_CAPACITY;
    int32_t total_tokens = cu_seqlens[batch_size];
    if (cu_seqlens[0] != 0 || total_tokens <= 0) return SCE_ERR_INVALID_ARG;
    const int V = engine->mcfg.vocab_size;
    for (int32_t i = 0; i < total_tokens; ++i) {
        if (token_ids[i] < 0 || token_ids[i] >= V) return SCE_ERR_INVALID_ARG;
    }
    for (int32_t b = 0; b < batch_size; ++b) {
        int32_t len = cu_seqlens[b + 1] - cu_seqlens[b];
        if (len <= 0 || len > engine->mcfg.max_position_embeddings) return SCE_ERR_INVALID_ARG;
    }

    @autoreleasepool {
        const uint32_t H = static_cast<uint32_t>(engine->mcfg.hidden_size);
        const uint32_t I = static_cast<uint32_t>(engine->mcfg.intermediate_size);
        const uint32_t A = static_cast<uint32_t>(engine->mcfg.num_attention_heads);
        const uint32_t D = H / A;
        const float eps = engine->mcfg.layer_norm_eps;
        const uint32_t V_u = static_cast<uint32_t>(V);
        const uint32_t V_pad_u = static_cast<uint32_t>(engine->V_pad);

        double t_start = now_ms(), emb_ms = 0.0, bert_ms = 0.0, mlm_ms = 0.0;

        auto makeMat = [&](id<MTLBuffer> buf, size_t offset, uint32_t rows, uint32_t cols) -> MPSMatrix* {
            MPSMatrixDescriptor* desc = [MPSMatrixDescriptor matrixDescriptorWithRows:rows
                                                                              columns:cols
                                                                             rowBytes:cols * sizeof(__fp16)
                                                                             dataType:MPSDataTypeFloat16];
            return [[MPSMatrix alloc] initWithBuffer:buf offset:offset descriptor:desc];
        };

        auto encodeGemm = [&](id<MTLCommandBuffer> cb, id<MTLBuffer> aBuf, size_t aOff, uint32_t M, uint32_t K,
                              id<MTLBuffer> bBuf, size_t bOff, uint32_t N, id<MTLBuffer> cBuf, size_t cOff) {
            MPSMatrix* matA = makeMat(aBuf, aOff, M, K);
            MPSMatrix* matB = makeMat(bBuf, bOff, N, K);
            MPSMatrix* matC = makeMat(cBuf, cOff, M, N);
            MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc] initWithDevice:engine->device
                                                                            transposeLeft:NO
                                                                           transposeRight:YES
                                                                               resultRows:M
                                                                            resultColumns:N
                                                                          interiorColumns:K
                                                                                    alpha:1.0
                                                                                     beta:0.0];
            [mm encodeToCommandBuffer:cb leftMatrix:matA rightMatrix:matB resultMatrix:matC];
        };

        int32_t d0 = 0;
        while (d0 < batch_size) {
            int32_t tok0 = cu_seqlens[d0], d1 = d0;
            while (d1 < batch_size && (cu_seqlens[d1 + 1] - tok0) <= engine->cap_tokens) {
                ++d1;
            }
            if (d1 == d0) d1 = d0 + 1;
            int32_t B_sub = d1 - d0;
            int32_t sub_T = cu_seqlens[d1] - tok0;
            uint32_t sub_T_u = static_cast<uint32_t>(sub_T);

            int32_t* p_tok = static_cast<int32_t*>([engine->buf_token_ids contents]);
            int32_t* p_pos = static_cast<int32_t*>([engine->buf_tok_pos contents]);
            int32_t* p_ds = static_cast<int32_t*>([engine->buf_tok_doc_start contents]);
            int32_t* p_de = static_cast<int32_t*>([engine->buf_tok_doc_end contents]);
            int32_t* p_doc_s = static_cast<int32_t*>([engine->buf_doc_s contents]);
            int32_t* p_doc_e = static_cast<int32_t*>([engine->buf_doc_e contents]);

            std::memcpy(p_tok, token_ids + tok0, static_cast<size_t>(sub_T) * sizeof(int32_t));
            for (int32_t bi = 0; bi < B_sub; ++bi) {
                int32_t s = cu_seqlens[d0 + bi] - tok0;
                int32_t e = cu_seqlens[d0 + bi + 1] - tok0;
                p_doc_s[bi] = s;
                p_doc_e[bi] = e;
                for (int32_t t = s; t < e; ++t) {
                    p_pos[t] = t - s;
                    p_ds[t] = s;
                    p_de[t] = e;
                }
            }

            // Stage 1: Embedding + LayerNorm
            double t0 = now_ms();
            id<MTLCommandBuffer> cbEmb = [engine->queue commandBuffer];
            {
                id<MTLComputeCommandEncoder> enc = [cbEmb computeCommandEncoder];
                [enc setComputePipelineState:engine->pso_emb_ln];
                [enc setBuffer:engine->buf_token_ids offset:0 atIndex:0];
                [enc setBuffer:engine->buf_tok_pos offset:0 atIndex:1];
                [enc setBuffer:engine->word_emb_f16 offset:0 atIndex:2];
                [enc setBuffer:engine->pos_emb_f32 offset:0 atIndex:3];
                [enc setBuffer:engine->type_emb_f32 offset:0 atIndex:4];
                [enc setBuffer:engine->emb_ln_w_f32 offset:0 atIndex:5];
                [enc setBuffer:engine->emb_ln_b_f32 offset:0 atIndex:6];
                [enc setBuffer:engine->buf_hidden_a offset:0 atIndex:7];
                [enc setBytes:&H length:sizeof(H) atIndex:8];
                [enc setBytes:&eps length:sizeof(eps) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(sub_T_u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }
            [cbEmb commit];
            [cbEmb waitUntilCompleted];
            double t1 = now_ms();

            // Stage 2: 12 BERT Layers + MLM Transform (single command buffer for the entire encoder!)
            id<MTLCommandBuffer> cbBert = [engine->queue commandBuffer];
            for (int l = 0; l < engine->mcfg.num_hidden_layers; ++l) {
                const auto& lw = engine->layers[l];
                encodeGemm(cbBert, engine->buf_hidden_a, 0, sub_T_u, H, lw.qkv_w, 0, 3 * H, engine->buf_qkv, 0);
                {
                    id<MTLComputeCommandEncoder> enc = [cbBert computeCommandEncoder];
                    [enc setComputePipelineState:engine->pso_varlen_attn];
                    [enc setBuffer:engine->buf_qkv offset:0 atIndex:0];
                    [enc setBuffer:lw.qkv_b offset:0 atIndex:1];
                    [enc setBuffer:engine->buf_tok_doc_start offset:0 atIndex:2];
                    [enc setBuffer:engine->buf_tok_doc_end offset:0 atIndex:3];
                    [enc setBuffer:engine->buf_attn_out offset:0 atIndex:4];
                    [enc setBytes:&H length:sizeof(H) atIndex:5];
                    [enc setBytes:&A length:sizeof(A) atIndex:6];
                    [enc setBytes:&D length:sizeof(D) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(sub_T_u, A, 1)
                        threadsPerThreadgroup:MTLSizeMake(D, 1, 1)];
                    [enc endEncoding];
                }
                encodeGemm(cbBert, engine->buf_attn_out, 0, sub_T_u, H, lw.attn_o_w, 0, H, engine->buf_ff, 0);
                {
                    id<MTLComputeCommandEncoder> enc = [cbBert computeCommandEncoder];
                    [enc setComputePipelineState:engine->pso_bias_res_ln];
                    [enc setBuffer:engine->buf_ff offset:0 atIndex:0];
                    [enc setBuffer:lw.attn_o_b offset:0 atIndex:1];
                    [enc setBuffer:engine->buf_hidden_a offset:0 atIndex:2];
                    [enc setBuffer:lw.attn_ln_w offset:0 atIndex:3];
                    [enc setBuffer:lw.attn_ln_b offset:0 atIndex:4];
                    [enc setBuffer:engine->buf_hidden_b offset:0 atIndex:5];
                    [enc setBytes:&H length:sizeof(H) atIndex:6];
                    [enc setBytes:&eps length:sizeof(eps) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(sub_T_u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }
                encodeGemm(cbBert, engine->buf_hidden_b, 0, sub_T_u, H, lw.ff1_w, 0, I, engine->buf_ff, 0);
                {
                    uint32_t total_ff = sub_T_u * I;
                    id<MTLComputeCommandEncoder> enc = [cbBert computeCommandEncoder];
                    [enc setComputePipelineState:engine->pso_bias_gelu];
                    [enc setBuffer:engine->buf_ff offset:0 atIndex:0];
                    [enc setBuffer:lw.ff1_b offset:0 atIndex:1];
                    [enc setBytes:&I length:sizeof(I) atIndex:2];
                    [enc setBytes:&total_ff length:sizeof(total_ff) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(total_ff, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }
                encodeGemm(cbBert, engine->buf_ff, 0, sub_T_u, I, lw.ff2_w, 0, H, engine->buf_qkv, 0);
                {
                    id<MTLComputeCommandEncoder> enc = [cbBert computeCommandEncoder];
                    [enc setComputePipelineState:engine->pso_bias_res_ln];
                    [enc setBuffer:engine->buf_qkv offset:0 atIndex:0];
                    [enc setBuffer:lw.ff2_b offset:0 atIndex:1];
                    [enc setBuffer:engine->buf_hidden_b offset:0 atIndex:2];
                    [enc setBuffer:lw.out_ln_w offset:0 atIndex:3];
                    [enc setBuffer:lw.out_ln_b offset:0 atIndex:4];
                    [enc setBuffer:engine->buf_hidden_a offset:0 atIndex:5];
                    [enc setBytes:&H length:sizeof(H) atIndex:6];
                    [enc setBytes:&eps length:sizeof(eps) atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(sub_T_u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding];
                }
            }
            encodeGemm(cbBert, engine->buf_hidden_a, 0, sub_T_u, H, engine->mlm_dense_w_f16, 0, H, engine->buf_qkv, 0);
            {
                id<MTLComputeCommandEncoder> enc = [cbBert computeCommandEncoder];
                [enc setComputePipelineState:engine->pso_bias_gelu_ln];
                [enc setBuffer:engine->buf_qkv offset:0 atIndex:0];
                [enc setBuffer:engine->mlm_dense_b_f32 offset:0 atIndex:1];
                [enc setBuffer:engine->mlm_ln_w_f32 offset:0 atIndex:2];
                [enc setBuffer:engine->mlm_ln_b_f32 offset:0 atIndex:3];
                [enc setBuffer:engine->buf_hidden_b offset:0 atIndex:4];
                [enc setBytes:&H length:sizeof(H) atIndex:5];
                [enc setBytes:&eps length:sizeof(eps) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(sub_T_u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }
            [cbBert commit];
            [cbBert waitUntilCompleted];
            double t2 = now_ms();

            // Stage 3: Tiled MLM Vocab Projection + MaxPool + log1p on GPU -> Unified Memory Top-K
            id<MTLCommandBuffer> cbMlm = [engine->queue commandBuffer];
            for (int v0 = 0; v0 < V; v0 += engine->vocab_tile) {
                int v_cnt = std::min(engine->vocab_tile, V - v0);
                // MPS weights require rowBytes aligned cleanly: pad cols to multiple of 16
                uint32_t v_cnt_mps = static_cast<uint32_t>(((v_cnt + 15) / 16) * 16);
                uint32_t v0_u = static_cast<uint32_t>(v0);
                uint32_t v_cnt_u = static_cast<uint32_t>(v_cnt);
                size_t w_off = static_cast<size_t>(v0) * H * sizeof(__fp16);

                for (int t0 = 0; t0 < sub_T; t0 += engine->mlm_token_chunk) {
                    uint32_t t_cnt = static_cast<uint32_t>(std::min(engine->mlm_token_chunk, sub_T - t0));
                    uint32_t t0_u = static_cast<uint32_t>(t0);
                    size_t a_off = static_cast<size_t>(t0) * H * sizeof(__fp16);
                    encodeGemm(cbMlm, engine->buf_hidden_b, a_off, t_cnt, H,
                               engine->word_emb_f16, w_off, v_cnt_mps, engine->buf_mlm_logits, 0);

                    id<MTLComputeCommandEncoder> enc = [cbMlm computeCommandEncoder];
                    [enc setComputePipelineState:engine->pso_mlm_pool];
                    [enc setBuffer:engine->buf_mlm_logits offset:0 atIndex:0];
                    [enc setBuffer:engine->mlm_bias_f32 offset:0 atIndex:1];
                    [enc setBuffer:engine->is_special_u8 offset:0 atIndex:2];
                    [enc setBuffer:engine->buf_doc_s offset:0 atIndex:3];
                    [enc setBuffer:engine->buf_doc_e offset:0 atIndex:4];
                    [enc setBuffer:engine->buf_doc_scores offset:0 atIndex:5];
                    [enc setBytes:&v_cnt_mps length:sizeof(v_cnt_mps) atIndex:6];
                    [enc setBytes:&v0_u length:sizeof(v0_u) atIndex:7];
                    [enc setBytes:&v_cnt_u length:sizeof(v_cnt_u) atIndex:8];
                    [enc setBytes:&V_u length:sizeof(V_u) atIndex:9];
                    [enc setBytes:&V_pad_u length:sizeof(V_pad_u) atIndex:10];
                    [enc setBytes:&t0_u length:sizeof(t0_u) atIndex:11];
                    [enc setBytes:&t_cnt length:sizeof(t_cnt) atIndex:12];
                    [enc dispatchThreads:MTLSizeMake(v_cnt_u, static_cast<uint32_t>(B_sub), 1)
                        threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                    [enc endEncoding];
                }
            }
            {
                id<MTLComputeCommandEncoder> enc = [cbMlm computeCommandEncoder];
                [enc setComputePipelineState:engine->pso_mlm_log1p];
                [enc setBuffer:engine->buf_doc_scores offset:0 atIndex:0];
                [enc setBuffer:engine->mlm_bias_f32 offset:0 atIndex:1];
                [enc setBuffer:engine->is_special_u8 offset:0 atIndex:2];
                [enc setBytes:&V_u length:sizeof(V_u) atIndex:3];
                [enc setBytes:&V_pad_u length:sizeof(V_pad_u) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(V_u, static_cast<uint32_t>(B_sub), 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }
            [cbMlm commit];
            [cbMlm waitUntilCompleted];

            // Zero-copy read of reduced [B_sub, V] float32 scores directly from unified memory
            const float* scores_base = static_cast<const float*>([engine->buf_doc_scores contents]);
            auto cmp_min = [](const TopKItem& a, const TopKItem& b) { return a.val > b.val; };
            std::vector<TopKItem> heap;
            heap.reserve(top_k);
            for (int32_t bi = 0; bi < B_sub; ++bi) {
                heap.clear();
                const float* row = scores_base + static_cast<size_t>(bi) * V_pad_u;
                for (int vid = 0; vid < V; ++vid) {
                    float w = row[vid];
                    if (w <= 0.0f) continue;
                    if (static_cast<int>(heap.size()) < top_k) {
                        heap.push_back({w, static_cast<uint32_t>(vid)});
                        if (static_cast<int>(heap.size()) == top_k) {
                            std::make_heap(heap.begin(), heap.end(), cmp_min);
                        }
                    } else if (w > heap[0].val) {
                        std::pop_heap(heap.begin(), heap.end(), cmp_min);
                        heap.back() = {w, static_cast<uint32_t>(vid)};
                        std::push_heap(heap.begin(), heap.end(), cmp_min);
                    }
                }
                std::sort(heap.begin(), heap.end(), [](const TopKItem& a, const TopKItem& b) {
                    if (a.val != b.val) return a.val > b.val;
                    return a.id < b.id;
                });
                int32_t out_b = d0 + bi;
                int32_t cnt = static_cast<int32_t>(heap.size());
                out_counts[out_b] = cnt;
                uint32_t* ids_dst = out_term_ids + static_cast<size_t>(out_b) * top_k;
                float* val_dst = out_weights + static_cast<size_t>(out_b) * top_k;
                for (int32_t j = 0; j < cnt; ++j) {
                    ids_dst[j] = heap[j].id;
                    val_dst[j] = heap[j].val;
                }
                for (int32_t j = cnt; j < top_k; ++j) {
                    ids_dst[j] = 0;
                    val_dst[j] = 0.0f;
                }
            }
            double t3 = now_ms();

            emb_ms += (t1 - t0);
            bert_ms += (t2 - t1);
            mlm_ms += (t3 - t2);
            d0 = d1;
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
}

int sce_engine_encode_packed_topk_pipelined(
    sce_engine_t* engine, const int32_t* token_ids, const int32_t* cu_seqlens,
    int32_t batch_size, int32_t max_seqlen, int32_t top_k, int32_t /*micro*/,
    uint32_t* out_term_ids, float* out_weights, int32_t* out_counts
) {
    return sce_engine_encode_packed_topk(
        engine, token_ids, cu_seqlens, batch_size, max_seqlen, top_k,
        out_term_ids, out_weights, out_counts);
}

int sce_engine_encode_packed_dense(
    sce_engine_t* engine, const int32_t*, const int32_t*, int32_t, int32_t, float*
) {
    if (engine) engine->last_error = "dense output not supported on Metal tiled engine";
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
        case SCE_OK: return "SCE_OK";
        case SCE_ERR_INVALID_ARG: return "SCE_ERR_INVALID_ARG";
        case SCE_ERR_IO: return "SCE_ERR_IO";
        case SCE_ERR_MODEL_FORMAT: return "SCE_ERR_MODEL_FORMAT";
        case SCE_ERR_CUDA: return "SCE_ERR_CUDA";
        case SCE_ERR_CUBLAS: return "SCE_ERR_CUBLAS";
        case SCE_ERR_OOM: return "SCE_ERR_OOM";
        case SCE_ERR_CAPACITY: return "SCE_ERR_CAPACITY";
        case SCE_ERR_UNSUPPORTED: return "SCE_ERR_UNSUPPORTED";
        default: return "SCE_ERR_UNKNOWN";
    }
}
void sce_engine_destroy(sce_engine_t* engine) { delete engine; }

}  // extern "C"
