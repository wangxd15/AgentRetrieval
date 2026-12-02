#include "sparse_cuda_engine.h"
#include "safetensors_loader.hpp"

#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <sys/sysctl.h>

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

int detect_apple_core_count() {
    int ncpu = 0;
    size_t len = sizeof(ncpu);
    if (sysctlbyname("hw.ncpu", &ncpu, &len, nullptr, 0) == 0 && ncpu > 0) {
        return ncpu;
    }
    return 8;
}

inline void layernorm_row_neon(
    float* out, const float* in, const float* gamma, const float* beta, int H, float eps
) {
    float32x4_t vsum0 = vdupq_n_f32(0.0f);
    float32x4_t vsum1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= H; i += 8) {
        vsum0 = vaddq_f32(vsum0, vld1q_f32(in + i));
        vsum1 = vaddq_f32(vsum1, vld1q_f32(in + i + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(vsum0, vsum1));
    for (; i < H; ++i) sum += in[i];
    const float mean = sum / static_cast<float>(H);

    const float32x4_t vmean = vdupq_n_f32(mean);
    float32x4_t vvar0 = vdupq_n_f32(0.0f);
    float32x4_t vvar1 = vdupq_n_f32(0.0f);
    i = 0;
    for (; i + 8 <= H; i += 8) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(in + i), vmean);
        float32x4_t d1 = vsubq_f32(vld1q_f32(in + i + 4), vmean);
        vvar0 = vfmaq_f32(vvar0, d0, d0);
        vvar1 = vfmaq_f32(vvar1, d1, d1);
    }
    float var = vaddvq_f32(vaddq_f32(vvar0, vvar1));
    for (; i < H; ++i) {
        float d = in[i] - mean;
        var += d * d;
    }
    const float inv_std = 1.0f / std::sqrt(var / static_cast<float>(H) + eps);
    const float32x4_t vinv = vdupq_n_f32(inv_std);
    i = 0;
    for (; i + 8 <= H; i += 8) {
        float32x4_t x0 = vmulq_f32(vsubq_f32(vld1q_f32(in + i), vmean), vinv);
        float32x4_t x1 = vmulq_f32(vsubq_f32(vld1q_f32(in + i + 4), vmean), vinv);
        float32x4_t y0 = vfmaq_f32(vld1q_f32(beta + i), x0, vld1q_f32(gamma + i));
        float32x4_t y1 = vfmaq_f32(vld1q_f32(beta + i + 4), x1, vld1q_f32(gamma + i + 4));
        vst1q_f32(out + i, y0);
        vst1q_f32(out + i + 4, y1);
    }
    for (; i < H; ++i) {
        out[i] = ((in[i] - mean) * inv_std) * gamma[i] + beta[i];
    }
}

struct BertLayerWeights {
    std::vector<float> qkv_weight;
    std::vector<float> qkv_bias;
    std::vector<float> attn_o_w;
    std::vector<float> attn_o_b;
    std::vector<float> attn_ln_w;
    std::vector<float> attn_ln_b;
    std::vector<float> ff1_w;
    std::vector<float> ff1_b;
    std::vector<float> ff2_w;
    std::vector<float> ff2_b;
    std::vector<float> out_ln_w;
    std::vector<float> out_ln_b;
};

struct TopKItem {
    float val;
    uint32_t id;
};

}  // namespace

struct sce_engine {
    sce_config_t cfg{};
    sce::ModelConfig mcfg{};
    std::string backend_name = "macos_accelerate_amx_fp32";
    std::string last_error;
    sce_perf_stats_t last_stats{};
    int num_threads = 16;

    std::vector<float> word_emb;
    std::vector<float> pos_emb;
    std::vector<float> type_emb;
    std::vector<float> emb_ln_w;
    std::vector<float> emb_ln_b;
    std::vector<BertLayerWeights> layers;
    std::vector<float> mlm_dense_w;
    std::vector<float> mlm_dense_b;
    std::vector<float> mlm_ln_w;
    std::vector<float> mlm_ln_b;
    std::vector<float> mlm_bias;
    std::vector<uint8_t> is_special;

    int cap_batch = 512;
    int cap_tokens = 4096;
    int vocab_tile = 4096;
    int mlm_token_chunk = 1024;
    size_t weights_bytes = 0;
    size_t workspace_bytes = 0;

    std::vector<int32_t> tok_pos;
    std::vector<float> hidden_a;
    std::vector<float> hidden_b;
    std::vector<float> qkv_buf;
    std::vector<float> attn_out;
    std::vector<float> ff_buf;
    std::vector<float> mlm_logits;
    std::vector<float> doc_scores;
    std::vector<float> attn_scores_scratch;
    std::vector<std::vector<TopKItem>> doc_heaps;
};

namespace {

void run_emb_ln(
    sce_engine* eng, const int32_t* token_ids, const int32_t* cu_seqlens,
    int32_t doc_start, int32_t doc_end, int32_t tok_offset, int32_t sub_T
) {
    const int H = eng->mcfg.hidden_size;
    const float eps = eng->mcfg.layer_norm_eps;
    const float* w_emb = eng->word_emb.data();
    const float* p_emb = eng->pos_emb.data();
    const float* t0_emb = eng->type_emb.data();
    const float* ln_w = eng->emb_ln_w.data();
    const float* ln_b = eng->emb_ln_b.data();

    for (int32_t b = doc_start; b < doc_end; ++b) {
        int32_t s = cu_seqlens[b] - tok_offset;
        int32_t e = cu_seqlens[b + 1] - tok_offset;
        for (int32_t p = 0; p < (e - s); ++p) eng->tok_pos[s + p] = p;
    }

#ifdef _OPENMP
#pragma omp parallel for num_threads(eng->num_threads) schedule(static)
#endif
    for (int32_t t = 0; t < sub_T; ++t) {
        int32_t tid = token_ids[tok_offset + t];
        int32_t pos = eng->tok_pos[t];
        const float* we = w_emb + static_cast<size_t>(tid) * H;
        const float* pe = p_emb + static_cast<size_t>(pos) * H;
        float* dst = eng->hidden_a.data() + static_cast<size_t>(t) * H;
        int i = 0;
        for (; i + 4 <= H; i += 4) {
            float32x4_t v = vaddq_f32(vld1q_f32(we + i), vld1q_f32(pe + i));
            vst1q_f32(dst + i, vaddq_f32(v, vld1q_f32(t0_emb + i)));
        }
        for (; i < H; ++i) dst[i] = we[i] + pe[i] + t0_emb[i];
        layernorm_row_neon(dst, dst, ln_w, ln_b, H, eps);
    }
}

void run_varlen_attention(
    sce_engine* eng, const float* qkv, const int32_t* cu_seqlens,
    int32_t doc_start, int32_t doc_end, int32_t tok_offset, int A, int D, float* out
) {
    const int H = A * D;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const int32_t B_sub = doc_end - doc_start;
    const int max_L = eng->mcfg.max_position_embeddings;
    const size_t per_pair_stride = static_cast<size_t>(max_L) * max_L;

#ifdef _OPENMP
#pragma omp parallel for num_threads(eng->num_threads) collapse(2) schedule(dynamic, 1)
#endif
    for (int32_t bi = 0; bi < B_sub; ++bi) {
        for (int h = 0; h < A; ++h) {
            const int32_t b = doc_start + bi;
            const int32_t s = cu_seqlens[b] - tok_offset;
            const int32_t e = cu_seqlens[b + 1] - tok_offset;
            const int32_t L = e - s;
            const int h_off = h * D;
            const size_t pair_idx = static_cast<size_t>(bi) * A + h;
            float* scores = eng->attn_scores_scratch.data() + pair_idx * per_pair_stride;

            for (int r = 0; r < L; ++r) {
                const float* qr = qkv + static_cast<size_t>(s + r) * 3 * H + h_off;
                float* row = scores + static_cast<size_t>(r) * L;
                float rmax = -1e30f;
                for (int c = 0; c < L; ++c) {
                    const float* kc = qkv + static_cast<size_t>(s + c) * 3 * H + H + h_off;
                    float32x4_t acc0 = vdupq_n_f32(0.0f);
                    float32x4_t acc1 = vdupq_n_f32(0.0f);
                    for (int d = 0; d < D; d += 8) {
                        acc0 = vfmaq_f32(acc0, vld1q_f32(qr + d), vld1q_f32(kc + d));
                        acc1 = vfmaq_f32(acc1, vld1q_f32(qr + d + 4), vld1q_f32(kc + d + 4));
                    }
                    float dot = vaddvq_f32(vaddq_f32(acc0, acc1)) * scale;
                    row[c] = dot;
                    if (dot > rmax) rmax = dot;
                }
                float sum_e = 0.0f;
                for (int c = 0; c < L; ++c) {
                    float ev = std::exp(row[c] - rmax);
                    row[c] = ev;
                    sum_e += ev;
                }
                const float inv_s = 1.0f / sum_e;
                for (int c = 0; c < L; ++c) row[c] *= inv_s;

                float* dst = out + static_cast<size_t>(s + r) * H + h_off;
                for (int d = 0; d < D; d += 4) vst1q_f32(dst + d, vdupq_n_f32(0.0f));
                for (int c = 0; c < L; ++c) {
                    const float p = row[c];
                    const float32x4_t vp = vdupq_n_f32(p);
                    const float* vc = qkv + static_cast<size_t>(s + c) * 3 * H + 2 * H + h_off;
                    for (int d = 0; d < D; d += 8) {
                        float32x4_t o0 = vfmaq_f32(vld1q_f32(dst + d), vp, vld1q_f32(vc + d));
                        float32x4_t o1 = vfmaq_f32(vld1q_f32(dst + d + 4), vp, vld1q_f32(vc + d + 4));
                        vst1q_f32(dst + d, o0);
                        vst1q_f32(dst + d + 4, o1);
                    }
                }
            }
        }
    }
}

void run_bert_and_mlm_transform(
    sce_engine* eng, int32_t doc_start, int32_t doc_end,
    const int32_t* cu_seqlens, int32_t tok_offset, int32_t sub_T
) {
    const int H = eng->mcfg.hidden_size;
    const int I = eng->mcfg.intermediate_size;
    const int A = eng->mcfg.num_attention_heads;
    const int D = H / A;
    const float eps = eng->mcfg.layer_norm_eps;
    const float inv_sqrt2 = 0.7071067811865475f;

    for (int l = 0; l < eng->mcfg.num_hidden_layers; ++l) {
        const auto& lw = eng->layers[l];
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sub_T, 3 * H, H, 1.0f,
                    eng->hidden_a.data(), H, lw.qkv_weight.data(), H, 0.0f, eng->qkv_buf.data(), 3 * H);

#ifdef _OPENMP
#pragma omp parallel for num_threads(eng->num_threads) schedule(static)
#endif
        for (int r = 0; r < sub_T; ++r) {
            float* row = eng->qkv_buf.data() + static_cast<size_t>(r) * 3 * H;
            const float* b = lw.qkv_bias.data();
            for (int c = 0; c < 3 * H; c += 4) {
                vst1q_f32(row + c, vaddq_f32(vld1q_f32(row + c), vld1q_f32(b + c)));
            }
        }

        run_varlen_attention(eng, eng->qkv_buf.data(), cu_seqlens, doc_start, doc_end, tok_offset, A, D, eng->attn_out.data());

        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sub_T, H, H, 1.0f,
                    eng->attn_out.data(), H, lw.attn_o_w.data(), H, 0.0f, eng->hidden_b.data(), H);

#ifdef _OPENMP
#pragma omp parallel for num_threads(eng->num_threads) schedule(static)
#endif
        for (int r = 0; r < sub_T; ++r) {
            float* dr = eng->hidden_b.data() + static_cast<size_t>(r) * H;
            const float* rr = eng->hidden_a.data() + static_cast<size_t>(r) * H;
            const float* bo = lw.attn_o_b.data();
            for (int c = 0; c < H; c += 4) {
                float32x4_t v = vaddq_f32(vld1q_f32(dr + c), vld1q_f32(bo + c));
                vst1q_f32(dr + c, vaddq_f32(v, vld1q_f32(rr + c)));
            }
            layernorm_row_neon(dr, dr, lw.attn_ln_w.data(), lw.attn_ln_b.data(), H, eps);
        }

        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sub_T, I, H, 1.0f,
                    eng->hidden_b.data(), H, lw.ff1_w.data(), H, 0.0f, eng->ff_buf.data(), I);

#ifdef _OPENMP
#pragma omp parallel for num_threads(eng->num_threads) schedule(static)
#endif
        for (int r = 0; r < sub_T; ++r) {
            float* row = eng->ff_buf.data() + static_cast<size_t>(r) * I;
            const float* b1 = lw.ff1_b.data();
            for (int c = 0; c < I; ++c) {
                float x = row[c] + b1[c];
                row[c] = 0.5f * x * (1.0f + erff(x * inv_sqrt2));
            }
        }

        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sub_T, H, I, 1.0f,
                    eng->ff_buf.data(), I, lw.ff2_w.data(), I, 0.0f, eng->hidden_a.data(), H);

#ifdef _OPENMP
#pragma omp parallel for num_threads(eng->num_threads) schedule(static)
#endif
        for (int r = 0; r < sub_T; ++r) {
            float* dr = eng->hidden_a.data() + static_cast<size_t>(r) * H;
            const float* rr = eng->hidden_b.data() + static_cast<size_t>(r) * H;
            const float* b2 = lw.ff2_b.data();
            for (int c = 0; c < H; c += 4) {
                float32x4_t v = vaddq_f32(vld1q_f32(dr + c), vld1q_f32(b2 + c));
                vst1q_f32(dr + c, vaddq_f32(v, vld1q_f32(rr + c)));
            }
            layernorm_row_neon(dr, dr, lw.out_ln_w.data(), lw.out_ln_b.data(), H, eps);
        }
    }

    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, sub_T, H, H, 1.0f,
                eng->hidden_a.data(), H, eng->mlm_dense_w.data(), H, 0.0f, eng->hidden_b.data(), H);

#ifdef _OPENMP
#pragma omp parallel for num_threads(eng->num_threads) schedule(static)
#endif
    for (int r = 0; r < sub_T; ++r) {
        float* row = eng->hidden_b.data() + static_cast<size_t>(r) * H;
        for (int c = 0; c < H; ++c) {
            float x = row[c] + eng->mlm_dense_b[c];
            row[c] = 0.5f * x * (1.0f + erff(x * inv_sqrt2));
        }
        layernorm_row_neon(row, row, eng->mlm_ln_w.data(), eng->mlm_ln_b.data(), H, eps);
    }
}

void run_mlm_pool_topk_amx(
    sce_engine* eng, int32_t doc_start, int32_t doc_end,
    const int32_t* cu_seqlens, int32_t tok_offset, int32_t sub_T, int32_t top_k
) {
    const int H = eng->mcfg.hidden_size;
    const int V = eng->mcfg.vocab_size;
    const int B_sub = doc_end - doc_start;
    const int V_tile = eng->vocab_tile;
    const int T_chunk = eng->mlm_token_chunk;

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
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, t_cnt, v_cnt, H, 1.0f,
                        eng->hidden_b.data() + static_cast<size_t>(t0) * H, H,
                        eng->word_emb.data() + static_cast<size_t>(v0) * H, H,
                        0.0f, eng->mlm_logits.data(), v_cnt);

#ifdef _OPENMP
#pragma omp parallel for num_threads(eng->num_threads) schedule(dynamic, 1)
#endif
            for (int b = 0; b < B_sub; ++b) {
                int s = std::max(doc_s[b], t0);
                int e = std::min(doc_e[b], t0 + t_cnt);
                if (s >= e) continue;
                float* drow = eng->doc_scores.data() + static_cast<size_t>(b) * v_cnt;
                for (int t = s; t < e; ++t) {
                    const float* lrow = eng->mlm_logits.data() + static_cast<size_t>(t - t0) * v_cnt;
                    int c = 0;
                    for (; c + 4 <= v_cnt; c += 4) {
                        vst1q_f32(drow + c, vmaxq_f32(vld1q_f32(drow + c), vld1q_f32(lrow + c)));
                    }
                    for (; c < v_cnt; ++c) {
                        if (lrow[c] > drow[c]) drow[c] = lrow[c];
                    }
                }
            }
        }

#ifdef _OPENMP
#pragma omp parallel for num_threads(eng->num_threads) schedule(static)
#endif
        for (int b = 0; b < B_sub; ++b) {
            const float* drow = eng->doc_scores.data() + static_cast<size_t>(b) * v_cnt;
            auto& heap = eng->doc_heaps[doc_start + b];
            for (int c = 0; c < v_cnt; ++c) {
                uint32_t vid = static_cast<uint32_t>(v0 + c);
                if (eng->is_special[vid]) continue;
                float x = drow[c] + eng->mlm_bias[vid];
                if (x <= 0.0f) continue;
                float w = std::log1pf(x);
                if (static_cast<int>(heap.size()) < top_k) {
                    heap.push_back({w, vid});
                    if (static_cast<int>(heap.size()) == top_k) {
                        std::make_heap(heap.begin(), heap.end(), cmp_min);
                    }
                } else if (w > heap[0].val) {
                    std::pop_heap(heap.begin(), heap.end(), cmp_min);
                    heap.back() = {w, vid};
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
    cfg->precision_mode = SCE_PREC_BF16;
    cfg->vocab_tile_size = 4096;
    cfg->mlm_token_chunk_size = 1024;
    cfg->enable_cuda_graph = 0;
    cfg->num_streams = 0;
}

int sce_engine_create(const sce_config_t* cfg, sce_engine_t** out_engine) {
    if (!cfg || !cfg->model_dir || !out_engine) return SCE_ERR_INVALID_ARG;
    *out_engine = nullptr;

    auto eng = std::make_unique<sce_engine>();
    eng->cfg = *cfg;
    std::string model_dir(cfg->model_dir);
    std::string err;

    if (!sce::load_model_config(model_dir, eng->mcfg, err)) {
        return SCE_ERR_MODEL_FORMAT;
    }
    if (cfg->special_token_ids && cfg->num_special_tokens > 0) {
        eng->mcfg.special_token_ids.assign(
            cfg->special_token_ids, cfg->special_token_ids + cfg->num_special_tokens);
    }

    int max_cores = detect_apple_core_count();
    // N-API defaults num_streams=2 for CUDA double buffering; only >2 is an explicit CPU thread cap.
    eng->num_threads = (cfg->num_streams > 2) ? std::min(cfg->num_streams, max_cores) : max_cores;
#ifdef _OPENMP
    omp_set_num_threads(eng->num_threads);
#endif

    sce::SafetensorsFile sf;
    if (!sf.open(model_dir + "/model.safetensors", err)) return SCE_ERR_IO;

    const int H = eng->mcfg.hidden_size;
    const int L = eng->mcfg.num_hidden_layers;
    const int I = eng->mcfg.intermediate_size;
    const int V = eng->mcfg.vocab_size;

    if (!sf.read_f32("bert.embeddings.word_embeddings.weight", eng->word_emb, err) ||
        !sf.read_f32("bert.embeddings.position_embeddings.weight", eng->pos_emb, err) ||
        !sf.read_f32("bert.embeddings.token_type_embeddings.weight", eng->type_emb, err) ||
        !sf.read_f32("bert.embeddings.LayerNorm.weight", eng->emb_ln_w, err) ||
        !sf.read_f32("bert.embeddings.LayerNorm.bias", eng->emb_ln_b, err)) {
        return SCE_ERR_MODEL_FORMAT;
    }

    eng->layers.resize(L);
    std::vector<float> q, k, v;
    for (int l = 0; l < L; ++l) {
        std::string pfx = "bert.encoder.layer." + std::to_string(l);
        auto& lw = eng->layers[l];
        if (!sf.read_f32(pfx + ".attention.self.query.weight", q, err) ||
            !sf.read_f32(pfx + ".attention.self.key.weight", k, err) ||
            !sf.read_f32(pfx + ".attention.self.value.weight", v, err)) {
            return SCE_ERR_MODEL_FORMAT;
        }
        lw.qkv_weight.resize(static_cast<size_t>(3 * H) * H);
        std::memcpy(lw.qkv_weight.data() + static_cast<size_t>(0) * H * H, q.data(), static_cast<size_t>(H) * H * sizeof(float));
        std::memcpy(lw.qkv_weight.data() + static_cast<size_t>(1) * H * H, k.data(), static_cast<size_t>(H) * H * sizeof(float));
        std::memcpy(lw.qkv_weight.data() + static_cast<size_t>(2) * H * H, v.data(), static_cast<size_t>(H) * H * sizeof(float));

        if (!sf.read_f32(pfx + ".attention.self.query.bias", q, err) ||
            !sf.read_f32(pfx + ".attention.self.key.bias", k, err) ||
            !sf.read_f32(pfx + ".attention.self.value.bias", v, err)) {
            return SCE_ERR_MODEL_FORMAT;
        }
        lw.qkv_bias.resize(3 * H);
        std::memcpy(lw.qkv_bias.data() + 0 * H, q.data(), H * sizeof(float));
        std::memcpy(lw.qkv_bias.data() + 1 * H, k.data(), H * sizeof(float));
        std::memcpy(lw.qkv_bias.data() + 2 * H, v.data(), H * sizeof(float));

        if (!sf.read_f32(pfx + ".attention.output.dense.weight", lw.attn_o_w, err) ||
            !sf.read_f32(pfx + ".attention.output.dense.bias", lw.attn_o_b, err) ||
            !sf.read_f32(pfx + ".attention.output.LayerNorm.weight", lw.attn_ln_w, err) ||
            !sf.read_f32(pfx + ".attention.output.LayerNorm.bias", lw.attn_ln_b, err) ||
            !sf.read_f32(pfx + ".intermediate.dense.weight", lw.ff1_w, err) ||
            !sf.read_f32(pfx + ".intermediate.dense.bias", lw.ff1_b, err) ||
            !sf.read_f32(pfx + ".output.dense.weight", lw.ff2_w, err) ||
            !sf.read_f32(pfx + ".output.dense.bias", lw.ff2_b, err) ||
            !sf.read_f32(pfx + ".output.LayerNorm.weight", lw.out_ln_w, err) ||
            !sf.read_f32(pfx + ".output.LayerNorm.bias", lw.out_ln_b, err)) {
            return SCE_ERR_MODEL_FORMAT;
        }
    }

    if (!sf.read_f32("cls.predictions.transform.dense.weight", eng->mlm_dense_w, err) ||
        !sf.read_f32("cls.predictions.transform.dense.bias", eng->mlm_dense_b, err) ||
        !sf.read_f32("cls.predictions.transform.LayerNorm.weight", eng->mlm_ln_w, err) ||
        !sf.read_f32("cls.predictions.transform.LayerNorm.bias", eng->mlm_ln_b, err) ||
        !sf.read_f32("cls.predictions.bias", eng->mlm_bias, err)) {
        return SCE_ERR_MODEL_FORMAT;
    }

    eng->is_special.assign(V, 0);
    for (int32_t sid : eng->mcfg.special_token_ids) {
        if (sid >= 0 && sid < V) eng->is_special[sid] = 1;
    }

    eng->cap_batch = std::max(64, cfg->max_batch_size);
    eng->cap_tokens = 4096;
    eng->vocab_tile = (cfg->vocab_tile_size > 0) ? cfg->vocab_tile_size : 4096;
    eng->mlm_token_chunk = (cfg->mlm_token_chunk_size > 0) ? cfg->mlm_token_chunk_size : 1024;

    eng->tok_pos.resize(eng->cap_tokens);
    eng->hidden_a.resize(static_cast<size_t>(eng->cap_tokens) * H);
    eng->hidden_b.resize(static_cast<size_t>(eng->cap_tokens) * H);
    eng->qkv_buf.resize(static_cast<size_t>(eng->cap_tokens) * 3 * H);
    eng->attn_out.resize(static_cast<size_t>(eng->cap_tokens) * H);
    eng->ff_buf.resize(static_cast<size_t>(eng->cap_tokens) * I);
    eng->mlm_logits.resize(static_cast<size_t>(eng->mlm_token_chunk) * eng->vocab_tile);
    eng->doc_scores.resize(static_cast<size_t>(eng->cap_batch) * eng->vocab_tile);
    const int max_L = eng->mcfg.max_position_embeddings;
    eng->attn_scores_scratch.resize(
        static_cast<size_t>(eng->cap_batch) * eng->mcfg.num_attention_heads * max_L * max_L);
    eng->doc_heaps.resize(eng->cap_batch);

    size_t w_floats = eng->word_emb.size() + eng->pos_emb.size() + eng->type_emb.size() +
                      eng->emb_ln_w.size() + eng->emb_ln_b.size() + eng->mlm_dense_w.size() +
                      eng->mlm_dense_b.size() + eng->mlm_ln_w.size() + eng->mlm_ln_b.size() + eng->mlm_bias.size();
    for (const auto& lw : eng->layers) {
        w_floats += lw.qkv_weight.size() + lw.qkv_bias.size() + lw.attn_o_w.size() + lw.attn_o_b.size() +
                    lw.attn_ln_w.size() + lw.attn_ln_b.size() + lw.ff1_w.size() + lw.ff1_b.size() +
                    lw.ff2_w.size() + lw.ff2_b.size() + lw.out_ln_w.size() + lw.out_ln_b.size();
    }
    eng->weights_bytes = w_floats * sizeof(float);
    eng->workspace_bytes = (eng->hidden_a.size() + eng->hidden_b.size() + eng->qkv_buf.size() +
                            eng->attn_out.size() + eng->ff_buf.size() + eng->mlm_logits.size() +
                            eng->doc_scores.size()) * sizeof(float);

    *out_engine = eng.release();
    return SCE_OK;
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

    double t_start = now_ms(), emb_ms = 0.0, bert_ms = 0.0, mlm_ms = 0.0;
    for (int32_t b = 0; b < batch_size; ++b) {
        engine->doc_heaps[b].clear();
        engine->doc_heaps[b].reserve(top_k);
    }

    int32_t d0 = 0;
    while (d0 < batch_size) {
        int32_t tok0 = cu_seqlens[d0], d1 = d0;
        while (d1 < batch_size && (cu_seqlens[d1 + 1] - tok0) <= engine->cap_tokens) {
            ++d1;
        }
        if (d1 == d0) d1 = d0 + 1;
        int32_t sub_T = cu_seqlens[d1] - tok0;

        double t0 = now_ms();
        run_emb_ln(engine, token_ids, cu_seqlens, d0, d1, tok0, sub_T);
        double t1 = now_ms();
        run_bert_and_mlm_transform(engine, d0, d1, cu_seqlens, tok0, sub_T);
        double t2 = now_ms();
        run_mlm_pool_topk_amx(engine, d0, d1, cu_seqlens, tok0, sub_T, top_k);
        double t3 = now_ms();

        emb_ms += (t1 - t0);
        bert_ms += (t2 - t1);
        mlm_ms += (t3 - t2);
        d0 = d1;
    }

#ifdef _OPENMP
#pragma omp parallel for num_threads(engine->num_threads) schedule(static)
#endif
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
        for (int32_t j = 0; j < cnt; ++j) {
            ids_dst[j] = h[j].id;
            val_dst[j] = h[j].val;
        }
        for (int32_t j = cnt; j < top_k; ++j) {
            ids_dst[j] = 0;
            val_dst[j] = 0.0f;
        }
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
    return sce_engine_encode_packed_topk(
        engine, token_ids, cu_seqlens, batch_size, max_seqlen, top_k,
        out_term_ids, out_weights, out_counts);
}

int sce_engine_encode_packed_dense(
    sce_engine_t* engine, const int32_t*, const int32_t*, int32_t, int32_t, float*
) {
    if (engine) engine->last_error = "dense output not supported on Accelerate tiled engine";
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
