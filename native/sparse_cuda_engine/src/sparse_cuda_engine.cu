#include "sparse_cuda_engine.h"
#include "cuda_kernels.cuh"
#include "safetensors_loader.hpp"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr int32_t kDefaultHidden = 768;
constexpr int32_t kDefaultHeads = 12;
constexpr int32_t kDefaultHeadDim = 64;
constexpr int32_t kDefaultInter = 3072;
constexpr int32_t kDefaultLayers = 12;
constexpr int32_t kMaxVocabPadAlign = 256;
constexpr size_t kCublasWorkspaceBytes = 32ULL * 1024 * 1024;
constexpr int32_t kIter1MlmTokenChunk = 2048;
constexpr int32_t kBertActCap = 16384;

inline int32_t align_up(int32_t x, int32_t a) {
    return ((x + a - 1) / a) * a;
}

struct GemmCacheKey {
    int32_t M;
    int32_t N;
    int32_t K;
    int32_t has_bias;
    int32_t tag;  // bit0: out_f32, bit1: fp16

    bool operator==(const GemmCacheKey& o) const {
        return M == o.M && N == o.N && K == o.K && has_bias == o.has_bias && tag == o.tag;
    }
};

struct GemmCacheHash {
    size_t operator()(const GemmCacheKey& k) const {
        uint64_t h = static_cast<uint64_t>(k.M);
        h = h * 1315423911ULL ^ static_cast<uint64_t>(k.N);
        h = h * 2654435761ULL ^ static_cast<uint64_t>(k.K);
        h = (h << 4) ^ static_cast<uint64_t>((k.has_bias << 2) | k.tag);
        return static_cast<size_t>(h);
    }
};

struct CachedGemmAlgo {
    cublasLtMatmulAlgo_t algo{};
    bool valid = false;
    bool use_epilogue_bias = false;
};

struct LayerWeights {
    void* qkv_w = nullptr;      // [3*H, H] (BF16 or FP16)
    void* qkv_b_act = nullptr;  // [3*H] (BF16 or FP16)
    float* qkv_b_f32 = nullptr; // [3*H]
    void* att_out_w = nullptr;  // [H, H]
    float* att_out_b = nullptr; // [H]
    float* att_ln_w = nullptr;  // [H]
    float* att_ln_b = nullptr;  // [H]
    void* ff1_w = nullptr;      // [I, H]
    float* ff1_b = nullptr;     // [I]
    void* ff2_w = nullptr;      // [H, I]
    float* ff2_b = nullptr;     // [H]
    float* out_ln_w = nullptr;  // [H]
    float* out_ln_b = nullptr;  // [H]
};

}  // namespace

struct sce_engine {
    sce_config_t cfg{};
    sce::ModelConfig mcfg{};
    int32_t vocab_padded = 0;
    bool is_fp16 = false;

    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cublasLtHandle_t lt_handle = nullptr;
    uint8_t* d_lt_workspace = nullptr;

    cublasLtMatmulDesc_t desc_default = nullptr;
    cublasLtMatmulDesc_t desc_bias = nullptr;
    std::unordered_map<GemmCacheKey, CachedGemmAlgo, GemmCacheHash> algo_cache;

    // Weights on GPU
    void* d_word_emb = nullptr;      // [vocab_padded, H]
    float* d_pos_emb = nullptr;      // [max_pos, H]
    float* d_type_emb = nullptr;     // [type_vocab, H]
    float* d_emb_ln_w = nullptr;     // [H]
    float* d_emb_ln_b = nullptr;     // [H]
    std::vector<LayerWeights> layers;
    void* d_mlm_dense_w = nullptr;   // [H, H]
    float* d_mlm_dense_b = nullptr;  // [H]
    float* d_mlm_ln_w = nullptr;     // [H]
    float* d_mlm_ln_b = nullptr;     // [H]
    float* d_mlm_bias = nullptr;     // [vocab_size]
    uint8_t* d_special_mask = nullptr;

    // Workspace on GPU
    int32_t bert_act_cap = 0;
    int32_t* d_token_ids = nullptr;          // [max_total_tokens]
    int32_t* d_cu_seqlens = nullptr;         // [max_batch_size + 1]
    int32_t* d_tok_pipe[2] = {nullptr, nullptr};  // [bert_act_cap] double-buffered H2D
    int32_t* d_cu_pipe[2] = {nullptr, nullptr};   // [max_batch_size + 1]
    int32_t* d_pos_ids = nullptr;            // [bert_act_cap]
    int32_t* d_pos_ids_b1 = nullptr;         // [max_seqlen]
    void* d_x = nullptr;                     // [bert_act_cap, H] (BF16/FP16)
    float* d_x_f32 = nullptr;                // [bert_act_cap, H]
    float* d_tmp_f32 = nullptr;              // [bert_act_cap, H]
    void* d_act_scratch = nullptr;           // [bert_act_cap, I]

    // MLM / Pooling / Top-K scratch
    size_t mlm_tile_cap_elems = 0;
    int32_t mlm_score_max_B = 0;
    void* d_mlm_logits = nullptr;
    float* d_mlm_scores = nullptr;
    uint32_t* d_out_ids = nullptr;           // [max_batch_size, 1024]
    float* d_out_vals = nullptr;             // [max_batch_size, 1024]
    int32_t* d_out_counts = nullptr;         // [max_batch_size]

    // Pinned host staging buffers
    int32_t* h_pinned_tokens_b1 = nullptr;
    int32_t* h_pinned_cu_b1 = nullptr;
    int32_t* h_pipe_tok[2] = {nullptr, nullptr};
    int32_t* h_pipe_cu[2] = {nullptr, nullptr};
    uint32_t* h_pinned_ids = nullptr;
    float* h_pinned_vals = nullptr;
    int32_t* h_pinned_counts = nullptr;

    // Events & Graph cache
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_h2d = nullptr;
    cudaEvent_t ev_emb = nullptr;
    cudaEvent_t ev_bert = nullptr;
    cudaEvent_t ev_mlm = nullptr;
    cudaEvent_t ev_d2h = nullptr;
    cudaEvent_t ev_h2d_done[2] = {nullptr, nullptr};
    cudaEvent_t ev_comp_done[2] = {nullptr, nullptr};
    std::unordered_map<uint64_t, cudaGraphExec_t> b1_graphs;

    uint64_t weights_vram_bytes = 0;
    uint64_t workspace_vram_bytes = 0;
    sce_perf_stats_t last_stats{};
    std::string backend_name;
    std::string last_error;

    std::vector<void*> gpu_allocs;
    std::vector<void*> host_pinned_allocs;

    template <typename T>
    bool gpu_malloc(T** ptr, size_t count, uint64_t& byte_acc) {
        size_t bytes = count * sizeof(T);
        if (bytes == 0) {
            *ptr = nullptr;
            return true;
        }
        cudaError_t e = cudaMalloc(reinterpret_cast<void**>(ptr), bytes);
        if (e != cudaSuccess) {
            last_error = std::string("cudaMalloc failed: ") + cudaGetErrorString(e);
            return false;
        }
        gpu_allocs.push_back(*ptr);
        byte_acc += bytes;
        return true;
    }

    ~sce_engine() {
        for (auto& kv : b1_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        for (void* p : gpu_allocs) {
            if (p) cudaFree(p);
        }
        for (void* p : host_pinned_allocs) {
            if (p) cudaFreeHost(p);
        }
        if (desc_default) cublasLtMatmulDescDestroy(desc_default);
        if (desc_bias) cublasLtMatmulDescDestroy(desc_bias);
        if (lt_handle) cublasLtDestroy(lt_handle);
        if (ev_start) cudaEventDestroy(ev_start);
        if (ev_h2d) cudaEventDestroy(ev_h2d);
        if (ev_emb) cudaEventDestroy(ev_emb);
        if (ev_bert) cudaEventDestroy(ev_bert);
        if (ev_mlm) cudaEventDestroy(ev_mlm);
        if (ev_d2h) cudaEventDestroy(ev_d2h);
        for (int i = 0; i < 2; ++i) {
            if (ev_h2d_done[i]) cudaEventDestroy(ev_h2d_done[i]);
            if (ev_comp_done[i]) cudaEventDestroy(ev_comp_done[i]);
        }
        if (copy_stream) cudaStreamDestroy(copy_stream);
        if (stream) cudaStreamDestroy(stream);
    }
};

namespace {

bool upload_f32(sce_engine* eng, const std::vector<float>& host, float** d_ptr, uint64_t& acc) {
    if (!eng->gpu_malloc(d_ptr, host.size(), acc)) return false;
    cudaError_t e = cudaMemcpyAsync(*d_ptr, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice, eng->stream);
    if (e != cudaSuccess || (e = cudaStreamSynchronize(eng->stream)) != cudaSuccess) {
        eng->last_error = std::string("cudaMemcpy F32 failed: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool upload_f32_as_act(
    sce_engine* eng, const std::vector<float>& host, void** d_ptr, float* d_stage, size_t stage_cap, uint64_t& acc) {
    uint16_t* typed_ptr = nullptr;
    if (!eng->gpu_malloc(&typed_ptr, host.size(), acc)) return false;
    *d_ptr = typed_ptr;

    size_t n = host.size();
    size_t offset = 0;
    while (offset < n) {
        size_t chunk = std::min(stage_cap, n - offset);
        cudaError_t e = cudaMemcpyAsync(d_stage, host.data() + offset, chunk * sizeof(float), cudaMemcpyHostToDevice, eng->stream);
        if (e != cudaSuccess) {
            eng->last_error = std::string("cudaMemcpyAsync stage failed: ") + cudaGetErrorString(e);
            return false;
        }
        if (eng->is_fp16) {
            sce::launch_convert_f32_to_fp16(
                d_stage, reinterpret_cast<__half*>(typed_ptr) + offset, static_cast<int64_t>(chunk), eng->stream);
        } else {
            sce::launch_convert_f32_to_bf16(
                d_stage, reinterpret_cast<__nv_bfloat16*>(typed_ptr) + offset, static_cast<int64_t>(chunk), eng->stream);
        }
        offset += chunk;
    }
    cudaError_t e = cudaStreamSynchronize(eng->stream);
    if (e != cudaSuccess) {
        eng->last_error = std::string("act convert sync failed: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

int run_gemm_act_impl(
    sce_engine* eng,
    int32_t M,
    int32_t N,
    int32_t K,
    const void* A_w_rowmajor_NxK,
    const void* B_x_rowmajor_MxK,
    void* D_y_rowmajor_MxN,
    cudaDataType_t D_dtype,
    const void* bias_act,
    int32_t ld_A,
    int32_t ld_B,
    int32_t ld_D) {
    if (M == 0 || N == 0 || K == 0) return SCE_OK;

    cudaDataType_t act_dtype = eng->is_fp16 ? CUDA_R_16F : CUDA_R_16BF;
    cublasLtMatrixLayout_t layoutA = nullptr, layoutB = nullptr, layoutD = nullptr;
    if (cublasLtMatrixLayoutCreate(&layoutA, act_dtype, K, N, ld_A) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&layoutB, act_dtype, K, M, ld_B) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&layoutD, D_dtype, N, M, ld_D) != CUBLAS_STATUS_SUCCESS) {
        if (layoutA) cublasLtMatrixLayoutDestroy(layoutA);
        if (layoutB) cublasLtMatrixLayoutDestroy(layoutB);
        if (layoutD) cublasLtMatrixLayoutDestroy(layoutD);
        eng->last_error = "cublasLtMatrixLayoutCreate failed";
        return SCE_ERR_CUBLAS;
    }

    int32_t tag = ((D_dtype == CUDA_R_32F) ? 1 : 0) | (eng->is_fp16 ? 2 : 0);
    GemmCacheKey key{M, N, K, bias_act ? 1 : 0, tag};
    auto it = eng->algo_cache.find(key);
    CachedGemmAlgo cached;
    if (it != eng->algo_cache.end()) {
        cached = it->second;
    } else {
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t ws_bytes = kCublasWorkspaceBytes;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));

        constexpr int kMaxHeur = 24;
        cublasLtMatmulHeuristicResult_t heurs[kMaxHeur]{};
        int returned = 0;
        cublasStatus_t st = CUBLAS_STATUS_NOT_SUPPORTED;
        bool try_bias = (bias_act != nullptr);

        auto pick_best_algo = [&](cublasLtMatmulDesc_t dsc, const cublasLtMatmulHeuristicResult_t* hs, int n_cand, cublasLtMatmulAlgo_t& out_algo) -> bool {
            if (n_cand <= 0) return false;
            if (n_cand == 1 || M > 2048) {
                for (int c = 0; c < n_cand; ++c) {
                    if (hs[c].state == CUBLAS_STATUS_SUCCESS && hs[c].workspaceSize <= kCublasWorkspaceBytes) {
                        out_algo = hs[c].algo;
                        return true;
                    }
                }
                return false;
            }
            if (dsc == eng->desc_bias && bias_act) {
                cublasLtMatmulDescSetAttribute(dsc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_act, sizeof(bias_act));
            }
            cudaEvent_t ev0, ev1;
            cudaEventCreate(&ev0);
            cudaEventCreate(&ev1);
            float best_ms = 1e30f;
            bool found = false;
            float a = 1.0f, b = 0.0f;
            for (int c = 0; c < n_cand; ++c) {
                if (hs[c].state != CUBLAS_STATUS_SUCCESS || hs[c].workspaceSize > kCublasWorkspaceBytes) continue;
                cublasStatus_t wst = cublasLtMatmul(
                    eng->lt_handle, dsc, &a, A_w_rowmajor_NxK, layoutA, B_x_rowmajor_MxK, layoutB,
                    &b, D_y_rowmajor_MxN, layoutD, D_y_rowmajor_MxN, layoutD,
                    &hs[c].algo, eng->d_lt_workspace, kCublasWorkspaceBytes, eng->stream);
                if (wst != CUBLAS_STATUS_SUCCESS) continue;
                cudaEventRecord(ev0, eng->stream);
                for (int r = 0; r < 3; ++r) {
                    cublasLtMatmul(
                        eng->lt_handle, dsc, &a, A_w_rowmajor_NxK, layoutA, B_x_rowmajor_MxK, layoutB,
                        &b, D_y_rowmajor_MxN, layoutD, D_y_rowmajor_MxN, layoutD,
                        &hs[c].algo, eng->d_lt_workspace, kCublasWorkspaceBytes, eng->stream);
                }
                cudaEventRecord(ev1, eng->stream);
                cudaEventSynchronize(ev1);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev0, ev1);
                if (ms < best_ms) {
                    best_ms = ms;
                    out_algo = hs[c].algo;
                    found = true;
                }
            }
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            return found;
        };

        if (try_bias) {
            st = cublasLtMatmulAlgoGetHeuristic(
                eng->lt_handle, eng->desc_bias, layoutA, layoutB, layoutD, layoutD, pref, kMaxHeur, heurs, &returned);
            if (st == CUBLAS_STATUS_SUCCESS && pick_best_algo(eng->desc_bias, heurs, returned, cached.algo)) {
                cached.valid = true;
                cached.use_epilogue_bias = true;
            }
        }
        if (!cached.valid) {
            st = cublasLtMatmulAlgoGetHeuristic(
                eng->lt_handle, eng->desc_default, layoutA, layoutB, layoutD, layoutD, pref, kMaxHeur, heurs, &returned);
            if (st == CUBLAS_STATUS_SUCCESS && pick_best_algo(eng->desc_default, heurs, returned, cached.algo)) {
                cached.valid = true;
                cached.use_epilogue_bias = false;
            }
        }
        cublasLtMatmulPreferenceDestroy(pref);
        if (!cached.valid) {
            cublasLtMatrixLayoutDestroy(layoutA);
            cublasLtMatrixLayoutDestroy(layoutB);
            cublasLtMatrixLayoutDestroy(layoutD);
            eng->last_error = "cublasLtMatmulAlgoGetHeuristic returned no algorithm";
            return SCE_ERR_CUBLAS;
        }
        eng->algo_cache.emplace(key, cached);
    }

    cublasLtMatmulDesc_t desc = cached.use_epilogue_bias ? eng->desc_bias : eng->desc_default;
    if (cached.use_epilogue_bias) {
        cublasStatus_t bst = cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias_act, sizeof(bias_act));
        if (bst != CUBLAS_STATUS_SUCCESS) {
            cublasLtMatrixLayoutDestroy(layoutA);
            cublasLtMatrixLayoutDestroy(layoutB);
            cublasLtMatrixLayoutDestroy(layoutD);
            eng->last_error = "set bias pointer failed";
            return SCE_ERR_CUBLAS;
        }
    }

    float alpha = 1.0f;
    float beta = 0.0f;
    cublasStatus_t st = cublasLtMatmul(
        eng->lt_handle, desc, &alpha,
        A_w_rowmajor_NxK, layoutA,
        B_x_rowmajor_MxK, layoutB,
        &beta,
        D_y_rowmajor_MxN, layoutD,
        D_y_rowmajor_MxN, layoutD,
        &cached.algo,
        eng->d_lt_workspace,
        kCublasWorkspaceBytes,
        eng->stream);

    cublasLtMatrixLayoutDestroy(layoutA);
    cublasLtMatrixLayoutDestroy(layoutB);
    cublasLtMatrixLayoutDestroy(layoutD);

    if (st != CUBLAS_STATUS_SUCCESS) {
        eng->last_error = "cublasLtMatmul failed with status " + std::to_string(static_cast<int>(st));
        return SCE_ERR_CUBLAS;
    }
    return SCE_OK;
}

int run_gemm_act(
    sce_engine* eng, int32_t M, int32_t N, int32_t K,
    const void* A, const void* B, void* D, const void* bias_act,
    int32_t ld_A, int32_t ld_B, int32_t ld_D) {
    cudaDataType_t dt = eng->is_fp16 ? CUDA_R_16F : CUDA_R_16BF;
    return run_gemm_act_impl(eng, M, N, K, A, B, D, dt, bias_act, ld_A, ld_B, ld_D);
}

int run_gemm_act_out_f32(
    sce_engine* eng, int32_t M, int32_t N, int32_t K,
    const void* A, const void* B, float* D,
    int32_t ld_A, int32_t ld_B, int32_t ld_D) {
    return run_gemm_act_impl(eng, M, N, K, A, B, D, CUDA_R_32F, nullptr, ld_A, ld_B, ld_D);
}

template <typename T>
__global__ void add_bias_fallback_kernel(T* data, const T* bias, int32_t M, int32_t N) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(M) * N;
    if (idx >= total) return;
    int32_t col = static_cast<int32_t>(idx % N);
    if constexpr (std::is_same_v<T, __half>) {
        data[idx] = __float2half_rn(__half2float(data[idx]) + __half2float(bias[col]));
    } else {
        data[idx] = __float2bfloat16(__bfloat162float(data[idx]) + __bfloat162float(bias[col]));
    }
}

int run_gemm_act_with_bias(
    sce_engine* eng, int32_t M, int32_t N, int32_t K,
    const void* A, const void* B, void* D, const void* bias_act) {
    int rc = run_gemm_act(eng, M, N, K, A, B, D, bias_act, K, K, N);
    if (rc != SCE_OK) return rc;
    int32_t tag = eng->is_fp16 ? 2 : 0;
    GemmCacheKey key{M, N, K, 1, tag};
    auto it = eng->algo_cache.find(key);
    if (it != eng->algo_cache.end() && !it->second.use_epilogue_bias) {
        int64_t total = static_cast<int64_t>(M) * N;
        int blocks = static_cast<int>((total + 255) / 256);
        if (eng->is_fp16) {
            add_bias_fallback_kernel<__half><<<blocks, 256, 0, eng->stream>>>(
                reinterpret_cast<__half*>(D), reinterpret_cast<const __half*>(bias_act), M, N);
        } else {
            add_bias_fallback_kernel<__nv_bfloat16><<<blocks, 256, 0, eng->stream>>>(
                reinterpret_cast<__nv_bfloat16*>(D), reinterpret_cast<const __nv_bfloat16*>(bias_act), M, N);
        }
    }
    return SCE_OK;
}

template <typename T>
int run_chunk_forward_typed(
    sce_engine* eng,
    const int32_t* d_tok_chunk,
    const int32_t* d_cu_ptr,
    int32_t tok_base,
    int32_t chunk_B,
    int32_t chunk_T,
    int32_t chunk_max_len,
    int32_t doc_out_offset,
    int32_t top_k,
    bool use_b1_prefill_pos,
    const int32_t* h_cu_host,
    int32_t h_cu_base_idx,
    cudaEvent_t ev_e,
    cudaEvent_t ev_b) {
    const int32_t H = eng->mcfg.hidden_size;
    const int32_t I = eng->mcfg.intermediate_size;
    const int32_t V = eng->mcfg.vocab_size;
    const float eps = eng->mcfg.layer_norm_eps;
    cudaStream_t st = eng->stream;

    T* d_x_t = reinterpret_cast<T*>(eng->d_x);
    T* d_tmp_t = reinterpret_cast<T*>(eng->d_tmp_f32);
    T* d_act_t = reinterpret_cast<T*>(eng->d_act_scratch);
    float* d_att_out_f32 = reinterpret_cast<float*>(eng->d_act_scratch);

    const int32_t* pos_ptr = use_b1_prefill_pos ? eng->d_pos_ids_b1 : eng->d_pos_ids;
    if (!use_b1_prefill_pos) {
        sce::launch_build_varlen_metadata(d_cu_ptr, tok_base, chunk_B, eng->d_pos_ids, nullptr, st);
    }
    sce::launch_fused_embedding_ln_t<T>(
        d_tok_chunk, pos_ptr, reinterpret_cast<const T*>(eng->d_word_emb),
        eng->d_pos_emb, eng->d_type_emb, eng->d_emb_ln_w, eng->d_emb_ln_b,
        eps, chunk_T, H, eng->d_x_f32, d_x_t, st);
    if (ev_e) cudaEventRecord(ev_e, st);

    for (int l = 0; l < kDefaultLayers; ++l) {
        const LayerWeights& lw = eng->layers[l];
        int rc = run_gemm_act_with_bias(eng, chunk_T, 3 * H, H, lw.qkv_w, d_x_t, d_act_t, lw.qkv_b_act);
        if (rc != SCE_OK) return rc;

        sce::launch_varlen_flash_attn_t<T>(
            d_act_t, d_cu_ptr, tok_base, chunk_B, chunk_max_len, kDefaultHeads, kDefaultHeadDim, d_tmp_t, st);

        rc = run_gemm_act_out_f32(eng, chunk_T, H, H, lw.att_out_w, d_tmp_t, d_att_out_f32, H, H, H);
        if (rc != SCE_OK) return rc;

        sce::launch_bias_residual_ln_t<T>(
            d_att_out_f32, lw.att_out_b, lw.att_ln_w, lw.att_ln_b, eps, chunk_T, H, eng->d_x_f32, d_x_t, st);

        rc = run_gemm_act(eng, chunk_T, I, H, lw.ff1_w, d_x_t, d_act_t, nullptr, H, H, I);
        if (rc != SCE_OK) return rc;

        sce::launch_bias_gelu_inplace_t<T>(d_act_t, lw.ff1_b, chunk_T, I, st);

        rc = run_gemm_act_out_f32(eng, chunk_T, H, I, lw.ff2_w, d_act_t, eng->d_tmp_f32, I, I, H);
        if (rc != SCE_OK) return rc;

        sce::launch_bias_residual_ln_t<T>(
            eng->d_tmp_f32, lw.ff2_b, lw.out_ln_w, lw.out_ln_b, eps, chunk_T, H, eng->d_x_f32, d_x_t, st);
    }
    if (ev_b) cudaEventRecord(ev_b, st);

    int rc = run_gemm_act_out_f32(eng, chunk_T, H, H, eng->d_mlm_dense_w, d_x_t, eng->d_tmp_f32, H, H, H);
    if (rc != SCE_OK) return rc;
    sce::launch_mlm_transform_gelu_ln_t<T>(
        eng->d_tmp_f32, eng->d_mlm_dense_b, eng->d_mlm_ln_w, eng->d_mlm_ln_b, eps, chunk_T, H, d_x_t, st);

    if (eng->cfg.vocab_tile_size < 0) {
        int32_t doc_idx = 0;
        while (doc_idx < chunk_B) {
            int32_t doc_start = doc_idx;
            int32_t rel_tok_start = h_cu_host[h_cu_base_idx + doc_start] - h_cu_host[h_cu_base_idx];
            int32_t doc_end = doc_start + 1;
            while (doc_end < chunk_B &&
                   (h_cu_host[h_cu_base_idx + doc_end + 1] - h_cu_host[h_cu_base_idx] - rel_tok_start) <= kIter1MlmTokenChunk) {
                ++doc_end;
            }
            int32_t sub_B = doc_end - doc_start;
            int32_t sub_T = (h_cu_host[h_cu_base_idx + doc_end] - h_cu_host[h_cu_base_idx]) - rel_tok_start;

            rc = run_gemm_act(
                eng, sub_T, eng->vocab_padded, H,
                eng->d_word_emb, d_x_t + static_cast<size_t>(rel_tok_start) * H, eng->d_mlm_logits,
                nullptr, H, H, eng->vocab_padded);
            if (rc != SCE_OK) return rc;

            sce::launch_segment_max_bias_relu_log1p_t<T>(
                reinterpret_cast<const T*>(eng->d_mlm_logits), eng->vocab_padded,
                eng->d_mlm_bias, eng->d_special_mask,
                d_cu_ptr + doc_start, tok_base + rel_tok_start, sub_B, V, eng->d_mlm_scores, st);
            sce::launch_row_topk(
                eng->d_mlm_scores, sub_B, V, top_k,
                eng->d_out_ids + static_cast<size_t>(doc_out_offset + doc_start) * top_k,
                eng->d_out_vals + static_cast<size_t>(doc_out_offset + doc_start) * top_k,
                eng->d_out_counts + doc_out_offset + doc_start, st);
            doc_idx = doc_end;
        }
    } else {
        const int32_t t_chunk_max = eng->cfg.mlm_token_chunk_size;
        const int32_t b_chunk_max = eng->mlm_score_max_B;
        int32_t doc_idx = 0;
        while (doc_idx < chunk_B) {
            int32_t doc_start = doc_idx;
            int32_t rel_tok_start = h_cu_host[h_cu_base_idx + doc_start] - h_cu_host[h_cu_base_idx];
            int32_t doc_end = doc_start + 1;
            while (doc_end < chunk_B &&
                   (doc_end - doc_start) < b_chunk_max &&
                   (h_cu_host[h_cu_base_idx + doc_end + 1] - h_cu_host[h_cu_base_idx] - rel_tok_start) <= t_chunk_max) {
                ++doc_end;
            }
            int32_t sub_B = doc_end - doc_start;
            int32_t sub_T = (h_cu_host[h_cu_base_idx + doc_end] - h_cu_host[h_cu_base_idx]) - rel_tok_start;

            int32_t max_cols_in_l2 = static_cast<int32_t>(eng->mlm_tile_cap_elems / std::max(1, sub_T));
            int32_t v_tile = (eng->cfg.vocab_tile_size > 0)
                ? std::min(eng->cfg.vocab_tile_size, max_cols_in_l2)
                : max_cols_in_l2;
            v_tile = std::min(eng->vocab_padded, std::max(256, (v_tile / 256) * 256));

            for (int32_t v0 = 0; v0 < V; v0 += v_tile) {
                int32_t v_act = std::min(v_tile, V - v0);
                int32_t v_gemm_n = align_up(v_act, 64);
                rc = run_gemm_act(
                    eng, sub_T, v_gemm_n, H,
                    reinterpret_cast<const T*>(eng->d_word_emb) + static_cast<size_t>(v0) * H,
                    d_x_t + static_cast<size_t>(rel_tok_start) * H,
                    eng->d_mlm_logits, nullptr, H, H, v_gemm_n);
                if (rc != SCE_OK) return rc;

                sce::launch_vocab_tile_segment_max_pool_t<T>(
                    reinterpret_cast<const T*>(eng->d_mlm_logits), v_gemm_n,
                    eng->d_mlm_bias, eng->d_special_mask,
                    d_cu_ptr + doc_start, tok_base + rel_tok_start, sub_B, v0, v_act, V, eng->d_mlm_scores, st);
            }
            sce::launch_row_topk(
                eng->d_mlm_scores, sub_B, V, top_k,
                eng->d_out_ids + static_cast<size_t>(doc_out_offset + doc_start) * top_k,
                eng->d_out_vals + static_cast<size_t>(doc_out_offset + doc_start) * top_k,
                eng->d_out_counts + doc_out_offset + doc_start, st);
            doc_idx = doc_end;
        }
    }
    return SCE_OK;
}

int run_chunk_forward(
    sce_engine* eng,
    const int32_t* d_tok_chunk,
    const int32_t* d_cu_ptr,
    int32_t tok_base,
    int32_t chunk_B,
    int32_t chunk_T,
    int32_t chunk_max_len,
    int32_t doc_out_offset,
    int32_t top_k,
    bool use_b1_prefill_pos,
    const int32_t* h_cu_host,
    int32_t h_cu_base_idx,
    cudaEvent_t ev_e,
    cudaEvent_t ev_b) {
    if (eng->is_fp16) {
        return run_chunk_forward_typed<__half>(
            eng, d_tok_chunk, d_cu_ptr, tok_base, chunk_B, chunk_T, chunk_max_len,
            doc_out_offset, top_k, use_b1_prefill_pos, h_cu_host, h_cu_base_idx, ev_e, ev_b);
    }
    return run_chunk_forward_typed<__nv_bfloat16>(
        eng, d_tok_chunk, d_cu_ptr, tok_base, chunk_B, chunk_T, chunk_max_len,
        doc_out_offset, top_k, use_b1_prefill_pos, h_cu_host, h_cu_base_idx, ev_e, ev_b);
}

}  // namespace

extern "C" {

void sce_config_init(sce_config_t* cfg) {
    if (!cfg) return;
    std::memset(cfg, 0, sizeof(*cfg));
    cfg->max_batch_size = 512;
    cfg->max_total_tokens = 163840;
    cfg->max_seqlen = 512;
    cfg->precision_mode = SCE_PREC_BF16;
    cfg->vocab_tile_size = 0;
    cfg->mlm_token_chunk_size = 0;
    cfg->enable_cuda_graph = 0;
    cfg->num_streams = 1;
}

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

int sce_engine_create(const sce_config_t* cfg, sce_engine_t** out_engine) {
    if (!cfg || !cfg->model_dir || !out_engine) return SCE_ERR_INVALID_ARG;
    *out_engine = nullptr;
    if (cfg->precision_mode != SCE_PREC_BF16 && cfg->precision_mode != SCE_PREC_FP16) {
        return SCE_ERR_UNSUPPORTED;
    }

    auto eng = std::make_unique<sce_engine>();
    eng->cfg = *cfg;
    eng->is_fp16 = (cfg->precision_mode == SCE_PREC_FP16);
    if (eng->cfg.max_batch_size <= 0) eng->cfg.max_batch_size = 512;
    if (eng->cfg.max_total_tokens <= 0) eng->cfg.max_total_tokens = 163840;
    if (eng->cfg.max_seqlen <= 0) eng->cfg.max_seqlen = 512;

    if (cudaSetDevice(eng->cfg.device_id) != cudaSuccess) return SCE_ERR_CUDA;
    if (cudaStreamCreateWithFlags(&eng->stream, cudaStreamNonBlocking) != cudaSuccess) return SCE_ERR_CUDA;
    if (cudaStreamCreateWithFlags(&eng->copy_stream, cudaStreamNonBlocking) != cudaSuccess) return SCE_ERR_CUDA;
    if (cublasLtCreate(&eng->lt_handle) != CUBLAS_STATUS_SUCCESS) return SCE_ERR_CUBLAS;

    cudaEventCreate(&eng->ev_start);
    cudaEventCreate(&eng->ev_h2d);
    cudaEventCreate(&eng->ev_emb);
    cudaEventCreate(&eng->ev_bert);
    cudaEventCreate(&eng->ev_mlm);
    cudaEventCreate(&eng->ev_d2h);
    for (int i = 0; i < 2; ++i) {
        cudaEventCreateWithFlags(&eng->ev_h2d_done[i], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&eng->ev_comp_done[i], cudaEventDisableTiming);
    }

    std::string err;
    std::string model_dir(cfg->model_dir);
    if (!sce::load_model_config(model_dir, eng->mcfg, err)) {
        std::fprintf(stderr, "[SCE] config error: %s\n", err.c_str());
        return SCE_ERR_IO;
    }
    if (eng->mcfg.hidden_size != kDefaultHidden ||
        eng->mcfg.num_hidden_layers != kDefaultLayers ||
        eng->mcfg.num_attention_heads != kDefaultHeads ||
        eng->mcfg.intermediate_size != kDefaultInter) {
        return SCE_ERR_MODEL_FORMAT;
    }

    if (cfg->special_token_ids && cfg->num_special_tokens > 0) {
        eng->mcfg.special_token_ids.assign(
            cfg->special_token_ids, cfg->special_token_ids + cfg->num_special_tokens);
    }

    sce::SafetensorsFile sf;
    if (!sf.open(model_dir + "/model.safetensors", err)) {
        std::fprintf(stderr, "[SCE] safetensors open error: %s\n", err.c_str());
        return SCE_ERR_IO;
    }

    const int32_t H = eng->mcfg.hidden_size;
    const int32_t V = eng->mcfg.vocab_size;
    eng->vocab_padded = align_up(V, kMaxVocabPadAlign);

    float* d_stage = nullptr;
    size_t stage_elems = static_cast<size_t>(eng->vocab_padded) * H;
    if (cudaMalloc(reinterpret_cast<void**>(&d_stage), stage_elems * sizeof(float)) != cudaSuccess) {
        return SCE_ERR_OOM;
    }
    auto free_stage = [&]() {
        if (d_stage) {
            cudaFree(d_stage);
            d_stage = nullptr;
        }
    };

    std::vector<float> buf, buf_q, buf_k, buf_v;

    if (!sf.read_f32("bert.embeddings.word_embeddings.weight", buf, err)) {
        free_stage();
        return SCE_ERR_MODEL_FORMAT;
    }
    buf.resize(static_cast<size_t>(eng->vocab_padded) * H, 0.0f);
    if (!upload_f32_as_act(eng.get(), buf, &eng->d_word_emb, d_stage, stage_elems, eng->weights_vram_bytes)) {
        free_stage();
        return SCE_ERR_CUDA;
    }

    if (!sf.read_f32("bert.embeddings.position_embeddings.weight", buf, err) ||
        !upload_f32(eng.get(), buf, &eng->d_pos_emb, eng->weights_vram_bytes) ||
        !sf.read_f32("bert.embeddings.token_type_embeddings.weight", buf, err) ||
        !upload_f32(eng.get(), buf, &eng->d_type_emb, eng->weights_vram_bytes) ||
        !sf.read_f32("bert.embeddings.LayerNorm.weight", buf, err) ||
        !upload_f32(eng.get(), buf, &eng->d_emb_ln_w, eng->weights_vram_bytes) ||
        !sf.read_f32("bert.embeddings.LayerNorm.bias", buf, err) ||
        !upload_f32(eng.get(), buf, &eng->d_emb_ln_b, eng->weights_vram_bytes)) {
        free_stage();
        return SCE_ERR_MODEL_FORMAT;
    }

    eng->layers.resize(kDefaultLayers);
    for (int l = 0; l < kDefaultLayers; ++l) {
        std::string pfx = "bert.encoder.layer." + std::to_string(l);
        LayerWeights& lw = eng->layers[l];

        if (!sf.read_f32(pfx + ".attention.self.query.weight", buf_q, err) ||
            !sf.read_f32(pfx + ".attention.self.key.weight", buf_k, err) ||
            !sf.read_f32(pfx + ".attention.self.value.weight", buf_v, err)) {
            free_stage();
            return SCE_ERR_MODEL_FORMAT;
        }
        buf.resize(static_cast<size_t>(3 * H) * H);
        std::memcpy(buf.data(), buf_q.data(), buf_q.size() * sizeof(float));
        std::memcpy(buf.data() + buf_q.size(), buf_k.data(), buf_k.size() * sizeof(float));
        std::memcpy(buf.data() + buf_q.size() + buf_k.size(), buf_v.data(), buf_v.size() * sizeof(float));
        if (!upload_f32_as_act(eng.get(), buf, &lw.qkv_w, d_stage, stage_elems, eng->weights_vram_bytes)) {
            free_stage();
            return SCE_ERR_CUDA;
        }

        if (!sf.read_f32(pfx + ".attention.self.query.bias", buf_q, err) ||
            !sf.read_f32(pfx + ".attention.self.key.bias", buf_k, err) ||
            !sf.read_f32(pfx + ".attention.self.value.bias", buf_v, err)) {
            free_stage();
            return SCE_ERR_MODEL_FORMAT;
        }
        buf.resize(3 * H);
        std::memcpy(buf.data(), buf_q.data(), buf_q.size() * sizeof(float));
        std::memcpy(buf.data() + buf_q.size(), buf_k.data(), buf_k.size() * sizeof(float));
        std::memcpy(buf.data() + buf_q.size() + buf_k.size(), buf_v.data(), buf_v.size() * sizeof(float));
        if (!upload_f32(eng.get(), buf, &lw.qkv_b_f32, eng->weights_vram_bytes) ||
            !upload_f32_as_act(eng.get(), buf, &lw.qkv_b_act, d_stage, stage_elems, eng->weights_vram_bytes)) {
            free_stage();
            return SCE_ERR_CUDA;
        }

        if (!sf.read_f32(pfx + ".attention.output.dense.weight", buf, err) ||
            !upload_f32_as_act(eng.get(), buf, &lw.att_out_w, d_stage, stage_elems, eng->weights_vram_bytes) ||
            !sf.read_f32(pfx + ".attention.output.dense.bias", buf, err) ||
            !upload_f32(eng.get(), buf, &lw.att_out_b, eng->weights_vram_bytes) ||
            !sf.read_f32(pfx + ".attention.output.LayerNorm.weight", buf, err) ||
            !upload_f32(eng.get(), buf, &lw.att_ln_w, eng->weights_vram_bytes) ||
            !sf.read_f32(pfx + ".attention.output.LayerNorm.bias", buf, err) ||
            !upload_f32(eng.get(), buf, &lw.att_ln_b, eng->weights_vram_bytes) ||
            !sf.read_f32(pfx + ".intermediate.dense.weight", buf, err) ||
            !upload_f32_as_act(eng.get(), buf, &lw.ff1_w, d_stage, stage_elems, eng->weights_vram_bytes) ||
            !sf.read_f32(pfx + ".intermediate.dense.bias", buf, err) ||
            !upload_f32(eng.get(), buf, &lw.ff1_b, eng->weights_vram_bytes) ||
            !sf.read_f32(pfx + ".output.dense.weight", buf, err) ||
            !upload_f32_as_act(eng.get(), buf, &lw.ff2_w, d_stage, stage_elems, eng->weights_vram_bytes) ||
            !sf.read_f32(pfx + ".output.dense.bias", buf, err) ||
            !upload_f32(eng.get(), buf, &lw.ff2_b, eng->weights_vram_bytes) ||
            !sf.read_f32(pfx + ".output.LayerNorm.weight", buf, err) ||
            !upload_f32(eng.get(), buf, &lw.out_ln_w, eng->weights_vram_bytes) ||
            !sf.read_f32(pfx + ".output.LayerNorm.bias", buf, err) ||
            !upload_f32(eng.get(), buf, &lw.out_ln_b, eng->weights_vram_bytes)) {
            free_stage();
            return SCE_ERR_MODEL_FORMAT;
        }
    }

    if (!sf.read_f32("cls.predictions.transform.dense.weight", buf, err) ||
        !upload_f32_as_act(eng.get(), buf, &eng->d_mlm_dense_w, d_stage, stage_elems, eng->weights_vram_bytes) ||
        !sf.read_f32("cls.predictions.transform.dense.bias", buf, err) ||
        !upload_f32(eng.get(), buf, &eng->d_mlm_dense_b, eng->weights_vram_bytes) ||
        !sf.read_f32("cls.predictions.transform.LayerNorm.weight", buf, err) ||
        !upload_f32(eng.get(), buf, &eng->d_mlm_ln_w, eng->weights_vram_bytes) ||
        !sf.read_f32("cls.predictions.transform.LayerNorm.bias", buf, err) ||
        !upload_f32(eng.get(), buf, &eng->d_mlm_ln_b, eng->weights_vram_bytes) ||
        !sf.read_f32("cls.predictions.bias", buf, err) ||
        !upload_f32(eng.get(), buf, &eng->d_mlm_bias, eng->weights_vram_bytes)) {
        free_stage();
        return SCE_ERR_MODEL_FORMAT;
    }

    free_stage();

    std::vector<uint8_t> spec_host(V, 0);
    for (int32_t sid : eng->mcfg.special_token_ids) {
        if (sid >= 0 && sid < V) spec_host[sid] = 1;
    }
    if (!eng->gpu_malloc(&eng->d_special_mask, V, eng->weights_vram_bytes)) return SCE_ERR_OOM;
    cudaMemcpyAsync(eng->d_special_mask, spec_host.data(), V, cudaMemcpyHostToDevice, eng->stream);
    cudaStreamSynchronize(eng->stream);

    int32_t max_B = eng->cfg.max_batch_size;
    int32_t max_T = eng->cfg.max_total_tokens;
    int32_t act_cap = (eng->cfg.vocab_tile_size < 0) ? max_T : std::min(max_T, kBertActCap);
    eng->bert_act_cap = act_cap;

    uint16_t *dx_u16 = nullptr, *dact_u16 = nullptr;
    if (!eng->gpu_malloc(&eng->d_lt_workspace, kCublasWorkspaceBytes, eng->workspace_vram_bytes) ||
        !eng->gpu_malloc(&eng->d_token_ids, max_T, eng->workspace_vram_bytes) ||
        !eng->gpu_malloc(&eng->d_cu_seqlens, max_B + 1, eng->workspace_vram_bytes) ||
        !eng->gpu_malloc(&eng->d_tok_pipe[0], act_cap, eng->workspace_vram_bytes) ||
        !eng->gpu_malloc(&eng->d_tok_pipe[1], act_cap, eng->workspace_vram_bytes) ||
        !eng->gpu_malloc(&eng->d_cu_pipe[0], max_B + 1, eng->workspace_vram_bytes) ||
        !eng->gpu_malloc(&eng->d_cu_pipe[1], max_B + 1, eng->workspace_vram_bytes) ||
        !eng->gpu_malloc(&eng->d_pos_ids, act_cap, eng->workspace_vram_bytes) ||
        !eng->gpu_malloc(&eng->d_pos_ids_b1, eng->cfg.max_seqlen, eng->workspace_vram_bytes) ||
        !eng->gpu_malloc(&dx_u16, static_cast<size_t>(act_cap) * H, eng->workspace_vram_bytes) ||
        !eng->gpu_malloc(&eng->d_x_f32, static_cast<size_t>(act_cap) * H, eng->workspace_vram_bytes) ||
        !eng->gpu_malloc(&eng->d_tmp_f32, static_cast<size_t>(act_cap) * H, eng->workspace_vram_bytes) ||
        !eng->gpu_malloc(&dact_u16, static_cast<size_t>(act_cap) * kDefaultInter, eng->workspace_vram_bytes) ||
        !eng->gpu_malloc(&eng->d_out_ids, static_cast<size_t>(max_B) * 1024, eng->workspace_vram_bytes) ||
        !eng->gpu_malloc(&eng->d_out_vals, static_cast<size_t>(max_B) * 1024, eng->workspace_vram_bytes) ||
        !eng->gpu_malloc(&eng->d_out_counts, max_B, eng->workspace_vram_bytes)) {
        return SCE_ERR_OOM;
    }
    eng->d_x = dx_u16;
    eng->d_act_scratch = dact_u16;

    std::string prec_tag = eng->is_fp16 ? "fp16" : "bf16";
    if (eng->cfg.vocab_tile_size < 0) {
        uint16_t* dmlm_u16 = nullptr;
        if (!eng->gpu_malloc(&dmlm_u16, static_cast<size_t>(kIter1MlmTokenChunk) * eng->vocab_padded, eng->workspace_vram_bytes) ||
            !eng->gpu_malloc(&eng->d_mlm_scores, static_cast<size_t>(max_B) * V, eng->workspace_vram_bytes)) {
            return SCE_ERR_OOM;
        }
        eng->d_mlm_logits = dmlm_u16;
        eng->mlm_score_max_B = max_B;
        eng->backend_name = "cuda-sm89-" + prec_tag + "-iter1-varlen";
    } else {
        int32_t t_chunk = eng->cfg.mlm_token_chunk_size > 0 ? eng->cfg.mlm_token_chunk_size : 8192;
        size_t l2_tile_elems = 16ULL * 1024 * 1024;
        if (eng->cfg.vocab_tile_size > 0) {
            l2_tile_elems = std::max(l2_tile_elems, static_cast<size_t>(t_chunk) * eng->cfg.vocab_tile_size);
        }
        eng->cfg.mlm_token_chunk_size = t_chunk;
        eng->mlm_tile_cap_elems = l2_tile_elems;
        eng->mlm_score_max_B = std::min(max_B, 64);
        uint16_t* dmlm_u16 = nullptr;
        if (!eng->gpu_malloc(&dmlm_u16, l2_tile_elems, eng->workspace_vram_bytes) ||
            !eng->gpu_malloc(&eng->d_mlm_scores, static_cast<size_t>(eng->mlm_score_max_B) * V, eng->workspace_vram_bytes)) {
            return SCE_ERR_OOM;
        }
        eng->d_mlm_logits = dmlm_u16;
        eng->backend_name = eng->cfg.enable_cuda_graph
            ? ("cuda-sm89-" + prec_tag + "-iter3-graph-splitk")
            : ("cuda-sm89-" + prec_tag + "-iter2-l2-vocab-tiled");
    }

    {
        std::vector<int32_t> pos_h(eng->cfg.max_seqlen);
        for (int32_t i = 0; i < eng->cfg.max_seqlen; ++i) pos_h[i] = i;
        cudaMemcpyAsync(eng->d_pos_ids_b1, pos_h.data(), pos_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream);
        cudaStreamSynchronize(eng->stream);
    }

    cudaMallocHost(reinterpret_cast<void**>(&eng->h_pinned_tokens_b1), static_cast<size_t>(eng->cfg.max_seqlen) * sizeof(int32_t));
    cudaMallocHost(reinterpret_cast<void**>(&eng->h_pinned_cu_b1), 2 * sizeof(int32_t));
    cudaMallocHost(reinterpret_cast<void**>(&eng->h_pipe_tok[0]), static_cast<size_t>(act_cap) * sizeof(int32_t));
    cudaMallocHost(reinterpret_cast<void**>(&eng->h_pipe_tok[1]), static_cast<size_t>(act_cap) * sizeof(int32_t));
    cudaMallocHost(reinterpret_cast<void**>(&eng->h_pipe_cu[0]), static_cast<size_t>(max_B + 1) * sizeof(int32_t));
    cudaMallocHost(reinterpret_cast<void**>(&eng->h_pipe_cu[1]), static_cast<size_t>(max_B + 1) * sizeof(int32_t));
    cudaMallocHost(reinterpret_cast<void**>(&eng->h_pinned_ids), static_cast<size_t>(max_B) * 1024 * sizeof(uint32_t));
    cudaMallocHost(reinterpret_cast<void**>(&eng->h_pinned_vals), static_cast<size_t>(max_B) * 1024 * sizeof(float));
    cudaMallocHost(reinterpret_cast<void**>(&eng->h_pinned_counts), static_cast<size_t>(max_B) * sizeof(int32_t));
    eng->host_pinned_allocs.push_back(eng->h_pinned_tokens_b1);
    eng->host_pinned_allocs.push_back(eng->h_pinned_cu_b1);
    eng->host_pinned_allocs.push_back(eng->h_pipe_tok[0]);
    eng->host_pinned_allocs.push_back(eng->h_pipe_tok[1]);
    eng->host_pinned_allocs.push_back(eng->h_pipe_cu[0]);
    eng->host_pinned_allocs.push_back(eng->h_pipe_cu[1]);
    eng->host_pinned_allocs.push_back(eng->h_pinned_ids);
    eng->host_pinned_allocs.push_back(eng->h_pinned_vals);
    eng->host_pinned_allocs.push_back(eng->h_pinned_counts);

    cublasOperation_t opT = CUBLAS_OP_T;
    cublasOperation_t opN = CUBLAS_OP_N;
    cublasLtEpilogue_t epi_def = CUBLASLT_EPILOGUE_DEFAULT;
    cublasLtEpilogue_t epi_bias = CUBLASLT_EPILOGUE_BIAS;

    cublasLtMatmulDescCreate(&eng->desc_default, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasLtMatmulDescSetAttribute(eng->desc_default, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(eng->desc_default, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatmulDescSetAttribute(eng->desc_default, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi_def, sizeof(epi_def));

    cublasLtMatmulDescCreate(&eng->desc_bias, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasLtMatmulDescSetAttribute(eng->desc_bias, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(eng->desc_bias, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatmulDescSetAttribute(eng->desc_bias, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi_bias, sizeof(epi_bias));

    *out_engine = eng.release();
    return SCE_OK;
}

int sce_engine_encode_packed_topk(
    sce_engine_t* eng,
    const int32_t* token_ids,
    const int32_t* cu_seqlens,
    int32_t batch_size,
    int32_t max_seqlen,
    int32_t top_k,
    uint32_t* out_term_ids,
    float* out_weights,
    int32_t* out_counts) {
    if (!eng || !token_ids || !cu_seqlens || !out_term_ids || !out_weights || !out_counts) {
        return SCE_ERR_INVALID_ARG;
    }
    if (batch_size <= 0 || batch_size > eng->cfg.max_batch_size) return SCE_ERR_CAPACITY;
    if (top_k <= 0 || top_k > 1024) return SCE_ERR_INVALID_ARG;
    if (max_seqlen <= 0 || max_seqlen > eng->mcfg.max_position_embeddings) return SCE_ERR_INVALID_ARG;

    int32_t total_tokens = cu_seqlens[batch_size];
    if (cu_seqlens[0] != 0 || total_tokens <= 0 || total_tokens > eng->cfg.max_total_tokens) {
        return SCE_ERR_CAPACITY;
    }
    cudaStream_t st = eng->stream;

    // B=1 CUDA Graph fast path
    if (eng->cfg.enable_cuda_graph && batch_size == 1 && eng->cfg.vocab_tile_size >= 0 &&
        total_tokens <= eng->cfg.max_seqlen) {
        int32_t M_bucket = std::min(eng->cfg.max_seqlen, align_up(std::max(1, total_tokens), 64));
        uint64_t gkey = (static_cast<uint64_t>(M_bucket) << 16) | static_cast<uint64_t>(top_k);

        std::memcpy(eng->h_pinned_tokens_b1, token_ids, static_cast<size_t>(total_tokens) * sizeof(int32_t));
        if (M_bucket > total_tokens) {
            std::memset(eng->h_pinned_tokens_b1 + total_tokens, 0, static_cast<size_t>(M_bucket - total_tokens) * sizeof(int32_t));
        }
        eng->h_pinned_cu_b1[0] = 0;
        eng->h_pinned_cu_b1[1] = total_tokens;
        int32_t fake_cu[2] = {0, M_bucket};

        auto enqueue_b1_body = [&]() -> int {
            cudaMemcpyAsync(
                eng->d_token_ids, eng->h_pinned_tokens_b1, static_cast<size_t>(M_bucket) * sizeof(int32_t),
                cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(eng->d_cu_seqlens, eng->h_pinned_cu_b1, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, st);
            int rc = run_chunk_forward(
                eng, eng->d_token_ids, eng->d_cu_seqlens, 0, 1, M_bucket, M_bucket, 0, top_k,
                true, fake_cu, 0, nullptr, nullptr);
            if (rc != SCE_OK) return rc;
            cudaMemcpyAsync(eng->h_pinned_ids, eng->d_out_ids, static_cast<size_t>(top_k) * sizeof(uint32_t), cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(eng->h_pinned_vals, eng->d_out_vals, static_cast<size_t>(top_k) * sizeof(float), cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(eng->h_pinned_counts, eng->d_out_counts, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
            return SCE_OK;
        };

        auto git = eng->b1_graphs.find(gkey);
        if (git == eng->b1_graphs.end()) {
            int rc = enqueue_b1_body();
            if (rc != SCE_OK) return rc;
            cudaStreamSynchronize(st);

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t gexec = nullptr;
            if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                eng->last_error = "cudaStreamBeginCapture failed";
                return SCE_ERR_CUDA;
            }
            rc = enqueue_b1_body();
            if (cudaStreamEndCapture(st, &graph) != cudaSuccess || rc != SCE_OK) {
                if (graph) cudaGraphDestroy(graph);
                eng->last_error = "cudaStreamEndCapture failed";
                return SCE_ERR_CUDA;
            }
            if (cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0) != cudaSuccess) {
                cudaGraphDestroy(graph);
                eng->last_error = "cudaGraphInstantiate failed";
                return SCE_ERR_CUDA;
            }
            cudaGraphDestroy(graph);
            git = eng->b1_graphs.emplace(gkey, gexec).first;
        }

        cudaEventRecord(eng->ev_start, st);
        cudaError_t lerr = cudaGraphLaunch(git->second, st);
        cudaEventRecord(eng->ev_d2h, st);
        if (lerr != cudaSuccess) {
            eng->last_error = std::string("cudaGraphLaunch failed: ") + cudaGetErrorString(lerr);
            return SCE_ERR_CUDA;
        }
        cudaError_t sync_err = cudaStreamSynchronize(st);
        if (sync_err != cudaSuccess) {
            eng->last_error = std::string("CUDA stream sync error: ") + cudaGetErrorString(sync_err);
            return SCE_ERR_CUDA;
        }

        std::memcpy(out_term_ids, eng->h_pinned_ids, static_cast<size_t>(top_k) * sizeof(uint32_t));
        std::memcpy(out_weights, eng->h_pinned_vals, static_cast<size_t>(top_k) * sizeof(float));
        *out_counts = *eng->h_pinned_counts;

        float tot_ms = 0.0f;
        cudaEventElapsedTime(&tot_ms, eng->ev_start, eng->ev_d2h);
        eng->last_stats = {};
        eng->last_stats.total_gpu_ms = tot_ms;
        eng->last_stats.last_batch_size = 1;
        eng->last_stats.last_total_tokens = total_tokens;
        eng->last_stats.last_max_seqlen = max_seqlen;
        eng->last_stats.weights_vram_bytes = eng->weights_vram_bytes;
        eng->last_stats.workspace_vram_bytes = eng->workspace_vram_bytes;
        eng->last_stats.total_vram_bytes = eng->weights_vram_bytes + eng->workspace_vram_bytes;
        return SCE_OK;
    }

    cudaEventRecord(eng->ev_start, st);
    cudaMemcpyAsync(eng->d_token_ids, token_ids, static_cast<size_t>(total_tokens) * sizeof(int32_t), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(eng->d_cu_seqlens, cu_seqlens, static_cast<size_t>(batch_size + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, st);
    cudaEventRecord(eng->ev_h2d, st);

    struct ChunkEvents { cudaEvent_t s, e, b, m; };
    std::vector<ChunkEvents> cevs;

    int32_t bert_doc_idx = 0;
    while (bert_doc_idx < batch_size) {
        int32_t b_start = bert_doc_idx;
        int32_t b_tok_start = cu_seqlens[b_start];
        int32_t b_end = b_start + 1;
        while (b_end < batch_size && (cu_seqlens[b_end + 1] - b_tok_start) <= eng->bert_act_cap) {
            ++b_end;
        }
        int32_t chunk_B = b_end - b_start;
        int32_t chunk_T = cu_seqlens[b_end] - b_tok_start;
        int32_t chunk_max_len = 0;
        for (int32_t i = b_start; i < b_end; ++i) {
            chunk_max_len = std::max(chunk_max_len, cu_seqlens[i + 1] - cu_seqlens[i]);
        }

        ChunkEvents ce{};
        cudaEventCreate(&ce.s); cudaEventCreate(&ce.e); cudaEventCreate(&ce.b); cudaEventCreate(&ce.m);
        cudaEventRecord(ce.s, st);

        int rc = run_chunk_forward(
            eng, eng->d_token_ids + b_tok_start, eng->d_cu_seqlens + b_start, b_tok_start,
            chunk_B, chunk_T, chunk_max_len, b_start, top_k, false, cu_seqlens, b_start, ce.e, ce.b);
        if (rc != SCE_OK) {
            for (auto& x : cevs) { cudaEventDestroy(x.s); cudaEventDestroy(x.e); cudaEventDestroy(x.b); cudaEventDestroy(x.m); }
            cudaEventDestroy(ce.s); cudaEventDestroy(ce.e); cudaEventDestroy(ce.b); cudaEventDestroy(ce.m);
            return rc;
        }

        cudaEventRecord(ce.m, st);
        cevs.push_back(ce);
        bert_doc_idx = b_end;
    }
    cudaEventRecord(eng->ev_mlm, st);

    size_t out_elems = static_cast<size_t>(batch_size) * top_k;
    cudaMemcpyAsync(out_term_ids, eng->d_out_ids, out_elems * sizeof(uint32_t), cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(out_weights, eng->d_out_vals, out_elems * sizeof(float), cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(out_counts, eng->d_out_counts, static_cast<size_t>(batch_size) * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    cudaEventRecord(eng->ev_d2h, st);

    cudaError_t sync_err = cudaStreamSynchronize(st);
    if (sync_err != cudaSuccess) {
        for (auto& ce : cevs) { cudaEventDestroy(ce.s); cudaEventDestroy(ce.e); cudaEventDestroy(ce.b); cudaEventDestroy(ce.m); }
        eng->last_error = std::string("CUDA stream sync error: ") + cudaGetErrorString(sync_err);
        return SCE_ERR_CUDA;
    }

    float h2d_ms = 0, emb_ms = 0, bert_ms = 0, mlm_ms = 0, d2h_ms = 0, tot_ms = 0;
    cudaEventElapsedTime(&h2d_ms, eng->ev_start, eng->ev_h2d);
    for (auto& ce : cevs) {
        float t_e = 0, t_b = 0, t_m = 0;
        cudaEventElapsedTime(&t_e, ce.s, ce.e);
        cudaEventElapsedTime(&t_b, ce.e, ce.b);
        cudaEventElapsedTime(&t_m, ce.b, ce.m);
        emb_ms += t_e;
        bert_ms += t_b;
        mlm_ms += t_m;
        cudaEventDestroy(ce.s); cudaEventDestroy(ce.e); cudaEventDestroy(ce.b); cudaEventDestroy(ce.m);
    }
    cudaEventElapsedTime(&d2h_ms, eng->ev_mlm, eng->ev_d2h);
    cudaEventElapsedTime(&tot_ms, eng->ev_start, eng->ev_d2h);

    eng->last_stats.h2d_ms = h2d_ms;
    eng->last_stats.embedding_ms = emb_ms;
    eng->last_stats.bert_12l_ms = bert_ms;
    eng->last_stats.mlm_pool_topk_ms = mlm_ms;
    eng->last_stats.d2h_ms = d2h_ms;
    eng->last_stats.total_gpu_ms = tot_ms;
    eng->last_stats.last_batch_size = batch_size;
    eng->last_stats.last_total_tokens = total_tokens;
    eng->last_stats.last_max_seqlen = max_seqlen;
    eng->last_stats.weights_vram_bytes = eng->weights_vram_bytes;
    eng->last_stats.workspace_vram_bytes = eng->workspace_vram_bytes;
    eng->last_stats.total_vram_bytes = eng->weights_vram_bytes + eng->workspace_vram_bytes;
    return SCE_OK;
}

int sce_engine_encode_packed_topk_pipelined(
    sce_engine_t* eng,
    const int32_t* token_ids,
    const int32_t* cu_seqlens,
    int32_t batch_size,
    int32_t max_seqlen,
    int32_t top_k,
    int32_t micro_batch_tokens,
    uint32_t* out_term_ids,
    float* out_weights,
    int32_t* out_counts) {
    if (!eng || !token_ids || !cu_seqlens || !out_term_ids || !out_weights || !out_counts) {
        return SCE_ERR_INVALID_ARG;
    }
    if (batch_size <= 1) {
        return sce_engine_encode_packed_topk(
            eng, token_ids, cu_seqlens, batch_size, max_seqlen, top_k, out_term_ids, out_weights, out_counts);
    }
    if (batch_size > eng->cfg.max_batch_size) return SCE_ERR_CAPACITY;
    if (top_k <= 0 || top_k > 1024) return SCE_ERR_INVALID_ARG;
    if (max_seqlen <= 0 || max_seqlen > eng->mcfg.max_position_embeddings) return SCE_ERR_INVALID_ARG;

    int32_t total_tokens = cu_seqlens[batch_size];
    if (cu_seqlens[0] != 0 || total_tokens <= 0 || total_tokens > eng->cfg.max_total_tokens) {
        return SCE_ERR_CAPACITY;
    }

    int32_t cap = (micro_batch_tokens > 0) ? std::min(micro_batch_tokens, eng->bert_act_cap) : eng->bert_act_cap;
    cap = std::max(cap, max_seqlen);

    // 1. Length-sort documents descending to tighten FlashAttention max_seqlen per micro-batch & eliminate SM tail imbalance
    std::vector<int32_t> perm(batch_size);
    std::iota(perm.begin(), perm.end(), 0);
    std::sort(perm.begin(), perm.end(), [&](int32_t a, int32_t b) {
        return (cu_seqlens[a + 1] - cu_seqlens[a]) > (cu_seqlens[b + 1] - cu_seqlens[b]);
    });

    struct MicroBatch {
        int32_t perm_start;
        int32_t perm_end;
        int32_t n_docs;
        int32_t n_tokens;
        int32_t max_len;
    };
    std::vector<MicroBatch> batches;
    int32_t idx = 0;
    while (idx < batch_size) {
        int32_t s = idx;
        int32_t tok_sum = 0;
        int32_t ml = 0;
        while (idx < batch_size) {
            int32_t len = cu_seqlens[perm[idx] + 1] - cu_seqlens[perm[idx]];
            if (idx > s && tok_sum + len > cap) break;
            tok_sum += len;
            ml = std::max(ml, len);
            ++idx;
        }
        batches.push_back({s, idx, idx - s, tok_sum, ml});
    }

    cudaStream_t st = eng->stream;
    cudaStream_t cst = eng->copy_stream;
    cudaEventRecord(eng->ev_start, st);

    auto pack_and_upload = [&](size_t mb_idx, int buf_id) {
        const MicroBatch& mb = batches[mb_idx];
        int32_t* h_tok = eng->h_pipe_tok[buf_id];
        int32_t* h_cu = eng->h_pipe_cu[buf_id];
        h_cu[0] = 0;
        int32_t off = 0;
        for (int32_t j = 0; j < mb.n_docs; ++j) {
            int32_t orig_b = perm[mb.perm_start + j];
            int32_t s0 = cu_seqlens[orig_b];
            int32_t len = cu_seqlens[orig_b + 1] - s0;
            std::memcpy(h_tok + off, token_ids + s0, static_cast<size_t>(len) * sizeof(int32_t));
            off += len;
            h_cu[j + 1] = off;
        }
        cudaMemcpyAsync(eng->d_tok_pipe[buf_id], h_tok, static_cast<size_t>(off) * sizeof(int32_t), cudaMemcpyHostToDevice, cst);
        cudaMemcpyAsync(eng->d_cu_pipe[buf_id], h_cu, static_cast<size_t>(mb.n_docs + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, cst);
        cudaEventRecord(eng->ev_h2d_done[buf_id], cst);
    };

    // Prime micro-batch 0 H2D
    pack_and_upload(0, 0);
    cudaEventRecord(eng->ev_h2d, cst);

    for (size_t mb_idx = 0; mb_idx < batches.size(); ++mb_idx) {
        int cur = static_cast<int>(mb_idx & 1);
        const MicroBatch& mb = batches[mb_idx];

        // Compute stream waits only for H2D of cur, then immediately launches chunk cur
        cudaStreamWaitEvent(st, eng->ev_h2d_done[cur], 0);
        int rc = run_chunk_forward(
            eng, eng->d_tok_pipe[cur], eng->d_cu_pipe[cur], 0,
            mb.n_docs, mb.n_tokens, mb.max_len, mb.perm_start, top_k,
            false, eng->h_pipe_cu[cur], 0, nullptr, nullptr);
        if (rc != SCE_OK) return rc;
        cudaEventRecord(eng->ev_comp_done[cur], st);

        // Prepare next micro-batch (cur ^ 1) while GPU executes cur
        if (mb_idx + 1 < batches.size()) {
            int nxt = cur ^ 1;
            if (mb_idx >= 1) {
                cudaStreamWaitEvent(cst, eng->ev_comp_done[nxt], 0);
                cudaStreamSynchronize(cst);
            }
            pack_and_upload(mb_idx + 1, nxt);
        }

        // Async D2H of cur results on copy_stream overlapped with next micro-batch compute
        size_t d_off = static_cast<size_t>(mb.perm_start) * top_k;
        size_t n_elems = static_cast<size_t>(mb.n_docs) * top_k;
        cudaStreamWaitEvent(cst, eng->ev_comp_done[cur], 0);
        cudaMemcpyAsync(eng->h_pinned_ids + d_off, eng->d_out_ids + d_off, n_elems * sizeof(uint32_t), cudaMemcpyDeviceToHost, cst);
        cudaMemcpyAsync(eng->h_pinned_vals + d_off, eng->d_out_vals + d_off, n_elems * sizeof(float), cudaMemcpyDeviceToHost, cst);
        cudaMemcpyAsync(eng->h_pinned_counts + mb.perm_start, eng->d_out_counts + mb.perm_start, static_cast<size_t>(mb.n_docs) * sizeof(int32_t), cudaMemcpyDeviceToHost, cst);
    }

    cudaEventRecord(eng->ev_mlm, st);
    cudaStreamSynchronize(st);
    cudaStreamSynchronize(cst);
    cudaEventRecord(eng->ev_d2h, cst);
    cudaStreamSynchronize(cst);

    // Scatter from length-sorted perm order back to caller's original document order
    for (int32_t i = 0; i < batch_size; ++i) {
        int32_t orig_b = perm[i];
        out_counts[orig_b] = eng->h_pinned_counts[i];
        std::memcpy(
            out_term_ids + static_cast<size_t>(orig_b) * top_k,
            eng->h_pinned_ids + static_cast<size_t>(i) * top_k,
            static_cast<size_t>(top_k) * sizeof(uint32_t));
        std::memcpy(
            out_weights + static_cast<size_t>(orig_b) * top_k,
            eng->h_pinned_vals + static_cast<size_t>(i) * top_k,
            static_cast<size_t>(top_k) * sizeof(float));
    }

    float tot_ms = 0.0f;
    cudaEventElapsedTime(&tot_ms, eng->ev_start, eng->ev_d2h);
    eng->last_stats = {};
    eng->last_stats.total_gpu_ms = tot_ms;
    eng->last_stats.last_batch_size = batch_size;
    eng->last_stats.last_total_tokens = total_tokens;
    eng->last_stats.last_max_seqlen = max_seqlen;
    eng->last_stats.weights_vram_bytes = eng->weights_vram_bytes;
    eng->last_stats.workspace_vram_bytes = eng->workspace_vram_bytes;
    eng->last_stats.total_vram_bytes = eng->weights_vram_bytes + eng->workspace_vram_bytes;
    return SCE_OK;
}

int sce_engine_encode_packed_dense(
    sce_engine_t* engine,
    const int32_t* token_ids,
    const int32_t* cu_seqlens,
    int32_t batch_size,
    int32_t max_seqlen,
    float* out_dense_weights) {
    (void)engine; (void)token_ids; (void)cu_seqlens; (void)batch_size; (void)max_seqlen; (void)out_dense_weights;
    return SCE_ERR_UNSUPPORTED;
}

int32_t sce_engine_vocab_size(const sce_engine_t* engine) {
    return engine ? engine->mcfg.vocab_size : 0;
}

int32_t sce_engine_max_seqlen(const sce_engine_t* engine) {
    return engine ? engine->mcfg.max_position_embeddings : 0;
}

const char* sce_engine_backend_name(const sce_engine_t* engine) {
    return engine ? engine->backend_name.c_str() : "";
}

int sce_engine_get_last_stats(const sce_engine_t* engine, sce_perf_stats_t* out_stats) {
    if (!engine || !out_stats) return SCE_ERR_INVALID_ARG;
    *out_stats = engine->last_stats;
    return SCE_OK;
}

const char* sce_engine_last_error(const sce_engine_t* engine) {
    return engine ? engine->last_error.c_str() : "";
}

void sce_engine_destroy(sce_engine_t* engine) {
    delete engine;
}

}  // extern "C"
