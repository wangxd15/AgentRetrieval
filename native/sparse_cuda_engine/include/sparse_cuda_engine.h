#ifndef SPARSE_CUDA_ENGINE_H
#define SPARSE_CUDA_ENGINE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Status codes returned by all Sparse CUDA Engine C ABI entrypoints.
 */
typedef enum sce_status {
    SCE_OK = 0,
    SCE_ERR_INVALID_ARG = -1,
    SCE_ERR_IO = -2,
    SCE_ERR_MODEL_FORMAT = -3,
    SCE_ERR_CUDA = -4,
    SCE_ERR_CUBLAS = -5,
    SCE_ERR_OOM = -6,
    SCE_ERR_CAPACITY = -7,
    SCE_ERR_UNSUPPORTED = -8,
} sce_status_t;

/**
 * Compute precision modes for linear GEMMs.
 * Accumulation inside Tensor Cores and LayerNorm/Softmax/Pooling is always FP32.
 */
typedef enum sce_precision_mode {
    SCE_PREC_BF16 = 0,       /* Default: BF16 weights/activations, FP32 accumulate */
    SCE_PREC_FP16 = 1,       /* FP16 weights/activations, FP32 accumulate */
    SCE_PREC_FP8_E4M3 = 2,   /* Optional sm_89 FP8 E4M3 probe for large linear GEMMs */
} sce_precision_mode_t;

/**
 * Engine construction configuration.
 * This backend-neutral configuration can be implemented by CUDA (sm_89)
 * as well as future backends (e.g., Apple Silicon MLX).
 */
typedef struct sce_config {
    const char* model_dir;            /* Path to HF model directory containing model.safetensors & config.json */
    const int32_t* special_token_ids; /* Optional array of special token IDs to zero out; NULL -> load defaults [0,100,101,102,103] */
    int32_t num_special_tokens;       /* Length of special_token_ids (0 if NULL) */
    int32_t device_id;                /* GPU device ordinal (default 0) */
    int32_t max_batch_size;           /* Pre-allocated max documents per call (e.g. 512) */
    int32_t max_total_tokens;         /* Pre-allocated max packed real tokens per call (e.g. 163840) */
    int32_t max_seqlen;               /* Max sequence length supported (default 512) */
    int32_t precision_mode;           /* sce_precision_mode_t */
    int32_t vocab_tile_size;          /* MLM vocab tile width (0 = auto, e.g. 2048) */
    int32_t mlm_token_chunk_size;     /* Max tokens per L2-resident MLM tile group (0 = auto, e.g. 4096) */
    int32_t enable_cuda_graph;        /* 1 = capture/replay CUDA graphs for B=1 / fixed bucket paths */
    int32_t num_streams;              /* 1 = single stream; 2 = double-buffered async H2D/compute/D2H */
} sce_config_t;

/**
 * Stage timing & memory telemetry from the most recent encode_packed_topk call.
 * All times are in milliseconds (measured via CUDA events / synchronized host clock).
 */
typedef struct sce_perf_stats {
    double h2d_ms;
    double embedding_ms;
    double bert_12l_ms;
    double mlm_pool_topk_ms;
    double d2h_ms;
    double total_gpu_ms;
    int32_t last_batch_size;
    int32_t last_total_tokens;
    int32_t last_max_seqlen;
    uint64_t weights_vram_bytes;
    uint64_t workspace_vram_bytes;
    uint64_t total_vram_bytes;
} sce_perf_stats_t;

typedef struct sce_engine sce_engine_t;

/**
 * Populate an sce_config_t with sane defaults.
 */
void sce_config_init(sce_config_t* cfg);

/**
 * Create and initialize an inference engine instance, loading weights once to device.
 */
int sce_engine_create(const sce_config_t* cfg, sce_engine_t** out_engine);

/**
 * Encode a packed varlen batch of tokenized documents into top-K sparse term vectors.
 *
 * Inputs:
 *   token_ids    [total_tokens]   concatenated real token IDs across B documents (no PAD tokens)
 *   cu_seqlens   [batch_size + 1] cumulative token offsets: cu_seqlens[0] == 0, cu_seqlens[B] == total_tokens
 *   batch_size   B >= 1
 *   max_seqlen   max(cu_seqlens[b+1] - cu_seqlens[b]) <= cfg->max_seqlen
 *   top_k        maximum sparse terms returned per document (e.g. 256)
 *
 * Outputs (row-major [batch_size, top_k] for term_ids/weights, [batch_size] for counts):
 *   out_term_ids [batch_size * top_k] vocabulary IDs, sorted descending by weight
 *   out_weights  [batch_size * top_k] positive sparse weights (> 0.0f for j < out_counts[b])
 *   out_counts   [batch_size]         number of valid positive terms <= top_k for each doc
 */
int sce_engine_encode_packed_topk(
    sce_engine_t* engine,
    const int32_t* token_ids,
    const int32_t* cu_seqlens,
    int32_t batch_size,
    int32_t max_seqlen,
    int32_t top_k,
    uint32_t* out_term_ids,
    float* out_weights,
    int32_t* out_counts
);

/**
 * Asynchronous / double-buffered batch execution using pinned host staging.
 * Splits a large batch into length-sorted micro-batches across 2 CUDA streams to overlap
 * H2D/D2H transfers and micro-batch compute. Outputs correspond to original document order.
 */
int sce_engine_encode_packed_topk_pipelined(
    sce_engine_t* engine,
    const int32_t* token_ids,
    const int32_t* cu_seqlens,
    int32_t batch_size,
    int32_t max_seqlen,
    int32_t top_k,
    int32_t micro_batch_tokens,
    uint32_t* out_term_ids,
    float* out_weights,
    int32_t* out_counts
);

/**
 * Optional: materialize full [batch_size, vocab_size] dense sparse-weights (for diagnostics/equivalence).
 * Returns SCE_ERR_UNSUPPORTED if batch_size * vocab_size exceeds workspace limit.
 */
int sce_engine_encode_packed_dense(
    sce_engine_t* engine,
    const int32_t* token_ids,
    const int32_t* cu_seqlens,
    int32_t batch_size,
    int32_t max_seqlen,
    float* out_dense_weights
);

/**
 * Inspect engine metadata and telemetry.
 */
int32_t sce_engine_vocab_size(const sce_engine_t* engine);
int32_t sce_engine_max_seqlen(const sce_engine_t* engine);
const char* sce_engine_backend_name(const sce_engine_t* engine);
int sce_engine_get_last_stats(const sce_engine_t* engine, sce_perf_stats_t* out_stats);
const char* sce_engine_last_error(const sce_engine_t* engine);
const char* sce_status_string(int status);

/**
 * Destroy engine and release all device/host allocations.
 */
void sce_engine_destroy(sce_engine_t* engine);

#ifdef __cplusplus
}
#endif

#endif /* SPARSE_CUDA_ENGINE_H */
