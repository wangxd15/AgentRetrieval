#ifndef SCE_CUDA_KERNELS_CUH
#define SCE_CUDA_KERNELS_CUH

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace sce {

void launch_convert_f32_to_bf16(const float* src, __nv_bfloat16* dst, int64_t n, cudaStream_t stream);
void launch_convert_f32_to_fp16(const float* src, __half* dst, int64_t n, cudaStream_t stream);

void launch_build_varlen_metadata(
    const int32_t* cu_seqlens,
    int32_t tok_base,
    int32_t batch_size,
    int32_t* pos_ids,
    int32_t* doc_ids,
    cudaStream_t stream
);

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
    cudaStream_t stream
);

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
    cudaStream_t stream
);

// Keep legacy alias for unit test compatibility
inline void launch_varlen_flash_attn_bf16(
    const __nv_bfloat16* qkv,
    const int32_t* cu_seqlens,
    int32_t tok_base,
    int32_t batch_size,
    int32_t max_seqlen,
    int32_t num_heads,
    int32_t head_dim,
    __nv_bfloat16* attn_out,
    cudaStream_t stream) {
    launch_varlen_flash_attn_t<__nv_bfloat16>(
        qkv, cu_seqlens, tok_base, batch_size, max_seqlen, num_heads, head_dim, attn_out, stream);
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
    cudaStream_t stream
);

template <typename T>
void launch_bias_gelu_inplace_t(
    T* data,
    const float* bias,
    int32_t total_tokens,
    int32_t dim,
    cudaStream_t stream
);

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
    cudaStream_t stream
);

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
    cudaStream_t stream
);

inline void launch_segment_max_bias_relu_log1p(
    const __nv_bfloat16* logits,
    int32_t logits_ld,
    const float* mlm_bias,
    const uint8_t* special_mask,
    const int32_t* cu_seqlens,
    int32_t tok_base,
    int32_t batch_sub,
    int32_t vocab_size,
    float* out_scores,
    cudaStream_t stream) {
    launch_segment_max_bias_relu_log1p_t<__nv_bfloat16>(
        logits, logits_ld, mlm_bias, special_mask, cu_seqlens, tok_base, batch_sub, vocab_size, out_scores, stream);
}

void launch_row_topk(
    const float* scores,
    int32_t batch_sub,
    int32_t vocab_size,
    int32_t top_k,
    uint32_t* out_ids,
    float* out_vals,
    int32_t* out_counts,
    cudaStream_t stream
);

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
    cudaStream_t stream
);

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
    cudaStream_t stream
);

}  // namespace sce

#endif  // SCE_CUDA_KERNELS_CUH
