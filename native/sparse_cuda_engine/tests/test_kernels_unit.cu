#include "cuda_kernels.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

extern "C" {

int test_flash_attn_bf16(
    const uint16_t* h_qkv,
    const int32_t* h_cu_seqlens,
    int32_t batch_size,
    int32_t max_seqlen,
    int32_t total_tokens,
    uint16_t* h_out) {
    __nv_bfloat16 *d_qkv = nullptr, *d_out = nullptr;
    int32_t* d_cu = nullptr;
    cudaMalloc(&d_qkv, static_cast<size_t>(total_tokens) * 2304 * 2);
    cudaMalloc(&d_out, static_cast<size_t>(total_tokens) * 768 * 2);
    cudaMalloc(&d_cu, static_cast<size_t>(batch_size + 1) * sizeof(int32_t));

    cudaMemcpy(d_qkv, h_qkv, static_cast<size_t>(total_tokens) * 2304 * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_cu, h_cu_seqlens, static_cast<size_t>(batch_size + 1) * sizeof(int32_t), cudaMemcpyHostToDevice);

    sce::launch_varlen_flash_attn_bf16(d_qkv, d_cu, 0, batch_size, max_seqlen, 12, 64, d_out, 0);
    cudaError_t err = cudaDeviceSynchronize();
    cudaMemcpy(h_out, d_out, static_cast<size_t>(total_tokens) * 768 * 2, cudaMemcpyDeviceToHost);

    cudaFree(d_qkv);
    cudaFree(d_out);
    cudaFree(d_cu);
    return static_cast<int>(err);
}

int test_row_topk_and_tile_merge(
    const uint16_t* h_logits,
    const float* h_bias,
    const uint8_t* h_special,
    const int32_t* h_cu_seqlens,
    int32_t batch_size,
    int32_t total_tokens,
    int32_t vocab_size,
    int32_t top_k,
    uint32_t* h_ids_iter1,
    float* h_vals_iter1,
    int32_t* h_cnt_iter1,
    uint32_t* h_ids_iter2,
    float* h_vals_iter2,
    int32_t* h_cnt_iter2) {
    __nv_bfloat16* d_logits = nullptr;
    float *d_bias = nullptr, *d_scores = nullptr, *d_v1 = nullptr, *d_v2 = nullptr;
    uint8_t* d_spec = nullptr;
    int32_t *d_cu = nullptr, *d_c1 = nullptr, *d_c2 = nullptr;
    uint32_t *d_i1 = nullptr, *d_i2 = nullptr;

    cudaMalloc(&d_logits, static_cast<size_t>(total_tokens) * vocab_size * 2);
    cudaMalloc(&d_bias, static_cast<size_t>(vocab_size) * 4);
    cudaMalloc(&d_spec, static_cast<size_t>(vocab_size));
    cudaMalloc(&d_cu, static_cast<size_t>(batch_size + 1) * 4);
    cudaMalloc(&d_scores, static_cast<size_t>(batch_size) * vocab_size * 4);
    cudaMalloc(&d_i1, static_cast<size_t>(batch_size) * top_k * 4);
    cudaMalloc(&d_v1, static_cast<size_t>(batch_size) * top_k * 4);
    cudaMalloc(&d_c1, static_cast<size_t>(batch_size) * 4);
    cudaMalloc(&d_i2, static_cast<size_t>(batch_size) * top_k * 4);
    cudaMalloc(&d_v2, static_cast<size_t>(batch_size) * top_k * 4);
    cudaMalloc(&d_c2, static_cast<size_t>(batch_size) * 4);

    cudaMemcpy(d_logits, h_logits, static_cast<size_t>(total_tokens) * vocab_size * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bias, h_bias, static_cast<size_t>(vocab_size) * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_spec, h_special, static_cast<size_t>(vocab_size), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cu, h_cu_seqlens, static_cast<size_t>(batch_size + 1) * 4, cudaMemcpyHostToDevice);

    // Path 1: full segment_max + row_topk
    sce::launch_segment_max_bias_relu_log1p(d_logits, vocab_size, d_bias, d_spec, d_cu, 0, batch_size, vocab_size, d_scores, 0);
    sce::launch_row_topk(d_scores, batch_size, vocab_size, top_k, d_i1, d_v1, d_c1, 0);

    // Path 2: vocab-tiled merge (v_tile=2048)
    __nv_bfloat16* d_tile = nullptr;
    cudaMalloc(&d_tile, static_cast<size_t>(total_tokens) * 2048 * 2);
    int v_tile = 2048;
    for (int v0 = 0; v0 < vocab_size; v0 += v_tile) {
        int v_act = (v0 + v_tile <= vocab_size) ? v_tile : (vocab_size - v0);
        cudaMemcpy2D(d_tile, v_act * 2, d_logits + v0, vocab_size * 2, v_act * 2, total_tokens, cudaMemcpyDeviceToDevice);
        int is_first = (v0 == 0) ? 1 : 0;
        int is_last = (v0 + v_act >= vocab_size) ? 1 : 0;
        sce::launch_vocab_tile_pool_and_topk_merge(
            d_tile, v_act, d_bias, d_spec, d_cu, 0, batch_size, v0, v_act, top_k, d_i2, d_v2, is_first, is_last, d_c2, 0);
    }

    cudaError_t err = cudaDeviceSynchronize();
    cudaMemcpy(h_ids_iter1, d_i1, static_cast<size_t>(batch_size) * top_k * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_vals_iter1, d_v1, static_cast<size_t>(batch_size) * top_k * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_cnt_iter1, d_c1, static_cast<size_t>(batch_size) * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_ids_iter2, d_i2, static_cast<size_t>(batch_size) * top_k * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_vals_iter2, d_v2, static_cast<size_t>(batch_size) * top_k * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_cnt_iter2, d_c2, static_cast<size_t>(batch_size) * 4, cudaMemcpyDeviceToHost);

    cudaFree(d_tile); cudaFree(d_logits); cudaFree(d_bias); cudaFree(d_spec);
    cudaFree(d_cu); cudaFree(d_scores); cudaFree(d_i1); cudaFree(d_v1);
    cudaFree(d_c1); cudaFree(d_i2); cudaFree(d_v2); cudaFree(d_c2);
    return static_cast<int>(err);
}

}
