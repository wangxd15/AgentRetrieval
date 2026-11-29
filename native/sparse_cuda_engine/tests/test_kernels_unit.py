"""Unit tests for varlen FlashAttention MMA and Top-K / Vocab-Tiled Pooling kernels."""

import ctypes
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
LIB = ctypes.CDLL(str(ROOT / "build" / "libtest_kernels.so"))

LIB.test_flash_attn_bf16.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p
]
LIB.test_flash_attn_bf16.restype = ctypes.c_int

LIB.test_row_topk_and_tile_merge.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
]
LIB.test_row_topk_and_tile_merge.restype = ctypes.c_int


def test_flash_attn():
    torch.manual_seed(42)
    lens = [1, 13, 47, 64, 65, 127, 256, 512]
    cu = np.zeros(len(lens) + 1, dtype=np.int32)
    for i, l in enumerate(lens):
        cu[i + 1] = cu[i] + l
    T = int(cu[-1])
    max_len = max(lens)

    qkv = torch.randn(T, 3, 12, 64, dtype=torch.bfloat16) * 0.5
    qkv_flat = qkv.reshape(T, 2304).contiguous()
    qkv_u16 = qkv_flat.view(torch.uint16).numpy()
    out_u16 = np.zeros((T, 768), dtype=np.uint16)

    rc = LIB.test_flash_attn_bf16(
        qkv_u16.ctypes.data, cu.ctypes.data, len(lens), max_len, T, out_u16.ctypes.data
    )
    assert rc == 0, f"CUDA error {rc}"

    out_cuda = torch.from_numpy(out_u16).view(torch.bfloat16).reshape(T, 768).float()

    # PyTorch reference SDPA per doc
    refs = []
    for b, l in enumerate(lens):
        s, e = cu[b], cu[b + 1]
        qb = qkv[s:e, 0].transpose(0, 1).unsqueeze(0).float()  # [1, 12, L, 64]
        kb = qkv[s:e, 1].transpose(0, 1).unsqueeze(0).float()
        vb = qkv[s:e, 2].transpose(0, 1).unsqueeze(0).float()
        ob = F.scaled_dot_product_attention(qb, kb, vb, is_causal=False)
        refs.append(ob.squeeze(0).transpose(0, 1).reshape(l, 768))
    ref_cat = torch.cat(refs, dim=0)

    diff = (out_cuda - ref_cat).abs()
    cos = F.cosine_similarity(out_cuda, ref_cat, dim=-1).min().item()
    print(f"[FlashAttn MMA] max_abs_err={diff.max().item():.5f}, mean_abs_err={diff.mean().item():.6f}, min_cos={cos:.6f}")
    assert diff.max().item() < 0.03, f"max error too large: {diff.max().item()}"
    assert cos > 0.9999, f"min cosine too low: {cos}"


def test_topk_and_vocab_tile():
    torch.manual_seed(123)
    # Test both sparse (most < 0) and dense (many > 0, triggering radix fallback > 2048)
    lens = [1, 15, 64, 130]
    B = len(lens)
    V = 105879
    top_k = 256
    cu = np.zeros(B + 1, dtype=np.int32)
    for i, l in enumerate(lens):
        cu[i + 1] = cu[i] + l
    T = int(cu[-1])

    # Create logits where doc 0,1,2 are sparse (~200 positive) and doc 3 is dense (~5000 positive)
    logits = (torch.randn(T, V, dtype=torch.float32) - 2.8).to(torch.bfloat16)
    logits[cu[3]:cu[4], :5000] += 3.5
    bias = (torch.randn(V, dtype=torch.float32) * 0.2)
    special = np.zeros(V, dtype=np.uint8)
    special[[0, 100, 101, 102, 103]] = 1

    logits_u16 = logits.view(torch.uint16).numpy()
    bias_np = bias.numpy()
    i1 = np.zeros((B, top_k), dtype=np.uint32)
    v1 = np.zeros((B, top_k), dtype=np.float32)
    c1 = np.zeros(B, dtype=np.int32)
    i2 = np.zeros((B, top_k), dtype=np.uint32)
    v2 = np.zeros((B, top_k), dtype=np.float32)
    c2 = np.zeros(B, dtype=np.int32)

    rc = LIB.test_row_topk_and_tile_merge(
        logits_u16.ctypes.data, bias_np.ctypes.data, special.ctypes.data, cu.ctypes.data,
        B, T, V, top_k,
        i1.ctypes.data, v1.ctypes.data, c1.ctypes.data,
        i2.ctypes.data, v2.ctypes.data, c2.ctypes.data,
    )
    assert rc == 0, f"CUDA error {rc}"

    # Reference in PyTorch
    for b in range(B):
        s, e = cu[b], cu[b + 1]
        mx = logits[s:e].float().max(dim=0).values + bias
        sc = torch.log1p(torch.relu(mx))
        sc[torch.from_numpy(special).bool()] = 0.0
        pos_cnt = int((sc > 0).sum().item())
        exp_cnt = min(top_k, pos_cnt)
        tv, ti = torch.topk(sc, k=top_k)
        ref_map = {int(tid): float(val) for tid, val in zip(ti.tolist(), tv.tolist()) if val > 0.0}
        m1 = {int(i1[b, j]): float(v1[b, j]) for j in range(c1[b])}
        m2 = {int(i2[b, j]): float(v2[b, j]) for j in range(c2[b])}
        assert c1[b] == exp_cnt, f"doc {b} c1={c1[b]} != {exp_cnt}"
        assert c2[b] == exp_cnt, f"doc {b} c2={c2[b]} != {exp_cnt}"
        assert set(m1.keys()) == set(ref_map.keys()), f"doc {b} iter1 id mismatch: diff={set(m1)^set(ref_map)}"
        assert set(m2.keys()) == set(ref_map.keys()), f"doc {b} iter2 id mismatch: diff={set(m2)^set(ref_map)}"
        max_vdiff1 = max(abs(m1[k] - ref_map[k]) for k in ref_map)
        max_vdiff2 = max(abs(m2[k] - ref_map[k]) for k in ref_map)
        print(f"[TopK doc {b}, L={lens[b]}, pos={pos_cnt}] cnt={exp_cnt}, max_err_iter1={max_vdiff1:.2e}, max_err_iter2={max_vdiff2:.2e}")
        assert max_vdiff1 < 1e-5 and max_vdiff2 < 1e-5


if __name__ == "__main__":
    test_flash_attn()
    test_topk_and_vocab_tile()
    print("ALL UNIT KERNEL TESTS PASSED!")
