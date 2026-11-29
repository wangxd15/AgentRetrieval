"""Measured PyTorch baseline waterfall for TransformerSparseEncoder (CPU & GPU)."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ENGINE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(ENGINE_ROOT))

from agent_retrieval.storage.sprs_transformers import TransformerSparseEncoder  # noqa: E402
from sparse_cuda_bindings import resolve_sparse_model_dir  # noqa: E402

DOC_DIR = REPO_ROOT / "doc" / "sre-sparse-cuda"


def load_workload():
    chunks = [json.loads(line) for line in (DOC_DIR / "frozen_chunks_1024.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    probes_b1 = json.loads((DOC_DIR / "frozen_probes_b1.json").read_text(encoding="utf-8"))
    queries = [json.loads(line) for line in (DOC_DIR / "frozen_queries_20.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    return chunks, probes_b1, queries


def benchmark_gpu_b1_fp32(enc: TransformerSparseEncoder, probes_b1: list[dict[str, Any]], warmup: int = 5, iters: int = 30):
    results = []
    for p in probes_b1:
        text = p["text"]
        L = p["actual_token_len"]
        # Warmup end-to-end
        for _ in range(warmup):
            _ = enc.weights_document(text)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        # E2E timing of exact weights_document()
        e2e_times = []
        for _ in range(iters):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = enc.weights_document(text)
            torch.cuda.synchronize()
            e2e_times.append((time.perf_counter() - t0) * 1000.0)

        # Stage breakdown mirroring weights_document()
        tok_ms, h2d_ms, bert_ms, mlm_ms, pool_ms, d2h_ms = [], [], [], [], [], []
        for _ in range(iters):
            t0 = time.perf_counter()
            features = enc._tokenize(text)
            t1 = time.perf_counter()
            tok_ms.append((t1 - t0) * 1000.0)

            ev_start = torch.cuda.Event(enable_timing=True)
            ev_h2d = torch.cuda.Event(enable_timing=True)
            ev_bert = torch.cuda.Event(enable_timing=True)
            ev_mlm = torch.cuda.Event(enable_timing=True)
            ev_pool = torch.cuda.Event(enable_timing=True)
            ev_d2h = torch.cuda.Event(enable_timing=True)

            ev_start.record()
            gpu_features = {k: v.to(enc.device) for k, v in features.items()}
            ev_h2d.record()
            with torch.inference_mode():
                hidden = enc.model.bert(**gpu_features).last_hidden_state
                ev_bert.record()
                logits = enc.model.cls(hidden)
                ev_mlm.record()
                masked = logits * gpu_features["attention_mask"].unsqueeze(-1)
                weights = torch.log1p(torch.relu(masked.max(dim=1).values))[0]
                weights[list(enc.special_token_ids)] = 0
                ev_pool.record()
                _ = np.asarray(weights.cpu().numpy(), dtype=np.float32).copy()
                ev_d2h.record()
            torch.cuda.synchronize()
            h2d_ms.append(ev_start.elapsed_time(ev_h2d))
            bert_ms.append(ev_h2d.elapsed_time(ev_bert))
            mlm_ms.append(ev_bert.elapsed_time(ev_mlm))
            pool_ms.append(ev_mlm.elapsed_time(ev_pool))
            d2h_ms.append(ev_pool.elapsed_time(ev_d2h))

        peak_alloc_mib = torch.cuda.max_memory_allocated() / (1024**2)
        peak_res_mib = torch.cuda.max_memory_reserved() / (1024**2)
        e2e_med = float(np.median(e2e_times))
        results.append({
            "mode": "pytorch_gpu_fp32_single",
            "B": 1,
            "L": L,
            "e2e_median_ms": round(e2e_med, 3),
            "e2e_p95_ms": round(float(np.percentile(e2e_times, 95)), 3),
            "stages_median_ms": {
                "tokenize": round(float(np.median(tok_ms)), 3),
                "h2d": round(float(np.median(h2d_ms)), 3),
                "bert_12l": round(float(np.median(bert_ms)), 3),
                "mlm_105k": round(float(np.median(mlm_ms)), 3),
                "pool_log1p_mask": round(float(np.median(pool_ms)), 3),
                "d2h": round(float(np.median(d2h_ms)), 3),
            },
            "peak_alloc_mib": round(peak_alloc_mib, 2),
            "peak_reserved_mib": round(peak_res_mib, 2),
        })
    return results


def benchmark_gpu_batch_bf16(enc: TransformerSparseEncoder, chunks: list[dict[str, Any]], batch_sizes=(8, 32, 64, 128, 256, 512)):
    results = []
    for B in batch_sizes:
        # Use chunks cycling over 1024 so real token length distribution matches
        sub = chunks[:B]
        texts = [c["text"] for c in sub]
        real_tokens = sum(c["token_len"] for c in sub)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        try:
            # Warmup
            _ = enc.encode_documents_batch(texts, top_k_terms=256)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            iters = 5 if B <= 64 else (3 if B <= 256 else 2)
            e2e_times = []
            for _ in range(iters):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = enc.encode_documents_batch(texts, top_k_terms=256)
                torch.cuda.synchronize()
                e2e_times.append((time.perf_counter() - t0) * 1000.0)

            # Detailed stage breakdown matching _forward_batch_weights + encode_documents_batch
            tok_ms, h2d_ms, bert_ms, mlm_ms, pool_ms, topk_ms, d2h_ms = [], [], [], [], [], [], []
            padded_tokens_val = 0
            for _ in range(iters):
                t0 = time.perf_counter()
                features = enc.tokenizer(
                    texts,
                    padding=True,
                    truncation=True,
                    max_length=enc.max_length,
                    pad_to_multiple_of=128 if enc.max_length >= 128 else None,
                    return_tensors="pt",
                    return_token_type_ids=False,
                )
                t1 = time.perf_counter()
                tok_ms.append((t1 - t0) * 1000.0)
                padded_tokens_val = int(features["input_ids"].numel())

                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev2 = torch.cuda.Event(enable_timing=True)
                ev3_mlm = torch.cuda.Event(enable_timing=True)
                ev4_pool = torch.cuda.Event(enable_timing=True)
                ev5_topk = torch.cuda.Event(enable_timing=True)
                ev6_d2h = torch.cuda.Event(enable_timing=True)

                ev0.record()
                gpu_features = {k: v.to(enc.device) for k, v in features.items()}
                mask_bool = gpu_features["attention_mask"].bool()
                ev1.record()

                mlm_acc_ms = 0.0
                pool_acc_ms = 0.0
                chunks_out = []
                vocab_slice_batch = 8
                with torch.inference_mode():
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                        hidden = enc.model.bert(**gpu_features).last_hidden_state
                        ev2.record()
                        for start in range(0, hidden.shape[0], vocab_slice_batch):
                            end = min(start + vocab_slice_batch, hidden.shape[0])
                            s0 = torch.cuda.Event(enable_timing=True)
                            s1 = torch.cuda.Event(enable_timing=True)
                            s2 = torch.cuda.Event(enable_timing=True)
                            s0.record()
                            sub_logits = enc.model.cls(hidden[start:end])
                            s1.record()
                            sub_logits.masked_fill_(~mask_bool[start:end].unsqueeze(-1), 0.0)
                            sub_max = sub_logits.max(dim=1).values.float()
                            del sub_logits
                            chunks_out.append(torch.log1p(torch.relu(sub_max)))
                            s2.record()
                            torch.cuda.synchronize()
                            mlm_acc_ms += s0.elapsed_time(s1)
                            pool_acc_ms += s1.elapsed_time(s2)

                    ev3_mlm.record()
                    weights = torch.cat(chunks_out, dim=0)
                    if enc.special_token_ids:
                        weights[:, list(enc.special_token_ids)] = 0
                    _ = bool(torch.isfinite(weights).all())
                    ev4_pool.record()
                    top_vals, top_ids = torch.topk(weights, k=256, dim=1)
                    ev5_topk.record()
                    _ = top_vals.cpu().numpy()
                    _ = top_ids.cpu().numpy()
                    ev6_d2h.record()
                    torch.cuda.synchronize()

                h2d_ms.append(ev0.elapsed_time(ev1))
                bert_ms.append(ev1.elapsed_time(ev2))
                mlm_ms.append(mlm_acc_ms)
                pool_ms.append(pool_acc_ms + ev3_mlm.elapsed_time(ev4_pool))
                topk_ms.append(ev4_pool.elapsed_time(ev5_topk))
                d2h_ms.append(ev5_topk.elapsed_time(ev6_d2h))

            e2e_med = float(np.median(e2e_times))
            peak_alloc = torch.cuda.max_memory_allocated() / (1024**2)
            peak_res = torch.cuda.max_memory_reserved() / (1024**2)
            results.append({
                "mode": "pytorch_gpu_bf16_batched",
                "B": B,
                "real_tokens": real_tokens,
                "padded_tokens": padded_tokens_val,
                "padding_ratio": round(padded_tokens_val / real_tokens, 3),
                "e2e_median_ms": round(e2e_med, 3),
                "chunks_per_sec": round(B / (e2e_med / 1000.0), 2),
                "real_tokens_per_sec": round(real_tokens / (e2e_med / 1000.0), 1),
                "stages_median_ms": {
                    "tokenize": round(float(np.median(tok_ms)), 3),
                    "h2d": round(float(np.median(h2d_ms)), 3),
                    "bert_12l": round(float(np.median(bert_ms)), 3),
                    "mlm_105k": round(float(np.median(mlm_ms)), 3),
                    "pool_log1p_mask": round(float(np.median(pool_ms)), 3),
                    "topk": round(float(np.median(topk_ms)), 3),
                    "d2h": round(float(np.median(d2h_ms)), 3),
                },
                "peak_alloc_mib": round(peak_alloc, 2),
                "peak_reserved_mib": round(peak_res, 2),
            })
        except torch.cuda.OutOfMemoryError as e:
            results.append({
                "mode": "pytorch_gpu_bf16_batched",
                "B": B,
                "oom": True,
                "error": str(e).splitlines()[0],
                "peak_alloc_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
                "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024**2), 2),
            })
            gc.collect()
            torch.cuda.empty_cache()
    return results


def benchmark_cpu(model_dir: Path, probes_b1: list[dict[str, Any]], chunks: list[dict[str, Any]]):
    enc_cpu = TransformerSparseEncoder(model_dir, device="cpu")
    res = []
    for p in probes_b1:
        text = p["text"]
        L = p["actual_token_len"]
        _ = enc_cpu.weights_document(text)
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            _ = enc_cpu.weights_document(text)
            times.append((time.perf_counter() - t0) * 1000.0)
        res.append({"mode": "pytorch_cpu_fp32_single", "B": 1, "L": L, "e2e_median_ms": round(float(np.median(times)), 2)})

    # B=32 CPU
    sub32 = chunks[:32]
    texts32 = [c["text"] for c in sub32]
    real_tok32 = sum(c["token_len"] for c in sub32)
    t0 = time.perf_counter()
    _ = enc_cpu.encode_documents_batch(texts32, top_k_terms=256)
    dt32 = (time.perf_counter() - t0) * 1000.0
    res.append({
        "mode": "pytorch_cpu_fp32_batched",
        "B": 32,
        "real_tokens": real_tok32,
        "e2e_median_ms": round(dt32, 2),
        "chunks_per_sec": round(32 / (dt32 / 1000.0), 2),
        "real_tokens_per_sec": round(real_tok32 / (dt32 / 1000.0), 1),
    })
    return res


def save_reference_outputs(enc: TransformerSparseEncoder, chunks: list[dict[str, Any]], probes_b1: list[dict[str, Any]], queries: list[dict[str, Any]]):
    sub256 = chunks[:256]
    texts256 = [c["text"] for c in sub256]
    # Batched BF16 reference (exact encode_documents_batch across 4 batches of 64)
    bf16_dicts = []
    for s in range(0, 256, 64):
        bf16_dicts.extend(enc.encode_documents_batch(texts256[s:s+64], top_k_terms=256))

    # FP32 single-sample reference on all 256 chunks (fast enough on GPU: ~3-4 sec) + 3 B=1 probes
    fp32_dicts = []
    for t in texts256:
        w = enc.weights_document(t)
        idx = np.argpartition(w, -256)[-256:]
        idx = idx[np.argsort(-w[idx])]
        fp32_dicts.append({int(i): float(w[i]) for i in idx if w[i] > 0.0})

    b1_fp32_refs = []
    for p in probes_b1:
        w = enc.weights_document(p["text"])
        idx = np.argpartition(w, -256)[-256:]
        idx = idx[np.argsort(-w[idx])]
        b1_fp32_refs.append({int(i): float(w[i]) for i in idx if w[i] > 0.0})

    q_dicts = [enc.encode_query_dict(q["query"]) for q in queries]

    ref_payload = {
        "chunks_256_bf16_topk256": bf16_dicts,
        "chunks_256_fp32_topk256": fp32_dicts,
        "probes_b1_fp32_topk256": b1_fp32_refs,
        "queries_20": q_dicts,
    }
    (DOC_DIR / "ref_outputs_256.json").write_text(json.dumps(ref_payload), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, default=None)
    args = parser.parse_args()
    model_dir = resolve_sparse_model_dir(args.model_dir, repo_root=REPO_ROOT, required=True)

    chunks, probes_b1, queries = load_workload()
    print("Loading TransformerSparseEncoder on GPU...")
    enc_gpu = TransformerSparseEncoder(model_dir, device="cuda")
    print(f"Loaded on {enc_gpu.device}. Special token IDs: {enc_gpu.special_token_ids}")

    print("\n=== Running GPU B=1 FP32 Waterfall ===")
    b1_gpu = benchmark_gpu_b1_fp32(enc_gpu, probes_b1)
    print(json.dumps(b1_gpu, indent=2))

    print("\n=== Running GPU Batched BF16 Waterfall ===")
    batch_gpu = benchmark_gpu_batch_bf16(enc_gpu, chunks, batch_sizes=(8, 32, 64, 128, 256, 512))
    print(json.dumps(batch_gpu, indent=2))

    print("\n=== Saving 256-chunk + B=1 + Query Reference Outputs ===")
    save_reference_outputs(enc_gpu, chunks, probes_b1, queries)
    print("Saved doc/sre-sparse-cuda/ref_outputs_256.json")

    del enc_gpu
    gc.collect()
    torch.cuda.empty_cache()

    print("\n=== Running CPU Baseline ===")
    cpu_res = benchmark_cpu(model_dir, probes_b1, chunks)
    print(json.dumps(cpu_res, indent=2))

    summary = {
        "gpu_b1_fp32": b1_gpu,
        "gpu_batch_bf16": batch_gpu,
        "cpu_fp32": cpu_res,
    }
    (DOC_DIR / "pytorch_baseline.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\nSaved doc/sre-sparse-cuda/pytorch_baseline.json")


if __name__ == "__main__":
    main()
