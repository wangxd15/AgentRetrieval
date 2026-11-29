"""Authoritative benchmark harness for SparseCudaEngine (B=1 and batched waterfalls + SOL %)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ENGINE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ENGINE_ROOT.parents[1]
DOC_DIR = REPO_ROOT / "doc" / "sre-sparse-cuda"

sys.path.insert(0, str(ENGINE_ROOT))
from sparse_cuda_bindings import SparseCudaEngine, resolve_sparse_model_dir  # noqa: E402

# Physical SOL constants from doc/sre-sparse-cuda/contract.yaml (BF16 Tensor Core FP32-acc @ 74.44 TFLOPS)
SOL_B1_MS = {64: 0.663, 256: 1.180, 512: 2.425}
SOL_LINEAR_FLOPS_PER_TOK = 333_679_104
SOL_ATTN_COEFF = 36_864
SOL_TFLOPS = 74.44e12


def compute_batch_sol_chunks_per_sec(chunk_rows: list[dict[str, Any]]) -> float:
    sum_L = sum(c["token_len"] for c in chunk_rows)
    sum_L2 = sum(c["token_len"] ** 2 for c in chunk_rows)
    flops = sum_L * SOL_LINEAR_FLOPS_PER_TOK + sum_L2 * SOL_ATTN_COEFF
    sol_s = flops / SOL_TFLOPS
    return len(chunk_rows) / sol_s


def bench_b1(eng: SparseCudaEngine, probes_b1: list[dict[str, Any]], warmup: int = 10, iters: int = 50):
    results = []
    for p in probes_b1:
        text = p["text"]
        L = p["actual_token_len"]
        flat, cu, max_len = eng.tokenize_packed([text])
        assert int(cu[-1]) == L

        for _ in range(warmup):
            _ = eng.encode_packed_arrays(flat, cu, max_len, top_k=256)

        gpu_wall_ms = []
        e2e_wall_ms = []
        stats_list = []
        for _ in range(iters):
            t0 = time.perf_counter()
            _ = eng.encode_packed_arrays(flat, cu, max_len, top_k=256)
            gpu_wall_ms.append((time.perf_counter() - t0) * 1000.0)
            stats_list.append(eng.last_stats())

        for _ in range(iters):
            t0 = time.perf_counter()
            _ = eng.encode_documents_batch([text], top_k_terms=256)
            e2e_wall_ms.append((time.perf_counter() - t0) * 1000.0)

        med_gpu_wall = float(np.median(gpu_wall_ms))
        med_e2e = float(np.median(e2e_wall_ms))
        med_gpu_ev = float(np.median([s.total_gpu_ms for s in stats_list]))
        sol_ms = SOL_B1_MS[L]
        if med_gpu_ev < sol_ms * 0.99:
            raise RuntimeError(f"QUARANTINE: B=1 L={L} measured {med_gpu_ev:.3f}ms < SOL {sol_ms:.3f}ms!")

        results.append({
            "mode": eng.backend_name,
            "B": 1,
            "L": L,
            "gpu_wall_median_ms": round(med_gpu_wall, 3),
            "gpu_event_median_ms": round(med_gpu_ev, 3),
            "e2e_tok_plus_gpu_median_ms": round(med_e2e, 3),
            "e2e_p95_ms": round(float(np.percentile(e2e_wall_ms, 95)), 3),
            "sol_ms": sol_ms,
            "gpu_sol_pct": round(100.0 * sol_ms / med_gpu_wall, 2),
            "stages_median_ms": {
                "h2d": round(float(np.median([s.h2d_ms for s in stats_list])), 4),
                "embedding": round(float(np.median([s.embedding_ms for s in stats_list])), 4),
                "bert_12l": round(float(np.median([s.bert_12l_ms for s in stats_list])), 4),
                "mlm_pool_topk": round(float(np.median([s.mlm_pool_topk_ms for s in stats_list])), 4),
                "d2h": round(float(np.median([s.d2h_ms for s in stats_list])), 4),
            },
            "weights_vram_mib": round(stats_list[0].weights_vram_mib, 2),
            "workspace_vram_mib": round(stats_list[0].workspace_vram_mib, 2),
            "total_vram_mib": round(stats_list[0].total_vram_mib, 2),
        })
    return results


def bench_batched(
    eng: SparseCudaEngine,
    chunks: list[dict[str, Any]],
    batch_sizes=(8, 32, 64, 128, 256, 512),
    pipelined: bool = False,
    micro_batch_tokens: int = 16384,
):
    results = []
    for B in batch_sizes:
        sub = chunks[:B]
        texts = [c["text"] for c in sub]
        real_tokens = sum(c["token_len"] for c in sub)
        sol_cps = compute_batch_sol_chunks_per_sec(sub)

        flat, cu, max_len = eng.tokenize_packed(texts)
        assert int(cu[-1]) == real_tokens

        # Warmup
        for _ in range(2):
            _ = eng.encode_packed_arrays(
                flat, cu, max_len, top_k=256, pipelined=pipelined, micro_batch_tokens=micro_batch_tokens
            )

        iters = 5 if B <= 64 else 3
        gpu_times = []
        e2e_times = []
        tok_times = []
        stats_list = []
        for _ in range(iters):
            t0 = time.perf_counter()
            _ = eng.encode_packed_arrays(
                flat, cu, max_len, top_k=256, pipelined=pipelined, micro_batch_tokens=micro_batch_tokens
            )
            gpu_times.append((time.perf_counter() - t0) * 1000.0)
            stats_list.append(eng.last_stats())

        for _ in range(iters):
            t0 = time.perf_counter()
            if pipelined and B > 128:
                _ = eng.encode_documents_pipelined(texts, top_k_terms=256, chunk_docs=128)
                t2 = time.perf_counter()
                tok_times.append(0.0)  # Overlapped with GPU
            else:
                f_i, c_i, ml_i = eng.tokenize_packed(texts)
                t1 = time.perf_counter()
                _ = eng.encode_packed_arrays(
                    f_i, c_i, ml_i, top_k=256, pipelined=pipelined, micro_batch_tokens=micro_batch_tokens
                )
                t2 = time.perf_counter()
                tok_times.append((t1 - t0) * 1000.0)
            e2e_times.append((t2 - t0) * 1000.0)

        med_gpu = float(np.median(gpu_times))
        med_e2e = float(np.median(e2e_times))
        med_tok = float(np.median(tok_times))
        gpu_cps = B / (med_gpu / 1000.0)
        e2e_cps = B / (med_e2e / 1000.0)
        gpu_tps = real_tokens / (med_gpu / 1000.0)
        e2e_tps = real_tokens / (med_e2e / 1000.0)
        sol_pct = 100.0 * gpu_cps / sol_cps

        if sol_pct > 101.0:
            raise RuntimeError(f"QUARANTINE: B={B} achieved {gpu_cps:.1f} chunks/s > SOL {sol_cps:.1f} chunks/s!")

        results.append({
            "mode": eng.backend_name + ("+pipelined" if pipelined else ""),
            "B": B,
            "real_tokens": real_tokens,
            "max_seqlen": max_len,
            "gpu_wall_median_ms": round(med_gpu, 3),
            "tokenize_pack_median_ms": round(med_tok, 3),
            "e2e_median_ms": round(med_e2e, 3),
            "gpu_chunks_per_sec": round(gpu_cps, 2),
            "gpu_tokens_per_sec": round(gpu_tps, 1),
            "e2e_chunks_per_sec": round(e2e_cps, 2),
            "e2e_tokens_per_sec": round(e2e_tps, 1),
            "sol_chunks_per_sec": round(sol_cps, 2),
            "gpu_sol_pct": round(sol_pct, 2),
            "stages_median_ms": {
                "h2d": round(float(np.median([s.h2d_ms for s in stats_list])), 3),
                "embedding": round(float(np.median([s.embedding_ms for s in stats_list])), 3),
                "bert_12l": round(float(np.median([s.bert_12l_ms for s in stats_list])), 3),
                "mlm_pool_topk": round(float(np.median([s.mlm_pool_topk_ms for s in stats_list])), 3),
                "d2h": round(float(np.median([s.d2h_ms for s in stats_list])), 3),
            },
            "total_vram_mib": round(stats_list[0].total_vram_mib, 2),
        })
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, default=None)
    parser.add_argument("--vocab-tile-size", type=int, default=0)
    parser.add_argument("--mlm-token-chunk", type=int, default=0)
    parser.add_argument("--max-batch-size", type=int, default=512)
    parser.add_argument("--max-total-tokens", type=int, default=163840)
    parser.add_argument("--precision-mode", type=int, default=0)
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--num-streams", type=int, default=1)
    parser.add_argument("--pipelined", action="store_true")
    parser.add_argument("--micro-batch-tokens", type=int, default=16384)
    parser.add_argument("--batch-sizes", type=str, default="8,32,64,128,256,512")
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args()

    model_dir = resolve_sparse_model_dir(args.model_dir, repo_root=REPO_ROOT, required=True)
    chunks = [json.loads(line) for line in (DOC_DIR / "frozen_chunks_1024.jsonl").read_text().splitlines() if line.strip()]
    probes_b1 = json.loads((DOC_DIR / "frozen_probes_b1.json").read_text())
    batch_sizes = tuple(int(x) for x in args.batch_sizes.split(",") if x.strip())

    eng = SparseCudaEngine(
        model_dir,
        max_batch_size=args.max_batch_size,
        max_total_tokens=args.max_total_tokens,
        precision_mode=args.precision_mode,
        vocab_tile_size=args.vocab_tile_size,
        mlm_token_chunk_size=args.mlm_token_chunk,
        enable_cuda_graph=args.cuda_graph,
        num_streams=args.num_streams,
    )
    print(f"Benchmarking {eng.backend_name}...")
    b1_res = bench_b1(eng, probes_b1)
    batch_res = bench_batched(
        eng, chunks, batch_sizes=batch_sizes, pipelined=args.pipelined, micro_batch_tokens=args.micro_batch_tokens
    )
    payload = {"backend": eng.backend_name, "b1": b1_res, "batched": batch_res}
    print(json.dumps(payload, indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
