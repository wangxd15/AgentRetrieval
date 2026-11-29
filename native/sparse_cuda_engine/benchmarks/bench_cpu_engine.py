"""Benchmark harness for Linux CPU engine (libsparse_cpu_engine.so) with Peak RSS (VmHWM) tracking."""

from __future__ import annotations

import argparse
import json
import resource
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


def get_peak_rss_mib() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, default=None)
    parser.add_argument("--lib-path", type=str, default=str(ENGINE_ROOT / "libsparse_cpu_engine.so"))
    parser.add_argument("--precision-mode", type=int, default=0)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--batch-sizes", type=str, default="8,32")
    parser.add_argument("--b1-iters", type=int, default=7)
    parser.add_argument("--batch-iters", type=int, default=2)
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args()

    model_dir = resolve_sparse_model_dir(args.model_dir, repo_root=REPO_ROOT, required=True)
    chunks = [json.loads(line) for line in (DOC_DIR / "frozen_chunks_1024.jsonl").read_text().splitlines() if line.strip()]
    probes_b1 = json.loads((DOC_DIR / "frozen_probes_b1.json").read_text())
    batch_sizes = [int(x) for x in args.batch_sizes.split(",") if x.strip()]

    eng = SparseCudaEngine(
        model_dir,
        lib_path=args.lib_path,
        max_batch_size=max(64, max(batch_sizes) if batch_sizes else 64),
        max_total_tokens=163840,
        precision_mode=args.precision_mode,
        num_streams=args.threads,
    )

    b1_res = []
    for p in probes_b1:
        text = p["text"]
        L = p["actual_token_len"]
        flat, cu, max_len = eng.tokenize_packed([text])
        _ = eng.encode_packed_arrays(flat, cu, max_len, top_k=256)

        cpu_ms, e2e_ms = [], []
        stats_list = []
        for _ in range(args.b1_iters):
            t0 = time.perf_counter()
            _ = eng.encode_packed_arrays(flat, cu, max_len, top_k=256)
            cpu_ms.append((time.perf_counter() - t0) * 1000.0)
            stats_list.append(eng.last_stats())

        for _ in range(args.b1_iters):
            t0 = time.perf_counter()
            _ = eng.encode_documents_batch([text], top_k_terms=256)
            e2e_ms.append((time.perf_counter() - t0) * 1000.0)

        b1_res.append({
            "mode": eng.backend_name,
            "B": 1,
            "L": L,
            "cpu_wall_median_ms": round(float(np.median(cpu_ms)), 2),
            "e2e_median_ms": round(float(np.median(e2e_ms)), 2),
            "stages_median_ms": {
                "embedding": round(float(np.median([s.embedding_ms for s in stats_list])), 2),
                "bert_12l": round(float(np.median([s.bert_12l_ms for s in stats_list])), 2),
                "mlm_pool_topk": round(float(np.median([s.mlm_pool_topk_ms for s in stats_list])), 2),
            },
            "weights_mib": round(stats_list[0].weights_vram_mib, 2),
            "workspace_mib": round(stats_list[0].workspace_vram_mib, 2),
            "peak_rss_mib": round(get_peak_rss_mib(), 2),
        })

    batch_res = []
    for B in batch_sizes:
        sub = chunks[:B]
        texts = [c["text"] for c in sub]
        real_tokens = sum(c["token_len"] for c in sub)
        flat, cu, max_len = eng.tokenize_packed(texts)
        _ = eng.encode_packed_arrays(flat[:cu[1]], cu[:2], int(cu[1]), top_k=256)

        cpu_times, e2e_times, tok_times = [], [], []
        stats_list = []
        for _ in range(args.batch_iters):
            t0 = time.perf_counter()
            _ = eng.encode_packed_arrays(flat, cu, max_len, top_k=256)
            cpu_times.append((time.perf_counter() - t0) * 1000.0)
            stats_list.append(eng.last_stats())

            t0 = time.perf_counter()
            f2, c2, ml2 = eng.tokenize_packed(texts)
            t1 = time.perf_counter()
            _ = eng.encode_packed_arrays(f2, c2, ml2, top_k=256)
            t2 = time.perf_counter()
            tok_times.append((t1 - t0) * 1000.0)
            e2e_times.append((t2 - t0) * 1000.0)

        med_cpu = float(np.median(cpu_times))
        med_e2e = float(np.median(e2e_times))
        batch_res.append({
            "mode": eng.backend_name,
            "B": B,
            "real_tokens": real_tokens,
            "cpu_wall_median_ms": round(med_cpu, 2),
            "tokenize_pack_median_ms": round(float(np.median(tok_times)), 2),
            "e2e_median_ms": round(med_e2e, 2),
            "cpu_chunks_per_sec": round(B / (med_cpu / 1000.0), 3),
            "e2e_chunks_per_sec": round(B / (med_e2e / 1000.0), 3),
            "cpu_tokens_per_sec": round(real_tokens / (med_cpu / 1000.0), 1),
            "e2e_tokens_per_sec": round(real_tokens / (med_e2e / 1000.0), 1),
            "stages_median_ms": {
                "embedding": round(float(np.median([s.embedding_ms for s in stats_list])), 2),
                "bert_12l": round(float(np.median([s.bert_12l_ms for s in stats_list])), 2),
                "mlm_pool_topk": round(float(np.median([s.mlm_pool_topk_ms for s in stats_list])), 2),
            },
            "peak_rss_mib": round(get_peak_rss_mib(), 2),
        })

    payload = {"backend": eng.backend_name, "b1": b1_res, "batched": batch_res}
    print(json.dumps(payload, indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    eng.close()


if __name__ == "__main__":
    main()
