"""Numerical equivalence & sanity test for libsparse_cpu_engine.so behind sparse_cuda_engine.h C ABI."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

ENGINE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ENGINE_ROOT.parents[1]
DOC_DIR = REPO_ROOT / "doc" / "sre-sparse-cuda"

sys.path.insert(0, str(ENGINE_ROOT))
sys.path.insert(0, str(ENGINE_ROOT / "tests"))
from sparse_cuda_bindings import SparseCudaEngine, resolve_sparse_model_dir  # noqa: E402
from test_equivalence import evaluate_against_ref, sparse_cosine, topk_recall, check_contract  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, default=None)
    parser.add_argument("--lib-path", type=str, default=str(ENGINE_ROOT / "libsparse_cpu_engine.so"))
    parser.add_argument("--precision-mode", type=int, default=0, help="0=FP32 OpenBLAS, 1=FP16-F16C, 3=INT8 AVX2")
    parser.add_argument("--threads", type=int, default=0, help="0=auto, >1 explicit thread count via num_streams")
    parser.add_argument("--num-chunks", type=int, default=256)
    parser.add_argument("--strict-fp32-bar", action="store_true")
    args = parser.parse_args()

    model_dir = resolve_sparse_model_dir(args.model_dir, repo_root=REPO_ROOT, required=False)
    ref_path = DOC_DIR / "ref_outputs_256.json"
    if model_dir is None or not ref_path.exists():
        print(f"[SKIP] Missing model_dir ({model_dir}) or frozen benchmark references ({ref_path}).")
        return

    chunks = [json.loads(line) for line in (DOC_DIR / "frozen_chunks_1024.jsonl").read_text().splitlines() if line.strip()]
    probes_b1 = json.loads((DOC_DIR / "frozen_probes_b1.json").read_text())
    refs = json.loads(ref_path.read_text())

    n_eval = min(args.num_chunks, 256)
    refs_fp32 = [{int(k): v for k, v in d.items()} for d in refs["chunks_256_fp32_topk256"][:n_eval]]
    refs_bf16 = [{int(k): v for k, v in d.items()} for d in refs["chunks_256_bf16_topk256"][:n_eval]]
    refs_b1 = [{int(k): v for k, v in d.items()} for d in refs["probes_b1_fp32_topk256"]]
    q_refs = [{int(k): v for k, v in d.items()} for d in refs["queries_20"]]

    eng = SparseCudaEngine(
        model_dir,
        lib_path=args.lib_path,
        max_batch_size=512,
        max_total_tokens=163840,
        precision_mode=args.precision_mode,
        num_streams=args.threads,
    )
    print(f"CPU Engine initialized: backend={eng.backend_name}, vocab={eng.vocab_size}, max_seqlen={eng.max_seqlen}")

    b1_preds = [eng.encode_documents_batch([p["text"]], top_k_terms=256)[0] for p in probes_b1]
    for p, pred, ref in zip(probes_b1, b1_preds, refs_b1):
        cos = sparse_cosine(pred, ref)
        r256 = topk_recall(pred, ref, 256)
        r64 = topk_recall(pred, ref, 64)
        print(f"[B=1 L={p['actual_token_len']}] cosine={cos:.6f}, top256_rec={r256:.4f}, top64_rec={r64:.4f}")
        for tid, v in pred.items():
            assert math.isfinite(v) and v > 0.0 and tid not in {0, 100, 101, 102, 103}

    texts = [c["text"] for c in chunks[:n_eval]]
    preds = eng.encode_documents_batch(texts, top_k_terms=256)
    m_fp32 = evaluate_against_ref(preds, refs_fp32, q_refs, "vs_PyTorch_FP32_single")
    m_bf16 = evaluate_against_ref(preds, refs_bf16, q_refs, "vs_PyTorch_BF16_batched")

    if args.strict_fp32_bar:
        check_contract(m_fp32)
        print("STRICT FP32 EQUIVALENCE CONTRACT PASSED!")
    eng.close()


if __name__ == "__main__":
    main()
