"""Comprehensive numerical equivalence & tokenizer parity verification for libsparse_cuda_engine.so."""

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
from sparse_cuda_bindings import SparseCudaEngine, resolve_sparse_model_dir  # noqa: E402


def sparse_cosine(a: dict[int, float], b: dict[int, float]) -> float:
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    dot = sum(v * b[k] for k, v in a.items() if k in b)
    return dot / (na * nb)


def topk_recall(pred: dict[int, float], ref: dict[int, float], k: int) -> float:
    ref_top = [tid for tid, _ in sorted(ref.items(), key=lambda kv: -kv[1])[:k]]
    pred_top = set(tid for tid, _ in sorted(pred.items(), key=lambda kv: -kv[1])[:k])
    if not ref_top:
        return 1.0
    return sum(1 for tid in ref_top if tid in pred_top) / len(ref_top)


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    xm = x - x.mean()
    ym = y - y.mean()
    denom = float(np.sqrt((xm * xm).sum() * (ym * ym).sum()))
    return float((xm * ym).sum() / denom) if denom > 0 else 1.0


def rankdata_avg(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty_like(a, dtype=np.float64)
    n = len(a)
    i = 0
    while i < n:
        j = i + 1
        while j < n and a[order[j]] == a[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j
    return ranks


def spearman_r(x: np.ndarray, y: np.ndarray) -> float:
    return pearson_r(rankdata_avg(x), rankdata_avg(y))


def verify_tokenizer_parity(eng: SparseCudaEngine, chunks: list[dict[str, Any]], queries: list[dict[str, Any]], model_dir: Path) -> None:
    from transformers import AutoTokenizer

    hf_tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    texts = [c["text"] for c in chunks] + [q["query"] for q in queries]
    hf_ids = hf_tok(texts, padding=False, truncation=True, max_length=512, return_token_type_ids=False)["input_ids"]
    rust_encs = eng.tokenizer.encode_batch(texts)
    mismatches = 0
    for i, (a, b) in enumerate(zip(hf_ids, rust_encs)):
        if a != b.ids:
            mismatches += 1
            if mismatches <= 3:
                print(f"Tokenizer mismatch at {i}: len(hf)={len(a)} len(rust)={len(b.ids)}")
    assert mismatches == 0, f"Tokenizer parity failed with {mismatches} mismatches!"
    print(f"[Tokenizer Parity] 100% exact token-ID match across {len(texts)} texts.")


def evaluate_against_ref(
    preds: list[dict[int, float]],
    refs: list[dict[int, float]],
    queries_ref: list[dict[int, float]],
    label: str,
    special_ids: set[int] = {0, 100, 101, 102, 103},
) -> dict[str, Any]:
    assert len(preds) == len(refs)
    cos_list = []
    rec256_list = []
    rec64_list = []

    for i, (p, r) in enumerate(zip(preds, refs)):
        for tid, val in p.items():
            assert math.isfinite(val) and val > 0.0, f"Non-finite or non-positive weight at doc {i}, tid {tid}: {val}"
            assert tid not in special_ids, f"Special token {tid} leaked into doc {i}"
        cos_list.append(sparse_cosine(p, r))
        rec256_list.append(topk_recall(p, r, 256))
        rec64_list.append(topk_recall(p, r, 64))

    # 20 queries x 256 docs sparse dot product matrix
    Q = len(queries_ref)
    D = len(preds)
    dots_pred = np.zeros((Q, D), dtype=np.float64)
    dots_ref = np.zeros((Q, D), dtype=np.float64)
    top20_overlaps = []
    for qi, qd in enumerate(queries_ref):
        for di in range(D):
            dp = sum(qw * preds[di].get(tid, 0.0) for tid, qw in qd.items())
            dr = sum(qw * refs[di].get(tid, 0.0) for tid, qw in qd.items())
            dots_pred[qi, di] = dp
            dots_ref[qi, di] = dr
        top_p = set(np.argsort(-dots_pred[qi])[:20].tolist())
        top_r = set(np.argsort(-dots_ref[qi])[:20].tolist())
        top20_overlaps.append(len(top_p & top_r))

    flat_p = dots_pred.ravel()
    flat_r = dots_ref.ravel()
    pear = pearson_r(flat_p, flat_r)
    spear = spearman_r(flat_p, flat_r)
    top20_mean = float(np.mean(top20_overlaps))

    metrics = {
        "ref_label": label,
        "num_chunks": D,
        "cosine_mean": round(float(np.mean(cos_list)), 6),
        "cosine_min": round(float(np.min(cos_list)), 6),
        "top256_recall": round(float(np.mean(rec256_list)), 6),
        "top64_recall": round(float(np.mean(rec64_list)), 6),
        "dot_pearson": round(pear, 6),
        "dot_spearman": round(spear, 6),
        "top20_overlap": round(top20_mean, 3),
    }
    print(f"[{label}] {json.dumps(metrics)}")
    return metrics


def check_contract(metrics: dict[str, Any]) -> None:
    assert metrics["cosine_mean"] >= 0.999, f"cosine_mean {metrics['cosine_mean']} < 0.999"
    assert metrics["cosine_min"] >= 0.995, f"cosine_min {metrics['cosine_min']} < 0.995"
    assert metrics["top256_recall"] >= 0.98, f"top256_recall {metrics['top256_recall']} < 0.98"
    assert metrics["top64_recall"] >= 0.99, f"top64_recall {metrics['top64_recall']} < 0.99"
    assert metrics["dot_pearson"] >= 0.9995, f"dot_pearson {metrics['dot_pearson']} < 0.9995"
    assert metrics["dot_spearman"] >= 0.9995, f"dot_spearman {metrics['dot_spearman']} < 0.9995"
    assert metrics["top20_overlap"] >= 19.5, f"top20_overlap {metrics['top20_overlap']} < 19.5"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, default=None)
    parser.add_argument("--vocab-tile-size", type=int, default=0, help="-1=Iter1 baseline, 0=auto Iter2 (2048)")
    parser.add_argument("--mlm-token-chunk", type=int, default=0)
    parser.add_argument("--precision-mode", type=int, default=0, help="0=BF16, 1=FP16, 2=FP8")
    parser.add_argument("--check-tokenizer", action="store_true")
    parser.add_argument("--pipelined", action="store_true")
    parser.add_argument("--cuda-graph", action="store_true")
    args = parser.parse_args()

    model_dir = resolve_sparse_model_dir(args.model_dir, repo_root=REPO_ROOT, required=False)
    ref_path = DOC_DIR / "ref_outputs_256.json"
    if model_dir is None or not ref_path.exists():
        print(f"[SKIP] Missing model_dir ({model_dir}) or frozen benchmark references ({ref_path}).")
        return

    chunks = [json.loads(line) for line in (DOC_DIR / "frozen_chunks_1024.jsonl").read_text().splitlines() if line.strip()]
    probes_b1 = json.loads((DOC_DIR / "frozen_probes_b1.json").read_text())
    queries = [json.loads(line) for line in (DOC_DIR / "frozen_queries_20.jsonl").read_text().splitlines() if line.strip()]
    refs = json.loads(ref_path.read_text())

    # Convert string keys in saved JSON back to int
    refs_bf16 = [{int(k): v for k, v in d.items()} for d in refs["chunks_256_bf16_topk256"]]
    refs_fp32 = [{int(k): v for k, v in d.items()} for d in refs["chunks_256_fp32_topk256"]]
    refs_b1 = [{int(k): v for k, v in d.items()} for d in refs["probes_b1_fp32_topk256"]]
    q_refs = [{int(k): v for k, v in d.items()} for d in refs["queries_20"]]

    eng = SparseCudaEngine(
        model_dir,
        max_batch_size=512,
        max_total_tokens=163840,
        precision_mode=args.precision_mode,
        vocab_tile_size=args.vocab_tile_size,
        mlm_token_chunk_size=args.mlm_token_chunk,
        enable_cuda_graph=args.cuda_graph,
    )
    print(f"Engine initialized: backend={eng.backend_name}, vocab={eng.vocab_size}, max_seqlen={eng.max_seqlen}")

    if args.check_tokenizer:
        verify_tokenizer_parity(eng, chunks, queries, model_dir)

    texts256 = [c["text"] for c in chunks[:256]]
    preds_256 = eng.encode_documents_batch(texts256, top_k_terms=256, pipelined=args.pipelined)

    m_bf16 = evaluate_against_ref(preds_256, refs_bf16, q_refs, "vs_PyTorch_BF16_batched")
    m_fp32 = evaluate_against_ref(preds_256, refs_fp32, q_refs, "vs_PyTorch_FP32_single")

    # Also test B=1 probes individually (each chunk must clear min-chunk cosine >= 0.995, recalls >= 0.98/0.99)
    b1_preds = [eng.encode_documents_batch([p["text"]], top_k_terms=256)[0] for p in probes_b1]
    for p, pred, ref in zip(probes_b1, b1_preds, refs_b1):
        cos = sparse_cosine(pred, ref)
        r256 = topk_recall(pred, ref, 256)
        r64 = topk_recall(pred, ref, 64)
        print(f"[B=1 L={p['actual_token_len']}] cosine={cos:.6f}, top256_rec={r256:.4f}, top64_rec={r64:.4f}")
        assert cos >= 0.995 and r256 >= 0.98 and r64 >= 0.99

    check_contract(m_fp32)
    # Note: PyTorch's own BF16 vs FP32 diverges by cos_mean=0.99894, cos_min=0.99557, spearman=0.99763.
    # For BF16 mode (precision_mode=0) we also verify high agreement vs BF16 reference.
    assert m_bf16["cosine_mean"] >= 0.9988, f"vs_bf16 cosine_mean {m_bf16['cosine_mean']}"
    assert m_bf16["cosine_min"] >= 0.9945, f"vs_bf16 cosine_min {m_bf16['cosine_min']}"
    assert m_bf16["top256_recall"] >= 0.98 and m_bf16["top64_recall"] >= 0.99
    assert m_bf16["dot_pearson"] >= 0.9995 and m_bf16["top20_overlap"] >= 19.5
    print("ALL NUMERICAL EQUIVALENCE CONTRACT CHECKS PASSED!")


if __name__ == "__main__":
    main()
