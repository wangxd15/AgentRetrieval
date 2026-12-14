"""Offline PyTorch sparse encoder reference baseline (`sprs_transformers.py`).

All runtime storage, snapshot indexing, and lexical/sparse retrieval live in TypeScript + C++17 N-API
under `agent/src/` and `native/`. Only `sprs_transformers.py` remains here for `[V3.1]` parity and
PyTorch baseline latency benchmarks (`native/sparse_cuda_engine/benchmarks/bench_pytorch_baseline.py`).
"""

from agent_retrieval.storage.sprs_transformers import TransformerSparseEncoder

__all__ = ["TransformerSparseEncoder"]
