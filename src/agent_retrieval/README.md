# `src/agent_retrieval` (Offline Research & Benchmark Utilities Only)

All **user-facing runtime, ingestion, snapshot indexing, retrieval, Entity-Wiki compilation, evaluation, and harness logic** now lives strictly in **TypeScript + C++17 Node-API** under `agent/src/` and `native/`. End users do **not** need Python.

The previously duplicated Python runtime packages (`daemon/`, `wiki/`, `compiler/`, `strategy/`, `judge/`, and Python Zvec/BM25/ARSPINV1/SQLite storage implementations) have been **deleted** after full TS parity was achieved.

Only the following offline research/benchmark utilities remain in Python:

- `benchmarks/` (`ar-normalize`): Academic benchmark dataset downloaders, HTML cleaners, and normalizers (`MuSiQue`, `LoCoMo`, `HERB`, `WixQA`, `LongMemEval`, `EnterpriseRAG-Bench`, `QASPER`, `MemoryAgentBench`).
- `contracts/` & `config/`: Pydantic schema and workspace configuration shared by `benchmarks/` and `sprs_transformers.py`.
- `storage/sprs_transformers.py`: HuggingFace/PyTorch OpenSearch sparse encoder reference implementation used solely by `native/sparse_cuda_engine/benchmarks/bench_pytorch_baseline.py` and `[V3.1]` parity checks.
