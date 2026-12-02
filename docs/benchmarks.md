# Full Benchmark Results, Latency Anatomy & Engine Evaluation (`v2.2.0`)

AgentRetrieval is evaluated using **one universal Dense-Free agent** running **`gpt-6.1-terra`** (`adaptive_hybrid` + `jev-1.14.0` `SORT_ONLY`, zero excluded or dropped queries) across **six public retrieval and long-horizon memory benchmarks**:
- **EnterpriseRAG-Bench**: `200` queries on the `512K` scale (`511,958` documents / `1,109,912` chunks)
- **LoCoMo**: `245` queries (`0` excluded, `LoCoMo_refined` + `dial481` community audit)
- **MuSiQue**: `250` queries on the `7,009`-doc LLM-Wiki aligned pool (`AR_SEARCH_ENGINE=auto` TS + N-API)
- **HERB**: `100` queries (`64%` unseen split across all `26` enterprise products)
- **WixQA**: `100` queries (`74%` unseen split: `50` `expertwritten` + `50` `simulated`)
- **LongMemEval**: `100` queries (`74%` unseen split, **`0-Wiki` pure raw retrieval**)

---

## 1. Headline Results vs. Open-Source & Commercial Baselines

<p align="center">
  <img src="assets/benchmark_sota_comparison.svg" alt="Accuracy vs. Open-Source and Commercial Baselines" width="100%"/>
</p>

| Benchmark | Eval Set | Official Metric | Ours (`v2.2.0`) | Secondary / Diagnostic Metrics | Open-Source & Commercial Baselines |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **[MuSiQue](https://arxiv.org/abs/2108.00573)** | `n=250` (`7,009`-doc pool) | **Answer F1** / `EM` | **`75.50`** / **`66.00`** | Judge PASS `83.60%` (`209/250`) · Support F1 `76.40` · Recall `96.57%` | `LLM-Wiki` `73.90 / 63.40` · `LightRAG` `65.90 / 55.00` · `HippoRAG 2` `62.40 / 51.40` · `GraphRAG` `58.20 / 48.20` · `RAPTOR` `52.20 / 44.20` |
| **[HERB](https://arxiv.org/abs/2506.23139)** | `n=100` (`64%` unseen) | **Content Quality** | **`77.14`** | Atomic Nugget Recall `91.05%` · Official LLM `87.00%` · Gate Pass `92.00%` | `Gemini` `76.55` · `CorpusMap Top` `69.97` · `Gold Oracle` `66.90` · `CM (5.5)` `64.37` · `Raw (5.5)` `62.31` |
| **[WixQA](https://arxiv.org/abs/2505.08643)** | `n=100` (`74%` unseen) | **CorpusMap Quality** | **`73.69`** | Official LLM `87.00%` (`expertwritten 96.0%`) · Recall `90.67%` | `CM (Sol)` `72.78` · `CM (Terra)` `71.73` · `CM (5.5)` `70.68` · `Raw (5.5)` `67.51` |
| **[LoCoMo](https://arxiv.org/abs/2402.17753)** | `n=245` (`0` excluded) | **Refined J-Score** / `All-5` | **`94.38`** / **`94.69%`** | Raw Unfiltered `93.26` / `93.88%` (`230/245`) · Recall `99.39%` | `Linger` `95.00` · `Zep` `94.70` · `EverOS` `94.61` · `Hindsight` `89.61` · `Human` `87.90` · `MemGPT` `74.00` |
| **[LongMemEval](https://arxiv.org/abs/2410.10813)** | `n=100` (`74%` unseen, `0-Wiki`) | **Overall Accuracy** | **`91.00%`** | Task Macro `89.68%` · Official LLM `89.00%` (`Macro 92.19%`) · EvDisc `99.79%` | `Hindsight` `94.60%` · `Mem0` `94.40%` · `EverOS` `94.00%` · `Zep` `90.20%` · `Raw-RAG` `89.93%` · `Mastra OM` `84.23%` |
| **[EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench)** | `n=200` (`512K` docs) | **Official Overall** ($\sum C_i P_i / N$) | **`85.71`** | Binary `88.50%` · Completeness `90.75%` · Abstention `100%` · Recall `96.36%` | `PipesHub` `93.24` · `Neurond` `92.74` · `codos.ai` `92.64` · `HydraDB` `88.70` · `Onyx` `72.40` · `OpenAI` `61.03` |

### Why Raw Retrieval Excels on LongMemEval (`91.00%`, `0-Wiki`)
With **zero compiled Entity Wiki pages**, AgentRetrieval discovers **`99.79%`** of required conversational evidence and scores **`91.00%`** overall accuracy (`Official LLM 89.00%`, `LLM Macro 92.19%`). This independently converges with **Raw-RAG** ([`arXiv:2610.30755`](https://arxiv.org/abs/2610.30755), `89.93%` without write-time graph mutations): lossless raw-source search plus focused reading matches or beats complex write-time memory pipelines, while optional Entity Wiki modules can be layered cleanly on demand without re-indexing raw chunks.

---

## 2. Longitudinal Comparison (`v1.1.0` -> `v2.2.0`): Tokens, Latency Percentiles & 3-Tier Bottlenecks

<p align="center">
  <img src="assets/v11_vs_v20_efficiency_speedup.svg" alt="AgentRetrieval v1.1.0 to v2.2.0 Token Efficiency and Runtime Speedup" width="100%"/>
</p>

| Benchmark (`n`) | `v1.1.0` Tokens | `v2.2.0` Tokens | Token Delta | `v2.2.0` Avg | `v2.2.0` `P50` | `v2.2.0` `P95` | `v2.2.0` `P99` |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **LoCoMo** (`245`) | `83,160` | **`72,415`** | **`-12.9%`** | `26.30s` | `21.67s` | `51.75s` | `74.42s` |
| **LongMemEval** (`100`) | `81,204` | **`68,474`** | **`-15.7%`** | `25.88s` | `22.57s` | `46.02s` | `56.39s` |
| **MuSiQue** (`250`) | `107,120` | **`73,856`** | **`-31.1%`** | `36.16s` | `26.66s` | `81.55s` | `115.93s` *(vs `93s` P95 `-12.3%`)* |
| **WixQA** (`100`) | `95,280` | **`94,879`** | `-0.4%` | `51.04s` | `42.71s` | `100.24s` | `122.92s` |
| **EnterpriseRAG 512K** (`200`) | `132,673` | **`117,508`** | **`-11.4%`** | `49.22s` | `34.22s` | `123.12s` *(vs `216s` `-43.0%`)* | `185.37s` *(vs `284s` `-34.7%`)* |
| **HERB** (`100`) | `159,338` | **`132,560`** | **`-16.8%`** | `52.20s` | `44.94s` | `98.61s` | `114.39s` |

### Three-Tier End-to-End Latency Attribution

| Benchmark (`n`) | Local-Only Call Mean | `SearchDaemon` + Remote JEV Avg (`%` Wall) | `avg_call_with_jev` | Upstream LLM + `read` + Audit Avg (`%` Wall) |
| :--- | :---: | :---: | :---: | :---: |
| **LoCoMo** (`245`) | **`5 ms`** | `2.05s` (`7.8%`) | `1,707 ms` | `24.25s` (`92.2%`) |
| **LongMemEval** (`100`) | **`18 ms`** | `3.68s` (`14.2%`) | `3,148 ms` | `22.20s` (`85.8%`) |
| **HERB** (`100`) | **`17 ms`** | `3.49s` (`6.7%`) | — | `48.71s` (`93.3%`) |
| **WixQA** (`100`) | `<20 ms` *(local tier)* | `3.48s` (`6.8%`) | `3,022 ms` | `47.57s` (`93.2%`) |
| **MuSiQue** (`250`) | `105–391 ms` *(TS full funnel)* | `3.41s` (`9.4%`) | `1,560 ms` | `32.76s` (`90.6%`) |
| **EnterpriseRAG 512K** (`200`) | `1.15 s` *(TS warm mean; `10.2–13.2 ms` N-API Top-50)* | `8.54s` (`17.4%`) | `5,339 ms` | `40.67s` (`82.6%`) |

<p align="center">
  <img src="assets/cross_system_cost_latency_comparison.svg" alt="User Experience: Token Cost and End-to-End Latency P95 and P99" width="100%"/>
</p>

---

## 3. In-Process TypeScript + `arspinv_napi.node` Parity & Speedup

Verified in `[V3.1]`–`[V3.5b]` of `agent/tests/` (`83/83` passing):

- **WordPiece + Safetensors `SparseQueryEncoder` (`[V3.1]`)**: `125/125` exact token IDs and `125/125` vectors matching Python (`load = 263.2 ms`, `0.594 ms/query`).
- **SAG2 + Expansion + Validation (`[V3.2]`)**: `125/125` exact (`0.225 ms/query`), `expand_terms` `12/12` exact, `validate_graph` parity OK.
- **EnterpriseRAG `512K` (`1,109,912` chunks) `arspinv_napi.node` (`[V3.3]`)**: `20/20` bit-identical Top-50 parity; N-API mean **`10.16–13.18 ms`** vs Python **`12.21–16.15 ms`**.
- **Full `multi_condition_search` Top-15 Parity (`[V3.4]`)**:
  - `MuSiQue` cold `open_snapshot`: **`271.4 ms`** (TS) vs `495.1 ms` (PY) (`neural_sparse`: `105.3 ms` vs `1,096.0 ms`, **`10.4x`**; `adaptive_hybrid`: `124.9 ms` vs `1,135.3 ms`, **`9.09x`**; `bm25_single`: `390.5 ms` vs `1,466.2 ms`, `3.75x`).
  - `LoCoMo` cold `open_snapshot`: **`132.3 ms`** (TS) vs `162.2 ms` (PY) (`adaptive_hybrid_rg`: `292.4 ms` vs `764.1 ms`, `2.61x`).
  - `EnterpriseRAG 512K` cold `open_snapshot`: **`19,478 ms`** (TS) vs `23,086 ms` (PY) (`erb_sparse`: `908.8 ms` vs `3,211.5 ms`, **`3.53x`**).

---

## 4. Zero-PyTorch Native Learned Sparse Engine (4 Platforms)

Implemented under [`native/sparse_cuda_engine/`](../native/sparse_cuda_engine/) (CUDA `sm_89`, Linux AVX2/F16C/INT8, macOS Metal FP16, and macOS Accelerate AMX) sharing a unified C ABI (`sparse_cuda_engine.h`). Full verified traces and judge outputs across all 6 benchmarks are published in [`docs/eval_artifacts/`](eval_artifacts/README.md).

<p align="center">
  <img src="assets/v21_sparse_engine_benchmarks.svg" alt="Zero-PyTorch Learned Sparse Engine Benchmarks" width="100%"/>
</p>

### Standardized `512`-Token Chunk Summary Across All 4 Platforms

| Platform & Hardware | Backend Mode | Single `512`-Token Chunk | Batched Amortized (`512`-Tok) | Memory Footprint | Speedup vs. PyTorch |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Linux GPU** (`RTX 4070 SUPER`, `sm_89`) | CUDA `FP16` / `BF16` | **`3.65 ms`** *(E2E `5.13 ms`)* | **`3.2 ms / chunk`** (`158.4K tok/s`) | **`636 MiB`** VRAM | **`6.1x`** single · **`3.5x`** batch |
| **macOS GPU** (`Apple M4 Max`, `64 GB`) | Metal `FP16` Native | **`34.56 ms`** | **`19.0 ms / chunk`** (`27.0K tok/s`) | **`492 MB`** Unified | **`3.6x`** vs CPU · **`2.6x`** vs MPS |
| **macOS CPU** (`Apple M4 Max`) | Accelerate `AMX` | **`125.14 ms`** | **`76.6 ms / chunk`** (`6.7K tok/s`) | **`779 MB`** Unified | **`2.3x`** batch vs CPU |
| **Linux CPU** (`i7-8700K`, `AVX2`) | `INT8` Native | **`435.97 ms`** | **`316.7 ms / chunk`** (`1.6K tok/s`) | **`427 MiB`** RSS | **`2.1x`** single · **`6.5x`** batch |

- Batched amortized latency is normalized to one `512`-token chunk (`512 ÷ measured tok/s`). Encoding a **~5,000-token article** (`10 × 512`-token chunks) completes in **~32 ms** (RTX 4070 SUPER), **~190 ms** (M4 Max Metal GPU), **~0.77 s** (M4 Max CPU), or **~3.2 s** (`i7-8700K` CPU).

### A. Linux NVIDIA `RTX 4070 SUPER 12GB` (`sm_89`) & Intel `i7-8700K` (`AVX2/F16C`)

| Workload / Precision | Native CUDA Kernel | Native CUDA E2E | PyTorch CUDA FP16 | Speedup (Kernel / E2E) | Memory (`Native` vs `PyTorch`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `B=1`, `L=64` | **`1.419 ms`** | **`1.760 ms`** | `24.102 ms` | **`17.0x` / `13.7x`** | **`636.21 MiB`** flat VRAM (OOM-free) |
| `B=1`, `L=256` | **`2.168 ms`** | **`2.940 ms`** | `18.444 ms` | **`8.5x` / `6.3x`** | `636.21 MiB` |
| `B=1`, `L=512` | **`3.646 ms`** | **`5.132 ms`** | `22.270 ms` | **`6.1x` / `4.3x`** | `636.21 MiB` |
| Batched (`B=8` .. `B=512`) | — | **`592.86` .. `578.57 chunks/s`** (`158.4K tok/s` @ `B=512`) | `163.77–183.24 chunks/s` (OOM @ `1024`) | **`3.2x–3.6x`** | `PyTorch` crashes OOM at `B=1024` |
| Linux CPU (`i7-8700K`, `L=64/256/512`) | `INT8-U7`: **`49.69 / 194.96 / 435.97 ms`** | **`7.42 chunks/s`** (`1.6K tok/s`, `B=8`) | `164.86 / 484.89 / 923.28 ms` (`1.21 chunks/s` `B=32` / `1.14` `B=8`) | **`2.1x–3.3x`** (`6.49x` `tok/s`) | **`426.90 MiB`** RSS vs **`3,285.38 MiB`** |

### B. macOS Apple `M4 Max` (`16 cores, 64 GB Unified Memory, macOS 27.2.1`)

| Workload | `Metal_MPS_FP16_Native` | `Cpp_Accelerate_AMX` | `PyTorch_MPS_FP16` | `PyTorch_CPU_FP32` | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `B=1`, `L~64` | **`6.81 ms`** (`5.27x`) | `25.51 ms` (`1.41x`) | — | `35.87 ms` | Metal: `492.0 MB` unified (`320.6 + 171.4 MB`) |
| `B=1`, `L~254` | **`16.02 ms`** (`4.23x`) | `59.51 ms` (`1.14x`) | — | `67.75 ms` | Cosine parity: Metal `0.999937`, AMX `1.000000` |
| `B=1`, `L~506` | **`34.56 ms`** (`3.59x`) | `125.14 ms` | — | `123.92 ms` | Zero Python/PyTorch dependency |
| `B=64` varlen | **`290.00 ms`** (`220.7 chunks/s`, `27.0K tok/s`) | `1,171.73 ms` (`54.6 chunks/s`, `6.7K tok/s`) | `753.57 ms` (`84.9 chunks/s`, `10.4K tok/s`) | `2,632.57 ms` (`24.3 chunks/s`, `3.0K tok/s`) | **`9.08x`** vs PyTorch CPU, **`2.60x`** vs PyTorch MPS |
| `B=256` varlen | **`1,484.50 ms`** (`172.4 chunks/s`, `21.1K tok/s`) | — | Crashes (`naive MPS`) | — | AMX RAM: `778.8 MB` (`638.8 + 140.0 MB`) |

---

## 5. Reproduction Commands

```bash
# 1. Regenerate all 4 SVG charts
python3 scripts/generate_benchmark_charts.py

# 2. Verify all 83 TypeScript tests (including [Evolution-1..6] & [V3.1..V3.5b])
cd agent && AR_VAR_DIR=/path/to/var npm test

# 3. Inspect real unfiltered failure taxonomy across the published 6-benchmark trace bundle
cd agent && ./scripts/with-node.sh node --experimental-strip-types \
  scripts/evolve-harness.ts --mode analyze-only \
  --run-roots ../docs/eval_artifacts --out-dir ../var/evo_out

# 4. Reproduce non-destructive LoCoMo audit metrics (94.38 J-Score / 94.69% All-5)
cat ../docs/eval_artifacts/locomo/locomo_audited_summary.json
```
