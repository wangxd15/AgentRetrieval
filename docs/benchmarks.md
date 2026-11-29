# Benchmarks & Evaluation Methodology

AgentRetrieval is evaluated using **one universal Dense-Free agent** running **OpenAI `gpt-6.1-terra`** (`--thinking-level medium`, `adaptive_hybrid` + `jev-1.14.0` `SORT_ONLY`, unseen split sampling `seed=20261127`) across **six public retrieval and long-horizon memory benchmarks**:
- **`512K` Full-Scale Enterprise Verification**: All `150` `dev` queries on `EnterpriseRAG-Bench` (`511,958` docs, `10.24x` scale).
- **`4 × 100` Unseen Split Generalization**: `100` unseen `holdout` / `holdout+test` queries each (`0` overlap with prior `dev` runs) across `LoCoMo`, `HERB`, `WixQA`, and `LongMemEval-S`.
- **`MuSiQue` Multi-Hop QA**: `80` `dev` queries (`2–4` hop bridging + unanswerable detection).

---

## 1. Headline Results vs. Open-Source & Closed SOTA (Official Metrics)

<p align="center">
  <img src="assets/benchmark_sota_comparison.svg" alt="AgentRetrieval vs Open-Source and Closed SOTA Baselines" width="100%"/>
</p>

| Benchmark | Eval Set | Official Metric | Ours (`Dense-Free`) | Open-Source Baselines (5+ Papers / Repos) | Closed / Paper Ref |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **[EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench)** | `n=150` (`512K` docs) | **Official Overall** ($\sum C_i P_i / N$) | **86.97** *(LLM `90.67%`, Gate-A `92.00%`)* | [PipesHub](https://github.com/pipeshub-ai/pipeshub-ai) `93.24` · [Onyx](https://github.com/onyx-dot-app/onyx) `72.40` | [Neurond AI](https://huggingface.co/spaces/onyx-dot-app/EnterpriseRAG-Bench-Leaderboard) `92.74` · codos.ai `92.64` · [HydraDB](https://hydradb.com) `88.70` · OpenAI File Search `61.03` |
| **[LoCoMo](https://arxiv.org/abs/2402.17753)** | `n=100` (`Unseen`) | **Cat 1–4 J-Score** | **95.65** *(All-5 `97.00%`, Cat-5 `100%`)* | [Linger](https://github.com/simplexai-labs/linger) `95.00` · [EverOS](https://github.com/EverMind-AI/EverOS) `94.61` · [Hindsight](https://github.com/vectorize-io/hindsight) `89.61` · [MemGPT/Letta](https://github.com/letta-ai/letta) `74.00` · [Mem0ᵍ](https://github.com/mem0ai/mem0) `68.40` | [Zep](https://arxiv.org/abs/2501.13956) `94.70` · [A-MEM](https://arxiv.org/abs/2502.12110) `48.40` *(Human `87.90`)* |
| **[HERB](https://arxiv.org/abs/2506.23139)** | `n=100` (`Unseen`) | **Content Quality** | **75.74** *(Gate-A `88.00%`, LLM `85.00%`)* | [HERB Benchmark](https://github.com/SalesforceAIResearch/HERB) *(GPT-4o ReAct All-Query `32.96`)* | Gemini-2.5-Flash Long-Ctx `76.55` · [CorpusMap Top](https://arxiv.org/abs/2609.37226) `69.97` · Oracle `66.90` · CM (`GPT-5.5`) `64.37` · Raw (`5.5`) `62.31` |
| **[WixQA](https://arxiv.org/abs/2505.08643)** | `n=100` (`Unseen`) | **LLM Judge / Factuality** | **87.00%** *(Exp `95.12%`, Sim `81.36%`)* | `BM25+GPT-4o` `83.0` (`Exp`) / `76.0` (`Sim`) · `BM25+Claude-3.7` `80.0` (`Exp`) / `74.0` (`Sim`) | `E5+GPT-4o` `85.0` (`Exp`) / `77.0` (`Sim`) · [CM (Sol)](https://arxiv.org/abs/2609.37226) `72.78` · CM (`5.5`) `70.68` · Raw (`5.5`) `67.51` *(`WixQA-79`)* |
| **[LongMemEval-S](https://arxiv.org/abs/2410.10813)** | `n=100` (`Unseen`) | **Overall Accuracy** | **88.00%** *(Macro `89.51%`, Disc `100%`)* | [Hindsight](https://github.com/vectorize-io/hindsight) `94.60%` · [Mem0](https://github.com/mem0ai/mem0) `94.40%` · [EverOS](https://github.com/EverMind-AI/EverOS) `94.00%` · [Mastra OM](https://github.com/mastra-ai/mastra) `84.23%` | [Zep](https://arxiv.org/abs/2501.13956) `90.20%` · Oracle GPT-4o `82.4%` · Full-Ctx GPT-4o `60.2%` |
| **[MuSiQue](https://arxiv.org/abs/2108.00573)** | `n=80` (`dev`) | **Answer F1** *(EM)* | **79.93** *(`70.97`, Disc `97.45%`)* | [LLM-Wiki](https://arxiv.org/abs/2605.25480) `73.90` *(`63.40`)* · [LightRAG](https://github.com/HKUDS/LightRAG) `65.90` *(`55.00`)* · [HippoRAG 2](https://github.com/OSU-NLP-Group/HippoRAG) `62.40` *(`51.40`)* · [GraphRAG](https://github.com/microsoft/graphrag) `58.20` *(`48.20`)* · [RAPTOR](https://github.com/parthsarthi03/raptor) `52.20` *(`44.20`)* | Agentic SAG2 `R@10 95.39%` *(vs Ours Disc `97.45%`)* |

> **Disclaimer (Reference Only — Non-Authoritative)**: Published baselines typically run on **full benchmark splits** or subset protocols (`WixQA-ExpertWritten` vs `WixQA-Simulated` vs 79-q multi-article `WixQA-79`, `HERB` Long-Context vs ReAct) **and use different reasoning/judge models** (e.g., `GPT-4.1-mini`, `GPT-4o`, `GPT-4o-mini`, `GPT-5.5`), whereas our evaluations run OpenAI **`gpt-6.1-terra`** on **random sampled subsets** (`n=150`, `n=100`, `n=80`). On `WixQA` (`41` ExpertWritten + `59` Simulated unseen queries), our **`87.00%`** (`95.12%` Exp / `81.36%` Sim) is **Binary LLM-as-a-Judge (`CORRECT`/`WRONG`)**, whereas `WixQA` (`arXiv:2505.08643`) & `CorpusMap` (`arXiv:2609.37226`) report **1–5 normalized continuous LLM Factuality (`0–100`)**; our strict internal engineering composite (`60%` atomic nugget coverage + `40%` JEV probability) is `68.79`. Because sample sizes, splits, rubrics, and underlying models differ, these scores are provided strictly for engineering reference rather than authoritative leaderboard claims.

See [references-and-acknowledgments.md](references-and-acknowledgments.md) for full paper citations, GitHub links, and external LoCoMo audit attributions (`dial481/locomo-audit`, `mem-eval-suite/LoCoMo_refined`).

---

## 2. Scaling & Unseen Category Breakdowns

### 2.1 `EnterpriseRAG-Bench`: `50K -> 512K` (`10.24x`) (`n=150 dev`)
- **Corpus Scale**: `50,000 -> 511,958` documents (`109,750 -> 1,109,912` chunks).
- **Stage-2 512K Unified (`n=150`)**: `Official Overall = 86.97` (vs. `50K`: `88.31`, `-1.34`), `Official LLM Correctness = 90.67%` (`136/150`), `Gate-A = 92.00%` (`138/150`), `Process Compliance = 100.0%` (`0` timeouts), `Document Recall@k = 92.90%`, `Abstention = 100%` (`6/6`).
- **Default-OFF `LocalWindow` Verification (`n=150`, same queries)**: Setting `disableLocalWindow: true` maintains `Gate-A = 92.00%` (`138/150`), improves `Discovered / Read Recall = 93.26% / 92.61%` (`+0.36 / +0.95 pp`), and eliminates `F3_PRUNED_EARLY` (`2 -> 0`) with `Official Overall = 85.20`; CNF `LocalWindow` remains retained as opt-in (`--enable-local-window`).

### 2.2 Unseen `100`-Query Breakdowns (`0` Overlap with `dev`)
- **LoCoMo (`n=100` unseen `holdout`, noise filtered via `dial481` & `LoCoMo_refined`)**: `cat_1` `90.91%`, `cat_2` `100%`, `cat_3` `100%`, `cat_4` `94.59%`, `cat_5_adversarial` `100%` (`Evidence Recall = 99.51%`).
- **HERB (`n=100`: `79 holdout + 21 test`)**: All 29 products; `Content Quality = 75.74`, `Gate-A = 88.00%`, `Official LLM = 85.00%`, `Atomic Nugget Recall = 87.77%`, `Compliance = 100%`.
- **WixQA (`n=100`: `73 holdout + 27 test`)**: Overall **Official LLM Judge = `87.00%`** (`Article Discovered Recall = 95.0%` / `Read Recall = 89.0%`); `wixqa_expertwritten` (`n=41`) achieves **`95.12%` Official LLM** (`Disc/Read Recall = 92.68% / 90.24%`, internal `Gate-A = 80.49%`, internal `Nugget+JEV = 77.30`); `wixqa_simulated` (`n=59`) achieves **`81.36%` Official LLM** (`Disc/Read Recall = 96.61% / 88.14%`, internal `Gate-A = 54.24%`, internal `Nugget+JEV = 62.87`). Overall internal `Gate-A = 65.00%`, `Nugget+JEV = 68.79`.
- **LongMemEval-S (`n=100` unseen `holdout`, `0-Wiki`)**: `single-session-assistant` `100%`, `single-session-user` `100%`, `multi-session` `88.46%`, `knowledge-update` `87.50%`, `single-session-preference` `83.33%`, `temporal-reasoning` `77.78%`, `abstention` `83.33%` (`Discovered Recall = 100%`, `Read Recall = 95.96%`).

### 2.3 Query-Time Latency (`Avg / P50 / P95 / P99`), Indexing Cost & Known Failure Modes

1. **Offline 512K Indexing Cost (Single Consumer RTX 4070 GPU + CPU)**:
   - On `EnterpriseRAG-Bench` (`511,958` docs / `1,109,912` chunks, `0` offline Wiki compilation): GPU Learned Sparse (`opensearch-neural-sparse-encoding-multilingual-v1`) completed `neural_sparse.zvec` (`1.75 GiB`, `255.17` avg nnz) in **`1.86 h`** (`165.7 chunks/s`), CPU `bm25.zvec` (`6.12 GiB`) took **`3.12 h`**, and `term_stats.sqlite` (`9.33 GiB`) took **`2.89 h`**.

2. **Query-Time Latency & Bottleneck Decomposition (`gpt-6.1-terra`, `concurrency=4`)**:

| Benchmark (`n`) | Offline Wiki | Avg | P50 | P95 | P99 | SearchDaemon (`BM25+Sparse+rg+JEV`) | Agent LLM + Read + Audit | Avg Tokens | Compliance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LoCoMo** (`n=100`, unseen) | Partitioned Entity Wiki | `19.10 s` | `16.38 s` | `33.18 s` | `40.04 s` | `4.7 s` (`24.8%`) | **`14.4 s` (`75.2%`)** | `83,160` | `100.0%` |
| **LongMemEval-S** (`n=100`, unseen) | `0` Wiki (raw corpus) | `23.26 s` | `20.36 s` | `37.56 s` | `57.13 s` | `7.4 s` (`31.7%`) | **`15.9 s` (`68.3%`)** | `81,204` | `97.0%` |
| **WixQA** (`n=100`, unseen) | Partitioned Entity Wiki | `27.66 s` | `26.73 s` | `41.67 s` | `50.36 s` | `5.7 s` (`20.5%`) | **`22.0 s` (`79.5%`)** | `95,280` | `99.0%` |
| **HERB** (`n=100`, unseen) | Partitioned Entity Wiki | `36.08 s` | `32.57 s` | `59.42 s` | `71.40 s` | `7.0 s` (`19.5%`) | **`29.1 s` (`80.5%`)** | `159,339` | `100.0%` |
| **EnterpriseRAG-512K** (`n=150`, `dev`) | `0` Wiki (`511,958` docs) | `95.34 s` | `74.16 s` | `220.74 s` | `274.50 s` | **`65.3 s` (`68.5%`)** | `30.0 s` (`31.5%`) | `133,104` | `100.0%` |

3. **Concrete Remaining Failure Cases (Why We Still Trail Specialized Dense/KG SOTA on Specific Slices)**:
   - *Engineering Jargon / Zero-Overlap Paraphrasing (`EnterpriseRAG-512K`)*: `qst_0267` (*"temporary scratch memory growth / slower attention implementation"* vs. source `"per-pool workspace watermark"` / `paged-attn kernel fallback`), `qst_0184` (*"isolated network"* vs. *"private hosting architecture review"*).
   - *Look-Alike Flag Collisions*: `qst_0207` misses `obs.route_tags_tool_calls` due to a similar streaming feature flag (`ff_obs_streaming`).
   - *Temporal & Fan-Out Bounds*: `LongMemEval-S` `temporal-reasoning` (`77.8%`) without an offline temporal KG, and `HERB` `40+` artifact queries bounded by the `96 KiB` read-byte budget.

---

## 3. Per-Benchmark Multi-Paper SOTA Comparisons

1. **EnterpriseRAG-Bench (`511,958` docs)** — Leaderboard & Cloud Baselines (`Overall Score`):
   - **PipesHub** (`93.24`, `OSS Dense+KG`) · **Neurond AI** (`92.74`, `Closed`) · **codos.ai** (`92.64`, `Closed`) · **HydraDB** (`88.70`, `Closed Graph`) · **AgentRetrieval (Ours, `n=150`)** (`86.97`, `OSS Dense-Free`) · **Onyx** (`72.40`, `OSS`) · **OpenAI File Search** (`61.03`, `Closed`) · **Azure AI Search** (`48.42`) · **Vertex AI Search** (`41.87`).
2. **LoCoMo (`Cat 1–4 J-Score`)**:
   - **AgentRetrieval (Ours, `n=100` unseen)** (`95.65`, `OSS Dense-Free`) · **Linger** (`95.00`, `OSS`) · **Zep** (`94.70`, `Closed`) · **EverOS** (`94.61`, `OSS`) · **Hindsight** (`89.61`, `OSS KG`) · **Human Ref** (`87.90`) · **MemGPT/Letta** (`74.00`, `OSS`) · **Mem0ᵍ** (`68.40`, `OSS`) · **A-MEM** (`48.40`, `OSS`).
3. **HERB (`Content Quality / Long-Context`)**:
   - **Gemini-2.5-Flash Long-Ctx** (`76.55`, `Closed LC`) · **AgentRetrieval (Ours, `n=100` unseen)** (`75.74`, `OSS Dense-Free`) · **CorpusMap Top** (`69.97`, `Closed`) · **Oracle Gold Docs** (`66.90`, `Ref`) · **CorpusMap GPT-5.5** (`64.37`, `Closed`) · **Raw Corpus GPT-5.5** (`62.31`, `Closed`) · **HERB GPT-4o ReAct All-Query Avg** (`32.96`, `OSS`).
4. **WixQA (`ExpertWritten` & `Simulated` Factuality vs `WixQA-79` Multi-Article Subset)**:
   - *`WixQA-ExpertWritten` (`Factuality` × 100 / Context Recall)*: **Ours (`n=41`) `95.12%` Binary LLM / `92.68%` Recall** vs. **E5+GPT-4o** (`85.00` / `81%`) · **BM25+GPT-4o** (`83.00` / `73%`) · **E5+Claude-3.7** (`82.00` / `81%`) · **BM25+Claude-3.7** (`80.00` / `73%`) · **BM25+Gemini-2.0-Flash** (`72.00` / `73%`).
   - *`WixQA-Simulated` (`Factuality` × 100 / Context Recall)*: **Ours (`n=59`) `81.36%` Binary LLM / `96.61%` Recall** vs. **E5+GPT-4o** (`77.00` / `67%`) · **BM25+GPT-4o** (`76.00` / `55%`) · **E5+Claude-3.7** (`77.00` / `67%`) · **BM25+Claude-3.7** (`74.00` / `55%`) · **BM25+Gemini-2.0-Flash** (`63.00` / `55%`).
   - *CorpusMap `WixQA-79`*: **CM (Sol)** (`72.78`) · **CM (Terra)** (`71.73`) · **CM (GPT-5.5)** (`70.68`) · **CM (Luna)** (`69.30`) · **Raw (GPT-5.5)** (`67.51`) · **Ours All-WixQA (`n=100` unseen)**: **`87.00%` Binary LLM** (`95.0%` Disc Recall; internal strict `Nugget+JEV = 68.79`).
5. **LongMemEval-S (`Overall Accuracy %`)**:
   - **Hindsight** (`94.60%`, `OSS KG`) · **Mem0** (`94.40%`, `OSS Dense`) · **EverOS** (`94.00%`, `OSS`) · **Zep** (`90.20%`, `Closed`) · **AgentRetrieval (Ours, `n=100` unseen)** (`88.00%`, `OSS Dense-Free`) · **Mastra Observational Memory** (`84.23%`, `OSS`) · **Oracle GPT-4o** (`82.40%`, `Ref`) · **Full-Context GPT-4o** (`60.20%`, `Closed`).
6. **MuSiQue (`LLM-Wiki` Table 1 `Answer F1 / EM` + `SAG2` Retrieval)**:
   - **AgentRetrieval (Ours, `n=80`)** (`79.93 F1 / 70.97 EM`, `Disc Recall 97.45%`) · **LLM-Wiki** (`73.90 F1 / 63.40 EM`) · **LightRAG** (`65.90 F1 / 55.00 EM`) · **HippoRAG 2** (`62.40 F1 / 51.40 EM`) · **Vanilla Dense RAG** (`61.10 F1 / 50.00 EM`) · **GraphRAG** (`58.20 F1 / 48.20 EM`) · **BM25 RAG** (`54.50 F1 / 44.20 EM`) · **RAPTOR** (`52.20 F1 / 44.20 EM`).

---

## 4. Dual-Track Evaluation & Reproducing Results

Every run outputs both **Track A (Official QA Quality)** and **Track B (Strict Engineering Gates: sandbox integrity, SHA-256 `ReadReceipt`s, zero leakage, and nugget completeness)**.

```bash
# 1. Verify runtime preflight, Node >= 22, schema version, and normalized manifests
cd agent && npm run preflight

# 2. Run unseen holdout evaluation (supports --split dev|holdout|test|holdout+test|all)
./scripts/with-node.sh node --experimental-strip-types scripts/run-benchmark-eval.ts \
  --mode agent \
  --benchmarks locomo \
  --split holdout \
  --max-queries 100 \
  --seed 20261127 \
  --lexical-profile adaptive_hybrid \
  --enable-jev-rerank

# 3. Recompute audited LoCoMo metrics (`dial481` + `LoCoMo_refined`) across splits
./scripts/with-node.sh node --experimental-strip-types scripts/recompute-locomo-audited-metrics.ts \
  --runs-dir ../var/runs/v11_r2_val100_locomo_terra

# 4. Run offline ratchet & gate checks on a recorded run directory
npm run ratchet:verify
```
