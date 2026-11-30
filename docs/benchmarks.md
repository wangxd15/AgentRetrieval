# Benchmarks & Evaluation Methodology (`v1.1.0` -> `v2.1.0`)

AgentRetrieval is evaluated using **one universal Dense-Free agent** running **OpenAI `gpt-6.1-terra`** (`--thinking-level medium`, `adaptive_hybrid` + `jev-1.14.0` `SORT_ONLY`, deterministic unseen sampling `seed=20261127`) across **six public retrieval and long-horizon memory benchmarks**:
- **Apples-to-Apples `630Q` Regression Suite** (`v1.1.0` vs `v1.2.0 / v2.0.0`): Same `150` `EnterpriseRAG-512K`, `4 × 100` unseen (`LoCoMo`, `HERB`, `WixQA`, `LongMemEval-S`), and `80` `MuSiQue dev` queries.
- **Expanded `950Q` Validation Suite** (`v1.2.0 / v2.0.0`, zero extra offline Wiki builds): **`200`** `EnterpriseRAG-512K` (`511,958` docs / `1,109,912` chunks) + **`150` each** across `LoCoMo`, `HERB`, `WixQA`, `LongMemEval-S`, and `MuSiQue` (with `MuSiQue` run live on `AR_SEARCH_ENGINE=ts`).

---

## 1. Headline `950Q` Results vs. Open-Source & Closed SOTA

<p align="center">
  <img src="assets/benchmark_sota_comparison.svg" alt="AgentRetrieval vs Open-Source and Closed SOTA Baselines" width="100%"/>
</p>

| Benchmark | Eval Set | Official Metric | Ours (`950Q`, `Dense-Free`) | Open-Source Baselines (5+ Papers / Repos) | Closed / Paper Ref |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **[EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench)** | `n=200` (`512K` docs) | **Official Overall** ($\sum C_i P_i / N$) | **83.28** *(OffLLM `87.50%`, Pass `89.00%`, Rec `93.92%`)* | [PipesHub](https://github.com/pipeshub-ai/pipeshub-ai) `93.24` · [Onyx](https://github.com/onyx-dot-app/onyx) `72.40` | [Neurond AI](https://huggingface.co/spaces/onyx-dot-app/EnterpriseRAG-Bench-Leaderboard) `92.74` · codos.ai `92.64` · [HydraDB](https://hydradb.com) `88.70` · OpenAI File Search `61.03` |
| **[LoCoMo](https://arxiv.org/abs/2402.17753)** | `n=150` -> `146` *(refined)* | **Cat 1–4 J-Score** | **89.11** *(All-5 `91.10%`, `dial481` `88.24`, Rec `98.24%`)* | [Linger](https://github.com/simplexai-labs/linger) `95.00` · [EverOS](https://github.com/EverMind-AI/EverOS) `94.61` · [Hindsight](https://github.com/vectorize-io/hindsight) `89.61` · [MemGPT/Letta](https://github.com/letta-ai/letta) `74.00` · [Mem0ᵍ](https://github.com/mem0ai/mem0) `68.40` | [Zep](https://arxiv.org/abs/2501.13956) `94.70` · [A-MEM](https://arxiv.org/abs/2502.12110) `48.40` *(Human `87.90`)* |
| **[HERB](https://arxiv.org/abs/2506.23139)** | `n=150` (`Unseen`) | **Content Quality** | **77.36** *(Pass `90.67%`, OffLLM `84.67%`, Nugget `90.31%`)* | [HERB Benchmark](https://github.com/SalesforceAIResearch/HERB) *(GPT-4o ReAct All-Query `32.96`)* | Gemini-2.5-Flash Long-Ctx `76.55` · [CorpusMap Top](https://arxiv.org/abs/2609.37226) `69.97` · Oracle `66.90` · CM (`GPT-5.5`) `64.37` · Raw (`5.5`) `62.31` |
| **[WixQA](https://arxiv.org/abs/2505.08643)** | `n=150` (`Unseen`) | **LLM Judge / Factuality** | **89.33%** *(Exp `95.77%`, Sim `83.54%`, Comp `71.68`)* | `BM25+GPT-4o` `83.0` (`Exp`) / `76.0` (`Sim`) · `BM25+Claude-3.7` `80.0` / `74.0` | `E5+GPT-4o` `85.0` (`Exp`) / `77.0` (`Sim`) · [CM (Sol)](https://arxiv.org/abs/2609.37226) `72.78` · CM (`5.5`) `70.68` · Raw (`5.5`) `67.51` *(`WixQA-79`)* |
| **[LongMemEval-S](https://arxiv.org/abs/2410.10813)** | `n=150` (`Unseen`) | **Overall Accuracy** | **88.00%** *(Pass `86.67%`, OffLLM `84.67%`, Disc `100%`)* | [Hindsight](https://github.com/vectorize-io/hindsight) `94.60%` · [Mem0](https://github.com/mem0ai/mem0) `94.40%` · [EverOS](https://github.com/EverMind-AI/EverOS) `94.00%` · [Mastra OM](https://github.com/mastra-ai/mastra) `84.23%` | [Zep](https://arxiv.org/abs/2501.13956) `90.20%` · Oracle GPT-4o `82.4%` · Full-Ctx GPT-4o `60.2%` |
| **[MuSiQue](https://arxiv.org/abs/2108.00573)** | `n=150` (`dev`, TS Engine) | **Answer F1** *(EM / Acc)* | **71.40** *(`60.83` / `82.00%`, Rec `96.46%`)* | [LLM-Wiki](https://arxiv.org/abs/2605.25480) `73.90` *(`63.40`)* · [LightRAG](https://github.com/HKUDS/LightRAG) `65.90` *(`55.00`)* · [HippoRAG 2](https://github.com/OSU-NLP-Group/HippoRAG) `62.40` · [GraphRAG](https://github.com/microsoft/graphrag) `58.20` · [RAPTOR](https://github.com/parthsarthi03/raptor) `52.20` | `80Q dev` slice: `77.35 F1 / 69.35 EM / 86.25% Acc` (`SupF1 75.01`) |

> **Disclaimer (Reference Only — Non-Authoritative)**: Published baselines typically run on **full benchmark splits** or subset protocols **and use different reasoning/judge models** (`GPT-4.1-mini`, `GPT-4o`, `GPT-4o-mini`, `GPT-5.5`), whereas our evaluations run OpenAI **`gpt-6.1-terra`** on **random sampled subsets (`n=200` on EnterpriseRAG-512K, `n=150` each on the other 5)**. On `WixQA` (`71` ExpertWritten + `79` Simulated unseen queries), **`89.33%`** (`95.77%` Exp / `83.54%` Sim) is **Binary LLM-as-a-Judge (`CORRECT`/`WRONG`)**, whereas `WixQA` (`arXiv:2505.08643`) & `CorpusMap` (`arXiv:2609.37226`) report **1–5 normalized continuous LLM Factuality (`0–100`)**; our internal engineering composite (`60%` atomic nugget coverage + `40%` JEV probability) is `71.68`.

---

## 2. Exact `v1.1.0` vs. `v1.2.0 / v2.0.0` Apples-to-Apples (`630Q`)

<p align="center">
  <img src="assets/v11_vs_v20_efficiency_speedup.svg" alt="AgentRetrieval v1.1.0 to v2.0.0 Token Efficiency and Runtime Speedup" width="100%"/>
</p>

| Benchmark (`630Q` Slice) | `n` | Official Metric | `v1.1.0` | `v1.2.0 / v2.0.0` | Pass Rate (`v1.1 -> v2.0`) | Avg Tokens (`v1.1 -> v2.0`) | Speedup (`v1.1 -> v1.2/v2.0`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **EnterpriseRAG-512K** | `150` | Official Overall | `86.97` | `82.70` *(OffLLM `87.33`)* | `92.00% -> 88.67%` | `132,673 -> 88,429` (**`-33.3%`**) | Daemon **`65.3s -> 13.54s` (`4.82x`)**, Wall `95.3s -> 63.5s` |
| **LoCoMo** *(refined)* | `100` | Cat 1–4 J-Score | `95.65` | `91.30` *(OffLLM `92.75`)* | `97.00% -> 94.00%` | `83,160 -> 62,190` (**`-25.2%`**) | `24.47x` TS cold startup |
| **HERB** | `100` | Content Quality | `75.74` | **`76.69`** (`+0.95`) | `88.00% -> 91.00%` (**`+3.0pp`**) | `159,338 -> 113,705` (**`-28.6%`**) | Search `7.0s -> 6.54s` |
| **WixQA** | `100` | CorpusMap Quality | `68.79` | **`71.88`** (`+3.09`) | `65.00% -> 72.00%` (**`+7.0pp`**) | `95,280 -> 76,664` (**`-19.5%`**) | OffLLM `87.0 -> 86.0` |
| **LongMemEval-S** | `100` | Official Acc | `88.00` | `87.00` | `85.00% -> 86.00%` (**`+1.0pp`**) | `81,204 -> 60,121` (**`-26.0%`**) | Search `7.4s -> 6.28s` (**`-15.1%`**) |
| **MuSiQue** *(on TS `v2.0.0`)* | `80` | Answer F1 *(EM)* | `79.93` | `77.35` (`69.35`) | `87.50% -> 86.25%` | `107,120 -> 75,823` (**`-29.2%`**) | **`5.36x`** startup, **`5.74x`** steady search (`3.52s`/q) |

---

## 3. Detailed `950Q` Sub-Metrics & Audit Tracks

### 3.1 `EnterpriseRAG-Bench` (`511,958` docs / `1,109,912` chunks, `n=200 dev`)
- `Official Overall = 83.28`, `Official LLM Correctness = 87.50%`, `Gate-A Pass = 89.00%` (`178/200`), `Process Compliance = 100.0%` (`0` compaction evidence drops), `Document Recall@k = 93.92%` (`Read Recall = 88.55%`), `Abstention = 100.0%`.
- *Default-OFF `LocalWindow` Ablation*: Keeping `disableLocalWindow: true` in `PRODUCTION_AUTONOMOUS_CONFIG` removes premature pruning (`F3_PRUNED_EARLY: 2 -> 0`) and lifts recall (`93.26% / 92.61%` on `150Q`), while retaining CNF `LocalWindow` as an opt-in module (`--enable-local-window`).

### 3.2 `LoCoMo` Community-Audited Breakdown (`n=150` unseen `holdout`)

All `3` `dial481` noisy/mis-keyed questions and all `4` `LoCoMo_refined`-dropped/relabeled Cat 1–4 items in the `150Q` set occurred inside the newly added `+50` queries, explaining why raw unfiltered scoring appears lower than `LoCoMo_refined`:

| Audit Track (`n=150` Run) | Evaluated `n` | Cat 1–4 J-Score | Official LLM Cat 1–4 | Cat 5 Abstention | All-5 Overall | `100Q` Slice All-5 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw Unfiltered** | `150` | `85.71` | `86.67` | `95.56%` | `88.67%` | `92.00%` |
| **`dial481/locomo-audit` (`99` excluded)** | `147` | `88.24` | `89.22` | `95.56%` | `90.48%` | `94.00%` |
| **`mem-eval-suite/LoCoMo_refined`** | **`146`** | **`89.11`** | **`89.11`** | **`95.56%`** | **`91.10%`** | **`94.00%`** (`91.30` Cat 1–4) |

### 3.3 `HERB`, `WixQA`, `LongMemEval-S` & `MuSiQue` (`n=150` each)
- **HERB (`n=150`)**: `Content Quality = 77.36`, `Gate-A = 90.67%`, `Official LLM = 84.67%`, `Atomic Nugget Recall = 90.31%`, `Artifact Discovered Recall = 57.13%` (`Read = 40.47%`), `Compliance = 100.0%`. Outperforms `Gemini-2.5-Flash Long-Ctx` (`76.55`) and `CorpusMap Top` (`69.97`).
- **WixQA (`n=150`: `71` ExpertWritten + `79` Simulated)**: Overall **`Official LLM Judge = 89.33%`**, `CorpusMap Quality = 71.68`, `Discovered/Read Recall = 91.67% / 85.11%`, `Compliance = 100.0%`.
  - `wixqa_expertwritten` (`n=71`): **`95.77%` Official LLM** (`CorpusMap Quality = 73.89`, `Disc/Read = 95.07% / 87.56%`).
  - `wixqa_simulated` (`n=79`): **`83.54%` Official LLM** (`CorpusMap Quality = 69.69`, `Disc/Read = 88.61% / 82.91%`).
  - `multi_article_79` subset (`n=24`): **`95.83%` Official LLM** (`CorpusMap Quality = 64.75`).
- **LongMemEval-S (`n=150`, `0-Wiki`)**: `Overall Acc = 88.00%` (`Task Macro Avg = 87.13%`, `OffLLM = 84.67%`, `Gate-A = 86.67%`, `Discovered/Read Recall = 100.0% / 96.93%`):
  - `single-session-assistant` `100.0%` (`n=14`), `single-session-user` `100.0%` (`n=21`), `knowledge-update` `91.30%` (`n=23`), `temporal-reasoning` `86.05%` (`n=43`), `multi-session` `82.93%` (`n=41`), `single-session-preference` `62.50%` (`n=8`), `abstention` `80.00%`.
- **MuSiQue (`n=150` live on `AR_SEARCH_ENGINE=ts`)**: Unifying inline/KWIC previews to `512` chars + `pre-abstention-unread-top5` guard + abstention-aware Layer 2c lifted full `150Q` from pre-fix `76.00% -> 82.00%` Judge Acc (`+6.0 pp`), **`Answer F1 62.90 -> 71.40` (`+8.5 pt`)**, `EM = 60.83`, `Support F1 = 72.97`, `Discovered Recall = 96.46%`, `Compliance = 100.0%` (with `80Q dev` slice at `77.35 F1 / 69.35 EM / 86.25% Acc`: `2-hop 79.86 F1`, `3-hop 77.00 F1`, `4-hop 70.00 F1`, `unanswerable 94.44%`).

---

## 4. `950Q` Latency Decomposition & `v2.0.0` / `v2.1.0` Engine Benchmarks

### 4.1 End-to-End Query Latency (`Avg / P50 / P95 / P99`)

| Benchmark (`n`) | Offline Wiki | Avg | P50 | P95 | P99 | SearchDaemon (`BM25+Sparse+rg+JEV`) | Agent LLM + Read + Audit | Avg Tokens | Compliance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MuSiQue** (`n=150`, TS) | `0` Wiki | `40.2 s` | `35.2 s` | `85.4 s` | `114.4 s` | **`3.50 s` (`8.7%`)** | `36.7 s` (`91.3%`) | `75,095` | `100.0%` |
| **LoCoMo** (`n=150`) | Partitioned Entity Wiki | `38.7 s` | `29.8 s` | `77.7 s` | `126.6 s` | `4.94 s` (`12.8%`) | `33.7 s` (`87.2%`) | `65,437` | `100.0%` |
| **LongMemEval-S** (`n=150`) | `0` Wiki | `40.3 s` | `34.2 s` | `85.7 s` | `125.2 s` | `6.44 s` (`16.0%`) | `33.9 s` (`84.0%`) | `60,157` | `98.7%` |
| **WixQA** (`n=150`) | Partitioned Entity Wiki | `61.3 s` | `61.2 s` | `102.4 s` | `127.5 s` | `6.36 s` (`10.4%`) | `55.0 s` (`89.6%`) | `79,715` | `100.0%` |
| **HERB** (`n=150`) | Partitioned Entity Wiki | `70.0 s` | `64.0 s` | `120.8 s` | `144.3 s` | `6.60 s` (`9.4%`) | `63.4 s` (`90.6%`) | `110,704` | `100.0%` |
| **EnterpriseRAG-512K** (`n=200`) | `0` Wiki (`1.11M` chunks) | `58.4 s` | `44.2 s` | `129.2 s` | `218.2 s` | **`13.42 s` (`23.0%`)** | `45.0 s` (`77.0%`) | `84,504` | `100.0%` |

- Across all `950` queries, **zero `bridge_evidence_dropped_in_compaction` events** occurred.
- Remaining misses concentrate on zero-lexical-overlap engineering jargon (`qst_0267` *"temporary scratch memory growth"* vs *"per-pool workspace watermark"*), look-alike feature flags (`qst_0207`), `LongMemEval-S` ambiguous preference/temporal phrasing, and `40+` Slack/PR fan-out on `HERB`.

### 4.2 `v2.0.0` Native TS vs. Python Daemon & `v2.1.0` Zero-PyTorch Sparse Engine

<p align="center">
  <img src="assets/v21_sparse_engine_benchmarks.svg" alt="AgentRetrieval v2.1.0 Zero-PyTorch Learned Sparse Inference Engine Benchmarks" width="100%"/>
</p>

- **`v2.0.0` `TsSearchEngine` + `arspinv_napi.node` vs. Python `search_daemon.py`**:
  - *Cold Startup + `open_snapshot(preload_sparse=true)`*: MuSiQue `1,459 ms` vs `7,819 ms` (**`5.36x`**), LoCoMo `309 ms` vs `7,561 ms` (**`24.47x`**), EnterpriseRAG-512K `23.64 s` vs `27.97 s` (**`1.18x`**; reads 9.2 GiB `spatial.sqlite` sequentially).
  - *Steady-State Warm Search (`enable_sag2=true, jev=false`)*: MuSiQue `78.0 ms` vs `447.6 ms` (**`5.74x`**), LoCoMo `75.0 ms` vs `154.4 ms` (**`2.06x`**), 512K `ARSPINV1` Top-50 **`10.88 ms`**, `multi_condition_search` **`1.24x`** mean speedup, `100%` Top-15 exact parity.
- **`v2.1.0` Zero-PyTorch C++/CUDA (`sm_89`, RTX 4070 SUPER) & AVX2 CPU Engine (`opensearch-neural-sparse-encoding-multilingual-v1`)**:
  - *CUDA `FP16` Single-Sample (`B=1`, `L=64/256/512`)*: GPU `1.41 / 2.18 / 3.80 ms` (`47.1%–63.8%` SOL, **`6.1x–17.0x`** vs PyTorch GPU FP32 `22.3–24.1 ms`); E2E **`1.83 / 3.44 / 5.64 ms`** (**`4.3x–13.7x`**).
  - *CUDA `FP16` Batched (`B=8..512`, `L=306` real chunks)*: **`575–751 chunks/s` GPU / `533–582 chunks/s` E2E** (`76.3%–76.6%` SOL, **`3.0x–3.5x`** vs PyTorch), flat **`631.58 MiB`** VRAM (`9.6x–15.5x` lower than PyTorch `6.1–9.9 GiB`), runs `B=1024` cleanly (PyTorch OOM), with strict FP32 parity (`cos_mean=0.99989, dot_spearman=0.999754, top20_overlap=19.95/20`).
  - *Linux CPU (`i7-8700K`, `AVX2/FMA/F16C`)*: `FP16+F16C` **`2.19x`** faster at `B=32` (`503.8 MiB` RSS vs `3,285 MiB` = `6.52x` less, `cos_mean=0.99997`); `A13W8` **`3.74x`** (`426.4 MiB`, `top20=19.70/20`); `INT8-U7` up to **`6.49x`** at `B=8` (`426.9 MiB` RSS).

### 4.3 Cross-System Cumulative Tokens, `P50 / P95 / P99` Latency & Universal Agent Trade-Offs

<p align="center">
  <img src="assets/cross_system_cost_latency_comparison.svg" alt="Cross-System Cumulative Tokens and P50 P95 P99 Tail Latency Comparison" width="100%"/>
</p>

> **Engineering & Scope Notes (`"—"` = Unreported)**: Across `52` memory-agent systems surveyed (`arXiv:2608.15008`), 100% report accuracy while only **21%** report any efficiency metric, and very few disclose `P95`/`P99` tail latency or cumulative pipeline tokens. Published systems differ in hardware, LLM backbones (`GPT-4.1-mini`, `GPT-4o`, `GPT-5.5`, vs. our `gpt-6.1-terra`), API endpoints, and query subsets. Furthermore, pre-compiled fast-path memory stores amortize heavy offline LLM ingestion (`EverMemOS` `942K` tokens/conversation, `≈60x` raw text; `CorpusMap` up to `$4,732` offline build), whereas AgentRetrieval executes online multi-step verification with `0` offline Wiki on large/raw-text corpora (`EnterpriseRAG-512K`, `MuSiQue`, `LongMemEval-S`).

| System / Paper | Benchmark | Cumulative Query Tokens | Offline Build Cost | Avg / P50 Latency | P95 | P99 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **AgentRetrieval `v2.0 TS` (Ours)** | `MuSiQue` (`n=150`) | **`75.1K`** *(`-29.9%` vs `v1.1`)* | `0` LLM Wiki | `40.2s` / `35.2s` *(`3.5s` Daemon)* | `85.4s` | `114.4s` |
| **PRISMA** (`arXiv:2601.05465`) | `MuSiQue` | — | `0` Graph | `20.8s` *(3-stage)* / — | — | — |
| **LLM-Wiki** / **HippoRAG 2** / **RAPTOR** / **LightRAG** | `MuSiQue` | — | Graph / Tree | `27.1s` / `38.2s` / `40.2s` / `51.3s` | — | — |
| **ReadAgent** / **JERR** (`EMNLP'25`) | `MuSiQue LR` | `80.0K` / `44.3K–98.5K` | `—` / Graph | — | — | — |
| **AgentRetrieval `v1.2` (Ours)** | `EnterpriseRAG-512K` | **`84.5K`** *(`-36.3%` vs `v1.1`)* | `0` LLM Wiki | `58.4s` / `44.2s` *(`13.4s` Daemon)* | **`129.2s`** *(`-41.5%`)* | `218.2s` |
| **CorpusMap (`GPT-5.5`)** | `EnterpriseRAG` / `WixQA` / `HERB` | `88.1K` / `74.5K` / `494.7K` | Up to `$4,732` *(or GLiNER)* | — | — | — |
| **AgentRetrieval `v1.2` (Ours)** | `HERB` / `WixQA` (`n=150`) | **`110.7K`** / `79.7K` | Partitioned Entity Wiki | `64.0s` / `61.2s` *(P50)* | `120.8s` / `102.4s` | `144.3s` / `127.5s` |
| **AgentRetrieval `v1.2` (Ours)** | `LoCoMo` (`n=150`) | `65.4K` *(`-21.3%` vs `v1.1`)* | Partitioned Entity Wiki | `38.7s` / `29.8s` *(`4.9s` Daemon)* | `77.7s` | `126.6s` |
| **EverOS** *(Agentic / EverMemOS)* | `LoCoMo` | `—` *(Final `6.7K`)* | `942K / conv` *(`~60x` raw)* | `—` / `6.7s` *(Retr-Only `4–15s`)* | — | — |
| **Linger** | `LoCoMo` | — | Multi-Page Wiki Update | — | — | — |
| **Mem0** / **ContextFact-E** / **LangMem** | `LoCoMo` | `—` *(Mem0 Final `7.0K`)* | Offline Mem Extraction | `0.71s` / `1.45s` / `18.0s` *(P50)* | `1.44s` / `1.90s` / `59.8s` | — |

- **Local Retrieval vs. Third-Party API Headroom (Amdahl's Law)**: Pure local retrieval (`75–78 ms` on MuSiQue/LoCoMo, `1.13 s` on `512K`) and total `SearchDaemon` execution including remote JEV reranking (`8.7%–23.0%` of E2E across all 6 benchmarks) confirm that local data processing is no longer the bottleneck—**`77.0%–91.3%` of wall-clock and `P95/P99` tail latency stems from multi-turn upstream LLM generation and third-party API latency** (`~8–11s/turn` during `950Q` runs). Normalized to `v1.1.0`'s faster `~3.8s/turn` API baseline, `512K` E2E drops **`-70.5%` (`86.1s -> 25.4s`, `3.38×`)**, showing clear headroom for sharper `P95`/`P99` reductions with faster direct APIs or local LLM + local rerankers.
- **Universal Agent Core vs. Domain-Specific Skills**: Different benchmarks expose distinct failure modes (over-cautious false abstention despite high retrieval recall, 3–4 hop bridge drop-off, `40+`-artifact enumeration limits). Rather than over-specializing prompts per dataset, we keep one universal retrieval core (`AGENTS.md`) achieving near-SOTA results across all 6 benchmarks, while recommending modular task **Skills** + tiered latency routing (`Fast Path -> Adaptive Path -> Deep Agent`) for production Pareto optimality.

---

## 5. Dual-Track Evaluation & Reproducing Results

```bash
# 1. Verify runtime preflight, Node >= 22, native addon & normalized manifests
cd agent && npm run build:native && npm run preflight

# 2. Run unseen holdout evaluation (--split dev|holdout|test|holdout+test|all)
#    AR_SEARCH_ENGINE=auto uses in-process TS + arspinv_napi.node automatically
./scripts/with-node.sh node --experimental-strip-types scripts/run-benchmark-eval.ts \
  --mode agent \
  --benchmarks locomo \
  --split holdout \
  --max-queries 100 \
  --seed 20261127 \
  --lexical-profile adaptive_hybrid \
  --enable-jev-rerank

# 3. Recompute official SOTA & audited LoCoMo metrics (`dial481` + `LoCoMo_refined`) across all splits
./scripts/with-node.sh node --experimental-strip-types scripts/recompute-official-sota-metrics.ts \
  --runs-dir ../var/runs/<your_run_dir>
./scripts/with-node.sh node --experimental-strip-types scripts/recompute-locomo-audited-metrics.ts \
  --runs-dir ../var/runs/<your_run_dir>

# 4. Run offline ratchet & gate checks + v2.1.0 kernel/TS verification
npm run ratchet:verify
npm test
```
