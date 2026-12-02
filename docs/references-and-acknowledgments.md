# References, Code Attributions & Academic Acknowledgments

Every baseline, paper, benchmark, code derivation, and community audit cited in AgentRetrieval is documented below with its full title and primary URL.

---

## 1. Direct Code Derivations & Interface Contracts

| Project / Package | License | What Was Ported or Reused | Repository / Reference |
| :--- | :---: | :--- | :--- |
| **SAG-Benchmark (`SAG2`)** — *SQL-Retrieval Augmented Generation with Query-Time Dynamic Hyperedges* | `MIT` | Tokenizer (`sag2_v1.py`), stopword list, sentence-context statistical expansion (`expand.py`), and `2/2/1` field weighting (see [`NOTICE.md`](../src/agent_retrieval/storage/analyzer/NOTICE.md)) | <https://github.com/Zleap-AI/SAG-Benchmark> |
| **Castorini Piika (v0.3.0)** | Open-Source | Pluggable `PiSearchBackend` interface contract and `retrievedDocids` schema ([`core-schemas.ts`](../agent/src/contracts/core-schemas.ts), [`local-spatial-backend.ts`](../agent/src/search/local-spatial-backend.ts)) | <https://github.com/castorini/piika> |
| **`@earendil-works/pi-coding-agent` & `@earendil-works/pi-ai`** | Open-Source | TypeScript agent session runtime, extension hook lifecycle (`agent_before_settle`), and provider adapters | Runtime NPM packages in `agent/` |
| **Core Runtime Engines** (`Zvec`, `OpenSearch Neural Sparse`, `ripgrep`, `jieba`, `typesafe-sdk`) | `Apache-2.0` / `MIT` | Embedded FTS & sparse vector collection, `opensearch-neural-sparse-encoding-multilingual-v1`, fast substring scan, Chinese tokenization, classifier SDK | <https://github.com/alibaba/zvec> · <https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1> · <https://github.com/BurntSushi/ripgrep> · <https://github.com/fxsjy/jieba> |

---

## 2. Academic Papers & Open-Source Architectures Referenced

1. **CorpusMap** (*"Follow the Entities: A Corpus Map for Agentic Search"*, Jeong et al., `arXiv:2609.37226`) — <https://arxiv.org/abs/2609.37226>
   - Inspired cross-document semantic entity resolution (`LINK | ADD_DISTINCT | UNRESOLVED`), Pass-4 adversarial LLM verifier prompts, and `Content Quality` baselines (`HERB` Top `69.97` / `GPT-5.5` `64.37`, `WixQA-79` `CM (Sol)` `72.78` / `GPT-5.5` `70.68`).
2. **LLM-Wiki** (*"Retrieval as Reasoning: Self-Evolving Agent-Native Retrieval via LLM-Wiki"*, Haoliang Ming et al., `arXiv:2605.25480`) — <https://arxiv.org/abs/2605.25480>
   - Multi-hop agent-native compiled wiki (`73.90 F1 / 63.40 EM`) and standardized Table 1 `MuSiQue` comparison across Graph/Tree RAG architectures.
3. **LightRAG** (*"LightRAG: Simple and Fast Retrieval-Augmented Generation"*, Guo et al., `arXiv:2410.05779`) — <https://arxiv.org/abs/2410.05779> · <https://github.com/HKUDS/LightRAG>
   - Dual-level graph-indexed RAG baseline (`65.90 F1 / 55.00 EM` on `MuSiQue`).
4. **HippoRAG 2** (*"From RAG to Memory: Non-Parametric Continual Learning for Large Language Models"*, Gutiérrez et al., `arXiv:2502.14802`) — <https://arxiv.org/abs/2502.14802> · <https://github.com/OSU-NLP-Group/HippoRAG>
   - Personalized PageRank + heterogeneous entity graph RAG baseline (`62.40 F1 / 51.40 EM` on `MuSiQue`).
5. **GraphRAG & LazyGraphRAG** (*"From Local to Global: A Graph RAG Approach to Query-Focused Summarization"*, Edge et al., `arXiv:2404.16130`; Microsoft Research *"LazyGraphRAG: Setting a new standard for quality and cost"*) — <https://arxiv.org/abs/2404.16130> · <https://github.com/microsoft/graphrag> · <https://www.microsoft.com/en-us/research/blog/lazygraphrag-setting-a-new-standard-for-quality-and-cost/>
   - Community-summarized graph RAG baseline (`58.20 F1 / 48.20 EM` on `MuSiQue`); *LazyGraphRAG* **independently converges** with AgentRetrieval's first-principles light-preprocessing / test-time-compute design.
6. **Raw-RAG** (*"Is Complex Agentic Memory Always Needed? Naive RAG Is Stronger Than We Thought"*, `arXiv:2610.30755`) — <https://arxiv.org/abs/2610.30755>
   - Concurrent empirical finding (`89.93` on LongMemEval configurations) that **independently converges** with AgentRetrieval's lossless raw-source retrieval thesis (`91.00%` on `LongMemEval-v1` with `0-Wiki`), challenging mandatory write-time graph-mutation memory.
7. **GEPA** (*"GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning"*, `arXiv:2507.19457`) — <https://arxiv.org/abs/2507.19457> · <https://github.com/gepa-ai/gepa>
   - Genetic-Pareto natural-language reflective prompt evolution that **independently converges** with AgentRetrieval's Dual-Loop Funnel Attribution (`F1`–`F5`) + 3-Tier Regression Gate + Pareto Harness Evolution architecture.
8. **RAPTOR** (*"RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval"*, Sarthi et al., `arXiv:2401.18059`) — <https://arxiv.org/abs/2401.18059> · <https://github.com/parthsarthi03/raptor>
   - Recursive tree-organized abstraction baseline (`52.20 F1 / 44.20 EM` on `MuSiQue`).
7. **Hindsight** (*"Hindsight is 20/20: Building Agent Memory that Retains, Recalls, and Reflects"*, `arXiv:2512.12818`, `MIT`) — <https://arxiv.org/abs/2512.12818> · <https://github.com/vectorize-io/hindsight>
   - Four-network agent memory baseline on `LongMemEval-S` (`94.60%`) and `LoCoMo` (`89.61`).
8. **Mem0** (*"Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory"*, `arXiv:2504.19413`) — <https://arxiv.org/abs/2504.19413> · <https://github.com/mem0ai/mem0>
   - Production scalable long-term agent memory baseline on `LongMemEval-S` (`94.40%`) and `LoCoMo` (`Mem0g` `68.40`).
9. **Zep** (*"Zep: A Temporal Knowledge Graph Architecture for Agent Memory"*, Rasmussen et al., `arXiv:2501.13956`) — <https://arxiv.org/abs/2501.13956>
   - Temporal knowledge-graph (`Graphiti`) memory architecture baseline on `LoCoMo` (`94.70`) and `LongMemEval-S` (`90.20%`).
10. **MemGPT (Letta)** (*"MemGPT: Towards LLMs as Operating Systems"*, Packer et al., `arXiv:2310.08560`) — <https://arxiv.org/abs/2310.08560> · <https://github.com/letta-ai/letta>
    - OS-style virtual context paging memory baseline (`74.00` on `LoCoMo`).
11. **A-MEM** (*"A-MEM: Agentic Memory for LLM Agents"*, Xu et al., `arXiv:2502.12110`) — <https://arxiv.org/abs/2502.12110> · <https://github.com/agiresearch/A-mem>
    - Zettelkasten-style dynamic agent memory baseline (`48.40` on `LoCoMo`).
12. **Linger** (SimplexAI Labs) — <https://github.com/simplexai-labs/linger>
    - Inspired partition-isolated entity-wiki registries, routing, and sidecar separation; `LoCoMo` baseline (`95.00`).
13. **EverOS** (EverMind AI) — <https://github.com/EverMind-AI/EverOS>
    - Inspired episodic memory boundary conventions and audited `LoCoMo` alignment (`94.61`); `LongMemEval-S` (`94.00%`).
14. **Mastra Observational Memory** — <https://github.com/mastra-ai/mastra>
    - Open-source observational agent memory baseline (`84.23%` GPT-4o on `LongMemEval-S`).
15. **EnterpriseRAG-Bench & BM25 Wins at Scale** (*"EnterpriseRAG-Bench: A RAG Benchmark for Company Internal Knowledge"*, `arXiv:2605.05253`; *"BM25 Wins at Scale: A Scaling Study of Retrieval-Augmented Generation Paradigms"*, `arXiv:2607.26497`) — <https://arxiv.org/abs/2605.05253> · <https://arxiv.org/abs/2607.26497>
    - Scaling evaluation methodology (`50K -> 512K`) and Official Overall ($\frac{1}{N}\sum C_i \cdot P_i$) scoring protocol.
16. **PipesHub** — <https://github.com/pipeshub-ai/pipeshub-ai> · **Onyx** — <https://github.com/onyx-dot-app/onyx> · **HydraDB** — <https://hydradb.com>
    - Open-source and commercial `EnterpriseRAG-Bench` baselines (`PipesHub 93.24`, `Neurond AI 92.74`, `codos.ai 92.64`, `HydraDB 88.70`, `Onyx 72.40`, `OpenAI File Search 61.03`).
17. **CoALA** (*"Cognitive Architectures for Language Agents"*, Sumers et al., `arXiv:2309.02427`) — <https://arxiv.org/abs/2309.02427>
    - Inspired Pass-1 3-mode (episodic / semantic / procedural) extraction taxonomy.
18. **HtmlRAG** (*"HtmlRAG: HTML is Better Than Plain Text for Modeling Retrieved Knowledge in RAG Systems"*, Tan et al., `arXiv:2411.02959`) — <https://arxiv.org/abs/2411.02959>
    - Inspired structural `axtree` HTML parsing preserving exact UTF-8 byte offsets.
19. **LogicalRAG** (*"Rethinking Agentic RAG: Toward LLM-Driven Logical Retrieval Beyond Embeddings"*, `arXiv:2605.27123`) — <https://arxiv.org/abs/2605.27123>
    - Inspired our opt-in CNF `must_cooccur_groups` boolean `LocalWindow` filter (`--enable-local-window`) and future convergence-gated pre-filter exploration.
20. **PRISMA** (*"PRISMA: A Schema-Coordinated Multi-Agent Framework for Open-Domain Multi-Hop Question Answering"*, `arXiv:2601.05465`) — <https://arxiv.org/abs/2601.05465>
    - Multi-hop latency decomposition (`20.8s` average on `MuSiQue`) and planner/retriever vs. solver/inspector bottleneck analysis.
21. **EverMemOS** (*"EverMemOS: A Self-Organizing Memory Operating System for Structured Long-Horizon Reasoning"*, `arXiv:2601.02163`) — <https://arxiv.org/abs/2601.02163>
    - Full-lifecycle ingestion (`9.42M` ADD tokens on LoCoMo / `~942K` tokens/conversation) vs. online query token trade-off measurements.
22. **MemFlow** (`arXiv:2605.03312`) — <https://arxiv.org/abs/2605.03312> · **Harness the Memory** (`arXiv:2608.15008`) — <https://arxiv.org/abs/2608.15008> · **ContextFact** (`arXiv:2611.29155`) — <https://arxiv.org/abs/2611.29155>
    - Pipeline token vs. final-context accounting, the 52-system efficiency reporting survey (`21%` reporting rate), and LoCoMo `P50 / P95` latency comparisons.
23. **ReadAgent / JERR** (`EMNLP 2025 Findings`, `2025.findings-emnlp.462`) — <https://aclanthology.org/anthology-files/pdf/findings/2025.findings-emnlp.462.pdf> · **Microsoft Research — The Evolution of GraphRAG / GraphRAG Zero** — <https://www.microsoft.com/en-us/research/story/the-evolution-of-graphrag-advancing-systems-and-evaluation-together/>
    - Cumulative `MuSiQue LR` token benchmarks (`79.98K` ReadAgent, `44.33K–98.54K` JERR) and interactive latency evolution from LazyGraphRAG to GraphRAG Zero.

---

## 3. Benchmarks & Community Audits

- **EnterpriseRAG-Bench**: <https://github.com/onyx-dot-app/EnterpriseRAG-Bench> · Paper: <https://arxiv.org/abs/2605.05253> · Leaderboard: <https://huggingface.co/spaces/onyx-dot-app/EnterpriseRAG-Bench-Leaderboard>
- **HERB** (*"Benchmarking Deep Search over Heterogeneous Enterprise Data"*, `arXiv:2506.23139`): <https://arxiv.org/abs/2506.23139> · <https://github.com/SalesforceAIResearch/HERB>
- **WixQA** (*"WixQA: A Multi-Dataset Benchmark for Enterprise Retrieval-Augmented Generation"*, `arXiv:2505.08643`): <https://arxiv.org/abs/2505.08643> · Dataset: <https://huggingface.co/datasets/Wix/WixQA>
- **LoCoMo** (*"Evaluating Very Long-Term Conversational Memory of LLM Agents"*, Maharana et al., `arXiv:2402.17753`): <https://arxiv.org/abs/2402.17753> · <https://github.com/snap-research/locomo>
- **LoCoMo Community Audits**: <https://github.com/dial481/locomo-audit> (`99` score-corrupting & `57` citation errors) and <https://github.com/mem-eval-suite/LoCoMo_refined> (`1,382`-aligned cleaned Cat 1–4 annotations), applied non-destructively in [`recompute-locomo-audited-metrics.ts`](../agent/scripts/recompute-locomo-audited-metrics.ts)
- **LongMemEval** (*"LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory"*, Wu et al., `ICLR 2025`, `arXiv:2410.10813`): <https://arxiv.org/abs/2410.10813>
- **MuSiQue** (*"MuSiQue: Multihop Questions via Single-hop Question Composition"*, Trivedi et al., `TACL 2022`, `arXiv:2108.00573`): <https://arxiv.org/abs/2108.00573>

---

## 4. Open-Source vs. Closed Baseline Classification

| System / Baseline | Classification | Retrieval Paradigm | Reference Link |
| :--- | :---: | :--- | :--- |
| **AgentRetrieval (Ours)** | **Open-Source** (`MIT`) | **Dense-Free** (`BM25 + Neural Sparse + rg + Entity Wiki`) | This repository |
| **PipesHub** | Open-Source (`Dense + Graph`) | Hybrid + knowledge-graph agent loop (`93.24` ERB) | <https://github.com/pipeshub-ai/pipeshub-ai> |
| **Hindsight** | Open-Source (`MIT`, `Dense + Graph`) | 4-network recall + reflection (`94.60%` LME-S / `89.61` LoCoMo) | <https://github.com/vectorize-io/hindsight> |
| **Mem0** | Open-Source (`Dense`) | Dense + persistent memory store (`94.40%` LME-S / `68.40` LoCoMo) | <https://github.com/mem0ai/mem0> |
| **Linger** | Open-Source | Personal entity-wiki memory (`95.00` LoCoMo) | <https://github.com/simplexai-labs/linger> |
| **EverOS** | Open-Source | Episodic memory runtime (`94.61` LoCoMo / `94.00%` LME-S) | <https://github.com/EverMind-AI/EverOS> |
| **Mastra OM** | Open-Source | Observational agent memory (`84.23%` LME-S) | <https://github.com/mastra-ai/mastra> |
| **MemGPT (Letta)** | Open-Source | OS-style virtual memory paging (`74.00` LoCoMo) | <https://github.com/letta-ai/letta> |
| **A-MEM** | Open-Source | Zettelkasten dynamic memory notes (`48.40` LoCoMo) | <https://github.com/agiresearch/A-mem> |
| **LLM-Wiki** | Open-Source / Paper | Agent-native compiled wiki (`73.90 F1` MuSiQue) | <https://arxiv.org/abs/2605.25480> |
| **LightRAG / HippoRAG 2 / GraphRAG / RAPTOR** | Open-Source | Graph / PPR / Recursive-tree RAG (`65.9` / `62.4` / `58.2` / `52.2` MuSiQue F1) | <https://github.com/HKUDS/LightRAG> · <https://github.com/OSU-NLP-Group/HippoRAG> |
| **Onyx / SAG2** | Open-Source | Enterprise RAG / SQL-hyperedge (`72.40` ERB / `95.39%` Disc) | <https://github.com/onyx-dot-app/onyx> · <https://github.com/Zleap-AI/SAG-Benchmark> |
| **Neurond AI / codos.ai / HydraDB** | Closed | Reranking / Graph enterprise RAG (`92.74` / `92.64` / `88.70` ERB) | <https://huggingface.co/spaces/onyx-dot-app/EnterpriseRAG-Bench-Leaderboard> · <https://hydradb.com> |
| **Zep** | Closed (`Graphiti`) | Temporal KG memory (`94.70` LoCoMo / `90.20%` LongMemEval) | <https://arxiv.org/abs/2501.13956> |
| **CorpusMap (`Top`, `GPT-5.5`, `CM (Sol)`)** | Closed Paper Ref | Proprietary model runs (`69.97` HERB / `72.78` WixQA-79) | <https://arxiv.org/abs/2609.37226> |
| **Human / Oracle** | Reference | Human baseline / Gold oracle context (`87.90` / `66.90`) | <https://arxiv.org/abs/2402.17753> · <https://arxiv.org/abs/2506.23139> |
