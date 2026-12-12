# V3.6.4 (`claude-haiku-5-5 medium` + Native Anthropic Prompt Cache) — All-6 Benchmarks `995Q` Parity & Cost Report

- **Date**: 2026-12-12
- **Branch**: `refactor/v3-modular-core`
- **Eval Policy**: Universal **Dense-Free** (`adaptive_hybrid` + `jev-1.14.0` `SORT_ONLY`, `AR_SEARCH_ENGINE=auto`), **Zero Overfitting** (`prompt-anti-overfit-gate` clean), identical QIDs and snapshots vs `v2.2.0` (`gpt-6.1-terra medium`).

---

## 1. All-6 Benchmarks `995Q` Exact `v2.2.0` Parity

- **Wave-1 (`695Q`, V3.6.3 / V3.6.2)**: EnterpriseRAG `512K` (`200Q`), LoCoMo Clean (`245Q`), MuSiQue `7K LLM-Wiki` (`250Q`).
- **Wave-2 (`300Q`, V3.6.4 Native Anthropic `/v1/messages` Prompt Cache)**: HERB (`100Q`), LongMemEval (`100Q`, `0-Wiki`), WixQA (`100Q`) — **zero benchmark-specific prompt/parameter tuning** after removing legacy overfit patches.

| Wave | Benchmark (`n`) | Official Metric | `v2.2.0` (`gpt-6.1-terra`) | **V3.6.3 / V3.6.4 (`claude-haiku-5-5`)** | Delta | Gate-A (`v2.2.0` -> **V3**) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| W1 | **EnterpriseRAG 512K** (`200`) | Official Overall / Binary | `85.71` / `88.50%` | **`89.35`** / **`92.00%`** | **`+3.64`** / **`+3.50pt`** | `185/200 (92.5%)` -> **`190/200 (95.0%)`** (**`+5`**) |
| W1 | **LoCoMo Clean** (`245`) | Refined J-Score | `94.38` | **`94.94`** | **`+0.56`** | `230/245 (93.9%)` -> **`231/245 (94.3%)`** (**`+1`**) |
| W1 | **MuSiQue 7K LLM-Wiki** (`250`) | Answer F1 / Judge | `75.50` / `83.60%` | **`76.01`** / **`89.20%`** | **`+0.51`** / **`+5.60pt`** | `209/250 (83.6%)` -> **`220/250 (88.0%)`** (**`+11`**) |
| W2 | **HERB** (`100`) | Content Quality / LLM | `77.14` / `87.00%` *(same-judge `89.0%`)* | **`82.59`** / **`92.00%`** | **`+5.45`** / **`+5.00pt`** *(+3.0pt same-judge)* | `92/100 (92.0%)` -> **`96/100 (96.0%)`** (**`+4`**) |
| W2 | **LongMemEval** (`100`, `0-Wiki`) | Overall Acc / LLM | `91.00%` / `89.00%` *(same-judge `90.0%`)* | **`98.00%`** / **`94.00%`** | **`+7.00pt`** / **`+5.00pt`** *(+4.0pt same-judge)* | `89/100 (89.0%)` -> **`95/100 (95.0%)`** (**`+6`**) |
| W2 | **WixQA** (`100`) | CorpusMap Quality / LLM | `73.69` / `87.00%` *(same-judge `88.0%`)* | **`75.66`** / **`90.00%`** | **`+1.97`** / **`+3.00pt`** *(+2.0pt same-judge)* | `76/100 (76.0%)` -> **`86/100 (86.0%)`** (**`+10`**) |
| **All** | **Total (`995Q`)** | **Gate-A Overall Pass** | `881 / 995 (88.54%)` | **`918 / 995 (92.26%)`** | **`+37` net (`+3.72pt`)** | W1 `+17` (`+36/-19`) · W2 `+20` (`+26/-6`) · Total `+62/-25` |

- LongMemEval `100Q` achieved `100%` across `temporal-reasoning (26/26)`, `knowledge-update (16/16)`, and `single-session-* (31/31)`, with `25/27 (92.59%)` on `multi-session`.
- Zero `schemaErr` (`0/300`) and zero HTTP 400s across Wave-2 `300Q` (`1` upstream Judge `content_filter` fallback on `wixqa:sim_0008`, conservatively counted as `FAIL`).

---

## 2. Native Anthropic `/v1/messages` & Prompt Cache Cost Audit (Wave-2 `300Q`)

V3.6.4 adds native Anthropic `/v1/messages` support (`AR_LLM_PROVIDER=anthropic_compat`):
- **Adaptive Thinking + Uniform 5m Ephemeral Breakpoints**: Uses `thinking: { type: "adaptive", display: "summarized" }` + `output_config: { effort }`, placing `cache_control: { type: "ephemeral" }` across `tools`, `system`, and prefix user blocks.
- **Prefix Cache Preservation (`preservePrefixCache`)**: Defers destructive inline `bm25_search` read-folding until `totalMessageChars > 240_000`, preserving `80.2%` main-loop multi-turn `cache_read` hits across turns `0..8`.
- **2026 Official Tiered API Pricing (`agent/src/llm/provider-setup.ts`)**:
  - `gpt-6.1-terra`: `$1.00/1M` input, `$0.05/1M` cache_read, `$5.00/1M` output.
  - `claude-haiku-5-5` (`<=100K` prompt): `$0.10/1M` input, `$0.125/1M` cache_write, `$0.01/1M` cache_read, `$0.50/1M` output (`10x` cheaper per token than Terra).
  - `claude-haiku-5-5` (`>100K` prompt — **`5x` cliff**): `$0.50/1M` input, `$0.625/1M` cache_write, `$0.05/1M` cache_read, `$2.50/1M` output (`2x` cheaper per token than Terra).

| Benchmark (`n`) | Terra $/Q | **Haiku $/Q (Cached)** | Delta vs Terra | Haiku No-Cache $/Q | `>100K` Share (`calls > 100K`) | Out Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EnterpriseRAG** (`200`, W1 pre-cache) | `$0.0700` | `$0.0930` | **`+32.9%`** | `$0.0992` | **`47.0%`** (`117/2,071`, `78Q`) | `10.9x` |
| **LoCoMo Clean** (`245`, W1 pre-cache) | `$0.0397` | `$0.0432` | **`+8.9%`** | `$0.0581` | **`46.2%`** (`78/2,150`, `68Q`) | `13.9x` |
| **MuSiQue** (`250`, W1 pre-cache) | `$0.0419` | **`$0.0263`** | **`-37.3%`** | `$0.0340` | `6.8%` (`9/2,272`, `9Q`) | `12.5x` |
| **HERB** (`100`, W2 `v3.6.4` cached) | `$0.0686` | `$0.0799` | **`+16.5%`** | `$0.1680` | **`63.5%`** (`160/1,164`, `51Q`!) | `11.7x` |
| **LongMemEval** (`100`, W2 `v3.6.4` cached) | `$0.0373` | **`$0.0238`** | **`-36.1%`** | `$0.0428` | `24.2%` (`16/895`, `8Q`) | `20.4x` |
| **WixQA** (`100`, W2 `v3.6.4` cached) | `$0.0586` | **`$0.0384`** | **`-34.4%`** | `$0.0700` | `25.5%` (`24/1,072`, `13Q`) | `10.0x` |
| **Wave-1 (`695Q`, pre-cache)** | `$0.0492` (`$34.20`) | `$0.0515` (`$35.77`) | `+4.6%` | — | `39.4%` (`$14.09 / $35.77`) | — |
| **Wave-2 (`300Q`, `v3.6.4` cached)** | `$0.0548` (`$16.44`) | **`$0.0474` (`$14.21`)** | **`-13.6%`** | `$0.0936` (`$28.08`, **`+70.8%`**!) | **`46.7%`** (`$6.63 / $14.21`) | **`12.0x`** |
| **All 6 (`995Q`)** | **`$0.0509` (`$50.64`)** | **`$0.0502` (`$49.98`)** | **`-1.3%`** | — | **`41.4%` (`$20.72 / $49.98`, `404/9,624` calls)** | — |

### The "Cheap Lightweight Model Trap" (Why `10x` Cheaper Unit Price Saves Only `-13.6%` on Wave-2)
Without Prompt Cache, Wave-2 Haiku (`$28.08`) actually cost **`+70.8%` MORE** than Terra (`$16.44`). With V3.6.4 Prompt Cache (`72.84%` hit rate, `-58.77%` input cost reduction, **`-49.4%` total spend reduction** `$28.08 -> $14.21`), Haiku saves **`-13.6%`** on Wave-2 overall (`-36.1%` on LongMemEval, `-34.4%` on WixQA, `-37.3%` on MuSiQue), yet still costs **`+16.5%` more on HERB (`$0.0799/Q` vs `$0.0686/Q`)** and nearly breaks even across all `995Q` (`-1.3%`):
1. **`10x–20x` Output + Thinking Token Explosion**: `claude-haiku-5-5 medium` emits `6.50M` output+thinking tokens on Wave-2 (`21.7K/Q`, `12.0x` Terra's `0.54M`), neutralizing its `10x` lower output rate under `<=100K`.
2. **`2.88x` New Cache-Write Tokens**: Executing ~`2x` more search/read turns (`3,131` vs `2,113` LLM calls) and expanded `64K/96K` PDE/CF excerpts writes `37.24M` fresh prefix tokens vs Terra's `12.94M` at Anthropic's `1.25x` write surcharge.
3. **`>100K` `5x` Tiered Pricing Cliff**: Just **`4.2%` of calls (`404/9,624`)** crossing `100K` context consume **`41.4%` (`$20.72 / $49.98`)** of the entire `995Q` bill — on HERB, `160/1,164` (`13.7%`) calls across `51/100` queries consume **`63.5%` (`$5.07 / $7.99`)** of spend!
4. **Future Zero-Overfit Levers**: (a) Enforce a soft `<85K–90K`-token read-folding compaction guard before hitting the `100K` `5x` cliff; (b) Strip `cache_control` from 1-shot `CleanContextFinalizer` (`5.02M` tokens currently pay `1.25x` write with `0` reads); (c) Route auxiliary `PDE` / `CF` calls to `low` effort where safe, or run the same V3.6.4 harness on concise-CoT models (`gpt-6.1-terra`) for `25–52s` low-latency SLAs.

---

## 3. All-6 Benchmarks Latency (`P50 / P95 / P99`) & Three-Tier Attribution (`995Q`)

| Benchmark (`n`) | `v2.2.0` Tokens / Avg / `P95` / `P99` | V3.6 Raw Tokens *(Billed In+Out)* / Avg / `P50` / `P95` / `P99` | Search+JEV Share | Upstream LLM+Read+Audit Share |
| :--- | :---: | :---: | :---: | :---: |
| **EnterpriseRAG** (`200`, V3.6.3) | `117.5K` / `49.2s` / `123s` / `185s` | `527.0K` *(`492.8K`)* / `206.7s` / `170.3s` / `481.3s` / `700.8s` | `21.4s` (`10.4%`) | `185.3s` (**`89.6%`**) |
| **LoCoMo** (`245`, V3.6.2) | `72.4K` / `26.3s` / `51.8s` / `74.4s` | `330.9K` *(`236.9K`)* / `93.4s` / `81.7s` / `183.8s` / `238.6s` | `4.3s` (`4.6%`) | `89.1s` (**`95.4%`**) |
| **MuSiQue** (`250`, V3.6.2) | `73.9K` / `36.2s` / `81.6s` / `115.9s` | `266.6K` *(`196.5K`)* / `124.1s` / `95.8s` / `284.5s` / `365.0s` | `7.7s` (`6.2%`) | `116.4s` (**`93.8%`**) |
| **HERB** (`100`, V3.6.4) | `132.6K` / `52.2s` / `98.6s` / `114.4s` | `678.1K` *(`284.5K`)* / `203.1s` / `193.8s` / `338.3s` / `399.1s` | `7.8s` (`3.8%`) | `195.3s` (**`96.2%`**) |
| **LongMemEval** (`100`, V3.6.4) | `68.5K` / `25.9s` / `46.0s` / `56.4s` | `288.0K` *(`137.4K`)* / `118.2s` / `100.5s` / `253.7s` / `323.2s` | `9.2s` (`7.8%`) | `109.1s` (**`92.2%`**) |
| **WixQA** (`100`, V3.6.4) | `94.9K` / `51.0s` / `100.2s` / `122.9s` | `470.6K` *(`208.7K`)* / `180.9s` / `173.1s` / `278.3s` / `299.6s` | `6.1s` (`3.4%`) | `174.8s` (**`96.6%`**) |

- Across both `v2.2.0` (`82.6%–93.3%` upstream LLM + `6.7%–17.4%` remote JEV/search) and `V3.6.x` (`89.6%–96.6%` upstream LLM + `3.4%–10.4%` JEV/search), **network LLM/API calls dominate `~97%–99%` of end-to-end latency**, while local TypeScript + C++17 N-API retrieval (`5–18 ms` local-only, `105–292 ms` warm TS hybrid, `13.18 ms` Top-50 N-API @ 512K) stays at **`~1%–3%`**.

---

## 4. Next-Phase Engineering Roadmap

1. **Pre-`100K` Soft Compaction Guard (`85K–90K` Tokens)**: Trigger a single stale-`read_node` compaction pass before main-loop prompts cross the `100K` `5x` pricing threshold, targeting `41.4%` (`995Q`) / `63.5%` (`HERB`) tiered-surcharge elimination.
2. **Skip `cache_control` on 1-Shot `CleanContextFinalizer`**: Avoid `1.25x` cache-write surcharges on single-turn finalizer calls (`0.00M` cache reads).
3. **Decouple Auxiliary Verifier Effort (`PDE` / `CF`)**: Run routine non-complex `CleanContextFinalizer` / `PreDeliveryEvaluator` passes at `low` reasoning effort to cut auxiliary latency and output token overhead.
4. **JEV-Relevance / Slot-Advancement Budget Gating**: Gate `MarginalGainBudgetPolicy` search-call extensions on genuine JEV score improvement or unresolved slot progress rather than raw unseen `doc_id` count on large (`512K+`) pools.
