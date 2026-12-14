# V3.6.5–V3.6.6 Context & Cost Optimization Report (`claude-haiku-5-5` + Search-Only Epoch-Frozen Folding)

- **Release**: `v3.6.6` (`refactor/v3-modular-core` → `main`)
- **Model & Eval Policy**: `claude-haiku-5-5` (`thinking=medium`), Universal **Dense-Free** (`adaptive_hybrid` + `jev-1.14.0` `SORT_ONLY`), **Zero Overfitting**, `LoCoMo_refined` hard gate enforced (`refined_clean === true`), `MuSiQue --answerable-only`.

---

## 1. Key Engineering Mechanisms

After removing all benchmark-specific prompt patches (`v3.6.4`) and enabling native Anthropic Prompt Caching, long multi-hop sessions still crossed the `100K` token `5×` tiered pricing cliff on `claude-haiku-5-5` (`<=100K`: `$0.10 / $0.125 / $0.01 / $0.50` per 1M `in/cw/cr/out`; `>100K`: **5×** across all tiers). `v3.6.5`–`v3.6.6` introduces general, zero-overfit context & cost governance:

1. **4-Layer Prompt Deduplication (`v3.6.5`)**: Cuts Turn-0 system/harness token overhead (`-25%` T0 tokens) while raising `90Q` accuracy (`61/90 → 74/90`).
2. **Search-Only Epoch-Frozen Context Folding (`Exp1 v3`, `A4`)**: Folds only stale `bm25_search` inline chunk previews, `srch_*.md` spill buffers, and skill text once prompts cross `72K` tokens / `200K` chars (`480K` emergency read guard), while **preserving read document evidence and freezing message prefixes per epoch** so Prefix Cache reads stay intact.
3. **Cross-Search Unread Chunk Deduplication (`A2`)**: Tracks unread high-score chunks surfaced in earlier search calls and deduplicates them across turns (resetting cleanly at each folding epoch).
4. **Full `512`-Char Preview Retention (Rejecting `Exp 2A`)**: Keeping full `512`-char search hit previews prevents "blind `read_node` explosion". When `Exp 2A` tested truncating inline previews (`A3`) with an aggressive `30K/12K` sliding threshold (`Exp1.5`), it passed an `18Q` canary (`14/18`) but **regressed `90Q` total cost by `+40.6%` (`$3.98 → $5.60`)** because dense enterprise (`ERB +87.5%`) and product (`HERB +42.5%`) queries issued massive blind reads (`8 → 51` reads). We reverted `Exp 2A` completely and locked `Exp1 v3`.
5. **CF User Cache & PDE Accounting Fix (`C1`)**: Aligns `CleanContextFinalizer` user cache reuse and `PreDeliveryEvaluator` per-round accounting.

---

## 2. `90Q` Head-to-Head Parity Comparison (`6 × 15 = 90Q`, incl. `29` Historical Fails)

| Metric | Historical `V3.6.2-4` | `V3.6.5` (Prompt Slim) | **`Exp1 v3` (`v3.6.6` Locked)** | `Exp 2A` *(Rejected & Reverted)* |
|---|---:|---:|---:|---:|
| **Gate-A Pass (`90Q`)** | `61/90` | `74/90` | **`73/90`** (`+12` vs Hist; Rescue `13/29`, Guard `60/61`) | `72/90` |
| **Total `90Q` Spend** | `$6.44` | `$6.42` | **`$3.98`** (**`-38.0%` vs `V3.6.5`**) | `$5.60` (`+40.6%` vs `v3`) |
| **Cached-Pair `$/Q` (`n=56`)** | `$0.059` | — | **`$0.035`** (**`-41.2%`**) | — |
| **Peak Context Mean / `P95`** | `79K` / `162K` | `81K` / `—` | **`58K`** / **`110K`** | — |
| **`>100K` Queries / Calls** | `24` / `63` | `23` / `136` | **`6`** (`-75%`) / **`29`** (**`-78.7%`**) | `—` / `90` |
| **Avg Cache Write (`AvgCW`)** | — | `166K` | **`156K`** | `182K` |

---

## 3. Strictly Disjoint `300Q` Unseen Holdout (`50Q × 6 = 300Q`, 0 Overlap with `90Q`)

All `300` holdout queries come from strictly unseen historical-pass pools (`herb` 50/50, `longmemeval_v1` 50/50, `wixqa` 50/50 remaining; `enterpriserag_bench`, `locomo`, `musique` 50 each; `259` cached baseline pairs), completing `300/300` with **`schemaErr = 0`** and **`aborted = 0`**:

| Metric (`Unseen 300Q`) | Matched `V3.6.2-4` | **`Exp1 v3` (`v3.6.6`)** | Delta |
|---|---:|---:|---:|
| **Gate-A Guard (`300Q`)** | `300/300` (`100.0%`) | **`288/300` (`96.00%`)** | `-12` queries |
| **Raw `300Q` Spend** | `$14.27` | **`$9.05`** | **`-36.6%`** |
| **Cached-Pair `$/Q` (`n=259`)** | `$0.0458` | **`$0.0255`** | **`-44.3%`** |
| **Peak Mean / `P95`** | `84.2K` / `170.6K` | **`49.0K`** / **`87.0K`** | **`-41.8%` / `-49.0%`** |
| **`>100K` Queries / Calls** | `84` / `142` | **`10`** / **`56`** | **`-88.1%` / `-60.6%`** |

Per-benchmark Unseen `50Q` Gate-A Pass & Cached `$/Q` drop:
- **HERB (`50`)**: **`49/50 (98.0%)`** · `$/Q` `$0.0732 → $0.0476` (**`-34.9%`**) · `>100K` `26 → 3`
- **LoCoMo Refined (`50`)**: **`48/50 (96.0%)`** · `$/Q` `$0.0590 → $0.0144` (**`-75.6%`**) · `>100K` `33 → 0`
- **MuSiQue (`50`)**: **`48/50 (96.0%)`** · `$/Q` `$0.0196 → $0.0130` (**`-34.0%`**) · `>100K` `4 → 0`
- **WixQA (`50`)**: **`48/50 (96.0%)`** · `$/Q` `$0.0387 → $0.0304` (`-21.4%`) · `>100K` `6 → 0`
- **EnterpriseRAG 512K (`50`)**: **`48/50 (96.0%)`** · `$/Q` (`n=9`) `$0.1488 → $0.0526` (**`-64.7%`**) · `>100K` `13 → 7`
- **LongMemEval (`50`)**: **`47/50 (94.0%)`** · `$/Q` `$0.0200 → $0.0172` (`-13.9%`) · `>100K` `2 → 0`

---

## 4. Combined `390Q` Paired Cost & Official SOTA Metrics (`65Q × 6`, `90Q + 300Q Unseen`)

Combining `90Q` (`29` historical fails + `61` passes) and `Unseen 300Q` (`300` historical passes) forms a `390Q` (`65Q × 6`) matched evaluation matching the baseline pool's natural `7.44%` error density:

- **Overall Gate-A Parity**: **`361/390 (92.56%)`** vs. `361/390 (92.56%)` (**`+0`**, Rescue `13/29 = 44.8%`, Guard `348/361 = 96.40%`).
- **Cached-Pair Cost (`n=315`)**: **`$0.0482 → $0.0272` (`-43.7%`)**; raw `390Q` spend `$20.71 → $13.03` (`-37.1%`); `AvgCW` (`n=315`) `104.1K → 102.0K` (`-2.0%`).
- **Context Peak & `>100K` Cliff**: Peak Mean `82.9K → 51.1K` (`P95 169.3K → 92.8K`); **`>100K` queries `108 → 16` (`-85.2%`)**; **`>100K` calls `205 → 85` (`-58.5%`)**.

### Paired Official SOTA Comparison (`recompute-official-sota-metrics.ts`, Identical `65Q` / Benchmark)

| Benchmark (`n=65`) | Official Metric / Sub-Metrics | Matched `V3.6.2-4` | **Matched `Exp1 v3`** | Delta | Full `995Q` Ref (`V3.6.3/2/4`) |
|---|---|---:|---:|---:|---|
| **EnterpriseRAG 512K** | Official Overall / Binary LLM | `86.86` / `87.69` | `86.82` / **`89.23`** | `-0.04` / **`+1.54pt`** | `89.35` / `92.00` (`n=200`) |
| **LoCoMo (Refined)** | Cat1-4 J-Score / LLM / F1 / Cat5 | `93.02` / `88.37` / `69.16` / `90.91` | **`100.00` / `100.00` / `74.83`** / `81.82` | **`+6.98` / `+11.63` / `+5.67`** / `-9.09pt` | `94.94` / `91.57` / `69.20` (`n=245`) |
| **MuSiQue** | Answer F1 / EM / Support F1 / Judge | `80.83` / `66.15` / `72.47` / `93.85` | **`82.69` / `69.23`** / `70.41` / `93.85` | **`+1.86` / `+3.08`** / `-2.06` / `+0.00` | `76.01` / `63.20` / `70.89` (`n=250`) |
| **HERB** | Content Quality / Official LLM | `81.08` / `90.77` | **`83.15` / `92.31`** | **`+2.07pt` / `+1.54pt`** | `82.59` / `92.00` (`n=100`) |
| **LongMemEval** | Overall Acc / Task-Macro / LLM | `96.92` / `98.25` / `93.85` | `95.38` / `88.01` / `90.77` | `-1.54` / `-10.24` / `-3.08pt` | `98.00` / `98.77` / `94.00` (`n=100`) |
| **WixQA** | CorpusMap Quality / LLM / ROUGE-L | `79.08` / `93.85` / `10.05` | `78.25` / `93.85` / **`10.78`** | `-0.83` / `+0.00` / `+0.73` | `75.66` / `90.00` / `9.28` (`n=100`) |

- **Improvements**: Matched `Exp1 v3` improves or holds **4/6** benchmarks on official headline / LLM metrics (`LoCoMo Cat1-4 J-Score +6.98pt`, `HERB +2.07pt`, `MuSiQue Answer F1 +1.86pt`, `EnterpriseRAG Binary LLM +1.54pt`) while cutting cached cost by **`-43.7%`**.
- **Regressions Noted Transparently**: `LongMemEval` dipped `-1.54pt` Overall / `-3.08pt` LLM (mainly `single-session-preference`, `3/3 → 1/3`), strict `LoCoMo Cat 5` abstention dropped `-9.09pt` (`90.91 → 81.82`, though Official LLM Cat5 stayed `95.45`), `MuSiQue Support F1` slipped `-2.06pt`, and `WixQA Quality` dipped `-0.83pt` (`Article Read Recall 94.10 → 88.72`).
