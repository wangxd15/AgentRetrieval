# Sanitized Evaluation Traces & Reproducibility Bundle (`docs/eval_artifacts/`)

This directory contains the complete, **unfiltered** raw agent trajectories (`sessions/*.json`), run manifests, official judge outputs (`run_check_report.json`), and summary audits across all six public benchmarks so anyone can independently verify scores, recall, citations, and latency without re-running paid LLM APIs.

> **Privacy & Sanitization**: Machine-specific workspace and home directory paths have been normalized to `<AR_VAR_DIR>`, `<REPO_ROOT>`, and `<HOME>`, and zero API keys, `.env` values, or private endpoint URLs are included. Original evaluation verdicts, read receipts, citations, tokens, and timings are preserved verbatim.

## Included Benchmark Bundles

| Directory | Sessions (`n`) | Primary Metric | Key Files Included |
| :--- | :---: | :--- | :--- |
| [`enterpriserag_bench/`](enterpriserag_bench/) | `200` | Official Overall (`85.71`) | `benchmark_summary.json`, `run_check_report.json`, `run_manifest.json`, `sessions/*.json` |
| [`locomo/`](locomo/) | `245` | Refined J-Score (`94.38`) / All-5 (`94.69%`) | `benchmark_summary.json`, `run_check_report.json`, `locomo_audited_summary.json`, `run_manifest.json`, `sessions/*.json` |
| [`musique/`](musique/) | `250` | Answer F1 (`75.50`) / EM (`66.00`) | `benchmark_summary.json`, `run_check_report.json`, `run_manifest.json`, `sessions/*.json` |
| [`herb/`](herb/) | `100` | Content Quality (`77.14`) | `benchmark_summary.json`, `run_check_report.json`, `run_manifest.json`, `sessions/*.json` |
| [`longmemeval_v1/`](longmemeval_v1/) | `100` | Overall Accuracy (`91.00%`, `0-Wiki`) | `benchmark_summary.json`, `run_check_report.json`, `run_manifest.json`, `sessions/*.json` |
| [`wixqa/`](wixqa/) | `100` | CorpusMap Quality (`73.69`) | `benchmark_summary.json`, `run_check_report.json`, `run_manifest.json`, `sessions/*.json` |

## Independent Verification Commands

```bash
# 1. Inspect non-destructive LoCoMo community audit verdicts (0 excluded, 245/245):
cat docs/eval_artifacts/locomo/locomo_audited_summary.json

# 2. Run zero-cost funnel failure attribution & cluster statistics across all 6 saved runs:
cd agent && ./scripts/with-node.sh node --experimental-strip-types \
  scripts/evolve-harness.ts --mode analyze-only \
  --run-roots ../docs/eval_artifacts \
  --out-dir ../var/evolution_verify_public

# 3. Inspect any single session trajectory, tool calls, SHA-256 ReadReceipts & pre-delivery audit:
ls docs/eval_artifacts/musique/sessions/ | head -n 5
```

*(Full metric recomputation scripts also live under [`agent/eval/cli/retrieval-eval.ts`](../../agent/eval/cli/retrieval-eval.ts), [`agent/scripts/recompute-official-sota-metrics.ts`](../../agent/scripts/recompute-official-sota-metrics.ts), and [`agent/scripts/recompute-locomo-audited-metrics.ts`](../../agent/scripts/recompute-locomo-audited-metrics.ts).)*
