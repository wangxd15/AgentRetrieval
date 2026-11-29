/**
 * V3.0 TypeScript + C++17 N-API In-Process Retrieval Engine Parity & Benchmark Suite.
 *
 * Verifies zero-Python-runtime components against Python reference implementations:
 *  1. Pure TS WordPiece + Safetensors SparseQueryEncoder (>=120 diverse multilingual/code queries)
 *  2. Pure TS SAG2 Analyzer, Statistical Term Expansion, and Slot-Graph Validation (>=125 queries)
 *  3. C++17 N-API `arspinv_napi.node` lock-free mmap TAAT + BlockMax seek_ge kernel (Top-50 on 512K / 1.11M chunks)
 *  4. Full in-process TsSearchEngine (`AR_SEARCH_ENGINE=ts`) vs Python `search_daemon.py` across
 *     MuSiQue, LoCoMo, and EnterpriseRAG-512K (Top-15 exact parity + open_snapshot + query latency)
 *  5. V3.5 SparseDocumentEncoderBackend adapter & M3BridgeClient engine switching
 */

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { performance } from "node:perf_hooks";
import test from "node:test";

import { ArspinvIndex } from "../src/retrieval/arspinv-index.ts";
import {
  ANALYZER_VERSION,
  getSharedSag2Analyzer,
  runExpandTerms,
  validateDecomposeGraph,
  type DecomposeSlotGraph,
} from "../src/retrieval/sag2-analyzer.ts";
import {
  NativeAddonSparseDocEncoder,
  resolveNativeSparseDocLibraryPaths,
  tryCreateNativeSparseDocEncoder,
  type SparseDocumentEncoderBackend,
} from "../src/retrieval/sparse-doc-encoder.ts";
import { SparseQueryEncoder } from "../src/retrieval/sparse-query-encoder.ts";
import { TsSearchEngine } from "../src/retrieval/ts-search-engine.ts";
import { M3BridgeClient } from "../src/search/search-daemon-client.ts";

const REPO_ROOT = path.resolve(import.meta.dirname, "../..");
const SHARED_SIBLING_DIR = path.resolve(REPO_ROOT, "..", `${path.basename(REPO_ROOT)}-shared`);
const VENV_PYTHON = path.join(REPO_ROOT, ".venv", "bin", "python");

function resolveFirstExisting(candidates: ReadonlyArray<string | undefined>): string | null {
  for (const cand of candidates) {
    const trimmed = cand?.trim();
    if (!trimmed) continue;
    const resolved = path.isAbsolute(trimmed) ? trimmed : path.resolve(REPO_ROOT, trimmed);
    if (fs.existsSync(resolved)) return resolved;
  }
  return null;
}

const VAR_DIR = resolveFirstExisting([
  process.env.AR_VAR_DIR,
  path.join(REPO_ROOT, "var"),
  path.join(SHARED_SIBLING_DIR, "var"),
]);

const SPARSE_MODEL_DIR = resolveFirstExisting([
  process.env.AR_SPARSE_MODEL_DIR,
  path.join(REPO_ROOT, "models", "opensearch-neural-sparse-encoding-multilingual-v1"),
  VAR_DIR ? path.join(VAR_DIR, "..", "models", "opensearch-neural-sparse-encoding-multilingual-v1") : undefined,
  path.join(SHARED_SIBLING_DIR, "models", "opensearch-neural-sparse-encoding-multilingual-v1"),
]);

const SNAPSHOTS = {
  musique: VAR_DIR ? path.join(VAR_DIR, "snapshots", "musique", "snap_musique_207fb0d938") : "",
  locomo: VAR_DIR ? path.join(VAR_DIR, "snapshots", "locomo", "snap_locomo_v11_r2_08345fe54d") : "",
  enterpriserag_512k: VAR_DIR
    ? path.join(VAR_DIR, "snapshots", "enterpriserag_bench", "snap_enterpriserag_bench_full512k_83317781ec")
    : "",
} as const;

function runPythonJson<T>(script: string, stdinPayload: unknown): T {
  const res = spawnSync(VENV_PYTHON, ["-c", script], {
    cwd: REPO_ROOT,
    input: JSON.stringify(stdinPayload),
    encoding: "utf-8",
    maxBuffer: 32 * 1024 * 1024,
    env: {
      ...process.env,
      PYTHONPATH: path.join(REPO_ROOT, "src"),
      HF_HUB_DISABLE_PROGRESS_BARS: "1",
      TRANSFORMERS_VERBOSITY: "error",
      TOKENIZERS_PARALLELISM: "false",
    },
  });
  if (res.status !== 0) {
    throw new Error(`Python parity helper failed (exit=${res.status}):\n${res.stderr}\n${res.stdout}`);
  }
  return JSON.parse(res.stdout) as T;
}

function buildDiverseSparseQueries(): string[] {
  const base = [
    "",
    "   \t\n  ",
    "Who is the spouse of the director of Inception?",
    "Safety Relief Valve V-9 pressure limit 350 psi",
    "What year did Marie Curie win the Nobel Prize in Chemistry?",
    "Kubernetes Pod Eviction kubelet --eviction-hard memory.available<100Mi",
    "张三是阿里巴巴还是腾讯的创始人？请核对2024年财报。",
    "React useEffect cleanup function memory leak TypeError",
    "HTTP/2 429 Too Many Requests Retry-After exponential backoff",
    "PostgreSQL VACUUM FULL vs pg_repack lock contention",
    "C++17 std::shared_ptr atomic reference counting overhead",
    "Python asyncio.gather return_exceptions=True TaskGroup",
    "OAuth 2.1 PKCE S256 code_verifier code_challenge_method",
    "北京冬奥会短道速滑混合团体接力冠军是谁？",
    "foo_bar baz-qux camelCaseTokenizer v3.1.4alpha",
    "Don't stop believing — naïve façade résumé café jalapeño 2025!",
    "한국어 형태소 분석과 조선시대 세종대왕 훈민정음",
    "日本語の自然言語処理：形態素解析とニューラルスパース検索",
    "Ελληνικά μαθηματικά σύμβολα αβγδε και Αλγόριθμος",
    "Кириллица и кириллический поиск по документам 2025",
    "العربية والبحث الدلالي متعدد اللغات",
    "SLACK #eng-incidents P0 outage @oncall-sre",
    "zero\u200bwidth\u0007control\u00adchars and NBSP\u00a0spacing",
    "SQLite WAL mode PRAGMA synchronous=NORMAL busy_timeout=5000",
    "gRPC DEADLINE_EXCEEDED vs UNAVAILABLE retry policy",
    "SELECT chunk_ord, doc_id FROM spatial_chunks WHERE section_id = 's1';",
    "https://api.example.com/v2/users?role=admin&active=true#top",
    "$1,234,567.89 + 42.5% - [USD] (EUR) {JPY}",
    "antidisestablishmentarianism pneumonoultramicroscopicsilicovolcanoconiosis",
    Array.from({ length: 600 }, (_, i) => `tok${i % 37}`).join(" "),
  ];
  for (let i = 0; i < 95; i++) {
    base.push(
      `Multilingual synthetic query #${i}: camelCaseToken${i}, snake_case_${i % 13}, hyphen-word-${i % 9}, 中文短语${i % 11}, café-${i}`,
    );
  }
  return base;
}

function sampleSnapshotDocs(
  snapshotDir: string,
  limit = 4,
): Array<{ doc_id: string; title: string }> {
  const db = new DatabaseSync(path.join(snapshotDir, "spatial.sqlite"), { readOnly: true });
  try {
    return db
      .prepare(
        "SELECT doc_id, title FROM documents WHERE title IS NOT NULL AND length(trim(title)) > 3 LIMIT ?",
      )
      .all(limit) as Array<{ doc_id: string; title: string }>;
  } finally {
    db.close();
  }
}

test("[V3.1] SparseQueryEncoder WordPiece + Safetensors 100% parity on 125 diverse queries", (t) => {
  if (!SPARSE_MODEL_DIR || !fs.existsSync(SPARSE_MODEL_DIR)) {
    t.skip("Local sparse model unavailable (set AR_SPARSE_MODEL_DIR or mount shared models)");
    return;
  }
  if (!fs.existsSync(VENV_PYTHON)) {
    t.skip(`Local Python .venv unavailable at ${VENV_PYTHON}`);
    return;
  }

  const queries = buildDiverseSparseQueries();
  assert.ok(queries.length >= 120);

  const tLoad0 = performance.now();
  const encoder = new SparseQueryEncoder(SPARSE_MODEL_DIR);
  const tsLoadMs = performance.now() - tLoad0;

  const pyOut = runPythonJson<{
    vecs: Array<Record<string, number>>;
    tokens: string[][];
    token_ids: number[][];
  }>(
    `
import json, sys
from agent_retrieval.storage.sprs_transformers import TransformerSparseEncoder
payload = json.load(sys.stdin)
enc = TransformerSparseEncoder(payload["model_dir"], device="cpu")
vecs = []
toks = []
tids = []
for q in payload["queries"]:
    d = enc.encode_query_dict(q)
    vecs.append({str(int(k)): float(v) for k, v in d.items()})
    toks.append(list(enc.tokenizer.tokenize(q)))
    ids = enc.tokenizer(q, truncation=True, max_length=512, return_token_type_ids=False)["input_ids"]
    tids.append([int(x) for x in ids])
print(json.dumps({"vecs": vecs, "tokens": toks, "token_ids": tids}))
`,
    { model_dir: SPARSE_MODEL_DIR, queries },
  );

  const tEnc0 = performance.now();
  let exactTokenIdMatches = 0;
  let exactVecMatches = 0;

  for (let i = 0; i < queries.length; i++) {
    const q = queries[i]!;
    assert.deepEqual(encoder.tokenize(q), pyOut.tokens[i]!, `WordPiece tokens mismatch on query[${i}]: ${q}`);
    assert.deepEqual(encoder.encodeIds(q), pyOut.token_ids[i]!, `Token IDs mismatch on query[${i}]: ${q}`);
    exactTokenIdMatches++;

    const tsDict = encoder.encodeQueryDict(q);
    const tsTyped = encoder.encodeQueryTyped(q);
    const pyDict = pyOut.vecs[i]!;

    const tsKeys = Object.keys(tsDict)
      .map((k) => Number(k))
      .sort((a, b) => a - b);
    const pyKeys = Object.keys(pyDict)
      .map((k) => Number(k))
      .sort((a, b) => a - b);
    assert.deepEqual(tsKeys, pyKeys, `Sparse term keys mismatch on query[${i}]: ${q}`);

    for (const k of tsKeys) {
      const diff = Math.abs(tsDict[k]! - pyDict[String(k)]!);
      assert.ok(diff <= 1e-6, `Sparse weight diff=${diff} at term=${k} on query[${i}]`);
    }
    assert.equal(tsTyped.termIds.length, tsKeys.length);
    exactVecMatches++;
  }
  const tsEncMs = performance.now() - tEnc0;
  assert.deepEqual(encoder.encodeQueryDict(""), {});

  console.log(
    `[V3.1] SparseQueryEncoder parity: ${exactTokenIdMatches}/${queries.length} token_ids, ` +
      `${exactVecMatches}/${queries.length} vectors (load=${tsLoadMs.toFixed(1)}ms, ` +
      `encode=${tsEncMs.toFixed(2)}ms = ${(tsEncMs / queries.length).toFixed(3)}ms/q)`,
  );
});

test("[V3.2] Sag2Analyzer, expand_terms & validate_graph pure TS checks & Python parity", async (t) => {
  const queries = buildDiverseSparseQueries();

  const expandInput = {
    question: "What temperature threshold triggers Safety Valve V-9 emergency shutdown?",
    limit: 12,
    maxCandidateChunks: 500,
    nChunks: 15141,
    seeds: [
      {
        chunk_id: "c1",
        score: 0.92,
        body: "Emergency Operating Manual. Safety Valve V-9 triggers automatic emergency shutdown at 420 Fahrenheit. Relief System Alpha monitors valve pressure.",
      },
      {
        chunk_id: "c2",
        score: 0.61,
        body: "Secondary Cooling Loop prevents overheating. Emergency shutdown procedure notifies Control Room Alpha.",
      },
    ],
  };

  const validGraph: DecomposeSlotGraph = {
    action: "decompose",
    slots: [
      {
        slot_id: "?q1",
        target_type: "entity",
        description: "company that developed AlphaGo",
        depends_on: [],
        question_spans: ["company that developed AlphaGo"],
      },
      {
        slot_id: "?q2",
        target_type: "location",
        description: "headquarters of ?q1",
        depends_on: ["?q1"],
        question_spans: ["headquarters of"],
      },
    ],
    terminal_slot: "?q2",
  };

  const badGraph: DecomposeSlotGraph = {
    action: "decompose",
    slots: [
      {
        slot_id: "?q1",
        target_type: "entity",
        description: "Unanchored SecretCorp facility in ?q2",
        depends_on: ["?q2"],
        question_spans: ["not in question"],
      },
      {
        slot_id: "?q2",
        target_type: "location",
        description: "Location in Europe",
        depends_on: ["?q1"],
        question_spans: ["where is it"],
      },
    ],
    terminal_slot: "?missing",
  };

  const graphQuestion = "Where is the headquarters of the company that developed AlphaGo located? where is it";

  const analyzer = getSharedSag2Analyzer();
  assert.equal(ANALYZER_VERSION, "sag2-analyzer-v1");
  assert.ok(analyzer.stopwords.size > 0);
  analyzer.warmup();

  // Pure TS checks runnable on any CI runner without Python or external models
  assert.deepEqual(analyzer.tokens("Safety Relief Valve V-9!"), ["safety", "relief", "valve", "v-9"]);
  assert.ok(analyzer.tokens("北京冬奥会短道速滑冠军是谁").length >= 3);

  const wordDf: Record<string, number> = {
    safety: 50,
    valve: 45,
    automatic: 120,
    emergency: 80,
    shutdown: 65,
    fahrenheit: 20,
    temperature: 90,
    threshold: 70,
    triggers: 110,
    "420": 12,
    cooling: 60,
    loop: 40,
    overheating: 15,
    operating: 100,
    manual: 140,
    monitors: 55,
    pressure: 85,
    system: 300,
    alpha: 35,
    relief: 42,
    secondary: 75,
    prevents: 50,
    procedure: 95,
    notifies: 18,
    control: 130,
    room: 160,
  };
  const phraseDfMap: Record<string, number> = {
    "Safety Valve": 9,
    "Safety Valve V-9": 4,
    "Emergency Operating Manual": 5,
    "Relief System Alpha": 3,
    "Secondary Cooling Loop": 6,
    "Control Room Alpha": 4,
  };

  const tsExpand = runExpandTerms(
    {
      question: expandInput.question,
      seeds: expandInput.seeds,
      limit: expandInput.limit,
      maxCandidateChunks: expandInput.maxCandidateChunks,
    },
    {
      nChunks: expandInput.nChunks,
      analyze: (text) => analyzer.tokens(text),
      termDf: (terms) => Object.fromEntries(terms.map((term) => [term, wordDf[term] ?? 10])),
      phraseDf: (phrases) => ({
        ok: true,
        df: phrases.map((ph) => phraseDfMap[ph.join(" ")] ?? 7),
      }),
      maxCandidatesPerPhrase: expandInput.maxCandidateChunks,
      phraseCandidateCounts: (phrases) => Object.fromEntries(Array.from(phrases).map((p) => [p, 10])),
    },
  );
  assert.equal(tsExpand.ok, true);
  if (tsExpand.ok) {
    assert.ok(tsExpand.terms.length > 0 && tsExpand.terms.length <= expandInput.limit);
    for (let i = 1; i < tsExpand.terms.length; i++) {
      assert.ok(tsExpand.terms[i - 1]!.score >= tsExpand.terms[i]!.score);
    }
  }

  assert.deepEqual(validateDecomposeGraph(graphQuestion, validGraph), []);
  const badErrs = validateDecomposeGraph(graphQuestion, badGraph);
  assert.ok(badErrs.includes("cycle"));
  assert.ok(badErrs.includes("forward_reference"));
  assert.ok(badErrs.includes("terminal_slot"));

  await t.test("Python parity across 125 queries, expand_terms & validate_graph", (sub) => {
    if (!fs.existsSync(VENV_PYTHON)) {
      sub.skip(`Local Python .venv unavailable at ${VENV_PYTHON}`);
      return;
    }

    const pyOut = runPythonJson<{
      tokens: string[][];
      expand_terms: Array<{ term: string; kind: string; score: number; df: number }>;
      valid_errs: string[];
      bad_errs: string[];
    }>(
      `
import json, sys
from agent_retrieval.contracts import (
    Envelope, ExpandTermsRequest, ExpansionSeed, PhraseStats, RequestMeta, TermStats
)
from agent_retrieval.storage.analyzer import get_analyzer
from agent_retrieval.strategy.expand import ExpandDeps, run_expand_terms
from agent_retrieval.strategy.decompose import Slot, SlotGraph, validate_graph

payload = json.load(sys.stdin)
an = get_analyzer("sag2-analyzer-v1")
toks = [an.tokens(q) for q in payload["queries"]]

exp_in = payload["expand_input"]
meta = RequestMeta(request_id="parity", corpus_id="parity", index_ref="parity")
word_df = {"safety": 50, "valve": 45, "automatic": 120, "emergency": 80, "shutdown": 65, "fahrenheit": 20, "temperature": 90, "threshold": 70, "triggers": 110, "420": 12, "cooling": 60, "loop": 40, "overheating": 15, "operating": 100, "manual": 140, "monitors": 55, "pressure": 85, "system": 300, "alpha": 35, "relief": 42, "secondary": 75, "prevents": 50, "procedure": 95, "notifies": 18, "control": 130, "room": 160}
phrase_df_map = {
    "Safety Valve": 9,
    "Safety Valve V-9": 4,
    "Emergency Operating Manual": 5,
    "Relief System Alpha": 3,
    "Secondary Cooling Loop": 6,
    "Control Room Alpha": 4,
}
def py_analyze(ver, text):
    return Envelope.ok(an.tokens(text))
def py_term_stats(req):
    return Envelope.ok(TermStats(
        index_ref="parity",
        analyzer_version="sag2-analyzer-v1",
        n_chunks=exp_in["nChunks"],
        avg_chunk_len=50.0,
        df={t: word_df.get(t, 10) for t in req.terms},
        tf={},
        chunk_len={},
    ))
def py_phrase_stats(req):
    dfs = []
    for ph_toks in req.phrases:
        dfs.append(phrase_df_map.get(" ".join(ph_toks), 7))
    return Envelope.ok(PhraseStats(index_ref="parity", analyzer_version="sag2-analyzer-v1", n_chunks=exp_in["nChunks"], df=dfs))
def py_phrase_cands(m, phrases):
    return Envelope.ok({p: 10 for p in phrases})

req = ExpandTermsRequest(
    meta=meta,
    question=exp_in["question"],
    seeds=[ExpansionSeed(**s) for s in exp_in["seeds"]],
    limit=exp_in["limit"],
    max_candidate_chunks=exp_in["maxCandidateChunks"],
)
env = run_expand_terms(req, ExpandDeps(
    analyze=py_analyze,
    term_stats=py_term_stats,
    phrase_stats=py_phrase_stats,
    max_candidates_per_phrase=exp_in["maxCandidateChunks"],
    phrase_candidate_counts=py_phrase_cands,
))
exp_out = [
    {"term": item.term, "kind": item.kind, "score": float(item.score), "df": int(item.df)}
    for item in env.data.terms
]

g_ok = SlotGraph(
    action=payload["valid_graph"]["action"],
    slots=[Slot(**s) for s in payload["valid_graph"]["slots"]],
    terminal_slot=payload["valid_graph"]["terminal_slot"],
)
g_bad = SlotGraph(
    action=payload["bad_graph"]["action"],
    slots=[Slot(**s) for s in payload["bad_graph"]["slots"]],
    terminal_slot=payload["bad_graph"]["terminal_slot"],
)
print(json.dumps({
    "tokens": toks,
    "expand_terms": exp_out,
    "valid_errs": sorted(validate_graph(payload["graph_question"], g_ok)),
    "bad_errs": sorted(validate_graph(payload["graph_question"], g_bad)),
}, ensure_ascii=False))
`,
      { queries, expand_input: expandInput, valid_graph: validGraph, bad_graph: badGraph, graph_question: graphQuestion },
    );

    const t0 = performance.now();
    for (let i = 0; i < queries.length; i++) {
      assert.deepEqual(analyzer.tokens(queries[i]!), pyOut.tokens[i]!, `SAG2 token mismatch at [${i}]`);
    }
    const dt = performance.now() - t0;

    if (tsExpand.ok) {
      assert.equal(tsExpand.terms.length, pyOut.expand_terms.length);
      for (let i = 0; i < tsExpand.terms.length; i++) {
        assert.equal(tsExpand.terms[i]!.term, pyOut.expand_terms[i]!.term);
        assert.equal(tsExpand.terms[i]!.kind, pyOut.expand_terms[i]!.kind);
        assert.equal(tsExpand.terms[i]!.df, pyOut.expand_terms[i]!.df);
        assert.ok(Math.abs(tsExpand.terms[i]!.score - pyOut.expand_terms[i]!.score) <= 1e-12);
      }
    }

    assert.deepEqual(validateDecomposeGraph(graphQuestion, validGraph), pyOut.valid_errs);
    assert.deepEqual(badErrs, pyOut.bad_errs);

    console.log(
      `[V3.2] Sag2Analyzer parity: ${queries.length}/${queries.length} exact (${(dt / queries.length).toFixed(3)}ms/q), ` +
        `expand_terms=${pyOut.expand_terms.length}/${pyOut.expand_terms.length} exact, validate_graph parity=OK`,
    );
  });
});

test("[V3.3] arspinv_napi.node bit-identical Top-50 parity on EnterpriseRAG 512K (1.11M chunks)", async (t) => {
  const invPath = SNAPSHOTS.enterpriserag_512k
    ? path.join(SNAPSHOTS.enterpriserag_512k, "neural_sparse.inv")
    : "";
  if (!invPath || !fs.existsSync(invPath) || !SPARSE_MODEL_DIR || !fs.existsSync(VENV_PYTHON)) {
    t.skip("Local 512K snapshot, sparse model, or .venv unavailable");
    return;
  }

  const queries = [
    "kubernetes pod eviction OOMKilled memory limits",
    "database connection pool exhausted timeout production outage",
    "incident postmortem rollback canary deployment latency p99",
    "authentication JWT token expired 401 unauthorized",
    "PostgreSQL deadlock vacuum lock wait query plan",
    "TLS certificate renewal ACME DNS-01 validation failed",
    "Kafka consumer lag rebalance partition offset reset",
    "Redis cluster MOVED slot failover Sentinel quorum",
    "Terraform state lock S3 DynamoDB conflict force-unlock",
    "Prometheus alertmanager silence regex matcher receiver",
    "Elasticsearch shard unassigned disk watermark circuit breaker",
    "Docker overlay2 inode exhaustion disk space cleanup",
    "gRPC HTTP/2 GOAWAY keepalive ping timeout",
    "React SSR hydration mismatch useEffect cleanup",
    "PyTorch CUDA out of memory gradient checkpointing fp16",
    "OpenTelemetry traceparent W3C context propagation header",
    "Nginx 502 bad gateway upstream prematurely closed connection",
    "Ansible Vault decrypt playbook SSH ControlMaster timeout",
    "Vault sealed unseal shamir key share rotation",
    "Snowflake warehouse auto-suspend micro-partition pruning",
  ];

  const encoder = new SparseQueryEncoder(SPARSE_MODEL_DIR);
  const queryVecs = queries.map((q) => {
    const tv = encoder.encodeQueryTyped(q);
    return {
      q,
      termIds: Array.from(tv.termIds),
      weights: Array.from(tv.weights),
    };
  });

  // Also test restricted-allowed sets: small <=256 (seek_ge) & large >256 (TAAT bitmask)
  const smallAllowed = [0, 7, 42, 128, 1024, 5500, 19999, 88888, 250000, 500000, 999999];
  const largeAllowed = Array.from({ length: 600 }, (_, i) => i * 173 + 5);

  const pyOut = runPythonJson<{
    num_docs: number;
    unrestricted: Array<Array<[number, number]>>;
    small_allowed: Array<[number, number]>;
    large_allowed: Array<[number, number]>;
    py_mean_ms: number;
  }>(
    `
import json, time, sys
from pathlib import Path
from agent_retrieval.storage.sparse_inverted_index import SparseInvertedIndex
payload = json.load(sys.stdin)
idx = SparseInvertedIndex(Path(payload["inv_path"]))
unrestricted = []
t0 = time.perf_counter()
for qv in payload["query_vecs"]:
    q_dict = {int(t): float(w) for t, w in zip(qv["termIds"], qv["weights"])}
    hits = idx.query(q_dict, topk=50, allowed_chunk_ords=None)
    unrestricted.append([[int(h.pk), float(h.score)] for h in hits])
t_total = (time.perf_counter() - t0) * 1000.0
q0 = {int(t): float(w) for t, w in zip(payload["query_vecs"][0]["termIds"], payload["query_vecs"][0]["weights"])}
small = [[int(h.pk), float(h.score)] for h in idx.query(q0, topk=50, allowed_chunk_ords=set(payload["small_allowed"]))]
large = [[int(h.pk), float(h.score)] for h in idx.query(q0, topk=50, allowed_chunk_ords=set(payload["large_allowed"]))]
num_docs = idx.num_docs
idx.close()
print(json.dumps({
    "num_docs": num_docs,
    "unrestricted": unrestricted,
    "small_allowed": small,
    "large_allowed": large,
    "py_mean_ms": t_total / max(1, len(payload["query_vecs"])),
}))
`,
    { inv_path: invPath, query_vecs: queryVecs, small_allowed: smallAllowed, large_allowed: largeAllowed },
  );

  const idx = ArspinvIndex.openReadOnly(invPath);
  try {
    const stats = idx.stats;
    assert.equal(stats.numDocs, pyOut.num_docs);
    assert.ok(stats.numDocs > 1_100_000);

    const tSync0 = performance.now();
    for (let i = 0; i < queryVecs.length; i++) {
      const qv = encoder.encodeQueryTyped(queryVecs[i]!.q);
      const tsHits = idx.query(qv, 50, null);
      const pyHits = pyOut.unrestricted[i]!;
      assert.equal(tsHits.length, pyHits.length, `Top-50 count mismatch at query[${i}]`);
      for (let r = 0; r < tsHits.length; r++) {
        assert.equal(tsHits[r]!.pk, pyHits[r]![0], `pk mismatch at query[${i}] rank=${r}`);
        assert.equal(tsHits[r]!.score, pyHits[r]![1], `bit-identical score mismatch at query[${i}] rank=${r}`);
      }
    }
    const syncMeanMs = (performance.now() - tSync0) / queryVecs.length;

    const q0Typed = encoder.encodeQueryTyped(queryVecs[0]!.q);
    const asyncHits = await idx.queryAsync(q0Typed, 50, null);
    assert.equal(asyncHits.length, pyOut.unrestricted[0]!.length);
    for (let r = 0; r < asyncHits.length; r++) {
      assert.equal(asyncHits[r]!.pk, pyOut.unrestricted[0]![r]![0]);
      assert.equal(asyncHits[r]!.score, pyOut.unrestricted[0]![r]![1]);
    }

    const smallHits = idx.query(q0Typed, 50, new Set(smallAllowed));
    assert.deepEqual(
      smallHits.map((h) => [h.pk, h.score]),
      pyOut.small_allowed,
    );

    const largeHits = idx.query(q0Typed, 50, new Set(largeAllowed));
    assert.deepEqual(
      largeHits.map((h) => [h.pk, h.score]),
      pyOut.large_allowed,
    );

    const emptyHits = idx.query(q0Typed, 50, new Set());
    assert.deepEqual(emptyHits, []);

    console.log(
      `[V3.3] arspinv_napi.node 512K (${stats.numDocs} docs): 20/20 bit-identical Top-50 + seek_ge/TAAT | ` +
        `N-API mean=${syncMeanMs.toFixed(2)}ms vs PY=${pyOut.py_mean_ms.toFixed(2)}ms`,
    );
  } finally {
    idx.close();
  }
});

test("[V3.4] Full M3 RPC & multi_condition_search Top-15 parity + startup speedup across MuSiQue, LoCoMo & 512K", async (t) => {
  if (
    !fs.existsSync(VENV_PYTHON) ||
    !SPARSE_MODEL_DIR ||
    !SNAPSHOTS.musique ||
    !fs.existsSync(SNAPSHOTS.musique) ||
    !SNAPSHOTS.locomo ||
    !fs.existsSync(SNAPSHOTS.locomo) ||
    !SNAPSHOTS.enterpriserag_512k ||
    !fs.existsSync(SNAPSHOTS.enterpriserag_512k)
  ) {
    t.skip("Local MuSiQue/LoCoMo/512K snapshots, sparse model, or .venv unavailable");
    return;
  }
  const tsClient = new M3BridgeClient({
    engine: "ts",
    env: { AR_M3_MOCK_JEV: "1" },
    defaultTimeoutsMs: { open_snapshot: 120_000, multi_condition_search: 30_000 },
  });
  const pyClient = new M3BridgeClient({
    engine: "python",
    env: { AR_M3_MOCK_JEV: "1" },
    defaultTimeoutsMs: { open_snapshot: 120_000, multi_condition_search: 30_000 },
  });

  try {
    // 1. Ping & RPC utility methods parity
    const [tsPing, pyPing] = await Promise.all([tsClient.ping(), pyClient.ping()]);
    assert.equal(tsPing.status, "ok");
    assert.equal(pyPing.status, "ok");
    assert.equal(tsPing.pid, process.pid);
    assert.notEqual(pyPing.pid, process.pid);

    const encTexts = ["Kubernetes OOMKilled pod eviction", "北京冬奥会短道速滑"];
    const [tsEnc, pyEnc] = await Promise.all([
      tsClient.encodeNeuralSparse({ texts: encTexts, mode: "query" }),
      pyClient.encodeNeuralSparse({ texts: encTexts, mode: "query" }),
    ]);
    assert.deepEqual(tsEnc.vectors, pyEnc.vectors);

    const jevReq = {
      query: "What pressure triggers Safety Valve V-9?",
      corpus_version: "test",
      sections: [
        { id: "s1", heading_path: "Safety", text: "Valve V-9 triggers at 350 psi." },
        { id: "s2", heading_path: "Intro", text: "General overview." },
      ],
      mock_scores: { s1: 0.91, s2: 0.04 },
    };
    const [tsJev, pyJev] = await Promise.all([
      tsClient.jevScoreSections(jevReq),
      pyClient.jevScoreSections(jevReq),
    ]);
    assert.equal(tsJev.mode, pyJev.mode);
    assert.equal(tsJev.results.length, pyJev.results.length);
    for (let i = 0; i < tsJev.results.length; i++) {
      assert.equal(tsJev.results[i]!.id, pyJev.results[i]!.id);
      assert.equal(tsJev.results[i]!.action, pyJev.results[i]!.action);
    }

    const slotReq = {
      question: "Who founded the company that acquired GitHub?",
      slots: [
        { slot_id: "q1", question_template: "Acquirer of GitHub", depends_on: [], status: "active" as const },
        { slot_id: "q2", question_template: "Founder of <q1>", depends_on: ["q1"], status: "pending" as const },
      ],
    };
    const [tsVal, pyVal] = await Promise.all([
      tsClient.validateSlotGraph(slotReq),
      pyClient.validateSlotGraph(slotReq),
    ]);
    assert.deepEqual(tsVal, pyVal);

    const entReq = {
      doc_id: "doc_test",
      chunk_id: "chk_test",
      text: "Check #eng-incidents with JIRA ENG-402 and email sre@example.com on May 2025.",
      persist_to_sqlite: false,
    };
    const [tsEnt, pyEnt] = await Promise.all([
      tsClient.extractEntities(entReq),
      pyClient.extractEntities(entReq),
    ]);
    assert.deepEqual(
      tsEnt.mentions.map((m) => [m.mention, m.entity_type, m.normalized_key]),
      pyEnt.mentions.map((m) => [m.mention, m.entity_type, m.normalized_key]),
    );

    // 2. Snapshots open_snapshot + multi_condition_search parity
    const muDocs = sampleSnapshotDocs(SNAPSHOTS.musique, 4);
    const erbDocs = sampleSnapshotDocs(SNAPSHOTS.enterpriserag_512k, 4);

    const suiteCases: Array<{
      dataset: keyof typeof SNAPSHOTS;
      snapshotDir: string;
      cases: Array<{ name: string; req: Record<string, unknown> }>;
    }> = [
      {
        dataset: "musique",
        snapshotDir: SNAPSHOTS.musique,
        cases: [
          {
            name: "bm25_single",
            req: {
              reason: "v3_mu_bm25",
              profile: "statistical_bm25_v1",
              top_k: 15,
              enable_sag2: true,
              enable_jev_rerank: false,
              sub_queries: [
                {
                  qi_id: "qi_1",
                  target_slot_id: "?q0_root",
                  qi_text: muDocs[0]!.title,
                  conditions: [
                    {
                      condition_id: "c1",
                      strictness_tier: "MODERATE",
                      lexical_chunk_query: muDocs[0]!.title,
                      title_terms: muDocs[0]!.title.split(/\s+/).slice(0, 2),
                    },
                  ],
                },
              ],
            },
          },
          {
            name: "neural_sparse",
            req: {
              reason: "v3_mu_sparse",
              profile: "neural_sparse_opensearch_v1",
              top_k: 15,
              enable_sag2: true,
              enable_jev_rerank: false,
              sub_queries: [
                {
                  qi_id: "qi_1",
                  target_slot_id: "?q0_root",
                  qi_text: `When was ${muDocs[0]!.title} founded or born?`,
                  conditions: [
                    {
                      condition_id: "c1",
                      strictness_tier: "MODERATE",
                      lexical_chunk_query: `When was ${muDocs[0]!.title} founded or born?`,
                    },
                  ],
                },
              ],
            },
          },
          {
            name: "adaptive_hybrid",
            req: {
              reason: "v3_mu_hybrid",
              profile: "adaptive_hybrid",
              original_query: `${muDocs[0]!.title} ${muDocs[1]!.title}`,
              top_k: 15,
              enable_sag2: true,
              enable_jev_rerank: false,
              sub_queries: [
                {
                  qi_id: "qi_1",
                  target_slot_id: "slot_a",
                  qi_text: muDocs[0]!.title,
                  conditions: [{ condition_id: "c1", strictness_tier: "STRICT", lexical_chunk_query: muDocs[0]!.title }],
                },
                {
                  qi_id: "qi_2",
                  target_slot_id: "slot_b",
                  qi_text: `${muDocs[1]!.title} university award`,
                  conditions: [
                    {
                      condition_id: "c2",
                      strictness_tier: "MODERATE",
                      lexical_chunk_query: `${muDocs[1]!.title} university award`,
                    },
                  ],
                },
              ],
            },
          },
        ],
      },
      {
        dataset: "locomo",
        snapshotDir: SNAPSHOTS.locomo,
        cases: [
          {
            name: "bm25_conv",
            req: {
              reason: "v3_loc_bm25",
              profile: "statistical_bm25_v1",
              top_k: 15,
              enable_sag2: true,
              enable_jev_rerank: false,
              sub_queries: [
                {
                  qi_id: "qi_1",
                  target_slot_id: "slot_1",
                  qi_text: "Melanie pottery painting charity run",
                  conditions: [
                    {
                      condition_id: "c1",
                      strictness_tier: "MODERATE",
                      lexical_chunk_query: "Melanie pottery painting charity run",
                    },
                  ],
                },
                {
                  qi_id: "qi_2",
                  target_slot_id: "slot_2",
                  qi_text: "Caroline adoption counseling LGBTQ support",
                  conditions: [
                    {
                      condition_id: "c2",
                      strictness_tier: "MODERATE",
                      lexical_chunk_query: "Caroline adoption counseling LGBTQ support",
                    },
                  ],
                },
              ],
            },
          },
          {
            name: "adaptive_hybrid_rg",
            req: {
              reason: "v3_loc_hybrid_rg",
              profile: "adaptive_hybrid",
              original_query: "Melanie pottery class Paris Jon dance studio",
              top_k: 15,
              enable_sag2: true,
              enable_jev_rerank: false,
              sub_queries: [
                {
                  qi_id: "qi_1",
                  target_slot_id: "slot_1",
                  qi_text: "Melanie pottery",
                  conditions: [
                    {
                      condition_id: "c1",
                      strictness_tier: "LOOSE_REGEX",
                      lexical_chunk_query: "Melanie pottery",
                      ripgrep_pattern: "pottery",
                    },
                  ],
                },
                {
                  qi_id: "qi_2",
                  target_slot_id: "slot_2",
                  qi_text: "Jon dance studio Gina",
                  conditions: [
                    {
                      condition_id: "c2",
                      strictness_tier: "MODERATE",
                      lexical_chunk_query: "Jon dance studio Gina",
                    },
                  ],
                },
              ],
            },
          },
        ],
      },
      {
        dataset: "enterpriserag_512k",
        snapshotDir: SNAPSHOTS.enterpriserag_512k,
        cases: [
          {
            name: "erb_bm25",
            req: {
              reason: "v3_erb_bm25",
              profile: "statistical_bm25_v1",
              top_k: 15,
              enable_sag2: true,
              enable_jev_rerank: false,
              sub_queries: [
                {
                  qi_id: "qi_1",
                  target_slot_id: "?q0_root",
                  qi_text: "kubernetes pod eviction OOMKilled memory",
                  conditions: [
                    {
                      condition_id: "c1",
                      strictness_tier: "MODERATE",
                      lexical_chunk_query: "kubernetes pod eviction OOMKilled memory",
                    },
                  ],
                },
              ],
            },
          },
          {
            name: "erb_sparse",
            req: {
              reason: "v3_erb_sparse",
              profile: "neural_sparse_opensearch_v1",
              top_k: 15,
              enable_sag2: true,
              enable_jev_rerank: false,
              sub_queries: [
                {
                  qi_id: "qi_1",
                  target_slot_id: "?q0_root",
                  qi_text: "database connection pool exhausted timeout production outage",
                  conditions: [
                    {
                      condition_id: "c1",
                      strictness_tier: "MODERATE",
                      lexical_chunk_query: "database connection pool exhausted timeout production outage",
                    },
                  ],
                },
              ],
            },
          },
          {
            name: "erb_adaptive_hybrid",
            req: {
              reason: "v3_erb_hybrid",
              profile: "adaptive_hybrid",
              original_query: "postmortem incident root cause rollback latency p99",
              top_k: 15,
              enable_sag2: true,
              enable_jev_rerank: false,
              sub_queries: [
                {
                  qi_id: "qi_1",
                  target_slot_id: "slot_1",
                  qi_text: erbDocs[0]!.title,
                  conditions: [
                    {
                      condition_id: "c1",
                      strictness_tier: "STRICT",
                      lexical_chunk_query: erbDocs[0]!.title,
                    },
                  ],
                },
                {
                  qi_id: "qi_2",
                  target_slot_id: "slot_2",
                  qi_text: "postmortem incident root cause rollback",
                  conditions: [
                    {
                      condition_id: "c2",
                      strictness_tier: "MODERATE",
                      lexical_chunk_query: "postmortem incident root cause rollback",
                    },
                  ],
                },
              ],
            },
          },
        ],
      },
    ];

    for (const suite of suiteCases) {
      assert.ok(fs.existsSync(suite.snapshotDir), `Missing snapshot ${suite.snapshotDir}`);
      const pyT0 = performance.now();
      const pyOpen = await pyClient.openSnapshot({
        snapshot_dir: suite.snapshotDir,
        open_sparse: true,
        preload_sparse: true,
      });
      const pyOpenMs = performance.now() - pyT0;

      const tsT0 = performance.now();
      const tsOpen = await tsClient.openSnapshot({
        snapshot_dir: suite.snapshotDir,
        open_sparse: true,
        preload_sparse: true,
      });
      const tsOpenMs = performance.now() - tsT0;

      assert.equal(tsOpen.doc_count, pyOpen.doc_count);
      assert.equal(tsOpen.chunk_count, pyOpen.chunk_count);
      assert.equal(tsOpen.neural_sparse_ready, pyOpen.neural_sparse_ready);

      const timings: string[] = [];
      for (const sc of suite.cases) {
        const req = { snapshot_dir: suite.snapshotDir, ...sc.req };
        const qTsT0 = performance.now();
        const tsRes = await tsClient.multiConditionSearch(req as never);
        const qTsMs = performance.now() - qTsT0;

        const qPyT0 = performance.now();
        const pyRes = await pyClient.multiConditionSearch(req as never);
        const qPyMs = performance.now() - qPyT0;

        assert.deepEqual(
          tsRes.results.slice(0, 15).map((h) => h.chunk_id),
          pyRes.results.slice(0, 15).map((h) => h.chunk_id),
          `Top-15 parity mismatch in ${suite.dataset}/${sc.name}`,
        );
        assert.equal(tsRes.total_candidates, pyRes.total_candidates);
        assert.equal(tsRes.sag2_hops_executed, pyRes.sag2_hops_executed);
        assert.equal(
          tsRes.matched_wiki_cards?.length ?? 0,
          pyRes.matched_wiki_cards?.length ?? 0,
        );
        timings.push(`${sc.name}:TS=${qTsMs.toFixed(1)}ms/PY=${qPyMs.toFixed(1)}ms`);
      }

      console.log(
        `[V3.4] ${suite.dataset} open_snapshot TS=${tsOpenMs.toFixed(1)}ms vs PY=${pyOpenMs.toFixed(1)}ms | ` +
          `${suite.cases.length}/${suite.cases.length} Top-15 EXACT (${timings.join(", ")})`,
      );
    }
  } finally {
    await tsClient.close();
    await pyClient.close();
  }
});

test("[V3.5] M3BridgeClient AR_SEARCH_ENGINE switching & V3.5 SparseDocumentEncoderBackend contract", async () => {
  const hasNativeArspinv = fs.existsSync(
    path.join(REPO_ROOT, "native", "arspinv_napi", "build", "arspinv_napi.node"),
  );
  const defaultClient = new M3BridgeClient();
  assert.equal(defaultClient.engineMode, hasNativeArspinv ? "ts" : "python");
  await defaultClient.close();

  const autoClient = new M3BridgeClient({ env: { AR_SEARCH_ENGINE: "auto" } });
  assert.equal(autoClient.engineMode, hasNativeArspinv ? "ts" : "python");
  await autoClient.close();

  const pyCmdClient = new M3BridgeClient({ command: "python3" });
  assert.equal(pyCmdClient.engineMode, "python");
  await pyCmdClient.close();

  const pyEnvClient = new M3BridgeClient({ env: { AR_SEARCH_ENGINE: "python" } });
  assert.equal(pyEnvClient.engineMode, "python");
  await pyEnvClient.close();

  const tsEnvClient = new M3BridgeClient({ env: { AR_SEARCH_ENGINE: "ts" } });
  assert.equal(tsEnvClient.engineMode, "ts");
  const ping = await tsEnvClient.ping();
  assert.equal(ping.pid, process.pid);
  await tsEnvClient.close();

  assert.throws(() => new M3BridgeClient({ env: { AR_SEARCH_ENGINE: "invalid_engine" } }), /Unsupported AR_SEARCH_ENGINE/);

  // Verify V3.5 NativeAddonSparseDocEncoder wrapper + TsSearchEngine document encoding hook
  const mockAddon = {
    createEngine: () => ({ id: "mock-cuda-engine" }),
    encodeDocumentsBatch: (_eng: unknown, texts: readonly string[]) =>
      texts.map(() => ({
        termIds: new Int32Array([101, 2054]),
        weights: new Float32Array([0.85, 0.42]),
      })),
    destroyEngine: () => {},
    capabilities: () => ({ backend: "cuda" as const, device: "cuda:0", vocabSize: 105879, maxLength: 512 }),
  };

  const docBackend: SparseDocumentEncoderBackend = new NativeAddonSparseDocEncoder(
    mockAddon,
    SPARSE_MODEL_DIR ?? "mock-sparse-model",
  );
  const engine = new TsSearchEngine({ sparseDocEncoder: docBackend });
  try {
    const ping = engine.ping();
    assert.equal(ping.status, "ok");
    assert.equal(ping.pid, process.pid);

    const jev = await engine.jevScoreSections({
      query: "What pressure triggers Valve V-9?",
      corpus_version: "unit",
      sections: [
        { id: "s1", heading_path: "Safety", text: "Valve V-9 triggers at 350 psi." },
        { id: "s2", heading_path: "Intro", text: "Overview section." },
      ],
      mock_scores: { s1: 0.91, s2: 0.04 },
    });
    assert.equal(jev.mode, "mock");
    assert.equal(jev.results[0]?.action, "PROMOTE");
    assert.equal(jev.results[1]?.action, "DEMOTE");

    const slotRes = engine.validateSlotGraph({
      question: "Who founded the company that acquired GitHub?",
      slots: [
        { slot_id: "q1", question_template: "company that acquired GitHub", depends_on: [], status: "active" },
        { slot_id: "q2", question_template: "who founded {q1}", depends_on: ["q1"], status: "pending" },
      ],
    });
    assert.equal(slotRes.valid, true);
    assert.deepEqual(slotRes.ready_slot_ids, ["q1"]);

    const entRes = engine.extractEntities({
      doc_id: "doc_unit",
      chunk_id: "chk_unit",
      text: "Check #eng-incidents and email sre@example.com on May 2025.",
      persist_to_sqlite: false,
    });
    assert.ok(entRes.mentions.length >= 2);

    const docVecs = await engine.encodeNeuralSparse({
      texts: ["Emergency safety valve pressure check"],
      mode: "document",
      top_k_terms: 64,
    });
    assert.equal(docVecs.mode, "document");
    assert.equal(docVecs.device, "cuda:0");
    assert.equal(docVecs.vectors.length, 1);
    assert.ok(Math.abs(docVecs.vectors[0]!["101"]! - 0.85) < 1e-6);
  } finally {
    engine.close();
  }
});

test("[V3.5b] Live native sparse_cuda_napi.node document encoding bridge", async (t) => {
  if (!SPARSE_MODEL_DIR) {
    t.skip("SPARSE_MODEL_DIR not mounted (set AR_SPARSE_MODEL_DIR)");
    return;
  }
  const paths = resolveNativeSparseDocLibraryPaths({ repoRoot: REPO_ROOT });
  if (!paths.napiAddonPath || (!paths.sharedLibPath && !paths.cpuLibPath)) {
    t.skip("Native sparse_cuda_napi.node or libsparse_*_engine.so not built");
    return;
  }

  const probed = tryCreateNativeSparseDocEncoder({ modelDir: SPARSE_MODEL_DIR });
  assert.ok(probed.encoder, probed.reason ?? "Expected live native sparse document encoder");
  const engine = new TsSearchEngine({
    env: { AR_SPARSE_MODEL_DIR: SPARSE_MODEL_DIR },
    sparseDocEncoder: probed.encoder,
  });
  try {
    const res = await engine.encodeNeuralSparse({
      texts: [
        "Emergency safety valve V-9 shuts down Primary Loop A at 710 Celsius.",
        "海马体实体索引精确锚定原文 UTF-8 字节偏移坐标。",
      ],
      mode: "document",
      top_k_terms: 64,
      max_length: 128,
    });
    assert.equal(res.mode, "document");
    assert.equal(res.vectors.length, 2);
    for (const vec of res.vectors) {
      const keys = Object.keys(vec);
      assert.ok(keys.length >= 8 && keys.length <= 64, `Expected 8..64 sparse terms, got ${keys.length}`);
      for (const k of keys) {
        assert.ok(Number.isFinite(vec[k]) && vec[k]! > 0);
      }
    }
  } finally {
    engine.close();
  }
});
