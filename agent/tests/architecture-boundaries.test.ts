import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import {
  ConcurrentSearchRequestSchema,
  createDefaultBudgetLedger,
  EntityWikiCardSchema,
  M3BridgeRpcRequestSchema,
  NormalizedCorpusDocSchema,
  ReadReceiptSchema,
  resolveHarnessFeatureFlags,
  SCHEMA_VERSION,
  validateContract,
  type AbstentionMode,
  type ExactSearchBackend,
  type RetrievalPolicy,
  type ScopeFilter,
} from "../src/contracts/core-schemas.ts";
import {
  extractOutermostJsonObject,
  mapGlmThinkingToPiLevel,
  resolveRepoRoot,
} from "../src/llm/provider-setup.ts";
import { boundedSlice as facadeBoundedSlice } from "../src/harness/bounded-slice.ts";
import { buildEffectiveHarnessConfig } from "../src/harness/effective-config.ts";
import { buildPromptFingerprintBundle } from "../src/harness/prompt-fingerprint.ts";
import { boundedSlice as directSharedBoundedSlice } from "../src/shared/bounded-slice.ts";
import { resolveRepoRoot as sharedResolveRepoRoot } from "../src/shared/runtime-paths.ts";
import {
  buildAttributionReport,
  DualLoopHarnessEvolver,
  type PatchTarget,
  type TraceSource,
} from "../src/evolution/index.ts";

interface ImportEdge {
  fromFile: string;
  fromDomain: string;
  toRelPath: string;
  toDomain: string;
}

function walkTsFiles(dir: string, out: string[] = []): string[] {
  if (!fs.existsSync(dir)) return out;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (entry.name === "node_modules" || entry.name === ".git") continue;
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      walkTsFiles(full, out);
    } else if (entry.isFile() && entry.name.endsWith(".ts")) {
      out.push(full);
    }
  }
  return out;
}

function domainOf(agentRelativePath: string): string {
  const parts = agentRelativePath.split(path.sep);
  if (parts[0] === "src" && parts.length >= 2) {
    return `src/${parts[1]}`;
  }
  return parts[0]!;
}

function collectDomainEdges(agentRoot: string): ImportEdge[] {
  const tsFiles = [
    ...walkTsFiles(path.join(agentRoot, "src")),
    ...walkTsFiles(path.join(agentRoot, ".pi")),
  ];
  const edges: ImportEdge[] = [];
  const importPattern = /(?:^|\n)\s*(?:import|export)\s+(?:type\s+)?(?:[^"'`\n]*?\s+from\s+)?["'](\.[^"'\n]+)["']/g;

  for (const absFile of tsFiles) {
    const relFromAgent = path.relative(agentRoot, absFile);
    const fromDomain = domainOf(relFromAgent);
    const content = fs.readFileSync(absFile, "utf8");
    // Strip block comments and line comments to prevent false matches in docstrings
    const stripped = content
      .replace(/\/\*[\s\S]*?\*\//g, "")
      .replace(/^\s*\/\/.*$/gm, "");

    for (const match of stripped.matchAll(importPattern)) {
      const specifier = match[1]!;
      const resolved = path.normalize(path.join(path.dirname(relFromAgent), specifier));
      const toDomain = domainOf(resolved);
      if (toDomain !== fromDomain) {
        edges.push({
          fromFile: relFromAgent,
          fromDomain,
          toRelPath: resolved,
          toDomain,
        });
      }
    }
  }
  return edges;
}

function findForbidden(
  edges: readonly ImportEdge[],
  fromDomain: string,
  forbiddenTargets: readonly string[],
): ImportEdge[] {
  const forbiddenSet = new Set(forbiddenTargets);
  return edges.filter((e) => e.fromDomain === fromDomain && forbiddenSet.has(e.toDomain));
}

test("[Arch-Boundary-1] L0/L1/L2 static dependency DAG rules hold with zero cycles", () => {
  const agentRoot = path.resolve(import.meta.dirname, "..");
  const edges = collectDomainEdges(agentRoot);
  assert.ok(edges.length > 0, "expected non-empty cross-domain import graph");

  const sharedForbidden = [
    "src/storage",
    "src/retrieval",
    "src/primitives",
    "src/search",
    "src/harness",
    "src/llm",
    "src/evolution",
    "src/eval-metrics",
    "src/benchmarks",
    ".pi",
    "eval",
    "scripts",
  ];
  assert.deepEqual(
    findForbidden(edges, "src/shared", sharedForbidden),
    [],
    "src/shared (L0) must not import higher domain layers",
  );

  assert.deepEqual(
    findForbidden(edges, "src/contracts", sharedForbidden),
    [],
    "src/contracts must not import implementation or eval layers",
  );

  const storageForbidden = [
    "src/retrieval",
    "src/primitives",
    "src/search",
    "src/harness",
    "src/llm",
    "src/evolution",
    ".pi",
    "eval",
    "scripts",
  ];
  assert.deepEqual(
    findForbidden(edges, "src/storage", storageForbidden),
    [],
    "src/storage (L1) must not depend on retrieval, harness, llm, or eval",
  );

  const retrievalForbidden = [
    "src/llm",
    "src/harness",
    "src/evolution",
    ".pi",
    "eval",
    "scripts",
  ];
  assert.deepEqual(
    findForbidden(edges, "src/retrieval", retrievalForbidden),
    [],
    "src/retrieval (L2) must stay free of llm, harness, evolution, pi, and eval imports",
  );

  const primitivesForbidden = [
    "src/harness",
    "src/llm",
    "src/evolution",
    ".pi",
    "eval",
    "scripts",
  ];
  assert.deepEqual(
    findForbidden(edges, "src/primitives", primitivesForbidden),
    [],
    "src/primitives (L2.5) must stay free of harness, llm, pi, and eval imports",
  );

  // Zero bidirectional cycles between any two src/* domains (specifically guards harness <-> llm)
  const srcPairs = new Set<string>();
  for (const e of edges) {
    if (e.fromDomain.startsWith("src/") && e.toDomain.startsWith("src/")) {
      srcPairs.add(`${e.fromDomain}=>${e.toDomain}`);
    }
  }
  const cycles: string[] = [];
  for (const pair of srcPairs) {
    const [a, b] = pair.split("=>") as [string, string];
    if (a < b && srcPairs.has(`${b}=>${a}`)) {
      cycles.push(`${a} <-> ${b}`);
    }
  }
  assert.deepEqual(cycles, [], `detected bidirectional cycles across src/* domains: ${cycles.join(", ")}`);
  assert.equal(srcPairs.has("src/harness=>src/llm"), false);
  assert.equal(srcPairs.has("src/llm=>src/harness"), false);
});

test("[Arch-Boundary-2] core-schemas barrel & provider-setup facades preserve compatibility + new neutral contracts", () => {
  assert.equal(SCHEMA_VERSION, "1.5.0");
  assert.equal(resolveHarnessFeatureFlags("V4_SELECTIVE_ENHANCEMENTS").enable_lightweight_verifier, true);
  assert.equal(createDefaultBudgetLedger().max_search_calls, 12);

  assert.equal(
    validateContract(M3BridgeRpcRequestSchema, {
      rpc_version: SCHEMA_VERSION,
      request_id: "req_arch_1",
      method: "ping",
      params: {},
    }),
    true,
  );
  assert.ok(ReadReceiptSchema);
  assert.ok(EntityWikiCardSchema);
  assert.ok(NormalizedCorpusDocSchema);
  assert.ok(ConcurrentSearchRequestSchema);

  // Type-level & runtime smoke check for new domain-neutral Step 1.1 contracts
  const scope: ScopeFilter = {
    collections: ["papers"],
    dirs: ["2026/"],
    extensions: [".md", ".pdf"],
    languages: ["en", "zh"],
    tags: ["systems"],
  };
  const mode: AbstentionMode = "best_effort";
  const policy: RetrievalPolicy = {
    abstentionMode: mode,
    inlineSearchPreviewHits: 0,
    readBatchSize: 8,
    enableSlotGraphFsm: true,
    enablePreDeliveryEvaluator: true,
    enableCleanContextFinalizer: true,
    enableProvenanceGuard: false,
  };
  const exactStub: ExactSearchBackend = {
    name: "rg",
    isAvailable: () => true,
    search: async () => [],
  };
  assert.equal(scope.collections?.[0], "papers");
  assert.equal(policy.abstentionMode, "best_effort");
  assert.equal(exactStub.name, "rg");

  // Compatibility checks across shared/ and provider-setup facades
  assert.equal(resolveRepoRoot(), sharedResolveRepoRoot());
  assert.equal(mapGlmThinkingToPiLevel("max"), "high");
  assert.deepEqual(extractOutermostJsonObject('prefix {"ok": 1} suffix'), { ok: 1 });
  assert.equal(facadeBoundedSlice, directSharedBoundedSlice);
  assert.equal(directSharedBoundedSlice("hello world", { maxChars: 20 }).text, "hello world");

  const fp = buildPromptFingerprintBundle({
    systemPrompt: { text: "sys", source: "repo_default" },
    preDeliveryEvaluator: { text: "pde", source: "repo_default" },
    cleanContextFinalizer: { text: "cnf", source: "repo_default" },
  });
  const cfg = buildEffectiveHarnessConfig({
    preset: "PRODUCTION_AUTONOMOUS",
    stagePreset: "V4_SELECTIVE_ENHANCEMENTS",
    lexicalProfile: "adaptive_hybrid",
    disableLocalWindow: false,
    inlineSearchPreviewHits: 0,
    enableSlotGraphFsm: true,
    enablePreDeliveryEvaluator: true,
    enableCleanContextFinalizer: true,
    enableProvenanceGuard: false,
    enableLegacyWrapUpBlock: false,
    answerableOnly: false,
    prompts: fp,
  });
  assert.equal(cfg.schema_version, "1.0.0");
});

test("[Arch-Boundary-3] src/storage internal module graph is acyclic and byte-tree-store.ts stays a thin facade", () => {
  const agentRoot = path.resolve(import.meta.dirname, "..");
  const storageDir = path.join(agentRoot, "src", "storage");
  const storageFiles = walkTsFiles(storageDir);
  assert.ok(storageFiles.length >= 6, "expected decomposed storage modules under src/storage/");

  const facadePath = path.join(storageDir, "byte-tree-store.ts");
  const facadeLines = fs.readFileSync(facadePath, "utf8").split(/\r?\n/).length;
  assert.ok(facadeLines < 60, `byte-tree-store.ts facade must stay < 60 lines (got ${facadeLines})`);

  const adj = new Map<string, string[]>();
  const importPattern = /(?:^|\n)\s*(?:import|export)\s+(?:type\s+)?(?:[^"'`\n]*?\s+from\s+)?["'](\.[^"'\n]+)["']/g;
  for (const absFile of storageFiles) {
    const rel = path.relative(storageDir, absFile);
    const content = fs.readFileSync(absFile, "utf8")
      .replace(/\/\*[\s\S]*?\*\//g, "")
      .replace(/^\s*\/\/.*$/gm, "");
    const targets: string[] = [];
    for (const m of content.matchAll(importPattern)) {
      const resolvedAbs = path.resolve(path.dirname(absFile), m[1]!);
      if (resolvedAbs.startsWith(storageDir + path.sep)) {
        targets.push(path.relative(storageDir, resolvedAbs));
      }
    }
    adj.set(rel, targets);
  }

  const state = new Map<string, "visiting" | "done">();
  const stack: string[] = [];
  const cycles: string[] = [];
  const dfs = (node: string): void => {
    state.set(node, "visiting");
    stack.push(node);
    for (const nxt of adj.get(node) ?? []) {
      const st = state.get(nxt);
      if (st === "visiting") {
        const idx = stack.indexOf(nxt);
        cycles.push([...stack.slice(idx), nxt].join(" -> "));
      } else if (!st) {
        dfs(nxt);
      }
    }
    stack.pop();
    state.set(node, "done");
  };
  for (const node of adj.keys()) {
    if (!state.has(node)) dfs(node);
  }

  assert.deepEqual(cycles, [], `internal cycle detected inside src/storage/: ${cycles.join("; ")}`);
});

test("[Arch-Boundary-4] src/retrieval internal module graph is acyclic and ts-search-engine.ts stays a thin facade", () => {
  const agentRoot = path.resolve(import.meta.dirname, "..");
  const retrievalDir = path.join(agentRoot, "src", "retrieval");
  const retrievalFiles = walkTsFiles(retrievalDir);
  assert.ok(retrievalFiles.length >= 12, "expected decomposed retrieval modules under src/retrieval/");

  const engineFacadePath = path.join(retrievalDir, "ts-search-engine.ts");
  const engineLines = fs.readFileSync(engineFacadePath, "utf8").split(/\r?\n/).length;
  assert.ok(
    engineLines < 350,
    `ts-search-engine.ts facade must stay < 350 lines (got ${engineLines})`,
  );

  const adj = new Map<string, string[]>();
  const importPattern = /(?:^|\n)\s*(?:import|export)\s+(?:type\s+)?(?:[^"'`\n]*?\s+from\s+)?["'](\.[^"'\n]+)["']/g;
  for (const absFile of retrievalFiles) {
    const rel = path.relative(retrievalDir, absFile);
    const content = fs.readFileSync(absFile, "utf8")
      .replace(/\/\*[\s\S]*?\*\//g, "")
      .replace(/^\s*\/\/.*$/gm, "");
    const targets: string[] = [];
    for (const m of content.matchAll(importPattern)) {
      const resolvedAbs = path.resolve(path.dirname(absFile), m[1]!);
      if (resolvedAbs.startsWith(retrievalDir + path.sep)) {
        targets.push(path.relative(retrievalDir, resolvedAbs));
      }
    }
    adj.set(rel, targets);
  }

  assert.equal(
    (adj.get("entity-extractor.ts") ?? []).includes("ts-search-engine.ts"),
    false,
    "entity-extractor.ts must not import ts-search-engine.ts",
  );
  assert.equal(
    (adj.get("slot-graph-validator.ts") ?? []).includes("ts-search-engine.ts"),
    false,
    "slot-graph-validator.ts must not import ts-search-engine.ts",
  );

  const state = new Map<string, "visiting" | "done">();
  const stack: string[] = [];
  const cycles: string[] = [];
  const dfs = (node: string): void => {
    state.set(node, "visiting");
    stack.push(node);
    for (const nxt of adj.get(node) ?? []) {
      const st = state.get(nxt);
      if (st === "visiting") {
        const idx = stack.indexOf(nxt);
        cycles.push([...stack.slice(idx), nxt].join(" -> "));
      } else if (!st) {
        dfs(nxt);
      }
    }
    stack.pop();
    state.set(node, "done");
  };
  for (const node of adj.keys()) {
    if (!state.has(node)) dfs(node);
  }

  assert.deepEqual(cycles, [], `internal cycle detected inside src/retrieval/: ${cycles.join("; ")}`);
});

test("[Arch-Boundary-5] src/primitives isolation, thin Pi harness wrapper, provider-setup decoupling, and acyclic src/harness graph", () => {
  const agentRoot = path.resolve(import.meta.dirname, "..");
  const primitivesDir = path.join(agentRoot, "src", "primitives");
  const harnessDir = path.join(agentRoot, "src", "harness");
  const primitivesFiles = walkTsFiles(primitivesDir);
  const harnessFiles = walkTsFiles(harnessDir);

  assert.ok(primitivesFiles.length >= 3, `expected >= 3 .ts files in src/primitives/, got ${primitivesFiles.length}`);
  assert.ok(harnessFiles.length >= 10, `expected decomposed modules in src/harness/, got ${harnessFiles.length}`);

  const piWrapperPath = path.join(agentRoot, ".pi", "extensions", "retrieval-harness.ts");
  const piWrapperLines = fs.readFileSync(piWrapperPath, "utf8").split(/\r?\n/).length;
  assert.ok(
    piWrapperLines < 220,
    `.pi/extensions/retrieval-harness.ts wrapper must stay < 220 lines (got ${piWrapperLines})`,
  );

  const providerSetupPath = path.join(agentRoot, "src", "llm", "provider-setup.ts");
  const providerContent = fs.readFileSync(providerSetupPath, "utf8");
  const providerLines = providerContent.split(/\r?\n/).length;
  assert.ok(
    providerLines < 750,
    `src/llm/provider-setup.ts must stay < 750 lines (got ${providerLines})`,
  );
  assert.equal(
    /from\s+["'][^"']*harness\//.test(providerContent),
    false,
    "src/llm/provider-setup.ts must stay free of src/harness imports",
  );

  // Zero runtime imports from @earendil-works/pi-coding-agent inside src/primitives or src/harness
  const runtimePiImportRe = /(?:^|\n)\s*import\s+(?!type\b)[^"'\n]*\bfrom\s+["']@earendil-works\/pi-coding-agent["']/;
  for (const absFile of [...primitivesFiles, ...harnessFiles]) {
    const content = fs.readFileSync(absFile, "utf8")
      .replace(/\/\*[\s\S]*?\*\//g, "")
      .replace(/^\s*\/\/.*$/gm, "");
    assert.equal(
      runtimePiImportRe.test(content),
      false,
      `${path.relative(agentRoot, absFile)} must not carry runtime @earendil-works/pi-coding-agent imports`,
    );
  }

  // Zero internal cycles inside src/harness/
  const adj = new Map<string, string[]>();
  const importPattern = /(?:^|\n)\s*(?:import|export)\s+(?:type\s+)?(?:[^"'`\n]*?\s+from\s+)?["'](\.[^"'\n]+)["']/g;
  for (const absFile of harnessFiles) {
    const rel = path.relative(harnessDir, absFile);
    const content = fs.readFileSync(absFile, "utf8")
      .replace(/\/\*[\s\S]*?\*\//g, "")
      .replace(/^\s*\/\/.*$/gm, "");
    const targets: string[] = [];
    for (const m of content.matchAll(importPattern)) {
      const resolvedAbs = path.resolve(path.dirname(absFile), m[1]!);
      if (resolvedAbs.startsWith(harnessDir + path.sep)) {
        targets.push(path.relative(harnessDir, resolvedAbs));
      }
    }
    adj.set(rel, targets);
  }

  const state = new Map<string, "visiting" | "done">();
  const stack: string[] = [];
  const cycles: string[] = [];
  const dfs = (node: string): void => {
    state.set(node, "visiting");
    stack.push(node);
    for (const nxt of adj.get(node) ?? []) {
      const st = state.get(nxt);
      if (st === "visiting") {
        const idx = stack.indexOf(nxt);
        cycles.push([...stack.slice(idx), nxt].join(" -> "));
      } else if (!st) {
        dfs(nxt);
      }
    }
    stack.pop();
    state.set(node, "done");
  };
  for (const node of adj.keys()) {
    if (!state.has(node)) dfs(node);
  }

  assert.deepEqual(cycles, [], `internal cycle detected inside src/harness/: ${cycles.join("; ")}`);
});

test("[Arch-Boundary-6] src/evolution is decoupled from harness, llm, eval, and pi with acyclic internal imports", () => {
  const agentRoot = path.resolve(import.meta.dirname, "..");
  const evolutionDir = path.join(agentRoot, "src", "evolution");
  const evolutionFiles = walkTsFiles(evolutionDir);
  assert.ok(evolutionFiles.length >= 6, `expected >= 6 .ts files in src/evolution/, got ${evolutionFiles.length}`);

  const edges = collectDomainEdges(agentRoot);
  const forbidden = ["src/harness", "src/llm", "eval", ".pi", "scripts"];
  assert.deepEqual(
    findForbidden(edges, "src/evolution", forbidden),
    [],
    "src/evolution must stay free of src/harness, src/llm, eval, .pi, and scripts imports",
  );

  // Zero internal cycles inside src/evolution/
  const adj = new Map<string, string[]>();
  const importPattern = /(?:^|\n)\s*(?:import|export)\s+(?:type\s+)?(?:[^"'`\n]*?\s+from\s+)?["'](\.[^"'\n]+)["']/g;
  for (const absFile of evolutionFiles) {
    const rel = path.relative(evolutionDir, absFile);
    const content = fs.readFileSync(absFile, "utf8")
      .replace(/\/\*[\s\S]*?\*\//g, "")
      .replace(/^\s*\/\/.*$/gm, "");
    const targets: string[] = [];
    for (const m of content.matchAll(importPattern)) {
      const resolvedAbs = path.resolve(path.dirname(absFile), m[1]!);
      if (resolvedAbs.startsWith(evolutionDir + path.sep)) {
        targets.push(path.relative(evolutionDir, resolvedAbs));
      }
    }
    adj.set(rel, targets);
  }

  const state = new Map<string, "visiting" | "done">();
  const stack: string[] = [];
  const cycles: string[] = [];
  const dfs = (node: string): void => {
    state.set(node, "visiting");
    stack.push(node);
    for (const nxt of adj.get(node) ?? []) {
      const st = state.get(nxt);
      if (st === "visiting") {
        const idx = stack.indexOf(nxt);
        cycles.push([...stack.slice(idx), nxt].join(" -> "));
      } else if (!st) {
        dfs(nxt);
      }
    }
    stack.pop();
    state.set(node, "done");
  };
  for (const node of adj.keys()) {
    if (!state.has(node)) dfs(node);
  }

  assert.deepEqual(cycles, [], `internal cycle detected inside src/evolution/: ${cycles.join("; ")}`);

  assert.equal(typeof buildAttributionReport, "function");
  assert.equal(typeof DualLoopHarnessEvolver, "function");
  const mockTraceSource: TraceSource = {
    discoverRuns: () => [],
    loadRunCheckReport: () => undefined,
  };
  const mockPatchTarget: PatchTarget = {
    component: "system_prompt",
    read: () => "prompt",
    write: () => {},
  };
  assert.deepEqual(mockTraceSource.discoverRuns(), []);
  assert.equal(mockPatchTarget.read(), "prompt");
});

test("[Arch-Boundary-7] src/ingest and src/primitives remain Harness-free, Evolution-free, and internally acyclic", () => {
  const agentRoot = path.resolve(import.meta.dirname, "..");
  const ingestDir = path.join(agentRoot, "src", "ingest");
  const primitivesDir = path.join(agentRoot, "src", "primitives");
  const ingestFiles = walkTsFiles(ingestDir);
  const primitivesFiles = walkTsFiles(primitivesDir);

  assert.ok(ingestFiles.length >= 2, `expected >= 2 .ts files in src/ingest/, got ${ingestFiles.length}`);
  assert.ok(primitivesFiles.length >= 5, `expected >= 5 .ts files in src/primitives/, got ${primitivesFiles.length}`);

  const edges = collectDomainEdges(agentRoot);
  const forbidden = ["src/harness", "src/llm", "src/evolution", ".pi", "eval", "scripts"];
  assert.deepEqual(
    findForbidden(edges, "src/ingest", forbidden),
    [],
    "src/ingest must stay free of harness, llm, evolution, pi, eval, and scripts imports",
  );
  assert.deepEqual(
    findForbidden(edges, "src/primitives", [...forbidden, "src/ingest"]),
    [],
    "src/primitives must stay free of ingest, harness, llm, evolution, pi, eval, and scripts imports",
  );

  const checkAcyclic = (dir: string, files: string[], label: string): void => {
    const adj = new Map<string, string[]>();
    const importPattern = /(?:^|\n)\s*(?:import|export)\s+(?:type\s+)?(?:[^"'`\n]*?\s+from\s+)?["'](\.[^"'\n]+)["']/g;
    for (const absFile of files) {
      const rel = path.relative(dir, absFile);
      const content = fs.readFileSync(absFile, "utf8")
        .replace(/\/\*[\s\S]*?\*\//g, "")
        .replace(/^\s*\/\/.*$/gm, "");
      const targets: string[] = [];
      for (const m of content.matchAll(importPattern)) {
        const resolvedAbs = path.resolve(path.dirname(absFile), m[1]!);
        if (resolvedAbs.startsWith(dir + path.sep)) {
          targets.push(path.relative(dir, resolvedAbs));
        }
      }
      adj.set(rel, targets);
    }

    const state = new Map<string, "visiting" | "done">();
    const stack: string[] = [];
    const cycles: string[] = [];
    const dfs = (node: string): void => {
      state.set(node, "visiting");
      stack.push(node);
      for (const nxt of adj.get(node) ?? []) {
        const st = state.get(nxt);
        if (st === "visiting") {
          const idx = stack.indexOf(nxt);
          cycles.push([...stack.slice(idx), nxt].join(" -> "));
        } else if (!st) {
          dfs(nxt);
        }
      }
      stack.pop();
      state.set(node, "done");
    };
    for (const node of adj.keys()) {
      if (!state.has(node)) dfs(node);
    }
    assert.deepEqual(cycles, [], `internal cycle detected inside ${label}: ${cycles.join("; ")}`);
  };

  checkAcyclic(ingestDir, ingestFiles, "src/ingest/");
  checkAcyclic(primitivesDir, primitivesFiles, "src/primitives/");
});

test("[Arch-Boundary-8] src/adapters stays a thin L4 shell and lower layers never import src/adapters or bin", () => {
  const agentRoot = path.resolve(import.meta.dirname, "..");
  const adaptersDir = path.join(agentRoot, "src", "adapters");
  const adaptersFiles = walkTsFiles(adaptersDir);
  assert.ok(adaptersFiles.length >= 2, `expected >= 2 .ts files in src/adapters/, got ${adaptersFiles.length}`);

  const edges = collectDomainEdges(agentRoot);
  const lowerDomains = [
    "src/shared",
    "src/contracts",
    "src/storage",
    "src/retrieval",
    "src/ingest",
    "src/primitives",
    "src/harness",
    "src/llm",
    "src/evolution",
  ];
  for (const dom of lowerDomains) {
    assert.deepEqual(
      findForbidden(edges, dom, ["src/adapters", "bin"]),
      [],
      `${dom} must never import src/adapters or bin`,
    );
  }

  for (const absFile of adaptersFiles) {
    const content = fs.readFileSync(absFile, "utf8");
    assert.equal(
      /storage\/parsers|retrieval\/channels/.test(content),
      false,
      `${path.relative(agentRoot, absFile)} should route through primitives/ingest rather than low-level parser/channel internals`,
    );
  }
});

test("[Arch-Boundary-9] Phase 3 dense modules & Phase 4 UI/RSI adapters uphold zero downward leakage", () => {
  const agentRoot = path.resolve(import.meta.dirname, "..");
  const edges = collectDomainEdges(agentRoot);

  assert.ok(fs.existsSync(path.join(agentRoot, "src/retrieval/embedding-provider.ts")));
  assert.ok(fs.existsSync(path.join(agentRoot, "src/retrieval/dense-zvec-channel.ts")));
  assert.ok(fs.existsSync(path.join(agentRoot, "src/adapters/web-ui-server.ts")));
  assert.ok(fs.existsSync(path.join(agentRoot, "src/adapters/private-rsi-cli.ts")));

  // src/evolution remains isolated from adapters, ingest, primitives, and search
  assert.deepEqual(
    findForbidden(edges, "src/evolution", [
      "src/adapters",
      "src/ingest",
      "src/primitives",
      "src/search",
      "bin",
    ]),
    [],
    "src/evolution must stay decoupled from adapters, ingest, primitives, search, and bin",
  );

  // src/adapters may consume evolution, ingest, primitives, and shared/contracts,
  // but must never import low-level storage internals, retrieval internals, or bin
  assert.deepEqual(
    findForbidden(edges, "src/adapters", [
      "src/retrieval",
      "src/llm",
      "bin",
      "eval",
      "scripts",
    ]),
    [],
    "src/adapters must route through ingest/primitives/l3-agent-runner rather than retrieval/llm/eval internals",
  );
});

test("[Arch-Boundary-10] src/wiki remains Harness-free, LLM-free, Evolution-free, Ingest-free, and internally acyclic", () => {
  const agentRoot = path.resolve(import.meta.dirname, "..");
  const wikiDir = path.join(agentRoot, "src", "wiki");
  const wikiFiles = walkTsFiles(wikiDir);
  assert.ok(wikiFiles.length >= 10, `expected >= 10 .ts files in src/wiki/, got ${wikiFiles.length}`);

  const edges = collectDomainEdges(agentRoot);
  const forbidden = [
    "src/harness",
    "src/llm",
    "src/evolution",
    "src/ingest",
    "src/adapters",
    "src/primitives",
    "src/search",
    ".pi",
    "eval",
    "scripts",
    "bin",
  ];
  assert.deepEqual(
    findForbidden(edges, "src/wiki", forbidden),
    [],
    "src/wiki must stay free of harness, llm, evolution, ingest, adapters, primitives, search, pi, eval, scripts, and bin imports",
  );

  const adj = new Map<string, string[]>();
  const importPattern = /(?:^|\n)\s*(?:import|export)\s+(?:type\s+)?(?:[^"'`\n]*?\s+from\s+)?["'](\.[^"'\n]+)["']/g;
  for (const absFile of wikiFiles) {
    const rel = path.relative(wikiDir, absFile);
    const content = fs.readFileSync(absFile, "utf8")
      .replace(/\/\*[\s\S]*?\*\//g, "")
      .replace(/^\s*\/\/.*$/gm, "");
    const targets: string[] = [];
    for (const m of content.matchAll(importPattern)) {
      const resolvedAbs = path.resolve(path.dirname(absFile), m[1]!);
      if (resolvedAbs.startsWith(wikiDir + path.sep)) {
        targets.push(path.relative(wikiDir, resolvedAbs));
      }
    }
    adj.set(rel, targets);
  }

  const state = new Map<string, "visiting" | "done">();
  const stack: string[] = [];
  const cycles: string[] = [];
  const dfs = (node: string): void => {
    state.set(node, "visiting");
    stack.push(node);
    for (const nxt of adj.get(node) ?? []) {
      const st = state.get(nxt);
      if (st === "visiting") {
        const idx = stack.indexOf(nxt);
        cycles.push([...stack.slice(idx), nxt].join(" -> "));
      } else if (!st) {
        dfs(nxt);
      }
    }
    stack.pop();
    state.set(node, "done");
  };
  for (const node of adj.keys()) {
    if (!state.has(node)) dfs(node);
  }
  assert.deepEqual(cycles, [], `internal cycle detected inside src/wiki/: ${cycles.join("; ")}`);
});
