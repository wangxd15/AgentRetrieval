/**
 * L3 Full-Agentic Runner Adapter (`adapters/l3-agent-runner.ts`).
 *
 * Bridges `StratifiedQueryRequest["agentRunner"]` (`L2.5`) onto the full Pi
 * `createRetrievalAgentSession` (`L3` Harness) while preserving layer isolation.
 */

import fs from "node:fs";
import path from "node:path";
import { createRetrievalAgentSession } from "../../session-runner.ts";
import type { StratifiedQueryRequest, StratifiedQueryResult } from "../primitives/stratified-retrieval.ts";
import type { LocalSpatialZvecBackend } from "../search/local-spatial-backend.ts";
import { resolveRepoRoot } from "../shared/runtime-paths.ts";
import type { SpatialStore } from "../storage/types.ts";

export interface L3AgentRunnerOptions {
  store: SpatialStore;
  backend: LocalSpatialZvecBackend;
  modelId?: string;
  implicitDocIdScope?: Set<string> | string[];
  maxWallClockMs?: number;
  repoRoot?: string;
}

/**
 * Safely populate `process.env` from `<repoRoot>/.env` and `<repoRoot>/agent/.env`
 * without overriding already-set variables and without logging values.
 */
export function loadRepoDotEnvSafely(repoRoot: string = resolveRepoRoot()): void {
  for (const candidate of [path.join(repoRoot, ".env"), path.join(repoRoot, "agent", ".env")]) {
    if (!fs.existsSync(candidate)) continue;
    const lines = fs.readFileSync(candidate, "utf-8").split(/\r?\n/);
    for (const raw of lines) {
      const trimmed = raw.trim();
      if (!trimmed || trimmed.startsWith("#")) continue;
      const eq = trimmed.indexOf("=");
      if (eq <= 0) continue;
      const key = trimmed.slice(0, eq).trim();
      if (!key || process.env[key] !== undefined) continue;
      let val = trimmed.slice(eq + 1).trim();
      if (
        (val.startsWith("\"") && val.endsWith("\"")) ||
        (val.startsWith("'") && val.endsWith("'"))
      ) {
        val = val.slice(1, -1);
      }
      process.env[key] = val;
    }
  }
}

export function createL3AgentRunner(
  options: L3AgentRunnerOptions,
): NonNullable<StratifiedQueryRequest["agentRunner"]> {
  return async (req) => {
    const startedAt = Date.now();
    loadRepoDotEnvSafely(options.repoRoot);

    const assembled = await createRetrievalAgentSession({
      useAutonomousW14: true,
      useLiveGlm53: true,
      agentModelId: req.llm?.modelId ?? options.modelId,
      store: options.store,
      backend: options.backend,
      implicitDocIdScope: options.implicitDocIdScope,
      blindSandboxMode: true,
      quiet: true,
      ...(options.maxWallClockMs !== undefined
        ? { budgetOverrides: { max_wall_clock_ms: options.maxWallClockMs } }
        : {}),
    });

    try {
      await assembled.session.prompt(req.cleanQuery);
      const answerText = (
        assembled.runtime.cleanFinalAnswerText ??
        assembled.session.getLastAssistantText() ??
        ""
      ).trim();
      const receipts = options.store.getIssuedReceipts();
      return {
        mode: "agent",
        effectiveMode: "agent",
        cleanQuery: req.cleanQuery,
        ...(req.effectiveScope ? { scope: req.effectiveScope } : {}),
        timingMs: Date.now() - startedAt,
        ...(answerText ? { answer: answerText } : {}),
        citations: receipts.map((r) => `${r.doc_id}:${r.receipt_id}`),
      } satisfies StratifiedQueryResult;
    } finally {
      try {
        assembled.session.dispose();
      } finally {
        if (assembled.sandboxDir) {
          fs.rmSync(assembled.sandboxDir, { recursive: true, force: true });
        }
      }
    }
  };
}
