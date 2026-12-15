/**
 * Pi Retrieval Harness Adapter (`.pi/extensions/retrieval-harness.ts`)
 *
 * Thin `@earendil-works/pi-coding-agent` extension wrapper delegating all stateful
 * orchestration, multi-layer settle verification, and tool execution to `L3 src/harness/`
 * and atomic retrieval operations to `L2.5 src/primitives/`.
 */

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import {
  Bm25SearchToolInputSchema,
  Bm25SearchToolNoLwInputSchema,
  DispatchBreakthroughSubagentSchema,
  ProgressiveDisclosureSchema,
  SubmitReflectionSchema,
  UpdateSlotGraphSchema,
  UpdateSlotGraphToolInputSchema,
  type Bm25SearchToolInput,
  type DispatchBreakthroughSubagentInput,
  type ProgressiveDisclosureInput,
  type SubmitReflectionInput,
  type UpdateSlotGraph,
  type UpdateSlotGraphToolInput,
} from "../../src/primitives/schemas.ts";
import {
  buildDistinctTopDocumentsSummary,
  buildInducedDocumentSectionMap,
} from "../../src/primitives/batch-preview.ts";
import {
  ComputeHelperEventSchema,
  ComputeHelperSchema,
  evaluateSafeMathExpression,
  executeComputeHelper,
  type ComputeHelperInput,
} from "../../src/harness/compute-provider.ts";
import {
  handleBeforeAgentStart,
  handleContext,
  handleContextWithSystem,
  handleSessionShutdown,
  handleToolCall,
  handleTurnEnd,
} from "../../src/harness/context-and-tool-hooks.ts";
import {
  createDefaultJevSemanticVerifier,
  type DefaultJevSemanticVerifierOptions,
  type SemanticClassifierFn,
  type SemanticVerifierResult,
  type VerifierCheckParams,
} from "../../src/harness/jev-semantic-verifier.ts";
import {
  executeComputeHelperTool,
  executeDispatchSubagentTool,
  executeQueryEntityLedgerTool,
  executeReadNodeTool,
  executeSubmitReflectionTool,
  executeUpdateSlotGraphTool,
  HARNESS_AUX_TOOL_META,
} from "../../src/harness/read-and-aux-tool-executors.ts";
import {
  enforceSandboxReadJail,
  type HarnessExecutionTelemetry,
  type LlmTokenTurnRecord,
  type ReadTraceRecord,
  type RetrievalHarnessExtensionOptions,
  type RetrievalHarnessRuntimeHandle,
  type SearchTraceRecord,
} from "../../src/harness/sandbox-and-telemetry.ts";
import {
  buildBm25SearchToolMetadata,
  executeBm25SearchTool,
} from "../../src/harness/search-tool-executor.ts";
import { HarnessSessionContext } from "../../src/harness/session-context.ts";
import { handleBeforeSettle } from "../../src/harness/settle-verification-pipeline.ts";
import {
  substituteSlotChainInSearchRequest,
  type SlotSubstitutionSummary,
} from "../../src/harness/slot-utils.ts";

export {
  Bm25SearchToolInputSchema,
  Bm25SearchToolNoLwInputSchema,
  buildDistinctTopDocumentsSummary,
  buildInducedDocumentSectionMap,
  ComputeHelperEventSchema,
  ComputeHelperSchema,
  createDefaultJevSemanticVerifier,
  DispatchBreakthroughSubagentSchema,
  enforceSandboxReadJail,
  evaluateSafeMathExpression,
  executeComputeHelper,
  ProgressiveDisclosureSchema,
  SubmitReflectionSchema,
  substituteSlotChainInSearchRequest,
  UpdateSlotGraphSchema,
  UpdateSlotGraphToolInputSchema,
  type Bm25SearchToolInput,
  type ComputeHelperInput,
  type DefaultJevSemanticVerifierOptions,
  type DispatchBreakthroughSubagentInput,
  type HarnessExecutionTelemetry,
  type LlmTokenTurnRecord,
  type ProgressiveDisclosureInput,
  type ReadTraceRecord,
  type RetrievalHarnessExtensionOptions,
  type RetrievalHarnessRuntimeHandle,
  type SearchTraceRecord,
  type SemanticClassifierFn,
  type SemanticVerifierResult,
  type SlotSubstitutionSummary,
  type SubmitReflectionInput,
  type UpdateSlotGraph,
  type UpdateSlotGraphToolInput,
  type VerifierCheckParams,
};

export function createRetrievalHarnessExtension(
  options: RetrievalHarnessExtensionOptions = {},
): (pi: ExtensionAPI) => void {
  return function registerRetrievalHarnessExtension(pi: ExtensionAPI): void {
    const hctx = new HarnessSessionContext(options);
    if (typeof pi.setThinkingLevel === "function") {
      hctx.setSessionThinkingLevel = (level) => pi.setThinkingLevel(level);
    }

    pi.on("before_agent_start", (event) => handleBeforeAgentStart(hctx, event));
    pi.on("context", (event) => handleContext(hctx, event));
    pi.on("context_with_system", (event) => handleContextWithSystem(hctx, event));
    pi.on("tool_call", (event, ctx) => handleToolCall(hctx, event, ctx));
    pi.on("turn_end", (event, ctx) =>
      handleTurnEnd(hctx, event, ctx, (customType, data) => pi.appendEntry(customType, data)),
    );
    pi.on("agent_before_settle", (event) => handleBeforeSettle(hctx, event));
    pi.on("session_shutdown", () => handleSessionShutdown(hctx));

    const bm25Meta = buildBm25SearchToolMetadata(hctx);
    pi.registerTool({
      ...bm25Meta,
      execute: (toolCallId, params, signal) =>
        executeBm25SearchTool(hctx, toolCallId, params, signal),
    });

    pi.registerTool({
      ...HARNESS_AUX_TOOL_META.readNode,
      execute: (toolCallId, params, signal) =>
        executeReadNodeTool(hctx, toolCallId, params, signal),
    });

    if (hctx.flags.enable_revocable_controller) {
      pi.registerTool({
        ...HARNESS_AUX_TOOL_META.submitReflection,
        execute: (toolCallId, params, signal, _onUpdate, ctx) =>
          executeSubmitReflectionTool(hctx, toolCallId, params, signal, ctx.cwd, ctx.signal),
      });
    }

    if (hctx.enableComputeHelper) {
      pi.registerTool({
        ...HARNESS_AUX_TOOL_META.computeHelper,
        execute: (toolCallId, params, signal) =>
          executeComputeHelperTool(hctx, toolCallId, params, signal),
      });
    }

    if (hctx.slotGraphEnabled) {
      pi.registerTool({
        ...HARNESS_AUX_TOOL_META.updateSlotGraph,
        execute: (toolCallId, params, signal, _onUpdate, ctx) =>
          executeUpdateSlotGraphTool(hctx, toolCallId, params, signal, ctx.cwd, ctx.signal),
      });
    }

    if (hctx.flags.enable_breakthrough_subagent) {
      pi.registerTool({
        ...HARNESS_AUX_TOOL_META.dispatchSubagent,
        execute: (toolCallId, params, signal) =>
          executeDispatchSubagentTool(hctx, toolCallId, params, signal),
      });
    }

    if (typeof hctx.store.queryKgEvents === "function" && hctx.store.hasKgEvents?.() === true) {
      pi.registerTool({
        ...HARNESS_AUX_TOOL_META.queryEntityLedger,
        execute: (toolCallId, params) => executeQueryEntityLedgerTool(hctx, toolCallId, params),
      });
    }
  };
}

export default createRetrievalHarnessExtension();
