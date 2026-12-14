/**
 * Barrel exports for the pure TypeScript 4-pass Hippocampal Entity-Wiki compiler (`wiki/index.ts`).
 */

export * from "./models.ts";
export {
  atomicWriteFile,
  canonicalJson,
  computeLineByteIndex,
  DEAD_END_STATES,
  dumpJsonlLine,
  FAILURE_STATES,
  GENERIC_RESOLUTION_STOPWORDS,
  LineByteIndex,
  mapWithConcurrency,
  normalizeLifecycleState,
  normPhrase,
  parseJsonObject,
  parseSortableIsoDate,
  SHARED_MEDIA_LINE_RE,
  slugify,
  SRC_CITE_RE,
  VALID_STATES,
} from "./common.ts";
export {
  attachCanonicalMetadata,
  buildPartitionIdentityAliasMap,
  CANONICAL_SOURCE_TYPES,
  CANONICAL_STATUSES,
  extractCanonicalMetadata,
  extractRefIds,
  formatCanonicalBadge,
  parseCreatedDate,
  type CanonicalDocLike,
  type CanonicalMetadataRecord,
  type CanonicalSourceType,
  type CanonicalStatus,
} from "./canonical-metadata.ts";
export {
  type ModelUsageStats,
  WikiCachedLlmClient,
  type WikiCachedLlmClientOptions,
  WikiFatalLlmError,
  type WikiLlmCompleteParams,
} from "./llm-client.ts";
export {
  bm25BlindQueryPool,
  buildSlidingWindows,
  type DocSliceRef,
  formatNumberedLines,
  type ParsedFactCacheEntry,
  type PartitionMetaEntry,
  type PartitionPlan,
  type QueryLike,
  resolvePartitionPlan,
  segmentDocLineRanges,
  type SlidingWindowUnit,
} from "./planner.ts";
export {
  buildKgEventsForNode,
  attachPrimaryDocMetadata,
  type KgTimelineEventRow,
  renderDisambigCardDoc,
  renderWikiCardDoc,
} from "./render.ts";
export {
  type CompileWikiOptions,
  type CompileWikiReport,
  compileWikiBenchmark,
  WikiCompiler,
} from "./compiler.ts";
