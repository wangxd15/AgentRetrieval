/**
 * Pluggable Document Parser Contracts (`storage/parsers/types.ts`)
 */

import type { DocTreeNode, NormalizedCorpusDoc, SpatialChunk } from "../../contracts/storage.ts";

export interface PlannedSectionEntry {
  nodeId: string;
  nodeType: DocTreeNode["node_type"];
  level: number;
  title: string;
  startByte: number;
  endByte: number;
  parentNodeId: string;
  isDerived: boolean;
  extraMetadata?: Record<string, unknown>;
}

export interface ResolvedLineageSpan {
  msg: NonNullable<NormalizedCorpusDoc["conversation_lineage"]>[number];
  lineStartByte: number;
  matchStartByte: number;
  matchEndByte: number;
  logicalEndByte: number;
  effectiveHint?: SpatialChunk["epistemic_hint"];
}

export interface ParsedDocumentSections {
  sections: PlannedSectionEntry[];
  bodyStartByte?: number;
  frontmatterMeta?: Record<string, unknown>;
  sourceByteMapJson?: string;
  skipRootIntroChunking?: boolean;
  lineageSpans?: ResolvedLineageSpan[];
}

export interface DocumentParser {
  readonly name: string;
  readonly docTypes: readonly NormalizedCorpusDoc["doc_type"][];
  canParse(doc: NormalizedCorpusDoc): boolean;
  parse(rawBuffer: Buffer, doc: NormalizedCorpusDoc, rootNodeId: string): ParsedDocumentSections;
}
