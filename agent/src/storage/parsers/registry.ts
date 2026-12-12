/**
 * Pluggable Document Parser Registry & Spatial Record Indexer (`storage/parsers/registry.ts`)
 */

import { createHash } from "node:crypto";
import type { ByteRange, DocTreeNode, NormalizedCorpusDoc } from "../../contracts/storage.ts";
import type { DocumentParserRegistryLike, IndexedChunkEntry, StoredCorpusDocument } from "../types.ts";
import { chunkByteInterval } from "./chunker.ts";
import {
  ConversationDocumentParser,
  parseAiConversationSections,
  resolveMessageEffectiveHint,
} from "./conversation-parser.ts";
import { JsonDocumentParser, parseJsonDocSections } from "./json-parser.ts";
import {
  extractYamlFrontmatter,
  MarkdownDocumentParser,
  parseMarkdownSections,
} from "./markdown-parser.ts";
import type {
  DocumentParser,
  ParsedDocumentSections,
  PlannedSectionEntry,
  ResolvedLineageSpan,
} from "./types.ts";

export {
  ConversationDocumentParser,
  extractYamlFrontmatter,
  JsonDocumentParser,
  MarkdownDocumentParser,
  parseAiConversationSections,
  parseJsonDocSections,
  parseMarkdownSections,
  resolveMessageEffectiveHint,
  type DocumentParser,
  type ParsedDocumentSections,
  type PlannedSectionEntry,
  type ResolvedLineageSpan,
};

export class FlatTextDocumentParser implements DocumentParser {
  readonly name = "flat_text";
  readonly docTypes = ["FLAT_TEXT"] as const;

  canParse(doc: NormalizedCorpusDoc): boolean {
    return doc.doc_type === "FLAT_TEXT";
  }

  parse(): ParsedDocumentSections {
    return { sections: [] };
  }
}

export class DocumentParserRegistry implements DocumentParserRegistryLike {
  private readonly parsers: DocumentParser[] = [];

  constructor(initialParsers: readonly DocumentParser[] = []) {
    for (const p of initialParsers) {
      this.parsers.push(p);
    }
  }

  /**
   * Register a custom parser ahead of existing parsers (replacing any existing parser
   * with the same `name`) so extensions can cleanly handle new formats or override defaults.
   */
  register(parser: DocumentParser): void {
    const existingIdx = this.parsers.findIndex((p) => p.name === parser.name);
    if (existingIdx >= 0) {
      this.parsers.splice(existingIdx, 1);
    }
    this.parsers.unshift(parser);
  }

  listParsers(): readonly DocumentParser[] {
    return [...this.parsers];
  }

  resolve(doc: NormalizedCorpusDoc): DocumentParser {
    for (const parser of this.parsers) {
      if (parser.canParse(doc)) {
        return parser;
      }
    }
    return new FlatTextDocumentParser();
  }
}

export const DEFAULT_DOCUMENT_PARSER_REGISTRY = new DocumentParserRegistry([
  new MarkdownDocumentParser(),
  new JsonDocumentParser(),
  new ConversationDocumentParser(),
  new FlatTextDocumentParser(),
]);

/**
 * Pure deterministic parser & UTF-8 spatial chunker (`MARKDOWN`, `FLAT_TEXT`, `JSON_DOC`, `AI_CONVERSATION`).
 * Preserves half-open `Buffer.subarray()` byte invariants and enforces section-scoped chunk neighbor links.
 */
export function indexDocumentToSpatialRecords(
  doc: NormalizedCorpusDoc,
  options: {
    maxChunkBytes?: number;
    chunkOverlapBytes?: number;
    parserRegistry?: DocumentParserRegistryLike;
  } = {},
): StoredCorpusDocument {
  const maxChunkBytes = options.maxChunkBytes ?? 3_200;
  const chunkOverlapBytes = options.chunkOverlapBytes ?? 240;
  const registry = options.parserRegistry ?? DEFAULT_DOCUMENT_PARSER_REGISTRY;

  const rawBuffer = Buffer.from(doc.raw_utf8_text, "utf-8");
  const docVersion = `dv_${createHash("sha256").update(rawBuffer).digest("hex").slice(0, 10)}`;
  const nodes = new Map<string, DocTreeNode>();
  const orderedNodeIds: string[] = [];
  const rootNodeId = `${doc.doc_id}::root`;

  let bodyStartByte = 0;
  const docMetadata: Record<string, unknown> = { ...(doc.native_metadata ?? {}) };
  let plannedSections: PlannedSectionEntry[] = [];
  let resolvedLineage: ResolvedLineageSpan[] = [];
  let skipRootIntroChunking = false;

  const parser = registry.resolve(doc);
  const parsed = parser.parse(rawBuffer, doc, rootNodeId);
  if (parsed.frontmatterMeta) {
    Object.assign(docMetadata, parsed.frontmatterMeta, doc.native_metadata ?? {});
  }
  if (parsed.bodyStartByte !== undefined) {
    bodyStartByte = parsed.bodyStartByte < rawBuffer.length ? parsed.bodyStartByte : 0;
  }
  plannedSections = parsed.sections;
  if (parsed.sourceByteMapJson) {
    docMetadata.source_byte_map_json = parsed.sourceByteMapJson;
  }
  skipRootIntroChunking = Boolean(parsed.skipRootIntroChunking);
  if (parsed.lineageSpans) {
    resolvedLineage = parsed.lineageSpans;
  }

  const firstChildOfRootStart =
    plannedSections.length > 0 ? Math.max(bodyStartByte, plannedSections[0]!.startByte) : rawBuffer.length;
  const rootSelfIntroRange: ByteRange = skipRootIntroChunking
    ? [0, 0]
    : [bodyStartByte, firstChildOfRootStart];

  const rootNode: DocTreeNode = {
    node_id: rootNodeId,
    doc_id: doc.doc_id,
    doc_version: docVersion,
    node_type: "DOCUMENT_ROOT",
    title: doc.title,
    heading_path: doc.title,
    parent_node_id: null,
    prev_sibling_id: null,
    next_sibling_id: null,
    child_node_ids: [],
    child_chunk_ids: [],
    is_derived: false,
    self_intro_byte_range: rootSelfIntroRange,
    full_subtree_byte_range: [0, rawBuffer.length],
    metadata: docMetadata,
  };
  nodes.set(rootNodeId, rootNode);
  orderedNodeIds.push(rootNodeId);

  for (const s of plannedSections) {
    const parentNode = nodes.get(s.parentNodeId)!;
    parentNode.child_node_ids.push(s.nodeId);
    const headingPath = `${parentNode.heading_path} > ${s.title}`;
    const nodeMeta: Record<string, unknown> = s.extraMetadata
      ? { ...docMetadata, ...s.extraMetadata }
      : { ...docMetadata };
    const node: DocTreeNode = {
      node_id: s.nodeId,
      doc_id: doc.doc_id,
      doc_version: docVersion,
      node_type: s.nodeType,
      title: s.title,
      heading_path: headingPath,
      parent_node_id: s.parentNodeId,
      prev_sibling_id: null,
      next_sibling_id: null,
      child_node_ids: [],
      child_chunk_ids: [],
      is_derived: s.isDerived,
      self_intro_byte_range: [s.startByte, s.endByte],
      full_subtree_byte_range: [s.startByte, s.endByte],
      metadata: nodeMeta,
    };
    nodes.set(s.nodeId, node);
    orderedNodeIds.push(s.nodeId);
  }

  for (const node of nodes.values()) {
    const cids = node.child_node_ids;
    for (let i = 0; i < cids.length; i += 1) {
      const child = nodes.get(cids[i]!)!;
      child.prev_sibling_id = i > 0 ? cids[i - 1]! : null;
      child.next_sibling_id = i + 1 < cids.length ? cids[i + 1]! : null;
    }
    if (cids.length > 0 && !(node.node_id === rootNodeId && skipRootIntroChunking)) {
      const firstChild = nodes.get(cids[0]!)!;
      const introStart = node.node_id === rootNodeId ? bodyStartByte : node.full_subtree_byte_range[0];
      node.self_intro_byte_range = [introStart, Math.max(introStart, firstChild.full_subtree_byte_range[0])];
    }
  }

  const allChunks: IndexedChunkEntry[] = [];
  for (const nodeId of orderedNodeIds) {
    const node = nodes.get(nodeId)!;
    const [introStart, introEnd] = node.self_intro_byte_range;
    if (introEnd <= introStart) continue;
    const introPreview = rawBuffer.subarray(introStart, Math.min(introEnd, introStart + 256)).toString("utf-8");
    if (introPreview.trim().length === 0 && node.child_node_ids.length > 0) continue;

    const nodeChunks = chunkByteInterval(
      doc,
      docVersion,
      rawBuffer,
      node,
      introStart,
      introEnd,
      maxChunkBytes,
      chunkOverlapBytes,
      resolvedLineage,
    );
    for (const entry of nodeChunks) {
      node.child_chunk_ids.push(entry.chunk.chunk_id);
      allChunks.push(entry);
    }
  }

  if (allChunks.length === 0 && rawBuffer.length === 0) {
    const emptyChunkId = `${doc.doc_id}::c_0`;
    rootNode.child_chunk_ids.push(emptyChunkId);
    allChunks.push({
      chunk: {
        chunk_id: emptyChunkId,
        doc_id: doc.doc_id,
        doc_version: docVersion,
        section_id: rootNodeId,
        ord_in_section: 0,
        heading_path: doc.title,
        raw_utf8_text: "",
        indexed_text: `[${doc.title}]\n`,
        byte_range: [0, 0],
        spatial_links: {
          prev_chunk_id: null,
          next_chunk_id: null,
          section_node_id: rootNodeId,
          doc_id: doc.doc_id,
        },
      },
      termStats: new Map(),
      bodyTokenLength: 0,
    });
  }

  // Wire prev_chunk_id / next_chunk_id strictly within each section (`null` across section boundaries!)
  for (let i = 0; i < allChunks.length; i += 1) {
    const cur = allChunks[i]!.chunk;
    const prev = i > 0 ? allChunks[i - 1]!.chunk : null;
    const next = i + 1 < allChunks.length ? allChunks[i + 1]!.chunk : null;
    cur.spatial_links.prev_chunk_id =
      prev && prev.section_id === cur.section_id ? prev.chunk_id : null;
    cur.spatial_links.next_chunk_id =
      next && next.section_id === cur.section_id ? next.chunk_id : null;
  }

  return {
    doc,
    docVersion,
    rawBuffer,
    rootNodeId,
    nodes,
    orderedNodeIds,
    chunks: allChunks,
  };
}
