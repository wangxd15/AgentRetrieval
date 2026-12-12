/**
 * Byte-Exact Interval Chunker with Table Header Repetition & Pure-Body TermStats (`storage/parsers/chunker.ts`)
 */

import type { DocTreeNode, NormalizedCorpusDoc, SpatialChunk } from "../../contracts/storage.ts";
import {
  alignUtf8Floor,
  chooseNaturalUtf8Split,
  isMarkdownTableRow,
  isMarkdownTableSeparator,
  splitBufferIntoLines,
  tokenizeLexicalText,
} from "../byte-utils.ts";
import type { IndexedChunkEntry } from "../types.ts";
import { resolveMessageEffectiveHint } from "./conversation-parser.ts";
import type { ResolvedLineageSpan } from "./types.ts";

const EPISTEMIC_PRIORITY: Record<NonNullable<SpatialChunk["epistemic_hint"]>, number> = {
  TOOL_ERROR_OR_ROLLBACK: 4,
  PROPOSAL_ONLY: 3,
  CONFIRMED_FACT: 2,
  USER_QUERY: 1,
};

export function resolveChunkEpistemicHint(
  doc: NormalizedCorpusDoc,
  resolvedLineage: readonly ResolvedLineageSpan[],
  startByte: number,
  endByte: number,
  rawUtf8Text: string,
): SpatialChunk["epistemic_hint"] {
  let bestHint: SpatialChunk["epistemic_hint"];
  let bestScore = 0;

  const consider = (candidate: SpatialChunk["epistemic_hint"] | undefined): void => {
    if (!candidate) return;
    const score = EPISTEMIC_PRIORITY[candidate];
    if (score > bestScore) {
      bestScore = score;
      bestHint = candidate;
    }
  };

  for (const span of resolvedLineage) {
    if (span.lineStartByte < endByte && span.logicalEndByte > startByte) {
      consider(span.effectiveHint);
    }
  }

  if (!bestHint && doc.conversation_lineage) {
    for (const msg of doc.conversation_lineage) {
      const hint = resolveMessageEffectiveHint(msg);
      if (hint && msg.raw_utf8_text && rawUtf8Text.includes(msg.raw_utf8_text.slice(0, 24))) {
        consider(hint);
      }
    }
  }

  if (!bestHint && doc.doc_type === "AI_CONVERSATION") {
    for (const tag of ["TOOL_ERROR_OR_ROLLBACK", "PROPOSAL_ONLY", "CONFIRMED_FACT", "USER_QUERY"] as const) {
      if (rawUtf8Text.includes(tag)) {
        consider(tag);
      }
    }
  }

  return bestHint;
}

export function makeChunkEntry(
  doc: NormalizedCorpusDoc,
  docVersion: string,
  buf: Buffer,
  node: DocTreeNode,
  startByte: number,
  endByte: number,
  ord: number,
  resolvedLineage: readonly ResolvedLineageSpan[],
  reconstructedTableHeader?: string,
): IndexedChunkEntry {
  const rawUtf8Text = buf.subarray(startByte, endByte).toString("utf-8");
  const chunkId = `${node.node_id}::c_${ord}`;
  const bodyWithTableContext = reconstructedTableHeader
    ? `${reconstructedTableHeader}\n${rawUtf8Text}`
    : rawUtf8Text;
  const bodyForIndexedText =
    doc.doc_type === "AI_CONVERSATION" && (rawUtf8Text.includes("Accessibility Tree") || rawUtf8Text.includes("\t["))
      ? bodyWithTableContext
          .replace(/,?\s*live='(?:polite|assertive|off)'/g, "")
          .replace(/,?\s*atomic(?:='(?:true|false)')?/g, "")
          .replace(/,?\s*relevant='[^']*'/g, "")
      : bodyWithTableContext;
  const indexedText = `[${doc.title} | ${node.heading_path}]\n${bodyForIndexedText}`;

  // Pure-body `termStats` excludes synthetic `[doc.title | node.heading_path]` prefix!
  const tokens = tokenizeLexicalText(bodyWithTableContext);
  const termStats = new Map<string, number>();
  for (const t of tokens) {
    termStats.set(t, (termStats.get(t) ?? 0) + 1);
  }

  const epistemicHint = resolveChunkEpistemicHint(doc, resolvedLineage, startByte, endByte, rawUtf8Text);

  return {
    chunk: {
      chunk_id: chunkId,
      doc_id: doc.doc_id,
      doc_version: docVersion,
      section_id: node.node_id,
      ord_in_section: ord,
      heading_path: node.heading_path,
      raw_utf8_text: rawUtf8Text,
      indexed_text: indexedText,
      reconstructed_table_header: reconstructedTableHeader,
      byte_range: [startByte, endByte],
      epistemic_hint: epistemicHint,
      spatial_links: {
        prev_chunk_id: null,
        next_chunk_id: null,
        section_node_id: node.node_id,
        doc_id: doc.doc_id,
      },
    },
    termStats,
    bodyTokenLength: tokens.length,
  };
}

export function chunkPlainSpan(
  doc: NormalizedCorpusDoc,
  docVersion: string,
  buf: Buffer,
  node: DocTreeNode,
  spanStart: number,
  spanEnd: number,
  startOrd: number,
  maxChunkBytes: number,
  chunkOverlapBytes: number,
  resolvedLineage: readonly ResolvedLineageSpan[],
): IndexedChunkEntry[] {
  const entries: IndexedChunkEntry[] = [];
  let cursor = alignUtf8Floor(buf, spanStart, spanStart);
  let ord = startOrd;

  while (cursor < spanEnd) {
    const end =
      spanEnd - cursor <= maxChunkBytes
        ? spanEnd
        : chooseNaturalUtf8Split(buf, cursor, cursor + maxChunkBytes, spanEnd);

    entries.push(makeChunkEntry(doc, docVersion, buf, node, cursor, end, ord++, resolvedLineage));
    if (end >= spanEnd) break;

    const effectiveOverlap = Math.min(chunkOverlapBytes, Math.max(0, maxChunkBytes - 16));
    const rawNextStart = Math.max(cursor + 1, end - effectiveOverlap);
    cursor = alignUtf8Floor(buf, rawNextStart, cursor + 1);
  }

  return entries;
}

export function chunkByteInterval(
  doc: NormalizedCorpusDoc,
  docVersion: string,
  buf: Buffer,
  node: DocTreeNode,
  rangeStart: number,
  rangeEnd: number,
  maxChunkBytes: number,
  chunkOverlapBytes: number,
  resolvedLineage: readonly ResolvedLineageSpan[],
): IndexedChunkEntry[] {
  if (doc.doc_type !== "MARKDOWN" || rangeEnd - rangeStart <= maxChunkBytes) {
    return chunkPlainSpan(
      doc,
      docVersion,
      buf,
      node,
      rangeStart,
      rangeEnd,
      0,
      maxChunkBytes,
      chunkOverlapBytes,
      resolvedLineage,
    );
  }

  const lines = splitBufferIntoLines(buf, rangeStart, rangeEnd);
  let tableHeaderBlock: { headerText: string; firstDataLineIdx: number; lastTableLineIdx: number } | null = null;
  for (let i = 0; i + 1 < lines.length; i += 1) {
    if (isMarkdownTableRow(lines[i]!.text) && isMarkdownTableSeparator(lines[i + 1]!.text)) {
      let endIdx = i + 1;
      while (endIdx + 1 < lines.length && isMarkdownTableRow(lines[endIdx + 1]!.text)) {
        endIdx += 1;
      }
      if (endIdx > i + 1) {
        tableHeaderBlock = {
          headerText: `${lines[i]!.text.trimEnd()}\n${lines[i + 1]!.text.trimEnd()}`,
          firstDataLineIdx: i + 2,
          lastTableLineIdx: endIdx,
        };
        break;
      }
    }
  }

  if (!tableHeaderBlock) {
    return chunkPlainSpan(
      doc,
      docVersion,
      buf,
      node,
      rangeStart,
      rangeEnd,
      0,
      maxChunkBytes,
      chunkOverlapBytes,
      resolvedLineage,
    );
  }

  const entries: IndexedChunkEntry[] = [];
  let ord = 0;
  const tableStartByte = lines[tableHeaderBlock.firstDataLineIdx - 2]!.startByte;
  const tableEndByte = lines[tableHeaderBlock.lastTableLineIdx]!.endByte;

  if (tableStartByte > rangeStart) {
    entries.push(
      ...chunkPlainSpan(
        doc,
        docVersion,
        buf,
        node,
        rangeStart,
        tableStartByte,
        ord,
        maxChunkBytes,
        chunkOverlapBytes,
        resolvedLineage,
      ),
    );
    ord = entries.length;
  }

  let curStart = tableStartByte;
  let curEnd = lines[tableHeaderBlock.firstDataLineIdx - 1]!.endByte;
  let isContinuation = false;

  for (let idx = tableHeaderBlock.firstDataLineIdx; idx <= tableHeaderBlock.lastTableLineIdx; idx += 1) {
    const row = lines[idx]!;
    if (curEnd > curStart && row.endByte - curStart > maxChunkBytes && idx > tableHeaderBlock.firstDataLineIdx) {
      entries.push(
        makeChunkEntry(
          doc,
          docVersion,
          buf,
          node,
          curStart,
          curEnd,
          ord++,
          resolvedLineage,
          isContinuation ? tableHeaderBlock.headerText : undefined,
        ),
      );
      curStart = row.startByte;
      curEnd = row.endByte;
      isContinuation = true;
    } else {
      curEnd = row.endByte;
    }
  }
  if (curEnd > curStart) {
    entries.push(
      makeChunkEntry(
        doc,
        docVersion,
        buf,
        node,
        curStart,
        curEnd,
        ord++,
        resolvedLineage,
        isContinuation ? tableHeaderBlock.headerText : undefined,
      ),
    );
  }

  if (tableEndByte < rangeEnd) {
    entries.push(
      ...chunkPlainSpan(
        doc,
        docVersion,
        buf,
        node,
        tableEndByte,
        rangeEnd,
        ord,
        maxChunkBytes,
        chunkOverlapBytes,
        resolvedLineage,
      ),
    );
  }
  return entries;
}
