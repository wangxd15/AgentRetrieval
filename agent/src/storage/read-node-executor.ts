/**
 * Spatial Read-Node Execution, Byte Citation Verification & JEV Section Pruning (`storage/read-node-executor.ts`)
 */

import type { ByteRange, DocTreeNode, ReadReceipt, SpatialChunk } from "../contracts/storage.ts";
import {
  alignOffsetBackward,
  computeReadReceipt,
  formatSectionOutline,
  mergeByteRanges,
  tokenizeLexicalText,
  truncateUtf8Safe,
} from "./byte-utils.ts";
import { extractStage1DocNavigationInfo } from "./navigation.ts";
import type {
  JevSectionScoreInput,
  JevSectionScoreItem,
  JevSectionScorer,
  ReadNodeRequest,
  ReadNodeResult,
  SpatialSliceAccessor,
  SpatialStore,
} from "./types.ts";

export function verifyByteCitationWithLookup(params: {
  corpusVersion: string;
  ptr: {
    doc_id: string;
    section_id: string;
    chunk_id: string;
    start_byte: number;
    end_byte: number;
  };
  docTotalBytes: number | undefined;
  hasNode: (sectionId: string) => boolean;
  getChunk: (chunkId: string) => SpatialChunk | undefined;
  listReceiptsForDoc: (docId: string) => readonly ReadReceipt[];
}): { valid: boolean; matching_receipt_id?: string; reason?: string } {
  const { corpusVersion, ptr, docTotalBytes } = params;
  if (docTotalBytes === undefined) {
    return { valid: false, reason: `Unknown doc_id '${ptr.doc_id}' in byte citation.` };
  }
  if (!Number.isInteger(ptr.start_byte) || !Number.isInteger(ptr.end_byte)) {
    return { valid: false, reason: `Non-integer byte bounds @${ptr.start_byte}-${ptr.end_byte}.` };
  }
  if (ptr.start_byte < 0 || ptr.end_byte <= ptr.start_byte || ptr.end_byte > docTotalBytes) {
    return {
      valid: false,
      reason: `Out-of-bounds byte range [${ptr.start_byte}, ${ptr.end_byte}) for doc '${ptr.doc_id}' (length=${docTotalBytes}).`,
    };
  }

  let resolvedSectionId = ptr.section_id;
  const nodeExists = params.hasNode(resolvedSectionId);
  if (ptr.chunk_id !== "section" && ptr.chunk_id !== "root") {
    let chunk = params.getChunk(ptr.chunk_id);
    if (
      !chunk &&
      ptr.section_id.startsWith(`${ptr.doc_id}::`) &&
      ptr.chunk_id.startsWith(`${ptr.doc_id}::c_`)
    ) {
      chunk = params.getChunk(`${ptr.section_id}::${ptr.chunk_id.slice(ptr.doc_id.length + 2)}`);
    }
    if (!chunk || chunk.doc_id !== ptr.doc_id) {
      return {
        valid: false,
        reason: `Unknown or cross-document chunk_id '${ptr.chunk_id}' for doc '${ptr.doc_id}'.`,
      };
    }
    if (!nodeExists && chunk.section_id !== resolvedSectionId) {
      return {
        valid: false,
        reason: `Unknown section_id '${resolvedSectionId}' for doc '${ptr.doc_id}'.`,
      };
    }
    if (nodeExists && chunk.section_id !== resolvedSectionId) {
      return {
        valid: false,
        reason: `Chunk '${ptr.chunk_id}' belongs to section '${chunk.section_id}', not '${resolvedSectionId}'.`,
      };
    }
    resolvedSectionId = chunk.section_id;
  } else if (!nodeExists) {
    return {
      valid: false,
      reason: `Unknown section_id '${resolvedSectionId}' for doc '${ptr.doc_id}'.`,
    };
  }

  for (const receipt of params.listReceiptsForDoc(ptr.doc_id)) {
    if (receipt.corpus_version !== corpusVersion || receipt.doc_id !== ptr.doc_id) {
      continue;
    }
    const covered = receipt.actual_read_ranges.some(
      ([rs, re]) => rs <= ptr.start_byte && ptr.end_byte <= re,
    );
    if (covered) {
      return { valid: true, matching_receipt_id: receipt.receipt_id };
    }
  }

  return {
    valid: false,
    reason: `Unread byte citation [${ptr.doc_id}:${resolvedSectionId}:${ptr.chunk_id}@${ptr.start_byte}-${ptr.end_byte}]: no issued ReadReceipt covers [${ptr.start_byte}, ${ptr.end_byte}).`,
  };
}

export function sliceMergedRangesWithAccessor(
  accessor: SpatialSliceAccessor,
  ranges: readonly ByteRange[],
  maxBytes: number,
): {
  slicedText: string;
  actualRanges: ByteRange[];
  rawBuffers: Buffer[];
  bytesRead: number;
  truncated: boolean;
} {
  let remaining = maxBytes;
  const actualRanges: ByteRange[] = [];
  const rawBuffers: Buffer[] = [];
  const pieces: string[] = [];
  let truncated = false;

  for (const [rawStart, rawEnd] of ranges) {
    const start = alignOffsetBackward(accessor.readSlice, accessor.totalBytes, rawStart, 0);
    const fullEnd = alignOffsetBackward(accessor.readSlice, accessor.totalBytes, rawEnd, start);
    if (fullEnd <= start) {
      if (ranges.length === 1) {
        actualRanges.push([start, start]);
      }
      continue;
    }
    if (remaining <= 0) {
      truncated = true;
      break;
    }
    const spanLen = fullEnd - start;
    const end =
      spanLen <= remaining
        ? fullEnd
        : alignOffsetBackward(accessor.readSlice, accessor.totalBytes, start + remaining, start + 1);
    const sliceBuf = accessor.readSlice(start, end);
    actualRanges.push([start, end]);
    rawBuffers.push(sliceBuf);
    pieces.push(sliceBuf.toString("utf-8"));
    remaining -= end - start;
    if (spanLen > end - start) {
      truncated = true;
      break;
    }
  }

  const bytesRead = actualRanges.reduce((acc, [s, e]) => acc + (e - s), 0);
  return {
    slicedText: pieces.join("\n"),
    actualRanges,
    rawBuffers,
    bytesRead,
    truncated,
  };
}

const PRUNE_STOPWORDS = new Set([
  "a", "an", "the", "and", "or", "but", "of", "in", "on", "at", "by", "for", "from", "to",
  "with", "what", "who", "where", "when", "why", "how", "which", "is", "are", "was", "were",
  "do", "does", "did", "have", "has", "had", "that", "this", "these", "those", "it", "its",
]);

function buildInspectDocCard(
  accessor: SpatialSliceAccessor,
  queryRaw: string,
  inspectBudget: number,
): string {
  const rootNode = accessor.getNode(accessor.rootNodeId);
  const metaPairs: string[] = [];
  if (rootNode?.metadata) {
    const s1Nav = extractStage1DocNavigationInfo({
      docId: accessor.doc.doc_id,
      nativeMetadata: rootNode.metadata,
    });
    if (s1Nav?.canonical_metadata?.badge_line) {
      metaPairs.push(s1Nav.canonical_metadata.badge_line);
    } else {
      const preferredKeys = [
        "session_date",
        "date",
        "speaker",
        "role",
        "source",
        "category",
        "author",
        "topic",
        "created_at",
        "updated_at",
      ];
      for (const key of preferredKeys) {
        const val = rootNode.metadata[key];
        if (typeof val === "string" || typeof val === "number" || typeof val === "boolean") {
          const cleanVal = String(val).replace(/\s+/g, " ").trim();
          if (cleanVal.length > 0 && cleanVal.length <= 40) {
            metaPairs.push(`${key}=${cleanVal}`);
          }
        }
        if (metaPairs.length >= 4) break;
      }
    }
  }
  const metaStr = metaPairs.length > 0 ? ` | ${truncateUtf8Safe(metaPairs.join(","), 90)}` : "";
  const rawDocTitle =
    accessor.doc.title ??
    (accessor.doc as { doc_title?: string }).doc_title ??
    accessor.doc.doc_id ??
    "";
  const titleTrimmed = truncateUtf8Safe(rawDocTitle.replace(/\s+/g, " ").trim(), 64);
  const headerLine = `[DOC_CARD] doc=${accessor.doc.doc_id} | title="${titleTrimmed}" | bytes=${accessor.totalBytes} | secs=${accessor.orderedNodeIds.length}${metaStr}`;

  const outlineItems: string[] = [];
  for (const nid of accessor.orderedNodeIds.slice(0, 8)) {
    const n = accessor.getNode(nid);
    if (!n) continue;
    const [s, e] = n.full_subtree_byte_range;
    const rawNodeTitle = n.title ?? n.node_id ?? "";
    const label = truncateUtf8Safe(rawNodeTitle.replace(/\s+/g, " ").trim(), 22);
    outlineItems.push(`${n.node_id}@${s}-${e}(c=${n.child_chunk_ids.length}:${label})`);
  }
  const outlineLine = `Outline: ${truncateUtf8Safe(outlineItems.join("; "), Math.max(80, Math.floor(inspectBudget * 0.28)))}`;

  const docChunks: SpatialChunk[] = [];
  const seenChunkIds = new Set<string>();
  for (const nid of accessor.orderedNodeIds) {
    const node = accessor.getNode(nid);
    if (!node) continue;
    for (const cid of node.child_chunk_ids) {
      if (seenChunkIds.has(cid)) continue;
      const chunk = accessor.getChunk(cid);
      if (chunk) {
        seenChunkIds.add(cid);
        docChunks.push(chunk);
      }
    }
  }
  if (docChunks.length === 0) {
    const fc = accessor.getFirstChunk();
    if (fc) docChunks.push(fc);
  }

  const qTokens = [
    ...new Set(
      tokenizeLexicalText(queryRaw).filter(
        (t) => (t.length >= 2 || /^\d+$/.test(t)) && !PRUNE_STOPWORDS.has(t),
      ),
    ),
  ];

  const baseUsed = Buffer.byteLength(`${headerLine}\n${outlineLine}\n`, "utf-8");
  const remainingForSnippets = Math.max(96, inspectBudget - baseUsed);
  const snippetSlotCount = Math.min(3, Math.max(1, docChunks.length || 3));
  const perSnippetBudget = Math.max(60, Math.floor((remainingForSnippets - snippetSlotCount * 4) / snippetSlotCount));

  const snippetLines: string[] = [];
  if (docChunks.length > 0) {
    const scoredChunks = docChunks.map((chunk, idx) => {
      const [cs, ce] = chunk.byte_range;
      const readEnd = alignOffsetBackward(
        accessor.readSlice,
        accessor.totalBytes,
        Math.min(ce, cs + 2048),
        cs,
      );
      const rawText = readEnd > cs ? accessor.readSlice(cs, readEnd).toString("utf-8") : "";
      const cTokens = new Set(tokenizeLexicalText(rawText));
      let hits = 0;
      let firstHitTerm = "";
      for (const qt of qTokens) {
        if (cTokens.has(qt)) {
          hits += 1;
          if (!firstHitTerm) firstHitTerm = qt;
        }
      }
      return { chunk, idx, hits, firstHitTerm, rawText };
    });

    let chosen: typeof scoredChunks;
    const anyHit = scoredChunks.some((s) => s.hits > 0);
    if (anyHit) {
      scoredChunks.sort((a, b) => b.hits - a.hits || a.idx - b.idx);
      chosen = scoredChunks.slice(0, 3);
    } else if (scoredChunks.length <= 3) {
      chosen = scoredChunks;
    } else {
      const mid = Math.floor(scoredChunks.length / 2);
      chosen = [scoredChunks[0]!, scoredChunks[mid]!, scoredChunks[scoredChunks.length - 1]!];
    }

    for (const item of chosen) {
      const collapsed = item.rawText.replace(/\s+/g, " ").trim();
      let excerpt = collapsed;
      if (item.firstHitTerm && collapsed.length > 0) {
        const lower = collapsed.toLowerCase();
        const pos = lower.indexOf(item.firstHitTerm.toLowerCase());
        if (pos > 24) {
          const sliceStart = Math.max(0, pos - 24);
          excerpt = `...${collapsed.slice(sliceStart)}`;
        }
      }
      const prefix = `[${item.chunk.chunk_id} @${item.chunk.byte_range[0]}-${item.chunk.byte_range[1]}] `;
      const textBudget = Math.max(24, perSnippetBudget - Buffer.byteLength(prefix, "utf-8"));
      snippetLines.push(`${prefix}${truncateUtf8Safe(excerpt, textBudget)}`);
    }
  } else if (accessor.totalBytes > 0) {
    const offsets =
      accessor.totalBytes > 512
        ? [0, Math.floor(accessor.totalBytes / 2), Math.max(0, accessor.totalBytes - 256)]
        : [0];
    for (const rawStart of offsets) {
      const s = alignOffsetBackward(accessor.readSlice, accessor.totalBytes, rawStart, 0);
      const e = alignOffsetBackward(
        accessor.readSlice,
        accessor.totalBytes,
        Math.min(accessor.totalBytes, s + 256),
        s,
      );
      if (e <= s) continue;
      const collapsed = accessor.readSlice(s, e).toString("utf-8").replace(/\s+/g, " ").trim();
      const prefix = `[bytes @${s}-${e}] `;
      const textBudget = Math.max(24, perSnippetBudget - Buffer.byteLength(prefix, "utf-8"));
      snippetLines.push(`${prefix}${truncateUtf8Safe(collapsed, textBudget)}`);
    }
  }

  return truncateUtf8Safe([headerLine, outlineLine, ...snippetLines].join("\n"), inspectBudget);
}

export function executeReadNodeWithAccessor(params: {
  accessor: SpatialSliceAccessor | undefined;
  corpusVersion: string;
  req: ReadNodeRequest;
  persistReceipt: (receipt: ReadReceipt) => void;
}): ReadNodeResult {
  const { accessor, corpusVersion, req, persistReceipt } = params;
  if (!accessor) {
    return {
      found: false,
      doc_id: req.doc_id,
      doc_title: "",
      heading_path: "",
      utf8_text: "",
      bytes_read: 0,
      section_outline: [],
      error_message: `Document '${req.doc_id}' not found in snapshot '${corpusVersion}'.`,
    };
  }

  const sectionOutline = formatSectionOutline(accessor.orderedNodeIds, accessor.getNode);
  const maxBytes = Math.max(64, req.max_bytes ?? 8_192);

  if (req.action === "INSPECT_DOC_CARD") {
    const safeDocTitle =
      accessor.doc.title ??
      (accessor.doc as { doc_title?: string }).doc_title ??
      accessor.doc.doc_id ??
      "";
    const inspectBudget =
      req.max_bytes !== undefined ? Math.max(128, Math.min(req.max_bytes, 1024)) : 550;
    const queryRaw = req.query_context ?? req.reason ?? safeDocTitle;
    const cardText = buildInspectDocCard(accessor, queryRaw, inspectBudget);
    const cardBuf = Buffer.from(cardText, "utf-8");
    const childSectionIds = accessor.orderedNodeIds.filter((nid) => nid !== accessor.rootNodeId);
    const receipt = computeReadReceipt({
      corpusVersion,
      docId: accessor.doc.doc_id,
      docVersion: accessor.docVersion,
      sectionId: accessor.rootNodeId,
      readScope: "DOC_INSPECT_CARD",
      actualRanges: [],
      unreadChildSectionIds: childSectionIds.slice(0, 24),
      isTruncated: cardBuf.length < accessor.totalBytes || childSectionIds.length > 0,
      rawBuffers: [cardBuf],
    });
    persistReceipt(receipt);
    return {
      found: true,
      doc_id: accessor.doc.doc_id,
      doc_title: safeDocTitle,
      heading_path: safeDocTitle,
      utf8_text: cardText,
      bytes_read: cardBuf.length,
      receipt,
      section_outline: sectionOutline,
    };
  }

  if (req.action === "JEV_SCORE_DOC_SECTIONS") {
    const qSet = new Set(tokenizeLexicalText(req.query_context ?? req.reason ?? accessor.doc.title));
    const scored = accessor.orderedNodeIds
      .map((nid, idx) => {
        const node = accessor.getNode(nid);
        if (!node) return null;
        const [s, e] = node.self_intro_byte_range;
        let introPreview = "";
        if (s < e) {
          const previewEnd = alignOffsetBackward(
            accessor.readSlice,
            accessor.totalBytes,
            Math.min(e, s + 512),
            s,
          );
          if (previewEnd > s) {
            introPreview = accessor.readSlice(s, previewEnd).toString("utf-8");
          }
        }
        const docTokens = new Set(tokenizeLexicalText(`${node.heading_path} ${introPreview}`));
        let matches = 0;
        for (const qt of qSet) {
          if (docTokens.has(qt)) matches += 1;
        }
        const headingTokens = new Set(tokenizeLexicalText(node.heading_path));
        let headingMatches = 0;
        for (const qt of qSet) {
          if (headingTokens.has(qt)) headingMatches += 1;
        }
        const rawScore =
          qSet.size > 0 ? (matches + 0.5 * headingMatches) / (qSet.size * 1.5) : Math.max(0.1, 1 / (idx + 1));
        return {
          node,
          score: Number(Math.min(0.99, Math.max(0.01, rawScore)).toFixed(4)),
          idx,
        };
      })
      .filter((x): x is { node: DocTreeNode; score: number; idx: number } => x !== null);

    scored.sort((a, b) => (b.score !== a.score ? b.score - a.score : a.idx - b.idx));
    const topSections = scored.slice(0, 3);
    const summaryLines = topSections.map((item, rank) => {
      const [s, e] = item.node.full_subtree_byte_range;
      return `#${rank + 1} [score=${item.score} (lexical_w0_placeholder)] section=${item.node.node_id} "${item.node.heading_path}" @bytes[${s},${e}) chunks=${item.node.child_chunk_ids.length}`;
    });
    const summaryText = summaryLines.join("\n");
    const summaryBuf = Buffer.from(summaryText, "utf-8");
    const receipt = computeReadReceipt({
      corpusVersion,
      docId: accessor.doc.doc_id,
      docVersion: accessor.docVersion,
      sectionId: topSections[0]?.node.node_id ?? accessor.rootNodeId,
      readScope: "JEV_SECTION_SCORES",
      actualRanges: [],
      unreadChildSectionIds: topSections.map((s) => s.node.node_id),
      isTruncated: accessor.orderedNodeIds.length > topSections.length,
      rawBuffers: [summaryBuf],
    });
    persistReceipt(receipt);
    return {
      found: true,
      doc_id: accessor.doc.doc_id,
      doc_title: accessor.doc.title,
      heading_path: topSections[0]?.node.heading_path ?? accessor.doc.title,
      utf8_text: summaryText,
      bytes_read: 0,
      receipt,
      section_outline: sectionOutline,
    };
  }

  if (
    req.action === "READ_CHUNK" ||
    req.action === "READ_PREV_CHUNK" ||
    req.action === "READ_NEXT_CHUNK" ||
    req.action === "READ_MERGED_NEIGHBORS"
  ) {
    const anchorChunk = req.chunk_id ? accessor.getChunk(req.chunk_id) : accessor.getFirstChunk();
    if (!anchorChunk || anchorChunk.doc_id !== accessor.doc.doc_id) {
      return {
        found: false,
        doc_id: req.doc_id,
        doc_title: accessor.doc.title,
        heading_path: "",
        utf8_text: "",
        bytes_read: 0,
        section_outline: sectionOutline,
        error_message: `Chunk '${req.chunk_id ?? "(none)"}' not found in document '${req.doc_id}'.`,
      };
    }

    let targetChunks: SpatialChunk[] = [anchorChunk];
    let readScope: ReadReceipt["read_scope"] = "CHUNK";

    if (req.action === "READ_PREV_CHUNK") {
      const prevId = anchorChunk.spatial_links.prev_chunk_id;
      const prevChunk = prevId ? accessor.getChunk(prevId) : undefined;
      if (prevChunk) {
        targetChunks = [prevChunk];
        readScope = "ADJACENT_CHUNK";
      }
    } else if (req.action === "READ_NEXT_CHUNK") {
      const nextId = anchorChunk.spatial_links.next_chunk_id;
      const nextChunk = nextId ? accessor.getChunk(nextId) : undefined;
      if (nextChunk) {
        targetChunks = [nextChunk];
        readScope = "ADJACENT_CHUNK";
      }
    } else if (req.action === "READ_MERGED_NEIGHBORS") {
      const prevId = anchorChunk.spatial_links.prev_chunk_id;
      const nextId = anchorChunk.spatial_links.next_chunk_id;
      const prevChunk = prevId ? accessor.getChunk(prevId) : undefined;
      const nextChunk = nextId ? accessor.getChunk(nextId) : undefined;
      targetChunks = [
        ...(prevChunk ? [prevChunk] : []),
        anchorChunk,
        ...(nextChunk ? [nextChunk] : []),
      ];
      readScope = "MERGED_NEIGHBOR_WINDOW";
    }

    const mergedRanges = mergeByteRanges(targetChunks.map((c) => c.byte_range));
    const { slicedText, actualRanges, rawBuffers, bytesRead, truncated } = sliceMergedRangesWithAccessor(
      accessor,
      mergedRanges,
      maxBytes,
    );

    const primaryChunk = targetChunks[0]!;
    const receipt = computeReadReceipt({
      corpusVersion,
      docId: accessor.doc.doc_id,
      docVersion: accessor.docVersion,
      sectionId: primaryChunk.section_id,
      readScope,
      actualRanges,
      unreadChildSectionIds: [],
      isTruncated: truncated,
      rawBuffers,
    });
    persistReceipt(receipt);

    const tableHeader = targetChunks.length === 1 ? primaryChunk.reconstructed_table_header : undefined;
    return {
      found: true,
      doc_id: accessor.doc.doc_id,
      doc_title: accessor.doc.title,
      heading_path: primaryChunk.heading_path,
      utf8_text: slicedText,
      reconstructed_table_header: tableHeader,
      bytes_read: bytesRead,
      receipt,
      section_outline: sectionOutline,
    };
  }

  const sectionId = req.section_id ?? accessor.rootNodeId;
  const node = accessor.getNode(sectionId);
  if (!node) {
    return {
      found: false,
      doc_id: accessor.doc.doc_id,
      doc_title: accessor.doc.title,
      heading_path: "",
      utf8_text: "",
      bytes_read: 0,
      section_outline: sectionOutline,
      error_message: `Section '${sectionId}' not found in document '${accessor.doc.doc_id}'.`,
    };
  }

  const isSelfOnly = req.action === "READ_SECTION_SELF";
  const requestedRange: ByteRange = isSelfOnly ? node.self_intro_byte_range : node.full_subtree_byte_range;
  const readScope: ReadReceipt["read_scope"] = isSelfOnly ? "SECTION_SELF_INTRO" : "SECTION_FULL_SUBTREE";
  const { slicedText, actualRanges, rawBuffers, bytesRead, truncated } = sliceMergedRangesWithAccessor(
    accessor,
    [requestedRange],
    maxBytes,
  );

  const readEndByte = actualRanges.length > 0 ? actualRanges[actualRanges.length - 1]![1] : requestedRange[0];
  const unreadChildIds = isSelfOnly
    ? [...node.child_node_ids]
    : node.child_node_ids.filter((cid) => {
        const child = accessor.getNode(cid);
        return child ? child.full_subtree_byte_range[1] > readEndByte : false;
      });

  const receipt = computeReadReceipt({
    corpusVersion,
    docId: accessor.doc.doc_id,
    docVersion: accessor.docVersion,
    sectionId: node.node_id,
    readScope,
    actualRanges,
    unreadChildSectionIds: unreadChildIds,
    isTruncated: truncated,
    rawBuffers,
  });
  persistReceipt(receipt);

  return {
    found: true,
    doc_id: accessor.doc.doc_id,
    doc_title: accessor.doc.title,
    heading_path: node.heading_path,
    utf8_text: slicedText,
    bytes_read: bytesRead,
    receipt,
    section_outline: sectionOutline,
  };
}

function selectJevCandidateNodes(
  accessor: SpatialSliceAccessor,
  query: string,
  limit = 24,
): { candidateNodes: DocTreeNode[]; sectionInputs: JevSectionScoreInput[] } {
  const entries: Array<{
    docOrder: number;
    node: DocTreeNode;
    preview: string;
    sectionInput: JevSectionScoreInput;
  }> = [];

  for (let i = 0; i < accessor.orderedNodeIds.length; i += 1) {
    const nid = accessor.orderedNodeIds[i]!;
    const node = accessor.getNode(nid);
    if (!node) continue;
    const [introS, introE] = node.self_intro_byte_range;
    const [subS, subE] = node.full_subtree_byte_range;
    const sliceStart = introE > introS ? introS : subS;
    const sliceEndRaw = introE > introS ? introE : subE;
    let preview = "";
    if (sliceEndRaw > sliceStart) {
      const alignedEnd = alignOffsetBackward(
        accessor.readSlice,
        accessor.totalBytes,
        Math.min(sliceEndRaw, sliceStart + 1_200),
        sliceStart,
      );
      if (alignedEnd > sliceStart) {
        preview = accessor.readSlice(sliceStart, alignedEnd).toString("utf-8");
      }
    }
    entries.push({
      docOrder: i,
      node,
      preview,
      sectionInput: {
        id: node.node_id,
        doc_id: accessor.doc.doc_id,
        title: accessor.doc.title,
        heading_path: node.heading_path,
        text: preview || node.title,
      },
    });
  }

  if (entries.length <= limit) {
    return {
      candidateNodes: entries.map((e) => e.node),
      sectionInputs: entries.map((e) => e.sectionInput),
    };
  }

  // Two-Step Block-Tree Coarse Pruning (HtmlRAG-inspired): lexically shortlist top-24 blocks
  // across the full trajectory/document before Step-2 JEV neural scoring, preventing tail blindness.
  const qTokens = [
    ...new Set(
      tokenizeLexicalText(query).filter(
        (t) => (t.length >= 2 || /^\d+$/.test(t)) && !PRUNE_STOPWORDS.has(t),
      ),
    ),
  ];

  const selected =
    qTokens.length === 0
      ? entries.slice(0, limit)
      : entries
          .map((e) => {
            const nodeToks = new Set(
              tokenizeLexicalText(`${e.node.heading_path}\n${e.preview || e.node.title}`),
            );
            const headingLower = e.node.heading_path.toLowerCase();
            let score = 0;
            for (const qt of qTokens) {
              if (nodeToks.has(qt)) score += 1;
              if (qt.length >= 4 && headingLower.includes(qt)) score += 0.5;
            }
            return { entry: e, score };
          })
          .sort((a, b) => b.score - a.score || a.entry.docOrder - b.entry.docOrder)
          .slice(0, limit)
          .map((x) => x.entry)
          .sort((a, b) => a.docOrder - b.docOrder);

  return {
    candidateNodes: selected.map((e) => e.node),
    sectionInputs: selected.map((e) => e.sectionInput),
  };
}

export async function executeReadNodeWithAccessorAsync(params: {
  accessor: SpatialSliceAccessor | undefined;
  corpusVersion: string;
  req: ReadNodeRequest;
  persistReceipt: (receipt: ReadReceipt) => void;
  jevScorer?: JevSectionScorer;
  signal?: AbortSignal;
}): Promise<ReadNodeResult> {
  const { accessor, corpusVersion, req, persistReceipt, jevScorer, signal } = params;
  if (signal?.aborted) {
    throw new Error("read_node aborted via AbortSignal.");
  }
  if (req.action !== "JEV_SCORE_DOC_SECTIONS" || !jevScorer || !accessor) {
    return executeReadNodeWithAccessor({ accessor, corpusVersion, req, persistReceipt });
  }

  const sectionOutline = formatSectionOutline(accessor.orderedNodeIds, accessor.getNode);
  const query = req.query_context ?? req.reason ?? accessor.doc.title;
  const { candidateNodes, sectionInputs } = selectJevCandidateNodes(accessor, query, 24);

  if (sectionInputs.length === 0) {
    return executeReadNodeWithAccessor({ accessor, corpusVersion, req, persistReceipt });
  }

  const jevRes = await jevScorer({
    query,
    corpus_version: corpusVersion,
    sections: sectionInputs,
    signal,
  });
  if (signal?.aborted) {
    throw new Error("read_node aborted via AbortSignal.");
  }

  const nodeById = new Map(candidateNodes.map((n, idx) => [n.node_id, { node: n, idx }]));
  const scored = jevRes.results
    .map((item) => {
      const found = nodeById.get(item.id);
      if (!found) return null;
      return { item, node: found.node, idx: found.idx };
    })
    .filter((x): x is { item: JevSectionScoreItem; node: DocTreeNode; idx: number } => x !== null);

  if (scored.length === 0) {
    return executeReadNodeWithAccessor({ accessor, corpusVersion, req, persistReceipt });
  }

  scored.sort((a, b) => {
    const aDemote = a.item.action === "DEMOTE" ? 1 : 0;
    const bDemote = b.item.action === "DEMOTE" ? 1 : 0;
    if (aDemote !== bDemote) return aDemote - bDemote;
    if (b.item.jev_score !== a.item.jev_score) return b.item.jev_score - a.item.jev_score;
    return a.idx - b.idx;
  });

  const promotedCount = scored.filter((s) => s.item.action === "PROMOTE").length;
  const topLimit = Math.min(scored.length, Math.max(3, Math.min(8, promotedCount || 3)));
  const topSections = scored.slice(0, topLimit);
  const modeTag = `jev_${jevRes.mode ?? "live"}`;
  const summaryLines = topSections.map((entry, rank) => {
    const [s, e] = entry.node.full_subtree_byte_range;
    return `#${rank + 1} [score=${entry.item.jev_score} action=${entry.item.action} (${modeTag})] section=${entry.node.node_id} "${entry.node.heading_path}" @bytes[${s},${e}) chunks=${entry.node.child_chunk_ids.length}`;
  });
  const summaryText = summaryLines.join("\n");
  const summaryBuf = Buffer.from(summaryText, "utf-8");

  const receipt = computeReadReceipt({
    corpusVersion,
    docId: accessor.doc.doc_id,
    docVersion: accessor.docVersion,
    sectionId: topSections[0]?.node.node_id ?? accessor.rootNodeId,
    readScope: "JEV_SECTION_SCORES",
    actualRanges: [],
    unreadChildSectionIds: topSections.map((s) => s.node.node_id),
    isTruncated: accessor.orderedNodeIds.length > topSections.length,
    rawBuffers: [summaryBuf],
  });
  persistReceipt(receipt);

  return {
    found: true,
    doc_id: accessor.doc.doc_id,
    doc_title: accessor.doc.title,
    heading_path: topSections[0]?.node.heading_path ?? accessor.doc.title,
    utf8_text: summaryText,
    bytes_read: 0,
    receipt,
    section_outline: sectionOutline,
  };
}

export function executeReadByteWindowWithAccessor(params: {
  accessor: SpatialSliceAccessor | undefined;
  corpusVersion: string;
  offsetOneBased?: number;
  limitBytes?: number;
  persistReceipt: (receipt: ReadReceipt) => void;
}): ReturnType<SpatialStore["readByteWindow"]> {
  const { accessor, corpusVersion, offsetOneBased = 1, limitBytes = 4_096, persistReceipt } = params;
  if (!accessor) return { found: false };
  const totalBytes = accessor.totalBytes;
  if (totalBytes === 0) {
    const receipt = computeReadReceipt({
      corpusVersion,
      docId: accessor.doc.doc_id,
      docVersion: accessor.docVersion,
      sectionId: accessor.rootNodeId,
      readScope: "BOUNDED_WINDOW",
      actualRanges: [[0, 0]],
      unreadChildSectionIds: [],
      isTruncated: false,
      rawBuffers: [Buffer.alloc(0)],
    });
    persistReceipt(receipt);
    return {
      found: true,
      title: accessor.doc.title,
      text: "",
      totalBytes: 0,
      returnedStart: 1,
      returnedEnd: 1,
      truncated: false,
      receipt,
    };
  }

  const startByte = alignOffsetBackward(accessor.readSlice, totalBytes, Math.max(0, offsetOneBased - 1), 0);
  const rawTargetEnd = Math.min(totalBytes, startByte + Math.max(1, limitBytes));
  const endByte =
    rawTargetEnd >= totalBytes
      ? totalBytes
      : alignOffsetBackward(accessor.readSlice, totalBytes, rawTargetEnd, startByte + 1);
  const slice = accessor.readSlice(startByte, endByte);
  const truncated = endByte < totalBytes;

  const receipt = computeReadReceipt({
    corpusVersion,
    docId: accessor.doc.doc_id,
    docVersion: accessor.docVersion,
    sectionId: accessor.rootNodeId,
    readScope: "BOUNDED_WINDOW",
    actualRanges: [[startByte, endByte]],
    unreadChildSectionIds: [],
    isTruncated: truncated,
    rawBuffers: [slice],
  });
  persistReceipt(receipt);

  return {
    found: true,
    title: accessor.doc.title,
    text: slice.toString("utf-8"),
    totalBytes,
    returnedStart: startByte + 1,
    returnedEnd: endByte,
    truncated,
    nextOffset: truncated ? endByte + 1 : undefined,
    receipt,
  };
}
