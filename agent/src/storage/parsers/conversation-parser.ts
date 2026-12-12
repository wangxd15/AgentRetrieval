/**
 * AI Conversation & HtmlRAG AxTree Landmark Block Parser (`storage/parsers/conversation-parser.ts`)
 */

import type { NormalizedCorpusDoc, SpatialChunk } from "../../contracts/storage.ts";
import type {
  DocumentParser,
  ParsedDocumentSections,
  PlannedSectionEntry,
  ResolvedLineageSpan,
} from "./types.ts";

function findLineStartByte(buf: Buffer, offset: number): number {
  let pos = Math.max(0, Math.min(offset, buf.length));
  while (pos > 0 && buf[pos - 1] !== 0x0a) {
    pos -= 1;
  }
  return pos;
}

export function resolveMessageEffectiveHint(
  msg: NonNullable<NormalizedCorpusDoc["conversation_lineage"]>[number],
): SpatialChunk["epistemic_hint"] | undefined {
  let best: SpatialChunk["epistemic_hint"] | undefined = msg.epistemic_hint;
  if (msg.tool_status === "error" || (msg.tool_status as string | undefined) === "rollback") {
    best = "TOOL_ERROR_OR_ROLLBACK";
  }
  return best;
}

const AXTREE_LANDMARK_DEPTH1_RE =
  /^\t(?:\[\d+\]\s+)?(navigation|main|Iframe|dialog|table|form|tablist|tabpanel|region|complementary|banner|contentinfo|Section|grid)\b(.*)$/;
const AXTREE_LANDMARK_DEPTH12_RE =
  /^\t{1,2}(?:\[\d+\]\s+)?(navigation|main|Iframe|dialog|table|form|tablist|tabpanel|region|complementary|banner|contentinfo|Section|grid)\b(.*)$/;

function formatAxtreeLandmarkTitle(role: string, tail: string): string {
  const cleanedTail = tail
    .replace(/,?\s*(?:live|atomic|relevant|describedby|controls|expanded|visible|clickable|focused|multiline|readonly|required|checked|selected|pressed|disabled|multiselectable|orientation|modal|level|valuetext|valuemin|valuemax|valuenow)(?:='[^']*'|=\S+)?/g, "")
    .replace(/\s+/g, " ")
    .trim();
  const base = cleanedTail ? `UI ${role} ${cleanedTail}` : `UI ${role}`;
  return base.slice(0, 72);
}

/**
 * HtmlRAG-inspired Block-Tree sub-section extractor for `[State k Accessibility Tree]` steps.
 * Partitions semantic ARIA landmarks into `level: 2` child sections using exact UTF-8 byte offsets,
 * preserving lossless `raw_utf8.bin` slicing and `ReadReceipt` invariants.
 */
function extractAxtreeLandmarkSubBlocks(
  rawBuffer: Buffer,
  parentNodeId: string,
  stepStart: number,
  stepEnd: number,
): PlannedSectionEntry[] {
  const stepSlice = rawBuffer.subarray(stepStart, stepEnd);
  if (stepSlice.length < 1_024 || !stepSlice.includes("Accessibility Tree")) {
    return [];
  }

  let inAxtree = false;
  const depth1Raw: Array<{ startByte: number; title: string }> = [];
  const depth12Raw: Array<{ startByte: number; title: string }> = [];

  let pos = stepStart;
  while (pos < stepEnd) {
    const lf = rawBuffer.indexOf(0x0a, pos);
    const lineEnd = lf >= 0 && lf < stepEnd ? lf + 1 : stepEnd;
    if (!inAxtree) {
      const lineStr = rawBuffer.subarray(pos, lineEnd).toString("utf-8");
      if (/^\[State\s+\d+\s+Accessibility Tree\b/.test(lineStr.trim())) {
        inAxtree = true;
      }
    } else if (rawBuffer[pos] === 0x09) {
      // Only decode indented lines whose leading byte is `\t`
      const lineStr = rawBuffer.subarray(pos, lineEnd).toString("utf-8").replace(/\r?\n$/, "");
      const m1 = AXTREE_LANDMARK_DEPTH1_RE.exec(lineStr);
      if (m1) {
        const hit = { startByte: pos, title: formatAxtreeLandmarkTitle(m1[1]!, m1[2] ?? "") };
        depth1Raw.push(hit);
        depth12Raw.push(hit);
      } else {
        const m2 = AXTREE_LANDMARK_DEPTH12_RE.exec(lineStr);
        if (m2) {
          depth12Raw.push({ startByte: pos, title: formatAxtreeLandmarkTitle(m2[1]!, m2[2] ?? "") });
        }
      }
    }
    pos = lineEnd;
  }

  const filterSpacedBlocks = (
    candidates: Array<{ startByte: number; title: string }>,
  ): Array<{ startByte: number; title: string }> => {
    const accepted: Array<{ startByte: number; title: string }> = [];
    for (const cand of candidates) {
      if (stepEnd - cand.startByte < 256) break;
      if (accepted.length === 0 || cand.startByte - accepted[accepted.length - 1]!.startByte >= 256) {
        accepted.push(cand);
      }
    }
    return accepted;
  };

  let chosen = filterSpacedBlocks(depth1Raw);
  if (chosen.length < 2) {
    chosen = filterSpacedBlocks(depth12Raw);
  }
  if (chosen.length < 2) {
    return [];
  }

  return chosen.map((blk, bIdx) => ({
    nodeId: `${parentNodeId}_b${bIdx + 1}`,
    nodeType: "SECTION",
    level: 2,
    title: blk.title,
    startByte: blk.startByte,
    endByte: bIdx + 1 < chosen.length ? chosen[bIdx + 1]!.startByte : stepEnd,
    parentNodeId,
    isDerived: true,
  }));
}

export function parseAiConversationSections(
  doc: NormalizedCorpusDoc,
  rawBuffer: Buffer,
  rootNodeId: string,
): {
  entries: PlannedSectionEntry[];
  resolvedLineage: ResolvedLineageSpan[];
} {
  const resolvedLineage: ResolvedLineageSpan[] = [];
  let searchCursor = 0;

  for (const msg of doc.conversation_lineage ?? []) {
    if (!msg.raw_utf8_text) continue;
    const fullNeedle = Buffer.from(msg.raw_utf8_text, "utf-8");
    let idx = fullNeedle.length > 0 ? rawBuffer.indexOf(fullNeedle, searchCursor) : -1;
    let matchedLen = fullNeedle.length;
    let truncatedMatch = false;

    if (idx < 0 && msg.raw_utf8_text.includes("\n")) {
      const firstLine = msg.raw_utf8_text
        .split(/\r?\n/)
        .map((l) => l.trim())
        .find((l) => l.length > 0);
      if (firstLine && Buffer.byteLength(firstLine, "utf-8") >= 12) {
        const lineNeedle = Buffer.from(firstLine, "utf-8");
        idx = rawBuffer.indexOf(lineNeedle, searchCursor);
        matchedLen = lineNeedle.length;
        truncatedMatch = true;
      }
    }

    if (idx >= 0) {
      const lineStartByte = findLineStartByte(rawBuffer, idx);
      const matchEndByte = idx + matchedLen;
      resolvedLineage.push({
        msg,
        lineStartByte,
        matchStartByte: idx,
        matchEndByte,
        logicalEndByte: truncatedMatch ? matchEndByte : matchEndByte,
        effectiveHint: resolveMessageEffectiveHint(msg),
      });
      searchCursor = matchEndByte;
    }
  }

  for (let i = 0; i < resolvedLineage.length; i += 1) {
    const cur = resolvedLineage[i]!;
    const nextStart = i + 1 < resolvedLineage.length ? resolvedLineage[i + 1]!.lineStartByte : rawBuffer.length;
    if (cur.logicalEndByte < nextStart && cur.msg.raw_utf8_text.includes("\n")) {
      cur.logicalEndByte = nextStart;
    }
  }

  // Fast byte-level scan for `## Step` trajectory turn headings without allocating strings for every line
  const stepHeadings: Array<{ startByte: number; title: string }> = [];
  let lineStart = 0;
  while (lineStart < rawBuffer.length) {
    const lfPos = rawBuffer.indexOf(0x0a, lineStart);
    const lineEnd = lfPos >= 0 ? lfPos + 1 : rawBuffer.length;
    if (
      lineEnd - lineStart >= 7 &&
      rawBuffer[lineStart] === 0x23 &&
      rawBuffer[lineStart + 1] === 0x23 &&
      rawBuffer[lineStart + 2] === 0x20
    ) {
      const lineText = rawBuffer.subarray(lineStart, lineEnd).toString("utf-8").trim();
      if (/^##\s+Step\b/.test(lineText)) {
        stepHeadings.push({
          startByte: lineStart,
          title: lineText.replace(/^##\s+/, "").trim().slice(0, 80),
        });
      }
    }
    lineStart = lineEnd;
  }

  const userTurns: ResolvedLineageSpan[] = [];
  let lastUserStart = -1;
  for (const span of resolvedLineage) {
    if (span.msg.role === "user" && span.lineStartByte > lastUserStart) {
      userTurns.push(span);
      lastUserStart = span.lineStartByte;
    }
  }

  const entries: PlannedSectionEntry[] = [];
  if (userTurns.length >= 1 && (userTurns.length >= 2 || stepHeadings.length === 0)) {
    for (let i = 0; i < userTurns.length; i += 1) {
      const cur = userTurns[i]!;
      const endByte = i + 1 < userTurns.length ? userTurns[i + 1]!.lineStartByte : rawBuffer.length;
      const snippet = cur.msg.raw_utf8_text.split(/\r?\n/)[0]!.trim().slice(0, 64);
      entries.push({
        nodeId: `${doc.doc_id}::qa_${i + 1}`,
        nodeType: "QA_TURN_PAIR",
        level: 1,
        title: `Turn ${i + 1}: ${snippet}`,
        startByte: cur.lineStartByte,
        endByte,
        parentNodeId: rootNodeId,
        isDerived: true,
      });
    }
  } else if (stepHeadings.length > 0) {
    for (let i = 0; i < stepHeadings.length; i += 1) {
      const cur = stepHeadings[i]!;
      const endByte = i + 1 < stepHeadings.length ? stepHeadings[i + 1]!.startByte : rawBuffer.length;
      const stepNodeId = `${doc.doc_id}::qa_${i + 1}`;
      entries.push({
        nodeId: stepNodeId,
        nodeType: "QA_TURN_PAIR",
        level: 1,
        title: cur.title,
        startByte: cur.startByte,
        endByte,
        parentNodeId: rootNodeId,
        isDerived: true,
      });
      entries.push(...extractAxtreeLandmarkSubBlocks(rawBuffer, stepNodeId, cur.startByte, endByte));
    }
  }

  return { entries, resolvedLineage };
}

export class ConversationDocumentParser implements DocumentParser {
  readonly name = "ai_conversation";
  readonly docTypes = ["AI_CONVERSATION"] as const;

  canParse(doc: NormalizedCorpusDoc): boolean {
    return doc.doc_type === "AI_CONVERSATION";
  }

  parse(rawBuffer: Buffer, doc: NormalizedCorpusDoc, rootNodeId: string): ParsedDocumentSections {
    const conv = parseAiConversationSections(doc, rawBuffer, rootNodeId);
    return {
      sections: conv.entries,
      lineageSpans: conv.resolvedLineage,
    };
  }
}
