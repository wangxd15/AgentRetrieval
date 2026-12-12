/**
 * Markdown YAML Frontmatter & Heading Section Parser (`storage/parsers/markdown-parser.ts`)
 */

import type { NormalizedCorpusDoc } from "../../contracts/storage.ts";
import { splitBufferIntoLines } from "../byte-utils.ts";
import type { DocumentParser, ParsedDocumentSections, PlannedSectionEntry } from "./types.ts";

function unquoteYamlScalar(raw: string): string {
  const trimmed = raw.trim();
  if (
    trimmed.length >= 2 &&
    ((trimmed.startsWith('"') && trimmed.endsWith('"')) ||
      (trimmed.startsWith("'") && trimmed.endsWith("'")))
  ) {
    return trimmed.slice(1, -1);
  }
  return trimmed;
}

export function extractYamlFrontmatter(
  rawBuffer: Buffer,
  rootNodeId: string,
  doc: NormalizedCorpusDoc,
): { frontmatterMeta: Record<string, unknown>; bodyStartByte: number } {
  if (rawBuffer.length < 7) {
    return { frontmatterMeta: {}, bodyStartByte: 0 };
  }
  const head = rawBuffer.subarray(0, Math.min(rawBuffer.length, 4_096)).toString("utf-8");
  if (!head.startsWith("---\n") && !head.startsWith("---\r\n")) {
    return { frontmatterMeta: {}, bodyStartByte: 0 };
  }

  const lines = splitBufferIntoLines(rawBuffer, 0, Math.min(rawBuffer.length, 4_096));
  if (lines.length < 2 || lines[0]!.text.trim() !== "---") {
    return { frontmatterMeta: {}, bodyStartByte: 0 };
  }

  const frontmatterMeta: Record<string, unknown> = {};
  for (let i = 1; i < lines.length; i += 1) {
    const trimmed = lines[i]!.text.trim();
    if (trimmed === "---" || trimmed === "...") {
      for (let j = 1; j < i; j += 1) {
        const kv = /^([A-Za-z0-9_.-]+)\s*:\s*(.*)$/.exec(lines[j]!.text.replace(/\r?\n$/, ""));
        if (kv && kv[1]) {
          frontmatterMeta[kv[1]] = unquoteYamlScalar(kv[2] ?? "");
        }
      }
      void rootNodeId;
      void doc;
      return { frontmatterMeta, bodyStartByte: lines[i]!.endByte };
    }
  }

  return { frontmatterMeta: {}, bodyStartByte: 0 };
}

export function parseMarkdownSections(
  doc: NormalizedCorpusDoc,
  rawBuffer: Buffer,
  rootNodeId: string,
  bodyStartByte: number,
): PlannedSectionEntry[] {
  const entries: PlannedSectionEntry[] = [];
  const headingStack: Array<{ level: number; nodeId: string; title: string }> = [
    { level: 0, nodeId: rootNodeId, title: doc.title },
  ];

  let secCounter = 0;
  let activeFence: { char: "`" | "~"; len: number } | null = null;
  let lineStart = bodyStartByte;

  while (lineStart < rawBuffer.length) {
    const lfPos = rawBuffer.indexOf(0x0a, lineStart);
    const lineEnd = lfPos >= 0 ? lfPos + 1 : rawBuffer.length;
    const text = rawBuffer.subarray(lineStart, lineEnd).toString("utf-8");
    const trimmed = text.trim();

    const fenceMatch = /^(`{3,}|~{3,})(.*)$/.exec(trimmed);
    if (fenceMatch) {
      const fenceChar = fenceMatch[1]![0] as "`" | "~";
      const fenceLen = fenceMatch[1]!.length;
      const rest = fenceMatch[2] ?? "";
      if (!activeFence) {
        if (!(fenceChar === "`" && rest.includes("`"))) {
          activeFence = { char: fenceChar, len: fenceLen };
        }
        lineStart = lineEnd;
        continue;
      } else if (fenceChar === activeFence.char && fenceLen >= activeFence.len && rest.trim() === "") {
        activeFence = null;
        lineStart = lineEnd;
        continue;
      }
    }

    if (!activeFence) {
      const m = /^(#{1,6})\s+(.+?)\s*$/.exec(text);
      if (m) {
        secCounter += 1;
        const level = m[1]!.length;
        const title = m[2]!.trim();
        while (headingStack.length > 1 && headingStack[headingStack.length - 1]!.level >= level) {
          headingStack.pop();
        }
        const parent = headingStack[headingStack.length - 1]!;
        const nodeId = `${doc.doc_id}::sec_${secCounter}`;
        entries.push({
          nodeId,
          nodeType: level <= 2 ? "SECTION" : "SUB_SECTION",
          level,
          title,
          startByte: lineStart,
          endByte: rawBuffer.length,
          parentNodeId: parent.nodeId,
          isDerived: false,
        });
        headingStack.push({ level, nodeId, title });
      }
    }

    lineStart = lineEnd;
  }

  for (let i = 0; i < entries.length; i += 1) {
    const cur = entries[i]!;
    for (let j = i + 1; j < entries.length; j += 1) {
      if (entries[j]!.level <= cur.level) {
        cur.endByte = entries[j]!.startByte;
        break;
      }
    }
  }

  return entries;
}

export class MarkdownDocumentParser implements DocumentParser {
  readonly name = "markdown";
  readonly docTypes = ["MARKDOWN"] as const;

  canParse(doc: NormalizedCorpusDoc): boolean {
    return doc.doc_type === "MARKDOWN";
  }

  parse(rawBuffer: Buffer, doc: NormalizedCorpusDoc, rootNodeId: string): ParsedDocumentSections {
    const fm = extractYamlFrontmatter(rawBuffer, rootNodeId, doc);
    const bodyStartByte = fm.bodyStartByte < rawBuffer.length ? fm.bodyStartByte : 0;
    const sections = parseMarkdownSections(doc, rawBuffer, rootNodeId, bodyStartByte);
    return {
      sections,
      bodyStartByte,
      frontmatterMeta: fm.frontmatterMeta,
    };
  }
}
