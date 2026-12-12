/**
 * JSON Structural Byte-Exact Section Parser (`storage/parsers/json-parser.ts`)
 */

import type { NormalizedCorpusDoc } from "../../contracts/storage.ts";
import type { DocumentParser, ParsedDocumentSections, PlannedSectionEntry } from "./types.ts";

function skipJsonWhitespace(buf: Buffer, pos: number): number {
  let p = pos;
  while (p < buf.length) {
    const b = buf[p]!;
    if (b === 0x20 || b === 0x09 || b === 0x0a || b === 0x0d) {
      p += 1;
    } else {
      break;
    }
  }
  return p;
}

function scanJsonStringEnd(buf: Buffer, pos: number): number {
  let p = pos + 1;
  while (p < buf.length) {
    const b = buf[p]!;
    if (b === 0x5c) {
      p += 2;
      continue;
    }
    if (b === 0x22) {
      return p + 1;
    }
    p += 1;
  }
  return buf.length;
}

function scanJsonValueEnd(buf: Buffer, pos: number): number {
  if (pos >= buf.length) return buf.length;
  const first = buf[pos]!;
  if (first === 0x22) {
    return scanJsonStringEnd(buf, pos);
  }
  if (first === 0x7b || first === 0x5b) {
    let depth = 1;
    let p = pos + 1;
    while (p < buf.length && depth > 0) {
      const b = buf[p]!;
      if (b === 0x22) {
        p = scanJsonStringEnd(buf, p);
        continue;
      }
      if (b === 0x7b || b === 0x5b) {
        depth += 1;
      } else if (b === 0x7d || b === 0x5d) {
        depth -= 1;
      }
      p += 1;
    }
    return p;
  }
  let p = pos;
  while (p < buf.length) {
    const b = buf[p]!;
    if (b === 0x2c || b === 0x7d || b === 0x5d || b === 0x20 || b === 0x09 || b === 0x0a || b === 0x0d) {
      break;
    }
    p += 1;
  }
  return p;
}

export function parseJsonDocSections(
  doc: NormalizedCorpusDoc,
  rawBuffer: Buffer,
  rootNodeId: string,
): {
  entries: PlannedSectionEntry[];
  sourceByteMapJson?: string;
} {
  try {
    const parsed = JSON.parse(rawBuffer.toString("utf-8")) as unknown;
    if (typeof parsed !== "object" || parsed === null) {
      return { entries: [] };
    }
  } catch {
    return { entries: [] };
  }

  interface RawJsonEntry {
    key: string;
    entryStartByte: number;
    valueStartByte: number;
    valueEndByte: number;
  }

  const rawEntries: RawJsonEntry[] = [];
  let p = skipJsonWhitespace(rawBuffer, 0);
  if (p >= rawBuffer.length) {
    return { entries: [] };
  }

  const rootByte = rawBuffer[p]!;
  if (rootByte === 0x7b) {
    p = skipJsonWhitespace(rawBuffer, p + 1);
    let idx = 0;
    while (p < rawBuffer.length && rawBuffer[p] !== 0x7d) {
      if (rawBuffer[p] !== 0x22) {
        return { entries: [] };
      }
      const keyStart = p;
      const keyEnd = scanJsonStringEnd(rawBuffer, p);
      let keyLabel = `field_${idx}`;
      try {
        const decoded = JSON.parse(rawBuffer.subarray(keyStart, keyEnd).toString("utf-8"));
        if (typeof decoded === "string" && decoded.length > 0) {
          keyLabel = decoded;
        }
      } catch {
        keyLabel = `field_${idx}`;
      }
      p = skipJsonWhitespace(rawBuffer, keyEnd);
      if (rawBuffer[p] !== 0x3a) {
        return { entries: [] };
      }
      const valStart = skipJsonWhitespace(rawBuffer, p + 1);
      const valEnd = scanJsonValueEnd(rawBuffer, valStart);
      rawEntries.push({
        key: keyLabel,
        entryStartByte: keyStart,
        valueStartByte: valStart,
        valueEndByte: valEnd,
      });
      idx += 1;
      p = skipJsonWhitespace(rawBuffer, valEnd);
      if (rawBuffer[p] === 0x2c) {
        p = skipJsonWhitespace(rawBuffer, p + 1);
      } else {
        break;
      }
    }
  } else if (rootByte === 0x5b) {
    p = skipJsonWhitespace(rawBuffer, p + 1);
    let idx = 0;
    while (p < rawBuffer.length && rawBuffer[p] !== 0x5d) {
      const elemStart = p;
      const elemEnd = scanJsonValueEnd(rawBuffer, elemStart);
      if (elemEnd <= elemStart) break;
      rawEntries.push({
        key: `item_${idx}`,
        entryStartByte: elemStart,
        valueStartByte: elemStart,
        valueEndByte: elemEnd,
      });
      idx += 1;
      p = skipJsonWhitespace(rawBuffer, elemEnd);
      if (rawBuffer[p] === 0x2c) {
        p = skipJsonWhitespace(rawBuffer, p + 1);
      } else {
        break;
      }
    }
  }

  if (rawEntries.length === 0) {
    return { entries: [] };
  }

  const byteMap = rawEntries.map((item, idx) => {
    const endByte = idx + 1 < rawEntries.length ? rawEntries[idx + 1]!.entryStartByte : item.valueEndByte;
    return {
      node_id: `${doc.doc_id}::json_${idx + 1}`,
      key: item.key,
      entry_bytes: [item.entryStartByte, endByte] as [number, number],
      value_bytes: [item.valueStartByte, item.valueEndByte] as [number, number],
    };
  });

  const entries: PlannedSectionEntry[] = rawEntries.map((item, idx) => {
    const mapEntry = byteMap[idx]!;
    return {
      nodeId: mapEntry.node_id,
      nodeType: "SECTION",
      level: 1,
      title: item.key,
      startByte: mapEntry.entry_bytes[0],
      endByte: mapEntry.entry_bytes[1],
      parentNodeId: rootNodeId,
      isDerived: false,
      extraMetadata: {
        source_byte_map_json: JSON.stringify(mapEntry),
      },
    };
  });

  return {
    entries,
    sourceByteMapJson: JSON.stringify(byteMap),
  };
}

export class JsonDocumentParser implements DocumentParser {
  readonly name = "json_doc";
  readonly docTypes = ["JSON_DOC"] as const;

  canParse(doc: NormalizedCorpusDoc): boolean {
    return doc.doc_type === "JSON_DOC";
  }

  parse(rawBuffer: Buffer, doc: NormalizedCorpusDoc, rootNodeId: string): ParsedDocumentSections {
    const parsedJson = parseJsonDocSections(doc, rawBuffer, rootNodeId);
    return {
      sections: parsedJson.entries,
      ...(parsedJson.sourceByteMapJson
        ? {
            sourceByteMapJson: parsedJson.sourceByteMapJson,
            skipRootIntroChunking: parsedJson.entries.length > 0,
          }
        : {}),
    };
  }
}
