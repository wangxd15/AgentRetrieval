/**
 * Standalone Deterministic & Schema-Pattern Entity Extractor (`retrieval/entity-extractor.ts`)
 *
 * Completely decoupled from `TsSearchEngine`.
 */

import fs from "node:fs";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { CAPITALIZED_ENTITY_RE } from "./query-utils.ts";
import { compileSafeRegex } from "./rg-adapter.ts";
import type { SnapshotHandle } from "./snapshot-handle.ts";

export interface CompiledPatternSpec {
  order: number;
  name: string;
  type: string;
  regex: RegExp;
  nsRule: string;
  nsTemplate: string | null;
  nsValue: string | null;
  keyGroup: number | null;
}

export interface ExtractedEntityMention {
  entity_text: string;
  entity_label: string;
  start_byte: number;
  end_byte: number;
  confidence: number;
  source_engine: string;
}

export interface ExtractEntitiesResult {
  mode: string;
  doc_id: string;
  chunk_id: string;
  mentions: ExtractedEntityMention[];
  persisted_count: number;
}

export class EntityExtractor {
  private readonly repoRoot: string;
  private entityPatternsCache: CompiledPatternSpec[] | null = null;

  constructor(repoRoot: string) {
    this.repoRoot = repoRoot;
  }

  getEntityPatterns(): CompiledPatternSpec[] {
    if (this.entityPatternsCache !== null) return this.entityPatternsCache;
    const schemasDir = path.join(this.repoRoot, "src", "agent_retrieval", "compiler", "schemas");
    const out: CompiledPatternSpec[] = [];
    if (fs.existsSync(schemasDir)) {
      const files = fs
        .readdirSync(schemasDir)
        .filter((f) => f.endsWith(".json"))
        .sort();
      if (files.length > 0) {
        const schema = JSON.parse(
          fs.readFileSync(path.join(schemasDir, files[0]!), "utf-8"),
        ) as {
          patterns?: Array<{
            name: string;
            type: string;
            regex: string;
            namespace?: { rule?: string; template?: string; value?: string };
            key_group?: number | null;
          }>;
        };
        (schema.patterns ?? []).forEach((p, order) => {
          const cre = compileSafeRegex(p.regex, "g");
          if (!cre) return;
          out.push({
            order,
            name: p.name,
            type: p.type,
            regex: cre,
            nsRule: p.namespace?.rule ?? "name_fallback",
            nsTemplate: p.namespace?.template ?? null,
            nsValue: p.namespace?.value ?? null,
            keyGroup: p.key_group ?? null,
          });
        });
      }
    }
    this.entityPatternsCache = out;
    return out;
  }

  extractEntitiesFromText(text: string): ExtractedEntityMention[] {
    const rawByteLen = Buffer.byteLength(text, "utf-8");
    const toByteOffset = (charPos: number): number => Buffer.byteLength(text.slice(0, charPos), "utf-8");

    // 1. Packaged regex patterns (longest span wins, then schema order)
    const cands: Array<{
      order: number;
      name: string;
      type: string;
      start: number;
      end: number;
      surface: string;
    }> = [];
    for (const spec of this.getEntityPatterns()) {
      const re = new RegExp(spec.regex.source, spec.regex.flags);
      for (const m of text.matchAll(re)) {
        const groups = m.slice(1);
        if (spec.keyGroup !== null && groups.slice(spec.keyGroup).some((g) => g !== undefined)) {
          continue;
        }
        const whole = m[0];
        const mStart = m.index ?? 0;
        const mEnd = mStart + whole.length;
        const lead = whole.length - whole.trimStart().length;
        const start = mStart + lead;
        const surface = whole.trim();
        if (!surface) continue;
        cands.push({ order: spec.order, name: spec.name, type: spec.type, start, end: mEnd, surface });
      }
    }
    cands.sort((a, b) => {
      const la = a.end - a.start;
      const lb = b.end - b.start;
      if (lb !== la) return lb - la;
      if (a.order !== b.order) return a.order - b.order;
      return a.start - b.start;
    });
    const keptPatterns: typeof cands = [];
    for (const hit of cands) {
      if (keptPatterns.every((k) => hit.end <= k.start || hit.start >= k.end)) {
        keptPatterns.push(hit);
      }
    }
    keptPatterns.sort((a, b) => (a.start !== b.start ? a.start - b.start : a.end - b.end));

    const mentions: ExtractedEntityMention[] = [];
    const seenSpans = new Set<string>();

    for (const hit of keptPatterns) {
      const bStart = toByteOffset(hit.start);
      const bEnd = toByteOffset(hit.end);
      const key = `${bStart}\0${bEnd}\0${hit.surface}`;
      if (seenSpans.has(key) || bEnd > rawByteLen) continue;
      seenSpans.add(key);
      mentions.push({
        entity_text: hit.surface,
        entity_label: hit.type || "PATTERN_ENTITY",
        start_byte: bStart,
        end_byte: bEnd,
        confidence: 0.92,
        source_engine: `pattern:${hit.name}`,
      });
    }

    // 2. Proper-noun multi-word capitalized phrases
    const skipWords = new Set([
      "the",
      "this",
      "that",
      "these",
      "those",
      "when",
      "where",
      "what",
      "which",
    ]);
    for (const m of text.matchAll(CAPITALIZED_ENTITY_RE)) {
      const surface = m[0].trim();
      if (surface.length < 3 || skipWords.has(surface.toLowerCase())) continue;
      const mStart = m.index ?? 0;
      const bStart = toByteOffset(mStart);
      const bEnd = toByteOffset(mStart + m[0].length);
      const key = `${bStart}\0${bEnd}\0${surface}`;
      if (seenSpans.has(key)) continue;
      seenSpans.add(key);
      mentions.push({
        entity_text: surface,
        entity_label: "PROPER_ENTITY",
        start_byte: bStart,
        end_byte: bEnd,
        confidence: 0.78,
        source_engine: "deterministic_proper_noun",
      });
    }

    mentions.sort((a, b) =>
      a.start_byte !== b.start_byte ? a.start_byte - b.start_byte : b.end_byte - a.end_byte,
    );
    return mentions.slice(0, 64);
  }

  extract(
    params: Record<string, unknown>,
    resolveHandle?: (params: Record<string, unknown>) => SnapshotHandle | null,
  ): ExtractEntitiesResult {
    const mode = String(params.mode ?? "patterns");
    if (mode !== "patterns" && mode !== "auto" && mode !== "gliner") {
      throw new Error(`Unsupported extract_entities mode: ${JSON.stringify(mode)}`);
    }
    if (mode === "gliner") {
      throw new Error(
        "GLiNER model directory unavailable; set AR_GLINER_MODEL_DIR or mount gliner2_test",
      );
    }

    let text = params.text !== undefined && params.text !== null ? String(params.text) : undefined;
    let docId = String(params.doc_id ?? "");
    const chunkId = String(params.chunk_id ?? "");
    const handle = resolveHandle ? resolveHandle(params) : null;
    if (handle !== null && text === undefined && chunkId && handle.chunkIdToOrd.has(chunkId)) {
      const meta = handle.chunks[handle.chunkIdToOrd.get(chunkId)!]!;
      if (!docId) docId = meta.doc_id;
      text = handle.readChunkText(meta);
    }

    const textStr = text ?? "";
    const mentions = this.extractEntitiesFromText(textStr);
    let persisted = 0;

    if (
      Boolean(params.persist_to_sqlite ?? false) &&
      handle !== null &&
      mentions.length > 0 &&
      Boolean(docId) &&
      Boolean(chunkId)
    ) {
      // Only open writable when explicitly requested on test/mutable snapshots
      const wConn = new DatabaseSync(handle.sqlitePath, { readOnly: false });
      try {
        wConn.exec("BEGIN");
        const ins = wConn.prepare(
          "INSERT INTO entity_mentions (" +
            "corpus_version, doc_id, chunk_id, entity_text, entity_label, " +
            "start_byte, end_byte, confidence, source_engine" +
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        );
        for (const m of mentions) {
          ins.run(
            handle.corpusVersion,
            docId,
            chunkId,
            m.entity_text,
            m.entity_label,
            m.start_byte,
            m.end_byte,
            m.confidence,
            m.source_engine,
          );
        }
        wConn.exec("COMMIT");
        persisted = mentions.length;
      } catch (err) {
        try {
          wConn.exec("ROLLBACK");
        } catch {
          // ignore
        }
        throw err;
      } finally {
        wConn.close();
      }
    }

    return {
      mode,
      doc_id: docId,
      chunk_id: chunkId,
      mentions,
      persisted_count: persisted,
    };
  }
}
