/**
 * Pure Batch-Preview & Section-Map Renderers (`primitives/batch-preview.ts`).
 *
 * Formats search results into compact navigation summaries (`[Distinct Top Documents Summary]`,
 * `[Induced Document & Section Map]`) without coupling to Harness session state.
 */

import type { SpatialStore, Stage1DocNavigationInfo } from "../storage/types.ts";

export function buildDistinctTopDocumentsSummary(
  hits: ReadonlyArray<{
    doc_id: string;
    doc_title: string;
    section_id: string;
    chunk_id: string;
    rrf_score: number;
    lexical_score: number;
  }>,
  maxDocs = 8,
  store?: Pick<SpatialStore, "getDocumentStage1Info">,
): string {
  if (hits.length === 0) return "";
  const seen = new Map<
    string,
    {
      doc_id: string;
      doc_title: string;
      top_section_id: string;
      top_chunk_id: string;
      best_rrf: number;
      best_lex: number;
      chunk_count: number;
    }
  >();
  for (const h of hits) {
    const existing = seen.get(h.doc_id);
    if (!existing) {
      seen.set(h.doc_id, {
        doc_id: h.doc_id,
        doc_title: h.doc_title,
        top_section_id: h.section_id,
        top_chunk_id: h.chunk_id,
        best_rrf: h.rrf_score,
        best_lex: h.lexical_score,
        chunk_count: 1,
      });
    } else {
      existing.chunk_count += 1;
    }
  }
  const rows = [...seen.values()].slice(0, maxDocs);
  const lines = rows.map((r, idx) => {
    const s1 = store?.getDocumentStage1Info?.(r.doc_id);
    const metaHints: string[] = [];
    if (s1?.applicability_scope) metaHints.push(`scope="${s1.applicability_scope.slice(0, 56)}"`);
    if (s1?.summary) metaHints.push(`ai_nav_hint="${s1.summary.slice(0, 96)}"`);
    const metaSuffix = metaHints.length > 0 ? ` | ${metaHints.join(" | ")}` : "";
    return `  ${idx + 1}. doc=${r.doc_id} "${r.doc_title.slice(0, 72)}" | top_section=${r.top_section_id} | matched_chunks=${r.chunk_count}${metaSuffix}`;
  });
  return `[Distinct Top Documents Summary | unique_docs=${seen.size}] (use INSPECT_DOC_CARD for full H1/H2 map)\n${lines.join("\n")}`;
}

const HIGH_SIGNAL_SECTION_ROLES = new Set([
  "PREREQUISITE",
  "PLAN_OR_BILLING_LIMIT",
  "ABLATION_OR_LIMITATION",
  "DECISION_OR_FEEDBACK",
]);

function matchSectionHighlightRole(
  line: string,
  highlights: ReadonlyArray<{ heading: string; role: string }> | undefined,
): string | undefined {
  if (!highlights || highlights.length === 0) return undefined;
  if (line.includes("(DOCUMENT_ROOT)")) return undefined;
  const lineLower = line.toLowerCase();
  for (const h of highlights) {
    const role = h.role.trim();
    if (!HIGH_SIGNAL_SECTION_ROLES.has(role)) continue;
    const heading = h.heading
      .replace(/^#+\s*/, "")
      .replace(/[:\s]+$/, "")
      .trim()
      .toLowerCase();
    if (heading.length >= 3 && lineLower.includes(heading)) {
      return role;
    }
  }
  return undefined;
}

/**
 * Render a slim navigation-only `Doc -> Section` index + horizontal links.
 * Falls back verbatim to `[SectionTreeWindow Outlines]` when no retrieved doc carries Stage-1 info.
 */
export function buildInducedDocumentSectionMap(params: {
  sectionOutlinesByDoc: Record<string, string[]>;
  hits: ReadonlyArray<{ doc_id: string; doc_title: string; section_id: string }>;
  store: Pick<SpatialStore, "getDocumentStage1Info" | "getDocumentTitle">;
  readDocIds?: ReadonlySet<string>;
  implicitScopeSet?: ReadonlySet<string>;
  maxDocs?: number;
  maxSectionsPerDoc?: number;
}): string {
  const {
    sectionOutlinesByDoc,
    hits,
    store,
    readDocIds,
    implicitScopeSet,
    maxDocs = 3,
    maxSectionsPerDoc = 8,
  } = params;
  const entries = Object.entries(sectionOutlinesByDoc).slice(0, maxDocs);
  if (entries.length === 0) return "";

  const hitSectionsByDoc = new Map<string, Set<string>>();
  const hitDocIds = new Set<string>();
  const titleByDoc = new Map<string, string>();
  for (const h of hits) {
    hitDocIds.add(h.doc_id);
    if (!titleByDoc.has(h.doc_id) && h.doc_title) {
      titleByDoc.set(h.doc_id, h.doc_title);
    }
    let set = hitSectionsByDoc.get(h.doc_id);
    if (!set) {
      set = new Set<string>();
      hitSectionsByDoc.set(h.doc_id, set);
    }
    set.add(h.section_id);
  }

  const stage1ByDoc = new Map<string, Stage1DocNavigationInfo | undefined>();
  let anyStage1 = false;
  for (const [docId] of entries) {
    const info = store.getDocumentStage1Info?.(docId);
    stage1ByDoc.set(docId, info);
    if (info) anyStage1 = true;
  }

  if (!anyStage1) {
    const outlineBlocks = entries
      .map(
        ([docId, lines]) =>
          `  ${docId}:\n${lines.map((l) => `    ${l.replace(/@bytes\[(\d+),(\d+)\)/g, "cite=[bytes=$1..$2]")}`).join("\n")}`,
      )
      .join("\n");
    return outlineBlocks ? `\n[SectionTreeWindow Outlines]\n${outlineBlocks}` : "";
  }

  const blocks: string[] = [];
  for (const [docId, rawLines] of entries) {
    const info = stage1ByDoc.get(docId);
    const docTitle = titleByDoc.get(docId) ?? store.getDocumentTitle?.(docId) ?? docId;
    const hitSecs = hitSectionsByDoc.get(docId);
    const isRead = Boolean(readDocIds?.has(docId));
    const statusSuffix = info?.temporal_or_status ? ` [${info.temporal_or_status}]` : "";
    const threadSuffix = info?.thread_range ? ` [thread:${info.thread_range}]` : "";
    const docLines: string[] = [`  ${docId} "${docTitle}"${statusSuffix}${threadSuffix}`];

    const topicParts = [
      ...(info?.core_entities ?? []),
      ...(info?.explicit_abstractions ?? []),
    ];
    const seenTopics = new Set<string>();
    const topics: string[] = [];
    for (const rawTopic of topicParts) {
      const clean = rawTopic.trim();
      if (!clean) continue;
      const lower = clean.toLowerCase();
      if (seenTopics.has(lower)) continue;
      seenTopics.add(lower);
      topics.push(clean);
      if (topics.length >= 4) break;
    }
    if (topics.length > 0) {
      let topicLine = topics.join(" | ");
      if (topicLine.length > 120) {
        topicLine = `${topicLine.slice(0, 117).trimEnd()}...`;
      }
      docLines.push(`    Topics: ${topicLine}`);
    }

    let rootEndByte = 0;
    if (rawLines.length > 0 && rawLines[0]!.includes("(DOCUMENT_ROOT)")) {
      const rootMatch = /@bytes\[0,(\d+)\)/.exec(rawLines[0]!);
      if (rootMatch?.[1]) {
        rootEndByte = Number.parseInt(rootMatch[1], 10);
      }
    }

    const decorated = rawLines.map((line, idx) => {
      const normalized = line.replace(/@bytes\[(\d+),(\d+)\)/g, "span=$1..$2B");
      const secMatch = /^\[([^\]]+)\]/.exec(normalized);
      const secId = secMatch?.[1] ?? "";
      const isHit = Boolean(secId && hitSecs?.has(secId));
      const role = matchSectionHighlightRole(normalized, info?.section_highlights);
      let suffix = "";
      if (isHit) suffix += " <<HIT>>";
      if (role) suffix += ` [ROLE:${role}]`;
      if (idx === 0 && !isRead && rawLines.length >= 2 && rootEndByte > 0 && rootEndByte <= 8_192) {
        suffix += ` — <=8KB: prefer READ_SECTION_SUBTREE on ${secId || `${docId}::root`}`;
      }
      return {
        idx,
        text: `    ${normalized}${suffix}`,
        priority: idx === 0 || isHit || Boolean(role),
      };
    });

    let selected = decorated;
    if (decorated.length > maxSectionsPerDoc) {
      const keep = new Set<number>();
      for (const item of decorated) {
        if (item.priority) keep.add(item.idx);
      }
      for (const item of decorated) {
        if (keep.size >= maxSectionsPerDoc) break;
        keep.add(item.idx);
      }
      selected = decorated.filter((item) => keep.has(item.idx)).slice(0, maxSectionsPerDoc);
    }
    for (const item of selected) {
      docLines.push(item.text);
    }

    const relatedEdges = (info?.related_docs ?? [])
      .filter(
        (r) =>
          !readDocIds?.has(r.target_doc_id) &&
          !hitDocIds.has(r.target_doc_id) &&
          (!implicitScopeSet || implicitScopeSet.has(r.target_doc_id)),
      )
      .slice(0, 2);
    for (const r of relatedEdges) {
      docLines.push(
        `    -> Global/Thread Link: [${r.target_doc_id}] "${r.target_title}"${r.relation ? ` (${r.relation})` : ""}`,
      );
    }
    blocks.push(docLines.join("\n"));
  }

  return `\n[Induced Document & Section Map | navigation index only — call read_node before citing]\n${blocks.join("\n")}`;
}
