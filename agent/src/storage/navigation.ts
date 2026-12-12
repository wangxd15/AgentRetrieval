/**
 * Document Link Navigation, Stage-1 Metadata & Thread Sibling Inference (`storage/navigation.ts`)
 */

import { truncateUtf8Safe } from "./byte-utils.ts";
import type {
  CanonicalMetadataSummary,
  KgTimelineSummary,
  RelatedDocumentHint,
  Stage1DocNavigationInfo,
} from "./types.ts";

const RELATED_TITLE_STOPWORDS = new Set([
  "the", "and", "for", "with", "from", "into", "about", "that", "this", "your", "you",
  "how", "can", "are", "was", "were", "what", "when", "where", "why", "wix", "site",
  "page", "pages", "using", "session", "help", "guide", "overview", "faq", "faqs",
]);

export interface RelatedTitleCatalogEntry {
  doc_id: string;
  title: string;
  titleLower: string;
  prefix: string;
  tokens: string[];
}

export interface RelatedTitleCatalog {
  entries: Map<string, RelatedTitleCatalogEntry>;
  byRareToken: Map<string, string[]>;
  byPrefix: Map<string, string[]>;
}

function extractRelatedTitleTokens(raw: string): string[] {
  const toks = raw.toLowerCase().match(/[a-z0-9.]{3,}/g) ?? [];
  const seen = new Set<string>();
  const out: string[] = [];
  for (const t of toks) {
    const clean = t.replace(/^\.+|\.+$/g, "");
    if (clean.length < 3 || RELATED_TITLE_STOPWORDS.has(clean) || seen.has(clean)) continue;
    seen.add(clean);
    out.push(clean);
  }
  return out;
}

/** Build a lightweight bounded catalog for zero-cost cross-article hints during `read_node`. */
export function buildRelatedTitleCatalog(
  docs: Iterable<{ doc_id: string; title: string }>,
  maxDocs = 25_000,
): RelatedTitleCatalog | null {
  const entries = new Map<string, RelatedTitleCatalogEntry>();
  const tokenDf = new Map<string, string[]>();
  const byPrefix = new Map<string, string[]>();
  let count = 0;
  for (const d of docs) {
    count += 1;
    if (count > maxDocs) {
      return null;
    }
    const title = (d.title ?? "").trim();
    const titleLower = title.toLowerCase();
    const colonIdx = title.indexOf(":");
    const prefix = colonIdx > 0 && colonIdx <= 36 ? titleLower.slice(0, colonIdx).trim() : "";
    const tokens = extractRelatedTitleTokens(title);
    entries.set(d.doc_id, { doc_id: d.doc_id, title, titleLower, prefix, tokens });
    if (prefix) {
      const pList = byPrefix.get(prefix) ?? [];
      if (pList.length < 150) {
        pList.push(d.doc_id);
        byPrefix.set(prefix, pList);
      }
    }
    for (const tok of tokens) {
      const list = tokenDf.get(tok) ?? [];
      list.push(d.doc_id);
      tokenDf.set(tok, list);
    }
  }
  const byRareToken = new Map<string, string[]>();
  for (const [tok, docIds] of tokenDf.entries()) {
    if (docIds.length >= 1 && docIds.length <= 50) {
      byRareToken.set(tok, docIds);
    }
  }
  return { entries, byRareToken, byPrefix };
}

/** Surface unread corpus articles explicitly mentioned in `bodyText` or sharing rare title/prefix tokens. */
export function findRelatedDocumentHintsFromCatalog(params: {
  catalog: RelatedTitleCatalog | null;
  docId: string;
  title: string;
  bodyText: string;
  scopeAllowlist?: ReadonlySet<string>;
  excludeDocIds?: ReadonlySet<string>;
  limit?: number;
}): RelatedDocumentHint[] {
  const { catalog, docId, title, bodyText, scopeAllowlist, excludeDocIds, limit = 3 } = params;
  if (!catalog || limit <= 0) return [];
  const textLower = bodyText.slice(0, 32_768).toLowerCase();
  const headingTokens = new Set(extractRelatedTitleTokens(title));
  const candidates = new Set<string>();

  for (const tok of textLower.match(/[a-z0-9._-]{3,}/g) ?? []) {
    const clean = tok.replace(/^\.+|\.+$/g, "");
    for (const did of catalog.byRareToken.get(clean) ?? []) {
      candidates.add(did);
    }
  }
  const sourceEntry = catalog.entries.get(docId);
  if (sourceEntry?.prefix) {
    for (const did of catalog.byPrefix.get(sourceEntry.prefix) ?? []) {
      candidates.add(did);
    }
  }
  for (const hTok of headingTokens) {
    for (const did of catalog.byRareToken.get(hTok) ?? []) {
      candidates.add(did);
    }
  }

  const scored: Array<{
    doc_id: string;
    title: string;
    reason: RelatedDocumentHint["reason"];
    score: number;
  }> = [];
  for (const candId of candidates) {
    if (candId === docId) continue;
    if (excludeDocIds?.has(candId)) continue;
    if (scopeAllowlist && !scopeAllowlist.has(candId)) continue;
    const cand = catalog.entries.get(candId);
    if (!cand) continue;

    let score = 0;
    let reason: RelatedDocumentHint["reason"] = "related_topic";
    if (cand.titleLower.length >= 14 && cand.tokens.length >= 3 && textLower.includes(cand.titleLower)) {
      score += 10.0;
      reason = "referenced_in_doc";
    }
    if (score >= 3.0) {
      scored.push({ doc_id: cand.doc_id, title: cand.title, reason, score });
    }
  }

  scored.sort((a, b) => b.score - a.score || a.title.localeCompare(b.title));
  return scored.slice(0, limit).map(({ doc_id, title: t, reason }) => ({ doc_id, title: t, reason }));
}

/** Extract explicit `out_links_json` / `stage1_related_docs_json` / `in_links_json` hints from `native_metadata`. */
export function extractMetadataLinkHints(params: {
  docId: string;
  docTitle?: string;
  nativeMetadata: Record<string, unknown> | undefined;
  scopeAllowlist?: ReadonlySet<string>;
  excludeDocIds?: ReadonlySet<string>;
  limit?: number;
  docExists?: (id: string) => boolean;
}): RelatedDocumentHint[] {
  const { docId, docTitle, nativeMetadata, scopeAllowlist, excludeDocIds, limit = 3, docExists } = params;
  if (!nativeMetadata || limit <= 0) return [];
  const docTitleNorm = (docTitle ?? "").trim().toLowerCase();
  const hints: RelatedDocumentHint[] = [];
  const seen = new Set<string>();

  const parseField = (
    raw: unknown,
    reason: RelatedDocumentHint["reason"],
    includeRelation = false,
    predicate?: (relation: string, baseTitle: string) => boolean,
  ) => {
    if (typeof raw !== "string" || !raw.trim()) return;
    let parsed: unknown;
    try {
      parsed = JSON.parse(raw);
    } catch {
      return;
    }
    if (!Array.isArray(parsed)) return;
    for (const item of parsed) {
      if (hints.length >= limit) break;
      if (!item || typeof item !== "object") continue;
      const obj = item as {
        target_doc_id?: unknown;
        doc_id?: unknown;
        target_title?: unknown;
        title?: unknown;
        relation?: unknown;
      };
      const candId = String(obj.target_doc_id ?? obj.doc_id ?? "").trim();
      const baseTitle = String(obj.target_title ?? obj.title ?? candId).trim() || candId;
      const rawRel = typeof obj.relation === "string" ? obj.relation.trim() : "";
      if (predicate && !predicate(rawRel, baseTitle)) continue;
      const relStr = includeRelation && rawRel ? ` (${rawRel})` : "";
      const candTitle = `${baseTitle}${relStr}`;
      if (!candId || candId === docId || seen.has(candId)) continue;
      if (excludeDocIds?.has(candId)) continue;
      if (scopeAllowlist && !scopeAllowlist.has(candId) && !candId.startsWith("wiki_")) continue;
      if (docExists && !docExists(candId)) continue;
      seen.add(candId);
      hints.push({ doc_id: candId, title: candTitle, reason });
    }
  };

  const isThreadRelation = (rel: string): boolean =>
    rel === "thread_sibling" ||
    rel === "next_in_thread" ||
    rel === "prev_in_thread" ||
    rel === "thread_opener";

  const isGroundedRelation = (rel: string): boolean =>
    isThreadRelation(rel) ||
    rel.startsWith("entity:") ||
    rel.startsWith("entity_wiki:") ||
    rel.startsWith("shared_concept:");

  parseField(
    nativeMetadata.stage1_related_docs_json,
    "same_thread_or_channel",
    true,
    (rel, baseTitle) =>
      isThreadRelation(rel) ||
      (Boolean(docTitleNorm) &&
        isGroundedRelation(rel) &&
        baseTitle.trim().toLowerCase() === docTitleNorm),
  );
  if (hints.length < limit) {
    parseField(nativeMetadata.entity_links_json, "referenced_in_doc", true);
  }
  if (hints.length < limit) {
    parseField(nativeMetadata.out_links_json, "referenced_in_doc", false);
  }
  if (hints.length < limit) {
    parseField(nativeMetadata.in_links_json, "related_topic", false);
  }
  if (hints.length < limit) {
    parseField(
      nativeMetadata.stage1_related_docs_json,
      "related_topic",
      true,
      (rel) => isGroundedRelation(rel),
    );
  }
  return hints;
}

/** Parse Stage-1 structural/semantic navigation metadata stored inside `native_metadata`. */
export function extractStage1DocNavigationInfo(params: {
  docId: string;
  nativeMetadata: Record<string, unknown> | undefined;
  docExists?: (id: string) => boolean;
}): Stage1DocNavigationInfo | undefined {
  const { docId, nativeMetadata, docExists } = params;
  if (!nativeMetadata) return undefined;

  let metaObj: Record<string, unknown> | undefined;
  if (typeof nativeMetadata.stage1_meta_json === "string" && nativeMetadata.stage1_meta_json.trim()) {
    try {
      const parsed = JSON.parse(nativeMetadata.stage1_meta_json) as unknown;
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        metaObj = parsed as Record<string, unknown>;
      }
    } catch {
      metaObj = undefined;
    }
  }

  const relatedDocs: Array<{ target_doc_id: string; target_title: string; relation?: string }> = [];
  if (
    typeof nativeMetadata.stage1_related_docs_json === "string" &&
    nativeMetadata.stage1_related_docs_json.trim()
  ) {
    try {
      const parsedRel = JSON.parse(nativeMetadata.stage1_related_docs_json) as unknown;
      if (Array.isArray(parsedRel)) {
        const seen = new Set<string>();
        for (const item of parsedRel) {
          if (!item || typeof item !== "object") continue;
          const obj = item as Record<string, unknown>;
          const tid = String(obj.target_doc_id ?? "").trim();
          const ttitle = String(obj.target_title ?? tid).trim() || tid;
          const rel = typeof obj.relation === "string" && obj.relation.trim() ? obj.relation.trim() : undefined;
          if (!tid || tid === docId || seen.has(tid)) continue;
          if (docExists && !docExists(tid)) continue;
          seen.add(tid);
          relatedDocs.push({
            target_doc_id: tid,
            target_title: ttitle,
            ...(rel ? { relation: rel } : {}),
          });
        }
      }
    } catch {
      // Ignore malformed stage1_related_docs_json
    }
  }

  const docKind =
    typeof nativeMetadata.doc_kind === "string" && nativeMetadata.doc_kind.trim()
      ? nativeMetadata.doc_kind.trim()
      : undefined;
  const wikiCardType =
    typeof nativeMetadata.wiki_card_type === "string" && nativeMetadata.wiki_card_type.trim()
      ? nativeMetadata.wiki_card_type.trim()
      : undefined;
  const nextThreadId =
    typeof nativeMetadata.next_in_thread_doc_id === "string" && nativeMetadata.next_in_thread_doc_id.trim()
      ? nativeMetadata.next_in_thread_doc_id.trim()
      : undefined;
  const prevThreadId =
    typeof nativeMetadata.prev_in_thread_doc_id === "string" && nativeMetadata.prev_in_thread_doc_id.trim()
      ? nativeMetadata.prev_in_thread_doc_id.trim()
      : undefined;
  const openerThreadId =
    typeof nativeMetadata.thread_opener_doc_id === "string" && nativeMetadata.thread_opener_doc_id.trim()
      ? nativeMetadata.thread_opener_doc_id.trim()
      : undefined;
  let linkedDocIds: string[] | undefined;
  if (typeof nativeMetadata.linked_doc_ids_json === "string" && nativeMetadata.linked_doc_ids_json.trim()) {
    try {
      const parsedLinked = JSON.parse(nativeMetadata.linked_doc_ids_json) as unknown;
      if (Array.isArray(parsedLinked)) {
        linkedDocIds = parsedLinked.map((x) => String(x ?? "").trim()).filter(Boolean);
      }
    } catch {
      linkedDocIds = undefined;
    }
  } else if (Array.isArray(nativeMetadata.linked_doc_ids)) {
    linkedDocIds = nativeMetadata.linked_doc_ids.map((x) => String(x ?? "").trim()).filter(Boolean);
  }
  if (
    (!linkedDocIds || linkedDocIds.length === 0) &&
    typeof nativeMetadata.out_links_json === "string" &&
    nativeMetadata.out_links_json.trim()
  ) {
    try {
      const parsedOutLinks = JSON.parse(nativeMetadata.out_links_json) as unknown;
      if (Array.isArray(parsedOutLinks)) {
        const extracted = parsedOutLinks
          .map((x) =>
            x && typeof x === "object" ? String((x as Record<string, unknown>).target_doc_id ?? "").trim() : "",
          )
          .filter(Boolean);
        if (extracted.length > 0) {
          linkedDocIds = extracted;
        }
      }
    } catch {
      // Ignore malformed out_links_json
    }
  }

  let canonicalMetadata: CanonicalMetadataSummary | undefined;
  const rawCanon = nativeMetadata.canonical_metadata_json;
  let canonObj: Record<string, unknown> | undefined;
  if (typeof rawCanon === "string" && rawCanon.trim()) {
    try {
      const parsedCanon = JSON.parse(rawCanon) as unknown;
      if (parsedCanon && typeof parsedCanon === "object" && !Array.isArray(parsedCanon)) {
        canonObj = parsedCanon as Record<string, unknown>;
      }
    } catch {
      canonObj = undefined;
    }
  } else if (rawCanon && typeof rawCanon === "object" && !Array.isArray(rawCanon)) {
    canonObj = rawCanon as Record<string, unknown>;
  }
  if (canonObj) {
    const strField = (k: string): string | undefined => {
      const v = canonObj?.[k];
      return typeof v === "string" && v.trim() ? v.trim() : undefined;
    };
    const arrField = (k: string): string[] | undefined => {
      const v = canonObj?.[k];
      if (!Array.isArray(v)) return undefined;
      const items = v.map((x) => String(x ?? "").trim()).filter(Boolean);
      return items.length > 0 ? items : undefined;
    };
    const sourceType = strField("source_type");
    const createdDate = strField("created_date");
    const author = strField("author");
    const owner = strField("owner");
    const container = strField("container");
    const projectScope = strField("project_scope");
    const nativeStatus = strField("native_status");
    const partitionKey = strField("partition_key");
    const participants = arrField("participants");
    const refIds = arrField("ref_ids");

    const badgeParts: string[] = [];
    if (sourceType && sourceType !== "agent_session") badgeParts.push(`type=${sourceType}`);
    if (nativeStatus && nativeStatus !== "unknown") badgeParts.push(`status=${nativeStatus}`);
    if (createdDate) badgeParts.push(`date=${createdDate}`);
    if (participants?.length) badgeParts.push(`actors=${participants.slice(0, 3).join(",")}`);
    else if (author) badgeParts.push(`author=${author}`);
    if (container && !(sourceType === "agent_session" && docId.includes(container))) {
      badgeParts.push(`container=${container}`);
    }
    if (refIds?.length) badgeParts.push(`refs=${refIds.slice(0, 2).join(",")}`);
    const badgeLine = truncateUtf8Safe(badgeParts.join(" | "), 120);
    if (badgeLine) {
      canonicalMetadata = {
        ...(partitionKey ? { partition_key: partitionKey } : {}),
        ...(sourceType ? { source_type: sourceType } : {}),
        ...(container ? { container } : {}),
        ...(createdDate ? { created_date: createdDate } : {}),
        ...(author ? { author } : {}),
        ...(owner ? { owner } : {}),
        ...(participants ? { participants } : {}),
        ...(projectScope ? { project_scope: projectScope } : {}),
        ...(nativeStatus ? { native_status: nativeStatus } : {}),
        ...(refIds ? { ref_ids: refIds } : {}),
        badge_line: badgeLine,
      };
    }
  }
  const rawSourceType =
    typeof nativeMetadata.source_type === "string" && nativeMetadata.source_type.trim()
      ? nativeMetadata.source_type.trim()
      : undefined;
  if (!canonicalMetadata && rawSourceType && rawSourceType !== "agent_session") {
    canonicalMetadata = {
      source_type: rawSourceType,
      badge_line: `source=${rawSourceType}`,
    };
  }

  let kgTimelineSummary: KgTimelineSummary | undefined;
  const rawKg = nativeMetadata.kg_events_json;
  let kgArr: unknown[] | undefined;
  if (typeof rawKg === "string" && rawKg.trim()) {
    try {
      const parsedKg = JSON.parse(rawKg) as unknown;
      if (Array.isArray(parsedKg)) kgArr = parsedKg;
    } catch {
      kgArr = undefined;
    }
  } else if (Array.isArray(rawKg)) {
    kgArr = rawKg;
  }
  if (kgArr && kgArr.length > 0) {
    const dated: Array<{ iso: string; docId: string; state: string }> = [];
    let deadEndCount = 0;
    for (const item of kgArr) {
      if (!item || typeof item !== "object") continue;
      const ev = item as Record<string, unknown>;
      const iso = String(ev.iso_date ?? "").trim();
      const sdoc = String(ev.source_doc_id ?? "").trim();
      const st = String(ev.lifecycle_state ?? "").trim().toUpperCase();
      if (st === "ATTEMPT_FAILED" || st === "REPEATED_FAILURE" || st === "SUPERSEDED" || st === "FAILED") {
        deadEndCount += 1;
      }
      if (iso && iso !== "0000-00-00") {
        dated.push({ iso, docId: sdoc, state: st });
      }
    }
    dated.sort((a, b) => a.iso.localeCompare(b.iso));
    const earliest = dated[0];
    const latest = dated[dated.length - 1];
    const dateSpan =
      earliest && latest
        ? earliest.iso === latest.iso
          ? earliest.iso
          : `${earliest.iso}..${latest.iso}`
        : undefined;
    const summaryParts: string[] = [
      `${kgArr.length} events${dateSpan ? ` (${dateSpan})` : ""}`,
    ];
    if (earliest?.docId) {
      summaryParts.push(`earliest=${earliest.iso} [${earliest.docId}]`);
    }
    if (latest?.docId && (latest.docId !== earliest?.docId || latest.iso !== earliest?.iso)) {
      summaryParts.push(`latest=${latest.iso} [${latest.docId}]`);
    }
    if (deadEndCount > 0) {
      summaryParts.push(`dead_ends=${deadEndCount}`);
    }
    kgTimelineSummary = {
      event_count: kgArr.length,
      ...(dateSpan ? { date_span: dateSpan } : {}),
      ...(earliest?.docId ? { earliest_doc_id: earliest.docId } : {}),
      ...(earliest?.iso ? { earliest_date: earliest.iso } : {}),
      ...(latest?.docId ? { latest_doc_id: latest.docId } : {}),
      ...(latest?.iso ? { latest_date: latest.iso } : {}),
      dead_end_count: deadEndCount,
      summary_line: truncateUtf8Safe(summaryParts.join(" | "), 180),
    };
  }

  if (
    !metaObj &&
    relatedDocs.length === 0 &&
    !docKind &&
    !nextThreadId &&
    !prevThreadId &&
    !openerThreadId &&
    !linkedDocIds?.length &&
    !canonicalMetadata &&
    !kgTimelineSummary
  ) {
    return undefined;
  }

  const toStrArray = (raw: unknown): string[] | undefined =>
    Array.isArray(raw)
      ? raw.map((x) => String(x ?? "").trim()).filter(Boolean)
      : undefined;

  const sectionHighlights: Array<{ heading: string; role: string }> = [];
  if (Array.isArray(metaObj?.section_highlights)) {
    for (const h of metaObj.section_highlights) {
      if (!h || typeof h !== "object") continue;
      const obj = h as Record<string, unknown>;
      const heading = String(obj.heading ?? "").trim();
      const role = String(obj.role ?? "").trim();
      if (heading && role) {
        sectionHighlights.push({ heading, role });
      }
    }
  }

  const sectionSummaries: Array<{ heading: string; summary: string }> = [];
  if (Array.isArray(metaObj?.section_summaries)) {
    for (const s of metaObj.section_summaries) {
      if (!s || typeof s !== "object") continue;
      const obj = s as Record<string, unknown>;
      const heading = String(obj.heading ?? "").trim();
      const sum = String(obj.summary ?? "").trim();
      if (heading && sum) {
        sectionSummaries.push({ heading, summary: sum });
      }
    }
  }

  const episodicFacts: Array<{ timestamp?: string; actor?: string; fact: string; state?: string }> = [];
  if (Array.isArray(metaObj?.episodic_facts)) {
    for (const ef of metaObj.episodic_facts) {
      if (!ef || typeof ef !== "object") continue;
      const obj = ef as Record<string, unknown>;
      const fact = String(obj.fact ?? "").trim();
      if (!fact) continue;
      const ts = typeof obj.timestamp === "string" && obj.timestamp.trim() ? obj.timestamp.trim() : undefined;
      const actor = typeof obj.actor === "string" && obj.actor.trim() ? obj.actor.trim() : undefined;
      const st = typeof obj.state === "string" && obj.state.trim() ? obj.state.trim() : undefined;
      episodicFacts.push({
        ...(ts ? { timestamp: ts } : {}),
        ...(actor ? { actor } : {}),
        fact,
        ...(st ? { state: st } : {}),
      });
    }
  }

  const summary =
    typeof metaObj?.summary === "string" && metaObj.summary.trim() ? metaObj.summary.trim() : undefined;
  const applicabilityScope =
    typeof metaObj?.applicability_scope === "string" && metaObj.applicability_scope.trim()
      ? metaObj.applicability_scope.trim()
      : undefined;
  const temporalOrStatus =
    typeof metaObj?.temporal_or_status === "string" && metaObj.temporal_or_status.trim()
      ? metaObj.temporal_or_status.trim()
      : undefined;
  const threadId =
    typeof metaObj?.thread_id === "string" && metaObj.thread_id.trim()
      ? metaObj.thread_id.trim()
      : typeof nativeMetadata.thread_id === "string" && nativeMetadata.thread_id.trim()
        ? nativeMetadata.thread_id.trim()
        : undefined;
  const threadRange =
    typeof metaObj?.thread_range === "string" && metaObj.thread_range.trim()
      ? metaObj.thread_range.trim()
      : undefined;

  return {
    ...(summary ? { summary } : {}),
    ...(applicabilityScope ? { applicability_scope: applicabilityScope } : {}),
    ...(toStrArray(metaObj?.core_entities)?.length ? { core_entities: toStrArray(metaObj?.core_entities) } : {}),
    ...(toStrArray(metaObj?.explicit_abstractions)?.length
      ? { explicit_abstractions: toStrArray(metaObj?.explicit_abstractions) }
      : {}),
    ...(toStrArray(metaObj?.global_concepts)?.length
      ? { global_concepts: toStrArray(metaObj?.global_concepts) }
      : {}),
    ...(sectionHighlights.length > 0 ? { section_highlights: sectionHighlights } : {}),
    ...(sectionSummaries.length > 0 ? { section_summaries: sectionSummaries } : {}),
    ...(episodicFacts.length > 0 ? { episodic_facts: episodicFacts } : {}),
    ...(temporalOrStatus ? { temporal_or_status: temporalOrStatus } : {}),
    ...(threadId ? { thread_id: threadId } : {}),
    ...(threadRange ? { thread_range: threadRange } : {}),
    ...(nextThreadId ? { next_in_thread_doc_id: nextThreadId } : {}),
    ...(prevThreadId ? { prev_in_thread_doc_id: prevThreadId } : {}),
    ...(openerThreadId ? { thread_opener_doc_id: openerThreadId } : {}),
    ...(docKind ? { doc_kind: docKind } : {}),
    ...(wikiCardType ? { wiki_card_type: wikiCardType } : {}),
    ...(linkedDocIds?.length ? { linked_doc_ids: linkedDocIds } : {}),
    ...(relatedDocs.length > 0 ? { related_docs: relatedDocs } : {}),
    ...(canonicalMetadata ? { canonical_metadata: canonicalMetadata } : {}),
    ...(kgTimelineSummary ? { kg_timeline_summary: kgTimelineSummary } : {}),
  };
}

const HERB_SLACK_ID_RE = /^([^/]+\/\d{8})-(\d+)-[a-f0-9]+$/i;
const SESSION_ID_RE = /^(.+__session_)(\d+)$/;

/** Infer structural Slack thread / session sequential neighbors directly from doc_id & channel title. */
export function inferStructuralThreadNeighbors(params: {
  docId: string;
  title: string;
  listSamePrefixDocs: (prefix: string) => Array<{ doc_id: string; title: string }>;
  docExists: (id: string) => boolean;
}): {
  prev_in_thread_doc_id?: string;
  next_in_thread_doc_id?: string;
  thread_opener_doc_id?: string;
} | undefined {
  const { docId, title, listSamePrefixDocs, docExists } = params;

  const herbMatch = docId.match(HERB_SLACK_ID_RE);
  if (herbMatch) {
    const prefix = herbMatch[1]!;
    const myIdx = Number.parseInt(herbMatch[2]!, 10);
    const peers: Array<{ doc_id: string; idx: number }> = [];
    for (const row of listSamePrefixDocs(prefix)) {
      if (row.title !== title) continue;
      const pm = row.doc_id.match(HERB_SLACK_ID_RE);
      if (pm && pm[1] === prefix) {
        peers.push({ doc_id: row.doc_id, idx: Number.parseInt(pm[2]!, 10) });
      }
    }
    if (peers.length <= 1) return undefined;
    peers.sort((a, b) => a.idx - b.idx || a.doc_id.localeCompare(b.doc_id));
    const prev = [...peers].reverse().find((p) => p.idx < myIdx)?.doc_id;
    const next = peers.find((p) => p.idx > myIdx)?.doc_id;
    const opener = peers[0]?.doc_id;
    if (!prev && !next) return undefined;
    return {
      ...(prev ? { prev_in_thread_doc_id: prev } : {}),
      ...(next ? { next_in_thread_doc_id: next } : {}),
      ...(opener && opener !== docId ? { thread_opener_doc_id: opener } : {}),
    };
  }

  const sessMatch = docId.match(SESSION_ID_RE);
  if (sessMatch) {
    const prefix = sessMatch[1]!;
    const idx = Number.parseInt(sessMatch[2]!, 10);
    const prevCand = idx > 1 ? `${prefix}${idx - 1}` : undefined;
    const nextCand = `${prefix}${idx + 1}`;
    const prev = prevCand && docExists(prevCand) ? prevCand : undefined;
    const next = docExists(nextCand) ? nextCand : undefined;
    if (!prev && !next) return undefined;
    return {
      ...(prev ? { prev_in_thread_doc_id: prev } : {}),
      ...(next ? { next_in_thread_doc_id: next } : {}),
    };
  }

  return undefined;
}
