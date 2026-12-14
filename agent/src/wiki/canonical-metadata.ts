/**
 * Canonical 10-key Metadata Schema, Partition Identity Alias Map, and Badge Formatter (`wiki/canonical-metadata.ts`).
 *
 * Ports `src/agent_retrieval/compiler/canonical_metadata.py` with zero Python dependency.
 */

import type { WikiScalarMeta } from "./models.ts";

export const CANONICAL_SOURCE_TYPES = [
  "slack",
  "email",
  "pr_issue",
  "meeting",
  "agent_session",
  "doc",
  "kb_article",
  "wiki_card",
] as const;

export const CANONICAL_STATUSES = [
  "open",
  "merged",
  "closed",
  "draft",
  "resolved",
  "superseded",
  "active",
  "unknown",
] as const;

export type CanonicalSourceType = (typeof CANONICAL_SOURCE_TYPES)[number];
export type CanonicalStatus = (typeof CANONICAL_STATUSES)[number];

export interface CanonicalMetadataRecord {
  partition_key: string;
  source_type: string;
  container: string;
  created_date: string;
  author: string;
  owner: string;
  participants: string[];
  project_scope: string;
  native_status: string;
  ref_ids: string[];
}

export interface CanonicalDocLike {
  doc_id?: string;
  doc_type?: string;
  title?: string;
  raw_utf8_text?: string;
  native_metadata?: Record<string, WikiScalarMeta>;
}

const MONTHS: Record<string, number> = {
  january: 1,
  jan: 1,
  february: 2,
  feb: 2,
  march: 3,
  mar: 3,
  april: 4,
  apr: 4,
  may: 5,
  june: 6,
  jun: 6,
  july: 7,
  jul: 7,
  august: 8,
  aug: 8,
  september: 9,
  sep: 9,
  sept: 9,
  october: 10,
  oct: 10,
  november: 11,
  nov: 11,
  december: 12,
  dec: 12,
};

const MONTH_PATTERN = Object.keys(MONTHS).join("|");
const ISO_YMD_RE = /\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b/;
const DMY_MONTH_RE = new RegExp(`\\b(\\d{1,2})\\s+(${MONTH_PATTERN}),?\\s+(\\d{4})\\b`, "i");
const MONTH_DY_RE = new RegExp(`\\b(${MONTH_PATTERN})\\s+(\\d{1,2}),?\\s+(\\d{4})\\b`, "i");
const MONTH_Y_RE = new RegExp(`\\b(${MONTH_PATTERN})\\s+(\\d{4})\\b`, "i");
const YM_RE = /\b(\d{4})-(\d{2})\b/;
const COMPACT_YMD_RE = /(?<!\d)(\d{4})(\d{2})(\d{2})(?!\d)/;

const EID_WITH_NAME_RE = /\b(eid_[0-9a-z_-]+)\s*\(([^,)\n]{2,64})/gi;
const EID_WITH_NAME_SINGLE_RE = /\b(eid_[0-9a-z_-]+)\s*\(([^,)\n]{2,64})/i;
const HEADER_AUTHOR_RE = /^(?:author|from|sender|assignee|owner|created\s+by|speaker)\s*:\s*([^\n|<]{2,80})/gim;
const HEADER_AUTHOR_SINGLE_RE = /^(?:author|from|sender|assignee|owner|created\s+by|speaker)\s*:\s*([^\n|<]{2,80})/im;
const AT_HANDLE_RE = /(?<![A-Za-z0-9_])@([A-Za-z0-9_.-]{2,40})/g;
const SPEAKERS_HEADER_RE = /^speakers?\s*:\s*([^\n|]+)/gim;
const TURN_SPEAKER_RE = /^(?:\[D\d+:\d+\]\s+)?\[([^\|\]]{1,40})\s*\|/gm;
const DIALOGUE_NAME_RE = /^(?!L\d+:)([A-Z][A-Za-z0-9_.-]{1,24}(?:\s+[A-Z][A-Za-z0-9_.-]{1,24})?)\s*:\s+\S/gm;
const SLACK_POSTER_SINGLE_RE = /(?:posted\s+by\s+@?([A-Za-z0-9_ .-]{2,36})|^from\s*:\s*@?([A-Za-z0-9_ .-]{2,36}))/im;

const ACTOR_STOPWORDS = new Set([
  "unknown",
  "none",
  "n/a",
  "document",
  "system",
  "user",
  "assistant",
  "you",
  "me",
  "him",
  "her",
  "them",
  "us",
  "it",
  "that",
  "this",
  "the",
  "a",
  "an",
  "yesterday",
  "today",
  "tomorrow",
]);

const SYNTHETIC_ACTOR_PREFIXES = [
  "chronological context",
  "prev session",
  "next session",
  "navigation lead",
  "shared image",
  "photo",
  "image",
  "attachment",
  "session ",
  "date",
  "turn ",
  "step ",
  "unknown",
  "none",
  "n/a",
  "document",
  "system",
  "user",
  "assistant",
];

const PR_REF_RE = /(?:\bPR\s*#\s*|\/pull\/)(\d{1,7})\b/gi;
const ISSUE_REF_RE = /(?:\b(?:issue|bug)\s*#\s*|\/issues\/)(\d{1,7})\b/gi;
const TICKET_REF_RE = /\b([A-Z]{2,8}-\d{1,7})\b/g;
const CONTAINER_BRACKET_RE = /^\[[^|\]]+\|\s*([^\]]+)\]\s*(.*)$/;
const RESOLVED_PARTICIPANTS_LINE_RE = /^-\s*Resolved\s+Participants\s*:\s*(.+)$/gim;
const PR_BY_EID_SINGLE_RE = /\bby\s+(eid_[0-9a-z_-]+)\b/i;
const BODY_CREATED_ISO_SINGLE_RE = /(?:\bcreated\s*=\s*|\()(\d{4}-\d{2}-\d{2})(?:T\d{2}:\d{2}|\b)/;
const MEETING_ATTENDEES_LINE_SINGLE_RE = /^Attendees\s*\n([^\n]+)/m;

function pad2(n: number): string {
  return String(n).padStart(2, "0");
}

function pad4(n: number): string {
  return String(n).padStart(4, "0");
}

function isValidCalendarYmd(y: number, mo: number, d: number): boolean {
  const dt = new Date(Date.UTC(y, mo - 1, d));
  return dt.getUTCFullYear() === y && dt.getUTCMonth() + 1 === mo && dt.getUTCDate() === d;
}

export function parseCreatedDate(rawExpr: string): string {
  const s = (rawExpr || "").trim();
  if (!s || s === "0000-00-00") return "";

  let m = ISO_YMD_RE.exec(s);
  if (m) {
    const y = Number(m[1]);
    const mo = Number(m[2]);
    const d = Number(m[3]);
    if (y >= 1970 && y <= 2099 && mo >= 1 && mo <= 12 && d >= 1 && d <= 31) {
      return `${pad4(y)}-${pad2(mo)}-${pad2(d)}`;
    }
  }

  m = DMY_MONTH_RE.exec(s);
  if (m) {
    const d = Number(m[1]);
    const mo = MONTHS[m[2]!.toLowerCase()]!;
    const y = Number(m[3]);
    if (y >= 1970 && y <= 2099 && d >= 1 && d <= 31) {
      return `${pad4(y)}-${pad2(mo)}-${pad2(d)}`;
    }
  }

  m = MONTH_DY_RE.exec(s);
  if (m) {
    const mo = MONTHS[m[1]!.toLowerCase()]!;
    const d = Number(m[2]);
    const y = Number(m[3]);
    if (y >= 1970 && y <= 2099 && d >= 1 && d <= 31) {
      return `${pad4(y)}-${pad2(mo)}-${pad2(d)}`;
    }
  }

  m = MONTH_Y_RE.exec(s);
  if (m) {
    const mo = MONTHS[m[1]!.toLowerCase()]!;
    const y = Number(m[2]);
    if (y >= 1970 && y <= 2099) {
      return `${pad4(y)}-${pad2(mo)}-01`;
    }
  }

  m = YM_RE.exec(s);
  if (m) {
    const y = Number(m[1]);
    const mo = Number(m[2]);
    if (y >= 1970 && y <= 2099 && mo >= 1 && mo <= 12) {
      return `${pad4(y)}-${pad2(mo)}-01`;
    }
  }

  m = COMPACT_YMD_RE.exec(s);
  if (m) {
    const y = Number(m[1]);
    const mo = Number(m[2]);
    const d = Number(m[3]);
    if (y >= 1990 && y <= 2099 && isValidCalendarYmd(y, mo, d)) {
      return `${pad4(y)}-${pad2(mo)}-${pad2(d)}`;
    }
  }

  return "";
}

function cleanActorToken(raw: string): string {
  const s = raw
    .trim()
    .replace(/^@+/, "")
    .replace(/\s+/g, " ")
    .replace(/^[\s,;:|[\]()\"']+|[\s,;:|[\]()\"']+$/g, "");
  if (!s || s.length > 36 || s.split(" ").length > 4) return "";
  if (s.includes(":") || s.includes("=") || /[.?!/,]/.test(s.replace(/\//g, ""))) {
    // match python: any(ch in s for ch in (".", "?", "!", ","))
    if (/[.?!,]/.test(s)) return "";
  }
  if (s.includes(":") || s.includes("=")) return "";
  const low = s.toLowerCase();
  if (!low.startsWith("eid_") && s[0] === s[0]!.toLowerCase() && s[0] !== s[0]!.toUpperCase()) {
    return "";
  }
  if (
    ACTOR_STOPWORDS.has(low) ||
    SYNTHETIC_ACTOR_PREFIXES.includes(low) ||
    SYNTHETIC_ACTOR_PREFIXES.some((p) => low.startsWith(p))
  ) {
    return "";
  }
  return s;
}

function canonicalizeActor(raw: string, aliasMap?: Readonly<Record<string, string>>): string {
  const rawS = raw.trim();
  if (!rawS) return "";
  const mEid = EID_WITH_NAME_SINGLE_RE.exec(rawS);
  if (mEid) {
    const eid = mEid[1]!.trim().toLowerCase();
    const inner = cleanActorToken(mEid[2]!);
    if (aliasMap && aliasMap[eid]) return aliasMap[eid]!;
    if (inner) return inner;
  }
  const rawLow = rawS.toLowerCase();
  const strippedLow = rawLow.replace(/^@+/, "").replace(/^[\s,;:|[\]()\"']+|[\s,;:|[\]()\"']+$/g, "");
  if (aliasMap) {
    for (const key of [rawLow, strippedLow, `@${strippedLow}`, strippedLow.replace(/ /g, "")]) {
      if (aliasMap[key]) return aliasMap[key]!;
    }
  }
  return cleanActorToken(rawS);
}

function collectMetaActors(val: unknown): string[] {
  if (typeof val === "string" && val.trim()) {
    if (val.trim().startsWith("[")) {
      try {
        const parsed = JSON.parse(val);
        if (Array.isArray(parsed)) return parsed.map((x) => String(x));
      } catch {
        // fall through to comma split
      }
    }
    return val.split(",");
  }
  if (Array.isArray(val)) {
    return val.map((x) => String(x));
  }
  return [];
}

export function buildPartitionIdentityAliasMap(
  docs: readonly CanonicalDocLike[],
): Record<string, string> {
  const aliasMap: Record<string, string> = {};
  const canonicalNames: string[] = [];

  const register = (alias: string, canonical: string): void => {
    const c = cleanActorToken(canonical);
    const a = alias.trim().toLowerCase();
    if (!c || !a) return;
    if (!(a in aliasMap)) aliasMap[a] = c;
    if (!a.startsWith("@") && !(`@${a}` in aliasMap)) {
      aliasMap[`@${a}`] = c;
    }
    if (!(c.toLowerCase() in aliasMap)) {
      aliasMap[c.toLowerCase()] = c;
    }
  };

  for (const doc of docs) {
    const meta = doc.native_metadata ?? {};
    const rawHead = String(doc.raw_utf8_text ?? "").slice(0, 2400);
    const title = String(doc.title ?? "");
    const combined = `${title}\n${rawHead}`;

    for (const m of combined.matchAll(EID_WITH_NAME_RE)) {
      const eid = m[1]!.trim();
      const fullName = cleanActorToken(m[2]!);
      if (fullName) {
        canonicalNames.push(fullName);
        register(eid, fullName);
        register(fullName.replace(/ /g, ""), fullName);
        register(fullName.replace(/ /g, "."), fullName);
        register(fullName.replace(/ /g, "_"), fullName);
      }
    }

    for (const fieldName of ["author", "owner", "speakers", "speaker"] as const) {
      for (const part of collectMetaActors(meta[fieldName])) {
        const cname = cleanActorToken(part);
        if (cname) {
          canonicalNames.push(cname);
          register(cname, cname);
        }
      }
    }

    for (const m of rawHead.matchAll(SPEAKERS_HEADER_RE)) {
      for (const part of m[1]!.split(",")) {
        const cname = cleanActorToken(part);
        if (cname) {
          canonicalNames.push(cname);
          register(cname, cname);
        }
      }
    }

    for (const m of rawHead.matchAll(HEADER_AUTHOR_RE)) {
      const cname = cleanActorToken(m[1]!);
      if (cname && cname.includes(" ")) {
        canonicalNames.push(cname);
        register(cname, cname);
        register(cname.replace(/ /g, ""), cname);
      }
    }
  }

  const byCompact: Record<string, string> = {};
  for (const c of canonicalNames) {
    byCompact[c.toLowerCase().replace(/[^a-z0-9]/g, "")] = c;
  }

  for (const doc of docs) {
    const rawHead = String(doc.raw_utf8_text ?? "").slice(0, 2400);
    for (const m of rawHead.matchAll(AT_HANDLE_RE)) {
      const handle = m[1]!.trim().toLowerCase();
      const compact = handle.replace(/[^a-z0-9]/g, "");
      if (byCompact[compact]) {
        register(handle, byCompact[compact]!);
      }
    }
  }

  return aliasMap;
}

export function extractRefIds(text: string, title = "", docId = ""): string[] {
  const combined = `${docId}\n${title}\n${text.slice(0, 4000)}`;
  const found: string[] = [];
  const seen = new Set<string>();

  const add = (val: string): void => {
    if (!seen.has(val) && found.length < 12) {
      seen.add(val);
      found.push(val);
    }
  };

  for (const m of combined.matchAll(PR_REF_RE)) {
    add(`PR#${Number.parseInt(m[1]!, 10)}`);
  }
  for (const m of combined.matchAll(ISSUE_REF_RE)) {
    add(`ISSUE-${Number.parseInt(m[1]!, 10)}`);
  }
  const falsePositivePrefixes = new Set(["UTF", "ISO", "SHA", "HTTP", "HTTPS", "UUID", "API", "BM"]);
  for (const m of combined.matchAll(TICKET_REF_RE)) {
    const tok = m[1]!.toUpperCase();
    const dash = tok.indexOf("-");
    const prefix = dash >= 0 ? tok.slice(0, dash) : tok;
    if (falsePositivePrefixes.has(prefix)) continue;
    if (prefix === "PR" && dash >= 0) {
      add(`PR#${Number.parseInt(tok.slice(dash + 1), 10)}`);
    } else {
      add(tok);
    }
  }
  return found;
}

function inferSourceType(doc: CanonicalDocLike): string {
  const meta = doc.native_metadata ?? {};
  const docId = String(doc.doc_id ?? "");
  const docType = String(doc.doc_type ?? "");
  const docKind = String(meta.doc_kind ?? "").trim().toLowerCase();
  const rawSt = String(meta.source_type ?? "").trim().toLowerCase();
  const titleLow = String(doc.title ?? "").toLowerCase();

  if (docKind === "wiki_card" || docId.startsWith("wiki_entity::") || docId.startsWith("wiki_disambig::")) {
    return "wiki_card";
  }
  if ((CANONICAL_SOURCE_TYPES as readonly string[]).includes(rawSt)) {
    return rawSt;
  }
  if (rawSt.includes("slack")) return "slack";
  if (rawSt.includes("email") || rawSt.includes("mail")) return "email";
  if (rawSt.includes("pr") || rawSt.includes("pull") || rawSt.includes("issue") || rawSt.includes("github")) {
    return "pr_issue";
  }
  if (rawSt.includes("meeting") || rawSt.includes("transcript")) return "meeting";
  if (
    docType === "AI_CONVERSATION" ||
    rawSt.includes("session") ||
    docId.includes("locomo") ||
    docId.includes("sharegpt")
  ) {
    return "agent_session";
  }
  if (
    docId.includes("wixqa") ||
    rawSt.includes("kb") ||
    docKind === "kb" ||
    docKind === "article" ||
    docKind === "help_article"
  ) {
    return "kb_article";
  }
  if (titleLow.includes("slack")) return "slack";
  if (titleLow.includes("meeting")) return "meeting";
  return "doc";
}

function inferNativeStatus(doc: CanonicalDocLike, sourceType: string): string {
  const meta = doc.native_metadata ?? {};
  for (const k of ["native_status", "status", "state"] as const) {
    const raw = String(meta[k] ?? "").trim().toLowerCase();
    if ((CANONICAL_STATUSES as readonly string[]).includes(raw)) return raw;
    if (raw === "merged" || raw === "completed" || raw === "done") {
      return sourceType === "pr_issue" ? "merged" : "resolved";
    }
    if (raw === "resolved" || raw === "fixed") return "resolved";
    if (raw === "closed" || raw === "rejected" || raw === "declined") return "closed";
    if (raw === "superseded" || raw === "deprecated" || raw === "archived") return "superseded";
    if (raw === "draft" || raw === "wip") return "draft";
    if (raw === "open" || raw === "active" || raw === "in_progress") {
      return sourceType === "pr_issue" ? "open" : "active";
    }
  }

  const rawHead = String(doc.raw_utf8_text ?? "").slice(0, 4000).toLowerCase();
  if (sourceType === "pr_issue") {
    if (/\bmerged\s*=\s*true\b|\bstatus\s*:\s*merged\b|\bpull request merged\b/.test(rawHead)) {
      return "merged";
    }
    if (/\bstate\s*=\s*closed\b|\bstatus\s*:\s*closed\b/.test(rawHead)) {
      return "closed";
    }
    if (/\bstate\s*=\s*open\b|\bstatus\s*:\s*open\b/.test(rawHead)) {
      return "open";
    }
  }
  return "unknown";
}

export function extractCanonicalMetadata(
  doc: CanonicalDocLike,
  options: {
    partitionKey?: string;
    scopeGroup?: string;
    aliasMap?: Readonly<Record<string, string>>;
  } = {},
): CanonicalMetadataRecord {
  const meta = doc.native_metadata ?? {};
  const docId = String(doc.doc_id ?? "");
  const title = String(doc.title ?? "");
  const rawText = String(doc.raw_utf8_text ?? "");
  const rawHead = rawText.slice(0, 2400);

  const effPk = String(meta.partition_key ?? options.partitionKey ?? "").trim();
  const sourceType = inferSourceType(doc);

  let container = String(meta.container ?? meta.channel ?? "").trim();
  if (!container) {
    const mCb = CONTAINER_BRACKET_RE.exec(title.trim());
    if (mCb) {
      const bracketRight = mCb[1]!.trim();
      const trailing = mCb[2]!.trim();
      if ((sourceType === "slack" || sourceType === "meeting") && trailing && trailing.length <= 64) {
        container = trailing;
      } else if (sourceType === "pr_issue" && meta.product) {
        container = String(meta.product).trim();
      } else {
        container = bracketRight;
      }
    } else if (meta.sample_id) {
      container = String(meta.sample_id).trim();
    } else if (meta.source_session_id) {
      container = String(meta.source_session_id).trim();
    } else if (meta.product) {
      container = String(meta.product).trim();
    } else if (meta.source) {
      container = String(meta.source).trim();
    }
  }

  let createdDate = "";
  const bodyIsoMatch = BODY_CREATED_ISO_SINGLE_RE.exec(rawHead);
  const bodyIso = bodyIsoMatch ? bodyIsoMatch[1]! : "";
  for (const candidate of [
    meta.created_date,
    meta.session_date,
    meta.timestamp,
    meta.created_at,
    meta.date,
    bodyIso,
    title,
    rawText.slice(0, 500),
    docId,
  ]) {
    if (candidate) {
      const parsedD = parseCreatedDate(String(candidate));
      if (parsedD) {
        createdDate = parsedD;
        break;
      }
    }
  }

  let rawAuthor = String(meta.author ?? "").trim();
  if (!rawAuthor && sourceType !== "agent_session") {
    const mAuth = HEADER_AUTHOR_SINGLE_RE.exec(rawHead);
    if (mAuth) {
      rawAuthor = mAuth[1]!.trim();
    } else if (sourceType === "pr_issue") {
      const mPrBy = PR_BY_EID_SINGLE_RE.exec(rawHead);
      if (mPrBy) rawAuthor = mPrBy[1]!.trim();
    } else if (sourceType === "slack" || sourceType === "email") {
      const mPost = SLACK_POSTER_SINGLE_RE.exec(rawHead);
      if (mPost) rawAuthor = (mPost[1] ?? mPost[2] ?? "").trim();
    }
  }
  const author = canonicalizeActor(rawAuthor, options.aliasMap);

  const rawOwner = String(meta.owner ?? meta.assignee ?? "").trim();
  const owner = canonicalizeActor(rawOwner, options.aliasMap) || author;

  const participants: string[] = [];
  const seenP = new Set<string>();
  const addActor = (rawName: string): void => {
    const canon = canonicalizeActor(rawName, options.aliasMap);
    if (canon && !seenP.has(canon.toLowerCase()) && participants.length < 12) {
      seenP.add(canon.toLowerCase());
      participants.push(canon);
    }
  };

  if (author) addActor(author);
  if (owner) addActor(owner);
  for (const part of collectMetaActors(meta.speakers)) {
    addActor(part);
  }

  if (sourceType !== "agent_session") {
    for (const mRp of rawHead.matchAll(RESOLVED_PARTICIPANTS_LINE_RE)) {
      for (const mEid of mRp[1]!.matchAll(EID_WITH_NAME_RE)) {
        addActor(mEid[2]!);
      }
    }
    const mAtt = MEETING_ATTENDEES_LINE_SINGLE_RE.exec(rawHead);
    if (mAtt) {
      for (const part of mAtt[1]!.split(",")) {
        addActor(part);
      }
    }
  }

  for (const m of rawHead.matchAll(SPEAKERS_HEADER_RE)) {
    for (const part of m[1]!.split(",")) {
      addActor(part);
    }
  }
  for (const m of rawHead.matchAll(TURN_SPEAKER_RE)) {
    const sp = m[1]!.trim();
    if (!new Set(["USER", "ASSISTANT", "SYSTEM", "TOOL"]).has(sp.toUpperCase())) {
      addActor(sp);
    }
  }

  if (sourceType !== "agent_session") {
    for (const m of rawHead.matchAll(DIALOGUE_NAME_RE)) {
      addActor(m[1]!);
    }
    for (const m of rawHead.matchAll(AT_HANDLE_RE)) {
      addActor(m[1]!);
    }
  }

  const projectScope = String(
    meta.project_scope ??
      meta.product ??
      meta.sample_id ??
      meta.scope_group ??
      options.scopeGroup ??
      "",
  ).trim();

  const nativeStatus = inferNativeStatus(doc, sourceType);
  const refIds = extractRefIds(rawHead, title, docId);

  return {
    partition_key: effPk,
    source_type: sourceType,
    container,
    created_date: createdDate,
    author,
    owner,
    participants,
    project_scope: projectScope,
    native_status: nativeStatus,
    ref_ids: refIds,
  };
}

export function attachCanonicalMetadata(
  doc: CanonicalDocLike,
  canonical: CanonicalMetadataRecord,
): void {
  if (!doc.native_metadata) {
    doc.native_metadata = {};
  }
  const meta = doc.native_metadata;
  meta.canonical_metadata_json = JSON.stringify(canonical);
  if (canonical.created_date && !meta.created_date) {
    meta.created_date = canonical.created_date;
  }
  if (canonical.source_type && !meta.canonical_source_type) {
    meta.canonical_source_type = canonical.source_type;
  }
  if (canonical.participants.length > 0 && !meta.participants_json) {
    meta.participants_json = JSON.stringify(canonical.participants);
  }
  if (canonical.ref_ids.length > 0 && !meta.ref_ids_json) {
    meta.ref_ids_json = JSON.stringify(canonical.ref_ids);
  }
}

export function formatCanonicalBadge(
  canonical: Partial<CanonicalMetadataRecord>,
  maxLen = 120,
  docId = "",
): string {
  const parts: string[] = [];
  const st = String(canonical.source_type ?? "").trim();
  if (st && st !== "agent_session") parts.push(`type=${st}`);
  const ns = String(canonical.native_status ?? "").trim();
  if (ns && ns !== "unknown") parts.push(`status=${ns}`);
  const dt = String(canonical.created_date ?? "").trim();
  if (dt) parts.push(`date={dt}`.replace("{dt}", dt));
  const participants = (canonical.participants ?? []).map((p) => String(p).trim()).filter(Boolean);
  if (participants.length > 0) {
    parts.push(`actors=${participants.slice(0, 3).join(",")}`);
  } else if (canonical.author && String(canonical.author).trim()) {
    parts.push(`author=${String(canonical.author).trim()}`);
  }
  const cont = String(canonical.container ?? "").trim();
  if (cont && !(st === "agent_session" && docId && docId.includes(cont))) {
    parts.push(`container=${cont}`);
  }
  const refs = (canonical.ref_ids ?? []).map((r) => String(r).trim()).filter(Boolean);
  if (refs.length > 0) {
    parts.push(`refs=${refs.slice(0, 2).join(",")}`);
  }
  const badge = parts.join(" | ");
  if (badge.length <= maxLen) return badge;
  return `${badge.slice(0, Math.max(0, maxLen - 3)).replace(/[\s|]+$/g, "")}...`;
}
