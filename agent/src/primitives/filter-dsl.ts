/**
 * `dowse`-inspired Query Filter DSL Parser & Metadata Pushdown (`primitives/filter-dsl.ts`).
 *
 * Extracts structured filters from inline query tokens:
 *   `col:<name>`, `collection:<name>`, `dir:<path>`, `ext:<ext>`, `lang:<lang>`,
 *   `doc:<docId>`, `tag:<tag>`, `after:<YYYY-MM-DD>`, `before:<YYYY-MM-DD>`, `date:<YYYY-MM-DD>`
 * supporting quoted values like `dir:"src/auth"`.
 */

import type { ScopeFilter } from "../contracts/retrieval.ts";

export interface ParsedFilterToken {
  key: string;
  value: string;
  raw: string;
}

export interface ParsedFilterDsl {
  rawQuery: string;
  cleanQuery: string;
  scope?: ScopeFilter;
  rawTokens: ParsedFilterToken[];
}

const TOKEN_RE =
  /(^|\s)(col|collection|dir|ext|lang|doc|tag|after|before|date):(?:"([^"]+)"|'([^']+)'|([^\s]+))/gi;

function pushUnique(arr: string[] | undefined, value: string): string[] {
  const out = arr ? [...arr] : [];
  if (value && !out.includes(value)) {
    out.push(value);
  }
  return out;
}

/**
 * Parse inline filter directives out of a user query, returning clean search terms + `ScopeFilter`.
 */
export function parseFilterDsl(rawQuery: string): ParsedFilterDsl {
  const tokens: ParsedFilterToken[] = [];
  const scope: ScopeFilter & {
    collections?: string[];
    docIds?: string[];
    dirs?: string[];
    extensions?: string[];
    languages?: string[];
    tags?: string[];
  } = {};
  let hasScope = false;

  const stripped = rawQuery.replace(
    TOKEN_RE,
    (full, lead: string, rawKey: string, dq?: string, sq?: string, bare?: string) => {
      const key = rawKey.toLowerCase();
      const val = (dq ?? sq ?? bare ?? "").trim();
      if (!val) return full;
      tokens.push({ key, value: val, raw: full.trim() });
      hasScope = true;

      if (key === "col" || key === "collection") {
        scope.collections = pushUnique(scope.collections, val);
      } else if (key === "dir") {
        const normDir = val.replaceAll("\\", "/").replace(/^\/+|\/+$/g, "");
        scope.dirs = pushUnique(scope.dirs, normDir);
      } else if (key === "ext") {
        scope.extensions = pushUnique(scope.extensions, val.replace(/^\./, "").toLowerCase());
      } else if (key === "lang") {
        scope.languages = pushUnique(scope.languages, val.toLowerCase());
      } else if (key === "doc") {
        scope.docIds = pushUnique(scope.docIds, val);
      } else if (key === "tag") {
        scope.tags = pushUnique(scope.tags, val.toLowerCase());
      } else if (key === "after") {
        scope.updatedAfter = val;
      } else if (key === "before") {
        scope.updatedBefore = val;
      } else if (key === "date") {
        scope.updatedAfter = val;
        scope.updatedBefore = val;
      }
      return lead;
    },
  );

  const cleanQuery = stripped.replace(/\s+/g, " ").trim();
  return {
    rawQuery,
    cleanQuery,
    ...(hasScope ? { scope } : {}),
    rawTokens: tokens,
  };
}

function mergeArray(a?: readonly string[], b?: readonly string[]): string[] | undefined {
  if (!a?.length && !b?.length) return undefined;
  return [...new Set([...(a ?? []), ...(b ?? [])])];
}

export function mergeScopeFilters(a?: ScopeFilter, b?: ScopeFilter): ScopeFilter | undefined {
  if (!a && !b) return undefined;
  const merged: ScopeFilter = {
    ...(mergeArray(a?.collections, b?.collections)
      ? { collections: mergeArray(a?.collections, b?.collections) }
      : {}),
    ...(mergeArray(a?.docIds, b?.docIds) ? { docIds: mergeArray(a?.docIds, b?.docIds) } : {}),
    ...(mergeArray(a?.dirs, b?.dirs) ? { dirs: mergeArray(a?.dirs, b?.dirs) } : {}),
    ...(mergeArray(a?.extensions, b?.extensions)
      ? { extensions: mergeArray(a?.extensions, b?.extensions) }
      : {}),
    ...(mergeArray(a?.languages, b?.languages)
      ? { languages: mergeArray(a?.languages, b?.languages) }
      : {}),
    ...(mergeArray(a?.tags, b?.tags) ? { tags: mergeArray(a?.tags, b?.tags) } : {}),
    ...(b?.updatedAfter ?? a?.updatedAfter
      ? { updatedAfter: b?.updatedAfter ?? a?.updatedAfter }
      : {}),
    ...(b?.updatedBefore ?? a?.updatedBefore
      ? { updatedBefore: b?.updatedBefore ?? a?.updatedBefore }
      : {}),
  };
  return Object.keys(merged).length > 0 ? merged : undefined;
}

function normalizeDatePrefix(isoOrDate: unknown): string {
  const s = String(isoOrDate ?? "").trim();
  if (!s) return "";
  const m = /^(\d{4}-\d{2}-\d{2})/.exec(s);
  return m?.[1] ?? s;
}

/**
 * Evaluate whether a document's `native_metadata` satisfies every constraint in `scope`.
 */
export function matchesDocumentScope(
  meta: Record<string, unknown> | undefined,
  docId: string,
  scope: ScopeFilter,
): boolean {
  if (scope.docIds && scope.docIds.length > 0) {
    const matched = scope.docIds.some((d) => docId === d || docId.endsWith(`::${d}`));
    if (!matched) return false;
  }
  if (scope.collections && scope.collections.length > 0) {
    const col = String(meta?.collection ?? "");
    if (!scope.collections.some((c) => c === col)) return false;
  }
  if (scope.dirs && scope.dirs.length > 0) {
    const relPath = String(meta?.rel_path ?? "").replaceAll("\\", "/").toLowerCase();
    const docDir = String(meta?.dir ?? "").replaceAll("\\", "/").toLowerCase();
    const matched = scope.dirs.some((d) => {
      const clean = d.replaceAll("\\", "/").replace(/^\/+|\/+$/g, "").toLowerCase();
      return (
        docDir === clean ||
        docDir.startsWith(`${clean}/`) ||
        relPath.startsWith(`${clean}/`) ||
        relPath.includes(`/${clean}/`)
      );
    });
    if (!matched) return false;
  }
  if (scope.extensions && scope.extensions.length > 0) {
    const ext = String(meta?.ext ?? "").replace(/^\./, "").toLowerCase();
    if (!scope.extensions.some((e) => e.replace(/^\./, "").toLowerCase() === ext)) {
      return false;
    }
  }
  if (scope.languages && scope.languages.length > 0) {
    const lang = String(meta?.lang ?? "").toLowerCase();
    if (!scope.languages.some((l) => l.toLowerCase() === lang)) {
      return false;
    }
  }
  if (scope.tags && scope.tags.length > 0) {
    const rawTags = meta?.tags;
    const tagList = Array.isArray(rawTags)
      ? rawTags.map((t) => String(t).toLowerCase())
      : typeof rawTags === "string"
        ? rawTags.split(",").map((t) => t.trim().toLowerCase())
        : [];
    if (!scope.tags.some((t) => tagList.includes(t.toLowerCase()))) {
      return false;
    }
  }
  if (scope.updatedAfter || scope.updatedBefore) {
    const docDay = normalizeDatePrefix(meta?.mtime_iso ?? meta?.date ?? "");
    if (!docDay) return false;
    if (scope.updatedAfter && docDay < normalizeDatePrefix(scope.updatedAfter)) {
      return false;
    }
    if (scope.updatedBefore && docDay > normalizeDatePrefix(scope.updatedBefore)) {
      return false;
    }
  }
  return true;
}

/**
 * Resolve all matching `doc_id`s from collection metadata when any scope filter is constrained.
 * Returns `undefined` when `scope` is empty or unconstrained.
 */
export function resolveScopedDocIds(
  docsMetadata: ReadonlyMap<string, Record<string, unknown> | undefined> | undefined,
  scope?: ScopeFilter,
): string[] | undefined {
  if (!scope || !docsMetadata) return undefined;
  const hasFilter = Boolean(
    scope.collections?.length ||
      scope.docIds?.length ||
      scope.dirs?.length ||
      scope.extensions?.length ||
      scope.languages?.length ||
      scope.tags?.length ||
      scope.updatedAfter ||
      scope.updatedBefore,
  );
  if (!hasFilter) return undefined;

  const matched: string[] = [];
  for (const [docId, meta] of docsMetadata.entries()) {
    if (matchesDocumentScope(meta, docId, scope)) {
      matched.push(docId);
    }
  }
  return matched;
}
