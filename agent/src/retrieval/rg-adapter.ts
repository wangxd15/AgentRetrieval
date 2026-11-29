/**
 * Async `rg` Adapter + Layer 2 LocalWindow Co-Occurrence Engine (`rg-adapter.ts`).
 *
 * Ports `search_daemon.py`'s Layer 2 retrieval (`_narrow_docs_via_term_stats`,
 * `_title_candidate_doc_ids`, `_find_docs_with_term`, `_run_rg_json_matches`,
 * `_run_layer2_local_window`) using non-blocking async `child_process.spawn`.
 */

import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import type { ZvecHit } from "./arspinv-index.ts";
import { sag2Tokens } from "./sag2-analyzer.ts";
import {
  dfBodyMap,
  escapeRegExp,
  parseLinkedDocIds,
  type ChunkMeta,
  type DocMeta,
  type SnapshotHandle,
} from "./snapshot-handle.ts";

export const RG_EXECUTABLE = "rg";
export const RG_BASE_FLAGS = [
  "--no-config",
  "--no-ignore",
  "--hidden",
  "--text",
  "--encoding",
  "none",
] as const;
const RG_TARGET_BATCH_SIZE = 400;
const RG_MAX_EXPLICIT_TARGETS = 2000;
const RG_TIMEOUT_MS = 12_000;

export const REGEX_META_RE = /(?:\.\*|\.\+|\[[^\]]+\]|\\[dwsb]|\\b|\([^)]*\|[^)]*\))/;
const WINDOW_PIPE_RE = /[^\s|]\s*\|\s*[^\s|]/;

let resolvedRgPath: string | null = null;

export function resolveRgExecutable(): string {
  if (resolvedRgPath !== null) return resolvedRgPath;
  const pathEnv = process.env.PATH ?? "";
  for (const dir of pathEnv.split(path.delimiter)) {
    if (!dir) continue;
    const cand = path.join(dir, RG_EXECUTABLE);
    try {
      fs.accessSync(cand, fs.constants.X_OK);
      resolvedRgPath = cand;
      return cand;
    } catch {
      // continue
    }
  }
  resolvedRgPath = RG_EXECUTABLE;
  return RG_EXECUTABLE;
}

export function compileSafeRegex(pattern: string, defaultFlags = "i"): RegExp | null {
  let pat = pattern;
  let flags = defaultFlags;
  const m = /^\(\?([imsx]+)\)/.exec(pat);
  if (m) {
    for (const f of m[1]!) {
      if ((f === "i" || f === "m" || f === "s") && !flags.includes(f)) {
        flags += f;
      }
    }
    pat = pat.slice(m[0].length);
  }
  try {
    return new RegExp(pat, flags);
  } catch {
    return null;
  }
}

export function extractSafeRegexLiterals(pattern: string): string[] {
  if (!pattern || pattern.includes("|")) return [];
  const stripped = pattern
    .replace(/\[[^\]]*\]/g, " ")
    .replace(/\([^)]*\)[?*+]*/g, " ")
    .replace(/\\./g, " ")
    .replace(/[A-Za-z0-9_]+[?*+]/g, " ");
  return stripped.match(/[A-Za-z0-9]{3,}/g) ?? [];
}

function isWindowRegexTerm(term: string): { isRegex: boolean; pattern: string } {
  const raw = String(term ?? "").trim();
  if (!raw) return { isRegex: false, pattern: "" };
  if (raw.startsWith("re:")) {
    const pat = raw.slice(3).trim();
    return pat ? { isRegex: true, pattern: pat } : { isRegex: false, pattern: "" };
  }
  if (REGEX_META_RE.test(raw) || WINDOW_PIPE_RE.test(raw)) {
    return { isRegex: true, pattern: raw };
  }
  return { isRegex: false, pattern: raw };
}

function matchesPattern(text: string, pattern: string, compiledRe: RegExp | null): boolean {
  if (!pattern) return true;
  if (compiledRe !== null) {
    compiledRe.lastIndex = 0;
    return compiledRe.test(text);
  }
  return text.toLowerCase().includes(pattern.toLowerCase());
}

function windowTermMatches(
  text: string,
  textLower: string,
  term: string,
  compiledCache?: Map<string, RegExp | null>,
): boolean {
  const { isRegex, pattern } = isWindowRegexTerm(term);
  if (!pattern) return false;
  if (isRegex) {
    let cre: RegExp | null | undefined;
    if (compiledCache && compiledCache.has(pattern)) {
      cre = compiledCache.get(pattern);
    } else {
      cre = compileSafeRegex(pattern, "i");
      if (compiledCache) compiledCache.set(pattern, cre);
    }
    if (cre) {
      cre.lastIndex = 0;
      return cre.test(text);
    }
  }
  return textLower.includes(pattern.toLowerCase());
}

function windowPassesLogicScored(
  text: string,
  logic: Record<string, unknown>,
  options: {
    minGroupsOverride?: number | null;
    extraDocContext?: string;
    compiledCache?: Map<string, RegExp | null>;
  } = {},
): { matched: string[]; groupsMatched: number } | null {
  const lower = text.toLowerCase();
  const matched: string[] = [];
  const mustAll = (logic.must_cooccur_all as unknown[]) ?? [];
  for (const rawT of mustAll) {
    const termStr = String(rawT ?? "").trim();
    if (!termStr || !windowTermMatches(text, lower, termStr, options.compiledCache)) {
      return null;
    }
    matched.push(termStr);
  }

  const mustAny = (logic.must_cooccur_any as unknown[]) ?? [];
  if (mustAny.length > 0) {
    const anyHits: string[] = [];
    for (const rawT of mustAny) {
      const s = String(rawT ?? "").trim();
      if (s && windowTermMatches(text, lower, s, options.compiledCache)) {
        anyHits.push(s);
      }
    }
    if (anyHits.length === 0) return null;
    matched.push(...anyHits);
  }

  let groupsMatched = 0;
  const rawGroups: string[][] = [];
  for (const g of (logic.must_cooccur_groups as unknown[]) ?? []) {
    if (!Array.isArray(g)) continue;
    const cleaned = g.map((t) => String(t ?? "").trim()).filter(Boolean);
    if (cleaned.length > 0) rawGroups.push(cleaned);
  }

  if (rawGroups.length > 0) {
    const extra = options.extraDocContext ?? "";
    const groupText = extra ? `${text}\n${extra}` : text;
    const groupLower = extra ? groupText.toLowerCase() : lower;
    for (const group of rawGroups) {
      for (const termStr of group) {
        if (windowTermMatches(groupText, groupLower, termStr, options.compiledCache)) {
          groupsMatched += 1;
          matched.push(termStr);
          break;
        }
      }
    }
    const rawReq =
      options.minGroupsOverride !== undefined && options.minGroupsOverride !== null
        ? options.minGroupsOverride
        : Number(logic.min_groups_matched || rawGroups.length);
    const required = Math.max(1, Math.min(rawGroups.length, Math.trunc(rawReq)));
    if (groupsMatched < required) return null;
  }

  const mustExclude = (logic.must_exclude as unknown[]) ?? [];
  for (const rawT of mustExclude) {
    const termStr = String(rawT ?? "").trim();
    if (termStr && windowTermMatches(text, lower, termStr, options.compiledCache)) {
      return null;
    }
  }

  return { matched, groupsMatched };
}

function splitTopLevelRegexAlts(pattern: string): string[] {
  const branches: string[] = [];
  let buf = "";
  let parenDepth = 0;
  let inBracket = false;
  let escaped = false;
  for (const ch of pattern) {
    if (escaped) {
      buf += ch;
      escaped = false;
      continue;
    }
    if (ch === "\\") {
      buf += ch;
      escaped = true;
      continue;
    }
    if (ch === "[" && !inBracket) {
      inBracket = true;
      buf += ch;
      continue;
    }
    if (ch === "]" && inBracket) {
      inBracket = false;
      buf += ch;
      continue;
    }
    if (!inBracket) {
      if (ch === "(") parenDepth += 1;
      else if (ch === ")" && parenDepth > 0) parenDepth -= 1;
      else if (ch === "|" && parenDepth === 0) {
        if (buf.trim()) branches.push(buf.trim());
        buf = "";
        continue;
      }
    }
    buf += ch;
  }
  if (buf.trim()) branches.push(buf.trim());
  return branches;
}

function extractGroupSubterms(term: string): { indexable: boolean; tuples: string[][] } {
  const { isRegex, pattern } = isWindowRegexTerm(term);
  if (!pattern) return { indexable: true, tuples: [] };
  if (!isRegex) {
    const toks = Array.from(new Set(sag2Tokens(pattern).filter((t) => t.length >= 2)));
    return toks.length > 0 ? { indexable: true, tuples: [toks] } : { indexable: false, tuples: [] };
  }
  const branches = splitTopLevelRegexAlts(pattern);
  const branchTuples: string[][] = [];
  let allIndexable = true;
  for (const branch of branches) {
    const litRuns = extractSafeRegexLiterals(branch);
    const rawToks: string[] = [];
    for (const run of litRuns) {
      rawToks.push(...sag2Tokens(run));
    }
    const toks = Array.from(new Set(rawToks.filter((t) => t.length >= 2)));
    if (toks.length > 0) branchTuples.push(toks);
    else allIndexable = false;
  }
  return { indexable: allIndexable, tuples: branchTuples };
}

function runRgProcessAsync(
  rgExe: string,
  args: string[],
  onLine: (line: string) => void,
): Promise<{ returnCode: number }> {
  return new Promise((resolve) => {
    const child = spawn(rgExe, args, {
      stdio: ["ignore", "pipe", "ignore"],
    });

    let settled = false;
    let buffer = "";
    const timer = setTimeout(() => {
      if (!settled) {
        child.kill("SIGKILL");
      }
    }, RG_TIMEOUT_MS);

    child.stdout.setEncoding("utf-8");
    child.stdout.on("data", (chunk: string) => {
      buffer += chunk;
      let start = 0;
      while (true) {
        const nl = buffer.indexOf("\n", start);
        if (nl < 0) break;
        const line = buffer.slice(start, nl);
        if (line.length > 0) onLine(line);
        start = nl + 1;
      }
      if (start > 0) {
        buffer = buffer.slice(start);
      }
    });

    child.on("close", (code) => {
      clearTimeout(timer);
      if (buffer.length > 0) {
        onLine(buffer);
      }
      if (!settled) {
        settled = true;
        resolve({ returnCode: code ?? -1 });
      }
    });

    child.on("error", () => {
      clearTimeout(timer);
      if (!settled) {
        settled = true;
        resolve({ returnCode: -1 });
      }
    });
  });
}

export function termDfMap(handle: SnapshotHandle, terms: readonly string[]): Record<string, number> {
  const conn = handle.openTermStats();
  if (!conn || terms.length === 0) return {};
  const tokByTerm = new Map<string, string[]>();
  const allToks: string[] = [];
  for (const t of terms) {
    const toks = sag2Tokens(t);
    tokByTerm.set(t, toks);
    allToks.push(...toks);
  }
  if (allToks.length === 0) return {};
  const dfMap = dfBodyMap(conn, allToks);
  const out: Record<string, number> = {};
  for (const [t, toks] of tokByTerm.entries()) {
    if (toks.length > 0) {
      let minDf = Infinity;
      for (const tok of toks) {
        const d = dfMap[tok] ?? 0;
        if (d < minDf) minDf = d;
      }
      out[t] = Number.isFinite(minDf) ? minDf : 0;
    }
  }
  return out;
}

export function titleCandidateDocIds(
  handle: SnapshotHandle,
  patternOrTokens: string | readonly string[],
  options: { isRegex: boolean; allowedDocIds: Set<string> | null },
): Set<string> | null {
  if (options.allowedDocIds !== null && options.allowedDocIds.size <= 5_000) return null;
  if (handle.docs.size <= 5_000) return null;
  const conn = handle.openTermStats();
  if (!conn) return null;

  let toks: string[];
  if (typeof patternOrTokens === "string") {
    const rawPattern = patternOrTokens.trim();
    if (!rawPattern) return null;
    if (options.isRegex) {
      if (rawPattern.includes("|")) return null;
      const rawToks: string[] = [];
      for (const run of extractSafeRegexLiterals(rawPattern)) {
        rawToks.push(...sag2Tokens(run));
      }
      toks = Array.from(new Set(rawToks)).filter((t) => t.length >= 3);
    } else {
      toks = Array.from(new Set(sag2Tokens(rawPattern))).filter((t) => t.length >= 2);
    }
  } else {
    toks = Array.from(new Set(patternOrTokens.map(String))).filter((t) => t.length >= 2);
  }

  if (toks.length === 0) return null;

  const dfMap = dfBodyMap(conn, toks);
  const orderedToks = [...toks].sort((a, b) => {
    const da = dfMap[a] ?? 0;
    const db = dfMap[b] ?? 0;
    if (da !== db) return da - db;
    if (a.length !== b.length) return b.length - a.length;
    return a < b ? -1 : a > b ? 1 : 0;
  });

  let narrowed: Set<string> | null = options.allowedDocIds ? new Set(options.allowedDocIds) : null;
  const nChunks = handle.chunks.length;
  const stmt = conn.prepare("SELECT DISTINCT chunk_ord FROM tf WHERE term = ? AND tf_title > 0");
  stmt.setReturnArrays(true);

  for (const tok of orderedToks.slice(0, 2)) {
    const tokDocs = new Set<string>();
    for (const row of stmt.all(tok) as Array<[number]>) {
      const cord = Number(row[0]);
      if (cord >= 0 && cord < nChunks) {
        tokDocs.add(handle.chunks[cord]!.doc_id);
      }
    }
    if (narrowed === null) {
      narrowed = tokDocs;
    } else {
      const next = new Set<string>();
      for (const d of narrowed) {
        if (tokDocs.has(d)) next.add(d);
      }
      narrowed = next;
    }
    if (narrowed.size === 0) return new Set();
  }
  return narrowed;
}

export function narrowDocsViaTermStats(
  handle: SnapshotHandle,
  pattern: string,
  options: {
    isRegex: boolean;
    candidateDocIds: Set<string> | null;
    titleMatchedDocs?: Set<string> | null;
  },
): Set<string> | null {
  const conn = handle.openTermStats();
  if (!conn || !pattern) return options.candidateDocIds;

  let toks: string[];
  if (options.isRegex) {
    const rawToks: string[] = [];
    for (const run of extractSafeRegexLiterals(pattern)) {
      rawToks.push(...sag2Tokens(run));
    }
    toks = Array.from(new Set(rawToks)).filter((t) => t.length >= 3);
  } else {
    toks = Array.from(new Set(sag2Tokens(pattern))).filter((t) => t.length >= 2);
  }
  if (toks.length === 0) return options.candidateDocIds;

  const dfMap = dfBodyMap(conn, toks);
  const orderedToks = [...toks].sort((a, b) => {
    const da = dfMap[a] ?? 0;
    const db = dfMap[b] ?? 0;
    if (da !== db) return da - db;
    if (a.length !== b.length) return b.length - a.length;
    return a < b ? -1 : a > b ? 1 : 0;
  });

  const titleHits = new Set<string>();
  if (options.titleMatchedDocs) {
    for (const d of options.titleMatchedDocs) {
      if (options.candidateDocIds === null || options.candidateDocIds.has(d)) {
        titleHits.add(d);
      }
    }
  }

  if ((dfMap[orderedToks[0]!] ?? 0) === 0) {
    if (!options.isRegex && orderedToks.length === 1 && handle.docs.size <= 500) {
      return options.candidateDocIds;
    }
    return titleHits;
  }

  let narrowed: Set<string> | null = options.candidateDocIds
    ? new Set(options.candidateDocIds)
    : null;
  const nChunks = handle.chunks.length;
  const stmt = conn.prepare(
    "SELECT DISTINCT chunk_ord FROM tf WHERE term = ? AND (tf_title > 0 OR tf_body > 0)",
  );
  stmt.setReturnArrays(true);

  for (const tok of orderedToks) {
    const tokDocs = new Set<string>(titleHits);
    for (const row of stmt.all(tok) as Array<[number]>) {
      const cord = Number(row[0]);
      if (cord >= 0 && cord < nChunks) {
        tokDocs.add(handle.chunks[cord]!.doc_id);
      }
    }
    if (narrowed === null) {
      narrowed = tokDocs;
    } else {
      const next = new Set<string>();
      for (const d of narrowed) {
        if (tokDocs.has(d)) next.add(d);
      }
      narrowed = next;
    }
    if (narrowed.size === 0) break;
  }

  if (
    narrowed !== null &&
    narrowed.size === 0 &&
    !options.isRegex &&
    orderedToks.length === 1 &&
    handle.docs.size <= 500
  ) {
    return options.candidateDocIds;
  }
  return narrowed;
}

async function findDocsWithTerm(
  handle: SnapshotHandle,
  term: string,
  options: { isRegex: boolean; candidateDocIds: Set<string> | null },
): Promise<Set<string>> {
  const matchedDocs = new Set<string>();
  let effRegex = options.isRegex;
  let compiledRe: RegExp | null = null;
  if (effRegex) {
    compiledRe = compileSafeRegex(term, "i");
    if (!compiledRe) effRegex = false;
  }
  const termLower = term.toLowerCase();

  const docsToScan: DocMeta[] = [];
  if (options.candidateDocIds !== null) {
    for (const d of options.candidateDocIds) {
      const dm = handle.docs.get(d);
      if (dm) docsToScan.push(dm);
    }
  } else {
    for (const dm of handle.docs.values()) {
      docsToScan.push(dm);
    }
  }

  const titleCands = titleCandidateDocIds(handle, term, {
    isRegex: effRegex,
    allowedDocIds: options.candidateDocIds,
  });
  const titleMatched = new Set<string>();
  const titleScanDocs =
    titleCands !== null
      ? Array.from(titleCands)
          .map((d) => handle.docs.get(d))
          .filter((d): d is DocMeta => d !== undefined)
      : docsToScan;

  for (const doc of titleScanDocs) {
    const hitTitle =
      effRegex && compiledRe
        ? matchesPattern(doc.title, term, compiledRe)
        : doc.title.toLowerCase().includes(termLower);
    if (hitTitle) {
      matchedDocs.add(doc.doc_id);
      titleMatched.add(doc.doc_id);
    }
  }

  let remaining = new Set<string>();
  for (const doc of docsToScan) {
    if (!titleMatched.has(doc.doc_id)) {
      remaining.add(doc.doc_id);
    }
  }
  if (remaining.size === 0) return matchedDocs;

  if (!effRegex) {
    const narrowedRem = narrowDocsViaTermStats(handle, term, {
      isRegex: false,
      candidateDocIds: remaining,
      titleMatchedDocs: titleMatched,
    });
    if (narrowedRem !== null) {
      const nextRem = new Set<string>();
      for (const did of remaining) {
        if (narrowedRem.has(did)) nextRem.add(did);
      }
      remaining = nextRem;
      if (remaining.size === 0) return matchedDocs;
    }
  }

  if (handle.rgDocsDir === null) {
    for (const did of remaining) {
      const doc = handle.docs.get(did);
      if (!doc) continue;
      const rawTxt = handle.readBytes(doc.raw_bin_offset, doc.raw_byte_length).toString("utf-8");
      const hitBody =
        effRegex && compiledRe
          ? matchesPattern(rawTxt, term, compiledRe)
          : rawTxt.toLowerCase().includes(termLower);
      if (hitBody) matchedDocs.add(did);
    }
    return matchedDocs;
  }

  const rgExe = resolveRgExecutable();
  const baseCmd = [...RG_BASE_FLAGS, "-l", "-i", ...(effRegex ? [] : ["--fixed-strings"]), "--", term];

  let targetBatches: string[][];
  if (remaining.size <= RG_MAX_EXPLICIT_TARGETS) {
    const targets: string[] = [];
    for (const did of remaining) {
      const ordVal = handle.rgDocIdToOrd.get(did);
      if (ordVal === undefined) continue;
      const shard = String(Math.floor(ordVal / 1000)).padStart(4, "0");
      const cand = path.join(handle.rgDocsDir, shard, `${ordVal}.txt`);
      if (fs.existsSync(cand)) targets.push(cand);
    }
    targetBatches = [];
    for (let i = 0; i < targets.length; i += RG_TARGET_BATCH_SIZE) {
      targetBatches.push(targets.slice(i, i + RG_TARGET_BATCH_SIZE));
    }
  } else {
    targetBatches = [[handle.rgDocsDir]];
  }

  if (targetBatches.length === 0) return matchedDocs;

  for (const batch of targetBatches) {
    const handleOutLine = (line: string) => {
      const trimmed = line.trim();
      if (!trimmed) return;
      const stem = path.basename(trimmed, ".txt");
      const docOrd = Number.parseInt(stem, 10);
      if (!Number.isInteger(docOrd) || docOrd < 0 || docOrd >= handle.rgDocIds.length) return;
      const did = handle.rgDocIds[docOrd]!;
      if (remaining.has(did)) matchedDocs.add(did);
    };

    const res = await runRgProcessAsync(rgExe, [...baseCmd, ...batch], handleOutLine);
    if (res.returnCode === 2 && effRegex) {
      await runRgProcessAsync(
        rgExe,
        [...RG_BASE_FLAGS, "-l", "-i", "--fixed-strings", "--", term, ...batch],
        handleOutLine,
      );
    }
  }
  return matchedDocs;
}

export async function runRgJsonMatches(
  handle: SnapshotHandle,
  pattern: string,
  options: { isRegex: boolean; candidateDocIds: Set<string> | null },
): Promise<Map<number, Array<[number, string]>>> {
  const hitsByChunk = new Map<number, Array<[number, string]>>();
  let effRegex = options.isRegex;
  let compiledRe: RegExp | null = null;
  if (effRegex) {
    compiledRe = compileSafeRegex(pattern, "i");
    if (!compiledRe) effRegex = false;
  }
  const patLower = pattern.toLowerCase();

  if (handle.rgDocsDir === null) {
    const docsIter: DocMeta[] = [];
    if (options.candidateDocIds !== null) {
      for (const d of options.candidateDocIds) {
        const dm = handle.docs.get(d);
        if (dm) docsIter.push(dm);
      }
    } else {
      for (const dm of handle.docs.values()) docsIter.push(dm);
    }
    for (const doc of docsIter) {
      for (const cord of doc.chunk_ords) {
        const meta = handle.chunks[cord]!;
        const cTxt = handle.readChunkText(meta);
        let matchedTxt: string | null = null;
        if (effRegex && compiledRe) {
          compiledRe.lastIndex = 0;
          const m = compiledRe.exec(cTxt);
          if (m) matchedTxt = m[0];
        } else if (cTxt.toLowerCase().includes(patLower)) {
          matchedTxt = pattern;
        }
        if (matchedTxt !== null) {
          const list = hitsByChunk.get(cord);
          if (list) list.push([meta.start_byte, matchedTxt]);
          else hitsByChunk.set(cord, [[meta.start_byte, matchedTxt]]);
        }
      }
    }
    return hitsByChunk;
  }

  const rgExe = resolveRgExecutable();
  const baseCmd = [
    ...RG_BASE_FLAGS,
    "--json",
    "-i",
    ...(effRegex ? [] : ["--fixed-strings"]),
    "--",
    pattern,
  ];

  let targetBatches: string[][];
  if (options.candidateDocIds !== null && options.candidateDocIds.size <= RG_MAX_EXPLICIT_TARGETS) {
    const targets: string[] = [];
    for (const did of options.candidateDocIds) {
      const ordVal = handle.rgDocIdToOrd.get(did);
      if (ordVal === undefined) continue;
      const shard = String(Math.floor(ordVal / 1000)).padStart(4, "0");
      const cand = path.join(handle.rgDocsDir, shard, `${ordVal}.txt`);
      if (fs.existsSync(cand)) targets.push(cand);
    }
    targetBatches = [];
    for (let i = 0; i < targets.length; i += RG_TARGET_BATCH_SIZE) {
      targetBatches.push(targets.slice(i, i + RG_TARGET_BATCH_SIZE));
    }
  } else {
    targetBatches = [[handle.rgDocsDir]];
  }

  if (targetBatches.length === 0) return hitsByChunk;

  const parseJsonLine = (line: string) => {
    const trimmed = line.trim();
    if (!trimmed) return;
    if (trimmed.startsWith('{"type":"begin"') || trimmed.startsWith('{"type":"end"')) return;
    let event: Record<string, unknown>;
    try {
      event = JSON.parse(trimmed) as Record<string, unknown>;
    } catch {
      return;
    }
    if (event.type !== "match") return;
    const data = event.data as Record<string, unknown> | undefined;
    if (!data) return;
    const pathText = String(((data.path as Record<string, unknown> | undefined)?.text) ?? "");
    const docOrd = Number.parseInt(path.basename(pathText, ".txt"), 10);
    if (!Number.isInteger(docOrd) || docOrd < 0 || docOrd >= handle.rgDocIds.length) return;
    const docId = handle.rgDocIds[docOrd]!;
    if (options.candidateDocIds !== null && !options.candidateDocIds.has(docId)) return;
    const absBase = Number(data.absolute_offset ?? 0);
    const submatches = Array.isArray(data.submatches) ? (data.submatches as Array<Record<string, unknown>>) : [];
    if (submatches.length === 0) {
      const cord = handle.findChunkForOffset(docId, absBase);
      if (cord !== null) {
        const list = hitsByChunk.get(cord);
        if (list) list.push([absBase, pattern]);
        else hitsByChunk.set(cord, [[absBase, pattern]]);
      }
      return;
    }
    for (const sub of submatches) {
      const absOff = absBase + Number(sub.start ?? 0);
      const cord = handle.findChunkForOffset(docId, absOff);
      if (cord === null) continue;
      const matchObj = sub.match as Record<string, unknown> | undefined;
      const matchedTxt = String(matchObj?.text ?? pattern);
      const list = hitsByChunk.get(cord);
      if (list) list.push([absOff, matchedTxt]);
      else hitsByChunk.set(cord, [[absOff, matchedTxt]]);
    }
  };

  for (const batch of targetBatches) {
    const res = await runRgProcessAsync(rgExe, [...baseCmd, ...batch], parseJsonLine);
    if (res.returnCode === 2 && effRegex) {
      await runRgProcessAsync(
        rgExe,
        [...RG_BASE_FLAGS, "--json", "-i", "--fixed-strings", "--", pattern, ...batch],
        parseJsonLine,
      );
    }
  }
  return hitsByChunk;
}

function queryGroupDocsSqlite(
  handle: SnapshotHandle,
  conn: NonNullable<ReturnType<SnapshotHandle["openTermStats"]>>,
  tokenTuples: readonly (readonly string[])[],
  dfMap: Record<string, number>,
  options: { restrictDocIds: Set<string> | null; includeWikiAliases: boolean },
): Set<string> {
  const outDocs = new Set<string>();
  const nChunks = handle.chunks.length;
  const stmt = conn.prepare(
    "SELECT DISTINCT chunk_ord FROM tf WHERE term = ? AND (tf_title > 0 OR tf_body > 0)",
  );
  stmt.setReturnArrays(true);

  for (const toks of tokenTuples) {
    if (toks.length === 0 || toks.some((t) => (dfMap[t] ?? 0) === 0)) continue;
    const ordered = [...toks].sort((a, b) => {
      const da = dfMap[a] ?? 0;
      const db = dfMap[b] ?? 0;
      if (da !== db) return da - db;
      if (a.length !== b.length) return b.length - a.length;
      return a < b ? -1 : a > b ? 1 : 0;
    });
    if (
      options.restrictDocIds !== null &&
      options.restrictDocIds.size <= 1_500 &&
      (dfMap[ordered[0]!] ?? 0) > 40_000
    ) {
      for (const d of options.restrictDocIds) outDocs.add(d);
      continue;
    }

    let candForPhrase: Set<string> | null = null;
    for (const tok of ordered.slice(0, 2)) {
      const tokDocs = new Set<string>();
      for (const row of stmt.all(tok) as Array<[number]>) {
        const cord = Number(row[0]);
        if (cord >= 0 && cord < nChunks) {
          const did = handle.chunks[cord]!.doc_id;
          if (options.restrictDocIds !== null && !options.restrictDocIds.has(did)) {
            if (options.includeWikiAliases) {
              const dmeta = handle.docs.get(did);
              if (
                dmeta &&
                (dmeta.native_metadata.wiki_card_type || dmeta.native_metadata.doc_kind === "wiki_card")
              ) {
                tokDocs.add(did);
              }
            }
            continue;
          }
          tokDocs.add(did);
        }
      }
      if (options.includeWikiAliases && tokDocs.size > 0) {
        const expandedWikiLinks: string[] = [];
        for (const did of tokDocs) {
          const dmeta = handle.docs.get(did);
          if (!dmeta) continue;
          const nm = dmeta.native_metadata;
          if (nm.wiki_card_type || nm.doc_kind === "wiki_card") {
            for (const lid of parseLinkedDocIds(nm)) {
              if (options.restrictDocIds === null || options.restrictDocIds.has(lid)) {
                expandedWikiLinks.push(lid);
              }
            }
          }
        }
        for (const lid of expandedWikiLinks) tokDocs.add(lid);
      }
      if (options.restrictDocIds !== null) {
        for (const d of tokDocs) {
          if (!options.restrictDocIds.has(d)) tokDocs.delete(d);
        }
      }
      if (candForPhrase === null) {
        candForPhrase = tokDocs;
      } else {
        const inter = new Set<string>();
        for (const d of candForPhrase) {
          if (tokDocs.has(d)) inter.add(d);
        }
        candForPhrase = inter;
      }
      if (candForPhrase.size === 0) break;
    }
    if (candForPhrase) {
      for (const d of candForPhrase) outDocs.add(d);
    }
  }
  return outDocs;
}

export type Layer2HitTuple = [number, number, string[]];

export async function runLayer2LocalWindow(
  handle: SnapshotHandle,
  patternRaw: string,
  options: {
    strictnessTier: string;
    allowedDocIds: Set<string> | null;
    windowLogic: Record<string, unknown> | null;
    limit?: number;
    explainOut?: string[];
    rankQuery?: string;
    queryBm25BroadCap?: (queryText: string, topk: number) => Promise<ZvecHit[]>;
  },
): Promise<{ hits: Layer2HitTuple[]; passingChunkOrds: Set<number> | null }> {
  const limit = options.limit ?? 120;
  const pattern = String(patternRaw || "").trim();
  let isRegex = Boolean(
    pattern && (options.strictnessTier === "LOOSE_REGEX" || REGEX_META_RE.test(pattern)),
  );
  let compiledRe: RegExp | null = null;
  if (pattern && isRegex) {
    compiledRe = compileSafeRegex(pattern, "i");
    if (!compiledRe) isRegex = false;
  }

  // Case A: pattern grep only (no LocalWindow rules)
  if (!options.windowLogic) {
    if (!pattern) return { hits: [], passingChunkOrds: null };
    const titleCands = titleCandidateDocIds(handle, pattern, {
      isRegex,
      allowedDocIds: options.allowedDocIds,
    });
    let titleDocsIter: Iterable<DocMeta>;
    if (titleCands !== null) {
      titleDocsIter = Array.from(titleCands)
        .map((d) => handle.docs.get(d))
        .filter((d): d is DocMeta => d !== undefined);
    } else if (options.allowedDocIds !== null) {
      titleDocsIter = Array.from(options.allowedDocIds)
        .map((d) => handle.docs.get(d))
        .filter((d): d is DocMeta => d !== undefined);
    } else {
      titleDocsIter = handle.docs.values();
    }

    const titleMatchedDocs = new Set<string>();
    for (const doc of titleDocsIter) {
      if (doc.chunk_ords.length > 0 && matchesPattern(doc.title, pattern, compiledRe)) {
        titleMatchedDocs.add(doc.doc_id);
      }
    }

    const narrowedDocs = narrowDocsViaTermStats(handle, pattern, {
      isRegex,
      candidateDocIds: options.allowedDocIds,
      titleMatchedDocs,
    });

    let rgMatches: Map<number, Array<[number, string]>>;
    if (narrowedDocs !== null && narrowedDocs.size === 0) {
      rgMatches = new Map();
    } else {
      const effCands = narrowedDocs !== null ? narrowedDocs : options.allowedDocIds;
      rgMatches = await runRgJsonMatches(handle, pattern, {
        isRegex,
        candidateDocIds: effCands,
      });
    }

    const hitsMap = new Map<string, Layer2HitTuple>();
    for (const docId of titleMatchedDocs) {
      const doc = handle.docs.get(docId)!;
      const cord = doc.chunk_ords[0]!;
      const meta = handle.chunks[cord]!;
      hitsMap.set(`${docId}\0${meta.chunk_id}\0title:${cord}`, [cord, 1.5, [pattern]]);
    }
    for (const [cord, matchEntries] of rgMatches.entries()) {
      const meta = handle.chunks[cord]!;
      const anchors = Array.from(new Set(matchEntries.map(([, txt]) => txt)));
      const titleBonus = titleMatchedDocs.has(meta.doc_id) ? 0.5 : 0.0;
      const key = `${meta.doc_id}\0${meta.chunk_id}\0rg:${meta.start_byte}-${meta.end_byte}`;
      hitsMap.set(key, [
        cord,
        1.0 + titleBonus + 0.1 * anchors.length + 0.05 * matchEntries.length,
        anchors,
      ]);
    }
    const ordered = Array.from(hitsMap.values())
      .sort((a, b) => {
        if (b[1] !== a[1]) return b[1] - a[1];
        if (b[2].length !== a[2].length) return b[2].length - a[2].length;
        return a[0] - b[0];
      })
      .slice(0, limit);
    return { hits: ordered, passingChunkOrds: null };
  }

  // Case B: LocalWindow co-occurrence / exclusion across full corpus
  const lwStarted = performance.now();
  const windowLogic = options.windowLogic;
  const mustAll = ((windowLogic.must_cooccur_all as unknown[]) ?? [])
    .map((t) => String(t ?? "").trim())
    .filter(Boolean);
  const mustAny = ((windowLogic.must_cooccur_any as unknown[]) ?? [])
    .map((t) => String(t ?? "").trim())
    .filter(Boolean);
  const mustGroups: string[][] = [];
  for (const g of (windowLogic.must_cooccur_groups as unknown[]) ?? []) {
    if (!Array.isArray(g)) continue;
    const cleaned = g.map((t) => String(t ?? "").trim()).filter(Boolean);
    if (cleaned.length > 0) mustGroups.push(cleaned);
  }
  const includeWikiAliases = Boolean(windowLogic.include_linked_wiki_aliases ?? true);
  const explicitMinGroups =
    windowLogic.min_groups_matched !== undefined && windowLogic.min_groups_matched !== null
      ? Number(windowLogic.min_groups_matched)
      : null;

  let candidateDocs: Set<string> | null = options.allowedDocIds
    ? new Set(options.allowedDocIds)
    : null;

  if (pattern) {
    candidateDocs = await findDocsWithTerm(handle, pattern, {
      isRegex,
      candidateDocIds: candidateDocs,
    });
    if (candidateDocs.size === 0) {
      options.explainOut?.push(
        `total=${handle.docs.size} | pattern_miss='${pattern}' -> pass=0 docs`,
      );
      return { hits: [], passingChunkOrds: new Set() };
    }
  }

  if (mustAll.length > 0) {
    const dfMap = termDfMap(handle, mustAll);
    const orderedMustAll = [...mustAll].sort((a, b) => {
      const da = dfMap[a] ?? 1e9;
      const db = dfMap[b] ?? 1e9;
      if (da !== db) return da - db;
      if (a.length !== b.length) return b.length - a.length;
      return a < b ? -1 : a > b ? 1 : 0;
    });
    for (const term of orderedMustAll) {
      const { isRegex: isTRe, pattern: tPat } = isWindowRegexTerm(term);
      candidateDocs = await findDocsWithTerm(handle, tPat, {
        isRegex: isTRe,
        candidateDocIds: candidateDocs,
      });
      if (candidateDocs.size === 0) {
        options.explainOut?.push(
          `total=${handle.docs.size} | must_cooccur_all='${term}' -> pass=0 docs`,
        );
        return { hits: [], passingChunkOrds: new Set() };
      }
    }
  }

  if (mustAny.length > 0) {
    const anyUnion = new Set<string>();
    for (const term of mustAny) {
      const { isRegex: isTRe, pattern: tPat } = isWindowRegexTerm(term);
      const found = await findDocsWithTerm(handle, tPat, {
        isRegex: isTRe,
        candidateDocIds: candidateDocs,
      });
      for (const d of found) anyUnion.add(d);
    }
    candidateDocs = anyUnion;
    if (candidateDocs.size === 0) {
      options.explainOut?.push(`total=${handle.docs.size} | must_cooccur_any -> pass=0 docs`);
      return { hits: [], passingChunkOrds: new Set() };
    }
  }

  let groupExplainParts: string[] = [];
  let fallbackNote = "none";
  const groupDocSets = new Map<number, Set<string>>();
  const unrestrictedGroupSets = new Map<number, Set<string>>();
  type ParsedGrp = { gi: number; isIdx: boolean; tups: string[][] };
  let sqliteCtx: {
    conn: NonNullable<ReturnType<SnapshotHandle["openTermStats"]>>;
    baseDocs: Set<string> | null;
    sortedGroups: ParsedGrp[];
    dfMapAll: Record<string, number>;
  } | null = null;
  let fallbackMemPool: Set<string> | null = null;

  if (mustGroups.length > 0) {
    const conn = handle.docs.size > 500 ? handle.openTermStats() : null;
    const baseDocs = candidateDocs;
    if (conn) {
      const parsedGroups: ParsedGrp[] = [];
      const allTokens: string[] = [];
      mustGroups.forEach((grp, gi) => {
        let grpIndexable = true;
        const grpTuples: string[][] = [];
        for (const t of grp) {
          const { indexable, tuples } = extractGroupSubterms(t);
          if (!indexable) grpIndexable = false;
          for (const tup of tuples) {
            grpTuples.push(tup);
            allTokens.push(...tup);
          }
        }
        parsedGroups.push({ gi, isIdx: grpIndexable, tups: grpTuples });
      });

      const dfMapAll: Record<string, number> = {};
      const uniqToks = Array.from(new Set(allTokens));
      for (let off = 0; off < uniqToks.length; off += 400) {
        const batch = uniqToks.slice(off, off + 400);
        const ph = batch.map(() => "?").join(",");
        const stmt = conn.prepare(`SELECT term, df_all FROM term WHERE term IN (${ph})`);
        stmt.setReturnArrays(true);
        for (const row of stmt.all(...batch) as Array<[string, number]>) {
          dfMapAll[String(row[0])] = Number(row[1]);
        }
      }

      const estGroupDf = (item: ParsedGrp): number => {
        if (!item.isIdx) return 1e12;
        let total = 0;
        for (const tup of item.tups) {
          if (tup.every((tok) => (dfMapAll[tok] ?? 0) > 0)) {
            let minD = Infinity;
            for (const tok of tup) {
              const d = dfMapAll[tok] ?? 0;
              if (d < minD) minD = d;
            }
            if (Number.isFinite(minD)) total += minD;
          }
        }
        return total;
      };

      const estByGi = new Map<number, number>();
      for (const pg of parsedGroups) estByGi.set(pg.gi, estGroupDf(pg));
      const sortedGroups = [...parsedGroups].sort(
        (a, b) => estByGi.get(a.gi)! - estByGi.get(b.gi)!,
      );
      const reqK =
        explicitMinGroups !== null
          ? Math.max(1, Math.min(mustGroups.length, Math.trunc(explicitMinGroups)))
          : mustGroups.length;
      sqliteCtx = { conn, baseDocs, sortedGroups, dfMapAll };

      const nFetch =
        reqK === mustGroups.length
          ? sortedGroups.length
          : Math.min(sortedGroups.length, Math.max(1, mustGroups.length - reqK + 1));

      for (let rankPos = 0; rankPos < sortedGroups.length; rankPos++) {
        const { gi, isIdx, tups } = sortedGroups[rankPos]!;
        if (!isIdx) {
          groupExplainParts.push(`g${gi}~regex`);
          continue;
        }
        const shouldQuery =
          rankPos < nFetch &&
          (reqK < mustGroups.length || candidateDocs === null || candidateDocs.size > 0) &&
          (rankPos === 0 || estByGi.get(gi)! <= 35_000);
        if (shouldQuery) {
          const restrict =
            reqK === mustGroups.length && rankPos > 0 ? candidateDocs : baseDocs;
          const gDocs = queryGroupDocsSqlite(handle, conn, tups, dfMapAll, {
            restrictDocIds: restrict,
            includeWikiAliases,
          });
          groupDocSets.set(gi, gDocs);
          if (restrict === baseDocs) unrestrictedGroupSets.set(gi, gDocs);
          groupExplainParts.push(`g${gi}=${gDocs.size}`);
          if (reqK === mustGroups.length) {
            if (candidateDocs === null) {
              candidateDocs = gDocs;
            } else {
              const inter = new Set<string>();
              for (const d of candidateDocs) {
                if (gDocs.has(d)) inter.add(d);
              }
              candidateDocs = inter;
            }
          }
        } else {
          groupExplainParts.push(`g${gi}~df(${estByGi.get(gi)})`);
        }
      }

      const explainMap = new Map<string, string>();
      for (const p of groupExplainParts) {
        const key = p.split("=")[0]!.split("~")[0]!;
        explainMap.set(key, p);
      }
      groupExplainParts = [];
      for (let i = 0; i < mustGroups.length; i++) {
        const v = explainMap.get(`g${i}`);
        if (v) groupExplainParts.push(v);
      }

      if (reqK < mustGroups.length) {
        const docCounts = new Map<string, number>();
        for (const gset of groupDocSets.values()) {
          for (const d of gset) {
            docCounts.set(d, (docCounts.get(d) ?? 0) + 1);
          }
        }
        const topDocs = Array.from(docCounts.entries())
          .sort((a, b) => (b[1] !== a[1] ? b[1] - a[1] : a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0))
          .slice(0, 800)
          .map(([d]) => d);
        candidateDocs = new Set(topDocs);
      }
    } else {
      const allPool = baseDocs ? new Set(baseDocs) : new Set(handle.docs.keys());
      groupExplainParts = mustGroups.map((_, i) => `g${i}(mem)`);
      candidateDocs = allPool;
      if (explicitMinGroups === null && mustGroups.length >= 2) {
        fallbackMemPool = allPool;
      }
    }
  }

  if (candidateDocs === null) {
    candidateDocs = new Set(handle.docs.keys());
  }

  const windowUnit = String(windowLogic.window_unit || "SECTION");
  const mustExclude = ((windowLogic.must_exclude as unknown[]) ?? [])
    .map((t) => String(t ?? "").trim())
    .filter(Boolean);
  const wikiAliases =
    mustGroups.length > 0 && includeWikiAliases
      ? handle.getWikiAliasesByDoc()
      : new Map<string, string>();
  const compiledCache = new Map<string, RegExp | null>();

  const applyDocExclude = async (cands: Set<string>): Promise<Set<string>> => {
    if (!(mustExclude.length > 0 && windowUnit === "DOC" && cands.size > 0)) return cands;
    const out = new Set(cands);
    for (const exTerm of mustExclude) {
      if (out.size === 0) break;
      const { isRegex: isExRe, pattern: exPat } = isWindowRegexTerm(exTerm);
      const exclDocs = await findDocsWithTerm(handle, exPat, {
        isRegex: isExRe,
        candidateDocIds: out,
      });
      for (const d of exclDocs) out.delete(d);
    }
    return out;
  };

  const chunkDirectAnchors = (meta: ChunkMeta, doc: DocMeta, isFirst: boolean): string[] => {
    const cTxt = handle.readChunkText(meta);
    const checkTxt = isFirst ? `${doc.title}\n${cTxt}` : cTxt;
    const checkLower = checkTxt.toLowerCase();
    const found: string[] = [];
    if (pattern && matchesPattern(checkTxt, pattern, compiledRe)) found.push(pattern);
    for (const term of [...mustAll, ...mustAny]) {
      if (windowTermMatches(checkTxt, checkLower, term, compiledCache) && !found.includes(term)) {
        found.push(term);
      }
    }
    for (const grp of mustGroups) {
      for (const term of grp) {
        if (windowTermMatches(checkTxt, checkLower, term, compiledCache)) {
          if (!found.includes(term)) found.push(term);
          break;
        }
      }
    }
    return found;
  };

  const windowBytes = windowLogic.window_bytes ? Number(windowLogic.window_bytes) : null;
  const windowTokens = windowLogic.window_tokens ? Number(windowLogic.window_tokens) : null;
  const useBoundedSpan = Boolean(
    windowBytes ||
      windowTokens ||
      windowUnit === "LOCAL_BYTES" ||
      windowUnit === "TOKEN_WINDOW" ||
      windowUnit === "BYTES" ||
      windowUnit === "TOKENS",
  );

  let broadCapInfo: [number, number] | null = null;

  const verifyWindows = async (
    candDocSet: Set<string>,
    minGroupsOverride?: number | null,
  ): Promise<{ vMap: Map<string, Layer2HitTuple>; passing: Set<number> | null }> => {
    const effCands = await applyDocExclude(candDocSet);
    const passing = new Set<number>();
    const vMap = new Map<string, Layer2HitTuple>();
    if (effCands.size === 0) return { vMap, passing };

    let effCandsList: string[];
    const isBroadLarge = handle.docs.size > 5_000 && effCands.size > 600;
    if (isBroadLarge) {
      const maxVerifyDocs = 400;
      broadCapInfo = [maxVerifyDocs, effCands.size];
      const qText =
        (options.rankQuery ?? "").trim() ||
        [
          ...(mustAll.length > 0 ? mustAll.slice(0, 4) : []),
          ...(mustAll.length === 0 && mustAny.length > 0 ? mustAny.slice(0, 4) : []),
          ...(mustAll.length === 0 && mustAny.length === 0
            ? mustGroups.flatMap((g) => g.slice(0, 2))
            : []),
        ].join(" ");
      const prioritized: string[] = [];
      const seenP = new Set<string>();
      if (qText && options.queryBm25BroadCap) {
        try {
          const zHits = await options.queryBm25BroadCap(qText, 2000);
          for (const zh of zHits) {
            if (zh.pk >= 0 && zh.pk < handle.chunks.length) {
              const did = handle.chunks[zh.pk]!.doc_id;
              if (effCands.has(did) && !seenP.has(did)) {
                seenP.add(did);
                prioritized.push(did);
                if (prioritized.length >= maxVerifyDocs) break;
              }
            }
          }
        } catch {
          // ignore
        }
      }
      if (prioritized.length < maxVerifyDocs) {
        for (const did of Array.from(effCands).sort()) {
          if (!seenP.has(did)) {
            prioritized.push(did);
            seenP.add(did);
            if (prioritized.length >= maxVerifyDocs) break;
          }
        }
      }
      effCandsList = prioritized;
    } else {
      effCandsList = Array.from(effCands).sort();
    }

    if (useBoundedSpan) {
      const effBytes = Math.max(64, windowBytes ?? 512);
      const primaryTerms = pattern
        ? [pattern]
        : mustAll.length > 0
          ? mustAll.slice(0, 1)
          : mustAny.length > 0
            ? mustAny
            : mustGroups.length > 0
              ? mustGroups[0]!.slice(0, 4)
              : [];

      for (const docId of effCandsList) {
        const doc = handle.docs.get(docId);
        if (!doc || doc.chunk_ords.length === 0) continue;
        if (
          mustGroups.length > 0 &&
          (doc.native_metadata.wiki_card_type || doc.native_metadata.doc_kind === "wiki_card")
        ) {
          continue;
        }
        const docRaw = handle.readBytes(doc.raw_bin_offset, doc.raw_byte_length);
        const docStr = docRaw.toString("utf-8");
        let tokSpans: Array<[number, number]> | null = null;
        if (windowTokens) {
          tokSpans = [];
          for (const m of docStr.matchAll(/\S+/g)) {
            const idx = m.index ?? 0;
            tokSpans.push([idx, idx + m[0].length]);
          }
        }
        let matchSpans: Array<[number, number]> = [];
        if (pattern && compiledRe) {
          const gRe = new RegExp(compiledRe.source, compiledRe.flags.includes("g") ? compiledRe.flags : `${compiledRe.flags}g`);
          for (const m of docStr.matchAll(gRe)) {
            const idx = m.index ?? 0;
            matchSpans.push([idx, idx + m[0].length]);
          }
        } else {
          const docLower = docStr.toLowerCase();
          for (const pt of primaryTerms) {
            const { isRegex: ptIsRe, pattern: ptPat } = isWindowRegexTerm(pt);
            if (ptIsRe && ptPat) {
              const ptRe = compileSafeRegex(ptPat, "ig");
              if (ptRe) {
                for (const m of docStr.matchAll(ptRe)) {
                  const idx = m.index ?? 0;
                  matchSpans.push([idx, idx + m[0].length]);
                }
              }
              continue;
            }
            const ptL = ptPat.toLowerCase();
            if (!ptL) continue;
            let pos = 0;
            while (true) {
              const idx = docLower.indexOf(ptL, pos);
              if (idx < 0) break;
              matchSpans.push([idx, idx + ptL.length]);
              pos = idx + Math.max(1, ptL.length);
            }
          }
        }
        if (matchSpans.length === 0) {
          matchSpans = [[0, Math.min(docStr.length, 1)]];
        }

        const seenDocSpans: Array<[number, number, number]> = [];
        const isAscii = docStr.length === docRaw.byteLength;
        const docExtra = wikiAliases.get(docId) ?? "";
        matchSpans.sort((a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[1] - b[1]));

        for (const [cStart, cEnd] of matchSpans) {
          let bStart: number;
          let bEnd: number;
          let mBStart: number;
          let winTxt: string;
          if (windowTokens && tokSpans && tokSpans.length > 0) {
            let lo = 0;
            let hi = tokSpans.length;
            while (lo < hi) {
              const mid = (lo + hi) >>> 1;
              if (tokSpans[mid]![0] < cStart) lo = mid + 1;
              else hi = mid;
            }
            const loIdx = Math.max(0, lo - windowTokens);
            lo = 0;
            hi = tokSpans.length;
            while (lo < hi) {
              const mid = (lo + hi) >>> 1;
              if (tokSpans[mid]![0] <= cEnd) lo = mid + 1;
              else hi = mid;
            }
            const hiIdx = Math.min(tokSpans.length - 1, lo + windowTokens);
            const wCStart = tokSpans[loIdx]![0];
            const wCEnd = tokSpans[hiIdx]![1];
            if (isAscii) {
              bStart = wCStart;
              bEnd = wCEnd;
              mBStart = cStart;
            } else {
              bStart = Buffer.byteLength(docStr.slice(0, wCStart), "utf-8");
              bEnd = Buffer.byteLength(docStr.slice(0, wCEnd), "utf-8");
              mBStart = Buffer.byteLength(docStr.slice(0, cStart), "utf-8");
            }
            winTxt = docStr.slice(wCStart, wCEnd);
          } else {
            mBStart = isAscii ? cStart : Buffer.byteLength(docStr.slice(0, cStart), "utf-8");
            const mBEnd = isAscii ? cEnd : Buffer.byteLength(docStr.slice(0, cEnd), "utf-8");
            const half = Math.floor(effBytes / 2);
            bStart = Math.max(0, mBStart - half);
            bEnd = Math.min(docRaw.byteLength, mBEnd + half);
            winTxt = docRaw.subarray(bStart, bEnd).toString("utf-8");
          }

          const fullWinTxt = `${doc.title}\n${winTxt}`;
          const winRes = windowPassesLogicScored(fullWinTxt, windowLogic, {
            minGroupsOverride,
            extraDocContext: docExtra,
            compiledCache,
          });
          if (!winRes) continue;
          if (pattern && !matchesPattern(fullWinTxt, pattern, compiledRe)) continue;
          const cord = handle.findChunkForOffset(docId, mBStart) ?? doc.chunk_ords[0]!;
          if (
            seenDocSpans.some(
              ([prevCord, prevStart, prevEnd]) =>
                prevCord === cord &&
                Math.min(bEnd, prevEnd) - Math.max(bStart, prevStart) >
                  0.75 * Math.max(1, Math.min(bEnd - bStart, prevEnd - prevStart)),
            )
          ) {
            continue;
          }
          seenDocSpans.push([cord, bStart, bEnd]);
          passing.add(cord);
          const meta = handle.chunks[cord]!;
          const mergedAnchors = Array.from(
            new Set([...(pattern ? [pattern] : []), ...winRes.matched]),
          );
          const winId = `b:${docId}:${cord}:${bStart}-${bEnd}`;
          const score = 1.5 + 0.5 * mergedAnchors.length + 0.6 * winRes.groupsMatched;
          vMap.set(`${docId}\0${meta.chunk_id}\0${winId}`, [cord, score, mergedAnchors]);
        }
      }
    } else if (windowUnit === "SLIDING_3_CHUNKS") {
      for (const docId of effCandsList) {
        const doc = handle.docs.get(docId);
        if (!doc) continue;
        if (
          mustGroups.length > 0 &&
          (doc.native_metadata.wiki_card_type || doc.native_metadata.doc_kind === "wiki_card")
        ) {
          continue;
        }
        const docExtra = wikiAliases.get(docId) ?? "";
        for (const cord of doc.chunk_ords) {
          const meta = handle.chunks[cord]!;
          const winText = handle.readWindowText(meta, "SLIDING_3_CHUNKS");
          const winRes = windowPassesLogicScored(winText, windowLogic, {
            minGroupsOverride,
            extraDocContext: docExtra,
            compiledCache,
          });
          if (!winRes) continue;
          if (pattern && !matchesPattern(winText, pattern, compiledRe)) continue;
          passing.add(cord);
          const direct = chunkDirectAnchors(meta, doc, cord === doc.chunk_ords[0]);
          const prevOrd = meta.prev_chunk_id ? handle.chunkIdToOrd.get(meta.prev_chunk_id) : undefined;
          const nextOrd = meta.next_chunk_id ? handle.chunkIdToOrd.get(meta.next_chunk_id) : undefined;
          const wStart = prevOrd !== undefined ? handle.chunks[prevOrd]!.start_byte : meta.start_byte;
          const wEnd = nextOrd !== undefined ? handle.chunks[nextOrd]!.end_byte : meta.end_byte;
          const winId = `s3:${docId}:${cord}:${wStart}-${wEnd}`;
          const mergedAnchors = Array.from(new Set([...direct, ...winRes.matched]));
          const score =
            (direct.length > 0 ? 2.0 : 1.1) +
            0.5 * mergedAnchors.length +
            0.25 * direct.length +
            0.6 * winRes.groupsMatched;
          vMap.set(`${docId}\0${meta.chunk_id}\0${winId}`, [cord, score, mergedAnchors]);
        }
      }
    } else if (windowUnit === "DOC") {
      for (const docId of effCandsList) {
        const doc = handle.docs.get(docId);
        if (!doc || doc.chunk_ords.length === 0) continue;
        if (
          mustGroups.length > 0 &&
          (doc.native_metadata.wiki_card_type || doc.native_metadata.doc_kind === "wiki_card")
        ) {
          continue;
        }
        const rawTxt = handle.readBytes(doc.raw_bin_offset, doc.raw_byte_length).toString("utf-8");
        const docText = `${doc.title}\n${rawTxt}`;
        const winRes = windowPassesLogicScored(docText, windowLogic, {
          minGroupsOverride,
          extraDocContext: wikiAliases.get(docId) ?? "",
          compiledCache,
        });
        if (!winRes) continue;
        if (pattern && !matchesPattern(docText, pattern, compiledRe)) continue;
        for (const c of doc.chunk_ords) passing.add(c);
        let emittedAny = false;
        for (const cord of doc.chunk_ords) {
          const meta = handle.chunks[cord]!;
          const direct = chunkDirectAnchors(meta, doc, cord === doc.chunk_ords[0]);
          if (direct.length === 0 && doc.chunk_ords.length > 1) continue;
          emittedAny = true;
          const mergedAnchors = Array.from(new Set([...direct, ...winRes.matched]));
          const winId = `doc:${docId}:${meta.start_byte}-${meta.end_byte}`;
          const score =
            1.0 + 0.5 * mergedAnchors.length + 0.4 * direct.length + 0.6 * winRes.groupsMatched;
          vMap.set(`${docId}\0${meta.chunk_id}\0${winId}`, [cord, score, mergedAnchors]);
        }
        if (!emittedAny) {
          const cord = doc.chunk_ords[0]!;
          const meta = handle.chunks[cord]!;
          const mergedAnchors = Array.from(
            new Set([...(pattern ? [pattern] : []), ...winRes.matched]),
          );
          vMap.set(`${docId}\0${meta.chunk_id}\0doc:${docId}:c0`, [
            cord,
            1.0 + 0.5 * mergedAnchors.length + 0.6 * winRes.groupsMatched,
            mergedAnchors,
          ]);
        }
      }
    } else {
      // SECTION
      for (const docId of effCandsList) {
        const doc = handle.docs.get(docId);
        if (!doc) continue;
        if (
          mustGroups.length > 0 &&
          (doc.native_metadata.wiki_card_type || doc.native_metadata.doc_kind === "wiki_card")
        ) {
          continue;
        }
        const docExtra = wikiAliases.get(docId) ?? "";
        for (const [secId, secOrds] of Object.entries(doc.section_chunk_ords)) {
          if (secOrds.length === 0) continue;
          const firstMeta = handle.chunks[secOrds[0]!]!;
          const lastMeta = handle.chunks[secOrds[secOrds.length - 1]!]!;
          const secText = handle.readWindowText(firstMeta, "SECTION");
          const winRes = windowPassesLogicScored(secText, windowLogic, {
            minGroupsOverride,
            extraDocContext: docExtra,
            compiledCache,
          });
          if (!winRes) continue;
          if (pattern && !matchesPattern(secText, pattern, compiledRe)) continue;
          for (const c of secOrds) passing.add(c);
          const winId = `sec:${secId}:${firstMeta.start_byte}-${lastMeta.end_byte}`;
          let emittedSec = false;
          for (const cord of secOrds) {
            const meta = handle.chunks[cord]!;
            const direct = chunkDirectAnchors(meta, doc, cord === doc.chunk_ords[0]);
            if (direct.length === 0 && secOrds.length > 1) continue;
            emittedSec = true;
            const mergedAnchors = Array.from(new Set([...direct, ...winRes.matched]));
            const score =
              1.1 + 0.5 * mergedAnchors.length + 0.4 * direct.length + 0.6 * winRes.groupsMatched;
            vMap.set(`${docId}\0${meta.chunk_id}\0${winId}`, [cord, score, mergedAnchors]);
          }
          if (!emittedSec) {
            const mergedAnchors = Array.from(
              new Set([...(pattern ? [pattern] : []), ...winRes.matched]),
            );
            vMap.set(`${docId}\0${firstMeta.chunk_id}\0${winId}`, [
              firstMeta.chunk_ord,
              1.1 + 0.5 * mergedAnchors.length + 0.6 * winRes.groupsMatched,
              mergedAnchors,
            ]);
          }
        }
      }
    }

    if (isBroadLarge) {
      if (windowUnit === "DOC" && effCands.size <= 10_000) {
        const broadPassing = new Set(passing);
        for (const did of effCands) {
          const dmeta = handle.docs.get(did);
          if (
            dmeta &&
            !(dmeta.native_metadata.wiki_card_type || dmeta.native_metadata.doc_kind === "wiki_card")
          ) {
            for (const c of dmeta.chunk_ords) broadPassing.add(c);
          }
        }
        return { vMap, passing: broadPassing };
      }
      if (effCands.size > 10_000) {
        return { vMap, passing: null };
      }
    }
    return { vMap, passing };
  };

  let { vMap: verifiedByKey, passing: passingChunkOrds } = await verifyWindows(candidateDocs);

  if (
    (!passingChunkOrds || passingChunkOrds.size === 0) &&
    verifiedByKey.size === 0 &&
    mustGroups.length >= 2 &&
    explicitMinGroups === null
  ) {
    if (sqliteCtx) {
      const { conn, baseDocs, sortedGroups, dfMapAll } = sqliteCtx;
      for (let kTry = mustGroups.length - 1; kTry >= 1; kTry--) {
        const needed = Math.min(sortedGroups.length, mustGroups.length - kTry + 1);
        for (let pos = 0; pos < needed; pos++) {
          const { gi, isIdx, tups } = sortedGroups[pos]!;
          if (unrestrictedGroupSets.has(gi) || !isIdx) continue;
          unrestrictedGroupSets.set(
            gi,
            queryGroupDocsSqlite(handle, conn, tups, dfMapAll, {
              restrictDocIds: baseDocs,
              includeWikiAliases,
            }),
          );
        }
        const cntMap = new Map<string, number>();
        for (const gset of unrestrictedGroupSets.values()) {
          for (const d of gset) cntMap.set(d, (cntMap.get(d) ?? 0) + 1);
        }
        if (cntMap.size === 0) continue;
        const quorumPool = new Set(
          Array.from(cntMap.entries())
            .sort((a, b) => (b[1] !== a[1] ? b[1] - a[1] : a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0))
            .slice(0, 800)
            .map(([d]) => d),
        );
        const qRes = await verifyWindows(quorumPool, kTry);
        if (qRes.passing && qRes.passing.size > 0) {
          verifiedByKey = qRes.vMap;
          passingChunkOrds = qRes.passing;
          fallbackNote = `quorum(${kTry}/${mustGroups.length})`;
          break;
        }
      }
    } else if (fallbackMemPool && fallbackMemPool.size > 0) {
      for (let kTry = mustGroups.length - 1; kTry >= 1; kTry--) {
        const qRes = await verifyWindows(fallbackMemPool, kTry);
        if (qRes.passing && qRes.passing.size > 0) {
          verifiedByKey = qRes.vMap;
          passingChunkOrds = qRes.passing;
          fallbackNote = `quorum(${kTry}/${mustGroups.length})`;
          break;
        }
      }
    }
  }

  const passingDocsCount =
    passingChunkOrds !== null
      ? new Set(Array.from(passingChunkOrds).map((c) => handle.chunks[c]!.doc_id)).size
      : broadCapInfo
        ? broadCapInfo[1]
        : 0;
  const passingChunkCount =
    passingChunkOrds !== null ? passingChunkOrds.size : verifiedByKey.size;

  if (options.explainOut) {
    const lwMs = performance.now() - lwStarted;
    const grpDesc =
      groupExplainParts.length > 0
        ? groupExplainParts.join(" ∩ ")
        : mustAll.length > 0 || mustAny.length > 0
          ? `all=${mustAll.length} any=${mustAny.length}`
          : `pattern='${pattern}'`;
    let fbSuffix = fallbackNote !== "none" ? ` | fallback=${fallbackNote}` : "";
    if (mustGroups.length > 0 && verifiedByKey.size === 0 && (!passingChunkOrds || passingChunkOrds.size === 0)) {
      fbSuffix = " | fallback=lexical_passthrough(0 window hits)";
    } else if (broadCapInfo !== null) {
      fbSuffix += ` | broad_cap(verified=${broadCapInfo[0]}/${broadCapInfo[1]} docs; tighten groups or use SECTION)`;
    }
    options.explainOut.push(
      `unit=${windowUnit} | total=${handle.docs.size} | ${grpDesc} -> ` +
        `pass=${passingDocsCount} docs (${passingChunkCount} chunks, ${lwMs.toFixed(1)}ms)${fbSuffix}`,
    );
  }

  const ordered = Array.from(verifiedByKey.values())
    .sort((a, b) => {
      if (b[1] !== a[1]) return b[1] - a[1];
      if (b[2].length !== a[2].length) return b[2].length - a[2].length;
      return a[0] - b[0];
    })
    .slice(0, limit);
  return { hits: ordered, passingChunkOrds };
}
