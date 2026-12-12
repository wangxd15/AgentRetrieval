import type { ReadReceipt } from "../contracts/storage.ts";
import type { PreDeliveryEvaluatorReadExcerpt } from "../contracts/harness.ts";
import type { SpatialStore } from "../storage/byte-tree-store.ts";
import { boundedSlice, type TruncationEvent } from "../shared/bounded-slice.ts";
import {
  extractAnchorDateUtc,
  resolveRelativeDateExpressions,
} from "../shared/relative-date-resolver.ts";

export interface BuildProportionalExcerptsParams {
  store: SpatialStore;
  receipts: readonly ReadReceipt[];
  assistantText?: string;
  totalBudgetChars?: number;
  maxPerPrimaryDocChars?: number;
  minPerPrimaryDocChars?: number;
  wikiCapChars?: number;
  maxWikiBudgetChars?: number;
  onTruncate?: (event: TruncationEvent) => void;
}

interface StoreReadFallback {
  getDocument?: (docId: string) => { doc_title?: string; rawBuffer: Buffer } | undefined;
}

function readRangeReadOnly(
  store: SpatialStore,
  docId: string,
  startByte: number,
  endByte: number,
): string {
  if (endByte <= startByte) return "";
  if (typeof store.readByteRangeReadOnly === "function") {
    return store.readByteRangeReadOnly(docId, startByte, endByte);
  }
  const getDoc = (store as StoreReadFallback).getDocument;
  if (typeof getDoc !== "function") return "";
  const doc = getDoc.call(store, docId);
  if (!doc) return "";
  return doc.rawBuffer
    .subarray(Math.max(0, startByte), Math.min(doc.rawBuffer.length, endByte))
    .toString("utf-8");
}

function countNewlines(text: string): number {
  let n = 0;
  for (let i = 0; i < text.length; i += 1) {
    if (text.charCodeAt(i) === 10) n += 1;
  }
  return n;
}

function computeLineStart(
  store: SpatialStore,
  docId: string,
  startByte: number,
): number {
  if (startByte <= 0 || startByte > 524_288) return 1;
  const prefixText = readRangeReadOnly(store, docId, 0, startByte);
  return 1 + countNewlines(prefixText);
}

function extractCitedLinesByDoc(assistantText: string): Map<string, Array<[number, number]>> {
  const map = new Map<string, Array<[number, number]>>();
  for (const cm of assistantText.matchAll(/\[([A-Za-z0-9_./:-]+)#L(\d+)(?:-L?(\d+))?\]/g)) {
    const cdid = (cm[1] ?? "").trim();
    const l1 = Number.parseInt(cm[2] ?? "", 10);
    const l2 = Number.parseInt(cm[3] ?? cm[2] ?? "", 10);
    if (!cdid || Number.isNaN(l1) || Number.isNaN(l2)) continue;
    const arr = map.get(cdid) ?? [];
    arr.push([Math.min(l1, l2), Math.max(l1, l2)]);
    map.set(cdid, arr);
  }
  return map;
}

function computeMergedCoveredBytes(rawSpans: Array<[number, number]>): number {
  const sorted = [...rawSpans].sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  let covered = 0;
  let curStart = -1;
  let curEnd = -1;
  for (const [sb, eb] of sorted) {
    if (sb > curEnd) {
      if (curEnd > curStart) covered += curEnd - curStart;
      curStart = sb;
      curEnd = eb;
    } else if (eb > curEnd) {
      curEnd = eb;
    }
  }
  if (curEnd > curStart) covered += curEnd - curStart;
  return covered;
}

/**
 * Pack verified UTF-8 read excerpts with proportional per-document budgeting so EVERY read
 * primary document receives coverage instead of truncating late-read multi-doc evidence.
 */
export function buildProportionalVerifiedReadExcerpts(
  params: BuildProportionalExcerptsParams,
): PreDeliveryEvaluatorReadExcerpt[] {
  const {
    store,
    receipts,
    assistantText = "",
    totalBudgetChars = 48_000,
    maxPerPrimaryDocChars = 8_000,
    minPerPrimaryDocChars = 1_200,
    wikiCapChars = 800,
    maxWikiBudgetChars = 4_800,
    onTruncate,
  } = params;

  const isWikiDoc = (docId: string): boolean =>
    docId.startsWith("wiki_") || store.getDocumentStage1Info?.(docId)?.doc_kind === "wiki_card";

  const isCitedRec = (rec: ReadReceipt): boolean =>
    assistantText.length > 0 &&
    (assistantText.includes(rec.doc_id) || assistantText.includes(rec.receipt_id));

  const orderedForEval = [
    ...receipts.filter((rec) => !isWikiDoc(rec.doc_id) && isCitedRec(rec)),
    ...[...receipts].reverse().filter((rec) => !isWikiDoc(rec.doc_id) && !isCitedRec(rec)),
    ...receipts.filter((rec) => isWikiDoc(rec.doc_id) && isCitedRec(rec)),
    ...[...receipts].reverse().filter((rec) => isWikiDoc(rec.doc_id) && !isCitedRec(rec)),
  ];

  const citedLinesByDoc = extractCitedLinesByDoc(assistantText);

  interface CollectedDoc {
    doc_id: string;
    title: string;
    isWiki: boolean;
    isCited: boolean;
    anchorPrefix: string;
    citedPrefix: string;
    bodyText: string;
    fullText: string;
    coveredBytes: number;
    totalBytes?: number;
  }

  const byDoc = new Map<
    string,
    {
      title: string;
      isWiki: boolean;
      chunks: Array<{ startLine: number; text: string; endLine: number }>;
      seenSpans: Set<string>;
      rawSpans: Array<[number, number]>;
    }
  >();

  for (const rec of orderedForEval) {
    let entry = byDoc.get(rec.doc_id);
    if (!entry) {
      entry = {
        title: store.getDocumentTitle?.(rec.doc_id) ?? rec.doc_id,
        isWiki: isWikiDoc(rec.doc_id),
        chunks: [],
        seenSpans: new Set<string>(),
        rawSpans: [],
      };
      byDoc.set(rec.doc_id, entry);
    }
    for (const [sb, eb] of rec.actual_read_ranges) {
      if (!(eb > sb && sb >= 0)) continue;
      const spanKey = `${sb}:${eb}`;
      if (entry.seenSpans.has(spanKey)) continue;
      entry.seenSpans.add(spanKey);
      entry.rawSpans.push([sb, eb]);
      const txt = readRangeReadOnly(store, rec.doc_id, sb, eb).trim();
      if (!txt) continue;
      const startLine = computeLineStart(store, rec.doc_id, sb);
      const trimmedTail = txt.endsWith("\n") ? txt.slice(0, -1) : txt;
      const endLine = Math.max(startLine, startLine + countNewlines(trimmedTail));
      entry.chunks.push({ startLine, endLine, text: txt });
    }
  }

  const primaryDocs: CollectedDoc[] = [];
  const wikiDocs: CollectedDoc[] = [];

  for (const [docId, entry] of byDoc.entries()) {
    if (entry.chunks.length === 0) continue;
    const citedSpans = citedLinesByDoc.get(docId) ?? [];
    const citedSnippets: string[] = [];
    if (citedSpans.length > 0 && !entry.isWiki) {
      const seenLineNos = new Set<number>();
      for (const ch of entry.chunks) {
        const chLines = ch.text.split(/\r?\n/);
        for (let idx = 0; idx < chLines.length; idx += 1) {
          const lnNo = ch.startLine + idx;
          if (seenLineNos.has(lnNo)) continue;
          if (citedSpans.some(([l1, l2]) => lnNo >= Math.max(1, l1 - 2) && lnNo <= l2 + 2)) {
            seenLineNos.add(lnNo);
            citedSnippets.push(`L${lnNo}: ${chLines[idx]}`);
          }
        }
      }
    }

    const bodyBlocks = entry.chunks.map((c) => {
      const numbered = c.text
        .split(/\r?\n/)
        .map((ln, i) => `L${c.startLine + i}: ${ln}`)
        .join("\n");
      return `[${docId}#L${c.startLine}-L${c.endLine}]\n${numbered}`;
    });
    const bodyText = bodyBlocks.join("\n...\n").trim();
    const citedPrefix =
      citedSnippets.length > 0 ? `[Cited Lines]\n${citedSnippets.join("\n")}\n...\n` : "";
    const fullText = `${citedPrefix}${bodyText}`.trim();
    if (!fullText) continue;

    const isCited =
      citedSpans.length > 0 || (assistantText.length > 0 && assistantText.includes(docId));
    let anchorPrefix = "";
    const item: CollectedDoc = {
      doc_id: docId,
      title: entry.title,
      isWiki: entry.isWiki,
      isCited,
      anchorPrefix,
      citedPrefix,
      bodyText,
      fullText,
      coveredBytes: computeMergedCoveredBytes(entry.rawSpans),
      totalBytes: store.getDocumentByteLength?.(docId),
    };
    if (!entry.isWiki) {
      const s1 = store.getDocumentStage1Info?.(docId);
      const anchorMeta = [
        s1?.canonical_metadata?.badge_line,
        s1?.temporal_or_status,
        entry.title,
        entry.chunks[0]?.text.split(/\r?\n/).slice(0, 3).join("\n"),
      ]
        .filter(Boolean)
        .join("\n");
      const anchor = extractAnchorDateUtc(anchorMeta);
      if (anchor) {
        const resolved = entry.chunks.flatMap((c) =>
          resolveRelativeDateExpressions(c.text, anchor, c.startLine, 12),
        );
        if (resolved.length > 0) {
          const deduped = new Map<string, (typeof resolved)[number]>();
          for (const e of resolved) {
            const k = `${e.line}::${e.phrase.toLowerCase()}`;
            if (!deduped.has(k) && deduped.size < 12) deduped.set(k, e);
          }
          const summary = [...deduped.values()]
            .map((e) => `L${e.line} "${e.phrase}" -> ${e.resolved}`)
            .join("; ");
          anchorPrefix = `[Derived Calendar Anchors (doc_anchor=${anchor.iso} ${anchor.weekday.slice(0, 3)}) — derived helper; verify against verbatim text: ${summary}]\n`;
          item.anchorPrefix = anchorPrefix;
          item.fullText = `${anchorPrefix}${fullText}`;
        }
      }
    }
    if (entry.isWiki) wikiDocs.push(item);
    else primaryDocs.push(item);
  }

  const outWiki: PreDeliveryEvaluatorReadExcerpt[] = [];
  let wikiChars = 0;
  for (const w of wikiDocs) {
    const clipped = boundedSlice(w.fullText, {
      maxChars: wikiCapChars,
      label: `wiki_excerpt:${w.doc_id}`,
      mode: "tail_marker",
      onTruncate,
    }).text.trim();
    if (!clipped) continue;
    if (wikiChars + clipped.length > maxWikiBudgetChars && outWiki.length > 0) break;
    wikiChars += clipped.length;
    outWiki.push({
      doc_id: w.doc_id,
      title: w.title,
      excerpt: clipped,
      full_doc_read:
        typeof w.totalBytes === "number" && w.totalBytes > 0 && w.coveredBytes >= w.totalBytes,
      read_bytes: w.coveredBytes,
      total_bytes: w.totalBytes,
    });
  }

  const primaryBudget = Math.max(minPerPrimaryDocChars, totalBudgetChars - wikiChars);

  const allocateWaterFillCaps = (
    docs: CollectedDoc[],
    budget: number,
    minFloor: number,
    ceiling: number,
  ): Map<string, number> => {
    const caps = new Map<string, number>();
    if (docs.length === 0 || budget <= 0) return caps;
    let remainingBudget = Math.max(budget, docs.length * minFloor);
    const unresolved = [...docs];
    // Assign short docs that fit in full first so their unused share flows to longer docs.
    while (unresolved.length > 0) {
      const equalShare = Math.min(ceiling, Math.max(minFloor, Math.floor(remainingBudget / unresolved.length)));
      let allocatedAnyShort = false;
      for (let idx = unresolved.length - 1; idx >= 0; idx -= 1) {
        const doc = unresolved[idx]!;
        const neededLen = doc.fullText.length;
        if (neededLen <= equalShare) {
          caps.set(doc.doc_id, equalShare);
          remainingBudget = Math.max(0, remainingBudget - neededLen);
          unresolved.splice(idx, 1);
          allocatedAnyShort = true;
        }
      }
      if (!allocatedAnyShort) {
        const finalShare = Math.min(
          ceiling,
          Math.max(minFloor, Math.floor(remainingBudget / unresolved.length)),
        );
        for (const doc of unresolved) {
          caps.set(doc.doc_id, finalShare);
        }
        break;
      }
    }
    return caps;
  };

  const citedPrimary = primaryDocs.filter((d) => d.isCited);
  const uncitedPrimary = primaryDocs.filter((d) => !d.isCited);
  const citedCeiling = Math.max(maxPerPrimaryDocChars, 16_000);
  const docCapById = new Map<string, number>();

  if (citedPrimary.length === 0) {
    const caps = allocateWaterFillCaps(uncitedPrimary, primaryBudget, minPerPrimaryDocChars, maxPerPrimaryDocChars);
    for (const [k, v] of caps) docCapById.set(k, v);
  } else if (uncitedPrimary.length === 0) {
    const caps = allocateWaterFillCaps(citedPrimary, primaryBudget, minPerPrimaryDocChars, citedCeiling);
    for (const [k, v] of caps) docCapById.set(k, v);
  } else {
    const citedTargetBudget =
      primaryBudget <= citedPrimary.length * 4_000
        ? primaryBudget
        : Math.floor(primaryBudget * 0.78);
    const citedFloor = Math.min(
      minPerPrimaryDocChars,
      Math.max(400, Math.floor(citedTargetBudget / Math.max(1, citedPrimary.length))),
    );
    const citedCaps = allocateWaterFillCaps(citedPrimary, citedTargetBudget, citedFloor, citedCeiling);
    let actualCitedChars = 0;
    for (const d of citedPrimary) {
      const cap = citedCaps.get(d.doc_id) ?? citedFloor;
      docCapById.set(d.doc_id, cap);
      actualCitedChars += Math.min(cap, d.fullText.length);
    }
    const uncitedBudget = Math.max(0, primaryBudget - actualCitedChars);
    const uncitedFloor = Math.min(
      minPerPrimaryDocChars,
      Math.max(400, Math.floor(uncitedBudget / Math.max(1, uncitedPrimary.length))),
    );
    const uncitedCaps = allocateWaterFillCaps(uncitedPrimary, uncitedBudget, uncitedFloor, maxPerPrimaryDocChars);
    for (const [k, v] of uncitedCaps) docCapById.set(k, v);
  }

  const outPrimary: PreDeliveryEvaluatorReadExcerpt[] = [];
  for (const p of primaryDocs) {
    const docCap = docCapById.get(p.doc_id) ?? minPerPrimaryDocChars;

    let clipped = "";
    if (p.fullText.length <= docCap || !p.citedPrefix) {
      clipped = boundedSlice(p.fullText, {
        maxChars: docCap,
        label: `primary_excerpt:${p.doc_id}`,
        mode: "head_tail",
        onTruncate,
      }).text.trim();
    } else {
      const anchorReserved =
        p.anchorPrefix.length > Math.floor(docCap * 0.25)
          ? boundedSlice(p.anchorPrefix, {
              maxChars: Math.floor(docCap * 0.25),
              label: `primary_anchor:${p.doc_id}`,
              mode: "tail_marker",
              onTruncate,
            }).text
          : p.anchorPrefix;
      const citedMaxChars = Math.max(256, Math.floor((docCap - anchorReserved.length) * 0.4));
      const citedReserved =
        p.citedPrefix.length > citedMaxChars
          ? boundedSlice(p.citedPrefix, {
              maxChars: citedMaxChars,
              label: `primary_cited:${p.doc_id}`,
              mode: "head_tail",
              onTruncate,
            }).text
          : p.citedPrefix;
      const bodyCap = Math.max(256, docCap - anchorReserved.length - citedReserved.length);
      const bodySliced = boundedSlice(p.bodyText, {
        maxChars: bodyCap,
        label: `primary_excerpt:${p.doc_id}`,
        mode: "head_tail",
        onTruncate,
      }).text;
      clipped = `${anchorReserved}${citedReserved}${bodySliced}`.trim();
    }
    if (!clipped) continue;
    outPrimary.push({
      doc_id: p.doc_id,
      title: p.title,
      excerpt: clipped,
      full_doc_read:
        typeof p.totalBytes === "number" && p.totalBytes > 0 && p.coveredBytes >= p.totalBytes,
      read_bytes: p.coveredBytes,
      total_bytes: p.totalBytes,
    });
  }

  return [...outPrimary, ...outWiki];
}

/**
 * Validate that every bracketed document citation in clean finalized output points to a
 * `doc_id` that was actually read via `ReadReceipt`. Fails closed (`false`) on unverified citations.
 */
export function validateCleanFinalizerCitations(
  text: string,
  receipts: readonly ReadReceipt[],
): boolean {
  const trimmed = text.trim();
  if (!trimmed) return false;
  if (receipts.length === 0) return false;

  const validDocIds = new Set<string>();
  for (const r of receipts) {
    if (r.doc_id) validDocIds.add(r.doc_id);
  }

  const lineMatches = [...trimmed.matchAll(/\[([A-Za-z0-9_./:-]+)#L\d+(?:-L?\d+)?\]/g)];
  const byteMatches = [...trimmed.matchAll(/\[([A-Za-z0-9_./:-]+)@\d+-\d+\]/g)];
  for (const m of [...lineMatches, ...byteMatches]) {
    const did = (m[1] ?? "").trim();
    if (!did || !validDocIds.has(did)) {
      return false;
    }
  }
  return true;
}
