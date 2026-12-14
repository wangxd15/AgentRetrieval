/**
 * Partition planning and sliding-window construction with `[PRE_CONTEXT]` & `[LOOKAHEAD]` anchors (`wiki/planner.ts`).
 */

import { sag2Tokens } from "../retrieval/sag2-analyzer.ts";
import {
  BOILERPLATE_SKIP_LINE_RE,
  LineByteIndex,
  NUMBERED_FACT_RE,
  parseSortableIsoDate,
  pyCmpStr,
  pyLen,
  pySlice,
  slugify,
  TURN_LINE_RE,
} from "./common.ts";
import type { WikiCorpusDoc } from "./models.ts";

export interface DocSliceRef {
  docId: string;
  title: string;
  startLine: number;
  endLine: number;
  startByte: number;
  endByte: number;
  anchorIso: string;
  sessionLabel: string;
}

export interface SlidingWindowUnit {
  unitId: string;
  partitionKey: string;
  scopeGroup: string;
  benchmark: string;
  primaryDocId: string;
  orderKey: [number, string, number];
  headerContext: string;
  preContextText: string;
  targetNumberedText: string;
  lookaheadText: string;
  docSlices: DocSliceRef[];
  defaultLineDocId: string;
  defaultStartLine: number;
  defaultEndLine: number;
  anchorIso: string;
  unitKind: "standard" | "slack_thread" | "fact_list";
}

export interface PartitionMetaEntry {
  scope_group: string;
  [key: string]: unknown;
}

export interface PartitionPlan {
  benchmark: string;
  isolationMode:
    | "isolated_conversation"
    | "isolated_query_haystack"
    | "isolated_episodic_run"
    | "isolated_document"
    | "shared_enterprise"
    | "shared_kb";
  targetDocIds: Set<string>;
  partitions: Record<string, string[]>;
  partitionMeta: Record<string, PartitionMetaEntry>;
}

export interface ParsedFactCacheEntry {
  kind: "factconsolidation";
  episode_index: number;
  facts: Array<[number, string, string]>;
}

export interface QueryLike {
  query_id?: string;
  question?: string;
  question_time?: string;
  scoped_doc_ids?: string[];
}

export function bm25BlindQueryPool(
  docs: readonly WikiCorpusDoc[],
  targetQueries: readonly QueryLike[],
  docsById: ReadonlyMap<string, WikiCorpusDoc>,
  topK = 15,
): Set<string> {
  if (docs.length === 0 || targetQueries.length === 0 || topK <= 0) {
    return new Set();
  }

  const docTfs: Array<{ docId: string; tf: Map<string, number>; dlen: number }> = [];
  const df = new Map<string, number>();
  let totalLen = 0;

  for (const d of docs) {
    const did = String(d.doc_id);
    const toks = sag2Tokens(`${d.title ?? ""} ${d.raw_utf8_text ?? ""}`);
    const tf = new Map<string, number>();
    for (const t of toks) {
      tf.set(t, (tf.get(t) ?? 0) + 1);
    }
    const dlen = toks.length;
    docTfs.push({ docId: did, tf, dlen });
    totalLen += dlen;
    for (const term of tf.keys()) {
      df.set(term, (df.get(term) ?? 0) + 1);
    }
  }

  const nDocs = docTfs.length;
  const avgLen = totalLen / Math.max(1, nDocs);
  const selected = new Set<string>();

  for (const q of targetQueries) {
    const qToks = new Set(sag2Tokens(String(q.question ?? "")));
    if (qToks.size === 0) continue;

    const scored: Array<{ negScore: number; docId: string }> = [];
    for (const { docId, tf, dlen } of docTfs) {
      let score = 0;
      for (const t of qToks) {
        const tfVal = tf.get(t);
        if (!tfVal) continue;
        const dfVal = df.get(t) ?? 0;
        const idf = Math.log(1.0 + (nDocs - dfVal + 0.5) / (dfVal + 0.5));
        const denom = tfVal + 1.2 * (0.25 + (0.75 * dlen) / Math.max(1.0, avgLen));
        score += (idf * tfVal * 2.2) / denom;
      }
      if (score > 0) {
        scored.push({ negScore: -score, docId });
      }
    }

    scored.sort((a, b) =>
      a.negScore !== b.negScore ? a.negScore - b.negScore : pyCmpStr(a.docId, b.docId),
    );
    for (const { docId } of scored.slice(0, topK)) {
      selected.add(docId);
      const doc = docsById.get(docId);
      const rawLinks = doc?.native_metadata?.out_links_json;
      if (typeof rawLinks === "string" && rawLinks.trim()) {
        try {
          const parsed = JSON.parse(rawLinks);
          if (Array.isArray(parsed)) {
            for (const lk of parsed) {
              const tgt =
                lk && typeof lk === "object" ? String((lk as Record<string, unknown>).target_doc_id ?? "") : "";
              if (tgt && docsById.has(tgt)) {
                selected.add(tgt);
              }
            }
          }
        } catch {
          // ignore invalid JSON out_links
        }
      }
    }
  }
  return selected;
}

export function resolvePartitionPlan(options: {
  benchmark: string;
  docs: readonly WikiCorpusDoc[];
  queries?: readonly QueryLike[];
  scopeQueryIds?: ReadonlySet<string> | null;
  scopeProducts?: ReadonlySet<string> | null;
  scopeRuns?: ReadonlySet<string> | null;
}): PartitionPlan {
  const b = options.benchmark.toLowerCase();
  const docs = options.docs;
  const queries = options.queries ?? [];
  const docsById = new Map<string, WikiCorpusDoc>();
  for (const d of docs) {
    docsById.set(String(d.doc_id), d);
  }

  const targetDocIds = new Set<string>();
  const partitions: Record<string, string[]> = {};
  const partitionMeta: Record<string, PartitionMetaEntry> = {};

  if (b.includes("locomo")) {
    const bySample = new Map<string, Array<[number, string]>>();
    for (const d of docs) {
      const did = String(d.doc_id);
      const meta = d.native_metadata ?? {};
      const sid = String(meta.sample_id ?? did.split("__", 1)[0]);
      const snum = Number(meta.session_num ?? 0) || 0;
      const list = bySample.get(sid) ?? [];
      list.push([snum, did]);
      bySample.set(sid, list);
      targetDocIds.add(did);
    }
    for (const [sid, pairs] of Array.from(bySample.entries()).sort((x, y) =>
      pyCmpStr(x[0], y[0]),
    )) {
      pairs.sort((a, c) => (a[0] !== c[0] ? a[0] - c[0] : pyCmpStr(a[1], c[1])));
      const pk = `locomo::${sid}`;
      partitions[pk] = pairs.map((p) => p[1]);
      partitionMeta[pk] = { scope_group: sid, sample_id: sid };
    }
    return {
      benchmark: b,
      isolationMode: "isolated_conversation",
      targetDocIds,
      partitions,
      partitionMeta,
    };
  }

  if (b.includes("longmemeval_v1") || b.includes("longmemeval_s")) {
    for (const q of queries) {
      const qid = String(q.query_id ?? "");
      if (options.scopeQueryIds && !options.scopeQueryIds.has(qid)) continue;
      const seenScoped = new Set<string>();
      const scoped: string[] = [];
      for (const rawDid of q.scoped_doc_ids ?? []) {
        const did = String(rawDid);
        if (docsById.has(did) && !seenScoped.has(did)) {
          seenScoped.add(did);
          scoped.push(did);
        }
      }
      if (scoped.length === 0) continue;
      scoped.sort((da, db) => {
        const isoA = parseSortableIsoDate(String(docsById.get(da)?.title ?? ""));
        const isoB = parseSortableIsoDate(String(docsById.get(db)?.title ?? ""));
        return isoA !== isoB ? pyCmpStr(isoA, isoB) : pyCmpStr(da, db);
      });
      const pk = `lme_v1::${qid}`;
      partitions[pk] = scoped;
      partitionMeta[pk] = {
        scope_group: qid,
        query_id: qid,
        question_time: String(q.question_time ?? ""),
      };
      for (const d of scoped) targetDocIds.add(d);
    }
    return {
      benchmark: b,
      isolationMode: "isolated_query_haystack",
      targetDocIds,
      partitions,
      partitionMeta,
    };
  }

  if (b.includes("memoryagentbench")) {
    const byRun = new Map<string, Array<[number, string]>>();
    for (const d of docs) {
      const did = String(d.doc_id);
      const m = /^(mab_(?:ar|cr|lru)_r\d+)__/.exec(did);
      if (!m) continue;
      const runId = m[1]!;
      if (options.scopeRuns && !options.scopeRuns.has(runId)) continue;
      const meta = d.native_metadata ?? {};
      const epIdx = Number(meta.episode_index ?? 0) || 0;
      const list = byRun.get(runId) ?? [];
      list.push([epIdx, did]);
      byRun.set(runId, list);
      targetDocIds.add(did);
    }
    for (const [runId, pairs] of Array.from(byRun.entries()).sort((x, y) =>
      pyCmpStr(x[0], y[0]),
    )) {
      pairs.sort((a, c) => (a[0] !== c[0] ? a[0] - c[0] : pyCmpStr(a[1], c[1])));
      const pk = `mab::${runId}`;
      partitions[pk] = pairs.map((p) => p[1]);
      partitionMeta[pk] = { scope_group: runId, run_id: runId };
    }
    return {
      benchmark: b,
      isolationMode: "isolated_episodic_run",
      targetDocIds,
      partitions,
      partitionMeta,
    };
  }

  if (b.includes("qasper")) {
    for (const d of docs) {
      const did = String(d.doc_id);
      const pk = `qasper::${did}`;
      partitions[pk] = [did];
      partitionMeta[pk] = { scope_group: did };
      targetDocIds.add(did);
    }
    return {
      benchmark: b,
      isolationMode: "isolated_document",
      targetDocIds,
      partitions,
      partitionMeta,
    };
  }

  if (b.includes("herb")) {
    const byProd = new Map<string, string[]>();
    for (const d of docs) {
      const did = String(d.doc_id);
      const meta = d.native_metadata ?? {};
      if (meta.source_type === "corpusmap_hub" || did.startsWith("herb_map/")) continue;
      if (meta.source_type === "urls") continue;
      const slashIdx = did.indexOf("/");
      const prod = String(meta.product ?? (slashIdx >= 0 ? did.slice(0, slashIdx) : "unknown"));
      if (options.scopeProducts && !options.scopeProducts.has(prod)) continue;
      const list = byProd.get(prod) ?? [];
      list.push(did);
      byProd.set(prod, list);
      targetDocIds.add(did);
    }
    for (const [prod, dids] of Array.from(byProd.entries()).sort((x, y) =>
      pyCmpStr(x[0], y[0]),
    )) {
      const pk = `herb::${prod}`;
      partitions[pk] = dids;
      partitionMeta[pk] = { scope_group: prod, product: prod };
    }
    return {
      benchmark: b,
      isolationMode: "shared_enterprise",
      targetDocIds,
      partitions,
      partitionMeta,
    };
  }

  let selected: Set<string>;
  if (options.scopeQueryIds && queries.length > 0) {
    const targetQueries = queries.filter((q) => options.scopeQueryIds!.has(String(q.query_id ?? "")));
    selected = bm25BlindQueryPool(docs, targetQueries, docsById, 15);
  } else {
    selected = new Set(docsById.keys());
  }

  const pk = `${b}::kb`;
  partitions[pk] = Array.from(selected).sort();
  partitionMeta[pk] = { scope_group: b };
  return {
    benchmark: b,
    isolationMode: "shared_kb",
    targetDocIds: selected,
    partitions,
    partitionMeta,
  };
}

export function formatNumberedLines(
  idx: LineByteIndex,
  startLine: number,
  endLine: number,
  skipNavBoilerplate = true,
): string {
  const out: string[] = [];
  const s = Math.max(1, startLine);
  const e = Math.min(idx.numLines, endLine);
  for (let lnNo = s; lnNo <= e; lnNo += 1) {
    let txt = idx.lines[lnNo - 1] ?? "";
    if (skipNavBoilerplate && BOILERPLATE_SKIP_LINE_RE.test(txt.trim())) continue;
    const txtCpLen = pyLen(txt);
    if (txtCpLen > 3500) {
      txt = `${pySlice(txt, 0, 3400)} ... [LINE_TRUNCATED_FOR_DISPLAY len=${txtCpLen}]`;
    }
    out.push(`L${lnNo}: ${txt}`);
  }
  return out.join("\n");
}

export function segmentDocLineRanges(
  idx: LineByteIndex,
  options: { isDialogue: boolean; maxChars?: number },
): Array<[number, number]> {
  const maxChars = options.maxChars ?? 8000;
  let totalChars = 0;
  for (const ln of idx.lines) totalChars += pyLen(ln) + 1;
  if (totalChars <= maxChars || idx.numLines <= 8) {
    return [[1, Math.max(1, idx.numLines)]];
  }

  const ranges: Array<[number, number]> = [];
  let curStart = 1;
  let curChars = 0;
  for (let i = 0; i < idx.lines.length; i += 1) {
    const lnNo = i + 1;
    const lnTxt = idx.lines[i]!;
    const lnStep = pyLen(lnTxt) + 1;
    const isBoundary =
      (!options.isDialogue && lnTxt.startsWith("## ") && curChars >= 1800) ||
      (options.isDialogue && TURN_LINE_RE.test(lnTxt) && curChars >= 3600) ||
      (curChars >= maxChars && curChars > 0);
    if (isBoundary && lnNo > curStart) {
      ranges.push([curStart, lnNo - 1]);
      curStart = lnNo;
      curChars = lnStep;
    } else {
      curChars += lnStep;
    }
  }
  if (curStart <= idx.numLines) {
    ranges.push([curStart, idx.numLines]);
  }
  return ranges;
}

export function buildSlidingWindows(options: {
  plan: PartitionPlan;
  docsById: ReadonlyMap<string, WikiCorpusDoc>;
  lineIndexes: ReadonlyMap<string, LineByteIndex>;
}): {
  windows: SlidingWindowUnit[];
  parsedFactCache: Record<string, ParsedFactCacheEntry>;
} {
  const { plan, docsById, lineIndexes } = options;
  const windows: SlidingWindowUnit[] = [];
  const parsedFactCache: Record<string, ParsedFactCacheEntry> = {};

  if (plan.benchmark === "herb") {
    for (const [pk, dids] of Object.entries(plan.partitions).sort((a, b) =>
      pyCmpStr(a[0], b[0]),
    )) {
      const prod = String(plan.partitionMeta[pk]?.scope_group ?? "");
      const slackGroups = new Map<string, Array<{ ch: string; db: string; did: string }>>();
      const nonSlack: string[] = [];

      for (const did of dids) {
        const d = docsById.get(did)!;
        const meta = d.native_metadata ?? {};
        if (meta.source_type === "slack") {
          const titleStr = String(d.title ?? did);
          const brIdx = titleStr.indexOf("]");
          const ch = (brIdx >= 0 ? titleStr.slice(brIdx + 1) : titleStr).trim();
          const mDt = /\/(\d{8})-/.exec(did);
          const db = mDt ? mDt[1]! : "00000000";
          const gKey = `${ch}\0${db}`;
          const arr = slackGroups.get(gKey) ?? [];
          arr.push({ ch, db, did });
          slackGroups.set(gKey, arr);
        } else {
          nonSlack.push(did);
        }
      }

      const sortedGroups = Array.from(slackGroups.values()).sort((a, b) => {
        if (a[0]!.ch !== b[0]!.ch) return pyCmpStr(a[0]!.ch, b[0]!.ch);
        return pyCmpStr(a[0]!.db, b[0]!.db);
      });

      const slackMsgText = (didM: string): string => {
        const dM = docsById.get(didM)!;
        const rawM = String(dM.raw_utf8_text ?? "");
        const lidxM = lineIndexes.get(didM)!;
        const linesM: string[] = [];
        for (let i = 0; i < lidxM.lines.length; i += 1) {
          const t = lidxM.lines[i]!;
          if (!BOILERPLATE_SKIP_LINE_RE.test(t.trim()) && !t.startsWith("# [")) {
            linesM.push(`L${i + 1}: ${t}`);
          }
        }
        const tsM = parseSortableIsoDate(rawM);
        return `[MSG doc_id=${didM} | iso=${tsM} | lines L1..L${lidxM.numLines}]\n${linesM.join("\n")}`;
      };

      for (const items of sortedGroups) {
        items.sort((a, b) => pyCmpStr(a.did, b.did));
        const { ch, db } = items[0]!;
        const orderedDids = items.map((x) => x.did);
        const batches: string[][] = [];
        let curB: string[] = [];
        let curC = 0;
        for (const did of orderedDids) {
          const txt = String(docsById.get(did)!.raw_utf8_text ?? "");
          const txtLen = pyLen(txt);
          if (curB.length > 0 && (curB.length >= 10 || curC + txtLen > 5200)) {
            batches.push(curB);
            curB = [did];
            curC = txtLen;
          } else {
            curB.push(did);
            curC += txtLen;
          }
        }
        if (curB.length > 0) batches.push(curB);

        for (let bIdx = 0; bIdx < batches.length; bIdx += 1) {
          const batchDids = batches[bIdx]!;
          const preDids = bIdx > 0 ? batches[bIdx - 1]!.slice(-2) : [];
          const lookDids = bIdx + 1 < batches.length ? batches[bIdx + 1]!.slice(0, 2) : [];
          const preTxt = pySlice(preDids.map(slackMsgText).join("\n\n"), 0, 700);
          const lookTxt = pySlice(lookDids.map(slackMsgText).join("\n\n"), 0, 700);
          const targetTxt = batchDids.map(slackMsgText).join("\n\n");
          const slices: DocSliceRef[] = batchDids.map((mdid) => {
            const dM = docsById.get(mdid)!;
            const lidxM = lineIndexes.get(mdid)!;
            return {
              docId: mdid,
              title: String(dM.title || mdid),
              startLine: 1,
              endLine: lidxM.numLines,
              startByte: 0,
              endByte: lidxM.totalBytes,
              anchorIso: parseSortableIsoDate(String(dM.raw_utf8_text ?? "")),
              sessionLabel: "",
            };
          });
          const fallbackIso = db.length === 8 ? `${db.slice(0, 4)}-${db.slice(4, 6)}-${db.slice(6, 8)}` : "0000-00-00";
          const anchor = parseSortableIsoDate(String(docsById.get(batchDids[0]!)!.raw_utf8_text ?? ""), fallbackIso);
          windows.push({
            unitId: `${pk}::slack::${slugify(ch)}_${db}_${bIdx}`,
            partitionKey: pk,
            scopeGroup: prod,
            benchmark: plan.benchmark,
            primaryDocId: batchDids[0]!,
            orderKey: [0, `${anchor}_${ch}`, bIdx],
            headerContext: `Product=${prod} | Channel=${ch} | Date=${db} | Messages=${batchDids.length}`,
            preContextText: preTxt,
            targetNumberedText: targetTxt,
            lookaheadText: lookTxt,
            docSlices: slices,
            defaultLineDocId: batchDids[0]!,
            defaultStartLine: 1,
            defaultEndLine: lineIndexes.get(batchDids[0]!)!.numLines,
            anchorIso: anchor,
            unitKind: "slack_thread",
          });
        }
      }

      for (const did of nonSlack) {
        const d = docsById.get(did)!;
        const lidx = lineIndexes.get(did)!;
        const meta = d.native_metadata ?? {};
        const st = String(meta.source_type ?? "doc");
        const anchor = parseSortableIsoDate(String(d.raw_utf8_text ?? ""));
        const ranges = segmentDocLineRanges(lidx, {
          isDialogue: st === "meeting_transcripts",
          maxChars: 8500,
        });
        for (let wIdx = 0; wIdx < ranges.length; wIdx += 1) {
          const [l1, l2] = ranges[wIdx]!;
          const preTxt =
            wIdx > 0
              ? pySlice(formatNumberedLines(lidx, ranges[wIdx - 1]![0], ranges[wIdx - 1]![1]), -650)
              : "";
          const lookTxt =
            wIdx + 1 < ranges.length
              ? pySlice(formatNumberedLines(lidx, ranges[wIdx + 1]![0], ranges[wIdx + 1]![1]), 0, 650)
              : "";
          const [sb, eb] = lidx.spanBytes(l1, l2);
          windows.push({
            unitId: `${pk}::doc::${did}::w${wIdx}`,
            partitionKey: pk,
            scopeGroup: prod,
            benchmark: plan.benchmark,
            primaryDocId: did,
            orderKey: [1, anchor + did, wIdx],
            headerContext: `Product=${prod} | SourceType=${st} | Doc=${did} | Title=${d.title ?? ""}`,
            preContextText: preTxt,
            targetNumberedText: formatNumberedLines(lidx, l1, l2),
            lookaheadText: lookTxt,
            docSlices: [
              {
                docId: did,
                title: String(d.title || did),
                startLine: l1,
                endLine: l2,
                startByte: sb,
                endByte: eb,
                anchorIso: anchor,
                sessionLabel: "",
              },
            ],
            defaultLineDocId: did,
            defaultStartLine: l1,
            defaultEndLine: l2,
            anchorIso: anchor,
            unitKind: "standard",
          });
        }
      }
    }
    return { windows, parsedFactCache };
  }

  for (const [pk, dids] of Object.entries(plan.partitions).sort((a, b) =>
    pyCmpStr(a[0], b[0]),
  )) {
    const sg = String(plan.partitionMeta[pk]?.scope_group ?? "");
    const isConvStream =
      plan.isolationMode === "isolated_conversation" ||
      plan.isolationMode === "isolated_query_haystack";
    let priorSessionTail = "";

    for (let seqIdx = 0; seqIdx < dids.length; seqIdx += 1) {
      const did = dids[seqIdx]!;
      const d = docsById.get(did)!;
      const lidx = lineIndexes.get(did)!;
      const meta = d.native_metadata ?? {};
      const docType = String(d.doc_type ?? "");
      const rawTxt = String(d.raw_utf8_text ?? "");

      if (
        plan.benchmark === "memoryagentbench" &&
        String(meta.source ?? "").includes("factconsolidation")
      ) {
        const parsedLines: Array<[number, string, string]> = [];
        for (let i = 0; i < lidx.lines.length; i += 1) {
          const mNf = NUMBERED_FACT_RE.exec(lidx.lines[i]!.trim());
          if (mNf) {
            parsedLines.push([i + 1, mNf[1]!, mNf[2]!.trim()]);
          }
        }
        const epIdx = Number(meta.episode_index ?? seqIdx) || seqIdx;
        parsedFactCache[did] = {
          kind: "factconsolidation",
          episode_index: epIdx,
          facts: parsedLines,
        };
        continue;
      }

      const anchor = parseSortableIsoDate(
        String(meta.session_date ?? d.title ?? pySlice(rawTxt, 0, 300)),
      );
      const isDialogue = docType === "AI_CONVERSATION" || did.toLowerCase().includes("session");
      const ranges = segmentDocLineRanges(lidx, { isDialogue, maxChars: 7500 });

      let nextDocHead = "";
      if (isConvStream && seqIdx + 1 < dids.length) {
        const ndid = dids[seqIdx + 1]!;
        const nlidx = lineIndexes.get(ndid)!;
        nextDocHead = `[Next Session ${ndid}]\n${pySlice(formatNumberedLines(nlidx, 1, Math.min(6, nlidx.numLines)), 0, 450)}`;
      }

      for (let wIdx = 0; wIdx < ranges.length; wIdx += 1) {
        const [l1, l2] = ranges[wIdx]!;
        let preTxt = "";
        if (wIdx > 0) {
          preTxt = pySlice(formatNumberedLines(lidx, ranges[wIdx - 1]![0], ranges[wIdx - 1]![1]), -650);
        } else if (isConvStream && priorSessionTail) {
          preTxt = priorSessionTail;
        }

        let lookTxt = "";
        if (wIdx + 1 < ranges.length) {
          lookTxt = pySlice(formatNumberedLines(lidx, ranges[wIdx + 1]![0], ranges[wIdx + 1]![1]), 0, 650);
        } else if (nextDocHead) {
          lookTxt = nextDocHead;
        }

        const [sb, eb] = lidx.spanBytes(l1, l2);
        const epOrd = Number(meta.episode_index ?? meta.session_num ?? seqIdx) || seqIdx;
        windows.push({
          unitId: `${pk}::${did}::w${wIdx}`,
          partitionKey: pk,
          scopeGroup: sg,
          benchmark: plan.benchmark,
          primaryDocId: did,
          orderKey: [epOrd, anchor + did, wIdx],
          headerContext: `Partition=${pk} | Doc=${did} | Title=${d.title ?? ""} | DateAnchor=${anchor}`,
          preContextText: preTxt,
          targetNumberedText: formatNumberedLines(lidx, l1, l2),
          lookaheadText: lookTxt,
          docSlices: [
            {
              docId: did,
              title: String(d.title || did),
              startLine: l1,
              endLine: l2,
              startByte: sb,
              endByte: eb,
              anchorIso: anchor,
              sessionLabel: String(d.title || did),
            },
          ],
          defaultLineDocId: did,
          defaultStartLine: l1,
          defaultEndLine: l2,
          anchorIso: anchor,
          unitKind: "standard",
        });
      }

      if (isConvStream) {
        priorSessionTail = `[Prev Session ${did} | Date=${anchor}]\n${pySlice(
          formatNumberedLines(lidx, Math.max(1, lidx.numLines - 6), lidx.numLines),
          -550,
        )}`;
      }
    }
  }

  return { windows, parsedFactCache };
}
