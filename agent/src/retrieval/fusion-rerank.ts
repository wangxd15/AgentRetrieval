/**
 * Retrieval Candidate Pooling, DPP Diversity, Wiki Bridging & JEV Pool Selection (`retrieval/fusion-rerank.ts`)
 */

import {
  CandAgg,
  roundNum,
  WIKI_SOURCE_PTR_RE,
} from "./query-utils.ts";
import { sag2Tokens } from "./sag2-analyzer.ts";
import {
  KWIC_STOPWORDS,
  parseLinkedDocIds,
  type SnapshotHandle,
} from "./snapshot-handle.ts";

export function buildChunkTokenSet(handle: SnapshotHandle, cord: number): Set<string> {
  const meta = handle.chunks[cord]!;
  const txt = `${meta.title} ${handle.readChunkText(meta).slice(0, 800)}`;
  return new Set(sag2Tokens(txt));
}

export function selectDocDiverseOrds(
  handle: SnapshotHandle,
  poolOrds: readonly number[],
  limit: number,
): number[] {
  if (limit <= 0 || poolOrds.length === 0) return [];
  const chosen: number[] = [];
  const chosenSet = new Set<number>();
  const seenDocs = new Set<string>();
  for (const cord of poolOrds) {
    if (chosen.length >= limit) break;
    const did = handle.chunks[cord]!.doc_id;
    if (!seenDocs.has(did)) {
      seenDocs.add(did);
      chosen.push(cord);
      chosenSet.add(cord);
    }
  }
  if (chosen.length < limit) {
    for (const cord of poolOrds) {
      if (chosen.length >= limit) break;
      if (!chosenSet.has(cord)) {
        chosen.push(cord);
        chosenSet.add(cord);
      }
    }
  }
  return chosen;
}

export function rankDpp(
  handle: SnapshotHandle,
  poolOrds: readonly number[],
  params: {
    protectedHead: readonly number[];
    relScores: Map<number, number>;
    aggByOrd: Map<number, CandAgg>;
    topK: number;
  },
): number[] {
  const effHead =
    params.protectedHead.length > 0
      ? selectDocDiverseOrds(
          handle,
          params.protectedHead,
          Math.min(params.topK, params.protectedHead.length),
        )
      : [];
  const protectedSet = new Set(effHead);
  const remK = Math.max(0, params.topK - effHead.length);
  const docCounts = new Map<string, number>();
  const selectedTokens: Set<string>[] = [];

  for (const cord of effHead) {
    const did = handle.chunks[cord]!.doc_id;
    docCounts.set(did, (docCounts.get(did) ?? 0) + 1);
    selectedTokens.push(buildChunkTokenSet(handle, cord));
  }

  const candidates = poolOrds
    .filter((c) => !protectedSet.has(c))
    .sort((a, b) => {
      const ra = params.relScores.get(a) ?? 0.0;
      const rb = params.relScores.get(b) ?? 0.0;
      if (rb !== ra) return rb - ra;
      const rrfA = params.aggByOrd.get(a)!.rrfScore;
      const rrfB = params.aggByOrd.get(b)!.rrfScore;
      if (rrfB !== rrfA) return rrfB - rrfA;
      return a - b;
    })
    .slice(0, Math.max(60, params.topK * 5));

  const tokCache = new Map<number, Set<string>>();
  const tokLen = new Map<number, number>();
  for (const c of candidates) {
    const ts = buildChunkTokenSet(handle, c);
    tokCache.set(c, ts);
    tokLen.set(c, ts.size);
  }

  let headDiverseSlots = 0;
  if (params.protectedHead.length === 0) {
    const strongDocs = new Set<string>();
    for (const c of candidates) {
      if ((params.relScores.get(c) ?? 0.0) >= 0.25) {
        strongDocs.add(handle.chunks[c]!.doc_id);
      }
    }
    headDiverseSlots = Math.min(4, params.topK, strongDocs.size);
  }

  const maxJaccByCord = new Map<number, number>();
  for (const cord of candidates) {
    const cToks = tokCache.get(cord)!;
    const cLen = tokLen.get(cord)!;
    let maxJacc = 0.0;
    if (cToks.size > 0) {
      for (const sToks of selectedTokens) {
        if (sToks.size === 0) continue;
        let inter = 0;
        for (const t of cToks) {
          if (sToks.has(t)) inter++;
        }
        if (inter > 0) {
          const jacc = inter / (cLen + sToks.size - inter);
          if (jacc > maxJacc) maxJacc = jacc;
        }
      }
    }
    maxJaccByCord.set(cord, maxJacc);
  }

  const chosen: number[] = [];
  const remaining = [...candidates];
  for (let step = 0; step < remK; step++) {
    if (remaining.length === 0) break;
    let bestC: number | null = null;
    let bestUtil = -Infinity;
    let bestRrf = -Infinity;
    let bestNegCord = -Infinity;

    for (const cord of remaining) {
      const did = handle.chunks[cord]!.doc_id;
      const cnt = docCounts.get(did) ?? 0;
      let docPenalty: number;
      if (cnt === 0) {
        docPenalty = 1.0;
      } else if (params.protectedHead.length === 0 && chosen.length < headDiverseSlots) {
        docPenalty = 0.42 ** cnt;
      } else if (params.protectedHead.length === 0 && cnt === 1) {
        docPenalty = 0.75;
      } else {
        docPenalty = 0.2 ** cnt;
      }
      const maxJacc = maxJaccByCord.get(cord)!;
      const util = (params.relScores.get(cord) ?? 0.0) * docPenalty * (1.0 - 0.15 * maxJacc);
      const rrf = params.aggByOrd.get(cord)!.rrfScore;
      const negCord = -cord;

      if (
        bestC === null ||
        util > bestUtil ||
        (util === bestUtil && (rrf > bestRrf || (rrf === bestRrf && negCord > bestNegCord)))
      ) {
        bestC = cord;
        bestUtil = util;
        bestRrf = rrf;
        bestNegCord = negCord;
      }
    }

    if (bestC === null) break;
    chosen.push(bestC);
    const rmIdx = remaining.indexOf(bestC);
    if (rmIdx >= 0) remaining.splice(rmIdx, 1);

    const bestDid = handle.chunks[bestC]!.doc_id;
    docCounts.set(bestDid, (docCounts.get(bestDid) ?? 0) + 1);
    const bestToks = tokCache.get(bestC)!;
    if (bestToks.size > 0) {
      const bestLen = tokLen.get(bestC)!;
      for (const cord of remaining) {
        const cToks = tokCache.get(cord)!;
        if (cToks.size === 0) continue;
        let inter = 0;
        for (const t of cToks) {
          if (bestToks.has(t)) inter++;
        }
        if (inter > 0) {
          const jacc = inter / (tokLen.get(cord)! + bestLen - inter);
          if (jacc > maxJaccByCord.get(cord)!) {
            maxJaccByCord.set(cord, jacc);
          }
        }
      }
    }
  }

  return [...effHead, ...chosen].slice(0, params.topK);
}

export function poolPrimaryOrdsFromWikiCands(
  handle: SnapshotHandle,
  params: {
    wikiCands: readonly number[];
    existingOrds: readonly number[];
    aggByOrd: Map<number, CandAgg>;
    maxLexForWiki: number;
    origQuery: string;
    qiJoined: string;
    allowedChunkOrds: Set<number> | null;
    maxPooled?: number;
  },
): number[] {
  const maxPooled = params.maxPooled ?? 12;
  if (params.wikiCands.length === 0 || params.maxLexForWiki <= 0.0) return [];
  const qFull = `${params.origQuery} ${params.qiJoined}`.trim();
  const qLow = qFull.toLowerCase();
  const qToks = new Set(sag2Tokens(qFull));

  const mentionedHerbProds = new Set<string>();
  for (const did of handle.docs.keys()) {
    if (did.startsWith("herb_map/")) {
      const prod = did.slice("herb_map/".length);
      if (qLow.includes(prod.toLowerCase())) mentionedHerbProds.add(prod);
    }
  }
  const prodLows = new Set(Array.from(mentionedHerbProds).map((p) => p.toLowerCase()));
  const qInfoToks = new Set(
    Array.from(qToks).filter(
      (t) => t.length >= 3 && !KWIC_STOPWORDS.has(t) && !prodLows.has(t),
    ),
  );
  const existingHead = new Set(params.existingOrds.slice(0, 10));
  const pooledOrds: number[] = [];
  const seenPooled = new Set<number>();

  const docQueryRelevanceKey = (did: string): [number, number, number] | null => {
    const dmeta = handle.docs.get(did);
    if (!dmeta || dmeta.chunk_ords.length === 0) return null;
    const docToks = new Set(sag2Tokens(dmeta.title));
    for (const c of dmeta.chunk_ords.slice(0, 3)) {
      for (const t of handle.getChunkTokens(c)) docToks.add(t);
    }
    let ov = 0;
    for (const t of qInfoToks) {
      if (docToks.has(t)) ov++;
    }
    let inR0 = 0.0;
    for (const c of dmeta.chunk_ords) {
      const a = params.aggByOrd.get(c);
      if (a && a.rrfScore > inR0) inR0 = a.rrfScore;
    }
    const dnm = dmeta.native_metadata;
    const tmsgIdx = Number.parseInt(String(dnm.thread_msg_index ?? 0), 10) || 0;
    const c0 = handle.chunks[dmeta.chunk_ords[0]!]!;
    const isSubstantiveReply =
      dnm.source_type === "slack" && tmsgIdx > 0 && c0.end_byte - c0.start_byte >= 180 ? 1 : 0;
    return [-ov, -isSubstantiveReply, -inR0];
  };

  const rankLinkedDocs = (linkedIds: string[], limitDocs: number): string[] => {
    if (linkedIds.length <= 2 || qInfoToks.size === 0) return linkedIds.slice(0, limitDocs);
    const scored: Array<[number, number, number, number, string]> = [];
    linkedIds.slice(0, 24).forEach((lid, idx) => {
      const rk = docQueryRelevanceKey(lid);
      if (rk !== null) scored.push([rk[0], rk[1], rk[2], idx, lid]);
    });
    if (scored.length === 0) return linkedIds.slice(0, limitDocs);
    scored.sort((a, b) => {
      for (let i = 0; i < 4; i++) {
        if (a[i]! !== b[i]!) return (a[i] as number) - (b[i] as number);
      }
      return a[4] < b[4] ? -1 : a[4] > b[4] ? 1 : 0;
    });
    return scored.slice(0, limitDocs).map((x) => x[4]);
  };

  const rankCitedSpans = (rawText: string, limitSpans: number): Array<[string, number, number]> => {
    const dedup: Array<[string, number, number]> = [];
    const seenSpans = new Set<string>();
    for (const m of rawText.matchAll(WIKI_SOURCE_PTR_RE)) {
      const srcDid = m[1]!.trim();
      if (!srcDid) continue;
      if (
        mentionedHerbProds.size > 0 &&
        !Array.from(mentionedHerbProds).some((p) => srcDid.startsWith(`${p}/`))
      ) {
        continue;
      }
      const sb = Number.parseInt(m[2]!, 10);
      const eb = Number.parseInt(m[3]!, 10);
      const spanKey = `${srcDid}\0${sb}\0${eb}`;
      if (seenSpans.has(spanKey)) continue;
      seenSpans.add(spanKey);
      dedup.push([srcDid, sb, eb]);
    }
    if (dedup.length <= 1 || qInfoToks.size === 0) return dedup.slice(0, limitSpans);
    const scoredSpans: Array<[number, number, number, number, [string, number, number]]> = [];
    dedup.forEach(([srcDid, sb, eb], idx) => {
      const dmeta = handle.docs.get(srcDid);
      if (!dmeta || dmeta.chunk_ords.length === 0) return;
      let chunkOv = 0;
      for (const c of dmeta.chunk_ords) {
        const ch = handle.chunks[c]!;
        if (ch.start_byte < eb && ch.end_byte > sb) {
          const cToks = new Set(handle.getChunkTokens(c));
          let ov = 0;
          for (const t of qInfoToks) {
            if (cToks.has(t)) ov++;
          }
          if (ov > chunkOv) chunkOv = ov;
        }
      }
      const bk = docQueryRelevanceKey(srcDid);
      if (!bk) return;
      const combinedOv = -(chunkOv * 2 + -bk[0]);
      scoredSpans.push([combinedOv, bk[1], bk[2], idx, [srcDid, sb, eb]]);
    });
    if (scoredSpans.length === 0) return dedup.slice(0, limitSpans);
    scoredSpans.sort((a, b) => {
      for (let i = 0; i < 4; i++) {
        if (a[i]! !== b[i]!) return (a[i] as number) - (b[i] as number);
      }
      return 0;
    });
    return scoredSpans.slice(0, limitSpans).map((x) => x[4]);
  };

  const pickChunksForDoc = (did: string, startB = 0, endB = 0): number[] => {
    const dmeta = handle.docs.get(did);
    if (!dmeta || dmeta.chunk_ords.length === 0) return [];
    const permitted = dmeta.chunk_ords.filter(
      (c) =>
        !handle.isWikiCardOrd(c) &&
        (params.allowedChunkOrds === null || params.allowedChunkOrds.has(c)),
    );
    if (permitted.length === 0) return [];
    if (endB > startB) {
      const overlaps: Array<[number, number]> = [];
      for (const c of permitted) {
        const ch = handle.chunks[c]!;
        if (ch.start_byte < endB && ch.end_byte > startB) {
          overlaps.push([Math.min(ch.end_byte, endB) - Math.max(ch.start_byte, startB), c]);
        }
      }
      if (overlaps.length > 0) {
        overlaps.sort((a, b) => (b[0] !== a[0] ? b[0] - a[0] : a[1] - b[1]));
        return overlaps.slice(0, 2).map((x) => x[1]);
      }
    }
    const inAgg = permitted.filter((c) => params.aggByOrd.has(c));
    if (inAgg.length > 0) {
      inAgg.sort((a, b) => {
        const aa = params.aggByOrd.get(a)!;
        const ab = params.aggByOrd.get(b)!;
        if (ab.rrfScore !== aa.rrfScore) return ab.rrfScore - aa.rrfScore;
        if (ab.bestScore !== aa.bestScore) return ab.bestScore - aa.bestScore;
        return a - b;
      });
      return [inAgg[0]!];
    }
    if (qToks.size > 0 && permitted.length > 1) {
      let bestC = permitted[0]!;
      let bestOv = -1;
      for (const c of permitted.slice(0, 24)) {
        const unionToks = new Set([
          ...sag2Tokens(handle.chunks[c]!.heading_path),
          ...handle.getChunkTokens(c),
        ]);
        let ov = 0;
        for (const t of qToks) {
          if (unionToks.has(t)) ov++;
        }
        if (ov > bestOv) {
          bestOv = ov;
          bestC = c;
        }
      }
      return [bestC];
    }
    return [permitted[0]!];
  };

  const allowedWikiTypes = new Set([
    "episodic_section",
    "entity_evolution",
    "homonym_disambiguation",
    "issue_directory",
  ]);
  let inspected = 0;
  for (const wcord of params.wikiCands) {
    if (inspected >= 8 || pooledOrds.length >= maxPooled) break;
    const wagg = params.aggByOrd.get(wcord)!;
    const wLex = wagg.bestScore;
    if (wLex < 2.0 || wLex / params.maxLexForWiki < 0.32) continue;
    const wdid = handle.chunks[wcord]!.doc_id;
    const wdoc = handle.docs.get(wdid);
    const wnm = wdoc ? wdoc.native_metadata : {};
    const wtype = String(wnm.wiki_card_type ?? "");
    if (!allowedWikiTypes.has(wtype)) continue;
    inspected++;

    const targetCords: number[] = [];
    if (wtype === "episodic_section") {
      const tgtDid = String(wnm.target_doc_id ?? "");
      const tStart = Number.parseInt(String(wnm.target_start_byte ?? 0), 10) || 0;
      const tEnd = Number.parseInt(String(wnm.target_end_byte ?? 0), 10) || 0;
      const linked = parseLinkedDocIds(wnm);
      let allMembers = Array.from(new Set([...(tgtDid ? [tgtDid] : []), ...linked]));
      if (mentionedHerbProds.size > 0 && allMembers.length > 0) {
        allMembers = allMembers.filter((lid) =>
          Array.from(mentionedHerbProds).some((p) => lid.startsWith(`${p}/`)),
        );
      }
      if (allMembers.length > 1) {
        for (const lid of rankLinkedDocs(allMembers, 4)) {
          targetCords.push(...pickChunksForDoc(lid));
        }
      } else if (allMembers.length > 0 && tgtDid && allMembers[0] === tgtDid) {
        targetCords.push(...pickChunksForDoc(tgtDid, tStart, tEnd));
      } else if (allMembers.length > 0) {
        targetCords.push(...pickChunksForDoc(allMembers[0]!));
      }
    } else {
      let linked = parseLinkedDocIds(wnm);
      if (mentionedHerbProds.size > 0 && linked.length > 0) {
        linked = linked.filter((lid) =>
          Array.from(mentionedHerbProds).some((p) => lid.startsWith(`${p}/`)),
        );
      }
      const wRawTxt =
        wdoc && wdoc.chunk_ords.length > 0
          ? wdoc.chunk_ords.map((c) => handle.readChunkText(handle.chunks[c]!)).join("\n")
          : handle.readChunkText(handle.chunks[wcord]!);
      for (const [srcDid, sb, eb] of rankCitedSpans(wRawTxt, 6)) {
        targetCords.push(...pickChunksForDoc(srcDid, sb, eb));
      }
      for (const lid of rankLinkedDocs(linked, 5)) {
        targetCords.push(...pickChunksForDoc(lid));
      }
    }

    for (const pcord of targetCords) {
      if (
        existingHead.has(pcord) ||
        seenPooled.has(pcord) ||
        handle.isWikiCardOrd(pcord) ||
        (params.allowedChunkOrds !== null && !params.allowedChunkOrds.has(pcord))
      ) {
        continue;
      }
      seenPooled.add(pcord);
      const existing = params.aggByOrd.get(pcord);
      if (!existing) {
        const pagg = new CandAgg(pcord);
        pagg.bestScore = roundNum(0.65 * wLex, 4);
        pagg.bestTier = wagg.bestTier;
        pagg.matchedConditionId = wagg.matchedConditionId;
        pagg.qiIds = [...wagg.qiIds];
        pagg.anchors = [...wagg.anchors];
        pagg.layer2Hits = Math.max(1, wagg.layer2Hits);
        pagg.rrfScore = 0.55 * wagg.rrfScore;
        params.aggByOrd.set(pcord, pagg);
      } else {
        existing.layer2Hits = Math.max(1, existing.layer2Hits);
        existing.rrfScore = Math.max(existing.rrfScore, 0.55 * wagg.rrfScore);
      }
      pooledOrds.push(pcord);
      if (pooledOrds.length >= maxPooled) break;
    }
  }
  return pooledOrds;
}

export function protectTopExactLexicalBridges(
  handle: SnapshotHandle,
  params: {
    finalOrds: number[];
    r0SourcePool: number[];
    admittedPool: number[];
    allJevScores: Map<number, number>;
    relScores: Map<number, number>;
    aggByOrd: Map<number, CandAgg>;
    maxPoolLex: number;
    topK: number;
    isMockJev: boolean;
    applyScoreThreshold: boolean;
  },
): number[] {
  if (params.maxPoolLex <= 0.0 || params.finalOrds.length === 0) return params.finalOrds;
  const strongJevCnt = params.finalOrds
    .slice(0, 4)
    .filter((c) => (params.allJevScores.get(c) ?? 0.0) >= 0.35).length;

  let minNorm: number;
  let maxRescue: number;
  let topGuardN: number;
  let basePos: number;
  if (params.isMockJev) {
    if (strongJevCnt >= 3) return params.finalOrds;
    minNorm = 0.85;
    maxRescue = 1;
    topGuardN = 5;
    basePos = 3;
  } else {
    if (strongJevCnt >= 3 && params.applyScoreThreshold) return params.finalOrds;
    minNorm = 0.8;
    maxRescue = 2;
    topGuardN = 6;
    basePos = strongJevCnt < 3 ? 3 : 4;
  }

  const admittedSet = new Set(params.admittedPool);
  let topSet = new Set(params.finalOrds.slice(0, topGuardN));
  let topDocs = new Set(
    params.finalOrds.slice(0, topGuardN).map((c) => handle.chunks[c]!.doc_id),
  );
  const bridgeCands = params.r0SourcePool
    .slice(0, 6)
    .filter(
      (c) =>
        admittedSet.has(c) &&
        !handle.isWikiCardOrd(c) &&
        params.aggByOrd.get(c)!.bestScore / params.maxPoolLex >= minNorm,
    )
    .sort((a, b) => {
      const ba = params.aggByOrd.get(a)!.bestScore;
      const bb = params.aggByOrd.get(b)!.bestScore;
      if (bb !== ba) return bb - ba;
      const ra = params.relScores.get(a) ?? 0.0;
      const rb = params.relScores.get(b) ?? 0.0;
      if (rb !== ra) return rb - ra;
      return a - b;
    });

  let out = [...params.finalOrds];
  let rescued = 0;
  for (const bc of bridgeCands) {
    if (rescued >= maxRescue) break;
    const bdoc = handle.chunks[bc]!.doc_id;
    if (!topSet.has(bc) && !topDocs.has(bdoc)) {
      const withoutBc = out.filter((c) => c !== bc);
      const insPos = Math.min(basePos + rescued, withoutBc.length);
      out = [...withoutBc.slice(0, insPos), bc, ...withoutBc.slice(insPos)].slice(
        0,
        params.topK,
      );
      topSet = new Set(out.slice(0, topGuardN));
      topDocs = new Set(out.slice(0, topGuardN).map((c) => handle.chunks[c]!.doc_id));
      rescued++;
    }
  }
  return out;
}

export function selectLargeScaleJevPool(
  handle: SnapshotHandle,
  primaryPool: readonly number[],
  protectedOrds: readonly number[],
  params: {
    bm25Ords: readonly number[];
    sparseOrds: readonly number[];
    l2Ords: readonly number[];
    limit: number;
  },
): { selected: number[]; filteredCount: number } {
  if (params.limit <= 0 || primaryPool.length === 0) return { selected: [], filteredCount: 0 };
  const poolSet = new Set(primaryPool);
  const nChunks = handle.chunks.length;
  const selected: number[] = [];
  const selectedSet = new Set<number>();
  const seenDocs = new Set<string>();

  const addOrd = (cord: number): boolean => {
    if (
      selected.length >= params.limit ||
      selectedSet.has(cord) ||
      !poolSet.has(cord) ||
      cord < 0 ||
      cord >= nChunks
    ) {
      return false;
    }
    selectedSet.add(cord);
    selected.push(cord);
    seenDocs.add(handle.chunks[cord]!.doc_id);
    return true;
  };

  const addUniqueDocs = (cands: readonly number[], maxAdd: number): void => {
    let added = 0;
    for (const cord of cands) {
      if (selected.length >= params.limit || added >= maxAdd) break;
      if (selectedSet.has(cord) || !poolSet.has(cord) || cord < 0 || cord >= nChunks) continue;
      const did = handle.chunks[cord]!.doc_id;
      if (seenDocs.has(did)) continue;
      if (addOrd(cord)) added++;
    }
  };

  for (const cord of protectedOrds) {
    if (selected.length >= params.limit) break;
    addOrd(cord);
  }
  addUniqueDocs(params.sparseOrds, 16);
  addUniqueDocs(params.bm25Ords, 16);
  addUniqueDocs(params.l2Ords, 8);
  addUniqueDocs(primaryPool, params.limit - selected.length);

  for (const cord of primaryPool) {
    if (selected.length >= params.limit) break;
    addOrd(cord);
  }

  const poolPrefix = primaryPool.slice(0, params.limit);
  const filteredCount = poolPrefix.filter((c) => !selectedSet.has(c)).length;
  return { selected: selected.slice(0, params.limit), filteredCount: Math.max(0, filteredCount) };
}
