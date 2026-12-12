/**
 * SAG2 Multi-Hop Expansion & Round-1 Fusion Retriever (`retrieval/sag2-hop-retriever.ts`)
 */

import type { ZvecHit } from "./arspinv-index.ts";
import { hasSparseIndex } from "./channels.ts";
import { rankDpp, selectDocDiverseOrds } from "./fusion-rerank.ts";
import {
  buildZvecOrdFilter,
  CandAgg,
  HEX_ID_FULL_RE,
  HEX_ID_RE,
  JEV_FUSION_OFFSET,
  JEV_PER_PHRASE_CANDIDATE_LIMIT,
  JEV_PHRASE_CANDIDATE_LIMIT,
  JEV_POOL,
  JEV_PROTECTED,
  JEV_RANKING_TERM_LIMIT,
  JEV_SEED_K,
  JEV_TERM_LIMIT,
  MAX_TOPK,
  RM3_OPAQUE_ID_FULL_RE,
  RM3_OPAQUE_ID_RE,
} from "./query-utils.ts";
import { titleCandidateDocIds } from "./rg-adapter.ts";
import {
  containsPhrase,
  runExpandTerms,
  sag2Tokens,
  type ExpansionSeedInput,
} from "./sag2-analyzer.ts";
import {
  filterSag2ExpandedTermsPostExtraction,
  filterSag2ExpandedTermsWithLlm,
  SAG2_CANDIDATE_POOL_LIMIT,
  type Sag2LlmFilterConfig,
} from "./sag2-filter.ts";
import {
  bodyCandidatesSmall,
  dfBodyMap,
  readTermStatsMeta,
  sqlPhraseBodyCandidates,
  sqlPhraseBodyCountCapped,
  type SnapshotHandle,
} from "./snapshot-handle.ts";

export type Sag2ChannelQueryFn = (
  handle: SnapshotHandle,
  params: {
    profile: string;
    queryText: string;
    strictnessTier: string;
    allowedChunkOrds: Set<number> | null;
    allowedZvecFilter: string | null;
    topk: number;
  },
) => Promise<ZvecHit[]>;

export interface Sag2HopDeps {
  queryChannel: Sag2ChannelQueryFn;
  sag2FilterConfig: Sag2LlmFilterConfig | null;
  defaultEnableSag2PostClean: boolean;
}

export async function expandAndRetrieveHop(
  handle: SnapshotHandle,
  params: {
    origQuery: string;
    seedOrds: number[];
    seedScores: Map<number, number>;
    seenOrds: Set<number>;
    useSparse: boolean;
    allowedChunkOrds: Set<number> | null;
    allowedZvecFilter: string | null;
    aggByOrd: Map<number, CandAgg>;
    r1Depth: number;
    cleanSag2Expansion?: boolean;
  },
  deps: Sag2HopDeps,
): Promise<{
  expandedTerms: string[];
  hopSortedOrds: number[];
  hopBestHits: Map<number, number>;
}> {
  const { origQuery, seedOrds, seedScores, seenOrds, aggByOrd, r1Depth } = params;
  if (seedOrds.length === 0 || !origQuery) {
    return { expandedTerms: [], hopSortedOrds: [], hopBestHits: new Map() };
  }

  const seeds: ExpansionSeedInput[] = seedOrds.map((cord) => {
    const meta = handle.chunks[cord]!;
    const agg = aggByOrd.get(cord)!;
    const sc = seedScores.get(cord) ?? Math.max(agg.rrfScore, agg.bestScore, 1e-6);
    return {
      chunk_id: meta.chunk_id,
      body: handle.readChunkText(meta),
      score: sc,
    };
  });

  const tsConn = handle.openTermStats();
  const perPhraseLimit =
    handle.chunks.length > 20_000 ? 250 : JEV_PER_PHRASE_CANDIDATE_LIMIT;

  let fallbackDf: Record<string, number> | null = null;
  const ensureFallbackDf = (): Record<string, number> => {
    if (fallbackDf !== null) return fallbackDf;
    const counts: Record<string, number> = {};
    for (const meta of handle.chunks) {
      const toks = new Set(sag2Tokens(handle.readChunkText(meta)));
      for (const t of toks) {
        counts[t] = (counts[t] ?? 0) + 1;
      }
    }
    fallbackDf = counts;
    return fallbackDf;
  };

  const makeExpandDeps = (disablePhrases: boolean) => ({
    nChunks: tsConn
      ? Number(readTermStatsMeta(tsConn).n_chunks ?? handle.chunks.length)
      : handle.chunks.length,
    analyze: (txt: string) => sag2Tokens(txt),
    termDf: (terms: string[]) => {
      if (tsConn) return dfBodyMap(tsConn, terms);
      const fb = ensureFallbackDf();
      const out: Record<string, number> = {};
      for (const t of terms) out[t] = fb[t] ?? 0;
      return out;
    },
    phraseDf: (phrases: string[][], maxCandidateChunks: number | null) => {
      if (disablePhrases) {
        return { ok: true as const, df: phrases.map(() => 0) };
      }
      if (tsConn) {
        let limitCap = maxCandidateChunks;
        if (
          handle.chunks.length > 20_000 &&
          limitCap !== null &&
          limitCap >= JEV_PHRASE_CANDIDATE_LIMIT
        ) {
          limitCap = Math.max(limitCap, 4_000);
        } else if (handle.chunks.length > 20_000 && limitCap === null) {
          limitCap = 4_000;
        }
        const candidates = new Map<number, string[][]>();
        if (handle.chunks.length > 20_000) {
          const allPhToks = Array.from(new Set(phrases.flat()));
          const phDfMap = allPhToks.length > 0 ? dfBodyMap(tsConn, allPhToks) : {};
          const phCandsMap = phrases.map((ph) => sqlPhraseBodyCandidates(tsConn, ph, phDfMap));
          if (limitCap !== null) {
            const unionSet = new Set<number>();
            for (const ords of phCandsMap) {
              for (const o of ords) unionSet.add(o);
            }
            if (unionSet.size > limitCap) {
              return { ok: false as const, errorCode: "budget_exhausted" };
            }
          }
          phrases.forEach((ph, idx) => {
            for (const ord of phCandsMap[idx]!) {
              let list = candidates.get(ord);
              if (!list) {
                list = [];
                candidates.set(ord, list);
              }
              list.push(ph);
            }
          });
        } else {
          const phCandsMap = phrases.map((ph) => bodyCandidatesSmall(tsConn, ph));
          if (limitCap !== null) {
            const unionSet = new Set<number>();
            for (const ords of phCandsMap) {
              for (const o of ords) unionSet.add(o);
            }
            if (unionSet.size > limitCap) {
              return { ok: false as const, errorCode: "budget_exhausted" };
            }
          }
          phrases.forEach((ph, idx) => {
            for (const ord of phCandsMap[idx]!) {
              let list = candidates.get(ord);
              if (!list) {
                list = [];
                candidates.set(ord, list);
              }
              list.push(ph);
            }
          });
        }
        const counts = new Map<string, number>();
        for (const ph of phrases) counts.set(ph.join(" "), 0);
        for (const [candOrd, candPhrases] of candidates.entries()) {
          if (candOrd >= 0 && candOrd < handle.chunks.length) {
            const stream = handle.getChunkTokens(candOrd);
            for (const ph of candPhrases) {
              if (containsPhrase(stream, ph)) {
                const key = ph.join(" ");
                counts.set(key, (counts.get(key) ?? 0) + 1);
              }
            }
          }
        }
        return {
          ok: true as const,
          df: phrases.map((ph) => counts.get(ph.join(" ")) ?? 0),
        };
      }
      const counts = new Map<string, number>();
      for (const ph of phrases) counts.set(ph.join(" "), 0);
      for (let cord = 0; cord < handle.chunks.length; cord++) {
        const stream = handle.getChunkTokens(cord);
        for (const ph of phrases) {
          if (containsPhrase(stream, ph)) {
            const key = ph.join(" ");
            counts.set(key, (counts.get(key) ?? 0) + 1);
          }
        }
      }
      return {
        ok: true as const,
        df: phrases.map((ph) => counts.get(ph.join(" ")) ?? 0),
      };
    },
    maxCandidatesPerPhrase: disablePhrases ? 0 : perPhraseLimit,
    phraseCandidateCounts: (phraseStrs: Set<string>) => {
      if (disablePhrases) {
        const out: Record<string, number> = {};
        for (const p of phraseStrs) out[p] = 0;
        return out;
      }
      if (!tsConn) {
        const out: Record<string, number> = {};
        for (const p of phraseStrs) out[p] = 1;
        return out;
      }
      const counts: Record<string, number> = {};
      if (handle.chunks.length > 20_000) {
        const tokMap = new Map<string, string[]>();
        const allToks = new Set<string>();
        for (const pStr of phraseStrs) {
          const toks = sag2Tokens(pStr);
          tokMap.set(pStr, toks);
          if (toks.length >= 2) {
            for (const t of toks) allToks.add(t);
          }
        }
        const dfMap = allToks.size > 0 ? dfBodyMap(tsConn, Array.from(allToks)) : {};
        for (const [pStr, toks] of tokMap.entries()) {
          counts[pStr] =
            toks.length < 2
              ? 0
              : sqlPhraseBodyCountCapped(tsConn, toks, perPhraseLimit, dfMap);
        }
      } else {
        for (const pStr of phraseStrs) {
          const toks = sag2Tokens(pStr);
          counts[pStr] = toks.length < 2 ? 0 : bodyCandidatesSmall(tsConn, toks).length;
        }
      }
      return counts;
    },
  });

  const usePostClean = Boolean(params.cleanSag2Expansion || deps.defaultEnableSag2PostClean);
  const useLlmFilter = Boolean(deps.sag2FilterConfig);
  const expandPoolLimit =
    usePostClean || useLlmFilter ? Math.max(JEV_TERM_LIMIT, SAG2_CANDIDATE_POOL_LIMIT) : JEV_TERM_LIMIT;
  let expandRes = runExpandTerms(
    {
      question: origQuery,
      seeds,
      limit: expandPoolLimit,
      maxCandidateChunks: JEV_PHRASE_CANDIDATE_LIMIT,
    },
    makeExpandDeps(false),
  );
  if (!expandRes.ok && expandRes.errorCode === "budget_exhausted") {
    expandRes = runExpandTerms(
      {
        question: origQuery,
        seeds,
        limit: expandPoolLimit,
        maxCandidateChunks: null,
      },
      makeExpandDeps(true),
    );
  }

  const validRawExpanded = (expandRes.ok ? expandRes.terms : []).filter((t) => {
    HEX_ID_RE.lastIndex = 0;
    if (HEX_ID_RE.test(t.term)) return false;
    if (RM3_OPAQUE_ID_RE.test(t.term)) return false;
    const low = t.term.toLowerCase();
    return low !== "wiki" && low !== "msgs" && low !== "refs";
  });
  const cleanExpandedPool =
    usePostClean || useLlmFilter
      ? filterSag2ExpandedTermsPostExtraction(validRawExpanded, expandPoolLimit)
      : validRawExpanded;
  let expandedObjs = cleanExpandedPool.slice(0, JEV_TERM_LIMIT);
  if (deps.sag2FilterConfig && cleanExpandedPool.length > 0) {
    const llmPicked = await filterSag2ExpandedTermsWithLlm({
      question: origQuery,
      candidates: cleanExpandedPool,
      config: deps.sag2FilterConfig,
    });
    if (llmPicked && llmPicked.length >= 3) {
      expandedObjs = llmPicked;
    }
  }
  const expandedTerms = expandedObjs.map((t) => t.term);
  if (expandedObjs.length === 0) {
    return { expandedTerms: [], hopSortedOrds: [], hopBestHits: new Map() };
  }
  if (params.allowedChunkOrds !== null && params.allowedChunkOrds.size === 0) {
    return { expandedTerms, hopSortedOrds: [], hopBestHits: new Map() };
  }

  const cleanedOrigForRank = origQuery.replace(HEX_ID_RE, " ").trim();
  const rankingTokens = Array.from(
    new Set([
      ...sag2Tokens(cleanedOrigForRank),
      ...expandedObjs
        .flatMap((t) => t.tokens)
        .filter((tok) => !HEX_ID_FULL_RE.test(tok) && !RM3_OPAQUE_ID_FULL_RE.test(tok)),
    ]),
  ).slice(0, JEV_RANKING_TERM_LIMIT);
  const rankingText = rankingTokens.length > 0 ? rankingTokens.join(" ") : cleanedOrigForRank;
  const combinedSparseQuery = `${cleanedOrigForRank} ${expandedTerms.slice(0, 10).join(" ")}`.trim();

  const smallScopeOrds =
    params.allowedChunkOrds !== null && params.allowedChunkOrds.size <= 512
      ? Array.from(params.allowedChunkOrds).sort((a, b) => a - b)
      : null;
  let scopedDocsForR1: ReturnType<SnapshotHandle["docs"]["get"]>[] = [];
  let allowedDocIdsForTitle: Set<string> | null = null;
  if (params.allowedChunkOrds !== null && params.allowedChunkOrds.size <= 1024) {
    const docIdsSet = new Set<string>();
    for (const c of params.allowedChunkOrds) {
      if (c >= 0 && c < handle.chunks.length) docIdsSet.add(handle.chunks[c]!.doc_id);
    }
    allowedDocIdsForTitle = docIdsSet;
    scopedDocsForR1 = Array.from(docIdsSet)
      .map((d) => handle.docs.get(d))
      .filter((d): d is NonNullable<typeof d> => d !== undefined);
  } else {
    scopedDocsForR1 = Array.from(handle.docs.values());
  }

  const hasTermStatsDb = tsConn !== null;
  const sharedOverfetch = Math.min(MAX_TOPK, Math.max(Math.max(r1Depth * 4, 400) * 25, 2000));
  const extBm25Topk = Math.min(MAX_TOPK, r1Depth + seenOrds.size);
  const sharedBm25Topk = Math.max(sharedOverfetch, extBm25Topk);

  const dfByTok = new Map<string, number>();
  if (hasTermStatsDb && params.allowedChunkOrds === null && tsConn) {
    const wordToks = Array.from(
      new Set(
        expandedObjs
          .filter((et) => et.kind === "word" && et.tokens.length > 0)
          .map((et) => et.tokens[0]!),
      ),
    );
    if (wordToks.length > 0) {
      try {
        const ph = wordToks.map(() => "?").join(",");
        const stmt = tsConn.prepare(`SELECT term, df_body FROM term WHERE term IN (${ph})`);
        stmt.setReturnArrays(true);
        for (const row of stmt.all(...wordToks) as Array<[string, number]>) {
          dfByTok.set(String(row[0]), Number(row[1]));
        }
      } catch {
        // ignore
      }
    }
  }

  const fastHighDfIndices: Array<[number, string]> = [];
  const otherExpandedIndices: Array<[number, (typeof expandedObjs)[number]]> = [];
  const highDfCutoff = 2048 + seenOrds.size;

  expandedObjs.forEach((et, idx) => {
    if (
      hasTermStatsDb &&
      params.allowedChunkOrds === null &&
      et.kind === "word" &&
      et.tokens.length > 0 &&
      (dfByTok.get(et.tokens[0]!) ?? 0) > highDfCutoff
    ) {
      fastHighDfIndices.push([idx, et.tokens[0]!]);
    } else {
      otherExpandedIndices.push([idx, et]);
    }
  });

  const needsSharedRanking =
    hasTermStatsDb && (params.allowedChunkOrds === null || otherExpandedIndices.length > 0);
  const sharedRankingPromise: Promise<ZvecHit[]> | null = needsSharedRanking
    ? deps.queryChannel(handle, {
        profile: "statistical_bm25_v1",
        queryText: rankingText,
        strictnessTier: "MODERATE",
        allowedChunkOrds: null,
        allowedZvecFilter: null,
        topk: sharedBm25Topk,
      })
    : null;

  const sparseExistsForHop = params.useSparse && hasSparseIndex(handle.snapshotDir);
  const reuseSharedForExtBm25 =
    sharedRankingPromise !== null && params.allowedChunkOrds === null && extBm25Topk >= 3;
  const extBm25Promise: Promise<ZvecHit[]> | null = reuseSharedForExtBm25
    ? null
    : deps.queryChannel(handle, {
        profile: "statistical_bm25_v1",
        queryText: rankingText,
        strictnessTier: "MODERATE",
        allowedChunkOrds: params.allowedChunkOrds,
        allowedZvecFilter: params.allowedZvecFilter,
        topk: extBm25Topk,
      });
  const extSparsePromise: Promise<ZvecHit[]> | null = sparseExistsForHop
    ? deps.queryChannel(handle, {
        profile: "neural_sparse_opensearch_v1",
        queryText: combinedSparseQuery,
        strictnessTier: "MODERATE",
        allowedChunkOrds: params.allowedChunkOrds,
        allowedZvecFilter: params.allowedZvecFilter,
        topk: extBm25Topk,
      })
    : null;

  const discoverForExpandedObj = async (
    et: (typeof expandedObjs)[number],
  ): Promise<ZvecHit[]> => {
    if (tsConn) {
      let termCands = new Set<number>();
      if (et.kind === "word" && et.tokens.length > 0) {
        const tok = et.tokens[0]!;
        if (smallScopeOrds !== null) {
          const phQ = smallScopeOrds.map(() => "?").join(",");
          const stmt = tsConn.prepare(
            `SELECT DISTINCT chunk_ord FROM tf WHERE term = ? AND (tf_title > 0 OR tf_body > 0) AND chunk_ord IN (${phQ})`,
          );
          stmt.setReturnArrays(true);
          for (const row of stmt.all(tok, ...smallScopeOrds) as Array<[number]>) {
            termCands.add(Number(row[0]));
          }
        } else {
          const stmt = tsConn.prepare(
            "SELECT DISTINCT chunk_ord FROM tf WHERE term = ? AND (tf_title > 0 OR tf_body > 0)",
          );
          stmt.setReturnArrays(true);
          for (const row of stmt.all(tok) as Array<[number]>) {
            termCands.add(Number(row[0]));
          }
        }
      } else {
        const tokTuple = et.tokens;
        const rawCands =
          handle.chunks.length > 20_000
            ? sqlPhraseBodyCandidates(tsConn, tokTuple)
            : bodyCandidatesSmall(tsConn, tokTuple);
        for (const c of rawCands) {
          if (params.allowedChunkOrds === null || params.allowedChunkOrds.has(c)) {
            termCands.add(c);
          }
        }
        const verifiedPhraseCands = new Set<number>();
        for (const candOrd of termCands) {
          if (candOrd >= 0 && candOrd < handle.chunks.length) {
            const stream = sag2Tokens(handle.readChunkText(handle.chunks[candOrd]!));
            if (containsPhrase(stream, tokTuple)) verifiedPhraseCands.add(candOrd);
          }
        }
        const etLower = et.term.toLowerCase();
        const titleCands = titleCandidateDocIds(handle, tokTuple, {
          isRegex: false,
          allowedDocIds: allowedDocIdsForTitle,
        });
        const titleDocsIter =
          titleCands !== null
            ? Array.from(titleCands)
                .map((d) => handle.docs.get(d))
                .filter((d): d is NonNullable<typeof d> => d !== undefined)
            : scopedDocsForR1;
        for (const doc of titleDocsIter) {
          if (doc && doc.title.toLowerCase().includes(etLower)) {
            for (const c of doc.chunk_ords) verifiedPhraseCands.add(c);
          }
        }
        termCands = verifiedPhraseCands;
      }

      if (params.allowedChunkOrds !== null) {
        for (const c of termCands) {
          if (!params.allowedChunkOrds.has(c)) termCands.delete(c);
        }
      }
      for (const s of seenOrds) termCands.delete(s);
      if (termCands.size === 0) return [];

      let zh: ZvecHit[];
      if (termCands.size <= 2048) {
        zh = await deps.queryChannel(handle, {
          profile: "statistical_bm25_v1",
          queryText: rankingText,
          strictnessTier: "MODERATE",
          allowedChunkOrds: termCands,
          allowedZvecFilter: buildZvecOrdFilter(termCands),
          topk: r1Depth,
        });
      } else if (sharedRankingPromise !== null) {
        zh = (await sharedRankingPromise).slice(0, sharedOverfetch);
      } else {
        zh = await deps.queryChannel(handle, {
          profile: "statistical_bm25_v1",
          queryText: rankingText,
          strictnessTier: "MODERATE",
          allowedChunkOrds: termCands,
          allowedZvecFilter: null,
          topk: Math.min(MAX_TOPK, Math.max(r1Depth * 4, 400)),
        });
      }
      return zh.filter((h) => termCands.has(h.pk)).slice(0, r1Depth);
    }

    const zh = await deps.queryChannel(handle, {
      profile: "statistical_bm25_v1",
      queryText: et.tokens.join(" ") || et.term,
      strictnessTier: "MODERATE",
      allowedChunkOrds: params.allowedChunkOrds,
      allowedZvecFilter: params.allowedZvecFilter,
      topk: Math.min(MAX_TOPK, r1Depth + seenOrds.size),
    });
    return zh.filter((h) => !seenOrds.has(h.pk)).slice(0, r1Depth);
  };

  const otherPromises = otherExpandedIndices.map(async ([idx, et]) => ({
    idx,
    hits: await discoverForExpandedObj(et),
  }));

  const resultsByIdx: ZvecHit[][] = Array.from({ length: expandedObjs.length }, () => []);

  if (fastHighDfIndices.length > 0 && sharedRankingPromise !== null) {
    const sharedHits = (await sharedRankingPromise).slice(0, sharedOverfetch);
    const candHits = sharedHits.filter((h) => !seenOrds.has(h.pk));
    const uniqueFastToks = Array.from(new Set(fastHighDfIndices.map(([, tok]) => tok)));
    const hitsByTok = new Map<string, ZvecHit[]>();
    for (const tok of uniqueFastToks) hitsByTok.set(tok, []);

    if (tsConn && candHits.length > 0) {
      let offset = 0;
      const batchSizes = [128, 256, 512];
      let bIdx = 0;
      const totalCand = candHits.length;
      while (offset < totalCand) {
        const remToks = uniqueFastToks.filter((t) => hitsByTok.get(t)!.length < r1Depth);
        if (remToks.length === 0) break;
        const step = bIdx < batchSizes.length ? batchSizes[bIdx]! : 512;
        bIdx++;
        const batch = candHits.slice(offset, offset + step);
        offset += step;
        const phO = batch.map(() => "?").join(",");
        const phT = remToks.map(() => "?").join(",");
        const matchedByOrd = new Map<number, Set<string>>();
        const stmt = tsConn.prepare(
          `SELECT chunk_ord, term FROM tf WHERE chunk_ord IN (${phO}) AND term IN (${phT}) AND (tf_title > 0 OR tf_body > 0)`,
        );
        stmt.setReturnArrays(true);
        for (const row of stmt.all(
          ...batch.map((h) => h.pk),
          ...remToks,
        ) as Array<[number, string]>) {
          const c = Number(row[0]);
          let set = matchedByOrd.get(c);
          if (!set) {
            set = new Set();
            matchedByOrd.set(c, set);
          }
          set.add(String(row[1]));
        }
        for (const h of batch) {
          const mTerms = matchedByOrd.get(h.pk);
          if (!mTerms) continue;
          for (const tok of remToks) {
            const bucket = hitsByTok.get(tok)!;
            if (mTerms.has(tok) && bucket.length < r1Depth) {
              bucket.push(h);
            }
          }
        }
      }
    }
    for (const [idx, tok] of fastHighDfIndices) {
      resultsByIdx[idx] = [...hitsByTok.get(tok)!];
    }
  }

  const [otherResolved, extBm25Raw, extSparseRaw] = await Promise.all([
    Promise.all(otherPromises),
    reuseSharedForExtBm25 && sharedRankingPromise
      ? sharedRankingPromise.then((hits) => hits.slice(0, extBm25Topk))
      : extBm25Promise!,
    extSparsePromise ?? Promise.resolve(null),
  ]);

  for (const { idx, hits } of otherResolved) {
    resultsByIdx[idx] = hits;
  }

  const perTermLists: ZvecHit[][] = [...resultsByIdx];
  perTermLists.push(extBm25Raw.filter((h) => !seenOrds.has(h.pk)).slice(0, r1Depth));
  if (extSparseRaw !== null) {
    perTermLists.push(extSparseRaw.filter((h) => !seenOrds.has(h.pk)).slice(0, r1Depth));
  }

  const takenHop = new Set<number>(seenOrds);
  const hopInterleaved: ZvecHit[] = [];
  for (let rankIdx = 0; rankIdx < r1Depth; rankIdx++) {
    for (const rows of perTermLists) {
      if (rankIdx >= rows.length) continue;
      const zh = rows[rankIdx]!;
      if (takenHop.has(zh.pk) || zh.pk < 0 || zh.pk >= handle.chunks.length) continue;
      if (handle.isWikiCardOrd(zh.pk)) continue;
      takenHop.add(zh.pk);
      hopInterleaved.push(zh);
      if (hopInterleaved.length >= r1Depth) break;
    }
    if (hopInterleaved.length >= r1Depth) break;
  }

  const hopScores = new Map<number, number>();
  const hopBestHits = new Map<number, number>();
  hopInterleaved.forEach((zh, i) => {
    const hopRank = i + 1;
    const cord = zh.pk;
    hopScores.set(cord, (hopScores.get(cord) ?? 0.0) + 1.0 / (JEV_FUSION_OFFSET + hopRank));
    const prevBest = hopBestHits.get(cord) ?? 0.0;
    if (zh.score > prevBest) hopBestHits.set(cord, zh.score);
  });

  const hopSortedOrds = Array.from(hopScores.entries())
    .sort((a, b) => {
      if (b[1] !== a[1]) return b[1] - a[1];
      const ba = hopBestHits.get(a[0]) ?? 0.0;
      const bb = hopBestHits.get(b[0]) ?? 0.0;
      if (bb !== ba) return bb - ba;
      return a[0] - b[0];
    })
    .map(([cord]) => cord);

  for (const cord of hopSortedOrds) {
    let agg = aggByOrd.get(cord);
    if (!agg) {
      agg = new CandAgg(cord);
      aggByOrd.set(cord, agg);
    }
    agg.recordScore(hopBestHits.get(cord) ?? 0.0, "sag2_r1");
    if (!agg.qiIds.includes("sag2_r1")) agg.qiIds.push("sag2_r1");
    for (const t of expandedTerms.slice(0, 3)) {
      if (!agg.anchors.includes(t)) agg.anchors.push(t);
    }
  }

  return { expandedTerms, hopSortedOrds, hopBestHits };
}

export async function runSag2Round1AndFuse(
  handle: SnapshotHandle,
  params: {
    origQuery: string;
    profilesToRun: readonly string[];
    allowedChunkOrds: Set<number> | null;
    allowedZvecFilter: string | null;
    r0RankedPool: number[];
    aggByOrd: Map<number, CandAgg>;
    topK: number;
    cleanSag2Expansion?: boolean;
  },
  deps: Sag2HopDeps,
): Promise<{
  expandedTerms: string[];
  protectedOrds: number[];
  r1NewOrds: number[];
  finalOrds: number[];
}> {
  const protectedOrds = selectDocDiverseOrds(handle, params.r0RankedPool, JEV_PROTECTED);
  const seedOrds = selectDocDiverseOrds(handle, params.r0RankedPool, JEV_SEED_K);
  if (seedOrds.length === 0 || !params.origQuery) {
    const fallback = selectDocDiverseOrds(handle, params.r0RankedPool, params.topK);
    return { expandedTerms: [], protectedOrds, r1NewOrds: [], finalOrds: fallback };
  }

  const useSparse = params.profilesToRun.includes("neural_sparse_opensearch_v1");
  const { expandedTerms, hopSortedOrds } = await expandAndRetrieveHop(
    handle,
    {
      origQuery: params.origQuery,
      seedOrds,
      seedScores: new Map(),
      seenOrds: new Set(params.r0RankedPool),
      useSparse,
      allowedChunkOrds: params.allowedChunkOrds,
      allowedZvecFilter: params.allowedZvecFilter,
      aggByOrd: params.aggByOrd,
      r1Depth: Math.max(params.topK * 2, JEV_POOL),
      cleanSag2Expansion: params.cleanSag2Expansion,
    },
    deps,
  );

  if (expandedTerms.length === 0 || hopSortedOrds.length === 0) {
    const fallback = selectDocDiverseOrds(handle, params.r0RankedPool, params.topK);
    return { expandedTerms, protectedOrds, r1NewOrds: [], finalOrds: fallback };
  }

  const r0RankByOrd = new Map<number, number>();
  params.r0RankedPool.forEach((c, idx) => r0RankByOrd.set(c, idx + 1));
  const r1RankByOrd = new Map<number, number>();
  hopSortedOrds.forEach((c, idx) => r1RankByOrd.set(c, idx + 1));

  const poolOrds = Array.from(new Set([...params.r0RankedPool, ...hopSortedOrds]));
  const fusedScores = new Map<number, number>();
  for (const cord of poolOrds) {
    const r0R = r0RankByOrd.get(cord);
    const r1R = r1RankByOrd.get(cord);
    const r0Part = r0R !== undefined ? 1.0 / (JEV_FUSION_OFFSET + r0R) : 0.0;
    const r1Part = r1R !== undefined ? 0.88 / (JEV_FUSION_OFFSET + r1R) : 0.0;
    fusedScores.set(cord, r0Part + r1Part);
  }

  const protectedHead = protectedOrds.slice(0, Math.min(JEV_PROTECTED, params.topK));
  const fusedFinalOrds = rankDpp(handle, poolOrds, {
    protectedHead,
    relScores: fusedScores,
    aggByOrd: params.aggByOrd,
    topK: params.topK,
  });
  return {
    expandedTerms,
    protectedOrds,
    r1NewOrds: hopSortedOrds,
    finalOrds: fusedFinalOrds,
  };
}
