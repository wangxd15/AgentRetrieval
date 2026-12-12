/**
 * Multi-Condition Hybrid Search Orchestrator (`retrieval/multi-condition-orchestrator.ts`)
 *
 * Orchestrates Layer-1 hard scope filters, Layer-2 LocalWindow / ripgrep anchoring,
 * adaptive BM25 + L3-TAAT Sparse channel retrieval, fair multi-qi RRF merge,
 * sidecar Wiki Card bridging, JEV neural reranking, and SAG2 multi-hop expansion.
 */

import type { ZvecHit } from "./arspinv-index.ts";
import { hasSparseIndex, queryZvecChannel, type SparseEncoderRuntime } from "./channels.ts";
import type { DenseZvecChannel } from "./dense-zvec-channel.ts";
import {
  poolPrimaryOrdsFromWikiCands,
  protectTopExactLexicalBridges,
  rankDpp,
  selectDocDiverseOrds,
  selectLargeScaleJevPool,
} from "./fusion-rerank.ts";
import {
  DEFAULT_JEV_RULES,
  SAG2_JEV_RULES,
  type JevRulesConfig,
  type JevScoreSectionsResult,
  type JevSectionInput,
} from "./jev-client.ts";
import {
  buildScopedDateRegex,
  buildZvecOrdFilter,
  CandAgg,
  computeAdaptiveChannelWeights,
  computeBm25Sharpness,
  HEX_ID_FULL_RE,
  HEX_ID_RE,
  JEV_MAX_DEPTH,
  JEV_POOL,
  JEV_PROTECTED,
  JEV_SEED_K,
  JEV_SESSION_CACHE_MAX,
  lruGet,
  lruSet,
  MAX_TOPK,
  roundNum,
  sanitizeNeuralSparseQuery,
  stripQueryInstructionPrefix,
} from "./query-utils.ts";
import { runLayer2LocalWindow } from "./rg-adapter.ts";
import { sag2Tokens } from "./sag2-analyzer.ts";
import type { Sag2LlmFilterConfig } from "./sag2-filter.ts";
import {
  expandAndRetrieveHop,
  runSag2Round1AndFuse,
  type Sag2ChannelQueryFn,
  type Sag2HopDeps,
} from "./sag2-hop-retriever.ts";
import {
  buildPreviewSnippet,
  KWIC_STOPWORDS,
  matchesTriStateFilter,
  parseLinkedDocIds,
  type SnapshotHandle,
} from "./snapshot-handle.ts";

export interface MultiConditionSearchDeps {
  sparseRuntime: SparseEncoderRuntime;
  denseChannel?: DenseZvecChannel;
  jevScoreCache: Map<string, number>;
  sag2FilterConfig: Sag2LlmFilterConfig | null;
  defaultEnableSag2PostClean: boolean;
  jevScoreSections: (
    params: {
      query: string;
      corpus_version?: string;
      sections: JevSectionInput[];
      evidence?: JevSectionInput[];
      threshold_promote?: number;
      threshold_demote?: number;
      mock_scores?: Record<string, number>;
      rules?: Partial<JevRulesConfig>;
    },
    signal?: AbortSignal,
  ) => Promise<JevScoreSectionsResult>;
}

async function scoreChunkOrdsWithJev(
  handle: SnapshotHandle,
  jevScoreCache: Map<string, number>,
  jevScoreSections: MultiConditionSearchDeps["jevScoreSections"],
  params: {
    query: string;
    chunkOrds: readonly number[];
    evidenceOrds: readonly number[];
    mockScores?: Record<string, number>;
    rules: JevRulesConfig;
    jevStats: { cacheHits: number; scoredCount: number };
    signal?: AbortSignal;
  },
): Promise<Map<number, number>> {
  const out = new Map<number, number>();
  if (params.chunkOrds.length === 0 || !params.query) return out;

  const useCache = params.mockScores === undefined;
  const uncachedOrds: number[] = [];
  const rulesSig = `${params.rules.version}|${params.rules.criterion}`;
  const evKey = params.evidenceOrds.join(",");

  if (useCache) {
    for (const cord of params.chunkOrds) {
      const ckey = `${handle.corpusVersion}\0${params.query}\0${evKey}\0${rulesSig}\0${cord}`;
      const cached = lruGet(jevScoreCache, ckey);
      if (cached !== undefined) {
        out.set(cord, cached);
        params.jevStats.cacheHits += 1;
      } else {
        uncachedOrds.push(cord);
      }
    }
  } else {
    uncachedOrds.push(...params.chunkOrds);
  }

  if (uncachedOrds.length === 0) return out;

  const jevHeading = (meta: (typeof handle.chunks)[number]): string => {
    const ctxLine = handle.resolveChunkJevContext(meta);
    return ctxLine ? `${meta.heading_path} | Context: ${ctxLine}` : meta.heading_path;
  };

  const secInputs: JevSectionInput[] = [];
  const cidToOrd = new Map<string, number>();
  for (const cord of uncachedOrds) {
    const meta = handle.chunks[cord]!;
    cidToOrd.set(meta.chunk_id, cord);
    secInputs.push({
      id: meta.chunk_id,
      chunk_id: meta.chunk_id,
      doc_id: meta.doc_id,
      title: meta.title,
      heading_path: jevHeading(meta),
      text: handle.readChunkText(meta),
    });
  }

  const evInputs: JevSectionInput[] = params.evidenceOrds.map((cord) => {
    const meta = handle.chunks[cord]!;
    return {
      id: meta.chunk_id,
      chunk_id: meta.chunk_id,
      doc_id: meta.doc_id,
      title: meta.title,
      heading_path: jevHeading(meta),
      text: handle.readChunkText(meta),
    };
  });

  const jevOut = await jevScoreSections(
    {
      query: params.query,
      sections: secInputs,
      evidence: evInputs,
      mock_scores: params.mockScores,
      rules: params.rules,
    },
    params.signal,
  );

  for (const entry of jevOut.results) {
    if (entry.status === "judged") {
      const cord = cidToOrd.get(entry.id);
      if (cord !== undefined) {
        const scoreVal = entry.jev_score;
        out.set(cord, scoreVal);
        params.jevStats.scoredCount += 1;
        if (useCache) {
          const ckey = `${handle.corpusVersion}\0${params.query}\0${evKey}\0${rulesSig}\0${cord}`;
          lruSet(jevScoreCache, ckey, scoreVal, JEV_SESSION_CACHE_MAX);
        }
      }
    }
  }
  return out;
}

export async function executeMultiConditionSearch(
  handle: SnapshotHandle,
  params: Record<string, unknown>,
  deps: MultiConditionSearchDeps,
  signal?: AbortSignal,
): Promise<Record<string, unknown>> {
  if (signal?.aborted) {
    throw new Error("multi_condition_search aborted via AbortSignal");
  }
  const started = performance.now();
  const subQueries = Array.isArray(params.sub_queries)
    ? (params.sub_queries as Array<Record<string, unknown>>)
    : [];
  if (subQueries.length === 0) {
    throw new Error("multi_condition_search requires at least one entry in 'sub_queries'");
  }

  const profile = String(params.profile ?? "statistical_bm25_v1");
  if (
    profile !== "statistical_bm25_v1" &&
    profile !== "neural_sparse_opensearch_v1" &&
    profile !== "dense_zvec_v1" &&
    profile !== "hybrid" &&
    profile !== "adaptive_hybrid"
  ) {
    throw new Error(`Unsupported lexical profile: ${JSON.stringify(profile)}`);
  }
  if (profile === "dense_zvec_v1" && !deps.denseChannel) {
    throw new Error("dense_zvec_v1 profile requires an EmbeddingProvider");
  }

  const queryChannel: Sag2ChannelQueryFn = (h, req) =>
    queryZvecChannel(h, deps.sparseRuntime, req);
  const sag2Deps: Sag2HopDeps = {
    queryChannel,
    sag2FilterConfig: deps.sag2FilterConfig,
    defaultEnableSag2PostClean: deps.defaultEnableSag2PostClean,
  };

  const topK = Math.max(1, Math.min(Math.trunc(Number(params.top_k ?? 12)), 200));
  const mergePolicy = String(params.multi_qi_merge_policy ?? "RRF_WITH_PER_QI_QUOTA");
  const enableSag2 = Boolean(params.enable_entity_expansion || params.enable_sag2);
  const cleanSag2Expansion = Boolean(params.clean_sag2_expansion);
  const perQiQuota = Math.trunc(Number(params.per_qi_quota ?? 2));
  const rankingBoostTerms = Array.isArray(params.ranking_boost_terms)
    ? params.ranking_boost_terms.map((t) => String(t ?? "").trim()).filter(Boolean)
    : [];

  // Layer 1: Metadata pre-filter
  const hardFilter = params.hard_scope_filter as Record<string, unknown> | undefined;
  let allowedDocIds: Set<string> | null = null;
  let allowedChunkOrds: Set<number> | null = null;
  let allowedZvecFilter: string | null = null;

  if (
    hardFilter &&
    typeof hardFilter === "object" &&
    (hardFilter.doc_ids !== undefined ||
      hardFilter.time_range !== undefined ||
      hardFilter.must_match_metadata !== undefined)
  ) {
    const explicitDocs = hardFilter.doc_ids;
    const explicitSet = Array.isArray(explicitDocs)
      ? new Set(explicitDocs.map((d) => String(d)))
      : null;
    const timeRange = Array.isArray(hardFilter.time_range) ? hardFilter.time_range : null;
    const mustMatch =
      hardFilter.must_match_metadata && typeof hardFilter.must_match_metadata === "object"
        ? (hardFilter.must_match_metadata as Record<string, unknown>)
        : null;
    const includeMissing = Boolean(hardFilter.include_missing_metadata ?? true);

    allowedDocIds = new Set<string>();
    allowedChunkOrds = new Set<number>();
    for (const [docId, doc] of handle.docs.entries()) {
      if (explicitSet !== null && !explicitSet.has(docId)) {
        let isScopedWiki = false;
        if (doc.native_metadata.doc_kind === "wiki_card") {
          const linkedIds = parseLinkedDocIds(doc.native_metadata);
          if (linkedIds.length > 0 && linkedIds.every((lid) => explicitSet.has(lid))) {
            isScopedWiki = true;
          }
        }
        if (!isScopedWiki) continue;
      }
      if (
        !matchesTriStateFilter(doc, {
          timeRange,
          mustMatchMetadata: mustMatch,
          includeMissingMetadata: includeMissing,
        })
      ) {
        continue;
      }
      allowedDocIds.add(docId);
      for (const c of doc.chunk_ords) allowedChunkOrds.add(c);
    }
    allowedZvecFilter = buildZvecOrdFilter(allowedChunkOrds);
  }

  const sparseAvailable = hasSparseIndex(handle.snapshotDir);
  const denseAvailable = Boolean(deps.denseChannel?.isAvailable(handle));
  let profilesToRun: Array<"statistical_bm25_v1" | "neural_sparse_opensearch_v1">;
  if (profile === "hybrid" || profile === "adaptive_hybrid") {
    profilesToRun = sparseAvailable
      ? ["statistical_bm25_v1", "neural_sparse_opensearch_v1"]
      : ["statistical_bm25_v1"];
  } else if (profile === "neural_sparse_opensearch_v1") {
    profilesToRun = ["neural_sparse_opensearch_v1"];
  } else if (profile === "dense_zvec_v1") {
    profilesToRun = [];
  } else {
    profilesToRun = ["statistical_bm25_v1"];
  }

  const aggByOrd = new Map<number, CandAgg>();
  const perQiRanked: number[][] = [];
  const bm25ChannelOrds: number[] = [];
  const sparseChannelOrds: number[] = [];
  const denseChannelOrds: number[] = [];
  const l2ChannelOrds: number[] = [];
  let layer2TotalHits = 0;
  let localWindowHits = 0;
  const localWindowExplain: string[] = [];
  const disableLocalWindow = Boolean(params.disable_local_window ?? false);
  const adaptiveWeightsTrace: Array<Record<string, unknown>> = [];
  let usedSparseInR0 = false;

  const enableJevRerank = Boolean(params.enable_jev_rerank ?? false);
  const applyScoreThreshold = Boolean(params.apply_score_threshold ?? false);
  const minJevScore = Number(params.min_jev_score ?? 0.15);
  const minLexicalRatio = Number(params.min_lexical_ratio ?? 0.35);
  const minRawLexicalScore = Number(params.min_raw_lexical_score ?? 1.2);
  const largeScale = handle.chunks.length > 200_000;
  let jevPoolLimit = Math.max(
    JEV_SEED_K,
    Math.min(Math.trunc(Number(params.jev_top_k ?? JEV_POOL)), JEV_MAX_DEPTH),
  );
  if (largeScale) {
    jevPoolLimit = Math.min(JEV_MAX_DEPTH, Math.max(jevPoolLimit, 72));
  }
  let effectiveTopK = largeScale ? Math.max(topK, jevPoolLimit) : topK;
  effectiveTopK = Math.min(effectiveTopK, 200);
  const r1JevPoolLimit = largeScale ? Math.min(jevPoolLimit, 30) : jevPoolLimit;

  const matchesMustNot = (cord: number, terms: readonly string[] | Set<string>): boolean => {
    if ((terms instanceof Set ? terms.size : terms.length) === 0) return false;
    const metaEx = handle.chunks[cord]!;
    const cLow = `${metaEx.doc_id} ${metaEx.title} ${handle.readChunkText(metaEx)}`.toLowerCase();
    for (const ex of terms) {
      if (cLow.includes(ex)) return true;
    }
    return false;
  };

  const accumulateZvecHits = (
    zHits: readonly ZvecHit[],
    chWeight: number,
    ctx: {
      condId: string;
      tier: "STRICT" | "MODERATE" | "LOOSE_REGEX";
      qiId: string;
      anchors: readonly string[];
      mustNot: readonly string[];
      titleBoost: readonly string[];
      cScores: Map<number, number>;
      channelSink?: number[];
      channelCap?: number;
    },
  ): void => {
    const cap = ctx.channelCap ?? 30;
    let sinkAdded = 0;
    zHits.forEach((zh, rankIdx) => {
      const cord = zh.pk;
      if (cord < 0 || cord >= handle.chunks.length) return;
      if (matchesMustNot(cord, ctx.mustNot)) return;
      if (ctx.channelSink && sinkAdded < cap) {
        ctx.channelSink.push(cord);
        sinkAdded++;
      }
      let agg = aggByOrd.get(cord);
      if (!agg) {
        agg = new CandAgg(cord);
        aggByOrd.set(cord, agg);
      }
      agg.recordScore(zh.score, ctx.condId);
      if (ctx.tier === "STRICT" || agg.bestTier !== "STRICT") {
        agg.bestTier = ctx.tier;
      }
      if (!agg.qiIds.includes(ctx.qiId)) agg.qiIds.push(ctx.qiId);
      for (const tok of ctx.anchors) {
        if (!agg.anchors.includes(tok)) agg.anchors.push(tok);
      }
      let titleBonus = 0.0;
      if (ctx.titleBoost.length > 0) {
        const ch = handle.chunks[cord]!;
        const tLow = `${ch.title} ${ch.heading_path}`.toLowerCase();
        let tHits = 0;
        for (const tt of ctx.titleBoost) {
          if (tLow.includes(tt)) tHits++;
        }
        if (tHits > 0) titleBonus = 0.008 * (tHits / ctx.titleBoost.length);
      }
      const rrContrib = chWeight / (60.0 + rankIdx + 1.0) + titleBonus;
      ctx.cScores.set(cord, (ctx.cScores.get(cord) ?? 0.0) + rrContrib);
    });
  };

  const origQuery = String(
    params.original_query ||
      subQueries
        .map((sq) => String(sq.qi_text ?? ""))
        .filter((s) => s.trim().length > 0)
        .join(" "),
  ).trim();
  const isFollowupSearch = Boolean(params.is_followup_search || params.decouple_q0);
  const userQiTexts = subQueries
    .map((sq) => String(sq.qi_text ?? "").trim())
    .filter(Boolean);
  const qiJoined = Array.from(new Set(userQiTexts)).join("; ");
  const jevQuery =
    isFollowupSearch && qiJoined
      ? qiJoined
      : origQuery && qiJoined && qiJoined.toLowerCase() !== origQuery.toLowerCase()
        ? `${origQuery}\nCurrent retrieval focus: ${qiJoined}`
        : origQuery || qiJoined;

  const effectiveSubQueries: Array<Record<string, unknown>> = [...subQueries];
  const cleanedOrigQuery = origQuery.replace(HEX_ID_RE, " ").trim();
  if (
    cleanedOrigQuery &&
    !isFollowupSearch &&
    subQueries.length === 1 &&
    !params.disable_q0_anchor
  ) {
    const uniqueOrigToks = Array.from(
      new Set(
        sag2Tokens(cleanedOrigQuery).filter((t) => t.length >= 3 && !KWIC_STOPWORDS.has(t)),
      ),
    );
    if (uniqueOrigToks.length >= 2) {
      const coveredQiToks = new Set<string>();
      for (const qt of userQiTexts) {
        for (const tok of sag2Tokens(qt.replace(HEX_ID_RE, " "))) coveredQiToks.add(tok);
      }
      for (const sq of subQueries) {
        for (const cond of (sq.conditions as Array<Record<string, unknown>>) ?? []) {
          const lcq = String(cond.lexical_chunk_query ?? "").trim();
          if (lcq) {
            for (const tok of sag2Tokens(lcq.replace(HEX_ID_RE, " "))) coveredQiToks.add(tok);
          }
        }
      }
      const coverage =
        uniqueOrigToks.filter((tok) => coveredQiToks.has(tok)).length / uniqueOrigToks.length;
      if (coverage < 0.75) {
        const q0QueryText = cleanedOrigQuery
          .split(/\s+/)
          .filter((w) => !HEX_ID_FULL_RE.test(w))
          .join(" ")
          .trim();
        if (q0QueryText) {
          effectiveSubQueries.push({
            qi_id: "_q0_anchor",
            qi_text: q0QueryText,
            weight: 0.85,
            top_k_per_condition: Math.max(topK, 16),
            conditions: [
              {
                condition_id: "_q0_lexical_anchor",
                strictness_tier: "MODERATE",
                lexical_chunk_query: q0QueryText,
              },
            ],
          });
        }
      }
    }
  }

  const perQiWeights: number[] = [];
  const allMustNotTerms = new Set<string>();

  for (const sq of effectiveSubQueries) {
    perQiWeights.push(Number(sq.weight ?? 1.0));
    const qiId = String(sq.qi_id ?? `qi_${perQiRanked.length}`);
    const qiText = String(sq.qi_text ?? "");
    const chanPref = String(sq.channel_preference ?? "auto").trim().toLowerCase();
    const conditions = Array.isArray(sq.conditions)
      ? (sq.conditions as Array<Record<string, unknown>>)
      : [];
    let perCondK = Math.max(
      1,
      Math.min(Math.trunc(Number(sq.top_k_per_condition ?? 20)), largeScale ? 250 : 100),
    );
    if (enableSag2) {
      perCondK = Math.max(
        perCondK,
        topK,
        JEV_SEED_K,
        enableJevRerank ? jevPoolLimit : 30,
      );
    }
    if (largeScale) perCondK = Math.max(perCondK, 120);

    const qiLocalScores = new Map<number, number>();
    for (const cond of conditions) {
      const condId = String(cond.condition_id ?? "").trim();
      const tier = String(cond.strictness_tier ?? "MODERATE") as
        | "STRICT"
        | "MODERATE"
        | "LOOSE_REGEX";
      const rawLexQuery = String(cond.lexical_chunk_query ?? qiText).trim();
      const lexQuery = stripQueryInstructionPrefix(rawLexQuery);
      const rgPat = cond.ripgrep_pattern;
      const windowLogic =
        disableLocalWindow || !cond.active_hop_window_logic
          ? null
          : (cond.active_hop_window_logic as Record<string, unknown>);
      const mustNotTerms = Array.isArray(cond.must_not_contain)
        ? cond.must_not_contain.map((t) => String(t ?? "").trim().toLowerCase()).filter(Boolean)
        : [];
      for (const t of mustNotTerms) allMustNotTerms.add(t);
      const effCondK =
        mustNotTerms.length > 0 ? Math.min(MAX_TOPK, perCondK * 2) : perCondK;
      const titleBoostTerms = Array.isArray(cond.title_terms)
        ? cond.title_terms.map((t) => String(t ?? "").trim().toLowerCase()).filter(Boolean)
        : [];

      let effRgPat = rgPat ? String(rgPat).trim() : null;
      let autoDateRg = false;
      if (effRgPat && !effRgPat.includes("|")) {
        const dateAlt = buildScopedDateRegex(effRgPat);
        if (dateAlt) effRgPat = dateAlt;
      } else if (
        !effRgPat &&
        !windowLogic &&
        allowedDocIds !== null &&
        allowedDocIds.size <= 500
      ) {
        const dateAlt = buildScopedDateRegex(lexQuery);
        if (dateAlt) {
          effRgPat = dateAlt;
          autoDateRg = true;
        }
      }

      let condAllowedOrds = allowedChunkOrds;
      let condZvecFilter = allowedZvecFilter;

      if (effRgPat || windowLogic) {
        const condExplain: string[] = [];
        const { hits: l2Hits, passingChunkOrds: l2PassingOrds } = await runLayer2LocalWindow(
          handle,
          effRgPat ?? "",
          {
            strictnessTier: tier,
            allowedDocIds,
            windowLogic,
            limit: Math.max(perCondK * 2, topK * 2, largeScale ? 120 : 60),
            explainOut: windowLogic ? condExplain : undefined,
            rankQuery: lexQuery,
            queryBm25BroadCap: (qText, topkBroad) =>
              queryChannel(handle, {
                profile: "statistical_bm25_v1",
                queryText: qText,
                strictnessTier: "MODERATE",
                allowedChunkOrds: null,
                allowedZvecFilter: null,
                topk: topkBroad,
              }),
          },
        );
        for (const exMsg of condExplain) {
          localWindowExplain.push(`cond=${condId || "c_0"} ${exMsg}`);
        }
        layer2TotalHits += l2Hits.length;

        let l2Weight: number;
        if (windowLogic) {
          localWindowHits += l2Hits.length;
          l2Weight = 0.65;
          const usesCnfGroups = Boolean(
            Array.isArray(windowLogic.must_cooccur_groups) &&
              windowLogic.must_cooccur_groups.length > 0,
          );
          if (l2PassingOrds !== null && (l2PassingOrds.size > 0 || !usesCnfGroups)) {
            if (allowedChunkOrds !== null) {
              const inter = new Set<number>();
              for (const c of allowedChunkOrds) {
                if (l2PassingOrds.has(c)) inter.add(c);
              }
              condAllowedOrds = inter;
            } else {
              condAllowedOrds = l2PassingOrds;
            }
            condZvecFilter = buildZvecOrdFilter(condAllowedOrds);
          }
        } else if (autoDateRg) {
          l2Weight = 0.12;
        } else if (l2Hits.length <= 8) {
          l2Weight = 0.45;
        } else if (l2Hits.length <= 20) {
          l2Weight = 0.25;
        } else {
          l2Weight = 0.1;
        }

        let l2SinkAdded = 0;
        l2Hits.forEach(([cord, l2Sc, anchors], rankIdx) => {
          if (matchesMustNot(cord, mustNotTerms)) return;
          if (l2SinkAdded < 15) {
            l2ChannelOrds.push(cord);
            l2SinkAdded++;
          }
          let agg = aggByOrd.get(cord);
          if (!agg) {
            agg = new CandAgg(cord);
            aggByOrd.set(cord, agg);
          }
          agg.layer2Hits += 1;
          agg.recordScore(l2Sc, condId);
          agg.bestTier = tier;
          if (!agg.qiIds.includes(qiId)) agg.qiIds.push(qiId);
          for (const a of anchors) {
            if (!agg.anchors.includes(a)) agg.anchors.push(a);
          }
          qiLocalScores.set(
            cord,
            (qiLocalScores.get(cord) ?? 0.0) + l2Weight / (60.0 + rankIdx + 1.0),
          );
        });
      }

      const anchorTokens = sag2Tokens(lexQuery).slice(0, 6);

      if (profile === "adaptive_hybrid") {
        const runBm25 = chanPref !== "sparse";
        const runSparse = sparseAvailable && chanPref !== "bm25";
        const runDense = denseAvailable && chanPref !== "bm25" && chanPref !== "sparse";
        const [bm25Hits, sparseHits, denseHits] = await Promise.all([
          runBm25
            ? queryChannel(handle, {
                profile: "statistical_bm25_v1",
                queryText: lexQuery,
                strictnessTier: tier,
                allowedChunkOrds: condAllowedOrds,
                allowedZvecFilter: condZvecFilter,
                topk: effCondK,
              })
            : Promise.resolve<ZvecHit[]>([]),
          runSparse
            ? queryChannel(handle, {
                profile: "neural_sparse_opensearch_v1",
                queryText: lexQuery,
                strictnessTier: tier,
                allowedChunkOrds: condAllowedOrds,
                allowedZvecFilter: condZvecFilter,
                topk: effCondK,
              })
            : Promise.resolve<ZvecHit[]>([]),
          runDense
            ? deps.denseChannel!.search(handle, {
                profile: "dense_zvec_v1",
                queryText: lexQuery,
                strictnessTier: tier,
                allowedChunkOrds: condAllowedOrds,
                allowedZvecFilter: condZvecFilter,
                topK: effCondK,
              })
            : Promise.resolve<ZvecHit[]>([]),
        ]);
        const cleanForShatter = sanitizeNeuralSparseQuery(lexQuery || qiText);
        const wpShatter =
          sparseAvailable && chanPref === "auto"
            ? deps.sparseRuntime.countWpShatter(cleanForShatter)
            : 0;
        const [wBm25, wSparse] = computeAdaptiveChannelWeights({
          queryText: cleanForShatter,
          bm25Hits,
          sparseHits: sparseAvailable ? sparseHits : null,
          wpShatter,
          preference: chanPref,
          sparseAvailable,
        });
        adaptiveWeightsTrace.push({
          qi_id: qiId,
          condition_id: condId,
          preference: chanPref,
          wp_shatter: wpShatter,
          b_sharp: roundNum(computeBm25Sharpness(bm25Hits), 4),
          s_sharp: roundNum(computeBm25Sharpness(sparseHits), 4),
          w_bm25: wBm25,
          w_sparse: wSparse,
          ...(runDense ? { dense_hits: denseHits.length } : {}),
        });
        if (wBm25 > 0.0 && bm25Hits.length > 0) {
          accumulateZvecHits(bm25Hits, wBm25, {
            condId,
            tier,
            qiId,
            anchors: anchorTokens,
            mustNot: mustNotTerms,
            titleBoost: titleBoostTerms,
            cScores: qiLocalScores,
            channelSink: bm25ChannelOrds,
          });
        }
        if (wSparse > 0.0 && sparseHits.length > 0) {
          usedSparseInR0 = true;
          accumulateZvecHits(sparseHits, wSparse, {
            condId,
            tier,
            qiId,
            anchors: anchorTokens,
            mustNot: mustNotTerms,
            titleBoost: titleBoostTerms,
            cScores: qiLocalScores,
            channelSink: sparseChannelOrds,
          });
        }
        if (runDense && denseHits.length > 0) {
          accumulateZvecHits(denseHits, 0.75, {
            condId,
            tier,
            qiId,
            anchors: anchorTokens,
            mustNot: mustNotTerms,
            titleBoost: titleBoostTerms,
            cScores: qiLocalScores,
            channelSink: denseChannelOrds,
          });
        }
      } else if (profile === "dense_zvec_v1") {
        const denseHits = await deps.denseChannel!.search(handle, {
          profile: "dense_zvec_v1",
          queryText: lexQuery,
          strictnessTier: tier,
          allowedChunkOrds: condAllowedOrds,
          allowedZvecFilter: condZvecFilter,
          topK: effCondK,
        });
        if (denseHits.length > 0) {
          accumulateZvecHits(denseHits, 1.0, {
            condId,
            tier,
            qiId,
            anchors: anchorTokens,
            mustNot: mustNotTerms,
            titleBoost: titleBoostTerms,
            cScores: qiLocalScores,
            channelSink: denseChannelOrds,
          });
        }
      } else {
        const runDense =
          profile === "hybrid" &&
          denseAvailable &&
          chanPref !== "bm25" &&
          chanPref !== "sparse";
        const [hitsList, denseHits] = await Promise.all([
          Promise.all(
            profilesToRun.map((prof) =>
              queryChannel(handle, {
                profile: prof,
                queryText: lexQuery,
                strictnessTier: tier,
                allowedChunkOrds: condAllowedOrds,
                allowedZvecFilter: condZvecFilter,
                topk: effCondK,
              }),
            ),
          ),
          runDense
            ? deps.denseChannel!.search(handle, {
                profile: "dense_zvec_v1",
                queryText: lexQuery,
                strictnessTier: tier,
                allowedChunkOrds: condAllowedOrds,
                allowedZvecFilter: condZvecFilter,
                topK: effCondK,
              })
            : Promise.resolve<ZvecHit[]>([]),
        ]);
        profilesToRun.forEach((prof, pIdx) => {
          if (prof === "neural_sparse_opensearch_v1") usedSparseInR0 = true;
          accumulateZvecHits(hitsList[pIdx]!, 1.0, {
            condId,
            tier,
            qiId,
            anchors: anchorTokens,
            mustNot: mustNotTerms,
            titleBoost: titleBoostTerms,
            cScores: qiLocalScores,
            channelSink:
              prof === "neural_sparse_opensearch_v1" ? sparseChannelOrds : bm25ChannelOrds,
          });
        });
        if (runDense && denseHits.length > 0) {
          accumulateZvecHits(denseHits, 0.75, {
            condId,
            tier,
            qiId,
            anchors: anchorTokens,
            mustNot: mustNotTerms,
            titleBoost: titleBoostTerms,
            cScores: qiLocalScores,
            channelSink: denseChannelOrds,
          });
        }
      }
    }

    const orderedQi = Array.from(qiLocalScores.entries())
      .sort((a, b) => (b[1] !== a[1] ? b[1] - a[1] : a[0] - b[0]))
      .map(([cord]) => cord);
    perQiRanked.push(orderedQi);
  }

  // Layer 4: Fair Multi-Qi Merge
  const quotaSelected: Record<number, number[]> = {};
  for (let i = 0; i < perQiRanked.length; i++) quotaSelected[i] = [];
  const poolTarget = Math.max(topK * 5, JEV_POOL, largeScale ? 250 : 0);
  let finalOrds: number[] = [];
  const selectedSet = new Set<number>();

  if (mergePolicy === "PER_QI_ROUND_ROBIN") {
    const cursors = new Array<number>(perQiRanked.length).fill(0);
    while (
      finalOrds.length < poolTarget &&
      perQiRanked.some((lst, i) => cursors[i]! < lst.length)
    ) {
      for (let qiIdx = 0; qiIdx < perQiRanked.length; qiIdx++) {
        const lst = perQiRanked[qiIdx]!;
        while (cursors[qiIdx]! < lst.length) {
          const cord = lst[cursors[qiIdx]!]!;
          cursors[qiIdx]!++;
          if (handle.isWikiCardOrd(cord)) continue;
          if (!selectedSet.has(cord)) {
            selectedSet.add(cord);
            finalOrds.push(cord);
            if (quotaSelected[qiIdx]!.length < perQiQuota) {
              quotaSelected[qiIdx]!.push(cord);
            }
            break;
          }
        }
        if (finalOrds.length >= poolTarget) break;
      }
    }
    finalOrds.forEach((cord, idx) => {
      aggByOrd.get(cord)!.rrfScore = 1.0 / (60.0 + idx + 1);
    });
  } else {
    const kRrf = 60.0;
    perQiRanked.forEach((lst, qiIdx) => {
      const wQi = qiIdx < perQiWeights.length ? perQiWeights[qiIdx]! : 1.0;
      lst.forEach((cord, idx) => {
        aggByOrd.get(cord)!.rrfScore += wQi / (kRrf + idx + 1);
      });
    });

    if (rankingBoostTerms.length > 0) {
      const boostLower = rankingBoostTerms.map((t) => t.toLowerCase());
      for (const [cord, agg] of aggByOrd.entries()) {
        const meta = handle.chunks[cord]!;
        const sample = `${meta.title} ${handle.readChunkText(meta).slice(0, 1000)}`.toLowerCase();
        let hitsCount = 0;
        for (const bt of boostLower) {
          if (sample.includes(bt)) hitsCount++;
        }
        if (hitsCount > 0) {
          agg.rrfScore += 0.005 * (hitsCount / boostLower.length);
        }
      }
    }

    const effQuota = Math.max(0, perQiQuota);
    if (effQuota > 0 && perQiRanked.length > 0) {
      const cursors = new Array<number>(perQiRanked.length).fill(0);
      for (let round = 0; round < effQuota; round++) {
        for (let qiIdx = 0; qiIdx < perQiRanked.length; qiIdx++) {
          if (finalOrds.length >= poolTarget) break;
          const lst = perQiRanked[qiIdx]!;
          while (cursors[qiIdx]! < lst.length) {
            const cord = lst[cursors[qiIdx]!]!;
            cursors[qiIdx]!++;
            if (handle.isWikiCardOrd(cord)) continue;
            if (!selectedSet.has(cord)) {
              selectedSet.add(cord);
              finalOrds.push(cord);
              quotaSelected[qiIdx]!.push(cord);
              break;
            }
          }
        }
        if (finalOrds.length >= poolTarget) break;
      }
    }

    const globallyRanked = Array.from(aggByOrd.values())
      .filter((a) => !handle.isWikiCardOrd(a.chunkOrd))
      .sort((a, b) => {
        if (b.rrfScore !== a.rrfScore) return b.rrfScore - a.rrfScore;
        if (b.bestScore !== a.bestScore) return abScore(b) - abScore(a);
        return a.chunkOrd - b.chunkOrd;
      });
    for (const agg of globallyRanked) {
      if (finalOrds.length >= poolTarget) break;
      if (!selectedSet.has(agg.chunkOrd)) {
        selectedSet.add(agg.chunkOrd);
        finalOrds.push(agg.chunkOrd);
      }
    }

    const sortByConsensus = (ords: number[]) =>
      [...ords].sort((a, b) => {
        const aa = aggByOrd.get(a)!;
        const ab = aggByOrd.get(b)!;
        if (ab.rrfScore !== aa.rrfScore) return ab.rrfScore - aa.rrfScore;
        if (ab.bestScore !== aa.bestScore) return ab.bestScore - aa.bestScore;
        return a - b;
      });

    const consensusSorted = sortByConsensus(finalOrds);
    const quotaOrds = sortByConsensus(
      Object.keys(quotaSelected)
        .map(Number)
        .sort((a, b) => a - b)
        .flatMap((idx) => quotaSelected[idx]!),
    );

    const orderedFinal: number[] = [];
    const seenFinal = new Set<number>();
    const leadN = Math.min(consensusSorted.length, topK >= 8 ? 3 : 1);
    for (const cord of consensusSorted.slice(0, leadN)) {
      if (!seenFinal.has(cord)) {
        seenFinal.add(cord);
        orderedFinal.push(cord);
      }
    }
    for (const cord of quotaOrds) {
      if (!seenFinal.has(cord)) {
        seenFinal.add(cord);
        orderedFinal.push(cord);
      }
    }
    for (const cord of consensusSorted) {
      if (!seenFinal.has(cord)) {
        seenFinal.add(cord);
        orderedFinal.push(cord);
      }
    }
    finalOrds = orderedFinal.slice(0, poolTarget);
  }

  // Sidecar Wiki Card Separation + Pre-JEV Candidate Pooling
  const wikiCands = Array.from(aggByOrd.keys())
    .filter((c) => handle.isWikiCardOrd(c))
    .sort((a, b) => {
      const aa = aggByOrd.get(a)!;
      const ab = aggByOrd.get(b)!;
      if (ab.rrfScore !== aa.rrfScore) return ab.rrfScore - aa.rrfScore;
      if (ab.bestScore !== aa.bestScore) return ab.bestScore - aa.bestScore;
      return a - b;
    });
  let maxLexForWiki = 0.0;
  for (const a of aggByOrd.values()) {
    if (a.bestScore > maxLexForWiki) maxLexForWiki = a.bestScore;
  }
  finalOrds = finalOrds.filter((c) => !handle.isWikiCardOrd(c)).slice(0, poolTarget);

  const pooledPrimaryOrds = poolPrimaryOrdsFromWikiCands(handle, {
    wikiCands,
    existingOrds: finalOrds,
    aggByOrd,
    maxLexForWiki,
    origQuery,
    qiJoined,
    allowedChunkOrds,
    maxPooled: 12,
  });
  for (const pcord of pooledPrimaryOrds) {
    if (!finalOrds.includes(pcord)) finalOrds.push(pcord);
  }

  // SAG2 / JEV orchestration
  let sag2Used = false;
  let expandedTerms: string[] = [];
  let protectedOrds: number[] = [];
  const r1NewOrds: number[] = [];
  let jevReranked = false;
  const allJevScores = new Map<number, number>();
  const sag2MaxHops = Math.max(1, Math.min(Math.trunc(Number(params.sag2_max_hops ?? 1)), 2));
  let sag2HopsExecuted = 0;
  const mockJevScores =
    params.mock_jev_scores && typeof params.mock_jev_scores === "object"
      ? (params.mock_jev_scores as Record<string, number>)
      : undefined;

  let preJevFiltered = 0;
  const reqJevStats = { cacheHits: 0, scoredCount: 0 };
  const l2JevFloor = minJevScore >= 0.15 ? 0.1 : 0.02;

  const preGateForJev = (
    candidateOrds: number[],
    protectedList: number[],
    limit: number,
    useChannelProtection = false,
  ): { selected: number[]; filteredCount: number } => {
    if (
      largeScale &&
      useChannelProtection &&
      mockJevScores === undefined &&
      !applyScoreThreshold
    ) {
      return selectLargeScaleJevPool(handle, candidateOrds, protectedList, {
        bm25Ords: bm25ChannelOrds,
        sparseOrds: sparseChannelOrds,
        l2Ords: l2ChannelOrds,
        limit,
      });
    }
    if (!applyScoreThreshold || mockJevScores !== undefined || candidateOrds.length <= 12) {
      return { selected: candidateOrds.slice(0, limit), filteredCount: 0 };
    }
    let maxLexVal = 0.0;
    for (const c of candidateOrds) {
      const bs = aggByOrd.get(c)!.bestScore;
      if (bs > maxLexVal) maxLexVal = bs;
    }
    const selected: number[] = [];
    const selectedLocal = new Set<number>();
    for (const c of [...protectedList, ...candidateOrds.slice(0, Math.min(10, limit))]) {
      if (aggByOrd.has(c) && !selectedLocal.has(c)) {
        selectedLocal.add(c);
        selected.push(c);
        if (selected.length >= limit) break;
      }
    }
    if (selected.length < limit) {
      for (const c of candidateOrds.slice(Math.min(10, limit))) {
        if (selectedLocal.has(c)) continue;
        const aggC = aggByOrd.get(c)!;
        const rawC = aggC.bestScore;
        const ratioC = maxLexVal > 0.0 ? rawC / maxLexVal : 0.0;
        if (aggC.layer2Hits > 0 || (ratioC >= 0.28 && rawC >= 1.0)) {
          selectedLocal.add(c);
          selected.push(c);
          if (selected.length >= limit) break;
        }
      }
    }
    const poolPrefix = candidateOrds.slice(0, limit);
    const filteredCount = poolPrefix.filter((c) => !selectedLocal.has(c)).length;
    return { selected: selected.slice(0, limit), filteredCount: Math.max(0, filteredCount) };
  };

  const filterByThreshold = (
    candidateOrds: number[],
    maxLexVal: number,
    isJev: boolean,
  ): number[] => {
    if (!applyScoreThreshold) return candidateOrds;
    const out: number[] = [];
    for (const cord of candidateOrds) {
      const agg = aggByOrd.get(cord)!;
      const rawLex = agg.bestScore;
      const lexRatio = maxLexVal > 0.0 ? rawLex / maxLexVal : 0.0;
      const hasL2 = agg.layer2Hits > 0;
      const jevProb = allJevScores.get(cord);
      if (isJev) {
        if (jevProb !== undefined && jevProb >= minJevScore) {
          out.push(cord);
        } else if (jevProb !== undefined && jevProb >= l2JevFloor && hasL2) {
          out.push(cord);
        }
      } else if ((rawLex >= minRawLexicalScore && lexRatio >= minLexicalRatio) || hasL2) {
        out.push(cord);
      }
    }
    return out;
  };

  const fuseJevRelScores = (
    cands: number[],
    jevScores: Map<number, number>,
    maxLexVal: number,
    maxRrfVal: number,
  ): Map<number, number> => {
    const lexD = maxLexVal > 0.0 ? maxLexVal : 1.0;
    const rrfD = maxRrfVal > 0.0 ? maxRrfVal : 1.0;
    const outScores = new Map<number, number>();
    for (const cord of cands) {
      const agg = aggByOrd.get(cord)!;
      const nlex = agg.bestScore / lexD;
      const rrfR = agg.rrfScore / rrfD;
      const jv = jevScores.get(cord);
      if (jv !== undefined) {
        if (jv >= 0.35) {
          outScores.set(cord, jv + 0.012 * nlex + 0.012 * rrfR);
        } else {
          const scale = Math.max(0.0, 1.0 - jv / 0.35);
          const rawLow =
            0.72 * jv + (0.012 + 0.2 * scale) * nlex + (0.012 + 0.038 * scale) * rrfR;
          outScores.set(cord, Math.min(0.349, rawLow));
        }
      } else {
        outScores.set(cord, Math.min(0.349, 0.2 * nlex + 0.05 * rrfR));
      }
    }
    return outScores;
  };

  if (enableSag2 && enableJevRerank && finalOrds.length > 0 && jevQuery) {
    sag2Used = true;
    const r0Pool = [...finalOrds];
    protectedOrds = selectDocDiverseOrds(handle, r0Pool, JEV_PROTECTED);
    if (mockJevScores === undefined && pooledPrimaryOrds.length > 0) {
      for (const pcord of pooledPrimaryOrds.slice(0, 4)) {
        if (!protectedOrds.includes(pcord)) protectedOrds.push(pcord);
      }
    }
    const r0Gate = preGateForJev(r0Pool, protectedOrds, jevPoolLimit, true);
    preJevFiltered += r0Gate.filteredCount;
    const r0JevScores = await scoreChunkOrdsWithJev(
      handle,
      deps.jevScoreCache,
      deps.jevScoreSections,
      {
        query: jevQuery,
        chunkOrds: r0Gate.selected,
        evidenceOrds: [],
        mockScores: mockJevScores,
        rules: SAG2_JEV_RULES,
        jevStats: reqJevStats,
        signal,
      },
    );

    if (r0JevScores.size > 0) {
      jevReranked = true;
      const r0RankPos = new Map<number, number>();
      r0Pool.forEach((c, idx) => r0RankPos.set(c, idx));
      for (const [c, sc] of r0JevScores.entries()) allJevScores.set(c, sc);

      const nonHubQualified = Array.from(r0JevScores.entries())
        .filter(([c, sc]) => sc >= minJevScore && !handle.isHubOrWikiOrd(c))
        .map(([c]) => c);
      const seedCands =
        nonHubQualified.length >= 2
          ? Array.from(r0JevScores.keys()).filter((c) => !handle.isHubOrWikiOrd(c))
          : Array.from(r0JevScores.keys());
      let seedOrds = seedCands
        .sort((a, b) => {
          const sa = r0JevScores.get(a)!;
          const sb = r0JevScores.get(b)!;
          if (sb !== sa) return sb - sa;
          const ra = r0RankPos.get(a) ?? 1e9;
          const rb = r0RankPos.get(b) ?? 1e9;
          if (ra !== rb) return ra - rb;
          return a - b;
        })
        .slice(0, JEV_SEED_K);

      const expandedSeedOrds = new Set<number>(seedOrds);
      let evidenceOrds = [...seedOrds];
      const allSeenOrds = new Set<number>(r0Pool);
      const poolOrds = [...r0Pool];
      const useSparseSag2 = usedSparseInR0 && sparseAvailable;

      for (let hop = 0; hop < sag2MaxHops; hop++) {
        if (seedOrds.length === 0) break;
        const hopSeedScores = new Map<number, number>();
        for (const c of seedOrds) {
          hopSeedScores.set(c, Math.max(allJevScores.get(c) ?? 1e-6, 1e-6));
        }
        const hopOrigQuery = isFollowupSearch && qiJoined ? qiJoined : origQuery || qiJoined;
        const hopRes = await expandAndRetrieveHop(
          handle,
          {
            origQuery: hopOrigQuery,
            seedOrds,
            seedScores: hopSeedScores,
            seenOrds: allSeenOrds,
            useSparse: useSparseSag2,
            allowedChunkOrds,
            allowedZvecFilter,
            aggByOrd,
            r1Depth: Math.max(topK * 2, r1JevPoolLimit),
            cleanSag2Expansion,
          },
          sag2Deps,
        );
        for (const t of hopRes.expandedTerms) {
          if (!expandedTerms.includes(t)) expandedTerms.push(t);
        }
        let hopNewOrds = hopRes.hopSortedOrds;
        if (allMustNotTerms.size > 0 && hopNewOrds.length > 0) {
          hopNewOrds = hopNewOrds.filter((c) => !matchesMustNot(c, allMustNotTerms));
        }
        if (hopNewOrds.length === 0) break;
        sag2HopsExecuted++;
        for (const c of hopNewOrds) {
          allSeenOrds.add(c);
          if (!poolOrds.includes(c)) poolOrds.push(c);
          r1NewOrds.push(c);
        }

        const bridgeEvidence = Array.from(
          new Set([...evidenceOrds, ...hopNewOrds.slice(0, JEV_SEED_K)]),
        ).slice(0, JEV_SEED_K * 2);
        const hopCandsForEval =
          largeScale && mockJevScores === undefined
            ? selectDocDiverseOrds(handle, hopNewOrds, hopNewOrds.length)
            : hopNewOrds;
        const hopGate = preGateForJev(hopCandsForEval, [], r1JevPoolLimit);
        preJevFiltered += hopGate.filteredCount;

        const evalCap = Math.max(r1JevPoolLimit + JEV_PROTECTED + JEV_SEED_K, JEV_POOL);
        const evalCands = Array.from(
          new Set([...protectedOrds, ...evidenceOrds, ...hopGate.selected]),
        ).slice(0, evalCap);
        if (evalCands.length > 0) {
          const hopJev = await scoreChunkOrdsWithJev(
            handle,
            deps.jevScoreCache,
            deps.jevScoreSections,
            {
              query: jevQuery,
              chunkOrds: evalCands,
              evidenceOrds: bridgeEvidence,
              mockScores: mockJevScores,
              rules: SAG2_JEV_RULES,
              jevStats: reqJevStats,
              signal,
            },
          );
          for (const [c, sc] of hopJev.entries()) allJevScores.set(c, sc);
        }

        const unexpandedRaw = poolOrds.filter((c) => !expandedSeedOrds.has(c));
        const nonHubUnexp = unexpandedRaw.filter(
          (c) => (allJevScores.get(c) ?? 0.0) >= minJevScore && !handle.isHubOrWikiOrd(c),
        );
        const unexpandedCands =
          nonHubUnexp.length >= 2
            ? unexpandedRaw.filter((c) => !handle.isHubOrWikiOrd(c))
            : unexpandedRaw;
        seedOrds = unexpandedCands
          .sort((a, b) => {
            const ja = allJevScores.get(a) ?? 0.0;
            const jb = allJevScores.get(b) ?? 0.0;
            if (jb !== ja) return jb - ja;
            const ra = aggByOrd.get(a)!.rrfScore;
            const rb = aggByOrd.get(b)!.rrfScore;
            if (rb !== ra) return rb - ra;
            return a - b;
          })
          .slice(0, JEV_SEED_K);
        for (const s of seedOrds) expandedSeedOrds.add(s);
        evidenceOrds = poolOrds
          .filter((c) => allJevScores.has(c))
          .sort((a, b) => {
            const ja = allJevScores.get(a)!;
            const jb = allJevScores.get(b)!;
            if (jb !== ja) return jb - ja;
            const ra = aggByOrd.get(a)!.rrfScore;
            const rb = aggByOrd.get(b)!.rrfScore;
            if (rb !== ra) return rb - ra;
            return a - b;
          })
          .slice(0, JEV_SEED_K * 2);
      }

      let maxPoolLex = 0.0;
      for (const c of poolOrds) {
        const bs = aggByOrd.get(c)!.bestScore;
        if (bs > maxPoolLex) maxPoolLex = bs;
      }
      const admittedPool = filterByThreshold(poolOrds, maxPoolLex, true);
      let maxRrf = 0.0;
      for (const c of admittedPool) {
        const r = aggByOrd.get(c)!.rrfScore;
        if (r > maxRrf) maxRrf = r;
      }
      if (maxRrf <= 0) maxRrf = 1.0;

      const relScores = fuseJevRelScores(admittedPool, allJevScores, maxPoolLex, maxRrf);
      finalOrds = rankDpp(handle, admittedPool, {
        protectedHead: [],
        relScores,
        aggByOrd,
        topK: effectiveTopK,
      });
      finalOrds = protectTopExactLexicalBridges(handle, {
        finalOrds,
        r0SourcePool: r0Pool,
        admittedPool,
        allJevScores,
        relScores,
        aggByOrd,
        maxPoolLex,
        topK: effectiveTopK,
        isMockJev: mockJevScores !== undefined,
        applyScoreThreshold,
      });
    } else {
      let maxR0Lex = 0.0;
      for (const c of r0Pool) {
        const bs = aggByOrd.get(c)!.bestScore;
        if (bs > maxR0Lex) maxR0Lex = bs;
      }
      finalOrds = filterByThreshold(r0Pool, maxR0Lex, false).slice(0, effectiveTopK);
    }
  } else if (enableSag2 && finalOrds.length > 0) {
    sag2Used = true;
    const r1Res = await runSag2Round1AndFuse(
      handle,
      {
        origQuery: isFollowupSearch && qiJoined ? qiJoined : origQuery,
        profilesToRun,
        allowedChunkOrds,
        allowedZvecFilter,
        r0RankedPool: finalOrds,
        aggByOrd,
        topK: effectiveTopK,
        cleanSag2Expansion,
      },
      sag2Deps,
    );
    expandedTerms = r1Res.expandedTerms;
    protectedOrds = r1Res.protectedOrds;
    r1NewOrds.push(...r1Res.r1NewOrds);
    finalOrds = r1Res.finalOrds;
    if (r1NewOrds.length > 0) sag2HopsExecuted = 1;
    if (applyScoreThreshold && finalOrds.length > 0) {
      let maxSagLex = 0.0;
      for (const c of finalOrds) {
        const bs = aggByOrd.get(c)!.bestScore;
        if (bs > maxSagLex) maxSagLex = bs;
      }
      finalOrds = filterByThreshold(finalOrds, maxSagLex, false).slice(0, effectiveTopK);
    }
  } else if (enableJevRerank && finalOrds.length > 0) {
    const poolForJev = [...finalOrds];
    let jevTopK = Math.max(
      1,
      Math.min(
        Math.trunc(
          Number(params.jev_top_k ?? (largeScale ? jevPoolLimit : poolForJev.length)),
        ),
        poolForJev.length,
      ),
    );
    if (largeScale) jevTopK = Math.min(poolForJev.length, Math.max(jevTopK, jevPoolLimit));
    const pooledProt = mockJevScores === undefined ? pooledPrimaryOrds.slice(0, 3) : [];
    const gate = preGateForJev(poolForJev, pooledProt, jevTopK, true);
    preJevFiltered += gate.filteredCount;

    if (jevQuery && gate.selected.length > 0) {
      const jevMap = await scoreChunkOrdsWithJev(
        handle,
        deps.jevScoreCache,
        deps.jevScoreSections,
        {
          query: jevQuery,
          chunkOrds: gate.selected,
          evidenceOrds: [],
          mockScores: mockJevScores,
          rules: DEFAULT_JEV_RULES,
          jevStats: reqJevStats,
          signal,
        },
      );
      if (jevMap.size > 0) {
        for (const [c, sc] of jevMap.entries()) allJevScores.set(c, sc);
        jevReranked = true;
        let maxPoolLex = 0.0;
        for (const c of poolForJev) {
          const bs = aggByOrd.get(c)!.bestScore;
          if (bs > maxPoolLex) maxPoolLex = bs;
        }
        const head = filterByThreshold(gate.selected, maxPoolLex, true);
        let maxRrf = 0.0;
        for (const c of head) {
          const r = aggByOrd.get(c)!.rrfScore;
          if (r > maxRrf) maxRrf = r;
        }
        if (maxRrf <= 0) maxRrf = 1.0;

        const relScores = fuseJevRelScores(head, jevMap, maxPoolLex, maxRrf);
        const rankedHead = rankDpp(handle, head, {
          protectedHead: [],
          relScores,
          aggByOrd,
          topK: Math.min(effectiveTopK, head.length),
        });
        const tail = applyScoreThreshold ? [] : poolForJev.slice(jevTopK);
        finalOrds = [...rankedHead, ...tail].slice(0, effectiveTopK);
        if (mockJevScores === undefined) {
          finalOrds = protectTopExactLexicalBridges(handle, {
            finalOrds,
            r0SourcePool: poolForJev,
            admittedPool: finalOrds,
            allJevScores,
            relScores,
            aggByOrd,
            maxPoolLex,
            topK: effectiveTopK,
            isMockJev: false,
            applyScoreThreshold,
          });
        }
      } else {
        let maxPoolLex = 0.0;
        for (const c of poolForJev) {
          const bs = aggByOrd.get(c)!.bestScore;
          if (bs > maxPoolLex) maxPoolLex = bs;
        }
        finalOrds = filterByThreshold(poolForJev, maxPoolLex, false).slice(0, effectiveTopK);
      }
    } else {
      let maxPoolLex = 0.0;
      for (const c of poolForJev) {
        const bs = aggByOrd.get(c)!.bestScore;
        if (bs > maxPoolLex) maxPoolLex = bs;
      }
      finalOrds = filterByThreshold(poolForJev, maxPoolLex, false).slice(0, effectiveTopK);
    }
  } else {
    const selectedPool = selectDocDiverseOrds(
      handle,
      finalOrds,
      applyScoreThreshold ? finalOrds.length : effectiveTopK,
    );
    let maxSelLex = 0.0;
    for (const c of selectedPool) {
      const bs = aggByOrd.get(c)!.bestScore;
      if (bs > maxSelLex) maxSelLex = bs;
    }
    finalOrds = filterByThreshold(selectedPool, maxSelLex, false).slice(0, effectiveTopK);
  }

  const protectedSeedDocIds = sag2Used
    ? Array.from(new Set(protectedOrds.map((c) => handle.chunks[c]!.doc_id)))
    : [];
  finalOrds = finalOrds.filter((c) => !handle.isWikiCardOrd(c));

  // Wiki card surfacing
  const matchedWikiCards: Array<Record<string, unknown>> = [];
  const seenWikiDocs = new Set<string>();
  if (wikiCands.length > 0) {
    const qFull = `${origQuery} ${qiJoined}`.trim();
    const qLow = qFull.toLowerCase();
    const mentionedHerbProds = new Set<string>();
    for (const did of handle.docs.keys()) {
      if (did.startsWith("herb_map/")) {
        const prod = did.slice("herb_map/".length);
        if (qLow.includes(prod.toLowerCase())) mentionedHerbProds.add(prod);
      }
    }
    const mentionedProdsLow = new Set(Array.from(mentionedHerbProds).map((p) => p.toLowerCase()));
    const qToks = new Set(sag2Tokens(qFull));
    const admittedDocIds = new Set(
      finalOrds.slice(0, effectiveTopK).map((c) => handle.chunks[c]!.doc_id),
    );
    const strongDocIds = new Set(
      finalOrds
        .slice(0, 6)
        .filter((c) => (allJevScores.get(c) ?? 0.0) >= 0.4)
        .map((c) => handle.chunks[c]!.doc_id),
    );
    const zeroQualified = finalOrds.length === 0;
    const allowedWikiTypes = new Set(
      zeroQualified
        ? ["entity_evolution", "homonym_disambiguation", "issue_directory"]
        : ["entity_evolution", "homonym_disambiguation"],
    );

    for (const wcord of wikiCands) {
      const wmeta = handle.chunks[wcord]!;
      const wdid = wmeta.doc_id;
      if (seenWikiDocs.has(wdid)) continue;
      seenWikiDocs.add(wdid);
      const wdoc = handle.docs.get(wdid);
      const wnm = wdoc ? wdoc.native_metadata : {};
      const wtype = String(wnm.wiki_card_type ?? "");
      if (!allowedWikiTypes.has(wtype)) continue;
      const wagg = aggByOrd.get(wcord)!;
      const wLex = wagg.bestScore;
      const wRatio = maxLexForWiki > 0.0 ? wLex / maxLexForWiki : 0.0;
      if (wLex < 2.0 || wRatio < 0.28) continue;
      let linked = parseLinkedDocIds(wnm);
      if (mentionedHerbProds.size > 0 && linked.length > 0) {
        linked = linked.filter((lid) =>
          Array.from(mentionedHerbProds).some((p) => lid.startsWith(`${p}/`)),
        );
        if (linked.length === 0) continue;
      }
      if (jevReranked) {
        let cleanTitle = String(wmeta.title || "").replace(
          /^(?:#+\s*)?(?:\[Entity Wiki\]|\[Disambiguation\]\s*'?|\[Issue Directory\]|Disambiguation:|Entity Wiki:)\s*/i,
          "",
        );
        cleanTitle = cleanTitle.replace(/'\s*Tracks\s*&\s*Scopes$/, "").trim();
        const coreTitle = cleanTitle.replace(/\s*\([^)]*\)\s*$/, "").trim();
        const entToks = sag2Tokens(coreTitle || cleanTitle).filter(
          (t) =>
            t !== "wix" &&
            t !== "herb" &&
            t !== "force" &&
            t !== "the" &&
            t !== "and" &&
            !mentionedProdsLow.has(t),
        );
        const titleOverlap = entToks.filter((t) => qToks.has(t)).length;
        const hasTitleMatch =
          entToks.length > 0 &&
          (titleOverlap === entToks.length ||
            (titleOverlap >= 1 && wRatio >= 0.35) ||
            titleOverlap >= 2);
        const strongLinks = linked.filter(
          (lid) => strongDocIds.has(lid) || admittedDocIds.has(lid),
        ).length;
        const highLexMatch = wRatio >= 0.5 && wLex >= 3.5;
        const highConfRescue = zeroQualified && wRatio >= 0.4;
        if (!(hasTitleMatch || strongLinks >= 1 || highLexMatch || highConfRescue)) continue;
      }
      const rawTxt = handle.readChunkText(wmeta).trim();
      let preview = rawTxt;
      if (rawTxt.length > 700) {
        const head = rawTxt.slice(0, 695);
        const sp = head.lastIndexOf(" ");
        preview = `${sp >= 0 ? head.slice(0, sp) : head} ...`;
      }
      matchedWikiCards.push({
        doc_id: wdid,
        doc_title: wmeta.title,
        wiki_card_type: wtype,
        preview,
        linked_doc_ids: linked.slice(0, 12),
        lexical_score: roundNum(wLex, 4),
      });
      if (matchedWikiCards.length >= 5) break;
    }
  }

  let finalMaxLex = 0.0;
  const maxSrc = finalOrds.length > 0 ? finalOrds : Array.from(aggByOrd.keys());
  for (const c of maxSrc) {
    const bs = aggByOrd.get(c)!.bestScore;
    if (bs > finalMaxLex) finalMaxLex = bs;
  }

  const kwicQueryTokens = origQuery ? Array.from(new Set(sag2Tokens(origQuery))) : [];
  const results = finalOrds.slice(0, effectiveTopK).map((cord) => {
    const meta = handle.chunks[cord]!;
    const agg = aggByOrd.get(cord)!;
    const normLex = finalMaxLex > 0.0 ? roundNum(agg.bestScore / finalMaxLex, 4) : 0.0;
    const jevSc = allJevScores.get(cord);
    return {
      chunk_id: meta.chunk_id,
      doc_id: meta.doc_id,
      doc_title: meta.title,
      section_id: meta.section_id,
      heading_path: meta.heading_path,
      byte_range: [meta.start_byte, meta.end_byte],
      matched_qi_ids: agg.qiIds,
      ...(agg.matchedConditionId !== null
        ? { matched_condition_id: agg.matchedConditionId }
        : {}),
      strictness_tier: agg.bestTier,
      lexical_score: roundNum(agg.bestScore, 4),
      norm_lexical_score: normLex,
      ...(jevSc !== undefined ? { jev_score: roundNum(jevSc, 4) } : {}),
      rrf_score: roundNum(agg.rrfScore, 6),
      matched_anchors: agg.anchors.slice(0, 6),
      preview_snippet: buildPreviewSnippet(handle, meta, agg.anchors, kwicQueryTokens),
      ...(meta.epistemic_hint !== null ? { epistemic_hint: meta.epistemic_hint } : {}),
    };
  });

  let strongGe05 = 0;
  let moderate02505 = 0;
  let weak015025 = 0;
  let noiseLt015 = 0;
  for (const sc of allJevScores.values()) {
    if (sc >= 0.5) strongGe05++;
    else if (sc >= 0.25) moderate02505++;
    else if (sc >= 0.15) weak015025++;
    else noiseLt015++;
  }

  const quotaSelectedChunkIds: Record<string, string[]> = {};
  for (const [qiIdxStr, cids] of Object.entries(quotaSelected)) {
    quotaSelectedChunkIds[qiIdxStr] = cids
      .slice(0, effectiveTopK)
      .map((c) => handle.chunks[c]!.chunk_id);
  }

  const elapsedMs = performance.now() - started;
  return {
    corpus_version: handle.corpusVersion,
    profile,
    lexical_profile_id: profile,
    merge_policy: mergePolicy,
    top_k: effectiveTopK,
    total_candidates: aggByOrd.size,
    layer2_hits: layer2TotalHits,
    local_window_hits: localWindowHits,
    ...(localWindowExplain.length > 0 ? { local_window_explain: localWindowExplain } : {}),
    jev_reranked: jevReranked,
    threshold_applied: applyScoreThreshold,
    qualified_candidates: results.length,
    sag2_used: sag2Used,
    sag2_hops_executed: sag2HopsExecuted,
    expanded_terms: expandedTerms,
    protected_seed_doc_ids: protectedSeedDocIds,
    matched_wiki_cards: matchedWikiCards,
    jev_band_counts: {
      strong_ge_05: strongGe05,
      moderate_025_05: moderate02505,
      weak_015_025: weak015025,
      noise_lt_015: noiseLt015,
      pre_jev_filtered: preJevFiltered,
      jev_cache_hits: reqJevStats.cacheHits,
      jev_scored_count: reqJevStats.scoredCount,
    },
    fusion_trace: {
      top1_protected: false,
      sag2_used: sag2Used,
      sag2_max_hops: sag2Used ? sag2MaxHops : 0,
      sag2_hops_executed: sag2HopsExecuted,
      sag2_protected_count: sag2Used ? JEV_PROTECTED : 0,
      sag2_expanded_count: expandedTerms.length,
      sag2_r1_new_candidates: r1NewOrds.length,
      protected_seed_chunk_ids: protectedOrds.map((c) => handle.chunks[c]!.chunk_id),
      per_qi_counts: perQiRanked.map((lst) => lst.length),
      ...(adaptiveWeightsTrace.length > 0
        ? { adaptive_channel_weights: adaptiveWeightsTrace }
        : {}),
      quota_selected_chunk_ids: quotaSelectedChunkIds,
    },
    results,
    latency_ms: roundNum(elapsedMs, 2),
  };
}

function abScore(agg: CandAgg): number {
  return agg.bestScore;
}
