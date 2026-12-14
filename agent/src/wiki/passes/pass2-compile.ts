/**
 * Pass 2: Intra-partition coreference clarification & local entity Wiki node compilation (`wiki/passes/pass2-compile.ts`).
 */

import { createHash } from "node:crypto";
import {
  GENERIC_RESOLUTION_STOPWORDS,
  LineByteIndex,
  mapWithConcurrency,
  normPhrase,
  parseJsonObject,
  parseSortableIsoDate,
  PASS234_DEFAULT_EFFORT,
  pyCmpStr,
  SHARED_MEDIA_LINE_RE,
  slugify,
} from "../common.ts";
import { WikiCachedLlmClient, WikiFatalLlmError } from "../llm-client.ts";
import type {
  LocalWikiNode,
  Pass1UnitResult,
  ResolvedPartitionLink,
  SourceCatalogItem,
  WikiCorpusDoc,
  WikiEvolutionItem,
  WikiOpenItem,
  WikiProcedureItem,
  WikiSharedMediaItem,
  WikiSnapshotItem,
} from "../models.ts";
import type { ParsedFactCacheEntry, PartitionPlan, SlidingWindowUnit } from "../planner.ts";
import { consolidateSameNameNodes } from "./pass3-resolve.ts";

export const PASS2_SYSTEM_PROMPT = `You are compiling a Local Hippocampal Knowledge Graph &
Entity Wiki for a SINGLE isolated partition (one multi-session conversation, one user history,
one document, or one workspace artifact group).

Input contains:
1. \`<source_catalog>\`: Numbered ground-truth source references \`R1\`, \`R2\`, ... mapping to exact
   raw \`[doc_id#Lstart-Lend]\` spans.
2. \`<chronological_windows>\`: Pass-1 extracted summaries, entities, episodic events, semantic
   attributes, procedures, and unresolved references across turns/sections.

Tasks:
1. **Intra-Partition Coreference & State Resolution**:
   - Unify all aliases, codenames, and unresolved references pointing to the SAME subject inside
     this partition (e.g., \`"the diving spot"\` in session_29 -> \`"Phuket"\` in session_27;
     \`"the updated policy"\` -> canonical feature name).
   - Resolve counterfactual or chronological overwrites: if a later event (\`later iso_date\` or
     higher \`episode_index\`) updates or contradicts an earlier state/value, mark the newer value
     as \`Current Snapshot\` and preserve the earlier value as \`SUPERSEDED\` (along with initial causal
     origin) in \`chronological_evolution\` with explicit rationale!
   - Track failure & retry loops explicitly using the 6-state lifecycle (\`PROPOSED\`, \`IN_PROGRESS\`,
     \`ATTEMPT_FAILED\`, \`REPEATED_FAILURE\`, \`SUPERSEDED\`, \`COMPLETED_SUCCEEDED\`), preserving failed
     attempts cleanly so dead ends are never mistaken for confirmed facts.
   - Preserve per-instance chronicle completeness: keep BOTH executive overview
     (\`identity_definition\`) AND a directory-style entry in \`chronological_evolution\` for EVERY
     distinct recurring instance (every individual game/match, hike, trip, artwork, book, release)
     with exact \`source_ref_ids\` — NEVER collapse instances into vague summaries.
   - Extract all \`[SharedMedia ...]\` / \`[Shared Image: ...]\` visual attachments into
     \`shared_media\` (who shared it, visual description, date/context, exact \`source_ref_ids\`).
   - Keep genuinely distinct homonyms separated (\`disambiguation_note\`).
2. **Resonance Selection**:
   - Compile a \`wiki_node\` ONLY for important entities/projects meeting ANY resonance criterion:
     (a) mentioned across >= 2 distinct sessions/windows/docs, OR
     (b) >= 3 substantive facts/events, OR
     (c) has any state change / \`DECIDED\` / \`FAILED\` / \`SUPERSEDED\` reversal, OR
     (d) has a multi-step procedure / exception rule, OR
     (e) shared visual media (\`[SharedMedia ...]\`).
3. **Strict Citation Grounding**:
   - EVERY claim in \`current_snapshot\`, \`chronological_evolution\`, \`shared_media\`,
     \`procedures_and_exceptions\`, and \`open_items\` MUST cite exact IDs from \`<source_catalog>\`
     (e.g., \`["R3", "R7"]\`). NEVER invent ref IDs or copy unsupplied facts.
   - NEVER promote an \`assistant_proposal\` (\`PROPOSAL_ONLY\`) or \`FAILED\` path to \`CONFIRMED_FACT\`!

Return STRICT JSON only:
{
  "resolved_links": [
    {"from_doc_id": "...", "to_doc_id": "...", "entity": "...", "note": "same entity reason"}
  ],
  "wiki_nodes": [
    {
      "canonical_name": "...",
      "entity_type": "PERSON|PROJECT_OR_WORKSTREAM|PRODUCT_OR_FEATURE|PLACE_OR_ORG|CONCEPT",
      "aliases": ["..."],
      "identity_definition": "1-2 sentences defining who/what this entity is inside this partition",
      "disambiguation_note": "Optional distinction from similar-named entities here, else ''",
      "current_snapshot": [
        {
          "claim": "...",
          "state": "CONFIRMED_FACT|DECIDED|COMPLETED_SUCCEEDED|PROPOSED|IN_PROGRESS|ATTEMPT_FAILED|REPEATED_FAILURE|SUPERSEDED",
          "source_ref_ids": ["R1"]
        }
      ],
      "chronological_evolution": [
        {
          "iso_date": "YYYY-MM-DD",
          "display_time": "...",
          "event_or_change": "...",
          "state": "...",
          "actor": "...",
          "rationale": "...",
          "source_ref_ids": ["R1"]
        }
      ],
      "shared_media": [
        {"display_time": "...", "actor": "...", "description": "...", "source_ref_ids": ["R5"]}
      ],
      "procedures_and_exceptions": [
        {"condition": "...", "steps": "...", "exceptions": "...", "source_ref_ids": ["R2"]}
      ],
      "open_items": [
        {"item": "...", "owner": "...", "deadline": "...", "source_ref_ids": ["R4"]}
      ]
    }
  ]
}`;

export const PASS2_PROMPT_SHA = createHash("sha256")
  .update(PASS2_SYSTEM_PROMPT, "utf-8")
  .digest("hex");

export function buildPartitionDigestAndCatalog(options: {
  partWindows: readonly SlidingWindowUnit[];
  pass1Results: ReadonlyMap<string, Pass1UnitResult>;
  lineIndexes: ReadonlyMap<string, LineByteIndex>;
  docsById: ReadonlyMap<string, WikiCorpusDoc>;
}): { digest: string; catalog: Record<string, SourceCatalogItem> } {
  const { partWindows, pass1Results, lineIndexes, docsById } = options;
  const catalog: Record<string, SourceCatalogItem> = {};
  const refByKey = new Map<string, string>();
  let nextRefIdx = 1;

  const registerRef = (did: string, l1: number, l2: number, sb: number, eb: number): string => {
    const k = `${did}\0${l1}\0${l2}`;
    const existing = refByKey.get(k);
    if (existing) return existing;
    const rid = `R${nextRefIdx}`;
    nextRefIdx += 1;
    const lidx = lineIndexes.get(did)!;
    const excerpt = lidx.lines.slice(Math.max(0, l1 - 1), Math.min(lidx.numLines, l2)).join("\n").slice(0, 420);
    catalog[rid] = {
      refId: rid,
      docId: did,
      startLine: l1,
      endLine: l2,
      startByte: sb,
      endByte: eb,
      rawExcerpt: excerpt,
    };
    refByKey.set(k, rid);
    return rid;
  };

  const orderedWs = [...partWindows].sort((a, b) => {
    if (a.orderKey[0] !== b.orderKey[0]) return a.orderKey[0] - b.orderKey[0];
    if (a.orderKey[1] !== b.orderKey[1]) return pyCmpStr(a.orderKey[1], b.orderKey[1]);
    return a.orderKey[2] - b.orderKey[2];
  });

  const winBlocks: string[] = [];
  for (const w of orderedWs) {
    const p1 = pass1Results.get(w.unitId);
    if (!p1) continue;

    const windowMedia: Array<[string, number, number, number, string]> = [];
    for (const s of w.docSlices) {
      const lidxS = lineIndexes.get(s.docId)!;
      const limit = Math.min(s.endLine, lidxS.numLines);
      for (let lnNo = s.startLine; lnNo <= limit; lnNo += 1) {
        const lnTxt = lidxS.lines[lnNo - 1]!.trim();
        if (SHARED_MEDIA_LINE_RE.test(lnTxt)) {
          const [sbM, ebM] = lidxS.spanBytes(lnNo, lnNo);
          windowMedia.push([s.docId, lnNo, sbM, ebM, lnTxt.slice(0, 340)]);
        }
      }
    }

    if (
      !p1.hasSubstantiveMemory &&
      p1.episodicEvents.length === 0 &&
      p1.proceduralRules.length === 0 &&
      windowMedia.length === 0
    ) {
      continue;
    }

    const defaultLidx = lineIndexes.get(w.defaultLineDocId)!;
    const [defSb, defEb] = defaultLidx.spanBytes(w.defaultStartLine, w.defaultEndLine);
    const winRid = registerRef(w.defaultLineDocId, w.defaultStartLine, w.defaultEndLine, defSb, defEb);
    const titleS = String(docsById.get(w.primaryDocId)?.title ?? "");

    const lines: string[] = [
      `### Window [${winRid}] doc=${w.primaryDocId} | date=${w.anchorIso} | title=${titleS}`,
      `- Summary: ${p1.windowSummary}`,
    ];
    if (p1.entities.length > 0) {
      const entDesc = p1.entities
        .slice(0, 10)
        .map((e) => `${e.canonical_name} (${e.entity_type}: ${e.brief_definition.slice(0, 80)})`)
        .join("; ");
      lines.push(`- Entities: ${entDesc}`);
    }
    for (const ev of p1.episodicEvents) {
      const rid = registerRef(ev.doc_id, ev.start_line, ev.end_line, ev.start_byte, ev.end_byte);
      const rat = ev.rationale ? ` | rationale=${ev.rationale}` : "";
      const evDt = ev.iso_date || w.anchorIso;
      lines.push(
        `- Event [${rid}] [${evDt} | ${ev.state} | ${ev.origin} | by=${ev.speaker_or_actor}]: ${ev.fact}${rat}`,
      );
    }
    for (const sa of p1.semanticAttributes) {
      const rid = registerRef(sa.doc_id, sa.start_line, sa.end_line, sa.start_byte, sa.end_byte);
      const cond = sa.scope_condition ? ` (when ${sa.scope_condition})` : "";
      lines.push(`- Attr [${rid}] ${sa.subject}.${sa.attribute} = ${sa.value}${cond}`);
    }
    for (const pr of p1.proceduralRules) {
      const rid = registerRef(pr.doc_id, pr.start_line, pr.end_line, pr.start_byte, pr.end_byte);
      lines.push(
        `- Procedure [${rid}] ${pr.title}: IF [${pr.trigger_condition}] -> DO [${pr.action_steps}] | EXCEPTIONS [${pr.exceptions_or_guardrails}]`,
      );
    }
    for (const [didM, lnNoM, sbM, ebM, txtM] of windowMedia) {
      const ridM = registerRef(didM, lnNoM, lnNoM, sbM, ebM);
      lines.push(`- SharedMedia [${ridM}] [${w.anchorIso}]: ${txtM}`);
    }
    if (p1.unresolvedReferences.length > 0) {
      lines.push(`- UnresolvedRefs: ${p1.unresolvedReferences.join(", ")}`);
    }
    winBlocks.push(lines.join("\n"));
  }

  const catLines = Object.entries(catalog).map(
    ([rid, item]) =>
      `${rid}: ${item.docId}#L${item.startLine}-L${item.endLine} (bytes ${item.startByte}..${item.endByte})`,
  );
  const digest =
    "<source_catalog>\n" +
    catLines.join("\n") +
    "\n</source_catalog>\n\n<chronological_windows>\n" +
    winBlocks.join("\n\n") +
    "\n</chronological_windows>";

  return { digest, catalog };
}

export function materializeLocalNode(options: {
  pk: string;
  scopeGroup: string;
  nd: unknown;
  catalog: Readonly<Record<string, SourceCatalogItem>>;
}): LocalWikiNode | null {
  const { pk, scopeGroup, nd, catalog } = options;
  if (!nd || typeof nd !== "object" || Array.isArray(nd)) return null;
  const raw = nd as Record<string, unknown>;
  const cname = String(raw.canonical_name ?? "").trim();
  if (!cname) return null;

  const validRefs = new Set(Object.keys(catalog));
  const linkedDocs: string[] = [];

  const keepRefs = (rawList: unknown): string[] => {
    const kept: string[] = [];
    if (!Array.isArray(rawList)) return kept;
    for (const r of rawList) {
      const rs = String(r).trim();
      if (validRefs.has(rs) && !kept.includes(rs)) {
        kept.push(rs);
        const did = catalog[rs]!.docId;
        if (!linkedDocs.includes(did)) linkedDocs.push(did);
      }
    }
    return kept;
  };

  const snap: WikiSnapshotItem[] = [];
  for (const item of Array.isArray(raw.current_snapshot) ? raw.current_snapshot : []) {
    if (!item || typeof item !== "object" || Array.isArray(item)) continue;
    const it = item as Record<string, unknown>;
    const refs = keepRefs(it.source_ref_ids);
    const claim = String(it.claim ?? "").trim();
    if (claim && refs.length > 0) {
      snap.push({
        claim,
        state: String(it.state ?? "CONFIRMED_FACT"),
        source_ref_ids: refs,
      });
    }
  }

  const evo: WikiEvolutionItem[] = [];
  for (const item of Array.isArray(raw.chronological_evolution) ? raw.chronological_evolution : []) {
    if (!item || typeof item !== "object" || Array.isArray(item)) continue;
    const it = item as Record<string, unknown>;
    const refs = keepRefs(it.source_ref_ids);
    const desc = String(it.event_or_change ?? "").trim();
    if (desc && refs.length > 0) {
      const rawDt = String(it.iso_date ?? it.display_time ?? "");
      const anchor = catalog[refs[0]!]!.docId;
      evo.push({
        iso_date: parseSortableIsoDate(rawDt, parseSortableIsoDate(anchor)),
        display_time: String(it.display_time ?? rawDt).trim(),
        event_or_change: desc,
        state: String(it.state ?? "CONFIRMED_FACT").trim(),
        actor: String(it.actor ?? "").trim(),
        rationale: String(it.rationale ?? "").trim(),
        source_ref_ids: refs,
      });
    }
  }
  evo.sort((a, b) => {
    if (a.iso_date !== b.iso_date) return pyCmpStr(a.iso_date, b.iso_date);
    return pyCmpStr(a.source_ref_ids[0]!, b.source_ref_ids[0]!);
  });

  const procs: WikiProcedureItem[] = [];
  for (const item of Array.isArray(raw.procedures_and_exceptions)
    ? raw.procedures_and_exceptions
    : []) {
    if (!item || typeof item !== "object" || Array.isArray(item)) continue;
    const it = item as Record<string, unknown>;
    const refs = keepRefs(it.source_ref_ids);
    const steps = String(it.steps ?? "").trim();
    if (steps && refs.length > 0) {
      procs.push({
        condition: String(it.condition ?? "").trim(),
        steps,
        exceptions: String(it.exceptions ?? "").trim(),
        source_ref_ids: refs,
      });
    }
  }

  const opens: WikiOpenItem[] = [];
  for (const item of Array.isArray(raw.open_items) ? raw.open_items : []) {
    if (!item || typeof item !== "object" || Array.isArray(item)) continue;
    const it = item as Record<string, unknown>;
    const refs = keepRefs(it.source_ref_ids);
    const txt = String(it.item ?? "").trim();
    if (txt && refs.length > 0) {
      opens.push({
        item: txt,
        owner: String(it.owner ?? "").trim(),
        deadline: String(it.deadline ?? "").trim(),
        source_ref_ids: refs,
      });
    }
  }

  const media: WikiSharedMediaItem[] = [];
  for (const item of Array.isArray(raw.shared_media) ? raw.shared_media : []) {
    if (!item || typeof item !== "object" || Array.isArray(item)) continue;
    const it = item as Record<string, unknown>;
    const refs = keepRefs(it.source_ref_ids);
    const desc = String(it.description ?? it.caption ?? "").trim();
    if (desc && refs.length > 0) {
      media.push({
        display_time: String(it.display_time ?? "").trim(),
        actor: String(it.actor ?? "").trim(),
        description: desc,
        source_ref_ids: refs,
      });
    }
  }

  if (
    linkedDocs.length === 0 ||
    (snap.length === 0 &&
      evo.length === 0 &&
      procs.length === 0 &&
      opens.length === 0 &&
      media.length === 0)
  ) {
    return null;
  }

  const aliasesRaw = Array.isArray(raw.aliases) ? raw.aliases : [];
  const aliases = Array.from(
    new Set([cname, ...aliasesRaw.map((a) => String(a).trim()).filter(Boolean)]),
  );
  const idSeed = `${cname}\0${linkedDocs[0] ?? ""}`;
  const hName = createHash("sha1").update(idSeed, "utf-8").digest("hex").slice(0, 6);
  const nodeId = `${pk}::${slugify(cname)}_${hName}`;

  const sourceMap: Record<string, SourceCatalogItem> = {};
  for (const r of [
    ...snap.flatMap((x) => x.source_ref_ids),
    ...evo.flatMap((x) => x.source_ref_ids),
    ...procs.flatMap((x) => x.source_ref_ids),
    ...opens.flatMap((x) => x.source_ref_ids),
    ...media.flatMap((x) => x.source_ref_ids),
  ]) {
    sourceMap[r] = catalog[r]!;
  }

  return {
    nodeId,
    partitionKey: pk,
    scopeGroup,
    canonicalName: cname,
    entityType: String(raw.entity_type ?? "CONCEPT_OR_EVENT").trim(),
    aliases,
    identityDefinition: String(raw.identity_definition ?? "").trim(),
    disambiguationNote: String(raw.disambiguation_note ?? "").trim(),
    currentSnapshot: snap,
    chronologicalEvolution: evo,
    proceduresAndExceptions: procs,
    openItems: opens,
    linkedDocIds: linkedDocs,
    sourceMap,
    sharedMedia: media,
  };
}

type FactRow = [number, string, number, number, number, string]; // [epIdx, did, lnNo, sb, eb, ftxt]

async function compileMabFactConsolidationPartition(options: {
  pk: string;
  dids: readonly string[];
  parsedFactCache: Readonly<Record<string, ParsedFactCacheEntry>>;
  lineIndexes: ReadonlyMap<string, LineByteIndex>;
  client: WikiCachedLlmClient;
  model: string;
  maxWorkers: number;
}): Promise<{ nodes: LocalWikiNode[]; links: ResolvedPartitionLink[] }> {
  const { pk, dids, parsedFactCache, lineIndexes, client, model, maxWorkers } = options;
  const subjToRows = new Map<string, FactRow[]>();
  const subjRe = /\b(?:[A-Z][A-Za-z0-9'.-]+(?:\s+(?:of|the|de|la|von|and)?\s*[A-Z0-9][A-Za-z0-9'.-]+){0,4})\b/g;

  for (const did of dids) {
    const info = parsedFactCache[did];
    if (!info) continue;
    const epIdx = Number(info.episode_index);
    const lidx = lineIndexes.get(did)!;
    for (const [lnNo, _num, ftxt] of info.facts) {
      const [sb, eb] = lidx.spanBytes(lnNo, lnNo);
      const row: FactRow = [epIdx, did, lnNo, sb, eb, ftxt];
      for (const m of ftxt.matchAll(subjRe)) {
        const cand = normPhrase(m[0]!);
        if (cand.length >= 4 && !GENERIC_RESOLUTION_STOPWORDS.has(cand)) {
          const arr = subjToRows.get(cand) ?? [];
          arr.push(row);
          subjToRows.set(cand, arr);
        }
      }
    }
  }

  const candidateClusters: Array<[string, FactRow[]]> = [];
  const seenRowSets = new Set<string>();
  const sortedEntries = Array.from(subjToRows.entries()).sort((a, b) => {
    const da = new Set(a[1].map((r) => r[1])).size;
    const db = new Set(b[1].map((r) => r[1])).size;
    return da !== db ? db - da : pyCmpStr(a[0], b[0]);
  });

  for (const [subj, rows] of sortedEntries) {
    const epDocs = new Set(rows.map((r) => r[1]));
    if (epDocs.size < 2 || rows.length > 16) continue;
    const sig = Array.from(new Set(rows.map((r) => `${r[1]}#${r[2]}`)))
      .sort()
      .join("|");
    if (seenRowSets.has(sig)) continue;
    seenRowSets.add(sig);
    candidateClusters.push([
      subj,
      [...rows].sort((a, b) => (a[0] !== b[0] ? a[0] - b[0] : a[2] - b[2])),
    ]);
  }

  if (candidateClusters.length === 0) {
    return { nodes: [], links: [] };
  }

  const starts: number[] = [];
  for (let s = 0; s < candidateClusters.length; s += 15) {
    starts.push(s);
  }
  const sg = pk.split("::").pop() ?? pk;

  const batchNodesList = await mapWithConcurrency(starts, maxWorkers, async (cStart) => {
    const batch = candidateClusters.slice(cStart, cStart + 15);
    const catalog: Record<string, SourceCatalogItem> = {};
    const blocks: string[] = [];
    let nextRef = 1;

    batch.forEach(([subj, rows], idxC) => {
      const bLines = [`Cluster ${idxC + 1}: candidate_entity='${subj}'`];
      for (const [epIdx, did, lnNo, sb, eb, ftxt] of rows) {
        const rid = `R${nextRef}`;
        nextRef += 1;
        catalog[rid] = {
          refId: rid,
          docId: did,
          startLine: lnNo,
          endLine: lnNo,
          startByte: sb,
          endByte: eb,
          rawExcerpt: ftxt,
        };
        bLines.push(`  - [${rid}] ep_index=${String(epIdx).padStart(4, "0")} (${did}#L${lnNo}): ${ftxt}`);
      }
      blocks.push(bLines.join("\n"));
    });

    const catLines = Object.entries(catalog).map(
      ([rid, it]) =>
        `${rid}: ${it.docId}#L${it.startLine}-L${it.endLine} (bytes ${it.startByte}..${it.endByte})`,
    );
    const digest =
      `Partition: ${pk} (Sequential episodic memory; HIGHER \`ep_index\` SUPERSEDES lower \`ep_index\` when an entity attribute changes.)\n` +
      "<source_catalog>\n" +
      catLines.join("\n") +
      "\n</source_catalog>\n\n<chronological_windows>\n" +
      blocks.join("\n\n") +
      "\n</chronological_windows>";

    let parsed: Record<string, unknown> | undefined;
    try {
      const raw = await client.complete({
        stage: "pass2_local_wiki",
        model,
        promptSha: PASS2_PROMPT_SHA,
        systemPrompt: PASS2_SYSTEM_PROMPT,
        prompt: digest,
        effort: PASS234_DEFAULT_EFFORT,
      });
      parsed = parseJsonObject(raw);
    } catch (err) {
      if (err instanceof WikiFatalLlmError) {
        throw err;
      }
      return [];
    }

    const batchNodes: LocalWikiNode[] = [];
    const rawNodes = parsed && Array.isArray(parsed.wiki_nodes) ? parsed.wiki_nodes : [];
    for (const nd of rawNodes) {
      const built = materializeLocalNode({ pk, scopeGroup: sg, nd, catalog });
      if (built) batchNodes.push(built);
    }
    return batchNodes;
  });

  const allNodes = batchNodesList.flat();
  return {
    nodes: consolidateSameNameNodes(pk, sg, allNodes),
    links: [],
  };
}

export async function runPass2PartitionCompilation(options: {
  plan: PartitionPlan;
  windows: readonly SlidingWindowUnit[];
  pass1Results: ReadonlyMap<string, Pass1UnitResult>;
  parsedFactCache: Readonly<Record<string, ParsedFactCacheEntry>>;
  lineIndexes: ReadonlyMap<string, LineByteIndex>;
  docsById: ReadonlyMap<string, WikiCorpusDoc>;
  client: WikiCachedLlmClient;
  maxWorkers?: number;
  model?: string;
}): Promise<{
  nodesByPk: Map<string, LocalWikiNode[]>;
  linksByPk: Map<string, ResolvedPartitionLink[]>;
}> {
  const { plan, windows, pass1Results, parsedFactCache, lineIndexes, docsById, client } = options;
  const maxWorkers = options.maxWorkers ?? 2;
  const model = options.model ?? client.defaultModel;

  const winByPk = new Map<string, SlidingWindowUnit[]>();
  for (const w of windows) {
    const arr = winByPk.get(w.partitionKey) ?? [];
    arr.push(w);
    winByPk.set(w.partitionKey, arr);
  }

  const nodesByPk = new Map<string, LocalWikiNode[]>();
  const linksByPk = new Map<string, ResolvedPartitionLink[]>();
  const pks = Object.keys(plan.partitions).sort();
  const mabPks: string[] = [];
  const otherPks: string[] = [];

  for (const pk of pks) {
    const dids = plan.partitions[pk]!;
    if (plan.benchmark === "memoryagentbench" && dids.length > 0 && dids[0]! in parsedFactCache) {
      mabPks.push(pk);
    } else {
      otherPks.push(pk);
    }
  }

  for (const pk of mabPks) {
    const dids = plan.partitions[pk]!;
    const res = await compileMabFactConsolidationPartition({
      pk,
      dids,
      parsedFactCache,
      lineIndexes,
      client,
      model,
      maxWorkers,
    });
    nodesByPk.set(pk, res.nodes);
    linksByPk.set(pk, res.links);
  }

  interface GroupTask {
    pk: string;
    sg: string;
    allowedDocSet: Set<string>;
    group: SlidingWindowUnit[];
  }
  const groupTasks: GroupTask[] = [];

  for (const pk of otherPks) {
    const dids = plan.partitions[pk]!;
    const sg = String(plan.partitionMeta[pk]?.scope_group ?? "");
    nodesByPk.set(pk, []);
    linksByPk.set(pk, []);
    const pWins = [...(winByPk.get(pk) ?? [])].sort((a, b) => {
      if (a.orderKey[0] !== b.orderKey[0]) return a.orderKey[0] - b.orderKey[0];
      if (a.orderKey[1] !== b.orderKey[1]) return pyCmpStr(a.orderKey[1], b.orderKey[1]);
      return a.orderKey[2] - b.orderKey[2];
    });
    if (pWins.length === 0) continue;

    let groups: SlidingWindowUnit[][];
    if (plan.isolationMode === "shared_enterprise" || plan.isolationMode === "shared_kb") {
      const byDoc = new Map<string, SlidingWindowUnit[]>();
      for (const w of pWins) {
        const arr = byDoc.get(w.primaryDocId) ?? [];
        arr.push(w);
        byDoc.set(w.primaryDocId, arr);
      }
      groups = Array.from(byDoc.values());
    } else {
      groups = [];
      let curG: SlidingWindowUnit[] = [];
      let curChars = 0;
      for (const w of pWins) {
        const p1 = pass1Results.get(w.unitId)!;
        const wLen = p1.windowSummary.length + 120 * Math.max(1, p1.episodicEvents.length);
        if (curG.length > 0 && (curChars + wLen > 20_000 || curG.length >= 24)) {
          groups.push(curG);
          curG = [curG[curG.length - 1]!, w];
          curChars = wLen;
        } else {
          curG.push(w);
          curChars += wLen;
        }
      }
      if (curG.length > 0) groups.push(curG);
    }

    const allowedDocSet = new Set(dids);
    for (const group of groups) {
      groupTasks.push({ pk, sg, allowedDocSet, group });
    }
  }

  const compiledGroups = await mapWithConcurrency(groupTasks, maxWorkers, async (task) => {
    const { pk, sg, allowedDocSet, group } = task;
    const { digest, catalog } = buildPartitionDigestAndCatalog({
      partWindows: group,
      pass1Results,
      lineIndexes,
      docsById,
    });
    if (Object.keys(catalog).length === 0) {
      return { pk, groupNodes: [] as LocalWikiNode[], groupLinks: [] as ResolvedPartitionLink[] };
    }

    let parsed: Record<string, unknown> | undefined;
    try {
      const raw = await client.complete({
        stage: "pass2_local_wiki",
        model,
        promptSha: PASS2_PROMPT_SHA,
        systemPrompt: PASS2_SYSTEM_PROMPT,
        prompt: `Partition=${pk}\n\n${digest}`,
        effort: PASS234_DEFAULT_EFFORT,
      });
      parsed = parseJsonObject(raw);
      if (!parsed) {
        return { pk, groupNodes: [] as LocalWikiNode[], groupLinks: [] as ResolvedPartitionLink[] };
      }
    } catch (err) {
      if (err instanceof WikiFatalLlmError) {
        throw err;
      }
      return { pk, groupNodes: [] as LocalWikiNode[], groupLinks: [] as ResolvedPartitionLink[] };
    }

    const groupLinks: ResolvedPartitionLink[] = [];
    for (const rl of Array.isArray(parsed.resolved_links) ? parsed.resolved_links : []) {
      if (!rl || typeof rl !== "object" || Array.isArray(rl)) continue;
      const obj = rl as Record<string, unknown>;
      const fd = String(obj.from_doc_id ?? "").trim();
      const td = String(obj.to_doc_id ?? "").trim();
      if (allowedDocSet.has(fd) && allowedDocSet.has(td) && fd !== td) {
        groupLinks.push({
          from_doc_id: fd,
          to_doc_id: td,
          entity: String(obj.entity ?? "").trim(),
          note: String(obj.note ?? "").trim(),
        });
      }
    }

    const groupNodes: LocalWikiNode[] = [];
    for (const nd of Array.isArray(parsed.wiki_nodes) ? parsed.wiki_nodes : []) {
      const built = materializeLocalNode({ pk, scopeGroup: sg, nd, catalog });
      if (built) {
        built.linkedDocIds = built.linkedDocIds.filter((d) => allowedDocSet.has(d));
        if (built.linkedDocIds.length > 0) {
          groupNodes.push(built);
        }
      }
    }

    return { pk, groupNodes, groupLinks };
  });

  for (const { pk, groupNodes, groupLinks } of compiledGroups) {
    nodesByPk.get(pk)!.push(...groupNodes);
    linksByPk.get(pk)!.push(...groupLinks);
  }

  if (plan.isolationMode !== "shared_enterprise" && plan.isolationMode !== "shared_kb") {
    for (const pk of otherPks) {
      const sg = String(plan.partitionMeta[pk]?.scope_group ?? "");
      const list = nodesByPk.get(pk)!;
      if (list.length > 0) {
        nodesByPk.set(pk, consolidateSameNameNodes(pk, sg, list));
      }
    }
  }

  return { nodesByPk, linksByPk };
}
