/**
 * Pass 3: Shared-domain cross-document semantic Entity Resolution & disambiguation clustering (`wiki/passes/pass3-resolve.ts`).
 */

import { createHash } from "node:crypto";
import { sag2Tokens } from "../../retrieval/sag2-analyzer.ts";
import {
  GENERIC_RESOLUTION_STOPWORDS,
  mapWithConcurrency,
  normPhrase,
  parseJsonObject,
  PASS234_DEFAULT_EFFORT,
  pyCmpStr,
  slugify,
} from "../common.ts";
import { WikiCachedLlmClient, WikiFatalLlmError } from "../llm-client.ts";
import type {
  DisambigGroup,
  DisambigGroupEntry,
  LocalWikiNode,
  SourceCatalogItem,
  WikiEvolutionItem,
  WikiOpenItem,
  WikiProcedureItem,
  WikiSharedMediaItem,
  WikiSnapshotItem,
} from "../models.ts";
import type { PartitionPlan } from "../planner.ts";

export const PASS3_RESOLVE_SYSTEM_PROMPT = `You are performing Cross-Document Entity Resolution
(CorpusMap Stage 3 & Linger Wiki Routing). A naive system merges entities just because their
names look similar. YOU MUST NOT DO THAT.

For each Candidate Group sharing surface words across documents within the same workspace/KB,
examine each local node's \`identity_definition\`, \`entity_type\`, \`aliases\`, and \`sample_claims\`,
and decide one of THREE verdicts:
1. \`"LINK"\`: Assign nodes proving the EXACT SAME real-world entity / feature / project / person
   to the same \`cluster_key\`, and write a concrete \`argument\` explaining the shared identity!
2. \`"ADD_DISTINCT"\`: Keep a node in its OWN distinct \`cluster_key\` when names overlap
   superficially but definitions/scopes refer to DIFFERENT entities (e.g., \`Wix Portfolio\` vs
   \`Wix CMS\`; \`Model X v1\` vs \`Project Y\`). Provide a \`disambiguation_note\` contrasting them.
3. \`"UNRESOLVED"\`: If evidence is insufficient to prove whether two nodes are the same or
   distinct, assign \`"verdict": "UNRESOLVED"\` so they are NEVER falsely merged.

Return STRICT JSON only:
{
  "resolutions": [
    {
      "local_node_id": "exact local node_id from input",
      "verdict": "LINK | ADD_DISTINCT | UNRESOLVED",
      "cluster_key": "shared cluster id like 'C1' for LINKed entities, or unique id",
      "canonical_name": "best canonical name from observed aliases",
      "argument_or_reason": "Concrete evidence proving sameness, distinction, or ambiguity"
    }
  ]
}`;

export const PASS3_RESOLVE_SHA = createHash("sha256")
  .update(PASS3_RESOLVE_SYSTEM_PROMPT, "utf-8")
  .digest("hex");

function nodeTokens(n: LocalWikiNode, ignoreWords: ReadonlySet<string>): Set<string> {
  const txt = [n.canonicalName, ...n.aliases.slice(0, 5)].join(" ");
  const out = new Set<string>();
  for (const t of sag2Tokens(txt)) {
    if (t.length >= 3 && !GENERIC_RESOLUTION_STOPWORDS.has(t) && !ignoreWords.has(t)) {
      out.add(t);
    }
  }
  return out;
}

export function mergeNodeCluster(options: {
  partitionKey: string;
  scopeGroup: string;
  clusterNodes: readonly LocalWikiNode[];
  canonicalName: string;
  disambiguationNote: string;
}): LocalWikiNode {
  const { partitionKey, scopeGroup, clusterNodes, canonicalName, disambiguationNote } = options;
  const mergedRefs: Record<string, SourceCatalogItem> = {};
  const refRemap = new Map<string, string>();
  let nextRefNum = 1;

  const remap = (node: LocalWikiNode, refs: readonly string[]): string[] => {
    const out: string[] = [];
    for (const r of refs) {
      const key = `${node.nodeId}\0${r}`;
      let nr = refRemap.get(key);
      if (!nr) {
        const it = node.sourceMap[r];
        if (!it) continue;
        nr = `R${nextRefNum}`;
        nextRefNum += 1;
        mergedRefs[nr] = {
          refId: nr,
          docId: it.docId,
          startLine: it.startLine,
          endLine: it.endLine,
          startByte: it.startByte,
          endByte: it.endByte,
          rawExcerpt: it.rawExcerpt,
        };
        refRemap.set(key, nr);
      }
      if (!out.includes(nr)) {
        out.push(nr);
      }
    }
    return out;
  };

  const aliases: string[] = [canonicalName];
  const defs: string[] = [];
  const notes: string[] = disambiguationNote ? [disambiguationNote] : [];
  const snap: WikiSnapshotItem[] = [];
  const evo: WikiEvolutionItem[] = [];
  const media: WikiSharedMediaItem[] = [];
  const procs: WikiProcedureItem[] = [];
  const opens: WikiOpenItem[] = [];
  const linkedDocs: string[] = [];

  const seenSnapClaims = new Set<string>();
  for (let i = clusterNodes.length - 1; i >= 0; i -= 1) {
    const nd = clusterNodes[i]!;
    for (const item of nd.currentSnapshot) {
      const ckey = normPhrase(item.claim);
      if (ckey && seenSnapClaims.has(ckey)) continue;
      if (ckey) seenSnapClaims.add(ckey);
      const refs = remap(nd, item.source_ref_ids);
      snap.push({ ...item, source_ref_ids: refs });
    }
  }

  const seenEvoKeys = new Set<string>();
  const seenMediaKeys = new Set<string>();
  for (const nd of clusterNodes) {
    for (const a of nd.aliases) {
      if (!aliases.includes(a)) aliases.push(a);
    }
    if (nd.identityDefinition && !defs.includes(nd.identityDefinition)) {
      defs.push(nd.identityDefinition);
    }
    if (nd.disambiguationNote && !notes.includes(nd.disambiguationNote)) {
      notes.push(nd.disambiguationNote);
    }
    for (const did of nd.linkedDocIds) {
      if (!linkedDocs.includes(did)) linkedDocs.push(did);
    }
    for (const item of nd.chronologicalEvolution) {
      const refs = remap(nd, item.source_ref_ids);
      const spanSig = refs.map((r) => `${mergedRefs[r]!.docId}#${mergedRefs[r]!.startLine}`).join(",");
      const ekey = `${normPhrase(item.event_or_change)}|${spanSig}`;
      if (!seenEvoKeys.has(ekey)) {
        seenEvoKeys.add(ekey);
        evo.push({ ...item, source_ref_ids: refs });
      }
    }
    for (const item of nd.sharedMedia) {
      const refs = remap(nd, item.source_ref_ids);
      const spanSig = refs.map((r) => `${mergedRefs[r]!.docId}#${mergedRefs[r]!.startLine}`).join(",");
      const mkey = `${normPhrase(item.description)}|${spanSig}`;
      if (!seenMediaKeys.has(mkey)) {
        seenMediaKeys.add(mkey);
        media.push({ ...item, source_ref_ids: refs });
      }
    }
    for (const item of nd.proceduresAndExceptions) {
      const refs = remap(nd, item.source_ref_ids);
      procs.push({ ...item, source_ref_ids: refs });
    }
    for (const item of nd.openItems) {
      const refs = remap(nd, item.source_ref_ids);
      opens.push({ ...item, source_ref_ids: refs });
    }
  }

  evo.sort((a, b) => {
    if (a.iso_date !== b.iso_date) return pyCmpStr(a.iso_date, b.iso_date);
    return pyCmpStr(a.source_ref_ids[0] ?? "", b.source_ref_ids[0] ?? "");
  });
  const keptEvo = evo.length <= 120 ? evo : [...evo.slice(0, 24), ...evo.slice(-96)];
  const hName = createHash("sha1").update(canonicalName, "utf-8").digest("hex").slice(0, 6);
  const cid = `${partitionKey}::merged::${slugify(canonicalName)}_${hName}`;

  return {
    nodeId: cid,
    partitionKey,
    scopeGroup,
    canonicalName,
    entityType: clusterNodes[0]!.entityType,
    aliases: aliases.slice(0, 16),
    identityDefinition: defs.slice(0, 2).join(" | "),
    disambiguationNote: notes.slice(0, 2).join(" | "),
    currentSnapshot: snap.slice(0, 28),
    chronologicalEvolution: keptEvo,
    proceduresAndExceptions: procs.slice(0, 12),
    openItems: opens.slice(0, 10),
    linkedDocIds: linkedDocs,
    sourceMap: mergedRefs,
    sharedMedia: media.slice(0, 48),
  };
}

export function canonicalIntraPartitionMergeKey(partitionKey: string, nd: LocalWikiNode): string {
  const base = normPhrase(nd.canonicalName) || nd.canonicalName.toLowerCase();
  if (!partitionKey.startsWith("locomo::") || nd.entityType === "PERSON") {
    return base;
  }
  const raw = nd.canonicalName
    .toLowerCase()
    .replace(/\u2019/g, "'")
    .replace(/'s\b/g, "");
  const norm = normPhrase(raw);
  const dropToks = new Set(["s", "two", "three", "four", "five", "project", "projects"]);
  const cleaned: string[] = [];
  for (let tok of norm.split(" ").filter(Boolean)) {
    if (dropToks.has(tok)) continue;
    if (tok.length >= 4 && tok.endsWith("s") && !tok.endsWith("ss") && !tok.endsWith("us") && !tok.endsWith("is")) {
      tok = tok.slice(0, -1);
    }
    cleaned.push(tok);
  }
  return cleaned.join(" ") || base;
}

export function consolidateSameNameNodes(
  partitionKey: string,
  scopeGroup: string,
  nodes: readonly LocalWikiNode[],
): LocalWikiNode[] {
  const byName = new Map<string, LocalWikiNode[]>();
  const order: string[] = [];
  for (const nd of nodes) {
    const nkey = canonicalIntraPartitionMergeKey(partitionKey, nd);
    if (!byName.has(nkey)) {
      order.push(nkey);
      byName.set(nkey, []);
    }
    byName.get(nkey)!.push(nd);
  }
  const consolidated: LocalWikiNode[] = [];
  for (const nkey of order) {
    const grp = byName.get(nkey)!;
    if (grp.length === 1) {
      consolidated.push(grp[0]!);
    } else {
      consolidated.push(
        mergeNodeCluster({
          partitionKey,
          scopeGroup,
          clusterNodes: grp,
          canonicalName: grp[grp.length - 1]!.canonicalName,
          disambiguationNote: "",
        }),
      );
    }
  }
  return consolidated;
}

export interface Pass3ResolutionAuditEntry {
  partition_key: string;
  local_node_id: string;
  verdict: string;
  cluster_key: string;
  argument: string;
}

interface Pass3BatchTask {
  pk: string;
  sg: string;
  compBatch: number[][];
  promptText: string;
  localLookup: Map<string, LocalWikiNode>;
  nodeToGroup: Map<string, number>;
}

export async function runPass3CrossDocResolution(options: {
  plan: PartitionPlan;
  nodesByPk: ReadonlyMap<string, LocalWikiNode[]>;
  client: WikiCachedLlmClient;
  model?: string;
  maxWorkers?: number;
}): Promise<{
  finalNodesByPk: Map<string, LocalWikiNode[]>;
  disambigByPk: Map<string, DisambigGroup[]>;
  resolutionAuditLog: Pass3ResolutionAuditEntry[];
}> {
  const { plan, nodesByPk, client } = options;
  const model = options.model ?? client.defaultModel;
  const maxWorkers = options.maxWorkers ?? 2;

  const finalNodesByPk = new Map<string, LocalWikiNode[]>();
  const disambigByPk = new Map<string, DisambigGroup[]>();
  const resolutionAuditLog: Pass3ResolutionAuditEntry[] = [];
  const batchTasks: Pass3BatchTask[] = [];

  for (const [pk, nodes] of Array.from(nodesByPk.entries()).sort((a, b) =>
    pyCmpStr(a[0], b[0]),
  )) {
    const sg = String(plan.partitionMeta[pk]?.scope_group ?? "");
    if (plan.isolationMode !== "shared_enterprise" && plan.isolationMode !== "shared_kb") {
      finalNodesByPk.set(pk, [...nodes]);
      continue;
    }

    const ignoreWords = new Set(sag2Tokens(sg));
    const tokToIdx = new Map<string, number[]>();
    const nodeToksList = nodes.map((n) => nodeTokens(n, ignoreWords));
    nodeToksList.forEach((toks, idx) => {
      for (const t of toks) {
        const arr = tokToIdx.get(t) ?? [];
        arr.push(idx);
        tokToIdx.set(t, arr);
      }
    });

    const visited = new Array<boolean>(nodes.length).fill(false);
    const ambiguousComponents: number[][] = [];
    const soloIndices: number[] = [];

    for (let i = 0; i < nodes.length; i += 1) {
      if (visited[i]) continue;
      const comp: number[] = [];
      const stack: number[] = [i];
      visited[i] = true;
      while (stack.length > 0) {
        const cur = stack.pop()!;
        comp.push(cur);
        for (const t of nodeToksList[cur]!) {
          const posting = tokToIdx.get(t) ?? [];
          if (posting.length > 18) continue;
          for (const nxt of posting) {
            if (!visited[nxt]) {
              visited[nxt] = true;
              stack.push(nxt);
            }
          }
        }
      }
      const distinctDocs = new Set<string>();
      for (const idx of comp) {
        for (const d of nodes[idx]!.linkedDocIds) distinctDocs.add(d);
      }
      if (comp.length >= 2 && distinctDocs.size >= 2) {
        ambiguousComponents.push(comp);
      } else {
        soloIndices.push(...comp);
      }
    }

    finalNodesByPk.set(
      pk,
      soloIndices
        .map((i) => nodes[i]!)
        .filter((nd) => nd.linkedDocIds.length >= 2 || nd.proceduresAndExceptions.length > 0),
    );

    for (let cStart = 0; cStart < ambiguousComponents.length; cStart += 6) {
      const compBatch = ambiguousComponents.slice(cStart, cStart + 6);
      const promptBlocks: string[] = [];
      const localLookup = new Map<string, LocalWikiNode>();
      const nodeToGroup = new Map<string, number>();

      compBatch.forEach((comp, gOffset) => {
        const gIdx = gOffset + 1;
        promptBlocks.push(`## Candidate Group G${gIdx} (Partition=${pk})`);
        for (const idx of comp.slice(0, 10)) {
          const nd = nodes[idx]!;
          localLookup.set(nd.nodeId, nd);
          nodeToGroup.set(nd.nodeId, gIdx);
          const sampleClaims =
            nd.currentSnapshot
              .slice(0, 2)
              .map((c) => c.claim.slice(0, 110))
              .join("; ") ||
            nd.chronologicalEvolution
              .slice(0, 2)
              .map((e) => e.event_or_change.slice(0, 110))
              .join("; ");
          promptBlocks.push(
            `- node_id=${nd.nodeId} | docs=${JSON.stringify(nd.linkedDocIds.slice(0, 4))} | ` +
              `type=${nd.entityType} | name='${nd.canonicalName}' | aliases=${JSON.stringify(nd.aliases.slice(0, 5))}\n` +
              `  definition: ${nd.identityDefinition.slice(0, 180)}\n` +
              `  sample_evidence: ${sampleClaims}`,
          );
        }
      });

      batchTasks.push({
        pk,
        sg,
        compBatch,
        promptText: promptBlocks.join("\n"),
        localLookup,
        nodeToGroup,
      });
    }
  }

  const batchOutcomes = await mapWithConcurrency(batchTasks, maxWorkers, async (task) => {
    let resList: unknown[] = [];
    try {
      const raw = await client.complete({
        stage: "pass3_entity_resolution",
        model,
        promptSha: PASS3_RESOLVE_SHA,
        systemPrompt: PASS3_RESOLVE_SYSTEM_PROMPT,
        prompt: task.promptText,
        effort: PASS234_DEFAULT_EFFORT,
      });
      const parsed = parseJsonObject(raw);
      if (parsed && Array.isArray(parsed.resolutions)) {
        resList = parsed.resolutions;
      }
    } catch (err) {
      if (err instanceof WikiFatalLlmError) {
        throw err;
      }
      resList = [];
    }
    return { task, resList };
  });

  for (const { task, resList } of batchOutcomes) {
    const { pk, sg, compBatch, localLookup, nodeToGroup } = task;
    const keptNodes = finalNodesByPk.get(pk)!;
    const clustersByGroup = new Map<number, Map<string, Array<[LocalWikiNode, string, string]>>>();
    const distinctByGroup = new Map<number, Array<[LocalWikiNode, string]>>();
    const resolvedIds = new Set<string>();

    for (const r of resList) {
      if (!r || typeof r !== "object" || Array.isArray(r)) continue;
      const rec = r as Record<string, unknown>;
      const nid = String(rec.local_node_id ?? "").trim();
      const nd = localLookup.get(nid);
      if (!nd || resolvedIds.has(nid)) continue;
      const gIdx = nodeToGroup.get(nid)!;
      resolvedIds.add(nid);
      const verdict = String(rec.verdict ?? "UNRESOLVED").trim().toUpperCase();
      const ckey = String(rec.cluster_key ?? nid).trim() || nid;
      const cname = String(rec.canonical_name ?? nd.canonicalName).trim() || nd.canonicalName;
      const arg = String(rec.argument_or_reason ?? "").trim();

      resolutionAuditLog.push({
        partition_key: pk,
        local_node_id: nid,
        verdict,
        cluster_key: ckey,
        argument: arg,
      });

      if (verdict === "LINK") {
        let byCkey = clustersByGroup.get(gIdx);
        if (!byCkey) {
          byCkey = new Map();
          clustersByGroup.set(gIdx, byCkey);
        }
        const arr = byCkey.get(ckey) ?? [];
        arr.push([nd, cname, arg]);
        byCkey.set(ckey, arr);
      } else if (verdict === "ADD_DISTINCT") {
        const arr = distinctByGroup.get(gIdx) ?? [];
        arr.push([nd, arg]);
        distinctByGroup.set(gIdx, arr);
        if (nd.linkedDocIds.length >= 2 || nd.proceduresAndExceptions.length > 0) {
          keptNodes.push({
            ...nd,
            disambiguationNote: arg || nd.disambiguationNote,
          });
        }
      } else if (nd.linkedDocIds.length >= 2 || nd.proceduresAndExceptions.length > 0) {
        keptNodes.push(nd);
      }
    }

    for (let gIdx = 1; gIdx <= compBatch.length; gIdx += 1) {
      const gClusters = clustersByGroup.get(gIdx) ?? new Map();
      const gDistinct = distinctByGroup.get(gIdx) ?? [];

      for (const members of gClusters.values()) {
        const docUnion = new Set<string>();
        for (const [nd] of members) {
          for (const d of nd.linkedDocIds) docUnion.add(d);
        }
        if (docUnion.size >= 2) {
          keptNodes.push(
            mergeNodeCluster({
              partitionKey: pk,
              scopeGroup: sg,
              clusterNodes: members.map((m) => m[0]),
              canonicalName: members[0]![1],
              disambiguationNote: members[0]![2],
            }),
          );
        }
      }

      if (gDistinct.length + (gClusters.size >= 1 ? 1 : 0) >= 2) {
        const entriesD: DisambigGroupEntry[] = [];
        for (const [nd, note] of gDistinct) {
          entriesD.push({
            name: nd.canonicalName,
            type: nd.entityType,
            note,
            docs: nd.linkedDocIds.slice(0, 4),
          });
        }
        for (const members of gClusters.values()) {
          const allD = Array.from(new Set(members.flatMap(([nd]) => nd.linkedDocIds))).slice(0, 4);
          entriesD.push({
            name: members[0]![1],
            type: members[0]![0].entityType,
            note: members[0]![2],
            docs: allD,
          });
        }
        const allDisambigDocs = Array.from(new Set(entriesD.flatMap((ed) => ed.docs)));
        if (allDisambigDocs.length >= 2 && entriesD.length > 0) {
          const grpList = disambigByPk.get(pk) ?? [];
          grpList.push({
            head: entriesD[0]!.name,
            entries: entriesD,
            linked_doc_ids: allDisambigDocs,
          });
          disambigByPk.set(pk, grpList);
        }
      }
    }
  }

  return { finalNodesByPk, disambigByPk, resolutionAuditLog };
}
