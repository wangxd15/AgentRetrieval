/**
 * Wiki Card / Disambiguation rendering, KG timeline events, and primary-doc metadata attachment (`wiki/render.ts`).
 */

import { createHash } from "node:crypto";
import { sag2Tokens } from "../retrieval/sag2-analyzer.ts";
import {
  attachCanonicalMetadata,
  buildPartitionIdentityAliasMap,
  extractCanonicalMetadata,
} from "./canonical-metadata.ts";
import {
  DEAD_END_STATES,
  FAILURE_STATES,
  GENERIC_RESOLUTION_STOPWORDS,
  LineByteIndex,
  normalizeLifecycleState,
  slugify,
} from "./common.ts";
import {
  formatSourceCitation,
  type DisambigGroup,
  type LocalWikiNode,
  type Pass1UnitResult,
  type ResolvedPartitionLink,
  type WikiCorpusDoc,
} from "./models.ts";
import type { PartitionPlan, SlidingWindowUnit } from "./planner.ts";

export interface KgTimelineEventRow {
  event_id: string;
  partition_key: string;
  wiki_doc_id: string;
  entity_name: string;
  entity_type: string;
  iso_date: string;
  display_time: string;
  lifecycle_state: string;
  actor: string;
  summary: string;
  rationale: string;
  source_doc_id: string;
  start_line: number;
  end_line: number;
  start_byte: number;
  end_byte: number;
}

export function buildKgEventsForNode(
  node: LocalWikiNode,
  wikiDocId: string,
): KgTimelineEventRow[] {
  const events: KgTimelineEventRow[] = [];
  const failureTotal = node.chronologicalEvolution.filter((ev) =>
    FAILURE_STATES.has((ev.state || "").toUpperCase()),
  ).length;

  node.chronologicalEvolution.forEach((ev, idx) => {
    const rawSt = (ev.state || "CONFIRMED_FACT").toUpperCase();
    const normState = normalizeLifecycleState(rawSt, {
      repeatedFailureCount: FAILURE_STATES.has(rawSt) ? failureTotal : 0,
    });
    const refs = ev.source_ref_ids.filter((r) => r in node.sourceMap);
    const src = refs.length > 0 ? node.sourceMap[refs[0]!]! : null;
    const srcDoc = src ? src.docId : (node.linkedDocIds[0] ?? "");
    const l1 = src ? src.startLine : 1;
    const l2 = src ? src.endLine : 1;
    const sb = src ? src.startByte : 0;
    const eb = src ? src.endByte : 0;
    const evSeed = `${node.partitionKey}|${wikiDocId}|evo|${idx}|${ev.iso_date}|${srcDoc}|${l1}`;
    const evId = `kgev_${createHash("sha1").update(evSeed, "utf-8").digest("hex").slice(0, 16)}`;

    events.push({
      event_id: evId,
      partition_key: node.partitionKey,
      wiki_doc_id: wikiDocId,
      entity_name: node.canonicalName,
      entity_type: node.entityType,
      iso_date: String(ev.iso_date ?? ""),
      display_time: String(ev.display_time || ev.iso_date || ""),
      lifecycle_state: normState,
      actor: String(ev.actor ?? ""),
      summary: String(ev.event_or_change ?? "").trim(),
      rationale: String(ev.rationale ?? "").trim(),
      source_doc_id: srcDoc,
      start_line: l1,
      end_line: l2,
      start_byte: sb,
      end_byte: eb,
    });
  });

  if (events.length === 0) {
    node.currentSnapshot.forEach((it, idx) => {
      const normState = normalizeLifecycleState(it.state || "CONFIRMED_FACT");
      const refs = it.source_ref_ids.filter((r) => r in node.sourceMap);
      const src = refs.length > 0 ? node.sourceMap[refs[0]!]! : null;
      const srcDoc = src ? src.docId : (node.linkedDocIds[0] ?? "");
      const l1 = src ? src.startLine : 1;
      const l2 = src ? src.endLine : 1;
      const sb = src ? src.startByte : 0;
      const eb = src ? src.endByte : 0;
      const evSeed = `${node.partitionKey}|${wikiDocId}|snap|${idx}|${srcDoc}|${l1}`;
      const evId = `kgev_${createHash("sha1").update(evSeed, "utf-8").digest("hex").slice(0, 16)}`;

      events.push({
        event_id: evId,
        partition_key: node.partitionKey,
        wiki_doc_id: wikiDocId,
        entity_name: node.canonicalName,
        entity_type: node.entityType,
        iso_date: "",
        display_time: "",
        lifecycle_state: normState,
        actor: "",
        summary: String(it.claim ?? "").trim(),
        rationale: "",
        source_doc_id: srcDoc,
        start_line: l1,
        end_line: l2,
        start_byte: sb,
        end_byte: eb,
      });
    });
  }

  return events;
}

export function renderWikiCardDoc(node: LocalWikiNode): WikiCorpusDoc {
  const partSlug = slugify(node.partitionKey, 28);
  const entSlug = slugify(node.canonicalName, 36);
  const h6 = createHash("sha1")
    .update(`${node.partitionKey}|${node.canonicalName}`, "utf-8")
    .digest("hex")
    .slice(0, 6);
  const docId = `wiki_entity::${partSlug}_${entSlug}_${h6}`;

  const cites = (refs: readonly string[]): string =>
    refs
      .filter((r) => r in node.sourceMap)
      .map((r) => formatSourceCitation(node.sourceMap[r]!))
      .join(" ");

  const kgEvents = buildKgEventsForNode(node, docId);
  const validDates = Array.from(
    new Set(
      node.chronologicalEvolution
        .map((ev) => String(ev.iso_date ?? ""))
        .filter((d) => d.length > 0 && d !== "0000-00-00"),
    ),
  ).sort();

  const lines: string[] = [
    `# ${node.canonicalName}`,
    "",
    "> [Navigation Lead — Derived Hippocampal Entity Wiki; verify exact wording and edge conditions via raw document pointers below]",
    "",
    "## 1. Identity & Aliases",
    `- Partition: \`${node.partitionKey}\` | Type: \`${node.entityType}\``,
    `- Aliases: ${node.aliases.length > 0 ? node.aliases.join(", ") : node.canonicalName}`,
  ];

  if (node.chronologicalEvolution.length > 0) {
    const spanStr =
      validDates.length >= 2
        ? ` (${validDates[0]} .. ${validDates[validDates.length - 1]})`
        : validDates.length === 1
          ? ` (${validDates[0]})`
          : "";
    lines.push(
      `- Timeline Coverage: ${node.chronologicalEvolution.length} event(s)${spanStr} | Sources: ${node.linkedDocIds.length} doc(s)`,
    );
  }
  if (node.identityDefinition) {
    lines.push(`- Definition: ${node.identityDefinition}`);
  }
  if (node.disambiguationNote) {
    lines.push(`- Disambiguation / Merge Basis: ${node.disambiguationNote}`);
  }

  lines.push("", "## 2. Current Snapshot (Latest Valid State)");
  if (node.currentSnapshot.length > 0) {
    for (const it of node.currentSnapshot) {
      lines.push(`- [${it.state}] ${it.claim} ${cites(it.source_ref_ids)}`);
    }
  } else {
    lines.push("- (See chronological evolution below)");
  }

  const failureCount =
    node.chronologicalEvolution.filter((ev) => FAILURE_STATES.has((ev.state || "").toUpperCase())).length +
    node.currentSnapshot.filter((it) => FAILURE_STATES.has((it.state || "").toUpperCase())).length;

  const deadEndBullets: string[] = [];
  for (const ev of node.chronologicalEvolution) {
    const rawSt = (ev.state || "").toUpperCase();
    if (DEAD_END_STATES.has(rawSt)) {
      const normSt = normalizeLifecycleState(rawSt, { repeatedFailureCount: failureCount });
      const tag = normSt === "REPEATED_FAILURE" ? `REPEATED_FAILURE (x${failureCount})` : normSt;
      const ratS = ev.rationale ? ` | rationale=${ev.rationale}` : "";
      deadEndBullets.push(
        `- \`${ev.iso_date}\` [${tag}]: ${ev.event_or_change}${ratS} ${cites(ev.source_ref_ids)}`,
      );
    }
  }
  if (deadEndBullets.length === 0) {
    for (const it of node.currentSnapshot) {
      const rawSt = (it.state || "").toUpperCase();
      if (DEAD_END_STATES.has(rawSt)) {
        const normSt = normalizeLifecycleState(rawSt, { repeatedFailureCount: failureCount });
        const tag = normSt === "REPEATED_FAILURE" ? `REPEATED_FAILURE (x${failureCount})` : normSt;
        deadEndBullets.push(`- [${tag}]: ${it.claim} ${cites(it.source_ref_ids)}`);
      }
    }
  }
  if (deadEndBullets.length > 0) {
    lines.push("", "## 2b. Known Dead Ends & Superseded Paths", ...deadEndBullets);
  }

  lines.push("", "## 3. Chronological Evolution & Instance Directory");
  if (node.chronologicalEvolution.length > 0) {
    for (const ev of node.chronologicalEvolution) {
      const actorS = ev.actor ? ` | actor=${ev.actor}` : "";
      const ratS = ev.rationale ? ` | rationale=${ev.rationale}` : "";
      const citesS = cites(ev.source_ref_ids);
      const rawSt = (ev.state || "CONFIRMED_FACT").toUpperCase();
      const dispSt =
        FAILURE_STATES.has(rawSt) && failureCount >= 2
          ? `REPEATED_FAILURE (x${failureCount})`
          : ev.state;
      lines.push(
        `- \`${ev.iso_date}\` (${ev.display_time}) [${dispSt}${actorS}]: ${ev.event_or_change}${ratS} ${citesS}`,
      );
    }
  } else {
    lines.push("- (Single-state entity)");
  }

  if (node.sharedMedia.length > 0) {
    lines.push("", "## 4. Shared Media & Visual Artifacts Index");
    for (const sm of node.sharedMedia) {
      const dtS = sm.display_time || "undated";
      const actS = sm.actor ? ` | actor=${sm.actor}` : "";
      lines.push(`- [${dtS}${actS}] ${sm.description} ${cites(sm.source_ref_ids)}`);
    }
  }

  if (node.proceduresAndExceptions.length > 0) {
    lines.push("", "## 5. Verified Procedures & Exceptions");
    for (const pr of node.proceduresAndExceptions) {
      const condS = pr.condition ? `IF ${pr.condition} -> ` : "";
      const excS = pr.exceptions ? ` | EXCEPTIONS: ${pr.exceptions}` : "";
      lines.push(`- ${condS}${pr.steps}${excS} ${cites(pr.source_ref_ids)}`);
    }
  }

  if (node.openItems.length > 0) {
    lines.push("", "## 6. Open Items & Pending Actions");
    for (const op of node.openItems) {
      const own = op.owner ? ` | owner=${op.owner}` : "";
      const dl = op.deadline ? ` | due=${op.deadline}` : "";
      lines.push(`- [OPEN_TODO${own}${dl}] ${op.item} ${cites(op.source_ref_ids)}`);
    }
  }

  lines.push("", "## Linked Raw Sources");
  for (const did of node.linkedDocIds) {
    lines.push(`- \`${did}\``);
  }

  const mediaTokens = Array.from(
    new Set(
      node.sharedMedia
        .flatMap((sm) => sag2Tokens(sm.description || ""))
        .filter((tok) => tok.length >= 3),
    ),
  ).slice(0, 12);

  const contentSeedLines = [
    ...node.currentSnapshot.map((it) => it.claim),
    ...node.chronologicalEvolution.map((ev) => ev.event_or_change),
  ];
  const salientBodyTokens: string[] = [];
  const seenSalient = new Set([
    node.canonicalName.toLowerCase(),
    ...node.aliases.map((a) => a.toLowerCase()),
    ...mediaTokens.map((m) => m.toLowerCase()),
  ]);

  for (const lnTxt of contentSeedLines) {
    let addedThisLine = 0;
    for (const tok of sag2Tokens(lnTxt)) {
      const tl = tok.toLowerCase();
      if (
        tl.length >= 4 &&
        !GENERIC_RESOLUTION_STOPWORDS.has(tl) &&
        !seenSalient.has(tl) &&
        !/^\d+$/.test(tl)
      ) {
        seenSalient.add(tl);
        salientBodyTokens.push(tl);
        addedThisLine += 1;
        if (addedThisLine >= 2) break;
      }
    }
    if (salientBodyTokens.length >= 28) break;
  }

  const idxTerms = Array.from(
    new Set([
      node.canonicalName,
      ...node.aliases.slice(0, 6),
      node.scopeGroup,
      ...mediaTokens,
      ...salientBodyTokens.slice(0, 28),
    ]),
  )
    .join(" | ")
    .slice(0, 640);

  const actors = Array.from(
    new Set(
      node.chronologicalEvolution
        .map((ev) => ev.actor.trim())
        .filter(Boolean),
    ),
  ).slice(0, 12);

  const benchmarkPrefix = node.partitionKey.includes("::")
    ? node.partitionKey.split("::", 1)[0]!
    : node.partitionKey;

  const wikiDoc: WikiCorpusDoc = {
    benchmark_id: benchmarkPrefix,
    doc_id: docId,
    doc_type: "MARKDOWN",
    title: `[Entity Wiki] ${node.canonicalName}`,
    source_uri: `w14://wiki_entity/${docId}`,
    raw_utf8_text: `${lines.join("\n")}\n`,
    native_metadata: {
      doc_kind: "wiki_card",
      wiki_card_type: "entity_evolution",
      is_corpusmap_page: true,
      partition_key: node.partitionKey,
      scope_group: node.scopeGroup,
      linked_doc_ids_json: JSON.stringify(node.linkedDocIds),
      stage1_index_terms: idxTerms,
      kg_events_json: JSON.stringify(kgEvents),
    },
  };

  const canon = extractCanonicalMetadata(wikiDoc, {
    partitionKey: node.partitionKey,
    scopeGroup: node.scopeGroup,
  });
  if (validDates.length > 0) {
    canon.created_date = validDates[validDates.length - 1]!;
  }
  if (actors.length > 0) {
    canon.participants = actors;
  }
  attachCanonicalMetadata(wikiDoc, canon);
  return wikiDoc;
}

export function renderDisambigCardDoc(
  pk: string,
  sg: string,
  grp: DisambigGroup,
): WikiCorpusDoc {
  const partSlug = slugify(pk, 28);
  const h6 = createHash("sha1")
    .update(`${pk}|${grp.head}`, "utf-8")
    .digest("hex")
    .slice(0, 6);
  const docId = `wiki_disambig::${partSlug}_${slugify(grp.head, 28)}_${h6}`;

  const lines = [
    `# Disambiguation: ${grp.head}`,
    "",
    `> [Navigation Lead within \`${pk}\` — Distinct entities confirmed NOT merged]`,
    "",
    ...grp.entries.map(
      (e) => `- **${e.name}** (\`${e.type}\`): ${e.note} -> sources: ${e.docs.join(", ")}`,
    ),
  ];

  const benchmarkPrefix = pk.includes("::") ? pk.split("::", 1)[0]! : pk;
  return {
    benchmark_id: benchmarkPrefix,
    doc_id: docId,
    doc_type: "MARKDOWN",
    title: `[Disambiguation] ${grp.head}`,
    source_uri: `w14://wiki_disambig/${docId}`,
    raw_utf8_text: `${lines.join("\n")}\n`,
    native_metadata: {
      doc_kind: "wiki_card",
      wiki_card_type: "homonym_disambiguation",
      is_corpusmap_page: true,
      partition_key: pk,
      scope_group: sg,
      linked_doc_ids_json: JSON.stringify(grp.linked_doc_ids),
      stage1_index_terms: grp.entries
        .slice(0, 6)
        .map((e) => e.name)
        .join(" "),
    },
  };
}

export function attachPrimaryDocMetadata(options: {
  docsById: ReadonlyMap<string, WikiCorpusDoc>;
  plan: PartitionPlan;
  windows: readonly SlidingWindowUnit[];
  pass1Results: ReadonlyMap<string, Pass1UnitResult>;
  resolvedLinksByPk: ReadonlyMap<string, ResolvedPartitionLink[]>;
  finalCards: readonly WikiCorpusDoc[];
  lineIndexes: ReadonlyMap<string, LineByteIndex>;
}): void {
  const { docsById, plan, windows, pass1Results, resolvedLinksByPk, finalCards } = options;

  const winByDoc = new Map<string, SlidingWindowUnit[]>();
  for (const w of windows) {
    for (const s of w.docSlices) {
      if (plan.targetDocIds.has(s.docId)) {
        const arr = winByDoc.get(s.docId) ?? [];
        arr.push(w);
        winByDoc.set(s.docId, arr);
      }
    }
  }

  const docToPks = new Map<string, string[]>();
  for (const [pk, dids] of Object.entries(plan.partitions)) {
    for (const did of dids) {
      const arr = docToPks.get(did) ?? [];
      arr.push(pk);
      docToPks.set(did, arr);
    }
  }

  const wikiByLinkedDoc = new Map<string, WikiCorpusDoc[]>();
  const cardsByPkAll = new Map<string, WikiCorpusDoc[]>();
  for (const c of finalCards) {
    const nm = c.native_metadata ?? {};
    const pkC = String(nm.partition_key ?? "");
    if (pkC) {
      const arr = cardsByPkAll.get(pkC) ?? [];
      arr.push(c);
      cardsByPkAll.set(pkC, arr);
    }
    let lds: string[] = [];
    if (typeof nm.linked_doc_ids_json === "string" && nm.linked_doc_ids_json.trim()) {
      try {
        const parsed = JSON.parse(nm.linked_doc_ids_json);
        if (Array.isArray(parsed)) lds = parsed.map((x) => String(x));
      } catch {
        lds = [];
      }
    }
    for (const ld of lds) {
      const arr = wikiByLinkedDoc.get(ld) ?? [];
      arr.push(c);
      wikiByLinkedDoc.set(ld, arr);
    }
  }

  const aliasMapByPk = new Map<string, Record<string, string>>();
  for (const [pk, pdids] of Object.entries(plan.partitions)) {
    const pdocs = pdids.map((d) => docsById.get(d)).filter((d): d is WikiCorpusDoc => Boolean(d));
    aliasMapByPk.set(pk, buildPartitionIdentityAliasMap(pdocs));
  }

  for (const did of plan.targetDocIds) {
    const doc = docsById.get(did);
    if (!doc) continue;
    if (!doc.native_metadata) doc.native_metadata = {};
    const meta = doc.native_metadata;

    const ws = winByDoc.get(did) ?? [];
    if (ws.length > 0) {
      const p1s = ws
        .map((w) => pass1Results.get(w.unitId))
        .filter((p): p is Pass1UnitResult => Boolean(p));
      const summaries = p1s.map((p) => p.windowSummary).filter(Boolean);
      const entities = Array.from(
        new Set(p1s.flatMap((p) => p.entities.map((e) => e.canonical_name))),
      ).slice(0, 16);
      let terms = Array.from(new Set(p1s.flatMap((p) => p.indexTerms))).slice(0, 24);
      const evs = p1s
        .flatMap((p) => p.episodicEvents)
        .filter((e) => e.doc_id === did)
        .slice(0, 24)
        .map((e) => ({
          timestamp: e.iso_date,
          actor: e.speaker_or_actor,
          fact: e.fact,
          state: e.state,
        }));

      meta.stage1_meta_json = JSON.stringify({
        summary: summaries.slice(0, 2).join(" ").slice(0, 420),
        core_entities: entities,
        episodic_facts: evs,
      });

      const pksDid = docToPks.get(did) ?? [];
      if (plan.isolationMode === "isolated_conversation" && pksDid.length === 1) {
        const rawLow = String(doc.raw_utf8_text ?? "").toLowerCase();
        if (/\b(?:dogs?|pup(?:py|pies|s)?|pets?|cats?)\b/.test(rawLow)) {
          const firstLine = rawLow.split(/\r?\n/, 1)[0] ?? "";
          const mSp = /speakers:\s*([^\n|]+)/.exec(firstLine);
          const spToks = mSp
            ? new Set(
                mSp[1]!
                  .split(",")
                  .map((s) => s.trim())
                  .filter(Boolean),
              )
            : new Set<string>();
          const propAliases: string[] = [];

          for (const wc of cardsByPkAll.get(pksDid[0]!) ?? []) {
            const wtxt = String(wc.raw_utf8_text ?? "");
            if (wtxt.includes("| Type: `PERSON`") || wtxt.includes("Type: `PLACE_OR_ORG`")) continue;
            const firstLn = wtxt.split(/\r?\n/, 1)[0] ?? "";
            const cname = firstLn.startsWith("# ") ? firstLn.slice(2).trim() : "";
            if (!cname || cname.includes("'") || cname.includes("\u2019") || cname.split(/\s+/).length > 2 || cname.length > 20) {
              continue;
            }
            const wlow = wtxt.toLowerCase();
            if (
              /\b(?:dog|puppy|pup|pet|cat)\b/.test(wlow) &&
              (spToks.size === 0 || Array.from(spToks).some((sp) => wlow.includes(sp))) &&
              !rawLow.includes(cname.toLowerCase()) &&
              !terms.includes(cname)
            ) {
              propAliases.push(cname);
            }
          }

          for (const wPart of windows) {
            if (wPart.partitionKey !== pksDid[0]) continue;
            const p1Part = pass1Results.get(wPart.unitId);
            if (!p1Part) continue;
            for (const ent of p1Part.entities) {
              if (ent.entity_type === "PERSON" || ent.entity_type === "PLACE_OR_ORG") continue;
              const cname = String(ent.canonical_name ?? "").trim();
              const bdef = String(ent.brief_definition ?? "").toLowerCase();
              if (!cname || cname.includes("'") || cname.includes("\u2019") || cname.split(/\s+/).length > 2 || cname.length > 20) {
                continue;
              }
              if (
                /\b(?:dog|puppy|pup|pet|cat)\b/.test(bdef) &&
                (spToks.size === 0 || Array.from(spToks).some((sp) => bdef.includes(sp))) &&
                !rawLow.includes(cname.toLowerCase()) &&
                !terms.includes(cname)
              ) {
                propAliases.push(cname);
              }
            }
          }

          terms = Array.from(new Set([...terms, ...propAliases.slice(0, 8)])).slice(0, 32);
        }
      }

      meta.stage1_index_terms = terms.join(" ").slice(0, 480);
      meta.stage1_context_line = summaries[0] ? summaries[0].slice(0, 220) : String(doc.title ?? "");

      const spans: Array<{
        start_byte: number;
        end_byte: number;
        index_terms: string;
        context_line: string;
      }> = [];
      for (const w of ws) {
        const p1 = pass1Results.get(w.unitId);
        if (!p1) continue;
        for (const s of w.docSlices) {
          if (s.docId === did) {
            spans.push({
              start_byte: s.startByte,
              end_byte: s.endByte,
              index_terms: p1.indexTerms.slice(0, 10).join(" "),
              context_line: p1.windowSummary.slice(0, 180),
            });
          }
        }
      }
      if (spans.length > 0) {
        meta.stage1_section_spans_json = JSON.stringify(spans);
      }
    }

    const pks = docToPks.get(did) ?? [];
    if (pks.length === 1) {
      const pk = pks[0]!;
      const allowedInPk = new Set(plan.partitions[pk] ?? []);
      const relList: Array<{ target_doc_id: string; target_title: string; relation: string }> = [];
      const seenRel = new Set([did]);

      const rawOut = meta.out_links_json;
      if (typeof rawOut === "string" && rawOut.trim()) {
        try {
          const parsedOut = JSON.parse(rawOut);
          if (Array.isArray(parsedOut)) {
            for (const ol of parsedOut) {
              if (!ol || typeof ol !== "object") continue;
              const obj = ol as Record<string, unknown>;
              const tid = String(obj.target_doc_id ?? "").trim();
              if (tid && !seenRel.has(tid) && allowedInPk.has(tid) && docsById.has(tid)) {
                seenRel.add(tid);
                relList.push({
                  target_doc_id: tid,
                  target_title: String(obj.target_title ?? docsById.get(tid)!.title ?? tid),
                  relation: String(obj.relation ?? "out_link"),
                });
              }
            }
          }
        } catch {
          // ignore malformed out_links_json
        }
      }

      for (const rl of resolvedLinksByPk.get(pk) ?? []) {
        const other =
          rl.from_doc_id === did ? rl.to_doc_id : rl.to_doc_id === did ? rl.from_doc_id : "";
        if (other && !seenRel.has(other) && allowedInPk.has(other) && docsById.has(other)) {
          seenRel.add(other);
          relList.push({
            target_doc_id: other,
            target_title: String(docsById.get(other)!.title ?? other),
            relation: `entity:${rl.entity || "resolved_link"}`,
          });
        }
      }

      for (const wc of wikiByLinkedDoc.get(did) ?? []) {
        if ((wc.native_metadata ?? {}).partition_key !== pk) continue;
        if (!seenRel.has(wc.doc_id)) {
          seenRel.add(wc.doc_id);
          relList.push({
            target_doc_id: wc.doc_id,
            target_title: String(wc.title),
            relation: "entity_wiki",
          });
        }
      }

      if (relList.length > 0) {
        meta.stage1_related_docs_json = JSON.stringify(relList.slice(0, 6));
      }
    }

    const primaryPk = pks[0] ?? "";
    const primarySg = String(plan.partitionMeta[primaryPk]?.scope_group ?? "");
    const canon = extractCanonicalMetadata(doc, {
      partitionKey: primaryPk,
      scopeGroup: primarySg,
      aliasMap: aliasMapByPk.get(primaryPk),
    });
    attachCanonicalMetadata(doc, canon);
  }

  if (plan.benchmark === "herb") {
    const cardsByPk = new Map<string, WikiCorpusDoc[]>();
    for (const c of finalCards) {
      const pkC = String(c.native_metadata?.partition_key ?? "");
      const arr = cardsByPk.get(pkC) ?? [];
      arr.push(c);
      cardsByPk.set(pkC, arr);
    }
    const dirPat =
      /\n+## (?:Cross-Artifact Hippocampal Entity Wiki Directory|Cross-Artifact Entity Wiki Directory)\b[\s\S]*?(?=\n## |$)/g;
    for (const [pk, pcards] of cardsByPk.entries()) {
      const prod = String(plan.partitionMeta[pk]?.scope_group ?? "");
      const hdoc = docsById.get(`herb_map/${prod}`);
      if (!hdoc || pcards.length === 0) continue;

      const dirLines = ["## Cross-Artifact Hippocampal Entity Wiki Directory"];
      for (const c of pcards.slice(0, 24)) {
        let lds: string[] = [];
        const rawLds = c.native_metadata?.linked_doc_ids_json;
        if (typeof rawLds === "string" && rawLds.trim()) {
          try {
            const parsed = JSON.parse(rawLds);
            if (Array.isArray(parsed)) lds = parsed.map((x) => String(x));
          } catch {
            lds = [];
          }
        }
        const ptrStr = lds
          .slice(0, 5)
          .map((x) => `[${x}]`)
          .join(", ");
        dirLines.push(`- **[${c.doc_id}] ${c.title}** (${lds.length} sources): ${ptrStr}`);
      }
      const base = String(hdoc.raw_utf8_text ?? "").replace(/\s+$/, "").replace(dirPat, "").replace(/\s+$/, "");
      hdoc.raw_utf8_text = `${base}\n\n${dirLines.join("\n")}\n`;
      if (!hdoc.native_metadata) hdoc.native_metadata = {};
      hdoc.native_metadata.stage1_index_terms = pcards
        .slice(0, 10)
        .map((c) => c.title)
        .join(" ")
        .slice(0, 320);
    }
  }
}
