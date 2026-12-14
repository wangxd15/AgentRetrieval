/**
 * Post-verification uncovered speaker fact extraction & Wiki card backfill (`wiki/passes/backfill.ts`).
 */

import { sag2Tokens } from "../../retrieval/sag2-analyzer.ts";
import {
  escapeRegExp,
  GENERIC_RESOLUTION_STOPWORDS,
  LineByteIndex,
  pyCmpStr,
  SRC_CITE_RE,
} from "../common.ts";
import type { Pass1UnitResult, WikiCorpusDoc } from "../models.ts";
import type { PartitionPlan, SlidingWindowUnit } from "../planner.ts";

const BACKFILL_COMMON_STOPWORDS = new Set([
  ...GENERIC_RESOLUTION_STOPWORDS,
  "said",
  "told",
  "noted",
  "reported",
  "mentioned",
  "described",
  "stated",
  "asked",
  "shared",
  "discussed",
  "also",
  "been",
  "were",
  "have",
  "having",
  "their",
  "there",
  "where",
  "when",
  "that",
  "this",
  "they",
  "them",
  "what",
  "which",
  "while",
  "after",
  "before",
  "during",
  "since",
  "until",
  "because",
  "found",
  "other",
  "another",
  "named",
  "called",
  "obtained",
  "identified",
  "considered",
  "confirmed",
  "attended",
  "visually",
  "conclusively",
  "whether",
  "previously",
  "usually",
  "excerpts",
  "accounts",
  "reconciled",
  "placeholder",
  "year-only",
  "unnamed",
  "context",
  "shown",
  "several",
  "however",
  "although",
  "small",
  "using",
  "making",
  "taking",
  "feeling",
  "tried",
  "tries",
  "latest",
  "known",
  "adjusted",
  "especially",
  "close",
  "clear",
  "represents",
]);

const MAX_CARD_UTF8_BYTES = 31_200;
const CONCRETE_INSTANCE_RE =
  /\b(?:won|win|lost|game|match|tournament|hike|hiked|trip|visited|bought|got|adopted|breeder|shelter|gift|shoes|figurines|roses|dahlias|made|painted|drew|book|wrote|class|workshop|moved|met|married|died|accident|award|race|parade|speech|mentor|school|university|degree|job|career|office|military|\d+)\b/i;

export function sec23BodyLines(sec23Text: string): string[] {
  let in23 = false;
  const out: string[] = [];
  for (const ln of sec23Text.split(/\r?\n/)) {
    const s = ln.trim();
    if (s.startsWith("## 2.") || s.startsWith("## 3.")) {
      in23 = true;
      continue;
    }
    if (s.startsWith("## ")) {
      in23 = false;
      continue;
    }
    if (in23 && s.startsWith("- ")) {
      out.push(s);
    }
  }
  return out;
}

export function refreshCardIndexTerms(card: WikiCorpusDoc): void {
  const rawText = String(card.raw_utf8_text ?? "");
  if (!card.native_metadata) card.native_metadata = {};
  const nm = card.native_metadata;
  const existing = String(nm.stage1_index_terms ?? "")
    .split("|")
    .map((t) => t.trim())
    .filter(Boolean);
  const seen = new Set(existing.map((t) => t.toLowerCase()));
  let curSec = 0;
  const tokenCounts = new Map<string, number>();
  const bulletRows: Array<[number, boolean, string[]]> = [];

  for (const ln of rawText.split(/\r?\n/)) {
    const st = ln.trim();
    const mSec = /^## ([2-7])\./.exec(st);
    if (mSec) {
      curSec = Number(mSec[1]);
      continue;
    }
    if (st.startsWith("## ")) {
      curSec = 0;
      continue;
    }
    if (curSec === 0 || !st.startsWith("- ")) continue;

    let cleaned = st.replace(new RegExp(SRC_CITE_RE.source, "g"), "");
    cleaned = cleaned.replace(/^-\s*(?:`[^`]+`:?\s*)?(?:\([^)]*\)\s*)?/, "");
    cleaned = cleaned.replace(/\[[^\]]*\]:?\s*/g, " ");
    const isConcreteOrMedia = curSec === 4 || CONCRETE_INSTANCE_RE.test(cleaned);
    const lineToks: string[] = [];
    for (const tok of sag2Tokens(cleaned)) {
      const tl = tok.toLowerCase();
      if (
        tl.length >= 4 &&
        !BACKFILL_COMMON_STOPWORDS.has(tl) &&
        !seen.has(tl) &&
        !/^\d+$/.test(tl) &&
        !/^\d{4}-\d{2}(?:-\d{2})?$/.test(tl)
      ) {
        tokenCounts.set(tl, (tokenCounts.get(tl) ?? 0) + 1);
        lineToks.push(tl);
      }
    }
    if (lineToks.length > 0) {
      bulletRows.push([curSec, isConcreteOrMedia, lineToks]);
    }
  }

  const orderedCandidates: string[] = [];
  const chosenSet = new Set(seen);
  const tiers = [
    bulletRows.filter((r) => r[1] && (r[0] === 7 || r[0] === 4)),
    bulletRows.filter((r) => r[1] && r[0] !== 7 && r[0] !== 4),
    bulletRows.filter((r) => !r[1]),
  ];

  for (const tierRows of tiers) {
    const perRowSorted = tierRows.map((r) =>
      Array.from(new Set(r[2])).sort((a, b) => (tokenCounts.get(a) ?? 0) - (tokenCounts.get(b) ?? 0)),
    );
    const maxLen = perRowSorted.reduce((acc, lst) => Math.max(acc, lst.length), 0);
    for (let col = 0; col < maxLen; col += 1) {
      for (const lst of perRowSorted) {
        if (col < lst.length) {
          const tok = lst[col]!;
          if (!chosenSet.has(tok)) {
            chosenSet.add(tok);
            orderedCandidates.push(tok);
          }
        }
      }
    }
  }

  const terms = [...existing];
  let totalChars = terms.join(" | ").length;
  for (const tok of orderedCandidates) {
    if (terms.length >= 140) break;
    const sepLen = terms.length > 0 ? 3 : 0;
    if (totalChars + sepLen + tok.length > 1400) continue;
    terms.push(tok);
    totalChars += sepLen + tok.length;
  }
  nm.stage1_index_terms = terms.join(" | ").slice(0, 1400);
}

function extractSpeakerCardMap(options: {
  verifiedCards: readonly WikiCorpusDoc[];
  plan: PartitionPlan;
  docsById: ReadonlyMap<string, WikiCorpusDoc>;
}): Map<string, Array<{ card: WikiCorpusDoc; lowerName: string }>> {
  const { verifiedCards, plan, docsById } = options;
  const byPk = new Map<string, Array<{ card: WikiCorpusDoc; lowerName: string }>>();
  const participantsByPk = new Map<string, Set<string>>();

  for (const [pk, dids] of Object.entries(plan.partitions)) {
    for (const did of dids.slice(0, 3)) {
      const rawTxt = String(docsById.get(did)?.raw_utf8_text ?? "");
      const firstLine = rawTxt.split(/\r?\n/, 1)[0] ?? "";
      const mSp = /Speakers:\s*([^\n|]+)/i.exec(firstLine);
      if (mSp) {
        const set = participantsByPk.get(pk) ?? new Set<string>();
        for (const part of mSp[1]!.split(",")) {
          const sp = part.trim().toLowerCase();
          if (sp) set.add(sp);
        }
        participantsByPk.set(pk, set);
      }
    }
  }

  for (const c of verifiedCards) {
    const nm = c.native_metadata ?? {};
    if (nm.wiki_card_type !== "entity_evolution") continue;
    const pk = String(nm.partition_key ?? "");
    const txt = String(c.raw_utf8_text ?? "");
    if (!txt.includes("| Type: `PERSON`")) continue;
    const firstLn = txt.split(/\r?\n/, 1)[0] ?? "";
    const cname = firstLn.startsWith("# ") ? firstLn.slice(2).trim() : "";
    const clow = cname.toLowerCase();
    if (!clow) continue;

    const parts = participantsByPk.get(pk);
    const matches = parts
      ? parts.has(clow) || (clow.split(/\s+/).length === 1 && !clow.includes("'") && !clow.includes("\u2019"))
      : !clow.includes("'") && !clow.includes("\u2019") && clow.split(/\s+/).length <= 2;

    if (matches) {
      const arr = byPk.get(pk) ?? [];
      arr.push({ card: c, lowerName: clow });
      byPk.set(pk, arr);
    }
  }

  return byPk;
}

interface PendingBackfillBullet {
  idx: number;
  doc_id: string;
  text: string;
  is_concrete: boolean;
}

function insertBackfilledBulletsIntoCard(options: {
  card: WikiCorpusDoc;
  bullets: readonly PendingBackfillBullet[];
  newDocIds: readonly string[];
  allowedDocs: ReadonlySet<string>;
  lineIndexes: ReadonlyMap<string, LineByteIndex>;
}): number {
  const { card, bullets, newDocIds, allowedDocs, lineIndexes } = options;
  if (bullets.length === 0) return 0;

  let txt = String(card.raw_utf8_text ?? "").replace(/\s+$/, "");
  if (!card.native_metadata) card.native_metadata = {};
  const nm = card.native_metadata;

  let linked: string[] = [];
  if (typeof nm.linked_doc_ids_json === "string" && nm.linked_doc_ids_json.trim()) {
    try {
      const parsed = JSON.parse(nm.linked_doc_ids_json);
      if (Array.isArray(parsed)) linked = parsed.map((x) => String(x));
    } catch {
      linked = [];
    }
  }

  const addedDocs: string[] = [];
  for (const did of newDocIds) {
    if (allowedDocs.has(did) && !linked.includes(did)) {
      linked.push(did);
      addedDocs.push(did);
    }
  }

  const linkedHeadingRe = /^## Linked Raw Sources\b/m;
  if (addedDocs.length > 0 && /^## Linked Raw Sources\s*\n/m.test(txt)) {
    txt = `${txt}\n${addedDocs.map((d) => `- \`${d}\``).join("\n")}`;
  }

  const sec7Header = "## 7. Supplemental Turn Fact Ledger\n";
  const mLinked = linkedHeadingRe.exec(txt);
  let prefix: string;
  let suffix: string;
  if (mLinked) {
    prefix = txt.slice(0, mLinked.index).replace(/\s+$/, "");
    suffix = `\n\n${txt.slice(mLinked.index).replace(/^\n+/, "")}\n`;
  } else {
    prefix = txt;
    suffix = "\n";
  }

  const baseBytes = Buffer.byteLength(`${prefix}\n\n${sec7Header}${suffix}`, "utf-8");
  const totalBulletBytes = bullets.reduce(
    (sum, b) => sum + Buffer.byteLength(`${b.text}\n`, "utf-8"),
    0,
  );

  let chosen: PendingBackfillBullet[];
  if (baseBytes + totalBulletBytes <= MAX_CARD_UTF8_BYTES) {
    chosen = [...bullets];
  } else {
    let usedBytes = baseBytes;
    chosen = [];
    const prioritized = [
      ...bullets.filter((b) => b.is_concrete),
      ...bullets.filter((b) => !b.is_concrete),
    ];
    for (const b of prioritized) {
      const bBytes = Buffer.byteLength(`${b.text}\n`, "utf-8");
      if (usedBytes + bBytes <= MAX_CARD_UTF8_BYTES) {
        chosen.push(b);
        usedBytes += bBytes;
      }
    }
    chosen.sort((a, b) => a.idx - b.idx);
  }

  if (chosen.length === 0) return 0;

  const chosenDocIds = new Set(chosen.map((b) => b.doc_id));
  const origLinked = linked.slice(0, linked.length - addedDocs.length);
  const finalAdded = addedDocs.filter((d) => chosenDocIds.has(d));
  nm.linked_doc_ids_json = JSON.stringify([...origLinked, ...finalAdded]);

  if (finalAdded.length !== addedDocs.length && mLinked) {
    const rawOrig = String(card.raw_utf8_text ?? "").replace(/\s+$/, "");
    const mOrigLrs = linkedHeadingRe.exec(rawOrig);
    if (mOrigLrs) {
      const origLrs = rawOrig.slice(mOrigLrs.index).replace(/\s+$/, "");
      const tailStr = finalAdded.map((d) => `- \`${d}\``).join("\n");
      suffix = `\n\n${origLrs}${tailStr ? `\n${tailStr}` : ""}\n`;
    }
  }

  const ledgerBody = sec7Header + chosen.map((b) => `${b.text}\n`).join("");
  card.raw_utf8_text = `${prefix}\n\n${ledgerBody.replace(/\s+$/, "")}${suffix}`;
  refreshCardIndexTerms(card);

  for (const m of card.raw_utf8_text.matchAll(new RegExp(SRC_CITE_RE.source, "g"))) {
    const did = m[1]!.trim();
    const l1 = Number(m[2]);
    const l2 = Number(m[3]);
    const sb = Number(m[4]);
    const eb = Number(m[5]);
    const lidx = lineIndexes.get(did);
    if (!allowedDocs.has(did) || !lidx) {
      throw new Error(`Backfill pointer partition error: ${did} in ${card.doc_id}`);
    }
    if (!(l1 >= 1 && l1 <= l2 && l2 <= lidx.numLines && sb >= 0 && sb <= eb && eb <= lidx.totalBytes)) {
      throw new Error(`Backfill invalid byte span ${did}#L${l1}-L${l2} (${sb}..${eb})`);
    }
  }

  return chosen.length;
}

export function backfillUncoveredSpeakerFacts(options: {
  verifiedCards: readonly WikiCorpusDoc[];
  plan: PartitionPlan;
  windows: readonly SlidingWindowUnit[];
  pass1Results: ReadonlyMap<string, Pass1UnitResult>;
  lineIndexes: ReadonlyMap<string, LineByteIndex>;
  docsById: ReadonlyMap<string, WikiCorpusDoc>;
}): { cards_updated: number; facts_backfilled: number } {
  const { verifiedCards, plan, windows, pass1Results, lineIndexes, docsById } = options;
  if (plan.isolationMode !== "isolated_conversation") {
    return { cards_updated: 0, facts_backfilled: 0 };
  }

  const winByPk = new Map<string, SlidingWindowUnit[]>();
  for (const w of windows) {
    const arr = winByPk.get(w.partitionKey) ?? [];
    arr.push(w);
    winByPk.set(w.partitionKey, arr);
  }

  const speakersByPk = extractSpeakerCardMap({ verifiedCards, plan, docsById });
  let cardsUpdated = 0;
  let factsBackfilled = 0;

  for (const [pk, speakerCards] of speakersByPk.entries()) {
    if (speakerCards.length === 0) continue;
    const allowedDocs = new Set(plan.partitions[pk] ?? []);
    const speakerNames = new Set(speakerCards.map((s) => s.lowerName));

    interface CardState {
      card: WikiCorpusDoc;
      covered: Map<string, Array<[number, number, Set<string>]>>;
      cardFactSigs: Array<Set<string>>;
      sec4Lines: Set<string>;
      newBullets: PendingBackfillBullet[];
      newDocIds: string[];
    }
    const perCardState = new Map<string, CardState>();

    for (const { card } of speakerCards) {
      const rawTxt = String(card.raw_utf8_text ?? "");
      const sec23Match = rawTxt.split(/^## (?:4|5|6|7|Linked Raw Sources)\b/m, 1)[0] ?? "";
      const covered = new Map<string, Array<[number, number, Set<string>]>>();
      const cardFactSigs: Array<Set<string>> = [];

      for (const ln of sec23BodyLines(sec23Match)) {
        const plainLn = ln.replace(new RegExp(SRC_CITE_RE.source, "g"), "");
        const toksLn = new Set<string>();
        for (const t of sag2Tokens(plainLn)) {
          const tl = t.toLowerCase();
          if (
            (t.length >= 4 || /^\d+$/.test(t)) &&
            !BACKFILL_COMMON_STOPWORDS.has(tl) &&
            !speakerNames.has(tl)
          ) {
            toksLn.add(tl);
          }
        }
        if (toksLn.size > 0) cardFactSigs.push(toksLn);
        for (const m of ln.matchAll(new RegExp(SRC_CITE_RE.source, "g"))) {
          const did = m[1]!.trim();
          const arr = covered.get(did) ?? [];
          arr.push([Number(m[2]), Number(m[3]), toksLn]);
          covered.set(did, arr);
        }
      }

      const sec4Lines = new Set<string>();
      const mS4 = /^## 4\.[\s\S]*?(?=\n## |\s*$)/m.exec(rawTxt);
      if (mS4) {
        for (const m of mS4[0].matchAll(new RegExp(SRC_CITE_RE.source, "g"))) {
          const didM = m[1]!.trim();
          const l1M = Number(m[2]);
          const l2M = Number(m[3]);
          for (let lnX = l1M; lnX <= l2M; lnX += 1) {
            sec4Lines.add(`${didM}\0${lnX}`);
          }
        }
      }

      perCardState.set(card.doc_id, {
        card,
        covered,
        cardFactSigs,
        sec4Lines,
        newBullets: [],
        newDocIds: [],
      });
    }

    const partWins = [...(winByPk.get(pk) ?? [])].sort((a, b) => {
      if (a.orderKey[0] !== b.orderKey[0]) return a.orderKey[0] - b.orderKey[0];
      if (a.orderKey[1] !== b.orderKey[1]) return pyCmpStr(a.orderKey[1], b.orderKey[1]);
      return a.orderKey[2] - b.orderKey[2];
    });

    for (const w of partWins) {
      const p1 = pass1Results.get(w.unitId);
      if (!p1) continue;

      interface CandItem {
        doc_id: string;
        l1: number;
        l2: number;
        actor: string;
        iso: string;
        fact: string;
      }
      const candItems: CandItem[] = [];
      const epSpans: Array<[string, number, number]> = [];

      for (const ev of p1.episodicEvents) {
        if (ev.origin === "assistant_proposal" || ev.state === "PROPOSAL_ONLY") continue;
        epSpans.push([ev.doc_id, ev.start_line, ev.end_line]);
        candItems.push({
          doc_id: ev.doc_id,
          l1: ev.start_line,
          l2: ev.end_line,
          actor: ev.speaker_or_actor,
          iso: ev.iso_date || w.anchorIso || "0000-00-00",
          fact: ev.fact.trim(),
        });
      }

      for (const sa of p1.semanticAttributes) {
        if (
          epSpans.some(
            ([edid, el1, el2]) => edid === sa.doc_id && el1 <= sa.end_line && sa.start_line <= el2,
          )
        ) {
          continue;
        }
        const subj = sa.subject.trim();
        const attr = sa.attribute.trim();
        const val = sa.value.trim();
        const cond = sa.scope_condition.trim();
        if (!subj || !val) continue;
        const stmt = `${subj} ${attr}: ${val}${cond ? ` (${cond})` : ""}`;
        candItems.push({
          doc_id: sa.doc_id,
          l1: sa.start_line,
          l2: sa.end_line,
          actor: subj,
          iso: w.anchorIso || "0000-00-00",
          fact: stmt,
        });
      }

      candItems.sort((a, b) => {
        if (a.iso !== b.iso) return pyCmpStr(a.iso, b.iso);
        if (a.doc_id !== b.doc_id) return pyCmpStr(a.doc_id, b.doc_id);
        if (a.l1 !== b.l1) return a.l1 - b.l1;
        return a.l2 - b.l2;
      });

      for (const it of candItems) {
        const lidx = lineIndexes.get(it.doc_id);
        if (!it.fact || !allowedDocs.has(it.doc_id) || !lidx) continue;
        const l1 = Math.max(1, Math.min(it.l1, lidx.numLines));
        const l2 = Math.max(l1, Math.min(it.l2, lidx.numLines));
        const [sb, eb] = lidx.spanBytes(l1, l2);
        const actorLow = it.actor.toLowerCase().replace(/\u2019/g, "'");

        for (const { card, lowerName } of speakerCards) {
          const nameRe = new RegExp(`(?:^|[^\\w'])${escapeRegExp(lowerName)}(?!'s\\b|\\w)`);
          if (!nameRe.test(actorLow)) continue;
          const st = perCardState.get(card.doc_id)!;
          let localFact = it.fact;
          let overlapsSec4 = false;
          for (let lnX = l1; lnX <= l2; lnX += 1) {
            if (st.sec4Lines.has(`${it.doc_id}\0${lnX}`)) {
              overlapsSec4 = true;
              break;
            }
          }
          if (overlapsSec4) {
            localFact = localFact
              .replace(/,?\s+and\s+shared\s+a\s+(?:photo|photograph|image|picture)\b.*$/i, "")
              .trim();
            if (/\bshared\s+a\s+(?:photo|photograph|image|picture)\b/i.test(localFact)) continue;
          }

          const factToks = new Set<string>();
          for (const t of sag2Tokens(localFact)) {
            const tl = t.toLowerCase();
            if (
              (t.length >= 4 || /^\d+$/.test(t)) &&
              !BACKFILL_COMMON_STOPWORDS.has(tl) &&
              !speakerNames.has(tl)
            ) {
              factToks.add(tl);
            }
          }
          if (factToks.size === 0) continue;

          let already = false;
          for (const [bL1, bL2, bToks] of st.covered.get(it.doc_id) ?? []) {
            if (bL1 <= l2 && l1 <= bL2) {
              let hits = 0;
              for (const tok of factToks) {
                if (bToks.has(tok)) hits += 1;
              }
              if (hits / Math.max(1, factToks.size) >= 0.65) {
                already = true;
                break;
              }
            }
          }
          if (already) continue;

          const isConcrete = CONCRETE_INSTANCE_RE.test(localFact);
          if (
            !isConcrete &&
            st.cardFactSigs.some((prevSig) => {
              let hits = 0;
              for (const tok of factToks) {
                if (prevSig.has(tok)) hits += 1;
              }
              return hits / Math.max(1, factToks.size) >= 0.7;
            })
          ) {
            continue;
          }

          const leadStripRe = new RegExp(
            `^${escapeRegExp(lowerName)}\\s+(?:said\\s+${escapeRegExp(lowerName)}\\s+|announced\\s+that\\s+|reported\\s+that\\s+|mentioned\\s+that\\s+|explained\\s+that\\s+|shared\\s+that\\s+)?`,
            "i",
          );
          let compactFact = localFact.replace(leadStripRe, "").trim();
          if (compactFact.length > 160) {
            const head = compactFact.slice(0, 157);
            const lastSp = head.lastIndexOf(" ");
            compactFact = `${(lastSp > 0 ? head.slice(0, lastSp) : head).replace(/[\s,;:|]+$/g, "")}...`;
          }
          const bullet = `- \`${it.iso}\`: ${compactFact} [[source: ${it.doc_id}#L${l1}-L${l2} (bytes ${sb}..${eb})]]`;
          st.newBullets.push({
            idx: st.newBullets.length,
            doc_id: it.doc_id,
            text: bullet,
            is_concrete: isConcrete,
          });
          st.newDocIds.push(it.doc_id);
          const covArr = st.covered.get(it.doc_id) ?? [];
          covArr.push([l1, l2, factToks]);
          st.covered.set(it.doc_id, covArr);
          st.cardFactSigs.push(factToks);
        }
      }
    }

    for (const st of perCardState.values()) {
      if (st.newBullets.length > 0) {
        const inserted = insertBackfilledBulletsIntoCard({
          card: st.card,
          bullets: st.newBullets,
          newDocIds: st.newDocIds,
          allowedDocs,
          lineIndexes,
        });
        if (inserted > 0) {
          cardsUpdated += 1;
          factsBackfilled += inserted;
        }
      }
    }
  }

  return { cards_updated: cardsUpdated, facts_backfilled: factsBackfilled };
}
