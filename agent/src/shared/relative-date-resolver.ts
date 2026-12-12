/**
 * Deterministic Domain-Agnostic Relative Calendar Resolver (`shared/relative-date-resolver.ts`).
 *
 * Parses explicit calendar anchor dates from document titles, metadata badges, or headers
 * and resolves standard English relative date/time expressions into exact UTC calendar dates
 * as non-authoritative derived annotations (never mutating raw UTF-8 bytes or ReadReceipts).
 */

export interface CalendarAnchorDate {
  iso: string;
  year: number;
  month: number;
  day: number;
  weekday: string;
}

export interface ResolvedRelativeDateEntry {
  line: number;
  phrase: string;
  resolved: string;
}

const MONTH_NAMES = [
  "January",
  "February",
  "March",
  "April",
  "May",
  "June",
  "July",
  "August",
  "September",
  "October",
  "November",
  "December",
] as const;

const WEEKDAY_NAMES = [
  "Sunday",
  "Monday",
  "Tuesday",
  "Wednesday",
  "Thursday",
  "Friday",
  "Saturday",
] as const;

const MONTH_MAP = new Map<string, number>([
  ["january", 1], ["jan", 1],
  ["february", 2], ["feb", 2],
  ["march", 3], ["mar", 3],
  ["april", 4], ["apr", 4],
  ["may", 5],
  ["june", 6], ["jun", 6],
  ["july", 7], ["jul", 7],
  ["august", 8], ["aug", 8],
  ["september", 9], ["sept", 9], ["sep", 9],
  ["october", 10], ["oct", 10],
  ["november", 11], ["nov", 11],
  ["december", 12], ["dec", 12],
]);

const WEEKDAY_MAP = new Map<string, number>([
  ["sunday", 0], ["sun", 0],
  ["monday", 1], ["mon", 1],
  ["tuesday", 2], ["tue", 2], ["tues", 2],
  ["wednesday", 3], ["wed", 3],
  ["thursday", 4], ["thu", 4], ["thur", 4], ["thurs", 4],
  ["friday", 5], ["fri", 5],
  ["saturday", 6], ["sat", 6],
]);

const WORD_NUM_MAP = new Map<string, number>([
  ["a", 1], ["an", 1], ["one", 1],
  ["two", 2], ["a couple of", 2], ["couple of", 2],
  ["three", 3],
  ["four", 4],
  ["five", 5],
  ["six", 6],
  ["seven", 7],
  ["eight", 8],
  ["nine", 9],
  ["ten", 10],
]);

function pad2(n: number): string {
  return String(n).padStart(2, "0");
}

function buildValidatedAnchor(year: number, month: number, day: number): CalendarAnchorDate | undefined {
  if (month < 1 || month > 12 || day < 1 || day > 31) return undefined;
  const ms = Date.UTC(year, month - 1, day);
  const dt = new Date(ms);
  if (
    dt.getUTCFullYear() !== year ||
    dt.getUTCMonth() !== month - 1 ||
    dt.getUTCDate() !== day
  ) {
    return undefined;
  }
  return {
    iso: `${year}-${pad2(month)}-${pad2(day)}`,
    year,
    month,
    day,
    weekday: WEEKDAY_NAMES[dt.getUTCDay()]!,
  };
}

function addDaysUtc(anchor: { year: number; month: number; day: number }, deltaDays: number): Date {
  return new Date(Date.UTC(anchor.year, anchor.month - 1, anchor.day + deltaDays));
}

function addMonthsUtc(anchor: { year: number; month: number; day: number }, deltaMonths: number): Date {
  const zeroBasedTarget = anchor.year * 12 + (anchor.month - 1) + deltaMonths;
  const targetYear = Math.floor(zeroBasedTarget / 12);
  const targetMonthZero = ((zeroBasedTarget % 12) + 12) % 12;
  const maxDayInMonth = new Date(Date.UTC(targetYear, targetMonthZero + 1, 0)).getUTCDate();
  return new Date(Date.UTC(targetYear, targetMonthZero, Math.min(anchor.day, maxDayInMonth)));
}

function formatUtcFullDate(dt: Date): string {
  return `${MONTH_NAMES[dt.getUTCMonth()]} ${dt.getUTCDate()}, ${dt.getUTCFullYear()}`;
}

function formatUtcMonthYear(dt: Date): string {
  return `${MONTH_NAMES[dt.getUTCMonth()]} ${dt.getUTCFullYear()}`;
}

function formatWeekendRange(sat: Date, sun: Date): string {
  const sm = sat.getUTCMonth();
  const sy = sat.getUTCFullYear();
  const nm = sun.getUTCMonth();
  const ny = sun.getUTCFullYear();
  if (sy === ny && sm === nm) {
    return `${MONTH_NAMES[sm]} ${sat.getUTCDate()}-${sun.getUTCDate()}, ${sy}`;
  }
  if (sy === ny) {
    return `${MONTH_NAMES[sm]} ${sat.getUTCDate()} - ${MONTH_NAMES[nm]} ${sun.getUTCDate()}, ${sy}`;
  }
  return `${formatUtcFullDate(sat)} - ${formatUtcFullDate(sun)}`;
}

function parseQuantity(raw: string): number | undefined {
  const norm = raw.trim().toLowerCase().replace(/\s+/g, " ");
  const fromWord = WORD_NUM_MAP.get(norm);
  if (fromWord !== undefined) return fromWord;
  if (/^\d+$/.test(norm)) {
    const n = Number.parseInt(norm, 10);
    return Number.isFinite(n) && n >= 0 && n <= 3650 ? n : undefined;
  }
  return undefined;
}

/**
 * Extract the first valid calendar date anchor (`YYYY-MM-DD`, `DD Month YYYY`, or `Month DD, YYYY`).
 */
export function extractAnchorDateUtc(rawText: string): CalendarAnchorDate | undefined {
  if (!rawText || !rawText.trim()) return undefined;

  const isoMatch = rawText.match(/\b(19\d\d|20\d\d)-(0?[1-9]|1[0-2])-(0?[1-9]|[12]\d|3[01])\b/);
  if (isoMatch) {
    const valid = buildValidatedAnchor(
      Number.parseInt(isoMatch[1]!, 10),
      Number.parseInt(isoMatch[2]!, 10),
      Number.parseInt(isoMatch[3]!, 10),
    );
    if (valid) return valid;
  }

  const monthRegexPart =
    "(January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)";

  const dmyRe = new RegExp(`\\b(0?[1-9]|[12]\\d|3[01])\\s+${monthRegexPart}\\.?,?\\s+(19\\d\\d|20\\d\\d)\\b`, "i");
  const dmyMatch = rawText.match(dmyRe);
  if (dmyMatch) {
    const month = MONTH_MAP.get(dmyMatch[2]!.toLowerCase());
    if (month) {
      const valid = buildValidatedAnchor(
        Number.parseInt(dmyMatch[3]!, 10),
        month,
        Number.parseInt(dmyMatch[1]!, 10),
      );
      if (valid) return valid;
    }
  }

  const mdyRe = new RegExp(`\\b${monthRegexPart}\\.?\\s+(0?[1-9]|[12]\\d|3[01])(?:st|nd|rd|th)?,?\\s+(19\\d\\d|20\\d\\d)\\b`, "i");
  const mdyMatch = rawText.match(mdyRe);
  if (mdyMatch) {
    const month = MONTH_MAP.get(mdyMatch[1]!.toLowerCase());
    if (month) {
      const valid = buildValidatedAnchor(
        Number.parseInt(mdyMatch[3]!, 10),
        month,
        Number.parseInt(mdyMatch[2]!, 10),
      );
      if (valid) return valid;
    }
  }

  return undefined;
}

/**
 * Scan line-by-line for common relative calendar expressions and compute exact UTC dates
 * relative to `anchor`.
 */
export function resolveRelativeDateExpressions(
  text: string,
  anchor: { year: number; month: number; day: number },
  startLine = 1,
  maxEntries = 12,
): ResolvedRelativeDateEntry[] {
  const validated = buildValidatedAnchor(anchor.year, anchor.month, anchor.day);
  if (!validated || !text) return [];

  const anchorMs = Date.UTC(validated.year, validated.month - 1, validated.day);
  const anchorDow = new Date(anchorMs).getUTCDay();
  const maxDayInAnchorMonth = new Date(Date.UTC(validated.year, validated.month, 0)).getUTCDate();

  const out: ResolvedRelativeDateEntry[] = [];
  const seen = new Set<string>();
  const lines = text.split(/\r?\n/);

  const pushEntry = (line: number, phrase: string, resolved: string): void => {
    if (out.length >= maxEntries) return;
    const cleanPhrase = phrase.replace(/\s+/g, " ").trim();
    const key = `${line}::${cleanPhrase.toLowerCase()}`;
    if (!cleanPhrase || seen.has(key)) return;
    seen.add(key);
    out.push({ line, phrase: cleanPhrase, resolved });
  };

  for (let i = 0; i < lines.length && out.length < maxEntries; i += 1) {
    const lineNo = startLine + i;
    const lineText = lines[i]!;
    if (!lineText.trim()) continue;

    // 1. Deictic single-day terms
    for (const m of lineText.matchAll(/\b(yesterday|today|tonight|tomorrow)\b/gi)) {
      const kw = m[1]!.toLowerCase();
      const delta = kw === "yesterday" ? -1 : kw === "tomorrow" ? 1 : 0;
      pushEntry(lineNo, m[0], formatUtcFullDate(addDaysUtc(validated, delta)));
    }

    // 2. Weekend references
    for (const m of lineText.matchAll(/\b(?:over\s+the\s+weekend|last\s+weekend|this\s+past\s+weekend)\b/gi)) {
      const sunDelta = anchorDow === 0 ? -7 : -anchorDow;
      const satDelta = sunDelta - 1;
      pushEntry(
        lineNo,
        m[0],
        formatWeekendRange(addDaysUtc(validated, satDelta), addDaysUtc(validated, sunDelta)),
      );
    }
    for (const m of lineText.matchAll(/\bnext\s+weekend\b/gi)) {
      const satDelta = anchorDow === 6 ? 7 : 6 - anchorDow;
      const sunDelta = satDelta + 1;
      pushEntry(
        lineNo,
        m[0],
        formatWeekendRange(addDaysUtc(validated, satDelta), addDaysUtc(validated, sunDelta)),
      );
    }

    // 3. Weekday offsets: last / this past / next <Weekday>
    for (const m of lineText.matchAll(
      /\b(last|this\s+past|next)\s+(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|Mon|Tue|Tues|Wed|Thu|Thur|Thurs|Fri|Sat|Sun)\b/gi,
    )) {
      const dir = m[1]!.toLowerCase();
      const targetDow = WEEKDAY_MAP.get(m[2]!.toLowerCase());
      if (targetDow === undefined) continue;
      let delta: number;
      if (dir === "next") {
        delta = (targetDow - anchorDow + 7) % 7 || 7;
      } else {
        delta = -((anchorDow - targetDow + 7) % 7 || 7);
      }
      pushEntry(lineNo, m[0], formatUtcFullDate(addDaysUtc(validated, delta)));
    }

    // 4. Relative duration "<N> days/weeks/months/years ago" & "in <N> days/weeks/months/years"
    const qtyPattern =
      "(\\d+|(?:a\\s+)?couple\\s+of|a|an|one|two|three|four|five|six|seven|eight|nine|ten)";
    for (const m of lineText.matchAll(
      new RegExp(`\\b${qtyPattern}\\s+(days?|weeks?|months?|years?)\\s+ago\\b`, "gi"),
    )) {
      const qty = parseQuantity(m[1]!);
      if (qty === undefined) continue;
      const unit = m[2]!.toLowerCase();
      if (unit.startsWith("day")) {
        pushEntry(lineNo, m[0], formatUtcFullDate(addDaysUtc(validated, -qty)));
      } else if (unit.startsWith("week")) {
        pushEntry(lineNo, m[0], formatUtcFullDate(addDaysUtc(validated, -(qty * 7))));
      } else if (unit.startsWith("month")) {
        const shifted = addMonthsUtc(validated, -qty);
        pushEntry(lineNo, m[0], `${formatUtcFullDate(shifted)} (~${formatUtcMonthYear(shifted)})`);
      } else if (unit.startsWith("year")) {
        pushEntry(lineNo, m[0], String(validated.year - qty));
      }
    }
    for (const m of lineText.matchAll(
      new RegExp(`\\bin\\s+${qtyPattern}\\s+(days?|weeks?|months?|years?)\\b`, "gi"),
    )) {
      const qty = parseQuantity(m[1]!);
      if (qty === undefined) continue;
      const unit = m[2]!.toLowerCase();
      if (unit.startsWith("day")) {
        pushEntry(lineNo, m[0], formatUtcFullDate(addDaysUtc(validated, qty)));
      } else if (unit.startsWith("week")) {
        pushEntry(lineNo, m[0], formatUtcFullDate(addDaysUtc(validated, qty * 7)));
      } else if (unit.startsWith("month")) {
        const shifted = addMonthsUtc(validated, qty);
        pushEntry(lineNo, m[0], `${formatUtcFullDate(shifted)} (~${formatUtcMonthYear(shifted)})`);
      } else if (unit.startsWith("year")) {
        pushEntry(lineNo, m[0], String(validated.year + qty));
      }
    }

    // 5. Same-month ordinal date phrases ("on the 11th", "by the 24th")
    for (const m of lineText.matchAll(
      /\b(?:on|by|since|until|before|after|around)\s+the\s+(\d{1,2})(?:st|nd|rd|th)\b(?!\s+(?:time|floor|place|part|step|round|year|century|grade|edition|version|quarter|section|chapter|line|row|day|attempt|try|session|hour|minute|second|month|week))/gi,
    )) {
      const ordDay = Number.parseInt(m[1]!, 10);
      if (ordDay >= 1 && ordDay <= maxDayInAnchorMonth) {
        const sameMonth = buildValidatedAnchor(validated.year, validated.month, ordDay);
        if (sameMonth) {
          pushEntry(
            lineNo,
            m[0],
            `${MONTH_NAMES[sameMonth.month - 1]} ${sameMonth.day}, ${sameMonth.year}`,
          );
        }
      }
    }

    // 6. Broad period offsets: last/next week/month/year
    for (const m of lineText.matchAll(/\b(last|next)\s+(week|month|year)\b/gi)) {
      const dir = m[1]!.toLowerCase() === "last" ? -1 : 1;
      const unit = m[2]!.toLowerCase();
      if (unit === "week") {
        pushEntry(lineNo, m[0], `week of ${formatUtcFullDate(addDaysUtc(validated, dir * 7))}`);
      } else if (unit === "month") {
        pushEntry(lineNo, m[0], formatUtcMonthYear(addMonthsUtc(validated, dir)));
      } else if (unit === "year") {
        pushEntry(lineNo, m[0], String(validated.year + dir));
      }
    }
  }

  return out;
}

/**
 * Build a compact single-line derived calendar anchor annotation when a document exposes an
 * explicit calendar anchor and contains relative date expressions.
 */
export function buildDerivedCalendarAnnotation(params: {
  title?: string;
  metadataText?: string;
  text: string;
  startLine?: number;
  maxEntries?: number;
}): string | undefined {
  const headLines = params.text.split(/\r?\n/).slice(0, 3).join("\n");
  const anchor =
    extractAnchorDateUtc(params.metadataText ?? "") ??
    extractAnchorDateUtc(params.title ?? "") ??
    extractAnchorDateUtc(headLines);
  if (!anchor) return undefined;

  const entries = resolveRelativeDateExpressions(
    params.text,
    anchor,
    params.startLine ?? 1,
    params.maxEntries ?? 12,
  );
  if (entries.length === 0) return undefined;

  const rendered = entries.map((e) => `L${e.line} "${e.phrase}" -> ${e.resolved}`).join("; ");
  return `[Derived Calendar Anchors (doc_anchor=${anchor.iso} ${anchor.weekday.slice(0, 3)}) — derived helper; verify against verbatim text: ${rendered}]`;
}
