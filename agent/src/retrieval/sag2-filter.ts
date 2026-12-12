import fs from "node:fs";
import path from "node:path";
import {
  extractOutermostJsonObject,
  mapGlmThinkingToPiLevel,
  OPENAI_COMPAT_DEFAULT_BASE_URL,
  parseOpenAiChatResponseTextAndUsage,
  type GlmThinkingLevel,
} from "../shared/openai-wire.ts";
import {
  normalizeSecretToken,
  resolveOpenAiCompatApiKey,
  resolveRepoRoot,
} from "../shared/runtime-paths.ts";

export const SAG2_CANDIDATE_POOL_LIMIT = 30;
const DEFAULT_FILTER_TIMEOUT_MS = 4_000;
const DEFAULT_FILTER_MAX_TERMS = 10;
const LLM_FILTER_CACHE_MAX = 512;

/**
 * Conservative English function words, contraction fragments, and generic discourse fillers
 * observed polluting post-extraction SAG2 term slots without helping entity/bridge recall.
 * Never added to Sag2Analyzer.stopwords directly so multi-word phrase segmentation stays intact.
 */
const POST_EXTRACTION_NOISE_WORDS = new Set<string>([
  "the", "a", "an", "of", "in", "on", "at", "to", "for", "and", "or", "is", "are", "was", "were",
  "be", "by", "with", "from", "which", "what", "who", "how", "when", "where", "does", "do", "did",
  "that", "this", "it", "as",
  "i", "me", "my", "myself", "we", "us", "our", "ours", "ourselves",
  "you", "your", "yours", "yourself", "yourselves",
  "he", "him", "his", "himself", "she", "her", "hers", "herself",
  "they", "them", "their", "theirs", "themselves",
  "its", "itself", "these", "those",
  "am", "been", "being", "have", "has", "had", "having", "doing",
  "will", "would", "shall", "should", "can", "could", "may", "might", "must",
  "s", "t", "m", "d", "ll", "ve", "re", "don", "doesn", "didn", "won", "wouldn",
  "isn", "aren", "wasn", "weren", "hasn", "haven", "hadn", "couldn", "shouldn",
  "about", "above", "across", "after", "again", "against", "all", "almost",
  "alone", "along", "already", "also", "although", "always", "among", "another",
  "any", "anyone", "anything", "anywhere", "around", "because", "before",
  "behind", "below", "beneath", "beside", "between", "beyond", "both", "but",
  "each", "either", "else", "enough", "even", "ever", "every", "everyone",
  "everything", "few", "following", "further", "furthermore", "hence", "here",
  "however", "if", "indeed", "instead", "into", "just", "less", "let", "like",
  "likely", "many", "maybe", "meantime", "meanwhile", "more", "moreover", "most",
  "mostly", "much", "neither", "never", "nevertheless", "next", "no", "none",
  "nor", "not", "nothing", "now", "off", "often", "once", "only", "onto",
  "other", "others", "otherwise", "out", "over", "own", "perhaps", "quite",
  "rather", "really", "same", "several", "since", "so", "some", "someone",
  "something", "sometimes", "somewhere", "soon", "still", "such", "than",
  "then", "there", "therefore", "though", "through", "throughout", "thus",
  "together", "too", "toward", "towards", "under", "unless", "until", "up",
  "upon", "very", "via", "well", "whatever", "whenever", "wherever", "whether",
  "while", "within", "without", "yet",
  "meant", "widely", "half", "lasted", "witnessed", "centuries", "century",
  "first", "second", "third", "fourth", "fifth",
  "see", "saw", "seen", "say", "said", "says", "tell", "told", "ask", "asked",
  "make", "made", "makes", "making", "get", "got", "gets", "getting",
  "give", "gave", "given", "goes", "going", "gone", "went", "come", "came",
  "coming", "take", "took", "taken", "taking", "want", "wanted", "wants",
  "need", "needed", "needs", "try", "tried", "trying", "look", "looked",
  "looking", "seem", "seemed", "seems", "become", "became", "becomes",
  "becoming", "keep", "kept", "keeps", "put", "puts", "putting",
  "use", "used", "uses", "using", "way", "ways", "thing", "things",
  "lot", "lots", "kind", "kinds", "sort", "part", "parts", "bit",
  "example", "note", "noted", "show", "shown", "shows", "showed",
  "feel", "felt", "believe", "thought", "think", "know", "knew", "known", "knows",
]);

const BROKEN_ISO_FRAG_RE = /^\d{2}t\d{2}$/i;
const SINGLE_ASCII_LETTER_RE = /^[a-z]$/;

// Artifact-enumeration patterns (e.g., HERB Slack/PR/customer/ISO timestamp fanout queries).
const HERB_SLACK_ID_RE = /^\d{8}-\d+-[0-9a-f]{4,}$/i;
const HERB_CUST_ID_RE = /^cust-\d+$/i;
const HERB_DOC_SLUG_RE = /^(?:product_dev|github_com)_[a-z0-9_]+$/i;
const FULL_ISO_DAY_HOUR_RE = /^\d{4}-\d{2}-\d{2}t\d{2}$/i;

export type Sag2FilterThinking = "none" | GlmThinkingLevel;

export interface Sag2LlmFilterConfig {
  modelId: string;
  baseUrl: string;
  apiKey: string;
  timeoutMs: number;
  thinking: Sag2FilterThinking;
  maxTerms: number;
  fetchFn?: typeof fetch;
}

const SAG2_FILTER_SYSTEM_PROMPT = `You are a Retrieval Query Expansion Filter preserving entity & artifact cross-references.
Given a user question and up to 30 candidate expansion terms, select the 6 to 10 most discriminative terms/phrases directly helpful for answering the question.
CRITICAL PRESERVATION RULES:
1. Preserve specific person names, product/component names, customer IDs, document/PR/ticket/Slack artifact IDs, technical tokens (x8, v2, p99, 1gb, config keys, error codes), and concrete domain bridge concepts.
2. Drop generic English function words, conversational verbs, vague discourse filler, boilerplate nouns without entity signal, broken timestamp fragments, and clearly off-topic concepts.
Keep exact spelling from the candidate list. Return STRICT JSON only:
{"keep": ["term1", "term2", ...]}`;

const llmFilterCache = new Map<string, readonly string[]>();

/**
 * Return true if a post-extraction SAG2 term is pure stopword/discourse/fragment noise.
 * Technical tokens (`x8`, `v2`, `p99`, `1gb`), person names, IDs, and content phrases are preserved.
 */
export function isNoiseSag2ExpandedTerm(term: string): boolean {
  const low = term.trim().toLowerCase();
  if (!low) return true;
  if (BROKEN_ISO_FRAG_RE.test(low) || SINGLE_ASCII_LETTER_RE.test(low)) return true;
  if (POST_EXTRACTION_NOISE_WORDS.has(low)) return true;

  const parts = low.split(/\s+/).filter(Boolean);
  if (parts.length === 0) return true;
  if (parts.some((p) => BROKEN_ISO_FRAG_RE.test(p))) return true;
  if (parts.length > 1) {
    if (SINGLE_ASCII_LETTER_RE.test(parts[0]!) || SINGLE_ASCII_LETTER_RE.test(parts[parts.length - 1]!)) {
      return true;
    }
    if (parts.every((p) => POST_EXTRACTION_NOISE_WORDS.has(p))) return true;
  }
  return false;
}

/**
 * Filter post-extraction SAG2 expanded terms without modifying tokenizer stopword sets,
 * preserving multi-word phrase boundaries while eliminating junk slots.
 */
export function filterSag2ExpandedTermsPostExtraction<T extends { term: string }>(
  terms: readonly T[],
  limit: number,
): T[] {
  const cap = Math.max(0, Math.trunc(limit));
  if (cap === 0 || terms.length === 0) return [];
  const out: T[] = [];
  for (const item of terms) {
    if (isNoiseSag2ExpandedTerm(item.term)) continue;
    out.push(item);
    if (out.length >= cap) break;
  }
  return out;
}

/**
 * Detect artifact-enumeration fanout queries (e.g., HERB product/customer/Slack/PR logs)
 * where aggressive LLM term pruning consistently hurts multi-artifact recall.
 */
export function isEnumerationFanoutCandidates(terms: readonly string[]): boolean {
  let artifactSignals = 0;
  for (const t of terms) {
    const low = t.trim().toLowerCase();
    if (
      HERB_SLACK_ID_RE.test(low) ||
      HERB_CUST_ID_RE.test(low) ||
      HERB_DOC_SLUG_RE.test(low) ||
      FULL_ISO_DAY_HOUR_RE.test(low)
    ) {
      artifactSignals += 1;
      if (artifactSignals >= 3) return true;
    }
  }
  return false;
}

function readOptionalEnv(
  key: string,
  customEnv?: Record<string, string | undefined>,
): string | undefined {
  const fromCustom = customEnv?.[key];
  if (fromCustom !== undefined) return fromCustom.trim() || undefined;
  return process.env[key]?.trim() || undefined;
}

function resolveFilterSecret(
  repoRoot: string,
  customEnv?: Record<string, string | undefined>,
): string | undefined {
  const direct = readOptionalEnv("AR_SAG2_FILTER_API_KEY", customEnv);
  if (direct) return normalizeSecretToken(direct);

  const keyFile = readOptionalEnv("AR_SAG2_FILTER_KEY_FILE", customEnv);
  if (keyFile) {
    const resolved = path.isAbsolute(keyFile) ? keyFile : path.resolve(repoRoot, keyFile);
    if (fs.existsSync(resolved)) {
      const tok = normalizeSecretToken(fs.readFileSync(resolved, "utf-8"));
      if (tok) return tok;
    }
  }
  return resolveOpenAiCompatApiKey(repoRoot);
}

/**
 * Resolve optional fast-LLM SAG2 entity filter config.
 * Disabled (`null`) unless `AR_SAG2_FILTER_MODEL` is explicitly configured.
 */
export function resolveSag2FilterConfig(
  repoRoot?: string,
  customEnv?: Record<string, string | undefined>,
): Sag2LlmFilterConfig | null {
  const modelId = readOptionalEnv("AR_SAG2_FILTER_MODEL", customEnv);
  if (!modelId) return null;

  const root = repoRoot ?? resolveRepoRoot();
  const apiKey = resolveFilterSecret(root, customEnv);
  if (!apiKey) return null;

  const baseUrl = (
    readOptionalEnv("AR_SAG2_FILTER_BASE_URL", customEnv) ??
    readOptionalEnv("AR_OPENAI_BASE_URL", customEnv) ??
    OPENAI_COMPAT_DEFAULT_BASE_URL
  ).replace(/\/+$/, "");

  const rawTimeout = Number.parseInt(readOptionalEnv("AR_SAG2_FILTER_TIMEOUT_MS", customEnv) ?? "", 10);
  const timeoutMs = Number.isFinite(rawTimeout) && rawTimeout > 0 ? rawTimeout : DEFAULT_FILTER_TIMEOUT_MS;

  const rawMax = Number.parseInt(readOptionalEnv("AR_SAG2_FILTER_MAX_TERMS", customEnv) ?? "", 10);
  const maxTerms = Number.isFinite(rawMax) && rawMax >= 3 ? Math.min(20, rawMax) : DEFAULT_FILTER_MAX_TERMS;

  const rawThinking = (readOptionalEnv("AR_SAG2_FILTER_THINKING", customEnv) ?? "none").toLowerCase();
  const thinking: Sag2FilterThinking =
    rawThinking === "low" || rawThinking === "medium" || rawThinking === "high" || rawThinking === "max"
      ? rawThinking
      : "none";

  return { modelId, baseUrl, apiKey, timeoutMs, thinking, maxTerms };
}

function lruSetSelection(key: string, value: readonly string[]): void {
  if (llmFilterCache.has(key)) llmFilterCache.delete(key);
  llmFilterCache.set(key, value);
  if (llmFilterCache.size > LLM_FILTER_CACHE_MAX) {
    const oldest = llmFilterCache.keys().next().value;
    if (oldest !== undefined) llmFilterCache.delete(oldest);
  }
}

export function clearSag2FilterCacheForTests(): void {
  llmFilterCache.clear();
}

/**
 * Optionally select high-signal entity/bridge terms from up to 30 clean SAG2 candidates
 * using a configured fast LLM endpoint. Fails open (`null`) on any error, timeout,
 * enumeration fanout query, or low-coverage parse.
 */
export async function filterSag2ExpandedTermsWithLlm<T extends { term: string }>(params: {
  question: string;
  candidates: readonly T[];
  config: Sag2LlmFilterConfig;
}): Promise<T[] | null> {
  const { question, candidates, config } = params;
  if (candidates.length <= 4) return null;

  const candStrings = candidates.map((c) => c.term);
  if (isEnumerationFanoutCandidates(candStrings)) {
    return null;
  }

  const cacheKey = `${config.modelId}\n${question.trim()}\n${candStrings.join("\u0001")}`;
  const cached = llmFilterCache.get(cacheKey);
  const mapSelection = (pickedLower: readonly string[]): T[] | null => {
    const allowed = new Set(pickedLower);
    const out = candidates.filter((c) => allowed.has(c.term.trim().toLowerCase())).slice(0, config.maxTerms);
    return out.length >= 3 ? out : null;
  };
  if (cached !== undefined) {
    lruSetSelection(cacheKey, cached);
    return mapSelection(cached);
  }

  const doFetch = config.fetchFn ?? fetch;
  const userPrompt =
    `Question: ${question}\n\nCandidates (${candStrings.length}):\n` +
    candStrings.map((c, idx) => `${idx + 1}. ${c}`).join("\n");

  const body: Record<string, unknown> = {
    model: config.modelId,
    messages: [
      { role: "system", content: SAG2_FILTER_SYSTEM_PROMPT },
      { role: "user", content: userPrompt },
    ],
    max_completion_tokens: 512,
    stream: true,
    stream_options: { include_usage: true },
  };
  if (config.thinking !== "none") {
    body.reasoning_effort = mapGlmThinkingToPiLevel(config.thinking);
  }

  try {
    const resp = await doFetch(`${config.baseUrl}/chat/completions`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        authorization: `Bearer ${config.apiKey}`,
      },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(config.timeoutMs),
    });
    if (!resp.ok) return null;

    const raw = await resp.text();
    const collected = parseOpenAiChatResponseTextAndUsage(raw, resp.headers.get("content-type") ?? "");
    const parsed = extractOutermostJsonObject(collected.text);
    const rawKeep = Array.isArray(parsed?.keep) ? parsed.keep : null;
    if (!rawKeep) return null;

    const validSet = new Set(candStrings.map((c) => c.trim().toLowerCase()));
    const pickedLower: string[] = [];
    for (const entry of rawKeep) {
      const k = String(entry ?? "").trim().toLowerCase();
      if (k && validSet.has(k) && !pickedLower.includes(k)) {
        pickedLower.push(k);
        if (pickedLower.length >= config.maxTerms) break;
      }
    }
    if (pickedLower.length < 3) return null;

    lruSetSelection(cacheKey, pickedLower);
    return mapSelection(pickedLower);
  } catch {
    return null;
  }
}
