/**
 * Pure TypeScript Query Sparse Encoder for `opensearch-neural-sparse-encoding-multilingual-v1`.
 *
 * Implements:
 * 1. Minimal `safetensors` binary reader loading `query_0_SparseStaticEmbedding/model.safetensors` (`Float32Array`)
 *    and masking `special_token_ids` to 0.
 * 2. Exact HF `BertTokenizer` (`BertNormalizer` + `BertPreTokenizer` + `WordPiece`) matching
 *    `TransformerSparseEncoder.encode_query_dict` 100% bit-for-bit with zero Python/Torch runtime.
 */

import fs from "node:fs";
import path from "node:path";

export interface SparseQueryVector {
  termIds: Int32Array;
  weights: Float32Array;
}

interface TokenizerAddedToken {
  id: number;
  content: string;
  special?: boolean;
}

interface TokenizerJson {
  added_tokens?: TokenizerAddedToken[];
  normalizer?: {
    type?: string;
    clean_text?: boolean;
    handle_chinese_chars?: boolean;
    strip_accents?: boolean | null;
    lowercase?: boolean;
  };
  truncation?: {
    max_length?: number;
  };
  model?: {
    type?: string;
    unk_token?: string;
    continuing_subword_prefix?: string;
    max_input_chars_per_word?: number;
    vocab?: Record<string, number>;
  };
}

const PUNCT_RE = /\p{P}/u;
const NONSPACING_MARK_RE = /\p{Mn}/gu;
const SPACE_SEP_RE = /\p{Zs}/u;
const CONTROL_CHAR_RE = /[\p{Cc}\p{Cf}\p{Co}]/u;

function isControlChar(cp: number, ch: string): boolean {
  if (cp === 0x09 || cp === 0x0a || cp === 0x0d) {
    return false;
  }
  return CONTROL_CHAR_RE.test(ch);
}

function isWhitespaceChar(cp: number, ch: string): boolean {
  if (cp === 0x20 || cp === 0x09 || cp === 0x0a || cp === 0x0d) {
    return true;
  }
  if (cp === 0x2028 || cp === 0x2029) {
    return true;
  }
  return SPACE_SEP_RE.test(ch);
}

function isChineseChar(cp: number): boolean {
  return (
    (cp >= 0x4e00 && cp <= 0x9fff) ||
    (cp >= 0x3400 && cp <= 0x4dbf) ||
    (cp >= 0x20000 && cp <= 0x2a6df) ||
    (cp >= 0x2a700 && cp <= 0x2b73f) ||
    (cp >= 0x2b740 && cp <= 0x2b81f) ||
    (cp >= 0x2b820 && cp <= 0x2ceaf) ||
    (cp >= 0xf900 && cp <= 0xfaff) ||
    (cp >= 0x2f800 && cp <= 0x2fa1f)
  );
}

function isBertPunctuation(cp: number, ch: string): boolean {
  if (
    (cp >= 33 && cp <= 47) ||
    (cp >= 58 && cp <= 64) ||
    (cp >= 91 && cp <= 96) ||
    (cp >= 123 && cp <= 126)
  ) {
    return true;
  }
  return PUNCT_RE.test(ch);
}

/**
 * Parse a single-tensor `F32` vector from a `.safetensors` file without external deps.
 */
export function readSafetensorsF32Tensor(filePath: string, tensorName = "weight"): Float32Array {
  const buf = fs.readFileSync(filePath);
  if (buf.byteLength < 8) {
    throw new Error(`Invalid safetensors file (too small): ${filePath}`);
  }
  const headerLen = Number(buf.readBigUInt64LE(0));
  if (headerLen <= 0 || 8 + headerLen > buf.byteLength) {
    throw new Error(`Invalid safetensors header length ${headerLen} in ${filePath}`);
  }
  const headerJson = JSON.parse(buf.subarray(8, 8 + headerLen).toString("utf-8")) as Record<
    string,
    { dtype?: string; shape?: number[]; data_offsets?: [number, number] }
  >;
  const meta = headerJson[tensorName];
  if (!meta || meta.dtype !== "F32" || !Array.isArray(meta.data_offsets)) {
    throw new Error(`Missing or unsupported F32 tensor '${tensorName}' in ${filePath}`);
  }
  const [startOff, endOff] = meta.data_offsets;
  const dataStart = 8 + headerLen + startOff;
  const byteLen = endOff - startOff;
  if (dataStart < 8 + headerLen || dataStart + byteLen > buf.byteLength || byteLen % 4 !== 0) {
    throw new Error(`Invalid safetensors data offsets [${startOff}, ${endOff}] in ${filePath}`);
  }
  const out = new Float32Array(byteLen / 4);
  const view = Buffer.from(out.buffer);
  buf.copy(view, 0, dataStart, dataStart + byteLen);
  return out;
}

export class SparseQueryEncoder {
  readonly modelDir: string;
  readonly modelRef: string;
  readonly vocabSize: number;
  readonly maxLength: number;
  readonly vocabulary: readonly string[];
  readonly specialTokenIds: ReadonlySet<number>;

  private readonly vocabMap: Map<string, number>;
  private readonly queryWeights: Float32Array;
  private readonly addedTokens: readonly { content: string; id: number }[];
  private readonly cleanText: boolean;
  private readonly handleChineseChars: boolean;
  private readonly lowercase: boolean;
  private readonly stripAccents: boolean;
  private readonly unkTokenId: number;
  private readonly clsTokenId: number;
  private readonly sepTokenId: number;
  private readonly continuingPrefix: string;
  private readonly maxInputCharsPerWord: number;

  constructor(modelDir: string) {
    this.modelDir = path.resolve(modelDir);
    this.modelRef = `transformers-sparse-v1:${this.modelDir}`;

    const config = JSON.parse(
      fs.readFileSync(path.join(this.modelDir, "config.json"), "utf-8"),
    ) as { vocab_size?: number; max_position_embeddings?: number };
    const tokenizerConfig = JSON.parse(
      fs.readFileSync(path.join(this.modelDir, "tokenizer_config.json"), "utf-8"),
    ) as {
      model_max_length?: number;
      cls_token?: string;
      sep_token?: string;
      unk_token?: string;
      added_tokens_decoder?: Record<string, { content?: string; special?: boolean }>;
    };
    const tokJson = JSON.parse(
      fs.readFileSync(path.join(this.modelDir, "tokenizer.json"), "utf-8"),
    ) as TokenizerJson;

    const vocabObj = tokJson.model?.vocab;
    if (!vocabObj || typeof vocabObj !== "object") {
      throw new Error(`Missing model.vocab in ${path.join(this.modelDir, "tokenizer.json")}`);
    }

    this.vocabMap = new Map<string, number>();
    let maxId = -1;
    for (const [tok, id] of Object.entries(vocabObj)) {
      this.vocabMap.set(tok, id);
      if (id > maxId) maxId = id;
    }
    this.vocabSize = maxId + 1;
    if (config.vocab_size && config.vocab_size !== this.vocabSize) {
      throw new Error(
        `Model vocab_size (${config.vocab_size}) differs from tokenizer vocab (${this.vocabSize})`,
      );
    }

    const rev = new Array<string>(this.vocabSize).fill("");
    for (const [tok, id] of this.vocabMap.entries()) {
      rev[id] = tok;
    }
    this.vocabulary = rev;

    const specialSet = new Set<number>();
    const addedList: { content: string; id: number }[] = [];
    for (const entry of tokJson.added_tokens ?? []) {
      addedList.push({ content: entry.content, id: entry.id });
      if (entry.special) {
        specialSet.add(entry.id);
      }
      if (!this.vocabMap.has(entry.content)) {
        this.vocabMap.set(entry.content, entry.id);
      }
    }
    if (tokenizerConfig.added_tokens_decoder) {
      for (const [idStr, info] of Object.entries(tokenizerConfig.added_tokens_decoder)) {
        if (info.special) {
          specialSet.add(Number(idStr));
        }
      }
    }
    // Longest added token first for deterministic greedy matching
    addedList.sort((a, b) => b.content.length - a.content.length);
    this.addedTokens = addedList;
    this.specialTokenIds = specialSet;

    const norm = tokJson.normalizer ?? {};
    this.cleanText = norm.clean_text ?? true;
    this.handleChineseChars = norm.handle_chinese_chars ?? true;
    this.lowercase = norm.lowercase ?? true;
    this.stripAccents =
      norm.strip_accents === null || norm.strip_accents === undefined
        ? this.lowercase
        : Boolean(norm.strip_accents);

    const unkStr = tokJson.model?.unk_token ?? tokenizerConfig.unk_token ?? "[UNK]";
    const clsStr = tokenizerConfig.cls_token ?? "[CLS]";
    const sepStr = tokenizerConfig.sep_token ?? "[SEP]";
    this.unkTokenId = this.vocabMap.get(unkStr) ?? 100;
    this.clsTokenId = this.vocabMap.get(clsStr) ?? 101;
    this.sepTokenId = this.vocabMap.get(sepStr) ?? 102;
    this.continuingPrefix = tokJson.model?.continuing_subword_prefix ?? "##";
    this.maxInputCharsPerWord = tokJson.model?.max_input_chars_per_word ?? 100;

    const maxPos = Number(config.max_position_embeddings ?? 512);
    const tokMaxLen = Number(tokenizerConfig.model_max_length ?? tokJson.truncation?.max_length ?? 512);
    this.maxLength = Math.min(512, maxPos, tokMaxLen);

    const safetensorsPath = path.join(
      this.modelDir,
      "query_0_SparseStaticEmbedding",
      "model.safetensors",
    );
    const weights = readSafetensorsF32Tensor(safetensorsPath, "weight");
    if (weights.length !== this.vocabSize) {
      throw new Error(
        `Sparse query weights length (${weights.length}) != vocabSize (${this.vocabSize})`,
      );
    }
    for (const sid of specialSet) {
      if (sid >= 0 && sid < weights.length) {
        weights[sid] = 0;
      }
    }
    this.queryWeights = weights;
  }

  private normalizeSegment(text: string): string {
    let out = "";
    for (const ch of text) {
      const cp = ch.codePointAt(0)!;
      if (this.cleanText) {
        if (cp === 0 || cp === 0xfffd || isControlChar(cp, ch)) {
          continue;
        }
        if (isWhitespaceChar(cp, ch)) {
          out += " ";
          continue;
        }
      }
      if (this.handleChineseChars && isChineseChar(cp)) {
        out += ` ${ch} `;
      } else {
        out += ch;
      }
    }
    if (this.lowercase) {
      out = out.toLowerCase();
    }
    if (this.stripAccents) {
      out = out.normalize("NFD").replace(NONSPACING_MARK_RE, "");
    }
    return out;
  }

  private preTokenizeNormalized(normText: string): string[] {
    const tokens: string[] = [];
    let current = "";
    for (const ch of normText) {
      const cp = ch.codePointAt(0)!;
      if (isWhitespaceChar(cp, ch)) {
        if (current.length > 0) {
          tokens.push(current);
          current = "";
        }
      } else if (isBertPunctuation(cp, ch)) {
        if (current.length > 0) {
          tokens.push(current);
          current = "";
        }
        tokens.push(ch);
      } else {
        current += ch;
      }
    }
    if (current.length > 0) {
      tokens.push(current);
    }
    return tokens;
  }

  private wordpieceWord(word: string, outIds: number[], outTokens?: string[]): void {
    const chars = Array.from(word);
    if (chars.length > this.maxInputCharsPerWord) {
      outIds.push(this.unkTokenId);
      if (outTokens) outTokens.push(this.vocabulary[this.unkTokenId] ?? "[UNK]");
      return;
    }

    const subIds: number[] = [];
    const subTokens: string[] | null = outTokens ? [] : null;
    let start = 0;
    let isBad = false;

    while (start < chars.length) {
      let end = chars.length;
      let curSub: string | null = null;
      let curId = -1;
      while (start < end) {
        let piece = chars.slice(start, end).join("");
        if (start > 0) {
          piece = `${this.continuingPrefix}${piece}`;
        }
        const hit = this.vocabMap.get(piece);
        if (hit !== undefined) {
          curSub = piece;
          curId = hit;
          break;
        }
        end -= 1;
      }
      if (curSub === null) {
        isBad = true;
        break;
      }
      subIds.push(curId);
      if (subTokens) subTokens.push(curSub);
      start = end;
    }

    if (isBad) {
      outIds.push(this.unkTokenId);
      if (outTokens) outTokens.push(this.vocabulary[this.unkTokenId] ?? "[UNK]");
    } else {
      for (const id of subIds) outIds.push(id);
      if (outTokens && subTokens) {
        for (const t of subTokens) outTokens.push(t);
      }
    }
  }

  /**
   * Tokenize raw text matching `AutoTokenizer.tokenize(text)` (no `[CLS]`/`[SEP]`, no truncation).
   */
  tokenize(text: string): string[] {
    const ids: number[] = [];
    const toks: string[] = [];
    this.tokenizeSegments(text, ids, toks);
    return toks;
  }

  private tokenizeSegments(text: string, outIds: number[], outTokens?: string[]): void {
    if (!text) return;
    let pos = 0;
    const n = text.length;
    while (pos < n) {
      let nextPos = n;
      let matchedAdded: { content: string; id: number } | null = null;
      for (const added of this.addedTokens) {
        const idx = text.indexOf(added.content, pos);
        if (idx >= 0 && (idx < nextPos || (idx === nextPos && matchedAdded && added.content.length > matchedAdded.content.length))) {
          nextPos = idx;
          matchedAdded = added;
        }
      }
      if (nextPos > pos) {
        const seg = text.slice(pos, nextPos);
        const norm = this.normalizeSegment(seg);
        const words = this.preTokenizeNormalized(norm);
        for (const w of words) {
          this.wordpieceWord(w, outIds, outTokens);
        }
      }
      if (matchedAdded !== null) {
        outIds.push(matchedAdded.id);
        if (outTokens) outTokens.push(matchedAdded.content);
        pos = nextPos + matchedAdded.content.length;
      } else {
        break;
      }
    }
  }

  /**
   * Encode text into truncated `[CLS] ... [SEP]` token IDs matching `tokenizer(text, truncation=True, max_length=self.max_length)`.
   */
  encodeIds(text: string): number[] {
    const contentIds: number[] = [];
    this.tokenizeSegments(text, contentIds);
    const maxContent = Math.max(0, this.maxLength - 2);
    if (contentIds.length > maxContent) {
      contentIds.length = maxContent;
    }
    return [this.clsTokenId, ...contentIds, this.sepTokenId];
  }

  /**
   * Count WordPiece shatter matching `M3DaemonState._count_wp_shatter`.
   */
  countWpShatter(cleanedText: string): number {
    if (!cleanedText) return 0;
    let shatter = 0;
    const matches = cleanedText.match(/[A-Za-z0-9_-]{3,}/g);
    if (!matches) return 0;
    for (const word of matches) {
      const pieces = this.tokenize(word);
      if (pieces.length >= 3) {
        shatter += pieces.length - 2;
      }
    }
    return shatter;
  }

  /**
   * Encode query into sorted ascending `{ termIds: Int32Array, weights: Float32Array }`.
   */
  encodeQueryTyped(text: string): SparseQueryVector {
    const ids = this.encodeIds(text);
    const seen = new Set<number>();
    for (const id of ids) {
      if (!this.specialTokenIds.has(id) && id >= 0 && id < this.vocabSize) {
        if (this.queryWeights[id]! > 0) {
          seen.add(id);
        }
      }
    }
    if (seen.size === 0) {
      return { termIds: new Int32Array(0), weights: new Float32Array(0) };
    }
    const sortedIds = Array.from(seen).sort((a, b) => a - b);
    const termIds = new Int32Array(sortedIds.length);
    const weights = new Float32Array(sortedIds.length);
    for (let i = 0; i < sortedIds.length; i++) {
      const tid = sortedIds[i]!;
      termIds[i] = tid;
      weights[i] = this.queryWeights[tid]!;
    }
    return { termIds, weights };
  }

  /**
   * Exact parity equivalent of Python `TransformerSparseEncoder.encode_query_dict`.
   */
  encodeQueryDict(text: string): Record<number, number> {
    const { termIds, weights } = this.encodeQueryTyped(text);
    const out: Record<number, number> = {};
    for (let i = 0; i < termIds.length; i++) {
      out[termIds[i]!] = weights[i]!;
    }
    return out;
  }
}
