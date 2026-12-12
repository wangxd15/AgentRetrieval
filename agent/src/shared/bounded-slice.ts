/**
 * Bounded Slice & Prompt Integrity Governance (`shared/bounded-slice.ts`)
 *
 * Replaces silent `.slice(0, N)` truncations across prompt-assembly and
 * evidence-excerpt paths with explicit truncation markers, head+tail
 * preservation, and telemetry emission.
 */

export interface TruncationEvent {
  label: string;
  original_chars: number;
  kept_chars: number;
  dropped_chars: number;
}

export type BoundedSliceMode = "tail_marker" | "head_tail" | "silent";

export interface BoundedSliceOptions {
  maxChars: number;
  label?: string;
  mode?: BoundedSliceMode;
  headRatio?: number;
  onTruncate?: (event: TruncationEvent) => void;
}

export interface BoundedSliceResult {
  text: string;
  truncated: boolean;
  originalChars: number;
  keptChars: number;
  droppedChars: number;
  label?: string;
}

/**
 * Truncate `text` to at most `maxChars` characters while recording explicit
 * truncation telemetry and (by default) injecting a visible truncation marker.
 */
export function boundedSlice(text: string, opts: BoundedSliceOptions): BoundedSliceResult {
  const limit = Number.isFinite(opts.maxChars) ? Math.max(0, Math.floor(opts.maxChars)) : 0;
  if (text.length <= limit) {
    return {
      text,
      truncated: false,
      originalChars: text.length,
      keptChars: text.length,
      droppedChars: 0,
      ...(opts.label !== undefined ? { label: opts.label } : {}),
    };
  }

  const label = opts.label?.trim() || "unlabeled";
  const mode = opts.mode ?? "tail_marker";
  let out = "";
  let keptChars = 0;

  if (limit === 0) {
    out = "";
    keptChars = 0;
  } else if (mode === "silent" || limit < 48) {
    if (mode !== "silent" && limit >= 4) {
      const keep = limit - 3;
      out = `${text.slice(0, keep)}...`;
      keptChars = keep;
    } else {
      out = text.slice(0, limit);
      keptChars = out.length;
    }
  } else if (mode === "head_tail" && limit >= 96) {
    const markerEstimate = `\n...[TRUNCATED ${label}: omitted ${text.length} of ${text.length} chars]...\n`;
    if (markerEstimate.length < limit - 16) {
      const avail = limit - markerEstimate.length;
      const headRatio = Math.min(0.85, Math.max(0.15, opts.headRatio ?? 0.7));
      const headChars = Math.max(1, Math.floor(avail * headRatio));
      const tailChars = Math.max(1, avail - headChars);
      const omitted = Math.max(0, text.length - (headChars + tailChars));
      const marker = `\n...[TRUNCATED ${label}: omitted ${omitted} of ${text.length} chars]...\n`;
      out = `${text.slice(0, headChars)}${marker}${text.slice(text.length - tailChars)}`;
      if (out.length > limit) {
        out = out.slice(0, limit);
      }
      keptChars = headChars + tailChars;
    } else {
      const keep = limit - 3;
      out = `${text.slice(0, keep)}...`;
      keptChars = keep;
    }
  } else {
    const markerEstimate = `\n...[TRUNCATED ${label}: kept ${limit}/${text.length} chars]`;
    if (markerEstimate.length < limit) {
      const keep = limit - markerEstimate.length;
      const marker = `\n...[TRUNCATED ${label}: kept ${keep}/${text.length} chars]`;
      out = `${text.slice(0, keep)}${marker}`;
      if (out.length > limit) {
        out = out.slice(0, limit);
      }
      keptChars = keep;
    } else {
      const keep = Math.max(0, limit - 3);
      out = limit >= 3 ? `${text.slice(0, keep)}...` : text.slice(0, limit);
      keptChars = keep;
    }
  }

  const droppedChars = Math.max(0, text.length - keptChars);
  opts.onTruncate?.({
    label,
    original_chars: text.length,
    kept_chars: keptChars,
    dropped_chars: droppedChars,
  });

  return {
    text: out,
    truncated: true,
    originalChars: text.length,
    keptChars,
    droppedChars,
    ...(opts.label !== undefined ? { label: opts.label } : {}),
  };
}

/**
 * Guard system, evaluator, or finalizer prompts from silent empty/truncated loading.
 */
export function assertUnboundedPrompt(text: string, label: string, minExpectedChars = 1): string {
  const trimmedLen = text.trim().length;
  if (trimmedLen < minExpectedChars) {
    throw new Error(
      `[PromptIntegrityError] ${label} is unexpectedly short or empty (${trimmedLen} < ${minExpectedChars} chars).`,
    );
  }
  return text;
}
