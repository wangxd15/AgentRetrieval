/**
 * Pluggable Exact Search Backends (`retrieval/exact-backend.ts`)
 *
 * Implements the domain-neutral `ExactSearchBackend` contract with dual compatibility:
 * - `TgrepExactSearchBackend` (`microsoft/tgrep` trigram index when installed & requested)
 * - `RipgrepExactSearchBackend` (`rg` zero-index universal scanner & fallback)
 */

import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import type {
  ExactSearchBackend,
  ExactSearchMatch,
  ExactSearchRequest,
} from "../contracts/retrieval.ts";
import { resolveRgExecutable, RG_BASE_FLAGS } from "./rg-adapter.ts";

function findExecutableOnPath(exeName: string): string | null {
  const pathEnv = process.env.PATH ?? "";
  for (const dir of pathEnv.split(path.delimiter)) {
    if (!dir) continue;
    const candidate = path.join(dir, exeName);
    try {
      fs.accessSync(candidate, fs.constants.X_OK);
      return candidate;
    } catch {
      // continue searching PATH
    }
  }
  return null;
}

function resolveSearchRoots(request: ExactSearchRequest, defaultRoot: string): string[] {
  const dirs = request.scope?.dirs?.filter((d) => d.trim().length > 0) ?? [];
  if (dirs.length > 0) {
    return dirs.map((d) => (path.isAbsolute(d) ? d : path.resolve(defaultRoot, d)));
  }
  return [path.resolve(defaultRoot)];
}

function normalizeExtensions(request: ExactSearchRequest): string[] {
  return (request.scope?.extensions ?? [])
    .map((ext) => ext.trim().replace(/^\./, ""))
    .filter(Boolean);
}

function runProcessCapture(
  cmd: string,
  args: readonly string[],
  timeoutMs: number,
  signal?: AbortSignal,
): Promise<{ stdout: string; code: number | null }> {
  return new Promise((resolve) => {
    if (signal?.aborted) {
      resolve({ stdout: "", code: 1 });
      return;
    }
    const child = spawn(cmd, [...args], {
      stdio: ["ignore", "pipe", "pipe"],
      signal,
    });
    const chunks: Buffer[] = [];
    let settled = false;
    const finish = (code: number | null) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve({ stdout: Buffer.concat(chunks).toString("utf-8"), code });
    };
    const timer = setTimeout(() => {
      child.kill("SIGKILL");
      finish(124);
    }, timeoutMs);
    child.stdout.on("data", (buf: Buffer) => chunks.push(buf));
    child.on("error", () => finish(1));
    child.on("close", (code) => finish(code));
  });
}

export class RipgrepExactSearchBackend implements ExactSearchBackend {
  readonly name = "rg" as const;
  private readonly defaultRoot: string;
  private readonly timeoutMs: number;

  constructor(options: { defaultRoot?: string; timeoutMs?: number } = {}) {
    this.defaultRoot = options.defaultRoot ?? process.cwd();
    this.timeoutMs = options.timeoutMs ?? 12_000;
  }

  isAvailable(): boolean {
    const exe = resolveRgExecutable();
    if (path.isAbsolute(exe)) {
      try {
        fs.accessSync(exe, fs.constants.X_OK);
        return true;
      } catch {
        return false;
      }
    }
    return findExecutableOnPath(exe) !== null;
  }

  async search(request: ExactSearchRequest, signal?: AbortSignal): Promise<ExactSearchMatch[]> {
    const pattern = request.pattern.trim();
    if (!pattern) return [];

    const maxResults = Math.max(1, Math.min(request.maxResults ?? 100, 2_000));
    const args: string[] = [
      ...RG_BASE_FLAGS,
      "--json",
      "--max-count",
      String(maxResults),
      ...(request.isRegex ? [] : ["-F"]),
      ...(request.caseSensitive ? [] : ["-i"]),
    ];

    for (const ext of normalizeExtensions(request)) {
      args.push("--glob", `*.${ext}`);
    }
    args.push("--", pattern, ...resolveSearchRoots(request, this.defaultRoot));

    const { stdout } = await runProcessCapture(
      resolveRgExecutable(),
      args,
      this.timeoutMs,
      signal,
    );
    if (!stdout) return [];

    const matches: ExactSearchMatch[] = [];
    for (const line of stdout.split(/\r?\n/)) {
      if (!line) continue;
      let ev: Record<string, unknown>;
      try {
        ev = JSON.parse(line) as Record<string, unknown>;
      } catch {
        continue;
      }
      if (ev.type !== "match") continue;
      const data = ev.data as Record<string, unknown> | undefined;
      if (!data) continue;
      const filePath = String((data.path as { text?: string } | undefined)?.text ?? "");
      const lineNum = Number(data.line_number ?? 1);
      const absOffset = Number(data.absolute_offset ?? 0);
      const lineText = String((data.lines as { text?: string } | undefined)?.text ?? "").replace(/\r?\n$/, "");
      const submatches = Array.isArray(data.submatches)
        ? (data.submatches as Array<{ start?: number; end?: number }>)
        : [];
      const firstSub = submatches[0];
      const byteStart = absOffset + Number(firstSub?.start ?? 0);
      const byteEnd = absOffset + Number(firstSub?.end ?? Buffer.byteLength(lineText, "utf-8"));
      matches.push({
        path: filePath,
        line: lineNum,
        byteStart,
        byteEnd,
        preview: lineText,
      });
      if (matches.length >= maxResults) break;
    }
    return matches;
  }
}

export class TgrepExactSearchBackend implements ExactSearchBackend {
  readonly name = "tgrep" as const;
  private readonly defaultRoot: string;
  private readonly timeoutMs: number;
  private readonly executablePath: string | null;

  constructor(options: { defaultRoot?: string; timeoutMs?: number; executablePath?: string } = {}) {
    this.defaultRoot = options.defaultRoot ?? process.cwd();
    this.timeoutMs = options.timeoutMs ?? 12_000;
    this.executablePath = options.executablePath ?? findExecutableOnPath("tgrep");
  }

  isAvailable(): boolean {
    if (!this.executablePath) return false;
    try {
      fs.accessSync(this.executablePath, fs.constants.X_OK);
      return true;
    } catch {
      return false;
    }
  }

  async search(request: ExactSearchRequest, signal?: AbortSignal): Promise<ExactSearchMatch[]> {
    const exe = this.executablePath;
    const pattern = request.pattern.trim();
    if (!exe || !pattern) return [];

    const maxResults = Math.max(1, Math.min(request.maxResults ?? 100, 2_000));
    const roots = resolveSearchRoots(request, this.defaultRoot);
    const args: string[] = [
      ...(request.isRegex ? [] : ["-F"]),
      ...(request.caseSensitive ? [] : ["-i"]),
      "--",
      pattern,
      ...roots,
    ];

    const { stdout } = await runProcessCapture(exe, args, this.timeoutMs, signal);
    if (!stdout) return [];

    const exts = normalizeExtensions(request);
    const matches: ExactSearchMatch[] = [];
    for (const rawLine of stdout.split(/\r?\n/)) {
      if (!rawLine) continue;
      // Support standard `path:line:col:text` or `path:line:text` outputs
      const m = /^(.+?):(\d+):(?:(\d+):)?(.*)$/.exec(rawLine);
      if (!m) continue;
      const filePath = m[1]!;
      if (exts.length > 0 && !exts.some((ext) => filePath.endsWith(`.${ext}`))) {
        continue;
      }
      const lineNum = Number.parseInt(m[2]!, 10);
      const col = m[3] ? Math.max(0, Number.parseInt(m[3], 10) - 1) : 0;
      const text = m[4] ?? "";
      matches.push({
        path: filePath,
        line: lineNum,
        byteStart: col,
        byteEnd: col + Buffer.byteLength(pattern, "utf-8"),
        preview: text,
      });
      if (matches.length >= maxResults) break;
    }
    return matches;
  }
}

export function resolveExactSearchBackend(
  preference: "auto" | "tgrep" | "rg" = "auto",
  options: { defaultRoot?: string; timeoutMs?: number } = {},
): ExactSearchBackend {
  if (preference === "rg") {
    return new RipgrepExactSearchBackend(options);
  }
  if (preference === "tgrep") {
    const tgrep = new TgrepExactSearchBackend(options);
    if (tgrep.isAvailable()) return tgrep;
    return new RipgrepExactSearchBackend(options);
  }
  const tgrep = new TgrepExactSearchBackend(options);
  if (tgrep.isAvailable()) {
    return tgrep;
  }
  return new RipgrepExactSearchBackend(options);
}
