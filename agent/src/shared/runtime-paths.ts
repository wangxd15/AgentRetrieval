/**
 * Low-level Repo Path & Secret Hygiene Helpers (`shared/runtime-paths.ts`)
 *
 * Layer-0 shared utilities with ZERO dependencies on higher domain layers
 * (`storage`, `retrieval`, `harness`, `llm`, `evolution`, `.pi`, `eval`).
 */

import fs from "node:fs";
import path from "node:path";

export const OPENAI_COMPAT_DEFAULT_KEY_FILE = "";

export function normalizeSecretToken(raw: string): string {
  return raw.replace(/^\uFEFF/, "").trim();
}

export interface LoadSecretSpec {
  label: string;
  envValueVar: string;
  fallbackEnvValueVar?: string;
  envFileVar: string;
  defaultRelPath: string;
  repoRoot?: string;
}

export interface SecretLoadMetadata {
  label: string;
  configured: boolean;
  source: "env_value" | "env_file" | "default_file" | "missing";
  resolvedPath?: string;
}

export interface LoadedSecret {
  value?: string;
  meta: SecretLoadMetadata;
}

export function resolveRepoRoot(startDir: string = import.meta.dirname): string {
  let current = path.resolve(startDir);
  for (let depth = 0; depth < 8; depth += 1) {
    if (
      fs.existsSync(path.join(current, "pyproject.toml")) &&
      fs.existsSync(path.join(current, "agent"))
    ) {
      return current;
    }
    const parent = path.dirname(current);
    if (parent === current) break;
    current = parent;
  }
  return path.resolve(import.meta.dirname, "../../..");
}

function resolvePathFromRoot(rawPath: string, repoRoot: string): string {
  return path.isAbsolute(rawPath) ? rawPath : path.resolve(repoRoot, rawPath);
}

/**
 * Load an API key without exposing any key bytes in errors or metadata.
 */
export function loadRuntimeSecret(spec: LoadSecretSpec): LoadedSecret {
  const repoRoot = spec.repoRoot ?? resolveRepoRoot();
  const rawDirect =
    process.env[spec.envValueVar] ??
    (spec.fallbackEnvValueVar ? process.env[spec.fallbackEnvValueVar] : undefined);
  const directVal = rawDirect ? normalizeSecretToken(rawDirect) : "";
  if (directVal) {
    return {
      value: directVal,
      meta: {
        label: spec.label,
        configured: true,
        source: "env_value",
      },
    };
  }

  const envFileRaw = process.env[spec.envFileVar]?.trim();
  const sourceKind = envFileRaw ? "env_file" : "default_file";
  const candidateRelPath = envFileRaw || spec.defaultRelPath;
  if (!candidateRelPath) {
    return {
      meta: {
        label: spec.label,
        configured: false,
        source: "missing",
      },
    };
  }
  const resolvedPath = resolvePathFromRoot(candidateRelPath, repoRoot);

  if (!fs.existsSync(resolvedPath)) {
    return {
      meta: {
        label: spec.label,
        configured: false,
        source: "missing",
        resolvedPath,
      },
    };
  }

  const fileValue = normalizeSecretToken(fs.readFileSync(resolvedPath, "utf8"));
  if (!fileValue) {
    throw new Error(`Secret file for ${spec.label} is empty at ${resolvedPath}`);
  }

  return {
    value: fileValue,
    meta: {
      label: spec.label,
      configured: true,
      source: sourceKind,
      resolvedPath,
    },
  };
}

export function resolveAnthropicCompatSecret(repoRoot: string = resolveRepoRoot()): LoadedSecret {
  const dedicated = loadRuntimeSecret({
    label: "Anthropic-Compatible LLM",
    envValueVar: "AR_ANTHROPIC_API_KEY",
    fallbackEnvValueVar: "ANTHROPIC_API_KEY",
    envFileVar: "AR_ANTHROPIC_KEY_FILE",
    defaultRelPath: OPENAI_COMPAT_DEFAULT_KEY_FILE,
    repoRoot,
  });
  if (dedicated.value) {
    return dedicated;
  }
  return loadRuntimeSecret({
    label: "OpenAI-Compatible LLM",
    envValueVar: "AR_OPENAI_API_KEY",
    fallbackEnvValueVar: "OPENAI_API_KEY",
    envFileVar: "AR_OPENAI_KEY_FILE",
    defaultRelPath: OPENAI_COMPAT_DEFAULT_KEY_FILE,
    repoRoot,
  });
}

export function resolveAnthropicCompatApiKey(repoRoot: string = resolveRepoRoot()): string | undefined {
  try {
    return resolveAnthropicCompatSecret(repoRoot).value;
  } catch {
    return undefined;
  }
}

export function resolveOpenAiCompatApiKey(repoRoot: string = resolveRepoRoot()): string | undefined {
  try {
    return loadRuntimeSecret({
      label: "OpenAI-Compatible LLM",
      envValueVar: "AR_OPENAI_API_KEY",
      fallbackEnvValueVar: "OPENAI_API_KEY",
      envFileVar: "AR_OPENAI_KEY_FILE",
      defaultRelPath: OPENAI_COMPAT_DEFAULT_KEY_FILE,
      repoRoot,
    }).value;
  } catch {
    return undefined;
  }
}
