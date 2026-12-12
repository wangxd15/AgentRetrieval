/**
 * Persistent Collection Registry (`ingest/collection-registry.ts`).
 *
 * Manages named local document collections (folders/files), per-collection storage paths,
 * and incremental file-hash state (`ingest-state.json`) under `<dataDir>/collections.json`.
 */

import fs from "node:fs";
import path from "node:path";
import type { EmbeddingProfile } from "../contracts/retrieval.ts";
import { resolveRepoRoot } from "../shared/runtime-paths.ts";

export interface CollectionConfig {
  name: string;
  roots: string[];
  extensions?: string[];
  ignoreDirs?: string[];
  maxFileBytes?: number;
  createdAt: string;
  updatedAt: string;
  lastIngestAt?: string;
  lastDocCount?: number;
  lastChunkCount?: number;
  corpusVersion?: string;
  snapshotDir?: string;
  corpusJsonlPath?: string;
  wikiOutputDir?: string;
  denseProfile?: EmbeddingProfile;
  denseIndexDir?: string;
}

export interface IngestFileState {
  relPath: string;
  absPath: string;
  docId: string;
  sha256: string;
  mtimeMs: number;
  size: number;
  updatedAt: string;
}

export interface CollectionIngestStateFile {
  schemaVersion: "1.0.0";
  collection: string;
  updatedAt: string;
  files: Record<string, IngestFileState>;
}

interface RegistryFilePayload {
  schemaVersion: "1.0.0";
  collections: Record<string, CollectionConfig>;
}

function atomicWriteJson(filePath: string, payload: unknown): void {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  const tmpPath = `${filePath}.tmp.${process.pid}.${Date.now()}`;
  fs.writeFileSync(tmpPath, `${JSON.stringify(payload, null, 2)}\n`, "utf-8");
  fs.renameSync(tmpPath, filePath);
}

export function resolveDefaultCollectionsDataDir(repoRoot: string = resolveRepoRoot()): string {
  const envDir = process.env.AR_DATA_DIR?.trim();
  if (envDir) {
    return path.resolve(envDir);
  }
  return path.join(repoRoot, "var", "collections");
}

export function validateCollectionName(name: string): string {
  const clean = name.trim();
  if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/.test(clean)) {
    throw new Error(
      `Invalid collection name '${name}': use 1-64 chars matching [A-Za-z0-9][A-Za-z0-9._-]*.`,
    );
  }
  return clean;
}

export class CollectionRegistry {
  readonly dataDir: string;
  readonly registryPath: string;

  constructor(dataDir: string = resolveDefaultCollectionsDataDir()) {
    this.dataDir = path.resolve(dataDir);
    this.registryPath = path.join(this.dataDir, "collections.json");
  }

  private readRegistryFile(): RegistryFilePayload {
    if (!fs.existsSync(this.registryPath)) {
      return { schemaVersion: "1.0.0", collections: {} };
    }
    const raw = JSON.parse(fs.readFileSync(this.registryPath, "utf-8")) as Partial<RegistryFilePayload>;
    return {
      schemaVersion: "1.0.0",
      collections: raw.collections && typeof raw.collections === "object" ? raw.collections : {},
    };
  }

  private writeRegistryFile(payload: RegistryFilePayload): void {
    atomicWriteJson(this.registryPath, payload);
  }

  getCollectionDir(name: string): string {
    const clean = validateCollectionName(name);
    return path.join(this.dataDir, clean);
  }

  addCollection(params: {
    name: string;
    roots: ReadonlyArray<string>;
    extensions?: ReadonlyArray<string>;
    ignoreDirs?: ReadonlyArray<string>;
    maxFileBytes?: number;
  }): CollectionConfig {
    const cleanName = validateCollectionName(params.name);
    const roots = [...new Set(params.roots.map((r) => path.resolve(r)).filter(Boolean))];
    if (roots.length === 0) {
      throw new Error("addCollection requires at least one root path.");
    }
    const now = new Date().toISOString();
    const reg = this.readRegistryFile();
    const existing = reg.collections[cleanName];
    const next: CollectionConfig = {
      ...(existing ?? {}),
      name: cleanName,
      roots,
      ...(params.extensions ? { extensions: [...params.extensions] } : {}),
      ...(params.ignoreDirs ? { ignoreDirs: [...params.ignoreDirs] } : {}),
      ...(params.maxFileBytes !== undefined ? { maxFileBytes: params.maxFileBytes } : {}),
      createdAt: existing?.createdAt ?? now,
      updatedAt: now,
    };
    reg.collections[cleanName] = next;
    this.writeRegistryFile(reg);
    return next;
  }

  getCollection(name: string): CollectionConfig | undefined {
    const reg = this.readRegistryFile();
    return reg.collections[name.trim()];
  }

  listCollections(): CollectionConfig[] {
    const reg = this.readRegistryFile();
    return Object.values(reg.collections).sort((a, b) => a.name.localeCompare(b.name));
  }

  updateCollectionMetadata(
    name: string,
    patch: Partial<Omit<CollectionConfig, "name" | "createdAt">>,
  ): CollectionConfig {
    const cleanName = validateCollectionName(name);
    const reg = this.readRegistryFile();
    const existing = reg.collections[cleanName];
    if (!existing) {
      throw new Error(`Unknown collection '${cleanName}'. Register it first with addCollection.`);
    }
    const updated: CollectionConfig = {
      ...existing,
      ...patch,
      name: cleanName,
      createdAt: existing.createdAt,
      updatedAt: new Date().toISOString(),
    };
    reg.collections[cleanName] = updated;
    this.writeRegistryFile(reg);
    return updated;
  }

  removeCollection(name: string, options?: { deleteData?: boolean }): boolean {
    const cleanName = validateCollectionName(name);
    const reg = this.readRegistryFile();
    if (!reg.collections[cleanName]) {
      return false;
    }
    delete reg.collections[cleanName];
    this.writeRegistryFile(reg);
    if (options?.deleteData) {
      fs.rmSync(this.getCollectionDir(cleanName), { recursive: true, force: true });
    }
    return true;
  }

  loadIngestState(name: string): CollectionIngestStateFile {
    const statePath = path.join(this.getCollectionDir(name), "ingest-state.json");
    if (!fs.existsSync(statePath)) {
      return {
        schemaVersion: "1.0.0",
        collection: validateCollectionName(name),
        updatedAt: new Date(0).toISOString(),
        files: {},
      };
    }
    const parsed = JSON.parse(fs.readFileSync(statePath, "utf-8")) as Partial<CollectionIngestStateFile>;
    return {
      schemaVersion: "1.0.0",
      collection: validateCollectionName(name),
      updatedAt: parsed.updatedAt ?? new Date(0).toISOString(),
      files: parsed.files && typeof parsed.files === "object" ? parsed.files : {},
    };
  }

  saveIngestState(name: string, state: CollectionIngestStateFile): void {
    const statePath = path.join(this.getCollectionDir(name), "ingest-state.json");
    atomicWriteJson(statePath, state);
  }
}
