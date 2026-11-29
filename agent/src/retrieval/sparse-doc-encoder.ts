/**
 * V3.5 Native Document Sparse Encoder Adapter Interface (`sparse-doc-encoder.ts`).
 *
 * Defines a clean, runtime-agnostic TypeScript contract ready to bind native C ABI / N-API
 * backends (`libsparse_cuda_engine.so`, Apple MLX, or CPU ONNX/LibTorch) for zero-Python
 * document-side SPLADE MLM sparse encoding (`encode_neural_sparse` mode="document" and
 * future snapshot indexing).
 */

import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";

export type SparseDocumentVector = Record<number, number>;

export type NativeSparseBackendKind = "cuda" | "mlx" | "cpu" | "custom";

export interface SparseDocEncodeOptions {
  topKTerms?: number;
  maxLength?: number;
}

export interface SparseDocEncoderCapabilities {
  backend: NativeSparseBackendKind;
  device: string;
  modelRef: string;
  vocabSize: number;
  maxLength: number;
  supportsBatch: boolean;
}

export interface SparseDocumentEncoderBackend {
  readonly capabilities: SparseDocEncoderCapabilities;
  encodeDocument(text: string, options?: SparseDocEncodeOptions): Promise<SparseDocumentVector>;
  encodeDocumentsBatch(
    texts: readonly string[],
    options?: SparseDocEncodeOptions,
  ): Promise<SparseDocumentVector[]>;
  dispose(): Promise<void> | void;
}

export interface NativeDocEncoderLibraryConfig {
  modelDir: string;
  addonOrSharedLibPath?: string;
  preferredBackend?: NativeSparseBackendKind;
  deviceId?: number;
}

interface NativeCudaNapiAddon {
  createEngine(modelDir: string, options?: { libPath?: string; deviceId?: number }): unknown;
  encodeDocumentsBatch(
    engine: unknown,
    texts: readonly string[],
    topKTerms: number,
    maxLength: number,
  ): Array<{ termIds: Int32Array; weights: Float32Array }>;
  destroyEngine(engine: unknown): void;
  capabilities?(engine: unknown): Partial<SparseDocEncoderCapabilities>;
}

function resolveRepoRoot(startDir: string): string {
  let cur = path.resolve(startDir);
  for (let i = 0; i < 8; i++) {
    if (fs.existsSync(path.join(cur, "agent")) && fs.existsSync(path.join(cur, "pyproject.toml"))) {
      return cur;
    }
    const parent = path.dirname(cur);
    if (parent === cur) break;
    cur = parent;
  }
  return path.resolve(startDir, "../../..");
}

/**
 * Resolve candidate locations for the V3.5 native CUDA sparse document engine (`libsparse_cuda_engine.so`)
 * or its N-API shim (`sparse_cuda_napi.node`) on Linux/macOS.
 */
export function resolveNativeSparseDocLibraryPaths(config: {
  explicitPath?: string;
  repoRoot?: string;
}): { sharedLibPath: string | null; napiAddonPath: string | null } {
  const root = config.repoRoot ?? resolveRepoRoot(import.meta.dirname);
  const envLib = process.env.AR_SPARSE_CUDA_LIB?.trim();
  const ext = process.platform === "darwin" ? "dylib" : "so";

  const sharedCandidates = [
    config.explicitPath,
    envLib,
    path.join(root, "native", "sparse_cuda_engine", "build", `libsparse_cuda_engine.${ext}`),
    path.join(root, "native", "sparse_cuda_engine", `libsparse_cuda_engine.${ext}`),
  ].filter((p): p is string => Boolean(p));

  const napiCandidates = [
    process.env.AR_SPARSE_CUDA_NAPI?.trim(),
    path.join(root, "native", "sparse_cuda_engine", "build", "sparse_cuda_napi.node"),
    path.join(root, "native", "arspinv_napi", "build", "sparse_cuda_napi.node"),
  ].filter((p): p is string => Boolean(p));

  const sharedLibPath = sharedCandidates.find((p) => fs.existsSync(p)) ?? null;
  const napiAddonPath = napiCandidates.find((p) => fs.existsSync(p)) ?? null;
  return { sharedLibPath, napiAddonPath };
}

/**
 * Adapter binding an N-API wrapper around `libsparse_cuda_engine.so` (or CPU/MLX equivalent).
 */
export class NativeAddonSparseDocEncoder implements SparseDocumentEncoderBackend {
  readonly capabilities: SparseDocEncoderCapabilities;
  private readonly addon: NativeCudaNapiAddon;
  private handle: unknown | null;

  constructor(
    addon: NativeCudaNapiAddon,
    modelDir: string,
    options: { libPath?: string; deviceId?: number; vocabSize?: number; maxLength?: number } = {},
  ) {
    this.addon = addon;
    this.handle = addon.createEngine(path.resolve(modelDir), {
      libPath: options.libPath,
      deviceId: options.deviceId,
    });
    const probed = addon.capabilities?.(this.handle) ?? {};
    this.capabilities = {
      backend: probed.backend ?? "cuda",
      device: probed.device ?? (process.platform === "darwin" ? "mps/mlx" : "cuda:0"),
      modelRef: probed.modelRef ?? `native-sparse-doc-v1:${path.resolve(modelDir)}`,
      vocabSize: probed.vocabSize ?? options.vocabSize ?? 105_879,
      maxLength: probed.maxLength ?? options.maxLength ?? 512,
      supportsBatch: true,
    };
  }

  async encodeDocument(
    text: string,
    options: SparseDocEncodeOptions = {},
  ): Promise<SparseDocumentVector> {
    const [vec] = await this.encodeDocumentsBatch([text], options);
    return vec ?? {};
  }

  async encodeDocumentsBatch(
    texts: readonly string[],
    options: SparseDocEncodeOptions = {},
  ): Promise<SparseDocumentVector[]> {
    if (this.handle === null) {
      throw new Error("NativeAddonSparseDocEncoder has been disposed.");
    }
    if (texts.length === 0) {
      return [];
    }
    const topKTerms = Math.max(1, options.topKTerms ?? 256);
    const maxLength = Math.max(2, Math.min(options.maxLength ?? this.capabilities.maxLength, 512));
    const raw = this.addon.encodeDocumentsBatch(this.handle, texts, topKTerms, maxLength);
    return raw.map((entry) => {
      const vec: SparseDocumentVector = {};
      for (let i = 0; i < entry.termIds.length; i++) {
        const w = entry.weights[i]!;
        if (w > 0) {
          vec[entry.termIds[i]!] = w;
        }
      }
      return vec;
    });
  }

  dispose(): void {
    if (this.handle !== null) {
      this.addon.destroyEngine(this.handle);
      this.handle = null;
    }
  }
}

/**
 * Probe and construct a native document sparse encoder if `sparse_cuda_napi.node` (backed by
 * `libsparse_cuda_engine.so`) is installed; otherwise returns `null` with a clear diagnostic reason.
 */
export function tryCreateNativeSparseDocEncoder(config: NativeDocEncoderLibraryConfig): {
  encoder: SparseDocumentEncoderBackend | null;
  reason?: string;
} {
  const { sharedLibPath, napiAddonPath } = resolveNativeSparseDocLibraryPaths({
    explicitPath: config.addonOrSharedLibPath,
  });
  if (!napiAddonPath) {
    return {
      encoder: null,
      reason: sharedLibPath
        ? `Found native library ${sharedLibPath}, but N-API bridge sparse_cuda_napi.node is not yet built.`
        : "Native V3.5 document sparse encoder library (libsparse_cuda_engine + sparse_cuda_napi.node) not built.",
    };
  }
  const require = createRequire(import.meta.url);
  const addon = require(napiAddonPath) as NativeCudaNapiAddon;
  return {
    encoder: new NativeAddonSparseDocEncoder(addon, config.modelDir, {
      libPath: sharedLibPath ?? undefined,
      deviceId: config.deviceId,
    }),
  };
}
