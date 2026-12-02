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
import { SparseQueryEncoder } from "./sparse-query-encoder.ts";

export type SparseDocumentVector = Record<number, number>;

export type NativeSparseBackendKind = "cuda" | "mlx" | "cpu" | "custom";

export interface SparseDocEncodeOptions {
  topKTerms?: number;
  maxLength?: number;
  microBatchTokens?: number;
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
  preferredBackend?: "auto" | NativeSparseBackendKind;
  deviceId?: number;
  tokenizer?: SparseQueryEncoder;
}

interface NativePackedTopKResult {
  termIds: Uint32Array;
  weights: Float32Array;
  counts: Int32Array;
  stats?: {
    h2d_ms?: number;
    embedding_ms?: number;
    bert_12l_ms?: number;
    mlm_pool_topk_ms?: number;
    d2h_ms?: number;
    total_gpu_ms?: number;
    total_vram_bytes?: number;
  };
}

interface NativeCudaNapiAddon {
  createEngine(
    modelDir: string,
    options?: {
      libPath?: string;
      cpuLibPath?: string;
      backend?: string;
      deviceId?: number;
    },
  ): unknown;
  encodePackedTopK?(
    engine: unknown,
    tokenIds: Int32Array,
    cuSeqlens: Int32Array,
    maxSeqlen: number,
    topK: number,
    microBatchTokens?: number,
  ): NativePackedTopKResult;
  encodeDocumentsBatch?(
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
}): { sharedLibPath: string | null; cpuLibPath: string | null; napiAddonPath: string | null } {
  const root = config.repoRoot ?? resolveRepoRoot(import.meta.dirname);
  const envLib = process.env.AR_SPARSE_CUDA_LIB?.trim();
  const envMetalLib = process.env.AR_SPARSE_METAL_LIB?.trim();
  const ext = process.platform === "darwin" ? "dylib" : "so";

  const sharedCandidates = [
    config.explicitPath,
    ...(process.platform === "darwin"
      ? [
          envMetalLib,
          envLib,
          path.join(root, "native", "sparse_cuda_engine", "build", `libsparse_metal_engine.${ext}`),
          path.join(root, "native", "sparse_cuda_engine", `libsparse_metal_engine.${ext}`),
        ]
      : [envLib]),
    path.join(root, "native", "sparse_cuda_engine", "build", `libsparse_cuda_engine.${ext}`),
    path.join(root, "native", "sparse_cuda_engine", `libsparse_cuda_engine.${ext}`),
  ].filter((p): p is string => Boolean(p));

  const cpuCandidates = [
    process.env.AR_SPARSE_CPU_LIB?.trim(),
    path.join(root, "native", "sparse_cuda_engine", "build", `libsparse_cpu_engine.${ext}`),
    path.join(root, "native", "sparse_cuda_engine", `libsparse_cpu_engine.${ext}`),
  ].filter((p): p is string => Boolean(p));

  const napiCandidates = [
    process.env.AR_SPARSE_CUDA_NAPI?.trim(),
    path.join(root, "native", "sparse_cuda_engine", "build", "sparse_cuda_napi.node"),
    path.join(root, "native", "arspinv_napi", "build", "sparse_cuda_napi.node"),
  ].filter((p): p is string => Boolean(p));

  const sharedLibPath = sharedCandidates.find((p) => fs.existsSync(p)) ?? null;
  const cpuLibPath = cpuCandidates.find((p) => fs.existsSync(p)) ?? null;
  const napiAddonPath = napiCandidates.find((p) => fs.existsSync(p)) ?? null;
  return { sharedLibPath, cpuLibPath, napiAddonPath };
}

/**
 * Adapter binding an N-API wrapper around `libsparse_cuda_engine.so` (or CPU/MLX equivalent).
 */
export class NativeAddonSparseDocEncoder implements SparseDocumentEncoderBackend {
  readonly capabilities: SparseDocEncoderCapabilities;
  private readonly addon: NativeCudaNapiAddon;
  private readonly modelDir: string;
  private tokenizer: SparseQueryEncoder | null;
  private handle: unknown | null;

  constructor(
    addon: NativeCudaNapiAddon,
    modelDir: string,
    options: {
      libPath?: string;
      cpuLibPath?: string;
      backend?: string;
      deviceId?: number;
      vocabSize?: number;
      maxLength?: number;
      tokenizer?: SparseQueryEncoder;
    } = {},
  ) {
    this.addon = addon;
    this.modelDir = path.resolve(modelDir);
    this.tokenizer = options.tokenizer ?? null;
    this.handle = addon.createEngine(this.modelDir, {
      libPath: options.libPath,
      cpuLibPath: options.cpuLibPath,
      backend: options.backend,
      deviceId: options.deviceId,
    });
    const probed = addon.capabilities?.(this.handle) ?? {};
    this.capabilities = {
      backend: probed.backend ?? "cuda",
      device: probed.device ?? (process.platform === "darwin" ? "mps/mlx" : "cuda:0"),
      modelRef: probed.modelRef ?? `native-sparse-doc-v1:${this.modelDir}`,
      vocabSize: probed.vocabSize ?? options.vocabSize ?? 105_879,
      maxLength: probed.maxLength ?? options.maxLength ?? 512,
      supportsBatch: true,
    };
  }

  private getTokenizer(): SparseQueryEncoder {
    if (this.tokenizer === null) {
      this.tokenizer = new SparseQueryEncoder(this.modelDir);
    }
    return this.tokenizer;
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

    if (typeof this.addon.encodePackedTopK === "function") {
      const tok = this.getTokenizer();
      const B = texts.length;
      const cuSeqlens = new Int32Array(B + 1);
      const perDocIds: number[][] = new Array(B);
      let totalTokens = 0;
      let actualMaxSeqlen = 0;
      for (let b = 0; b < B; b++) {
        let ids = tok.encodeIds(texts[b] ?? "");
        if (ids.length > maxLength && maxLength >= 2) {
          ids = [...ids.slice(0, maxLength - 1), ids[ids.length - 1]!];
        }
        perDocIds[b] = ids;
        cuSeqlens[b] = totalTokens;
        totalTokens += ids.length;
        if (ids.length > actualMaxSeqlen) actualMaxSeqlen = ids.length;
      }
      cuSeqlens[B] = totalTokens;

      const packedIds = new Int32Array(totalTokens);
      let offset = 0;
      for (let b = 0; b < B; b++) {
        const ids = perDocIds[b]!;
        packedIds.set(ids, offset);
        offset += ids.length;
      }

      const microBatchTokens = options.microBatchTokens ?? 0;
      const res = this.addon.encodePackedTopK(
        this.handle,
        packedIds,
        cuSeqlens,
        Math.max(1, actualMaxSeqlen),
        topKTerms,
        microBatchTokens,
      );
      const out: SparseDocumentVector[] = new Array(B);
      for (let b = 0; b < B; b++) {
        const cnt = res.counts[b] ?? 0;
        const base = b * topKTerms;
        const vec: SparseDocumentVector = {};
        for (let j = 0; j < cnt; j++) {
          const w = res.weights[base + j]!;
          if (w > 0) {
            vec[res.termIds[base + j]!] = w;
          }
        }
        out[b] = vec;
      }
      return out;
    }

    if (typeof this.addon.encodeDocumentsBatch === "function") {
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

    throw new Error("Native addon implements neither encodePackedTopK nor encodeDocumentsBatch.");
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
 * `libsparse_cuda_engine.so` or `libsparse_cpu_engine.so`) is installed; otherwise returns `null` with a clear diagnostic reason.
 */
export function tryCreateNativeSparseDocEncoder(config: NativeDocEncoderLibraryConfig): {
  encoder: SparseDocumentEncoderBackend | null;
  reason?: string;
} {
  const { sharedLibPath, cpuLibPath, napiAddonPath } = resolveNativeSparseDocLibraryPaths({
    explicitPath: config.addonOrSharedLibPath,
  });
  if (!napiAddonPath) {
    return {
      encoder: null,
      reason:
        sharedLibPath || cpuLibPath
          ? `Found native library ${sharedLibPath ?? cpuLibPath}, but N-API bridge sparse_cuda_napi.node is not yet built.`
          : "Native V3.5 document sparse encoder library (libsparse_cuda_engine + sparse_cuda_napi.node) not built.",
    };
  }
  const require = createRequire(import.meta.url);
  const addon = require(napiAddonPath) as NativeCudaNapiAddon;
  return {
    encoder: new NativeAddonSparseDocEncoder(addon, config.modelDir, {
      libPath: sharedLibPath ?? undefined,
      cpuLibPath: cpuLibPath ?? undefined,
      backend: config.preferredBackend ?? "auto",
      deviceId: config.deviceId,
      tokenizer: config.tokenizer,
    }),
  };
}
