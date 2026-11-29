"""Clean Python ctypes bindings for libsparse_cuda_engine.so."""

from __future__ import annotations

import ctypes
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

DEFAULT_LIB_PATH = Path(__file__).resolve().parent / "libsparse_cuda_engine.so"
DEFAULT_SPARSE_MODEL_NAME = "opensearch-neural-sparse-encoding-multilingual-v1"


def resolve_sparse_model_dir(
    explicit: Path | str | None = None,
    *,
    repo_root: Path | None = None,
    model_name: str = DEFAULT_SPARSE_MODEL_NAME,
    required: bool = True,
) -> Path | None:
    """Resolve the learned-sparse model directory cleanly without hardcoded user paths."""
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if p.exists():
            return p
        raise FileNotFoundError(f"Explicit model directory not found: {p}")

    candidates: list[Path] = []
    env_dir = os.environ.get("AR_SPARSE_MODEL_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser())

    root = (repo_root or Path(__file__).resolve().parents[2]).resolve()
    candidates.append(root / "models" / model_name)
    candidates.append(root.parent / f"{root.name}-shared" / "models" / model_name)

    try:
        out = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--git-common-dir"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            common_git = Path(out)
            if not common_git.is_absolute():
                common_git = (root / common_git).resolve()
            common_root = common_git.parent
            candidates.append(common_root / "models" / model_name)
            candidates.append(common_root.parent / f"{common_root.name}-shared" / "models" / model_name)
    except Exception:
        pass

    for c in candidates:
        c_res = c.resolve()
        if (c_res / "model.safetensors").exists() or c_res.exists():
            return c_res

    if required:
        tried = ", ".join(str(c) for c in candidates)
        raise FileNotFoundError(
            f"Could not locate {model_name}. Set AR_SPARSE_MODEL_DIR or pass --model-dir. Checked: {tried}"
        )
    return None


class SCEConfig(ctypes.Structure):
    _fields_ = [
        ("model_dir", ctypes.c_char_p),
        ("special_token_ids", ctypes.POINTER(ctypes.c_int32)),
        ("num_special_tokens", ctypes.c_int32),
        ("device_id", ctypes.c_int32),
        ("max_batch_size", ctypes.c_int32),
        ("max_total_tokens", ctypes.c_int32),
        ("max_seqlen", ctypes.c_int32),
        ("precision_mode", ctypes.c_int32),
        ("vocab_tile_size", ctypes.c_int32),
        ("mlm_token_chunk_size", ctypes.c_int32),
        ("enable_cuda_graph", ctypes.c_int32),
        ("num_streams", ctypes.c_int32),
    ]


class SCEPerfStats(ctypes.Structure):
    _fields_ = [
        ("h2d_ms", ctypes.c_double),
        ("embedding_ms", ctypes.c_double),
        ("bert_12l_ms", ctypes.c_double),
        ("mlm_pool_topk_ms", ctypes.c_double),
        ("d2h_ms", ctypes.c_double),
        ("total_gpu_ms", ctypes.c_double),
        ("last_batch_size", ctypes.c_int32),
        ("last_total_tokens", ctypes.c_int32),
        ("last_max_seqlen", ctypes.c_int32),
        ("weights_vram_bytes", ctypes.c_uint64),
        ("workspace_vram_bytes", ctypes.c_uint64),
        ("total_vram_bytes", ctypes.c_uint64),
    ]


@dataclass
class PerfStats:
    h2d_ms: float
    embedding_ms: float
    bert_12l_ms: float
    mlm_pool_topk_ms: float
    d2h_ms: float
    total_gpu_ms: float
    last_batch_size: int
    last_total_tokens: int
    last_max_seqlen: int
    weights_vram_mib: float
    workspace_vram_mib: float
    total_vram_mib: float


def _load_lib(lib_path: Path | str | None = None) -> ctypes.CDLL:
    path = str(Path(lib_path or DEFAULT_LIB_PATH).resolve())
    lib = ctypes.CDLL(path)
    lib.sce_config_init.argtypes = [ctypes.POINTER(SCEConfig)]
    lib.sce_config_init.restype = None

    lib.sce_engine_create.argtypes = [ctypes.POINTER(SCEConfig), ctypes.POINTER(ctypes.c_void_p)]
    lib.sce_engine_create.restype = ctypes.c_int

    lib.sce_engine_encode_packed_topk.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.sce_engine_encode_packed_topk.restype = ctypes.c_int

    lib.sce_engine_encode_packed_topk_pipelined.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.sce_engine_encode_packed_topk_pipelined.restype = ctypes.c_int

    lib.sce_engine_vocab_size.argtypes = [ctypes.c_void_p]
    lib.sce_engine_vocab_size.restype = ctypes.c_int32

    lib.sce_engine_max_seqlen.argtypes = [ctypes.c_void_p]
    lib.sce_engine_max_seqlen.restype = ctypes.c_int32

    lib.sce_engine_backend_name.argtypes = [ctypes.c_void_p]
    lib.sce_engine_backend_name.restype = ctypes.c_char_p

    lib.sce_engine_get_last_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(SCEPerfStats)]
    lib.sce_engine_get_last_stats.restype = ctypes.c_int

    lib.sce_engine_last_error.argtypes = [ctypes.c_void_p]
    lib.sce_engine_last_error.restype = ctypes.c_char_p

    lib.sce_status_string.argtypes = [ctypes.c_int]
    lib.sce_status_string.restype = ctypes.c_char_p

    lib.sce_engine_destroy.argtypes = [ctypes.c_void_p]
    lib.sce_engine_destroy.restype = None
    return lib


class SparseCudaEngine:
    """Zero-PyTorch C++/CUDA learned sparse document encoder via ctypes."""

    def __init__(
        self,
        model_dir: Path | str,
        *,
        lib_path: Path | str | None = None,
        device_id: int = 0,
        max_batch_size: int = 512,
        max_total_tokens: int = 163840,
        max_seqlen: int = 512,
        precision_mode: int = 0,
        vocab_tile_size: int = 0,
        mlm_token_chunk_size: int = 0,
        enable_cuda_graph: bool = False,
        num_streams: int = 1,
        special_token_ids: Sequence[int] | None = None,
    ) -> None:
        self.model_dir = Path(model_dir).resolve()
        self._lib = _load_lib(lib_path)
        self._handle = ctypes.c_void_p(None)

        cfg = SCEConfig()
        self._lib.sce_config_init(ctypes.byref(cfg))
        model_dir_bytes = str(self.model_dir).encode("utf-8")
        cfg.model_dir = model_dir_bytes
        cfg.device_id = device_id
        cfg.max_batch_size = max_batch_size
        cfg.max_total_tokens = max_total_tokens
        cfg.max_seqlen = max_seqlen
        cfg.precision_mode = precision_mode
        cfg.vocab_tile_size = vocab_tile_size
        cfg.mlm_token_chunk_size = mlm_token_chunk_size
        cfg.enable_cuda_graph = 1 if enable_cuda_graph else 0
        cfg.num_streams = num_streams

        sp_arr = None
        if special_token_ids:
            sp_arr = np.asarray(list(special_token_ids), dtype=np.int32)
            cfg.special_token_ids = sp_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            cfg.num_special_tokens = len(sp_arr)

        rc = self._lib.sce_engine_create(ctypes.byref(cfg), ctypes.byref(self._handle))
        if rc != 0:
            status = self._lib.sce_status_string(rc).decode("utf-8", errors="replace")
            raise RuntimeError(f"sce_engine_create failed ({rc}: {status})")

        # Load fast Rust tokenizer directly (zero transformers/torch dependency)
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=self.max_seqlen)

    @property
    def vocab_size(self) -> int:
        return int(self._lib.sce_engine_vocab_size(self._handle))

    @property
    def max_seqlen(self) -> int:
        return int(self._lib.sce_engine_max_seqlen(self._handle))

    @property
    def backend_name(self) -> str:
        return self._lib.sce_engine_backend_name(self._handle).decode("utf-8", errors="replace")

    def tokenize_packed(self, texts: list[str]) -> tuple[NDArray[np.int32], NDArray[np.int32], int]:
        encs = self.tokenizer.encode_batch(texts)
        lens = [len(e.ids) for e in encs]
        max_len = max(lens) if lens else 0
        cu = np.zeros(len(texts) + 1, dtype=np.int32)
        np.cumsum(lens, out=cu[1:])
        total = int(cu[-1])
        flat = np.empty(total, dtype=np.int32)
        for i, e in enumerate(encs):
            flat[cu[i]:cu[i + 1]] = e.ids
        return flat, cu, max_len

    def encode_packed_arrays(
        self,
        token_ids: NDArray[np.int32],
        cu_seqlens: NDArray[np.int32],
        max_seqlen: int,
        *,
        top_k: int = 256,
        pipelined: bool = False,
        micro_batch_tokens: int = 16384,
    ) -> tuple[NDArray[np.uint32], NDArray[np.float32], NDArray[np.int32]]:
        B = int(cu_seqlens.shape[0] - 1)
        out_ids = np.empty((B, top_k), dtype=np.uint32)
        out_vals = np.empty((B, top_k), dtype=np.float32)
        out_cnt = np.empty(B, dtype=np.int32)

        t_ptr = token_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        c_ptr = cu_seqlens.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        oi_ptr = out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
        ov_ptr = out_vals.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        oc_ptr = out_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))

        if pipelined:
            rc = self._lib.sce_engine_encode_packed_topk_pipelined(
                self._handle, t_ptr, c_ptr, B, max_seqlen, top_k, micro_batch_tokens, oi_ptr, ov_ptr, oc_ptr
            )
        else:
            rc = self._lib.sce_engine_encode_packed_topk(
                self._handle, t_ptr, c_ptr, B, max_seqlen, top_k, oi_ptr, ov_ptr, oc_ptr
            )
        if rc != 0:
            err = self._lib.sce_engine_last_error(self._handle).decode("utf-8", errors="replace")
            status = self._lib.sce_status_string(rc).decode("utf-8", errors="replace")
            raise RuntimeError(f"encode_packed_topk failed ({rc}: {status}): {err}")
        return out_ids, out_vals, out_cnt

    def encode_documents_batch(
        self, texts: list[str], *, top_k_terms: int = 256, pipelined: bool = False
    ) -> list[dict[int, float]]:
        if not texts:
            return []
        flat, cu, max_len = self.tokenize_packed(texts)
        out_ids, out_vals, out_cnt = self.encode_packed_arrays(
            flat, cu, max_len, top_k=top_k_terms, pipelined=pipelined
        )
        res: list[dict[int, float]] = []
        for b in range(len(texts)):
            n = int(out_cnt[b])
            ids_b = out_ids[b, :n].tolist()
            vals_b = out_vals[b, :n].tolist()
            res.append({tid: val for tid, val in zip(ids_b, vals_b) if val > 0.0})
        return res

    def encode_documents_pipelined(
        self, texts: list[str], *, top_k_terms: int = 256, chunk_docs: int = 128
    ) -> list[dict[int, float]]:
        """Overlap CPU Rust tokenization of chunk i+1 with GPU execution of chunk i."""
        if not texts:
            return []
        if len(texts) <= chunk_docs:
            return self.encode_documents_batch(texts, top_k_terms=top_k_terms, pipelined=True)

        from concurrent.futures import ThreadPoolExecutor

        slices = [texts[i : i + chunk_docs] for i in range(0, len(texts), chunk_docs)]
        res: list[dict[int, float]] = []
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(self.tokenize_packed, slices[0])
            for idx in range(len(slices)):
                flat, cu, max_len = fut.result()
                if idx + 1 < len(slices):
                    fut = pool.submit(self.tokenize_packed, slices[idx + 1])
                out_ids, out_vals, out_cnt = self.encode_packed_arrays(
                    flat, cu, max_len, top_k=top_k_terms, pipelined=True
                )
                for b in range(len(slices[idx])):
                    n = int(out_cnt[b])
                    ids_b = out_ids[b, :n].tolist()
                    vals_b = out_vals[b, :n].tolist()
                    res.append({tid: val for tid, val in zip(ids_b, vals_b) if val > 0.0})
        return res

    def last_stats(self) -> PerfStats:
        st = SCEPerfStats()
        rc = self._lib.sce_engine_get_last_stats(self._handle, ctypes.byref(st))
        if rc != 0:
            raise RuntimeError(f"sce_engine_get_last_stats failed: {rc}")
        mib = 1024.0 * 1024.0
        return PerfStats(
            h2d_ms=st.h2d_ms,
            embedding_ms=st.embedding_ms,
            bert_12l_ms=st.bert_12l_ms,
            mlm_pool_topk_ms=st.mlm_pool_topk_ms,
            d2h_ms=st.d2h_ms,
            total_gpu_ms=st.total_gpu_ms,
            last_batch_size=st.last_batch_size,
            last_total_tokens=st.last_total_tokens,
            last_max_seqlen=st.last_max_seqlen,
            weights_vram_mib=st.weights_vram_bytes / mib,
            workspace_vram_mib=st.workspace_vram_bytes / mib,
            total_vram_mib=st.total_vram_bytes / mib,
        )

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.sce_engine_destroy(self._handle)
            self._handle = ctypes.c_void_p(None)

    def __del__(self) -> None:
        self.close()
