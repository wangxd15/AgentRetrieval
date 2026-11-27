"""Local Transformers document MLM and static, presence-only query tower.

The saved Router is implemented directly; sentence-transformers is unnecessary.
Torch and Transformers are imported only when this encoder is constructed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from agent_retrieval.contracts.chain import SparseEncoding, SparseTerm



class TransformerSparseEncoder:
    """Load the paired local sparse towers once, with no model downloads."""

    def __init__(
        self, model_dir: Path | str, *, device: str = "auto", sprs: Any | None = None
    ) -> None:
        self.model_dir = Path(model_dir).resolve()
        config = self._read_config("config.json")
        modules = json.loads((self.model_dir / "modules.json").read_text(encoding="utf-8"))
        router = self._read_config("router_config.json")
        pooling = self._read_config("document_1_SpladePooling/config.json")
        query = self._read_config("query_0_SparseStaticEmbedding/config.json")
        tokenizer_config = self._read_config("tokenizer_config.json")
        query_tokenizer_config = self._read_config(
            "query_0_SparseStaticEmbedding/tokenizer_config.json"
        )
        if (
            len(modules) != 1
            or modules[0].get("path") != ""
            or not str(modules[0].get("type", "")).endswith(".Router")
            or router.get("structure")
            != {
                "query": ["query_0_SparseStaticEmbedding"],
                "document": ["", "document_1_SpladePooling"],
            }
        ):
            raise ValueError("Transformers SPRS: unsupported saved Router")
        if pooling.get("pooling_strategy") != "max" or pooling.get("activation_function") != "relu":
            raise ValueError("Transformers SPRS: unsupported saved pooling configuration")
        if query.get("frozen") is not True:
            raise ValueError("Transformers SPRS: expected frozen static query tower")
        # The two saved towers have identical tokenizer vocab/normalization.
        # Reuse that tokenizer; do not let a changed query config silently drift.
        for key in (
            "model_max_length",
            "do_lower_case",
            "strip_accents",
            "tokenize_chinese_chars",
            "truncation_side",
            "cls_token",
            "sep_token",
            "unk_token",
            "pad_token",
            "mask_token",
        ):
            if tokenizer_config.get(key) != query_tokenizer_config.get(key):
                raise ValueError("Transformers SPRS: saved query tokenizer configuration differs")
        if tokenizer_config.get("truncation_side", "right") != "right":
            raise ValueError("Transformers SPRS: expected right truncation")

        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self._torch: Any = torch
        self.device = torch.device(
            "cuda"
            if device == "auto" and torch.cuda.is_available()
            else "cpu"
            if device == "auto"
            else device
        )
        self.tokenizer: Any = AutoTokenizer.from_pretrained(self.model_dir, local_files_only=True)
        vocabulary = self.tokenizer.get_vocab()
        query_vocabulary = self._read_config("query_0_SparseStaticEmbedding/tokenizer.json")
        if query_vocabulary.get("model", {}).get("vocab") != vocabulary:
            raise ValueError("Transformers SPRS: saved query tokenizer vocabulary differs")
        if sorted(vocabulary.values()) != list(range(len(vocabulary))):
            raise ValueError("Transformers SPRS: tokenizer IDs must be contiguous")
        tokens = [""] * len(vocabulary)
        for token, term_id in vocabulary.items():
            tokens[term_id] = token
        self.vocabulary = tuple(tokens)
        if config.get("vocab_size") != len(self.vocabulary):
            raise ValueError("Transformers SPRS: model and tokenizer vocabulary dimensions differ")
        if sprs is not None and (
            sprs.vocab_size != len(self.vocabulary) or sprs.vocabulary != self.vocabulary
        ):
            raise ValueError("Transformers SPRS: tokenizer vocabulary does not match sidecar IDs")
        self.max_length = min(
            512,
            int(config["max_position_embeddings"]),
            int(self.tokenizer.model_max_length),
        )
        if self.max_length < 2:
            raise ValueError("Transformers SPRS: context cannot fit CLS and SEP")
        self.special_token_ids = tuple(sorted(set(self.tokenizer.all_special_ids)))
        self.query_weights = self._load_query_weights(vocabulary)
        self.model_ref = f"transformers-sparse-v1:{self.model_dir}"
        self.model: Any = AutoModelForMaskedLM.from_pretrained(
            self.model_dir, local_files_only=True
        )
        if self.model.config.vocab_size != len(self.vocabulary):
            raise ValueError("Transformers SPRS: loaded MLM vocabulary dimension differs")
        self.model.to(device=self.device, dtype=torch.float32)
        self.model.eval()

    def _read_config(self, relative: str) -> dict[str, Any]:
        value = json.loads((self.model_dir / relative).read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError(f"Transformers SPRS: invalid saved config {relative}")
        return value

    def _load_query_weights(self, vocabulary: dict[str, int]) -> NDArray[np.float32]:
        from safetensors.numpy import load_file

        # Load the Router's frozen query module in its validated ID space. The
        # auxiliary TSV export changes some whitespace tokens and their values.
        state = load_file(str(self.model_dir / "query_0_SparseStaticEmbedding/model.safetensors"))
        if set(state) != {"weight"}:
            raise ValueError("Transformers SPRS: unsupported static query weight tensors")
        raw = state["weight"]
        if raw.dtype != np.float32 or raw.shape != (len(vocabulary),) or not np.isfinite(raw).all():
            raise ValueError("Transformers SPRS: invalid query weights for tokenizer vocabulary")
        weights = np.array(raw, dtype=np.float32, copy=True)
        weights[list(self.special_token_ids)] = 0
        return weights

    def _tokenize(self, text: str) -> Any:
        return self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
            return_token_type_ids=False,
        )

    def weights_document(self, text: str) -> NDArray[np.float32]:
        """Return the full, unpruned float32 vocabulary vector in saved ID order."""
        torch = self._torch
        features = {key: value.to(self.device) for key, value in self._tokenize(text).items()}
        with torch.inference_mode():
            logits = self.model(**features).logits
            masked = logits * features["attention_mask"].unsqueeze(-1)
            weights = torch.log1p(torch.relu(masked.max(dim=1).values))[0]
            weights[list(self.special_token_ids)] = 0
            if not bool(torch.isfinite(weights).all()):
                raise ValueError("Transformers SPRS: non-finite document weights")
            return np.asarray(weights.cpu().numpy(), dtype=np.float32).copy()

    def weights_query(self, text: str) -> NDArray[np.float32]:
        """Static token weights, once per present token; no query MLM call."""
        features = self._tokenize(text)
        ids = features["input_ids"][features["attention_mask"].bool()].tolist()
        result = np.zeros(len(self.vocabulary), dtype=np.float32)
        present = np.unique(np.asarray(ids, dtype=np.intp))
        result[present] = self.query_weights[present]
        return result

    def encoding_from_weights(self, weights: NDArray[np.float32]) -> SparseEncoding:
        """Materialize terms from a measured vector without another forward."""
        if weights.shape != (len(self.vocabulary),) or not np.isfinite(weights).all():
            raise ValueError("Transformers SPRS: invalid vocabulary weights")
        special = set(self.special_token_ids)
        return SparseEncoding(
            model_ref=self.model_ref,
            terms=tuple(
                SparseTerm(term_id=int(i), token=self.vocabulary[i], weight=float(weights[i]))
                for i in np.flatnonzero(weights > 0)
                if i not in special
            ),
        )

    def encode_document(self, text: str) -> SparseEncoding:
        return self.encoding_from_weights(self.weights_document(text))

    def encode_query(self, text: str) -> SparseEncoding:
        return self.encoding_from_weights(self.weights_query(text))

    def encode_query_dict(self, text: str) -> dict[int, float]:
        """Return non-zero positive static query weights keyed by vocabulary ID."""
        weights = self.weights_query(text)
        special = set(self.special_token_ids)
        return {
            int(i): float(weights[i])
            for i in np.flatnonzero(weights > 0)
            if int(i) not in special
        }

    def _forward_batch_weights(
        self,
        texts: list[str],
        *,
        max_length: int | None = None,
    ) -> Any:
        eff_len = (
            self.max_length
            if max_length is None
            else min(max(2, max_length), self.max_length)
        )
        features = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=eff_len,
            pad_to_multiple_of=128 if eff_len >= 128 else None,
            return_tensors="pt",
            return_token_type_ids=False,
        )
        torch = self._torch
        gpu_features = {key: value.to(self.device) for key, value in features.items()}
        mask_bool = gpu_features["attention_mask"].bool()
        use_bf16 = self.device.type == "cuda"
        vocab_slice_batch = 8
        chunks_out: list[Any] = []

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            if hasattr(self.model, "bert") and hasattr(self.model, "cls"):
                hidden = self.model.bert(**gpu_features).last_hidden_state
                for start in range(0, hidden.shape[0], vocab_slice_batch):
                    end = min(start + vocab_slice_batch, hidden.shape[0])
                    sub_logits = self.model.cls(hidden[start:end])
                    sub_logits.masked_fill_(~mask_bool[start:end].unsqueeze(-1), 0.0)
                    sub_max = sub_logits.max(dim=1).values.float()
                    del sub_logits
                    chunks_out.append(torch.log1p(torch.relu(sub_max)))
            else:
                batch_n = mask_bool.shape[0]
                for start in range(0, batch_n, vocab_slice_batch):
                    end = min(start + vocab_slice_batch, batch_n)
                    sub_features = {k: v[start:end] for k, v in gpu_features.items()}
                    sub_logits = self.model(**sub_features).logits
                    sub_logits.masked_fill_(~mask_bool[start:end].unsqueeze(-1), 0.0)
                    sub_max = sub_logits.max(dim=1).values.float()
                    del sub_logits
                    chunks_out.append(torch.log1p(torch.relu(sub_max)))

        weights = torch.cat(chunks_out, dim=0)
        if self.special_token_ids:
            weights[:, list(self.special_token_ids)] = 0
        if not bool(torch.isfinite(weights).all()):
            raise ValueError("Transformers SPRS: non-finite batched document weights")
        return weights

    def weights_documents_batch(
        self,
        texts: list[str],
        *,
        max_length: int | None = None,
    ) -> NDArray[np.float32]:
        """Encode a batch of document texts into float32 vocabulary weights [B, V]."""
        if not texts:
            return np.zeros((0, len(self.vocabulary)), dtype=np.float32)
        with self._torch.inference_mode():
            weights = self._forward_batch_weights(texts, max_length=max_length)
            return np.asarray(weights.cpu().numpy(), dtype=np.float32).copy()

    def encode_documents_batch(
        self,
        texts: list[str],
        *,
        top_k_terms: int = 256,
        max_length: int | None = None,
    ) -> list[dict[int, float]]:
        """Encode a batch of texts into sparse ``{term_id: weight}`` dicts via GPU top-k."""
        if not texts:
            return []
        torch = self._torch
        k = min(max(1, top_k_terms), len(self.vocabulary))
        with torch.inference_mode():
            weights = self._forward_batch_weights(texts, max_length=max_length)
            top_vals, top_ids = torch.topk(weights, k=k, dim=1)
            vals_np = top_vals.cpu().numpy()
            ids_np = top_ids.cpu().numpy()
        return [
            {
                int(tid): float(val)
                for tid, val in zip(row_ids, row_vals, strict=True)
                if val > 0.0
            }
            for row_vals, row_ids in zip(vals_np, ids_np, strict=True)
        ]
