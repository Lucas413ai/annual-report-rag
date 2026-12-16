"""Encode report text for inner-product retrieval."""

from collections import OrderedDict
from hashlib import blake2b
import re
from threading import RLock

import numpy as np

from src.config import (
    EMBEDDING_DEVICE, EMBEDDING_DIM, EMBEDDING_MODEL_NAME, TABLE_EMBED_MAX_CHARS,
)

HASHING_MODEL = "hashing-char-ngram-v1"
WORDS = re.compile(r"[\u3400-\u9fff]+|[a-z0-9]+")
CACHE_SIZE = 256


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


class Embedder:
    """Encode documents and reuse recurring queries within the same model instance."""

    def __init__(self, model_path: str = None, device: str = None, batch_size: int = 32):
        self.model_path = model_path or EMBEDDING_MODEL_NAME
        self.batch_size = batch_size
        self._query_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lock = RLock()
        if self.model_path == HASHING_MODEL:
            self.model = None
            self.device = "cpu"
            self.dim = EMBEDDING_DIM
            return

        from sentence_transformers import SentenceTransformer

        self.device = resolve_device(device or EMBEDDING_DEVICE)
        self.model = SentenceTransformer(self.model_path, device=self.device)
        self.dim = self.model.get_sentence_embedding_dimension()
        if not self.dim:
            raise ValueError(f"模型未报告嵌入向量维度：{self.model_path}")

    def encode(
        self,
        texts: list[str],
        show_progress: bool = True,
        *,
        max_chars: int | None = TABLE_EMBED_MAX_CHARS,
    ) -> np.ndarray:
        if not len(texts):
            return np.empty((0, self.dim), dtype=np.float32)
        if max_chars is not None:
            texts = [text[:max_chars] for text in texts]
        if self.model is None:
            return np.stack([self._hashed_vector(text) for text in texts])
        with self._lock:
            vectors = self.model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=show_progress,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
        return np.asarray(vectors, dtype=np.float32)

    def encode_single(self, text: str) -> np.ndarray:
        key = text[:TABLE_EMBED_MAX_CHARS]
        with self._lock:
            vector = self._query_cache.get(key)
            if vector is None:
                vector = self.encode([key], show_progress=False)[0]
                self._query_cache[key] = vector
                if len(self._query_cache) > CACHE_SIZE:
                    self._query_cache.popitem(last=False)
            else:
                self._query_cache.move_to_end(key)
            return vector.copy()

    def _hashed_vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        for token in WORDS.findall(text.lower()):
            terms = [token] if token.isascii() else list(token)
            if len(token) > 1 and not token.isascii():
                terms.extend(token[i:i + 2] for i in range(len(token) - 1))
            for term in terms:
                digest = blake2b(term.encode("utf-8"), digest_size=8).digest()
                number = int.from_bytes(digest, "little")
                index = (number >> 1) % self.dim
                vector[index] += 1 if number & 1 else -1
        norm = np.linalg.norm(vector)
        if norm:
            vector /= norm
        return vector
