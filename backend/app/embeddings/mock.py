import hashlib
import math
import re
import unicodedata


class MockEmbeddingProvider:
    """Deterministic, L2-normalized token-hashing embeddings for offline Unit/Integration tests.

    Two texts sharing overlapping Vietnamese/English words will produce higher cosine similarity
    than unrelated texts, allowing real semantic-ranking assertions without calling external APIs.
    """

    def __init__(self, dimensions: int = 768, model: str = "mock-embedding") -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be a positive integer.")
        self._dimensions = dimensions
        self.model = model

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def _embed_single(self, text: str) -> list[float]:
        normalized = unicodedata.normalize("NFC", text).lower()
        tokens = re.findall(r"\w+", normalized)

        vec = [0.0] * self._dimensions
        if not tokens:
            # Avoid zero-vector (causes NaN in pgvector cosine distance)
            vec[0] = 1.0
            return vec

        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest, "big") % self._dimensions
            vec[idx] += 1.0

        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec]

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [self._embed_single(text) for text in texts]

    async def embed_query(self, query: str) -> list[float]:
        return self._embed_single(query)
