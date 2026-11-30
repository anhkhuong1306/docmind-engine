import asyncio
from typing import Any

import httpx

from app.core.exceptions import AppError

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class OpenAICompatibleEmbeddingProvider:
    """Adapter calling POST /embeddings via OpenAI-compatible HTTP (Gemini, LiteLLM, OpenAI, Ollama)."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        dimensions: int = 768,
        batch_size: int = 64,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        retry_base_delay: float = 0.5,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be a positive integer.")
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")

        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self._dimensions = dimensions
        self.batch_size = batch_size
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self._external_client = http_client

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    async def _post_with_retry(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Call POST /embeddings with exponential backoff retry on 429 / 5xx / transport errors."""
        url = f"{self.base_url}/embeddings"

        async def _do_post(client: httpx.AsyncClient) -> dict[str, Any]:
            for attempt in range(self.max_retries + 1):
                try:
                    response = await client.post(
                        url,
                        headers=self._headers(),
                        json=payload,
                        timeout=self.timeout_seconds,
                    )
                except httpx.TransportError as exc:
                    if attempt < self.max_retries:
                        await asyncio.sleep(self.retry_base_delay * (2**attempt))
                        continue
                    raise AppError(
                        status_code=503,
                        code="EMBEDDING_NETWORK_ERROR",
                        message=f"Cannot connect to Embedding Provider: {exc}",
                    ) from exc

                if response.status_code == 200:
                    return response.json()

                if response.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    await asyncio.sleep(self.retry_base_delay * (2**attempt))
                    continue

                raise AppError(
                    status_code=502 if response.status_code >= 500 else response.status_code,
                    code="EMBEDDING_API_ERROR",
                    message=(
                        f"Embedding Provider returned error ({response.status_code}): "
                        f"{response.text[:300]}"
                    ),
                )

            raise AppError(
                status_code=503,
                code="EMBEDDING_RETRY_EXHAUSTED",
                message="Maximum retry attempts reached for Embedding Provider.",
            )

        if self._external_client is not None:
            return await _do_post(self._external_client)

        async with httpx.AsyncClient() as client:
            return await _do_post(client)

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        all_vectors: list[list[float]] = []

        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            payload: dict[str, Any] = {
                "model": self.model,
                "input": batch,
                "dimensions": self._dimensions,
            }
            data = await self._post_with_retry(payload)

            raw_items = data.get("data")
            if not isinstance(raw_items, list) or len(raw_items) != len(batch):
                raise AppError(
                    status_code=502,
                    code="EMBEDDING_INVALID_RESPONSE",
                    message=(
                        f"Expected {len(batch)} embeddings, got "
                        f"{len(raw_items) if isinstance(raw_items, list) else 'invalid payload'}."
                    ),
                )

            # OpenAI spec does not guarantee response items are ordered -> sort by index
            sorted_items = sorted(raw_items, key=lambda item: item.get("index", 0))

            for item in sorted_items:
                vector = item.get("embedding")
                if not isinstance(vector, list) or len(vector) != self._dimensions:
                    got_dim = len(vector) if isinstance(vector, list) else "non-list"
                    raise AppError(
                        status_code=502,
                        code="EMBEDDING_DIMENSION_MISMATCH",
                        message=(
                            f"Expected embedding dimension {self._dimensions}, got {got_dim}."
                        ),
                    )
                all_vectors.append([float(v) for v in vector])

        return all_vectors

    async def embed_query(self, query: str) -> list[float]:
        vectors = await self.embed_texts([query])
        return vectors[0]
