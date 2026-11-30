from typing import Protocol


class EmbeddingProvider(Protocol):
    """Interface for all Embedding providers (Gemini, OpenAI, Ollama, Mock)."""

    model: str

    @property
    def dimensions(self) -> int:
        """Output vector dimension (e.g., 768)."""
        ...

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts into an ordered list of vectors."""
        ...

    async def embed_query(self, query: str) -> list[float]:
        """Embed a single search query into a vector."""
        ...
