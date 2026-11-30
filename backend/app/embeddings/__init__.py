from app.core.config import get_settings
from app.embeddings.base import EmbeddingProvider
from app.embeddings.mock import MockEmbeddingProvider
from app.embeddings.openai_compat import OpenAICompatibleEmbeddingProvider


def get_embedding_provider() -> EmbeddingProvider:
    """Factory for creating EmbeddingProvider instances from settings (supports FastAPI DI)."""
    cfg = get_settings()
    if cfg.embedding_provider.lower() == "mock":
        return MockEmbeddingProvider(
            dimensions=cfg.embedding_dimensions,
            model=cfg.embedding_model,
        )

    return OpenAICompatibleEmbeddingProvider(
        base_url=cfg.resolved_embedding_base_url,
        api_key=cfg.resolved_llm_api_key,
        model=cfg.embedding_model,
        dimensions=cfg.embedding_dimensions,
        batch_size=cfg.embedding_batch_size,
        timeout_seconds=cfg.llm_timeout_seconds,
        max_retries=cfg.llm_max_retries,
    )


__all__ = [
    "EmbeddingProvider",
    "MockEmbeddingProvider",
    "OpenAICompatibleEmbeddingProvider",
    "get_embedding_provider",
]
