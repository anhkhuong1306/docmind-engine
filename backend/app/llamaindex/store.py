from llama_index.vector_stores.postgres import PGVectorStore

from app.core.config import Settings, get_settings

DEFAULT_LLAMAINDEX_TABLE = "llamaindex_chunks"


def to_sync_postgres_url(async_url: str) -> str:
    """change postgresql+asyncpg:// to postgresql+psycopg2:// for PGVectorStore sync init."""
    
    if async_url.startswith("postgresql+asyncpg://"):
        return async_url.replace("postgresql+asyncpg://", "postgresql+psycopg2://", 1)
    if async_url.startswith("postgresql://"):
        return async_url.replace("postgresql://", "postgresql+psycopg2://", 1)
    return async_url

def build_pg_vector_store(
    settings: Settings | None = None,
    table_name: str = DEFAULT_LLAMAINDEX_TABLE,
    perform_setup: bool = True,
) -> PGVectorStore:
    """Factory create PGVectorStore with HNSW cosine index."""
    
    cfg = settings or get_settings()
    async_url = cfg.database_url
    sync_url = to_sync_postgres_url(async_url)
    
    return PGVectorStore.from_params(
        connection_string=sync_url,
        async_connection_string=async_url,
        table_name=table_name,
        embed_dim=cfg.embedding_dimensions,
        perform_setup=perform_setup,
        hnsw_kwargs={
            "hnsw_m": 16,
            "hnsw_ef_construction": 64,
            "hnsw_ef_search": 40,
            "hnsw_dist_method": "vector_cosine_ops",
        },
    )