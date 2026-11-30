from uuid import UUID

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.embeddings.base import EmbeddingProvider
from app.models.chunk import Chunk
from app.models.document import Document
from app.schemas.search import (
    DocumentIngestRequest,
    DocumentIngestResponse,
    SearchResultItem,
    SemanticSearchRequest,
    SemanticSearchResponse,
)
from app.utils.text import iter_text_chunks


async def ingest_document(
    db: AsyncSession,
    embedding_provider: EmbeddingProvider,
    workspace_id: UUID,
    payload: DocumentIngestRequest,
) -> DocumentIngestResponse:
    """Save Document -> chunk -> call batch embedding -> save chunks to pgvector."""
    doc = Document(
        workspace_id=workspace_id,
        title=payload.title,
        source_type=payload.source_type,
        content=payload.content,
        tags=payload.tags,
    )
    db.add(doc)
    await db.flush()  # Get doc.id within the transaction before committing

    text_chunks = list(
        iter_text_chunks(
            payload.content,
            chunk_size=payload.chunk_size,
            chunk_overlap=payload.chunk_overlap,
            base_metadata=payload.metadata,
        )
    )

    if text_chunks:
        vectors = await embedding_provider.embed_texts([c.content for c in text_chunks])
        chunk_rows = [
            Chunk(
                document_id=doc.id,
                workspace_id=workspace_id,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                embedding_model=embedding_provider.model,
                embedding=vector,
                chunk_metadata=chunk.metadata,
            )
            for chunk, vector in zip(text_chunks, vectors, strict=True)
        ]
        db.add_all(chunk_rows)

    await db.commit()

    return DocumentIngestResponse(
        document_id=doc.id,
        title=doc.title,
        chunk_count=len(text_chunks),
        embedding_model=embedding_provider.model,
    )


async def search_similar_chunks(
    db: AsyncSession,
    embedding_provider: EmbeddingProvider,
    workspace_id: UUID,
    payload: SemanticSearchRequest,
) -> SemanticSearchResponse:
    """Retrieve top_k most similar chunks in workspace using pgvector HNSW with iterative_scan."""
    query_vec = await embedding_provider.embed_query(payload.query)

    # Enable iterative_scan in pgvector 0.8.0 to prevent missing results under multi-tenant/metadata filters
    # Note: PostgreSQL SET LOCAL does not accept bind parameters ($1), so cast strictly to int first
    ef_search = max(40, int(payload.top_k) * 4)
    await db.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
    await db.execute(text(f"SET LOCAL hnsw.ef_search = {ef_search}"))

    distance_expr = Chunk.embedding.cosine_distance(query_vec)
    similarity_expr = (1 - distance_expr).label("similarity")

    stmt = (
        select(Chunk, Document.title.label("document_title"), similarity_expr)
        .join(Document, Chunk.document_id == Document.id)
        .where(Chunk.workspace_id == workspace_id)
    )

    if payload.document_id is not None:
        stmt = stmt.where(Chunk.document_id == payload.document_id)

    if payload.metadata_filter:
        # Generates Postgres `metadata @> :filter` -> uses GIN index (jsonb_path_ops)
        stmt = stmt.where(Chunk.chunk_metadata.contains(payload.metadata_filter))

    if payload.min_similarity > 0:
        stmt = stmt.where(distance_expr <= (1.0 - payload.min_similarity))

    stmt = stmt.order_by(distance_expr.asc()).limit(payload.top_k)

    rows = (await db.execute(stmt)).all()

    results = [
        SearchResultItem(
            chunk_id=chunk.id,
            document_id=chunk.document_id,
            document_title=doc_title,
            chunk_index=chunk.chunk_index,
            content=chunk.content,
            similarity=round(max(-1.0, min(1.0, float(similarity))), 6),
            metadata=chunk.chunk_metadata,
        )
        for chunk, doc_title, similarity in rows
    ]

    return SemanticSearchResponse(
        query=payload.query,
        results=results,
        total=len(results),
    )
