import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.embeddings.base import EmbeddingProvider
from app.llm.base import LLMProvider
from app.llm.cost import build_token_usage, estimate_messages_tokens, estimate_tokens
from app.models.chunk import Chunk
from app.models.document import Document
from app.rag.chunker import chunk_sections
from app.rag.parsers import parse_document
from app.rag.prompts import (
    NO_CONTEXT_ANSWER,
    build_context_and_citations,
    build_rag_messages,
    extract_cited_indices,
    mark_used_citations,
)
from app.schemas.chat import ChatMessage, ChatRequest, TokenUsage
from app.schemas.chunk import MetadataDict
from app.schemas.rag import Citation, RAGQueryRequest, RAGQueryResponse
from app.schemas.search import DocumentIngestResponse, SemanticSearchRequest
from app.services.vector_search import search_similar_chunks


async def ingest_uploaded_file(
    db: AsyncSession,
    embedding_provider: EmbeddingProvider,
    workspace_id: UUID,
    filename: str,
    raw_bytes: bytes,
    *,
    title: str | None = None,
    tags: list[str] | None = None,
    metadata: MetadataDict | None = None,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> DocumentIngestResponse:
    """Parse uploaded file -> smart recursive chunk -> batch embed -> save to pgvector."""
    
    # Offload CPU-bound sync parsing (pypdf / python-docx) off the async event loop
    parsed = await asyncio.to_thread(parse_document, filename, raw_bytes)
    
    final_title = (title or "").strip() or Path(filename).stem
    base_meta: MetadataDict = {"filename": filename, **(metadata or {})}
    text_chunks = chunk_sections(
        parsed.sections,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        base_metadata=base_meta,
    )
    
    doc = Document(
        workspace_id=workspace_id,
        title=final_title,
        source_type=parsed.source_type,
        content=parsed.full_text,
        tags=tags or [],
    )
    db.add(doc)
    await db.flush()
    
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
    
    
async def prepare_rag_context(
    db: AsyncSession,
    embedding_provider: EmbeddingProvider,
    workspace_id: UUID,
    payload: RAGQueryRequest,
) -> tuple[list[ChatMessage] | None, list[Citation]]:
    """Retrieve relevant chunks & build grounded prompt BEFORE calling/streaming LLM."""
    
    search_res = await search_similar_chunks(
        db,
        embedding_provider,
        workspace_id,
        SemanticSearchRequest(
            query=payload.query,
            top_k=payload.top_k,
            min_similarity=payload.min_similarity,
            metadata_filter=payload.metadata_filter,
            document_id=payload.document_id,
        ),
    )
    
    if not search_res.results:
        return None, []
    
    context_text, citations = build_context_and_citations(
        search_res.results,
        max_context_tokens=payload.max_context_tokens,
    )
    messages = build_rag_messages(payload.query, context_text)
    return messages, citations


async def query_rag(
    db: AsyncSession,
    embedding_provider: EmbeddingProvider,
    llm: LLMProvider,
    workspace_id: UUID,
    payload: RAGQueryRequest,
) -> RAGQueryResponse:
    """Synchronous Vanilla RAG: Retrieve -> Prompt -> Generate -> Validate Citation."""
    
    settings = get_settings()
    model_name = getattr(llm, "model", settings.llm_model)
    
    messages, citations = await prepare_rag_context(db, embedding_provider, workspace_id, payload)
    if messages is None:
        return RAGQueryResponse(
            query=payload.query,
            answer=NO_CONTEXT_ANSWER,
            model=model_name,
            citations=[],
            cited_indices=[],
            usage=TokenUsage(),
        )
        
    llm_res = await llm.chat(
        ChatRequest(
            messages=messages,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
            stream=False,
        )
    )
    
    cited_indices = extract_cited_indices(llm_res.content, max_index=len(citations))
    verified_citations = mark_used_citations(citations, cited_indices)
    
    return RAGQueryResponse(
        query=payload.query,
        answer=llm_res.content,
        model=llm_res.model,
        citations=verified_citations,
        cited_indices=cited_indices,
        usage=llm_res.usage,
    )
    
    
async def stream_rag_events(
    messages: list[ChatMessage] | None,
    citations: list[Citation],
    llm: LLMProvider,
    payload: RAGQueryRequest,
) -> AsyncIterator[str]:
    """Stream SSE events: citations -> token deltas -> final usage & cited_indices -> [DONE]."""
    
    settings = get_settings()
    model_name = getattr(llm, "model", settings.llm_model)
    
    # 1. Send retrieved sources immediately so UI can render source cards while tokens stream
    citations_event = json.dumps(
        {"type": "citations", "citations": [c.model_dump(mode="json") for c in citations]},
        ensure_ascii=False,
    )
    yield f"data: {citations_event}\n\n"
    
    if messages is None:
        token_event = json.dumps({"type": "token", "delta": NO_CONTEXT_ANSWER}, ensure_ascii=False)
        yield f"data: {token_event}\n\n"
        usage_event = json.dumps(
            {
                "type": "usage",
                "model": model_name,
                "cited_indices": [],
                "usage": TokenUsage().model_dump(),
            },
            ensure_ascii=False,
        )
        yield f"data: {usage_event}\n\n"
        yield "data: [DONE]\n\n"
        return
    
    # 2. Stream LLM tokens
    collected: list[str] = []
    chat_req = ChatRequest(
        messages=messages,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
        stream=True,
    )
    async for token in llm.stream_chat(chat_req):
        collected.append(token)
        token_event = json.dumps({"type": "token", "delta": token}, ensure_ascii=False)
        yield f"data: {token_event}\n\n"
        
    # 3. Validate citation & compute token usage once stream finishes
    full_answer = "".join(collected)
    cited_indices = extract_cited_indices(full_answer, max_index=len(citations))
    prompt_tokens = estimate_messages_tokens(messages)
    completion_tokens = estimate_tokens(full_answer)
    usage = build_token_usage(model_name, prompt_tokens, completion_tokens)
    
    usage_event = json.dumps(
        {
            "type": "usage",
            "model": model_name,
            "cited_indices": cited_indices,
            "usage": usage.model_dump(),
        },
        ensure_ascii=False,
    )
    yield f"data: {usage_event}\n\n"
    yield "data: [DONE]\n\n"