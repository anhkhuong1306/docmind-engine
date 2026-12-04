import json
from collections.abc import AsyncIterator
from typing import Annotated, Any
from uuid import UUID, uuid4

from fastapi import APIRouter, File, Form, UploadFile, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.api.deps import CurrentUser, DBSession, EmbeddingClient, LLMClient
from app.api.documents import _ensure_workspace_member
from app.core.exceptions import AppError
from app.llamaindex.adapters import DocMindEmbeddingAdapter, DocMindLLMAdapter
from app.llamaindex.ingestion import ingest_file_with_llamaindex
from app.llamaindex.query import build_workspace_retriever
from app.llamaindex.store import build_pg_vector_store
from app.llamaindex.workflow import (
    DocMindRAGWorkflow,
    SourcesStreamEvent,
    TokenStreamEvent,
    WorkflowRAGResult,
)
from app.schemas.rag import RAGQueryRequest

router = APIRouter(prefix="/workspaces/{workspace_id}/llamaindex", tags=["llamaindex-rag"])


class LlamaUploadResponse(BaseModel):
    document_id: str
    title: str
    source_type: str
    node_count: int
    
    
class LlamaQueryResponse(BaseModel):
    query: str
    answer: str
    sources: list[dict[str, Any]] = Field(default_factory=list)
    

def _format_sse(event_name: str, data: Any) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event_name}\ndata: {payload}\n\n"


@router.post(
    "/documents/upload",
    response_model=LlamaUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def llamaindex_upload_document(
    workspace_id: UUID,
    current_user: CurrentUser,
    db: DBSession,
    embedding_provider: EmbeddingClient,
    file: Annotated[UploadFile, File(...)],
    title: Annotated[str | None, Form()] = None,
    chunk_size: Annotated[int, Form(ge=64, le=4000)] = 512,
    chunk_overlap: Annotated[int, Form(ge=0, le=500)] = 64,
) -> LlamaUploadResponse:
    """Upload and ingest document by LlamaIndex IngestionPipeline, and PGVectorStore."""
    
    await _ensure_workspace_member(db, workspace_id, current_user.id)
    
    if chunk_overlap >= chunk_size:
        raise AppError(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            code="INVALID_CHUNK_PARAMS",
            message="chunk_overlap must be smaller than chunk_size.",
        )
        
    raw_bytes = await file.read()
    filename = file.filename or "untitled.txt"
    embed_model = DocMindEmbeddingAdapter(embedding_provider)
    vector_store = build_pg_vector_store()
    result = await ingest_file_with_llamaindex(
        filename=filename,
        raw_bytes=raw_bytes,
        workspace_id=workspace_id,
        document_id=uuid4(),
        title=title,
        embed_model=embed_model,
        vector_store=vector_store,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return LlamaUploadResponse(
        document_id=result.document_id,
        title=result.title,
        source_type=result.source_type,
        node_count=result.node_count,
    )
    
    
@router.post("/query", response_model=LlamaQueryResponse)
async def llamaindex_query(
    workspace_id: UUID,
    payload: RAGQueryRequest,
    current_user: CurrentUser,
    db: DBSession,
    embedding_provider: EmbeddingClient,
    llm: LLMClient,
) -> LlamaQueryResponse | StreamingResponse:
    """Query RAG via DocMindRAGWorkflow (supports sync JSON and SSE streaming)."""
    
    await _ensure_workspace_member(db, workspace_id, current_user.id)
    
    embed_model = DocMindEmbeddingAdapter(embedding_provider)
    llama_llm = DocMindLLMAdapter(
        llm,
        temperature=payload.temperature,
        num_output=payload.max_tokens,
    )
    vector_store = build_pg_vector_store()
    retriever = build_workspace_retriever(
        vector_store=vector_store,
        embed_model=embed_model,
        workspace_id=workspace_id,
        top_k=payload.top_k,
        document_id=payload.document_id,
    )
    workflow = DocMindRAGWorkflow(retriever=retriever, llm=llama_llm)
    
    if not payload.stream:
        result: WorkflowRAGResult = await workflow.run(
            query=payload.query,
            min_score=payload.min_similarity,
            streaming=False,
        )
        return LlamaQueryResponse(
            query=result.query,
            answer=result.answer,
            sources=result.sources,
        )
        
    async def event_stream() -> AsyncIterator[str]:
        handler = workflow.run(
            query=payload.query,
            min_score=payload.min_similarity,
            streaming=True,
        )
        async for event in handler.stream_events():
            if isinstance(event, SourcesStreamEvent):
                yield _format_sse("sources", event.sources)
            elif isinstance(event, TokenStreamEvent):
                yield _format_sse("token", {"delta": event.delta})

        final: WorkflowRAGResult = await handler
        yield _format_sse("done", {"answer": final.answer, "sources": final.sources})
                
    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
    