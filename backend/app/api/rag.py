from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, File, Form, UploadFile, status
from fastapi.responses import StreamingResponse

from app.api.deps import CurrentUser, DBSession, EmbeddingClient, LLMClient
from app.api.documents import _ensure_workspace_member
from app.core.exceptions import AppError
from app.schemas.rag import RAGQueryRequest, RAGQueryResponse
from app.schemas.search import DocumentIngestResponse
from app.services.rag_service import (
    ingest_uploaded_file,
    prepare_rag_context,
    query_rag,
    stream_rag_events,
)

router = APIRouter(prefix="/workspaces/{workspace_id}", tags=["rag"])


@router.post(
    "/documents/upload",
    response_model=DocumentIngestResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    workspace_id: UUID,
    current_user: CurrentUser,
    db: DBSession,
    embedding_provider: EmbeddingClient,
    file: Annotated[UploadFile, File(...)],
    title: Annotated[str | None, Form()] = None,
    chunk_size: Annotated[int, Form(ge=50, le=4000)] = 500,
    chunk_overlap: Annotated[int, Form(ge=0, le=500)] = 50,
) -> DocumentIngestResponse:
    """Upload a real file (.txt, .md, .pdf, .docx), parse, chunk, and embed into pgvector."""
    
    await _ensure_workspace_member(db, workspace_id, current_user.id)
    
    if chunk_overlap >= chunk_size:
        raise AppError(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            code="INVALID_CHUNK_PARAMS",
            message="chunk_overlap must be smaller than chunk_sizes.",
        )
        
    raw_bytes = await file.read()
    filename = file.filename or "untitled.txt"
    return await ingest_uploaded_file(
        db,
        embedding_provider,
        workspace_id,
        filename,
        raw_bytes,
        title=title,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    

@router.post("/rag/query", response_model=RAGQueryResponse)
async def rag_query(
    workspace_id: UUID,
    payload: RAGQueryRequest,
    current_user: CurrentUser,
    db: DBSession,
    embedding_provider: EmbeddingClient,
    llm: LLMClient,
) -> RAGQueryResponse | StreamingResponse:
    """End-to-end Vanilla RAG query supporting both JSON and SSE streaming response."""
    
    await _ensure_workspace_member(db, workspace_id, current_user.id)
    
    if not payload.stream:
        return await query_rag(db, embedding_provider, llm, workspace_id, payload)
    
    # Retrieve from Postgres BEFORE opening SSE stream to DB work finishes in miliseconds
    messages, citations = await prepare_rag_context(db, embedding_provider, workspace_id, payload)
    return StreamingResponse(
        stream_rag_events(messages, citations, llm, payload),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )