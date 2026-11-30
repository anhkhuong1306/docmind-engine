from uuid import UUID

from fastapi import APIRouter, status
from sqlalchemy import select

from app.api.deps import CurrentUser, DBSession, EmbeddingClient
from app.core.exceptions import AppError
from app.models.workspace_member import WorkspaceMember
from app.schemas.search import (
    DocumentIngestRequest,
    DocumentIngestResponse,
    SemanticSearchRequest,
    SemanticSearchResponse,
)
from app.services.vector_search import ingest_document, search_similar_chunks

router = APIRouter(prefix="/workspaces/{workspace_id}", tags=["documents-search"])


async def _ensure_workspace_member(
    db: DBSession, workspace_id: UUID, user_id: UUID
) -> None:
    """Prevent IDOR vulnerabilities: only members of a workspace can load and search documents."""
    
    stmt = select(WorkspaceMember).where(
        WorkspaceMember.workspace_id == workspace_id,
        WorkspaceMember.user_id == user_id,
    )
    result = await db.execute(stmt)
    if result.scalar_one_or_none() is None:
        raise AppError(
            status_code=status.HTTP_403_FORBIDDEN,
            code="WORKSPACE_ACCESS_DENIED",
            message="You do not have access to this workspace.",
        )
        

@router.post(
    "/documents",
    response_model=DocumentIngestResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_and_embed_document(
    workspace_id: UUID,
    payload: DocumentIngestRequest,
    current_user: CurrentUser,
    db: DBSession,
    embedding_provider: EmbeddingClient,
) -> DocumentIngestResponse:
    await _ensure_workspace_member(db, workspace_id, current_user.id)
    return await ingest_document(db, embedding_provider, workspace_id, payload)


@router.post("/search", response_model=SemanticSearchResponse)
async def semantic_search(
    workspace_id: UUID,
    payload: SemanticSearchRequest,
    current_user: CurrentUser,
    db: DBSession,
    embedding_provider: EmbeddingClient,
) -> SemanticSearchResponse:
    await _ensure_workspace_member(db, workspace_id, current_user.id)
    return await search_similar_chunks(db, embedding_provider, workspace_id, payload)
