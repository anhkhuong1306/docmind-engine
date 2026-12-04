from app.api.workspace import router as workspace_router
from fastapi import FastAPI

from app.api.auth import router as auth_router
from app.core.config import get_settings
from app.core.exceptions import register_exception_handlers
from app.api.chat import router as chat_router
from app.api.documents import router as documents_router
from app.api.rag import router as rag_router
from app.api.rag_llamaindex import router as llamaindex_router

settings = get_settings()
app = FastAPI(title="DocMind API", version="0.1.0")

register_exception_handlers(app)
app.include_router(auth_router, prefix="/api/v1")
app.include_router(workspace_router, prefix="/api/v1")
app.include_router(chat_router, prefix="/api/v1")
app.include_router(documents_router, prefix="/api/v1")
app.include_router(rag_router, prefix="/api/v1")
app.include_router(llamaindex_router, prefix="/api/v1")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "env": settings.app_env}
