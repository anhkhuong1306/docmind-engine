import unicodedata
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.chat import TokenUsage


class RAGQueryRequest(BaseModel):
    """Request DTO for querying DocMind RAG over a workspace's documents."""
    
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    min_similarity: float = Field(default=0.0, ge=-1.0, le=1.0)
    metadata_filter: dict[str, Any] | None = None
    document_id: UUID | None = None
    max_context_tokens: int = Field(default=3000, ge=200, le=16000)
    temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    max_tokens: int = Field(default=1024, ge=64, le=4096)
    stream: bool = False
    
    @field_validator("query", mode="after")
    @classmethod
    def normalize_query(cls, value: str) -> str:
        return unicodedata.normalize("NFC", value)
    
    
class Citation(BaseModel):
    """Structured source reference mapped to [index] markers in the LLM answer."""
    
    index: int = Field(ge=1)
    chunk_id: UUID
    document_id: UUID
    document_title: str
    chunk_index:int
    similarity: float
    snippet: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    cited: bool = False
    
    
class RAGQueryResponse(BaseModel):
    """End-to-end RAG response containing grounded answer, verified citation, and token usage."""
    
    query: str
    answer: str
    model: str
    citations: list[Citation] = Field(default_factory=list)
    cited_indices: list[int] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    