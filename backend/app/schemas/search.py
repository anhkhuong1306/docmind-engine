import unicodedata
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.schemas.document import DocSourceType


class DocumentIngestRequest(BaseModel):
    """Document DTO push to Workspace: chunk -> embed -> save pgvector."""
    
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    
    title: str = Field(min_length=1, max_length=255)
    source_type: DocSourceType = "markdown"
    content: str = Field(min_length=1)
    tags: list[str] = Field(default_factory=list, max_length=20)
    metadata: dict[str, Any] = Field(default_factory=dict)
    chunk_size: int = Field(default=500, ge=50, le=4000)
    chunk_overlap: int = Field(default=50, ge=0, le=500)

    @field_validator("title", "content", mode="after")
    @classmethod
    def normalize_unicode(cls, value: str) -> str:
        return unicodedata.normalize("NFC", value)
    
    @model_validator(mode="after")
    def validate_overlap(self) -> "DocumentIngestRequest":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self
    

class DocumentIngestResponse(BaseModel):
    document_id: UUID
    title: str
    chunk_count: int
    embedding_model: str
    
    
class SemanticSearchRequest(BaseModel):
    """Semantic DTO for searching in a Workspace."""
    
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=50)
    min_similarity: float = Field(default=0.0, ge=-1.0, le=1.0)
    metadata_filter: dict[str, Any] | None = None
    document_id: UUID | None = None
    
    @field_validator("query", mode="after")
    @classmethod
    def normalize_query(cls, value: str) -> str:
        return unicodedata.normalize("NFC", value)
    
    
class SearchResultItem(BaseModel):
    chunk_id: UUID
    document_id: UUID
    document_title: str
    chunk_index: int
    content: str
    similarity: float
    metadata: dict[str, Any] = Field(default_factory=dict)
    
    
class SemanticSearchResponse(BaseModel):
    query: str
    results: list[SearchResultItem]
    total: int
        
    