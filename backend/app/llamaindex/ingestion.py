import asyncio
from dataclasses import dataclass
from uuid import UUID

from llama_index.core import Document
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode
from llama_index.core.vector_stores.types import BasePydanticVectorStore

from app.rag.parsers import ParsedDocument, parse_document

# Metadata used for filtering/tracing; excluded from embedding and LLM text.
EXCLUDED_META_KEYS = ["workspace_id", "document_id", "source_type"]


@dataclass(frozen=True, slots=True)
class LlamaIngestionResult:
    """The result after running LlamaIndex IngestionPipeline."""
    
    document_id: str
    title: str
    source_type: str
    node_count: int
    nodes: list[BaseNode]
    
    
def parsed_document_to_llama_docs(
    parsed: ParsedDocument,
    *,
    workspace_id: UUID,
    document_id: UUID,
    title: str,
) -> list[Document]:
    """Change ParsedDocument to list[Document] of LlamaIndex with multi-tenant metadata."""
        
    docs: list[Document] = []
    for section in parsed.sections:
        metadata = {
            **section.metadata,
            "workspace_id": str(workspace_id),
            "document_id": str(document_id),
            "title": title,
            "source_type": parsed.source_type,
        }
        docs.append(
            Document(
                text=section.text,
                metadata=metadata,
                excluded_llm_metadata_keys=list(EXCLUDED_META_KEYS),
                excluded_embed_metadata_keys=list(EXCLUDED_META_KEYS),
            )
        )
    return docs
    
    
def build_ingestion_pipeline(
    embed_model: BaseEmbedding,
    vector_store: BasePydanticVectorStore | None = None,
    *,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> IngestionPipeline:
    """Init IngestionPipeline: SentenceSplitter + Embedder (+ optional PGVectorStore)."""
    
    splitter = SentenceSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return IngestionPipeline(
        transformations=[splitter, embed_model],
        vector_store=vector_store,
    )
    
    
async def ingest_file_with_llamaindex(
    *,
    filename: str,
    raw_bytes: bytes,
    workspace_id: UUID,
    document_id: UUID,
    title: str | None,
    embed_model: BaseEmbedding,
    vector_store: BasePydanticVectorStore | None = None,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> LlamaIngestionResult:
    """End-to-end ingestion: Parse file (non-blocking) -> Documents -> IngestionPipeline.arun()."""

    parsed = await asyncio.to_thread(parse_document, filename, raw_bytes)
    doc_title = (title or "").strip() or filename

    llama_docs = parsed_document_to_llama_docs(
        parsed,
        workspace_id=workspace_id,
        document_id=document_id,
        title=doc_title,
    )
    pipeline = build_ingestion_pipeline(
        embed_model=embed_model,
        vector_store=vector_store,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    nodes = list(await pipeline.arun(documents=llama_docs))

    return LlamaIngestionResult(
        document_id=str(document_id),
        title=doc_title,
        source_type=parsed.source_type,
        node_count=len(nodes),
        nodes=nodes,
    )
