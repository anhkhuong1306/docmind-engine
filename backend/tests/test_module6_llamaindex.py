from typing import Any
from uuid import uuid4

import pytest
from llama_index.core.bridge.pydantic import PrivateAttr
from llama_index.core.schema import BaseNode, MetadataMode
from llama_index.core.vector_stores import SimpleVectorStore
from llama_index.core.vector_stores.types import VectorStoreQuery, VectorStoreQueryResult

from app.embeddings.mock import MockEmbeddingProvider
from app.llamaindex.adapters import DocMindEmbeddingAdapter, DocMindLLMAdapter
from app.llamaindex.ingestion import (
    EXCLUDED_META_KEYS,
    ingest_file_with_llamaindex,
)
from app.llamaindex.query import (
    build_query_engine,
    build_workspace_filters,
    build_workspace_retriever,
)
from app.llamaindex.store import to_sync_postgres_url
from app.llamaindex.workflow import (
    DocMindRAGWorkflow,
    SourcesStreamEvent,
    TokenStreamEvent,
    WorkflowRAGResult,
)
from app.llm.mock import MockLLMProvider
from app.rag.prompts import NO_CONTEXT_ANSWER


class _InMemoryTextVectorStore(SimpleVectorStore):
    """In-memory VectorStore with stores_text=True (mimics PGVectorStore for offline tests)."""

    stores_text: bool = True
    _nodes_by_id: dict[str, BaseNode] = PrivateAttr(default_factory=dict)

    def add(self, nodes: list[BaseNode], **add_kwargs: Any) -> list[str]:
        ids = super().add(nodes, **add_kwargs)
        for node in nodes:
            self._nodes_by_id[node.node_id] = node
        return ids

    def query(self, query: VectorStoreQuery, **kwargs: Any) -> VectorStoreQueryResult:
        if query.node_ids is not None and len(query.node_ids) == 0:
            query.node_ids = None
        res = super().query(query, **kwargs)
        if res.ids:
            res.nodes = [self._nodes_by_id[nid] for nid in res.ids if nid in self._nodes_by_id]
        return res


# ---------------------------------------------------------------------------
# 1. Adapters: DocMindEmbeddingAdapter & DocMindLLMAdapter
# ---------------------------------------------------------------------------


async def test_embedding_adapter_async_and_fail_fast_sync() -> None:
    adapter = DocMindEmbeddingAdapter(MockEmbeddingProvider(dimensions=768))

    query_vec = await adapter.aget_query_embedding("chính sách nghỉ phép năm")
    assert len(query_vec) == 768

    batch_vecs = await adapter.aget_text_embedding_batch(
        ["Nhân viên có 12 ngày phép năm.", "Thử việc 2 tháng hưởng 85% lương."]
    )
    assert len(batch_vecs) == 2
    assert all(len(v) == 768 for v in batch_vecs)
    assert await adapter._aget_text_embeddings([]) == []

    with pytest.raises(NotImplementedError):
        adapter.get_query_embedding("sync should fail fast")

    with pytest.raises(NotImplementedError):
        adapter.get_text_embedding("sync should fail fast")


async def test_llm_adapter_acomplete_and_astream_complete() -> None:
    adapter = DocMindLLMAdapter(MockLLMProvider(), model_name="mock-model")

    res = await adapter.acomplete("Quy trình nghỉ phép như thế nào?")
    assert "[Mock DocMind]" in res.text

    stream = await adapter.astream_complete("Quy trình nghỉ phép")
    deltas: list[str] = []
    last_text = ""
    async for chunk in stream:
        deltas.append(chunk.delta or "")
        last_text = chunk.text

    assert "".join(deltas) == last_text
    assert "[Mock DocMind]" in last_text

    with pytest.raises(NotImplementedError):
        adapter.complete("sync should fail fast")


# ---------------------------------------------------------------------------
# 2. Store URL conversion
# ---------------------------------------------------------------------------


def test_to_sync_postgres_url() -> None:
    assert (
        to_sync_postgres_url("postgresql+asyncpg://user:pass@localhost:5432/docmind")
        == "postgresql+psycopg2://user:pass@localhost:5432/docmind"
    )
    assert (
        to_sync_postgres_url("postgresql://user:pass@localhost:5432/docmind")
        == "postgresql+psycopg2://user:pass@localhost:5432/docmind"
    )
    assert (
        to_sync_postgres_url("postgresql+psycopg2://user:pass@localhost:5432/docmind")
        == "postgresql+psycopg2://user:pass@localhost:5432/docmind"
    )


# ---------------------------------------------------------------------------
# 3. IngestionPipeline + EXCLUDED_META_KEYS
# ---------------------------------------------------------------------------


async def test_ingestion_pipeline_splits_embeds_and_excludes_uuids() -> None:
    embed_model = DocMindEmbeddingAdapter(MockEmbeddingProvider(dimensions=768))
    ws_id = uuid4()
    doc_id = uuid4()

    md_content = (
        "# Chính sách nghỉ phép\n"
        "Nhân viên chính thức được hưởng 12 ngày phép năm có lương.\n\n"
        "# Chính sách làm việc từ xa\n"
        "Nhân viên được phép làm việc từ xa tối đa 2 ngày mỗi tuần.\n"
    ).encode()

    result = await ingest_file_with_llamaindex(
        filename="hr_policy.md",
        raw_bytes=md_content,
        workspace_id=ws_id,
        document_id=doc_id,
        title="Nội quy nhân sự",
        embed_model=embed_model,
        vector_store=None,
    )

    assert result.document_id == str(doc_id)
    assert result.source_type == "markdown"
    assert result.node_count >= 2

    for node in result.nodes:
        assert node.embedding is not None
        assert len(node.embedding) == 768
        assert node.metadata["workspace_id"] == str(ws_id)
        assert node.metadata["document_id"] == str(doc_id)
        assert node.metadata["title"] == "Nội quy nhân sự"

        # UUID metadata must NOT pollute embedding or LLM text
        embed_text = node.get_content(metadata_mode=MetadataMode.EMBED)
        llm_text = node.get_content(metadata_mode=MetadataMode.LLM)
        for key in EXCLUDED_META_KEYS:
            assert key not in embed_text
            assert key not in llm_text
        assert str(ws_id) not in embed_text
        assert "Nội quy nhân sự" in embed_text


# ---------------------------------------------------------------------------
# 4. Multi-tenant Isolation (MetadataFilters chống IDOR)
# ---------------------------------------------------------------------------


async def test_multi_tenant_workspace_isolation() -> None:
    embed_model = DocMindEmbeddingAdapter(MockEmbeddingProvider(dimensions=768))
    vector_store = _InMemoryTextVectorStore()

    ws_a = uuid4()
    ws_b = uuid4()

    await ingest_file_with_llamaindex(
        filename="alpha.txt",
        raw_bytes="Bí mật dự án Alpha: thưởng Tết 3 tháng lương.".encode(),
        workspace_id=ws_a,
        document_id=uuid4(),
        title="Tài liệu Alpha",
        embed_model=embed_model,
        vector_store=vector_store,
    )
    await ingest_file_with_llamaindex(
        filename="beta.txt",
        raw_bytes="Bí mật dự án Beta: thưởng Tết 5 tháng lương.".encode(),
        workspace_id=ws_b,
        document_id=uuid4(),
        title="Tài liệu Beta",
        embed_model=embed_model,
        vector_store=vector_store,
    )

    filters_a = build_workspace_filters(ws_a)
    assert len(filters_a.filters) == 1
    assert filters_a.filters[0].key == "workspace_id"
    assert filters_a.filters[0].value == str(ws_a)

    retriever_a = build_workspace_retriever(
        vector_store=vector_store,
        embed_model=embed_model,
        workspace_id=ws_a,
        top_k=5,
    )
    nodes = await retriever_a.aretrieve("thưởng Tết bao nhiêu tháng lương")

    assert len(nodes) >= 1
    assert all(n.node.metadata["workspace_id"] == str(ws_a) for n in nodes)
    assert all("Beta" not in n.node.get_content() for n in nodes)


# ---------------------------------------------------------------------------
# 5. RetrieverQueryEngine end-to-end
# ---------------------------------------------------------------------------


async def test_retriever_query_engine_end_to_end() -> None:
    embed_model = DocMindEmbeddingAdapter(MockEmbeddingProvider(dimensions=768))
    llm = DocMindLLMAdapter(MockLLMProvider())
    vector_store = _InMemoryTextVectorStore()
    ws_id = uuid4()

    await ingest_file_with_llamaindex(
        filename="onboarding.txt",
        raw_bytes="Quy trình onboarding gồm 3 bước: nhận laptop, cài VPN, gặp mentor.".encode(),
        workspace_id=ws_id,
        document_id=uuid4(),
        title="Hướng dẫn Onboarding",
        embed_model=embed_model,
        vector_store=vector_store,
    )

    retriever = build_workspace_retriever(
        vector_store=vector_store,
        embed_model=embed_model,
        workspace_id=ws_id,
        top_k=3,
    )
    engine = build_query_engine(retriever=retriever, llm=llm, min_score=0.0, streaming=False)

    response = await engine.aquery("Quy trình onboarding gồm mấy bước?")
    assert "[Mock DocMind]" in str(response)
    assert len(response.source_nodes) >= 1


# ---------------------------------------------------------------------------
# 6. DocMindRAGWorkflow: Sync, Streaming & 0đ Short-Circuit
# ---------------------------------------------------------------------------


class _CountingMockLLM(MockLLMProvider):
    """Spy subclass to verify LLM is never called on empty-context short-circuit."""

    def __init__(self) -> None:
        super().__init__()
        self.call_count = 0

    async def chat(self, request):  # type: ignore[override]
        self.call_count += 1
        return await super().chat(request)


async def test_workflow_short_circuit_zero_llm_cost() -> None:
    embed_model = DocMindEmbeddingAdapter(MockEmbeddingProvider(dimensions=768))
    counting_llm = _CountingMockLLM()
    llm = DocMindLLMAdapter(counting_llm)
    vector_store = _InMemoryTextVectorStore()
    ws_id = uuid4()

    await ingest_file_with_llamaindex(
        filename="policy.txt",
        raw_bytes="Chính sách bảo hiểm y tế cho nhân viên chính thức.".encode(),
        workspace_id=ws_id,
        document_id=uuid4(),
        title="Bảo hiểm",
        embed_model=embed_model,
        vector_store=vector_store,
    )

    retriever = build_workspace_retriever(
        vector_store=vector_store,
        embed_model=embed_model,
        workspace_id=ws_id,
        top_k=3,
    )
    workflow = DocMindRAGWorkflow(retriever=retriever, llm=llm)

    result: WorkflowRAGResult = await workflow.run(
        query="Thời tiết sao Hỏa hôm nay thế nào?",
        min_score=0.99,
        streaming=False,
    )

    assert result.answer == NO_CONTEXT_ANSWER
    assert result.sources == []
    assert counting_llm.call_count == 0


async def test_workflow_sync_and_streaming() -> None:
    embed_model = DocMindEmbeddingAdapter(MockEmbeddingProvider(dimensions=768))
    llm = DocMindLLMAdapter(MockLLMProvider())
    vector_store = _InMemoryTextVectorStore()
    ws_id = uuid4()

    await ingest_file_with_llamaindex(
        filename="leave.txt",
        raw_bytes="Nghỉ phép năm: mỗi nhân viên có 12 ngày phép có lương mỗi năm.".encode(),
        workspace_id=ws_id,
        document_id=uuid4(),
        title="Nghỉ phép",
        embed_model=embed_model,
        vector_store=vector_store,
    )

    retriever = build_workspace_retriever(
        vector_store=vector_store,
        embed_model=embed_model,
        workspace_id=ws_id,
        top_k=3,
    )
    workflow = DocMindRAGWorkflow(retriever=retriever, llm=llm)

    # Sync mode
    sync_res: WorkflowRAGResult = await workflow.run(
        query="Mỗi nhân viên có mấy ngày phép năm?",
        min_score=0.0,
        streaming=False,
    )
    assert "[Mock DocMind]" in sync_res.answer
    assert len(sync_res.sources) == 1
    assert sync_res.sources[0]["title"] == "Nghỉ phép"

    # Streaming mode
    handler = workflow.run(
        query="Mỗi nhân viên có mấy ngày phép năm?",
        min_score=0.0,
        streaming=True,
    )
    seen_sources: list[dict] = []
    streamed_tokens: list[str] = []
    async for event in handler.stream_events():
        if isinstance(event, SourcesStreamEvent):
            seen_sources = event.sources
        elif isinstance(event, TokenStreamEvent):
            streamed_tokens.append(event.delta)

    final_res: WorkflowRAGResult = await handler
    assert len(seen_sources) == 1
    assert len(streamed_tokens) > 0
    assert "".join(streamed_tokens) == final_res.answer
