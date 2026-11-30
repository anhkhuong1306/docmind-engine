import json
import math
import uuid

import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete, text

from app.core.exceptions import AppError
from app.db.session import AsyncSessionLocal, engine
from app.embeddings import (
    MockEmbeddingProvider,
    OpenAICompatibleEmbeddingProvider,
    get_embedding_provider,
)
from app.main import app
from app.models.user import User
from app.models.workspace import Workspace


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b)


async def test_mock_embedding_provider_deterministic_and_semantic_ranking() -> None:
    """1. MockEmbeddingProvider produces deterministic L2-normalized vectors with meaningful overlap."""
    provider = MockEmbeddingProvider(dimensions=768, model="mock-embed-768")
    assert provider.dimensions == 768
    assert await provider.embed_texts([]) == []

    q_vec = await provider.embed_query("chính sách nghỉ phép năm")
    q_vec_again = await provider.embed_query("chính sách nghỉ phép năm")
    assert len(q_vec) == 768
    assert q_vec == q_vec_again
    assert math.sqrt(sum(v * v for v in q_vec)) == pytest.approx(1.0, abs=1e-6)

    hr_vec, it_vec = await provider.embed_texts(
        [
            "Quy định về chính sách nghỉ phép năm cho nhân viên chính thức.",
            "Hướng dẫn cấu hình Docker và PostgreSQL trên máy chủ Linux.",
        ]
    )
    assert _cosine_similarity(q_vec, hr_vec) > _cosine_similarity(q_vec, it_vec)


async def test_openai_compat_embedding_batching_ordering_and_retry() -> None:
    """2. OpenAICompatibleEmbeddingProvider handles batching, 429 retry, and out-of-order index sorting."""
    call_count = 0
    seen_batches: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        assert request.url.path.endswith("/embeddings")

        if call_count == 1:
            return httpx.Response(429, json={"error": "rate_limited"})

        payload = json.loads(request.content.decode("utf-8"))
        assert payload["dimensions"] == 4
        batch: list[str] = payload["input"]
        seen_batches.append(batch)

        # Return items intentionally reversed to verify sorting by `index`
        items = [
            {"index": idx, "embedding": [float(len(txt)), float(idx), 0.5, 1.0]}
            for idx, txt in enumerate(batch)
        ]
        items.reverse()
        return httpx.Response(200, json={"data": items})

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenAICompatibleEmbeddingProvider(
        base_url="http://litellm:4000/v1",
        api_key="test-key",
        model="gemini-embedding-001",
        dimensions=4,
        batch_size=2,
        max_retries=2,
        retry_base_delay=0.01,
        http_client=mock_client,
    )

    vectors = await provider.embed_texts(["a", "bb", "ccc"])
    await mock_client.aclose()

    # 1 failed (429) + 1 succeeded for batch 1 + 1 succeeded for batch 2 = 3 calls
    assert call_count == 3
    assert seen_batches == [["a", "bb"], ["ccc"]]
    assert vectors == [
        [1.0, 0.0, 0.5, 1.0],
        [2.0, 1.0, 0.5, 1.0],
        [3.0, 0.0, 0.5, 1.0],
    ]


async def test_openai_compat_embedding_dimension_mismatch_raises() -> None:
    """3. Raise AppError(EMBEDDING_DIMENSION_MISMATCH) if provider returns wrong vector length."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"data": [{"index": 0, "embedding": [0.1, 0.2, 0.3]}]},
        )

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenAICompatibleEmbeddingProvider(
        base_url="http://litellm:4000/v1",
        api_key="test-key",
        model="gemini-embedding-001",
        dimensions=4,
        http_client=mock_client,
    )

    with pytest.raises(AppError) as exc_info:
        await provider.embed_query("test")

    await mock_client.aclose()
    assert exc_info.value.code == "EMBEDDING_DIMENSION_MISMATCH"


async def test_pgvector_hnsw_and_gin_indexes_exist() -> None:
    """4. Verify HNSW cosine index and JSONB GIN index exist on chunks table in Postgres."""
    try:
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                text(
                    "SELECT indexname, indexdef FROM pg_indexes "
                    "WHERE tablename = 'chunks'"
                )
            )
            indexes = {row[0]: row[1] for row in result.all()}

        assert "ix_chunks_embedding_hnsw" in indexes
        assert "USING hnsw" in indexes["ix_chunks_embedding_hnsw"]
        assert "vector_cosine_ops" in indexes["ix_chunks_embedding_hnsw"]

        assert "ix_chunks_metadata_gin" in indexes
        assert "USING gin" in indexes["ix_chunks_metadata_gin"]
        assert "jsonb_path_ops" in indexes["ix_chunks_metadata_gin"]
    finally:
        await engine.dispose()


async def _register_login_and_create_workspace(
    client: AsyncClient, email: str, slug: str, name: str
) -> tuple[dict[str, str], str]:
    reg_res = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "StrongPassword123!", "full_name": name},
    )
    assert reg_res.status_code == 201

    login_res = await client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": "StrongPassword123!"},
    )
    assert login_res.status_code == 200
    headers = {"Authorization": f"Bearer {login_res.json()['access_token']}"}

    ws_res = await client.post(
        "/api/v1/workspaces",
        json={"name": name, "slug": slug},
        headers=headers,
    )
    assert ws_res.status_code == 201
    return headers, ws_res.json()["id"]


async def test_ingest_semantic_search_multi_tenant_and_metadata_filter() -> None:
    """5. End-to-end integration test on Postgres + pgvector: ingest, search, isolation, metadata filter, RBAC."""
    suffix = uuid.uuid4().hex[:8]
    email_a = f"tenant_a_{suffix}@docmind.vn"
    email_b = f"tenant_b_{suffix}@docmind.vn"
    slug_a = f"ws-a-{suffix}"
    slug_b = f"ws-b-{suffix}"

    app.dependency_overrides[get_embedding_provider] = lambda: MockEmbeddingProvider(
        dimensions=768, model="mock-embed-768"
    )

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            headers_a, ws_a = await _register_login_and_create_workspace(
                client, email_a, slug_a, "Company A"
            )
            headers_b, ws_b = await _register_login_and_create_workspace(
                client, email_b, slug_b, "Company B"
            )

            # Ingest 2 documents into Workspace A (HR & IT)
            hr_ingest = await client.post(
                f"/api/v1/workspaces/{ws_a}/documents",
                json={
                    "title": "Chính sách Nhân sự 2026",
                    "content": (
                        "Nhân viên chính thức có 12 ngày nghỉ phép năm có hưởng lương. "
                        "Khi xin nghỉ ốm cần nộp giấy xác nhận của bệnh viện cho phòng nhân sự."
                    ),
                    "tags": ["hr", "policy"],
                    "metadata": {"department": "hr", "year": 2026},
                },
                headers=headers_a,
            )
            assert hr_ingest.status_code == 201
            hr_data = hr_ingest.json()
            assert hr_data["chunk_count"] >= 1
            assert hr_data["embedding_model"] == "mock-embed-768"

            it_ingest = await client.post(
                f"/api/v1/workspaces/{ws_a}/documents",
                json={
                    "title": "Hướng dẫn IT & VPN",
                    "content": (
                        "Để truy cập hệ thống nội bộ từ xa, nhân viên cài đặt WireGuard VPN "
                        "và bật xác thực hai lớp 2FA trên tài khoản công ty."
                    ),
                    "tags": ["it", "security"],
                    "metadata": {"department": "it", "year": 2026},
                },
                headers=headers_a,
            )
            assert it_ingest.status_code == 201

            # Ingest a secret HR document into Workspace B with identical keywords
            b_ingest = await client.post(
                f"/api/v1/workspaces/{ws_b}/documents",
                json={
                    "title": "Bí mật lương thưởng Company B",
                    "content": (
                        "Chính sách nghỉ phép năm bí mật của Company B là 30 ngày mỗi năm."
                    ),
                    "metadata": {"department": "hr", "secret": True},
                },
                headers=headers_b,
            )
            assert b_ingest.status_code == 201
            b_doc_id = b_ingest.json()["document_id"]

            # 5a. Semantic search in Workspace A -> HR doc ranks #1, NEVER leaks Workspace B
            search_res = await client.post(
                f"/api/v1/workspaces/{ws_a}/search",
                json={"query": "chính sách nghỉ phép năm của nhân viên", "top_k": 5},
                headers=headers_a,
            )
            assert search_res.status_code == 200
            search_data = search_res.json()
            assert search_data["total"] == 2
            assert search_data["results"][0]["document_title"] == "Chính sách Nhân sự 2026"
            assert (
                search_data["results"][0]["similarity"]
                > search_data["results"][1]["similarity"]
            )
            assert all(item["document_id"] != b_doc_id for item in search_data["results"])

            # 5b. Metadata filter (JSONB @>) -> only IT department chunks
            it_filter_res = await client.post(
                f"/api/v1/workspaces/{ws_a}/search",
                json={
                    "query": "nghỉ phép năm",
                    "top_k": 5,
                    "metadata_filter": {"department": "it"},
                },
                headers=headers_a,
            )
            assert it_filter_res.status_code == 200
            it_items = it_filter_res.json()["results"]
            assert len(it_items) == 1
            assert it_items[0]["metadata"]["department"] == "it"
            assert it_items[0]["document_title"] == "Hướng dẫn IT & VPN"

            # 5c. RBAC / IDOR check -> User B cannot search Workspace A (403)
            idor_res = await client.post(
                f"/api/v1/workspaces/{ws_a}/search",
                json={"query": "nghỉ phép năm"},
                headers=headers_b,
            )
            assert idor_res.status_code == 403
            assert idor_res.json()["error"]["code"] == "WORKSPACE_ACCESS_DENIED"
    finally:
        app.dependency_overrides.clear()
        async with AsyncSessionLocal() as session:
            await session.execute(
                delete(Workspace).where(Workspace.slug.in_([slug_a, slug_b]))
            )
            await session.execute(
                delete(User).where(User.email.in_([email_a, email_b]))
            )
            await session.commit()
        await engine.dispose()
