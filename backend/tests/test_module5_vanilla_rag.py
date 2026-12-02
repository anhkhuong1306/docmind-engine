import io
import json
import uuid
from collections.abc import AsyncIterator

import pytest
from docx import Document as DocxDocument
from httpx import ASGITransport, AsyncClient
from pydantic import BaseModel
from pypdf import PdfWriter
from sqlalchemy import delete

from app.core.exceptions import AppError
from app.db.session import AsyncSessionLocal, engine
from app.embeddings import MockEmbeddingProvider, get_embedding_provider
from app.llm import get_llm_provider
from app.llm.cost import build_token_usage, estimate_messages_tokens, estimate_tokens
from app.main import app
from app.models.user import User
from app.models.workspace import Workspace
from app.rag.chunker import chunk_sections, recursive_split_text
from app.rag.parsers import MAX_UPLOAD_BYTES, ParsedSection, parse_document
from app.rag.prompts import (
    NO_CONTEXT_ANSWER,
    build_context_and_citations,
    extract_cited_indices,
    mark_used_citations,
)
from app.schemas.chat import ChatMessage, ChatRequest, ChatResponse
from app.schemas.search import SearchResultItem


class _StubCitationLLM:
    """Deterministic stub LLM that returns grounded answers with [1] and a fake [99] citations."""
    
    def __init__(self, model: str = "stub-rag-llm") -> None:
        self.model = model
        self.call_count = 0
        
    async def chat(self, request: ChatRequest) -> ChatResponse:
        self.call_count += 1
        reply = "Nhân viên chính thức được hưởng 12 ngày nghỉ phép năm [1]. (Nguồn bịa [99])."
        prompt_tokens = estimate_messages_tokens(request.messages)
        completion_tokens = estimate_tokens(reply)
        return ChatResponse(
            model=self.model,
            content=reply,
            usage=build_token_usage(self.model, prompt_tokens, completion_tokens)
        )
        
    async def stream_chat(self, request: ChatRequest) -> AsyncIterator[str]:
        self.call_count += 1
        for piece in ["Nhân viên được nghỉ", "12 ngày phép năm ", "[1]."]:
            yield piece
            
    async def generate_structured[T: BaseModel](
        self,
        messages: list[ChatMessage],
        response_model: type[T],
        temperature: float = 0.0,
    ) -> T:
        raise NotImplementedError
    
    
def test_document_parsers_supported_formats_and_errors() -> None:
    """1. Parsers handle .txt (BOM), .md headings, .docx headings, and reject invalid files."""
    
    # .txt with UTF-8 BOM
    txt_doc = parse_document("note.txt", "\ufeffXin chào DocMind!".encode())
    assert txt_doc.source_type == "text"
    assert len(txt_doc.sections) == 1
    assert txt_doc.sections[0].text == "Xin chào DocMind!"
    
    # .md with heading -> preserves `section` metadata
    md_bytes = (
        "# Chính sách HR\nGiới thiệu chung.\n\n## Nghỉ phép\nĐược nghỉ 12 ngày/năm\n"
    ).encode()
    md_doc = parse_document("policy.md", md_bytes)
    assert md_doc.source_type == "markdown"
    assert len(md_doc.sections) == 2
    assert md_doc.sections[0].metadata == {"section": "Chính sách HR"}
    assert md_doc.sections[1].metadata == {"section": "Nghỉ phép"}
    
    # .docx created in-memory with Heading + Paragraph
    docx_buf = io.BytesIO()
    word_doc = DocxDocument()
    word_doc.add_heading("Quy trình Onboarding", level=1)
    word_doc.add_paragraph("Nhân viên mới nhận laptop trong ngày đầu tiên.")
    word_doc.save(docx_buf)
    docx_parsed = parse_document("onboarding.docx", docx_buf.getvalue())
    assert docx_parsed.source_type == "docx"
    assert docx_parsed.sections[0].metadata == {"section": "Quy trình Onboarding"}
    assert "laptop" in docx_parsed.full_text
    
    # Blank/scanned PDF (valid PDF with 0 text) -> 422 DOCUMENT_EMPTY_CONTENT
    pdf_buf = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.write(pdf_buf)
    with pytest.raises(AppError) as exc_empty:
        parse_document("scanned.pdf", pdf_buf.getvalue())
    assert exc_empty.value.status_code == 422
    assert exc_empty.value.code == "DOCUMENT_EMPTY_CONTENT"
    
    # Oversized file -> 413 FILE_TOO_LARGE
    with pytest.raises(AppError) as exc_large:
        parse_document("huge.txt", b"a" * (MAX_UPLOAD_BYTES + 1))
    assert exc_large.value.status_code == 413
    assert exc_large.value.code == "FILE_TOO_LARGE"
    
    #Unsupported extension -> 415 UNSUPPORTED_FILE_TYPE
    with pytest.raises(AppError) as exc_ext:
        parse_document("malware.exe", b"MZ...")
    assert exc_ext.value.status_code == 415
    assert exc_ext.value.code == "UNSUPPORTED_FILE_TYPE"
    
    
def test_smart_recursive_chunker_perserves_sentences_and_metadata() -> None:
    """2. Recursive chunker respects sentence boundaries and keeps global_idx across sections."""
    
    text = (
        "Nhân viên chính thức có 12 ngày phép năm. "
        "Thòi gian làm việc từ thứ hai đến thứ sáu. "
        "Công ty hỗ trợ tiền ăn trưa và gửi xe hàng tháng."
    )
    chunks = recursive_split_text(text, chunk_size=75, chunk_overlap=20)
    assert len(chunks) >= 2
    assert all(len(c) <= 75 for c in chunks)
    # Ensure words are not chopped in half
    assert all("Nhân vi" not in c or "Nhân viên" in c for c in chunks)
    
    sections = [
        ParsedSection(text="Đoạn trang 1 khá dài. Câu thứ hai ô trang 1.", metadata={"page": 1}),
        ParsedSection(text="Đoạn trang 2 ngắn hơn.", metadata={"page": 2}),
    ]
    result = chunk_sections(
        sections, chunk_size=35, chunk_overlap=5, base_metadata={"department": "hr"}
    )
    assert [c.chunk_index for c in result] == list(range(len(result)))
    assert result[0].metadata == {"department": "hr", "page": 1}
    assert result[-1].metadata == {"department": "hr", "page": 2}
    
    
def test_prompt_builder_token_budget_and_citation_validation() -> None:
    """3. Context builder enforces token budget and citation parser filters hallucinated indices."""
    
    doc_id = uuid.uuid4()
    items = [
        SearchResultItem(
            chunk_id=uuid.uuid4(),
            document_id=doc_id,
            document_title="Quy chế HR",
            chunk_index=i,
            content=f"Nội dung đoạn {i} " + ("rất quan trọng " * 30),
            similarity=0.9 - i * 0.1,
            metadata={"page": i + 1}
        )
        for i in range(3)
    ]
    
    # Tight token budget -> should keep fewer than 3 chunks (but at least 1)
    context_text, citations = build_context_and_citations(items, max_context_tokens=150)
    assert 1 <= len(citations) < 3
    assert "[1] Document: Quy chế HR (Page 1)" in context_text
    
    # Extract valid unique indices in order, dropping out-of-range [99] and [0]
    cited = extract_cited_indices("Theo [2] và [1], bỏ [99], [0], nhắc lại [2].", max_index=2)
    assert cited == [2, 1]
    
    _, full_citations = build_context_and_citations(items, max_context_tokens=50000)
    marked = mark_used_citations(full_citations, [2])
    assert [c.cited for c in marked] == [False, True, False]
    
    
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


async def test_end_to_end_upload_rag_sync_stream_empty_and_rbac() -> None:
    """4. E2E on Postgres+pgvector: upload .md -> RAG sync/SSE -> empty short-circuit -> RBAC."""
    
    suffix = uuid.uuid4().hex[:8]
    email_a = f"rag_a_{suffix}@docmind.vn"
    email_b = f"rag_b_{suffix}@docmind.vn"
    slug_a = f"rag-ws-a-{suffix}"
    slug_b = f"rag-ws-b-{suffix}"
    
    stub_llm = _StubCitationLLM()
    app.dependency_overrides[get_embedding_provider] = lambda: MockEmbeddingProvider(
        dimensions=768, model="mock-embed-768"
    )
    app.dependency_overrides[get_llm_provider] = lambda: stub_llm
    
    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            headers_a, ws_a = await _register_login_and_create_workspace(
                client, email_a, slug_a, "RAG Company A"
            )
            headers_b, ws_b = await _register_login_and_create_workspace(
                client, email_b, slug_b, "RAG Company B"
            )
            
            # 1. Upload a real Markdown file to Workspace A
            md_content = (
                "# Chính sách nghỉ phép 2026\n"
                "Nhân viên chính thức được hưởng 12 ngày nghỉ phép năm có hưởng lương.\n\n"
                "## Bảo hiểm\n"
                "Công ty đóng đầy đủ BHXH và bảo hiểm sức khỏe PTI.\n"
            ).encode()
            upload_res = await client.post(
                f"/api/v1/workspaces/{ws_a}/documents/upload",
                files={"file": ("chinh_sach_hr.md", md_content, "text/markdown")},
                data={"title": "Chính sách HR 2026"},
                headers=headers_a,
            )
            assert upload_res.status_code == 201
            upload_data = upload_res.json()
            assert upload_data["title"] == "Chính sách HR 2026"
            assert upload_data["chunk_count"] >= 2
            
            # 2. Query RAG (JSON sync) -> verifies citation extraction & filtering of fake [99]
            rag_res = await client.post(
                f"/api/v1/workspaces/{ws_a}/rag/query",
                json={"query": "Nhân viên được nghỉ bao nhiêu ngày phép năm?", "top_k": 3},
                headers=headers_a,
            )
            assert rag_res.status_code == 200
            rag_data = rag_res.json()
            assert "12 ngày" in rag_data["answer"]
            assert rag_data["cited_indices"] == [1]
            assert len(rag_data["citations"]) >= 1
            assert rag_data["citations"][0]["cited"] is True
            assert rag_data["citations"][0]["document_title"] == "Chính sách HR 2026"
            assert rag_data["usage"]["total_tokens"] > 0
            
            # 3. Query RAG (SSE Streaming) -> verifies citations -> tokens -> usage -> [DONE]
            stream_res = await client.post(
                f"/api/v1/workspaces/{ws_a}/rag/query",
                json={
                    "query": "Nhân viên được nghỉ bao nhiêu ngày phép năm?",
                    "top_k": 2,
                    "stream": True,
                },
                headers=headers_a,
            )
            assert stream_res.status_code == 200
            assert "text/event-stream" in stream_res.headers["content-type"]
            
            events: list[dict] = []
            saw_done = False
            for line in stream_res.text.splitlines():
                if not line.startswith("data: "):
                    continue
                payload_str = line.removeprefix("data: ").strip()
                if payload_str == "[DONE]":
                    saw_done = True
                    continue
                events.append(json.loads(payload_str))
                
            assert saw_done is True
            assert events[0]["type"] == "citations"
            assert len(events[0]["citations"]) >= 1
            tokens = "".join(e["delta"] for e in events if e["type"] == "token")
            assert "[1]" in tokens
            usage_events = [e for e in events if e["type"] == "usage"]
            assert len(usage_events) == 1
            assert usage_events[0]["cited_indices"] == [1]
            
            # 4. Empty workspace short-circuit -> returns NO_CONTEXT_ANSWER without calling LLM
            calls_before = stub_llm.call_count
            empty_res = await client.post(
                f"/api/v1/workspaces/{ws_b}/rag/query",
                json={"query": "Chính sách nghỉ phép là gì?"},
                headers=headers_b,
            )
            assert empty_res.status_code == 200
            assert empty_res.json()["answer"] == NO_CONTEXT_ANSWER
            assert empty_res.json()["citations"] == []
            assert stub_llm.call_count == calls_before # 0 LLM calls!
            
            # 5. Multi-tenant RBAC -> User B cannot upload or query Workspace A
            forbidden_upload = await client.post(
                f"/api/v1/workspaces/{ws_a}/documents/upload",
                files={"file": ("hack.txt", b"secret", "text/plain")},
                headers=headers_b,
            )
            assert forbidden_upload.status_code == 403
            
            forbidden_rag = await client.post(
                f"/api/v1/workspaces/{ws_a}/rag/query",
                json={"query": "nghỉ phép"},
                headers=headers_b,
            )
            assert forbidden_rag.status_code == 403
    finally:
        app.dependency_overrides.clear()
        async with AsyncSessionLocal() as session:
            await session.execute(delete(Workspace).where(Workspace.slug.in_([slug_a, slug_b])))
            await session.execute(delete(User).where(User.email.in_([email_a, email_b])))
            await session.commit()
        await engine.dispose()
        
        