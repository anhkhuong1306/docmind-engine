import json
import uuid
from datetime import UTC, datetime

import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import BaseModel

from app.api.deps import get_current_user
from app.llm import (
    MockLLMProvider,
    OpenAICompatibleProvider,
    build_token_usage,
    calculate_cost_usd,
    estimate_tokens,
    get_llm_provider,
)
from app.main import app
from app.models.user import User
from app.schemas.chat import (
    ChatMessage,
    ChatRequest,
    ChatRole,
    ToolDefinition,
    ToolFunctionDefinition,
)


class ExtractedInvoice(BaseModel):
    """Schema sample for testing Structured Output."""
    
    vendor: str
    total_vnd: int
    
    
def test_token_and_cost_calculation() -> None:
    """1. Test the function that estimates tokens and cost in USD."""
    
    vn_text = "Xin chào DocMind, trợ lý tri thức thông minh cho doanh nghiệp!"
    tokens = estimate_tokens(vn_text)
    assert tokens > 10
    assert estimate_tokens("  ") == 0
    
    cost = calculate_cost_usd("gemini/gemini-2.5-flash", prompt_tokens=100_000, completion_tokens=50_000)
    assert cost == pytest.approx(0.045)
    
    usage = build_token_usage("ollama-local", prompt_tokens=500, completion_tokens=200)
    assert usage.total_tokens == 700
    assert usage.estimated_cost_usd == 0.0
    
    
async def test_openai_compat_retry_on_429_and_tool_calling() -> None:
    """2. Test exponential backoff retry when a 429 error occurs and Tool Calling is parsed."""
    
    attempts = 0
    
    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(429, json={"error": "Rate limit exceeded"})
        return httpx.Response(
            200,
            json={
                "model": "claude-sonnet",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_123",
                                    "type": "function",
                                    "function": {
                                        "name": "lookup_order",
                                        "arguments": '{"order_id": "OR-999"}'
                                    }
                                }
                            ]
                        }
                    }
                ],
                "usage": {"prompt_tokens": 25, "completion_tokens": 15},
            },
        )
        
    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenAICompatibleProvider(
        base_url="http://litellm:4000/v1",
        api_key="test_key",
        model="claude-sonnet",
        max_retries=3,
        retry_base_delay=0.01,
        http_client=mock_client,
    )
    
    req = ChatRequest(
        messages=[ChatMessage(role=ChatRole.USER, content="Checking the order OR-999")],
        tools=[
            ToolDefinition(
                function=ToolFunctionDefinition(
                    name="lookup_order",
                    description="Look up order status",
                )
            )
        ]
    )
    res = await provider.chat(req)
    await mock_client.aclose()
    
    assert attempts == 3
    assert res.model == "claude-sonnet"
    assert res.tool_calls is not None
    assert res.tool_calls[0].function.name == "lookup_order"
    assert res.usage.total_tokens == 40
    assert res.usage.estimated_cost_usd > 0
    

async def test_openai_compat_structured_output_and_sse_stream() -> None:
    """3. Checking the Structured Output (JSON Schema) and SSE Stream Parser at the HTTP layer."""
    
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        if payload.get("stream"):
            sse_body = (
                'data: {"choices": [{"delta": {"content": "Chào "}}]}\n\n'
                'data: {"choices": [{"delta": {"content": "Bạn!"}}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(
                200,
                content=sse_body.encode("utf-8"),
                headers={"Content-Type": "text/event-stream"},
            )
            
        assert payload["response_format"]["type"] == "json_schema"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '{"vendor": "FPT Cloud", "total_vnd": 1500000}'
                        }
                    }
                ]
            },
        )
        
    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenAICompatibleProvider(
        base_url="http://litellm:4000/v1",
        api_key="test_key",
        model="gemini-2.5-flash",
        http_client=mock_client,
    )
    
    # 3a. Structured Output valid
    invoice = await provider.generate_structured(
        messages=[ChatMessage(role=ChatRole.USER, content="The invoice of FPT Cloud 1.500.000")],
        response_model=ExtractedInvoice,
    )
    assert invoice.vendor == "FPT Cloud"
    assert invoice.total_vnd == 1_500_000
    
    # 3b. SSE Stream
    req = ChatRequest(messages=[ChatMessage(role=ChatRole.USER, content="Hi")], stream=True)
    chunks = [token async for token in provider.stream_chat(req)]
    await mock_client.aclose()
    assert "".join(chunks) == "Chào Bạn!"
    
    
async def test_chat_endpoint_sync_and_streaming_sse() -> None:
    """4. Checking the endpoint /api/v1/chat in the JSON and SSE Streaming modes."""
    
    fake_user = User(
        id=uuid.uuid4(),
        email="boss@docmind.vn",
        hashed_password="hashed",
        full_name="Boss",
        is_active=True,
        created_at=datetime.now(UTC),
    )
    app.dependency_overrides[get_current_user] = lambda: fake_user
    app.dependency_overrides[get_llm_provider] = lambda: MockLLMProvider(model="mock-model")
    
    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # 4a. send a message in synchronous mode
            sync_res = await client.post(
                "/api/v1/chat",
                json={
                    "messages": [{"role": "user", "content": "what is RAG?"}],
                    "stream": False,
                },
            )
            assert sync_res.status_code == 200
            sync_data = sync_res.json()
            assert "what is RAG?" in sync_data["content"]
            assert sync_data["usage"]["total_tokens"] > 0
            
            # 4b. send a message in streaming SSE mode
            stream_res = await client.post(
                "/api/v1/chat",
                json={
                    "messages": [{"role": "user", "content": "Xin chào"}],
                    "stream": True,
                },
            )
            assert stream_res.status_code == 200
            assert stream_res.headers["content-type"].startswith("text/event-stream")
            
            lines = [
                line[5:].strip()
                for line in stream_res.text.splitlines()
                if line.startswith("data:")
            ]
            assert lines[-1] == "[DONE]"
            events = [json.loads(item) for item in lines[:-1]]
            token_text = "".join(e["delta"] for e in events if e["type"] == "token")
            assert "Xin chào" in token_text
            usage_events = [e for e in events if e["type"] == "usage"]
            assert len(usage_events) == 1
            assert usage_events[0]["usage"]["total_tokens"] > 0
    finally:
        app.dependency_overrides.clear()
        
    