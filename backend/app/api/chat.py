import json
from collections.abc import AsyncIterator

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.api.deps import CurrentUser, LLMClient
from app.core.config import get_settings
from app.llm.cost import build_token_usage, estimate_messages_tokens, estimate_tokens
from app.schemas.chat import ChatRequest, ChatResponse

router = APIRouter(prefix="/chat", tags=["chat"])


async def _sse_chat_generator(
    payload: ChatRequest,
    llm: LLMClient,
    model_name: str,
) -> AsyncIterator[str]:
    """Stream tokens from the LLM in standard Server-Sent Events (SSE) format."""
    
    collected_chunks: list[str] = []
    
    async for token in llm.stream_chat(payload):
        collected_chunks.append(token)
        event_data = json.dumps({"type": "token", "delta": token}, ensure_ascii=False)
        yield f"data: {event_data}\n\n"
        
    # Once token streaming completes, calculate the usage cost and send a done event.
    full_reply = "".join(collected_chunks)
    prompt_tokens = estimate_messages_tokens(payload.messages)
    completion_tokens = estimate_tokens(full_reply)
    usage = build_token_usage(model_name, prompt_tokens, completion_tokens)
    
    usage_event = json.dumps(
        {
            "type": "usage",
            "model": model_name,
            "usage": usage.model_dump()
        },
        ensure_ascii=False,
    )
    yield f"data: {usage_event}\n\n"
    yield "data: [DONE]\n\n"
    

@router.post("", response_model=ChatResponse)
async def chat_completion(
    payload: ChatRequest,
    current_user: CurrentUser,
    llm: LLMClient,
) -> ChatResponse | StreamingResponse:
    """Endpoint Chat of DocMind: Supports both JSON and SSE Streaming."""
    
    if not payload.stream:
        return await llm.chat(payload)
    
    settings = get_settings()
    model_name = getattr(llm, "model", settings.llm_model)
    return StreamingResponse(
        _sse_chat_generator(payload, llm, model_name),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        },
    )