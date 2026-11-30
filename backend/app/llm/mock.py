import json

from collections.abc import AsyncIterator

from pydantic import BaseModel

from app.llm.cost import build_token_usage, estimate_messages_tokens, estimate_tokens
from app.schemas.chat import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ToolCall,
    ToolCallFunction,
)
from app.utils.async_helpers import simulate_token_stream


class MockLLMProvider:
    """Mock LLM provider for Unit/Integration Test offline"""
    
    def __init__(self, model: str = "mock-model") -> None:
        self.model = model
        
    async def chat(self, request: ChatRequest) -> ChatResponse:
        last_user_msg = request.messages[-1].content if request.messages else ""
        
        # if the request attaches tools, simulate the LLM calling those tools
        if request.tools:
            first_tool = request.tools[0].function
            tool_calls = [
                ToolCall(
                    id="call_mock_001",
                    function=ToolCallFunction(
                        name=first_tool.name,
                        arguments=json.dumps({"query": last_user_msg}, ensure_ascii=False),
                    ),
                )
            ]
            prompt_tokens = estimate_messages_tokens(request.messages)
            return ChatResponse(
                model=self.model,
                content="",
                tool_calls=tool_calls,
                usage=build_token_usage(self.model, prompt_tokens, 12),
            )
        
        reply = f"[Mock DocMind] has received question: {last_user_msg}"
        prompt_tokens = estimate_messages_tokens(request.messages)
        completion_tokens = estimate_tokens(reply)
        return ChatResponse(
            model=self.model,
            content=reply,
            usage=build_token_usage(self.model, prompt_tokens, completion_tokens),
        )
        
    async def stream_chat(self, request: ChatRequest) -> AsyncIterator[str]:
        last_user_msg = request.messages[-1].content if request.messages else ""
        reply = f"[Mock DocMind] has received question: {last_user_msg}"
        async for token in simulate_token_stream(reply):
            yield token
            
    async def generate_structured[T: BaseModel](
        self,
        messages: list[ChatMessage],
        response_model: type[T],
        temperature: float = 0.0,
    ) -> T:
        last_content = messages[-1].content if messages else "{}"
        return response_model.model_validate_json(last_content)
        
    