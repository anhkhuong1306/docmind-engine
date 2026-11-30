from collections.abc import AsyncIterator
from typing import Protocol

from pydantic import BaseModel

from app.schemas.chat import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
)


class LLMProvider(Protocol):
    """Interface for all LLM providers."""
    
    async def chat(self, request: ChatRequest) -> ChatResponse:
        """call synchronous chat completion (returns the full answer with usage and tool_calls)."""
        
        ...
        
    def stream_chat(self, request: ChatRequest) -> AsyncIterator[str]:
        """call streaming chat completion (returns the partial text tokens)."""
        
        ...
        
    async def generate_structured[T: BaseModel](
        self,
        messages: list[ChatMessage],
        response_model: type[T],
        temperature: float = 0.0,
    ) -> T:
        """Force the LLM to return JSON and parse it into an instance of T."""
        
        ...
        
        
    