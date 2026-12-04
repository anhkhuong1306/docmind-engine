from typing import Any

from llama_index.core.base.llms.types import (
    CompletionResponse,
    CompletionResponseAsyncGen,
    CompletionResponseGen,
    LLMMetadata,
)
from llama_index.core.bridge.pydantic import PrivateAttr
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.llms import CustomLLM
from llama_index.core.llms.callbacks import llm_completion_callback

from app.embeddings.base import EmbeddingProvider
from app.llm.base import LLMProvider
from app.schemas.chat import ChatMessage, ChatRequest, ChatRole


class DocMindEmbeddingAdapter(BaseEmbedding):
    """Adapter wrap EmbeddingProvider into BaseEmbedding of LlamaIndex."""
    
    _provider: EmbeddingProvider = PrivateAttr()
    
    def __init__(
        self,
        provider: EmbeddingProvider,
        embed_batch_size: int = 64,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model_name=provider.model,
            embed_batch_size=embed_batch_size,
            **kwargs,
        )
        self._provider = provider
        
    @classmethod
    def class_name(cls) -> str:
        return "DocMindEmbeddingAdapter"
    
    def _get_query_embedding(self, query: str) -> list[float]:
        raise NotImplementedError("Use async embedding methods in FastAPI.")
        
    def _get_text_embedding(self, text: str) -> list[float]:
        raise NotImplementedError("Use async embedding methods in FastAPI.")
        
    async def _aget_query_embedding(self, query: str) -> list[float]:
        return await self._provider.embed_query(query)
        
    async def _aget_text_embedding(self, text: str) -> list[float]:
        vectors = await self._provider.embed_texts([text])
        return vectors[0]
        
    async def _aget_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return await self._provider.embed_texts(texts)
        
    
class DocMindLLMAdapter(CustomLLM):
    """Adapter wrap LLMProvider into CustomLLM of LlamaIndex."""
    
    model_name: str = "docmind-llm"
    context_window: int = 8192
    num_output: int = 1024
    temperature: float = 0.2
    _provider: LLMProvider = PrivateAttr()
    
    def __init__(
        self,
        provider: LLMProvider,
        model_name: str = "docmind-llm",
        context_window: int = 8192,
        num_output: int = 1024,
        temperature: float = 0.2,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model_name=model_name,
            context_window=context_window,
            num_output=num_output,
            temperature=temperature,
            **kwargs,
        )
        self._provider = provider
        
    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(
            context_window=self.context_window,
            num_output=self.num_output,
            model_name=self.model_name,
        )
    
    @llm_completion_callback()
    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        raise NotImplementedError("Use async acomplete() in FastAPI.")
    
    @llm_completion_callback()
    def stream_complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponseGen:
        raise NotImplementedError("Use async astream_complete() in FastAPI.")
    
    @llm_completion_callback()
    async def acomplete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponse:
        request = ChatRequest(
            messages=[ChatMessage(role=ChatRole.USER, content=prompt)],
            temperature=self.temperature,
            max_tokens=self.num_output,
            stream=False,
        )
        response = await self._provider.chat(request)
        return CompletionResponse(text=response.content)
        
    @llm_completion_callback()
    async def astream_complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponseAsyncGen:
        request = ChatRequest(
            messages=[ChatMessage(role=ChatRole.USER, content=prompt)],
            temperature=self.temperature,
            max_tokens=self.num_output,
            stream=True,
        )
        
        async def gen() -> CompletionResponseAsyncGen:
            accumulated = ""
            async for token in self._provider.stream_chat(request):
                accumulated += token
                yield CompletionResponse(text=accumulated, delta=token)
                
        return gen()