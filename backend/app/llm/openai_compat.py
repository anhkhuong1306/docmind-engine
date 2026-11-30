import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from app.core.exceptions import AppError
from app.llm.cost import build_token_usage, estimate_messages_tokens, estimate_tokens
from app.schemas.chat import ChatMessage, ChatRequest, ChatResponse, ToolCall

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class OpenAICompatibleProvider:
    """Adapter call to LLM through OpenAI HTTP (LiteLLM Proxy, Gemini, OpenAI, Claude, Ollama)."""
    
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        retry_base_delay: float = 0.5,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self._external_client = http_client
        
    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        
    def _build_payload(
        self,
        request: ChatRequest,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        messages_payload: list[dict[str, Any]] = []
        for msg in request.messages:
            item: dict[str, Any] = {"role": msg.role.value, "content": msg.content}
            if msg.tool_call_id:
                item["tool_call_id"] = msg.tool_call_id
            if msg.tool_calls:
                item["tool_calls"] = [tc.model_dump() for tc in msg.tool_calls]
            messages_payload.append(item)
            
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages_payload,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "stream": request.stream,
        }
        if request.tools:
            payload["tools"] = [tool.model_dump() for tool in request.tools]
        if response_format:
            payload["response_format"] = response_format
        return payload
    
    async def _post_with_retry(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Call POST /chat/completions with exponential backoff retry when a 429 or 5xx error occurs."""
        
        url = f"{self.base_url}/chat/completions"
        
        async def _do_post(client: httpx.AsyncClient) -> dict[str, Any]:
            for attempt in range(self.max_retries + 1):
                try:
                    response = await client.post(
                        url,
                        headers=self._headers(),
                        json=payload,
                        timeout=self.timeout_seconds,
                    )
                except httpx.TransportError as exc:
                    if attempt < self.max_retries:
                        await asyncio.sleep(self.retry_base_delay * (2**attempt))
                        continue
                    raise AppError(
                        status_code=503,
                        code="LLM_NETWORK_ERROR",
                        message=f"Cannot connect to LLM Provider: {exc}",
                    ) from exc
                
                if response.status_code == 200:
                    return response.json()
                
                if response.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                    await asyncio.sleep(self.retry_base_delay * (2**attempt))
                    continue
                
                raise AppError(
                    status_code=502 if response.status_code >= 500 else response.status_code,
                    code="LLM_API_ERROR",
                    message=f"LLM Provider return error ({response.status_code}): {response.text[:300]}",
                )
                
            raise AppError(status_code=503, code="LLM_RETRY_EXHAUSTED", message="Maximum retry attempts reached.")
        
        if self._external_client is not None:
            return await _do_post(self._external_client)
        
        async with httpx.AsyncClient() as client:
            return await _do_post(client)
        
    async def chat(self, request: ChatRequest) -> ChatResponse:
        non_stream_req = request.model_copy(update={"stream": False})
        payload = self._build_payload(non_stream_req)
        data = await self._post_with_retry(payload)
        
        choice = data.get("choices", [{}])[0]
        message_data = choice.get("message", {})
        content = message_data.get("content") or ""
        
        raw_tool_calls = message_data.get("tool_calls")
        tool_calls = [ToolCall.model_validate(tc) for tc in raw_tool_calls] if raw_tool_calls else None
         
        raw_usage = data.get("usage") or {}
        prompt_tokens = raw_usage.get("prompt_tokens") or estimate_messages_tokens(request.messages)
        completion_tokens = raw_usage.get("completion_tokens") or estimate_tokens(content)
        model_name = data.get("model") or self.model
        
        return ChatResponse(
            model=model_name,
            content=content,
            tool_calls=tool_calls,
            usage=build_token_usage(model_name, prompt_tokens, completion_tokens),
        )
        
    async def stream_chat(self, request: ChatRequest) -> AsyncIterator[str]:
        stream_req = request.model_copy(update={"stream": True})
        payload = self._build_payload(stream_req)
        url = f"{self.base_url}/chat/completions"
        
        async def _iter_sse(client: httpx.AsyncClient) -> AsyncIterator[str]:
            async with client.stream(
                "POST",
                url,
                headers=self._headers(),
                json=payload,
                timeout=self.timeout_seconds,
            ) as response:
                if response.status_code != 200:
                    error_body = await response.aread()
                    raise AppError(
                        status_code=response.status_code,
                        code="LLM_STREAM_ERROR",
                        message=f"Error in streaming ({response.status_code}): {error_body.decode('utf-8', 'ignore')[:300]}"
                    )
                    
                async for raw_line in response.aiter_lines():
                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk_json = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk_json.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    token_text = delta.get("content")
                    if token_text:
                        yield token_text
                        
        if self._external_client is not None:
            async for chunk in _iter_sse(self._external_client):
                yield chunk
            return
        
        async with httpx.AsyncClient() as client:
            async for chunk in _iter_sse(client):
                yield chunk
                
    async def generate_structured[T: BaseModel](
        self,
        messages: list[ChatMessage],
        response_model: type[T],
        temperature: float = 0.0,
    ) -> T:
        schema = response_model.model_json_schema()
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": response_model.__name__,
                "schema": schema,
                "strict": True,
            },
        }
        req = ChatRequest(messages=messages, temperature=temperature, stream=False)
        payload = self._build_payload(req, response_format=response_format)
        data = await self._post_with_retry(payload)
        
        content = data.get("choices", [{}])[0].get("message", {}).get("content") or "{}"
        try:
            return response_model.model_validate_json(content)
        except ValidationError as exc:
            raise AppError(
                status_code=502,
                code="LLM_INVALID_STRUCTURED_OUTPUT",
                message=f"Incorrect format JSON schema {response_model.__name__}: {exc}",
            ) from exc