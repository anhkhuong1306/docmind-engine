from app.core.config import get_settings
from app.llm.base import LLMProvider
from app.llm.cost import (
    MODEL_PRICING_PER_1M,
    build_token_usage,
    calculate_cost_usd,
    estimate_messages_tokens,
    estimate_tokens,
)
from app.llm.mock import MockLLMProvider
from app.llm.openai_compat import OpenAICompatibleProvider


def get_llm_provider() -> LLMProvider:
    """Factory for creating LLMProvider instances from configuration (supports FastAPI DI)."""
    
    cfg = get_settings()
    if cfg.llm_provider.lower() == "mock":
        return MockLLMProvider(model=cfg.llm_model)
    
    return OpenAICompatibleProvider(
        base_url=cfg.llm_base_url,
        api_key=cfg.resolved_llm_api_key,
        model=cfg.llm_model,
        timeout_seconds=cfg.llm_timeout_seconds,
        max_retries=cfg.llm_max_retries,
    )
    

__all__ = [
    "LLMProvider",
    "MockLLMProvider",
    "OpenAICompatibleProvider",
    "get_llm_provider",
    "MODEL_PRICING_PER_1M",
    "estimate_tokens",
    "estimate_messages_tokens",
    "calculate_cost_usd",
    "build_token_usage",
]