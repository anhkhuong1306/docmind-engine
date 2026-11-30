import math

from app.schemas.chat import ChatMessage, TokenUsage

MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.0-flash": (0.10, 0.40),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1": (2.00, 8.00),
    "claude-sonnet": (3.00, 15.00),
    "claude-sonnet-4-20250514": (3.00, 15.00),
    "ollama-local": (0.0, 0.0),
    "mock-model": (0.0, 0.0),
}


def estimate_tokens(text: str) -> int:
    """estimate the number of tokens for text."""
    
    if not text or not text.strip():
        return 0
    
    utf8_bytes = len(text.encode("utf-8"))
    return max(1, math.ceil(utf8_bytes / 3.2))


def estimate_messages_tokens(messages: list[ChatMessage]) -> int:
    """estimate total prompt tokens of the message."""
    
    if not messages:
        return 0
    
    total = 0
    for msg in messages:
        total += 4 + estimate_tokens(msg.content)
    return total


def calculate_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    """calculate the fee for each call to LLM based on input and output tokens."""
    
    clean_model = model.split("/")[-1]
    input_price, output_price = MODEL_PRICING_PER_1M.get(
        clean_model,
        MODEL_PRICING_PER_1M["gemini-2.5-flash"],
    )
    cost = (prompt_tokens * input_price + completion_tokens * output_price) / 1_000_000
    return round(cost, 8)


def build_token_usage(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> TokenUsage:
    """create an object containing the total token count and the fee in USD."""
    
    total_tokens = prompt_tokens + completion_tokens
    cost_usd = calculate_cost_usd(model, prompt_tokens, completion_tokens)
    return TokenUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        estimated_cost_usd=cost_usd,
    )