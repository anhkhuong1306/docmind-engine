from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Cấu hình đọc từ biến môi trường / file .env (tương đương ConfigService của NestJS)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: str = "dev"
    database_url: str = "postgresql+asyncpg://docmind:docmind@db:5432/docmind"

    # LLM provider & AI Gateway (LiteLLM Proxy / OpenAI-Compatible)
    llm_provider: str = "gemini"
    llm_model: str = "gemini-2.5-flash"
    llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    llm_api_key: str = ""
    gemini_api_key: str = ""
    llm_timeout_seconds: float = 30.0
    llm_max_retries: int = 3

    # Embedding provider (Mặc định Gemini MRL 768 dims)
    embedding_provider: str = "gemini"
    embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = 768
    embedding_base_url: str = ""
    embedding_batch_size: int = 64

    # jwt Auth
    jwt_secret_key: str = "dev-secret-key-change-in-production-at-least-32-characters"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 5
    
    @property
    def resolved_llm_api_key(self) -> str:
        """prioritizing get LLM_API_KEY, fallback GEMINI_API_KEY or dummy key for Ollama."""
        return self.llm_api_key or self.gemini_api_key or "sk-no-key-required"

    @property
    def resolved_embedding_base_url(self) -> str:
        return self.embedding_base_url or self.llm_base_url

@lru_cache
def get_settings() -> Settings:
    return Settings()
