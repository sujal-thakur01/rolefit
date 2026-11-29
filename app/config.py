from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://rolefit:rolefit@localhost:5432/rolefit"

    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    extract_model: str = "gpt-4o-mini"
    rerank_model: str = "gpt-4o-mini"
    judge_model: str = "gemini-3-flash-preview"
    posting_ttl_days: int = 60

    allowed_origins: str = "http://localhost:8000"

    max_resume_chars: int = 20000
    max_query_chars: int = 500
    rate_limit_search: str = "20/minute"
    rate_limit_match: str = "6/minute"

    ingest_concurrency: int = 16
    llm_rpm: int = 12
    judge_rpm: int = 4
    judge_timeout: float = 120.0
    extract_batch: int = 10

    @property
    def origins(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
