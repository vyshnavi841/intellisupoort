from pydantic_settings import BaseSettings
from typing import Optional

class Settings(BaseSettings):
    openai_api_key: str
    database_url: str           # e.g., "postgresql://user:pass@localhost:5432/intellisupport"
    embedding_model: str = "text-embedding-3-small"
    generation_model: str = "gpt-4o-mini"
    chunk_size: int = 512
    chunk_overlap: int = 50
    hybrid_alpha: float = 0.7
    top_k: int = 5
    mock_openai: bool = False

    class Config:
        env_file = ".env"
        extra = "ignore"

settings = Settings()

def get_openai_client():
    from openai import OpenAI
    if settings.mock_openai:
        return OpenAI(api_key="mock")
    key = settings.openai_api_key
    if not key or "your_openai_api_key_here" in key or "placeholder" in key:
        return OpenAI()
    return OpenAI(api_key=key)


