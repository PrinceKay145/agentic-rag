"""
Single source of truth for all configuration.

Usage anywhere in the codebase:
    from agentic_rag.core.config import get_settings
    settings = get_settings()

Provider factories (get_llm, get_embeddings) read from settings and 
return the correct backend - callers never import a vendor library directly.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Settings

class Settings(BaseSettings):
    """
    All values are read from environment variables (or .env file).
    Field names match .env.example directly
    """

    model_config = SettingsConfigDict(
        env_file = ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    llm_provider: Literal["ollama", "openai", "anthropic"] = "ollama"

    ollama_base_url:str = "http://localhost:11434"
    ollama_model:str = "mistral"

    openai_api_key: str = ""
    anthropic_api_key: str = ""

    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=1024, ge=64)

    embedding_provider: Literal["local", "openai"] = "local"
    embedding_model: str = "all-MiniLM-L6-v2"

    vector_store: Literal["chroma", "qdrant"] = "chroma"

    chroma_path:str = "./data/chroma_db"
    chroma_collection: str = "rag_documents"

    qdrant_url: str = "http;//localhost:633"
    qdrant_api_key: str = ""
    qdrant_collection: str = "rag_documents"

    memory_store: Literal["dict", "redis"] = "dict"
    redis_url: str = "redis://localhost:6379/0"

    checkpointer: Literal["memory", "sqlite"] = "memory"
    sqlite_path: str = "./data/checkpoints.db"
    checkpoint_each_step: bool = False

    retrieval_top_k: int = Field(default=20, ge=1, le=100)
    rerank_top_k: int = Field(default=0, ge=0)      # 0 = reranker disabled
    validator_threshold: float = Field(default=0.6, ge=0.0, le=1.0)
    max_retrieval_attempts: int = Field(default=3, ge=1, le=10)

    mlflow_tracking_uri: str = "./data/mlruns"
    mlflow_experiment_name: str = "agentic-rag-dev"

    api_host: str = "0.0.0.0"
    api_port: int = Field(default=8000, ge=1, le=65535)
    api_reload: bool = True
    api_key: str = "" #blank = auth disabled

    @property
    def auth_enabled(self) -> bool:
        return bool(self.api_key)

    @property
    def reranker_enabled(self) -> bool:
        return self.rerank_top_k > 0
    
    @model_validator(mode="after")
    def _validate_provider_keys(self) -> "Settings":
        if self.llm_provider =="openai" and not self.openai_api_key:
            raise ValueError(
                "LLM_PROVIDER=openai requires OPENAI_API_KEY to be set."
            )
        if self.llm_provider =="anthropic" and not self.anthropic_api_key:
            raise ValueError(
                "LLM_PROVIDER=anthropic requires ANTHROPIC_API_KEY to be set."
            )
        if self.embedding_provider =="openai" and not self.openai_api_key:
            raise ValueError(
                "EMBEDDING_PROVIDER=openai requires OPENAI_API_KEY to be set."
            )
        return self


@lru_cache(maxsize=1)
def get_settings() -> "Settings":
    """
    Returns a cached settings instance
    The cache means .env is read once at startup, not on every call.

    In tests, call get_settings.cache_clear() before patching env vars.
    """
    return Settings()


def get_llm(settings: Settings | None = None):
    """
    Returns a LangChain chat model configured for the active LLM_PROVIDER

    Swap between Ollama/OpenAI/Anthropic purely via the env var -
    no code changes required anywhere else in the codebase.

    Returns a BaseChatModel-compatible object in all cases.
    """
    s = settings or get_settings()

    if s.llm_provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            base_url=s.ollama_base_url,
            model=s.ollama_model,
            temperature=s.llm_temperature,
        )
    if s.llm_provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            api_key=s.openai_api_key,
            model="gpt-4o-mini",
            temperature=s.llm_temperature,
            max_tokens=s.llm_max_tokens,
        )
    if s.llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            api_key=s.anthropic_api_key,
            model="claude-sonnet-4.6",
            temperature=s.llm_temperature,
            max_tokens=s.llm_max_tokens,
        )
    raise ValueError(f"Unknown LLM provider: {s.llm_provider!r}")


def get_embeddings(settings: Settings | None = None):
    """
    Returns a LangChain embedding object for the active EMBEDDING_PROVIDER

    local -> sentence-transformers (all-MiniLM-L6-v2), runs on CPU, free
    openai -> text-embedding-3-small, better quality, costs per token

    Returns an Embeddings-compatible object in all cases.
    """
    s = settings or get_settings()

    if s.embedding_provider == "local":
        from langchain_community.embeddings import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(
            model_name=s.embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    if s.embedding_provider == "openai":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(
            api_key=s.openai_api_key,
            model=s.embedding_model,
        )
    raise ValueError(f"Unknown EMBEDDING_PROVIDER: {s.embedding_provider!r}")


def get_checkpointer(settings: Settings | None = None):
    """
    Returns a LangGraph checkpointer for the active CHECKPOINTER setting.

    memory -> MemorySaver (in-process, lost on restart) - dev default
    sqlite -> SQLiteSaver (persistd graph state to a local file) - production step 1
    """
    s = settings or get_settings()

    if s.checkpointer == "memory":
        from inspect import signature

        from langgraph.checkpoint.memory import MemorySaver
        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

        from agentic_rag.core.schemas import AgentStep, SourceChunk, ValidationStatus

        if "allowed_msgpack_modules" in signature(JsonPlusSerializer).parameters:
            # Restrict deserialization to the application's persisted schema types.
            serde = JsonPlusSerializer(
                allowed_msgpack_modules=[AgentStep, ValidationStatus, SourceChunk]
            )
            return MemorySaver(serde=serde)
        return MemorySaver()
    if s.checkpointer == "sqlite":
        import sqlite3
        from langgraph.checkpoint.sqlite import SqliteSaver
        conn = sqlite3.connect(s.sqlite_path, check_same_thread=False)
        return SqliteSaver(conn)
    raise ValueError(f"Unknown CHECKPOINTER: {s.checkpointer!r}")

    