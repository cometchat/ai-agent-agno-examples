from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field, HttpUrl, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict


PACKAGE_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = PACKAGE_ROOT / "data"


class KnowledgeAgentSettings(BaseSettings):
    """Runtime configuration for the knowledge agent service."""

    openai_api_key: str = Field(..., alias="OPENAI_API_KEY")
    openai_model: str = Field(
        default="gpt-4o-mini",
        alias="KNOWLEDGE_OPENAI_MODEL",
        description="Chat completion model used for responses.",
    )
    embedding_model: str = Field(
        default="text-embedding-3-small",
        alias="KNOWLEDGE_EMBEDDING_MODEL",
        description="Embedding model used for knowledge ingestion and search.",
    )
    knowledge_root: Path = Field(
        default=DEFAULT_DATA_ROOT / "knowledge",
        alias="KNOWLEDGE_STORAGE_PATH",
        description="Root directory where ingested markdown artifacts and Chroma data are persisted.",
    )
    chroma_path: Path = Field(
        default=DEFAULT_DATA_ROOT / "chroma",
        alias="KNOWLEDGE_CHROMA_PATH",
        description="Directory for persistent Chroma collections per-namespace.",
    )
    max_tool_results: int = Field(
        default=6,
        alias="KNOWLEDGE_MAX_RESULTS",
        description="Default number of retrieval results surfaced to the agent.",
    )
    temperature: float = Field(
        default=0.7,
        alias="KNOWLEDGE_TEMPERATURE",
        description="Sampling temperature fed to the OpenAI chat model.",
        ge=0.0,
        le=2.0,
    )
    allow_remote_http: bool = Field(
        default=True,
        alias="KNOWLEDGE_ALLOW_REMOTE_HTTP",
        description="Permit ingestion of remote URLs via HTTP(S) fetch.",
    )
    remote_timeout_seconds: float = Field(
        default=20.0,
        alias="KNOWLEDGE_REMOTE_TIMEOUT",
        description="Timeout for remote fetches when ingesting URLs.",
    )
    base_url: Optional[HttpUrl] = Field(
        default=None,
        alias="OPENAI_BASE_URL",
        description="Optional override for the OpenAI-compatible base URL.",
    )

    model_config = SettingsConfigDict(
        env_file=(str(PACKAGE_ROOT / ".env"), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def ensure_root(self) -> Path:
        self.knowledge_root.mkdir(parents=True, exist_ok=True)
        return self.knowledge_root

    @property
    def ensure_chroma_path(self) -> Path:
        self.chroma_path.mkdir(parents=True, exist_ok=True)
        return self.chroma_path


@lru_cache(maxsize=1)
def get_settings() -> KnowledgeAgentSettings:
    try:
        settings = KnowledgeAgentSettings()  # type: ignore[call-arg]
    except ValidationError as exc:
        missing = ", ".join(sorted({err["loc"][0] for err in exc.errors()}))
        raise RuntimeError(f"Knowledge agent misconfigured; missing variables: {missing}") from exc

    settings.ensure_root
    settings.ensure_chroma_path
    return settings


__all__ = ["KnowledgeAgentSettings", "get_settings"]
