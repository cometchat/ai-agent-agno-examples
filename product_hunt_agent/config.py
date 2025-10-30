from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field, HttpUrl
from pydantic_settings import BaseSettings, SettingsConfigDict


PACKAGE_ROOT = Path(__file__).resolve().parent


class ProductHuntSettings(BaseSettings):
    """Configuration for the Product Hunt agent service."""

    openai_api_key: str = Field(..., alias="OPENAI_API_KEY")
    openai_model: str = Field(
        default="gpt-4o-mini",
        alias="PRODUCT_OPENAI_MODEL",
        description="Chat completion model powering the agent responses.",
    )
    base_url: Optional[HttpUrl] = Field(
        default=None,
        alias="OPENAI_BASE_URL",
        description="Optional override for the OpenAI-compatible base URL.",
    )
    producthunt_api_token: Optional[str] = Field(
        default=None,
        alias="PRODUCTHUNT_API_TOKEN",
        description="GraphQL API token from Product Hunt.",
    )
    default_timezone: str = Field(
        default="America/New_York",
        alias="PRODUCTHUNT_DEFAULT_TIMEZONE",
        description="Default timezone used when computing timeframes.",
    )
    http_timeout_seconds: float = Field(
        default=20.0,
        alias="PRODUCTHUNT_HTTP_TIMEOUT",
        description="HTTP timeout used for Product Hunt and Algolia requests.",
        ge=1.0,
        le=60.0,
    )
    algolia_app_id: str = Field(
        default="0H4SMABBSG",
        alias="PRODUCTHUNT_ALGOLIA_APP_ID",
        description="Algolia application identifier used by the public Product Hunt index.",
    )
    algolia_api_key: str = Field(
        default="9670d2d619b9d07859448d7628eea5f3",
        alias="PRODUCTHUNT_ALGOLIA_API_KEY",
        description="Algolia API key for the public Product Hunt index.",
    )

    model_config = SettingsConfigDict(
        env_file=(str(PACKAGE_ROOT / ".env"), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_settings() -> ProductHuntSettings:
    return ProductHuntSettings()  # type: ignore[call-arg]


__all__ = ["ProductHuntSettings", "get_settings"]
