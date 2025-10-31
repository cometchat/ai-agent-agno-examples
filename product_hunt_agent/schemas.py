from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator


class MessagePayload(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Message content must be non-empty.")
        return value


class AgentStreamRequest(BaseModel):
    thread_id: str = Field(
        validation_alias=AliasChoices("thread_id", "threadId"),
        serialization_alias="thread_id",
    )
    run_id: str = Field(
        validation_alias=AliasChoices("run_id", "runId"),
        serialization_alias="run_id",
    )
    messages: List[MessagePayload]
    tools: Optional[List[Dict[str, Any]]] = None

    model_config = ConfigDict(populate_by_name=True)

    @field_validator("tools", mode="before")
    @classmethod
    def normalise_tools(cls, value: Any) -> Optional[List[Dict[str, Any]]]:
        if value in (None, [], {}):
            return []
        if isinstance(value, list):
            return value
        if isinstance(value, dict):
            return [value]
        raise TypeError("tools must be a list or object")


class ChatRequest(BaseModel):
    message: Optional[str] = None
    messages: Optional[List[MessagePayload]] = None

    @field_validator("message")
    @classmethod
    def strip_message(cls, value: Optional[str]) -> Optional[str]:
        return value.strip() if isinstance(value, str) else value


class SearchQuery(BaseModel):
    q: str
    limit: Optional[int] = None


class TimeframeQuery(BaseModel):
    limit: Optional[int] = None
    timeframe: Optional[str] = None
    tz: Optional[str] = None


__all__ = [
    "AgentStreamRequest",
    "ChatRequest",
    "MessagePayload",
    "SearchQuery",
    "TimeframeQuery",
]
