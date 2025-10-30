from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator


class MessagePayload(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Message content must be non-empty.")
        return value


class AgentInvokeRequest(BaseModel):
    messages: List[MessagePayload]
    thread_id: Optional[str] = Field(default=None, alias="threadId")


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
    "AgentInvokeRequest",
    "ChatRequest",
    "MessagePayload",
    "SearchQuery",
    "TimeframeQuery",
]

