from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator


class ToolParams(BaseModel):
    namespace: Optional[str] = Field(default=None, description="Override the default knowledge namespace.")


class MessagePayload(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str

    @field_validator("content")
    @classmethod
    def ensure_content(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Message content must be non-empty.")
        return value


class IngestRequest(BaseModel):
    namespace: Optional[str] = Field(default=None, description="Target knowledge namespace.")
    sources: Optional[List[Union[str, Dict[str, Any]]]] = Field(
        default=None,
        description="Structured or textual sources to ingest.",
    )


class SearchRequest(BaseModel):
    namespace: Optional[str] = Field(default=None)
    query: str
    max_results: Optional[int] = Field(default=None, alias="maxResults")

    @field_validator("query")
    @classmethod
    def ensure_query(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Provide a non-empty query.")
        return value


class GenerateRequest(BaseModel):
    namespace: Optional[str] = None
    messages: List[MessagePayload]


class AgentInvokeRequest(BaseModel):
    messages: List[MessagePayload]
    thread_id: Optional[str] = Field(default=None, alias="threadId")
    tool_params: Optional[ToolParams] = Field(default=None, alias="toolParams")


__all__ = [
    "AgentInvokeRequest",
    "GenerateRequest",
    "IngestRequest",
    "MessagePayload",
    "SearchRequest",
    "ToolParams",
]
