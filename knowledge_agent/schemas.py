from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator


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
    namespace: Optional[str] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_params: Optional[Dict[str, Any]] = Field(
        default=None,
        validation_alias=AliasChoices("tool_params", "toolParams"),
        serialization_alias="tool_params",
    )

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


__all__ = [
    "AgentStreamRequest",
    "GenerateRequest",
    "IngestRequest",
    "MessagePayload",
    "SearchRequest",
]
