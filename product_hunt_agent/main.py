from __future__ import annotations

import json
import inspect
from typing import Any, Dict, List, Optional
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from agno.models.message import Message
from agno.run.agent import (
    RunContentEvent,
    RunEvent,
    RunOutput,
    ToolCallCompletedEvent,
    ToolCallStartedEvent,
)
from .agent_builder import create_product_hunt_agent
from .config import ProductHuntSettings, get_settings
from .schemas import AgentStreamRequest, ChatRequest, MessagePayload
from .services import (
    get_top_products_by_timeframe,
    get_top_products_by_votes,
    get_top_products_this_week,
    parse_timeframe,
    search_products,
)


def create_app() -> FastAPI:
    app = FastAPI(title="Agno Product Hunt Agent", version="0.1.0")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    settings = get_settings()

    settings_dependency = lambda: settings

    def _messages_to_agno(messages: List[MessagePayload]) -> List[Message]:
        return [Message(role=msg.role, content=msg.content) for msg in messages]

    @app.get("/healthz")
    async def healthcheck() -> dict:
        return {"status": "ok"}

    @app.get("/api/top")
    async def fetch_top_votes(
        limit: int = Query(default=3, ge=1, le=10),
        cfg: ProductHuntSettings = Depends(settings_dependency),
    ):
        posts = await get_top_products_by_votes(limit, cfg)
        return {"posts": posts, "first": limit, "order": "VOTES"}

    @app.get("/api/top-week")
    async def fetch_top_week(
        limit: int = Query(default=3, ge=1, le=10),
        days: int = Query(default=7, ge=1, le=31),
        cfg: ProductHuntSettings = Depends(settings_dependency),
    ):
        posts = await get_top_products_this_week(limit, days, cfg)
        return {"posts": posts, "first": limit, "days": days, "order": "RANKING", "window": "rolling-week"}

    @app.get("/api/top-range")
    async def fetch_top_timeframe(
        timeframe: Optional[str] = Query(default="today"),
        tz: Optional[str] = Query(default=None),
        limit: int = Query(default=3, ge=1, le=10),
        cfg: ProductHuntSettings = Depends(settings_dependency),
    ):
        posts = await get_top_products_by_timeframe(
            first=limit,
            timeframe=timeframe,
            tz=tz,
            settings=cfg,
        )
        window = parse_timeframe(timeframe, tz, settings=cfg)
        return {
            "posts": posts,
            "first": limit,
            "timeframe": timeframe or "today",
            "tz": tz or cfg.default_timezone,
            "order": "RANKING",
            "window": window,
        }

    @app.get("/api/search")
    async def search_endpoint(
        q: str = Query(..., min_length=1),
        limit: int = Query(default=10, ge=1, le=50),
        cfg: ProductHuntSettings = Depends(settings_dependency),
    ):
        hits = await search_products(q, limit=limit, settings=cfg)
        return {"hits": hits, "q": q, "limit": limit}

    @app.post("/api/chat")
    async def chat_endpoint(
        payload: ChatRequest,
        cfg: ProductHuntSettings = Depends(settings_dependency),
    ):
        messages: List[MessagePayload] = []
        if payload.messages:
            messages.extend(payload.messages)
        if payload.message:
            messages.append(MessagePayload(role="user", content=payload.message))

        if not messages:
            raise HTTPException(status_code=400, detail="Provide message or messages with textual content.")

        agent = create_product_hunt_agent(cfg)
        agno_messages = _messages_to_agno(messages)

        run_output = await agent.arun(agno_messages, stream=False)
        if isinstance(run_output, RunOutput):
            return run_output.to_dict()
        return {"content": str(run_output)}

    @app.post("/stream")
    async def agent_stream(
        request: AgentStreamRequest,
        cfg: ProductHuntSettings = Depends(settings_dependency),
    ):
        if not request.messages:
            raise HTTPException(status_code=400, detail="Provide a non-empty array of messages.")

        agent = create_product_hunt_agent(cfg)
        agno_messages = _messages_to_agno(request.messages)
        thread_id = request.thread_id
        run_id = request.run_id

        async def event_generator():
            sent_done = False
            sent_text = False
            sent_text_done = False
            try:
                stream = agent.arun(
                    agno_messages,
                    stream=True,
                    stream_events=True,
                    yield_run_response=True,
                )

                if isinstance(stream, RunOutput):
                    events = _map_run_output(stream, include_text=not sent_text)
                    for payload in events:
                        payload.update({"thread_id": thread_id, "run_id": run_id})
                        event_type = payload.get("type")
                        if event_type == "done":
                            if sent_done:
                                continue
                            sent_done = True
                        if event_type == "text_delta":
                            sent_text = True
                        if event_type == "text_done":
                            if sent_text_done:
                                continue
                            sent_text_done = True
                        yield (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
                else:
                    async_iter = stream
                    if inspect.isawaitable(stream):
                        async_iter = await stream  # pragma: no cover

                    async for event in async_iter:
                        if isinstance(event, RunOutput):
                            mapped = _map_run_output(event, include_text=not sent_text)
                        else:
                            mapped = _map_run_event(event)

                        for payload in mapped:
                            payload.update({"thread_id": thread_id, "run_id": run_id})
                            event_type = payload.get("type")
                            if event_type == "done":
                                if sent_done:
                                    continue
                                sent_done = True
                            if event_type == "text_delta":
                                sent_text = True
                            if event_type == "text_done":
                                if sent_text_done:
                                    continue
                                sent_text_done = True
                            yield (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")

                if sent_text and not sent_text_done:
                    text_done_payload = {"type": "text_done", "thread_id": thread_id, "run_id": run_id}
                    yield (json.dumps(text_done_payload, ensure_ascii=False) + "\n").encode("utf-8")
                    sent_text_done = True
                if not sent_done:
                    final_event = {"type": "done", "thread_id": thread_id, "run_id": run_id}
                    yield (json.dumps(final_event, ensure_ascii=False) + "\n").encode("utf-8")
                    sent_done = True
            except Exception as exc:
                error_payload = {
                    "type": "error",
                    "message": str(exc),
                    "thread_id": thread_id,
                    "run_id": run_id,
                }
                yield (json.dumps(error_payload, ensure_ascii=False) + "\n").encode("utf-8")

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )

    return app


def _extract_text(content: Any) -> Optional[str]:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for chunk in content:
            if isinstance(chunk, dict) and "text" in chunk:
                parts.append(str(chunk.get("text", "")))
        if parts:
            return "".join(parts)
    return None


def _tool_identifier(tool: Any) -> str:
    if tool is None:
        return f"tool_{uuid4().hex}"
    for attr in ("tool_call_id", "child_run_id"):
        value = getattr(tool, attr, None)
        if isinstance(value, str) and value:
            return value
    name = getattr(tool, "tool_name", None)
    identifier = f"{name}-{uuid4().hex[:8]}" if isinstance(name, str) and name else f"tool_{uuid4().hex}"
    try:
        setattr(tool, "tool_call_id", identifier)
    except Exception:
        pass
    return identifier


def _map_run_event(event: Any) -> List[Dict[str, Any]]:
    payloads: List[Dict[str, Any]] = []

    if isinstance(event, RunContentEvent):
        text = _extract_text(event.content)
        if text:
            payloads.append({"type": "text_delta", "content": text})
        return payloads

    if isinstance(event, ToolCallStartedEvent):
        tool = getattr(event, "tool", None)
        tool_id = _tool_identifier(tool)
        name = getattr(tool, "tool_name", None)
        payloads.append({"type": "tool_call_start", "id": tool_id, "name": name})
        tool_args = getattr(tool, "tool_args", None)
        if isinstance(tool_args, dict) and tool_args:
            payloads.append({"type": "tool_call_args", "id": tool_id, "args": tool_args})
        return payloads

    if isinstance(event, ToolCallCompletedEvent):
        tool = getattr(event, "tool", None)
        tool_id = _tool_identifier(tool)
        payloads.append({"type": "tool_call_end", "id": tool_id})

        result = getattr(tool, "result", None)
        if result not in (None, ""):
            parsed_result: Any = result
            if isinstance(result, str):
                try:
                    parsed_result = json.loads(result)
                except (ValueError, TypeError):
                    parsed_result = result
            payloads.append({"type": "tool_result", "id": tool_id, "result": parsed_result})

        text = _extract_text(getattr(event, "content", None))
        if text:
            payloads.append({"type": "text_delta", "content": text})
        return payloads

    event_name = getattr(event, "event", None)
    if event_name == RunEvent.run_content_completed.value:
        payloads.append({"type": "text_done"})
    elif event_name == RunEvent.run_completed.value:
        payloads.append({"type": "done"})
    elif event_name == RunEvent.run_error.value:
        message = getattr(event, "content", None) or getattr(event, "message", None) or "Agent error"
        payloads.append({"type": "error", "message": str(message)})

    return payloads


def _map_run_output(run_output: RunOutput, *, include_text: bool) -> List[Dict[str, Any]]:
    payloads: List[Dict[str, Any]] = []
    if include_text:
        text = _extract_text(getattr(run_output, "content", None))
        if text:
            payloads.append({"type": "text_delta", "content": text})
            payloads.append({"type": "text_done"})
    payloads.append({"type": "done"})
    return payloads


app = create_app()


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("product_hunt_agent.main:app", host="0.0.0.0", port=8001, reload=False)
