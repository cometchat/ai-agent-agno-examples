from __future__ import annotations

import json
from typing import Any, List, Optional

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sse_starlette.sse import EventSourceResponse

from agno.models.message import Message
from agno.run.agent import RunEvent, RunOutput, RunOutputEvent
from .agent_builder import create_product_hunt_agent
from .config import ProductHuntSettings, get_settings
from .schemas import AgentInvokeRequest, ChatRequest, MessagePayload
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

    @app.post("/agent")
    async def agent_stream(
        request: AgentInvokeRequest,
        cfg: ProductHuntSettings = Depends(settings_dependency),
    ):
        if not request.messages:
            raise HTTPException(status_code=400, detail="Provide a non-empty array of messages.")

        agent = create_product_hunt_agent(cfg)
        agno_messages = _messages_to_agno(request.messages)

        async def event_generator():
            try:
                stream = await agent.arun(
                    agno_messages,
                    stream=True,
                    stream_events=True,
                    yield_run_response=True,
                )
                if isinstance(stream, RunOutput):
                    data = _event_to_payload(stream)
                    data["threadId"] = request.thread_id or "thread_1"
                    yield {"event": "message", "data": json.dumps(data, ensure_ascii=False)}
                else:
                    async for event in stream:
                        data = _event_to_payload(event)
                        data["threadId"] = request.thread_id or "thread_1"
                        yield {"event": "message", "data": json.dumps(data, ensure_ascii=False)}
            except Exception as exc:
                error_payload = {
                    "event": RunEvent.run_error.value,
                    "message": "Agent processing failed",
                    "error": str(exc),
                    "threadId": request.thread_id or "thread_1",
                }
                yield {"event": "message", "data": json.dumps(error_payload, ensure_ascii=False)}

        return EventSourceResponse(event_generator())

    return app


def _event_to_payload(event: Any) -> dict:
    if isinstance(event, RunOutputEvent):
        payload = event.to_dict()
        payload.setdefault("event", getattr(event, "event", RunEvent.run_content.value))
        return payload
    if isinstance(event, RunOutput):
        payload = event.to_dict()
        payload.setdefault("event", RunEvent.run_completed.value)
        return payload
    if isinstance(event, dict):
        return event
    return {"event": RunEvent.run_content.value, "content": str(event)}


app = create_app()


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("product_hunt_agent.main:app", host="0.0.0.0", port=8001, reload=False)
