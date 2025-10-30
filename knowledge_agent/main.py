from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Optional, Sequence

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from sse_starlette.sse import EventSourceResponse

from agno.models.message import Message
from agno.run.agent import RunEvent, RunOutput, RunOutputEvent

from .config import KnowledgeAgentSettings, get_settings
from .knowledge_manager import KnowledgeManager
from .schemas import AgentInvokeRequest, GenerateRequest, IngestRequest, MessagePayload, SearchRequest, ToolParams


def create_app() -> FastAPI:
    app = FastAPI(title="Agno Knowledge Agent", version="0.1.0")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    settings = get_settings()
    manager = KnowledgeManager(settings)

    settings_dependency = lambda: settings
    manager_dependency = lambda: manager

    @app.get("/healthz")
    async def healthcheck() -> Dict[str, str]:
        return {"status": "ok"}

    def _parse_sources_field(raw: Optional[Any]) -> List[Any]:
        if raw is None:
            return []
        if isinstance(raw, list):
            results: List[Any] = []
            for item in raw:
                if isinstance(item, str):
                    try:
                        results.append(json.loads(item))
                    except json.JSONDecodeError:
                        results.append(item)
                else:
                    results.append(item)
            return results
        if isinstance(raw, str):
            value = raw.strip()
            if not value:
                return []
            try:
                parsed = json.loads(value)
                if isinstance(parsed, list):
                    return parsed
                return [parsed]
            except json.JSONDecodeError:
                return [value]
        return [raw]

    def _messages_to_agno(messages: Sequence[MessagePayload]) -> List[Message]:
        return [Message(role=msg.role, content=msg.content) for msg in messages]

    async def _resolve_namespace(tool_params: Optional[ToolParams], payload_namespace: Optional[str]) -> Optional[str]:
        if tool_params and tool_params.namespace:
            return tool_params.namespace
        return payload_namespace

    @app.post("/api/tools/ingest")
    async def ingest_sources(
        request: Request,
        files: Optional[List[UploadFile]] = File(default=None),
        namespace: Optional[str] = Form(default=None),
        sources: Optional[str] = Form(default=None),
        settings: KnowledgeAgentSettings = Depends(settings_dependency),
        manager: KnowledgeManager = Depends(manager_dependency),
    ):
        raw_sources: List[Any] = []
        payload_namespace: Optional[str] = namespace

        content_type = request.headers.get("content-type", "")
        if content_type.startswith("application/json"):
            body = await request.json()
            try:
                ingest_request = IngestRequest.model_validate(body)
            except ValidationError as exc:
                raise HTTPException(status_code=422, detail=exc.errors()) from exc
            raw_sources = list(ingest_request.sources or [])
            payload_namespace = ingest_request.namespace or payload_namespace
        else:
            # Multipart form
            if sources is not None:
                raw_sources = _parse_sources_field(sources)
            else:
                form = await request.form()
                payload_namespace = payload_namespace or form.get("namespace")
                raw_sources = _parse_sources_field(form.getlist("sources"))

        result = await manager.ingest(
            namespace=payload_namespace,
            raw_sources=raw_sources,
            uploads=files,
        )

        status_code = 200
        if result["errors"] and not result["saved"]:
            status_code = 400
        elif result["errors"]:
            status_code = 207  # multi-status analogue
        return JSONResponse(status_code=status_code, content=result)

    @app.post("/api/tools/searchDocs")
    async def search_docs(
        request: SearchRequest,
        manager: KnowledgeManager = Depends(manager_dependency),
    ):
        result = await manager.search(
            namespace=request.namespace,
            query=request.query,
            max_results=request.max_results,
        )
        if result.get("error"):
            return JSONResponse(status_code=400, content=result)
        return result

    @app.post("/api/agents/knowledge/generate")
    async def generate_completion(
        request: GenerateRequest,
        manager: KnowledgeManager = Depends(manager_dependency),
    ):
        if not request.messages:
            raise HTTPException(status_code=400, detail="Provide at least one message.")

        agent = await manager.create_agent(namespace=request.namespace)
        agno_messages = _messages_to_agno(request.messages)

        run_output = await agent.arun(agno_messages, stream=False)
        if isinstance(run_output, RunOutput):
            payload = run_output.to_dict()
        else:
            payload = {"content": str(run_output)}
        return payload

    @app.post("/agent")
    async def agent_stream(
        request: AgentInvokeRequest,
        manager: KnowledgeManager = Depends(manager_dependency),
    ):
        if not request.messages:
            raise HTTPException(status_code=400, detail="Provide at least one message.")

        namespace = await _resolve_namespace(request.tool_params, None)
        agent = await manager.create_agent(namespace=namespace)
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
                        yield {
                            "event": "message",
                            "data": json.dumps(data, ensure_ascii=False),
                        }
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


def _event_to_payload(event: Any) -> Dict[str, Any]:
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

    uvicorn.run("knowledge_agent.main:app", host="0.0.0.0", port=8000, reload=False)
