from __future__ import annotations

import json
import inspect
from typing import Any, Dict, List, Optional, Sequence
from uuid import uuid4

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError

from agno.models.message import Message
from agno.run.agent import RunContentEvent, RunEvent, RunOutput, ToolCallCompletedEvent, ToolCallStartedEvent

from .config import KnowledgeAgentSettings, get_settings
from .knowledge_manager import KnowledgeManager
from .schemas import AgentStreamRequest, GenerateRequest, IngestRequest, MessagePayload, SearchRequest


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

    def _resolve_namespace(request: AgentStreamRequest) -> Optional[str]:
        if isinstance(request.namespace, str) and request.namespace.strip():
            return request.namespace.strip()
        tool_params = request.tool_params or {}
        namespace = tool_params.get("namespace") if isinstance(tool_params, dict) else None
        if isinstance(namespace, str) and namespace.strip():
            return namespace.strip()
        return None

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

    @app.post("/stream")
    async def agent_stream(
        request: AgentStreamRequest,
        manager: KnowledgeManager = Depends(manager_dependency),
    ):
        if not request.messages:
            raise HTTPException(status_code=400, detail="Provide at least one message.")

        namespace = _resolve_namespace(request)
        agent = await manager.create_agent(namespace=namespace)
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

    uvicorn.run("knowledge_agent.main:app", host="0.0.0.0", port=8000, reload=False)
