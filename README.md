# Agno Agent Examples

Reference knowledge-base and Product Hunt agents, implemented with [Agno](https://docs.agno.com/) and FastAPI.

- `knowledge_agent` – documentation ingestion, search, and chat with RAG.
- `product_hunt_agent` – Product Hunt launch assistant with Algolia search, GraphQL lookups, and celebration tooling.

## Prerequisites

- Python 3.10 or newer (3.11 recommended)
- `OPENAI_API_KEY` with access to GPT-4o or compatible models
- Optional: `PRODUCTHUNT_API_TOKEN` for Product Hunt GraphQL access (required for live launch data)

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

Create a `.env` file (or export environment variables) with the required configuration:

```env
# Shared
OPENAI_API_KEY=sk-...
# Optional: override OpenAI base URL and model choices
# OPENAI_BASE_URL=https://api.openai.com/v1
# KNOWLEDGE_OPENAI_MODEL=gpt-4o-mini
# PRODUCT_OPENAI_MODEL=gpt-4o-mini

# Knowledge agent storage (defaults shown)
# KNOWLEDGE_STORAGE_PATH=knowledge_agent/data/knowledge
# KNOWLEDGE_CHROMA_PATH=knowledge_agent/data/chroma

# Product Hunt agent
PRODUCTHUNT_API_TOKEN=phc-...
# PRODUCTHUNT_DEFAULT_TIMEZONE=America/New_York
```

You can keep a single `.env` in the project root or split secrets per service using `knowledge_agent/.env` and `product_hunt_agent/.env`. The apps load their local `.env` first, then fall back to the project root.

## CometChat Integration Quickstart

Both agents expose a `/stream` route that implements CometChat’s Bring Your Own Agent (BYOA) / AG‑UI protocol. To wire an agent to CometChat:

1. Deploy the service (or run locally via `uvicorn … --host 0.0.0.0 --port <port>`).
2. In the CometChat dashboard, set the Deployment URL to `https://<your-host>/<agent>/<stream>` (e.g. `https://example.com/product-hunt/stream`).
3. Ensure outgoing requests contain:
   ```json
   {
     "thread_id": "unique-thread-id",
     "run_id": "unique-run-id",
     "messages": [{ "role": "user", "content": "Hi!" }],
     "tools": {},            // optional; dict or list accepted
     "resourceId": "...",    // optional – passed through untouched
     "cometchatContext": { "sender": { "uid": "..." } } // optional context
   }
   ```
4. The response stream is newline-delimited JSON, one event per line, using the following `type` values:
   - `tool_call_start`, `tool_call_args`, `tool_call_end`, `tool_result`
   - `text_delta` (zero or more chunks)
   - `text_done` (emitted once if any text was streamed)
   - `done` (emitted exactly once at completion)
   - `error` (on failure)

## Knowledge Agent

```bash
uvicorn knowledge_agent.main:app --host 0.0.0.0 --port 8000 --reload
```

Key endpoints:

- `POST /api/tools/ingest` – Ingest text, URLs, or uploads (JSON or multipart).
- `POST /api/tools/searchDocs` – Retrieve relevant documents from the namespace.
- `POST /api/agents/knowledge/generate` – Non-streaming response grounded in retrieved docs.
- `POST /stream` – Streams newline-delimited JSON events compatible with the CometChat Agentic interface.

Example ingestion:

```bash
curl -X POST http://localhost:8000/api/tools/ingest \
  -H "Content-Type: application/json" \
  -d '{
        "namespace": "default",
        "sources": [
          { "type": "url", "value": "https://docs.agno.com/concepts/agents/overview" },
          { "type": "markdown", "title": "Custom Notes", "value": "# Notes\n\nAgno Rocks!" }
        ]
      }'
```

Streaming example (newline-delimited JSON events):

```bash
curl -N http://localhost:8000/stream \
  -H "Content-Type: application/json" \
  -d '{
        "thread_id": "thread_1",
        "run_id": "run_001",
        "messages": [
          { "role": "user", "content": "Summarise the agent lifecycle." }
        ]
      }'
```
`thread_id` and `run_id` are echoed back in every streamed event. Include an optional `namespace` field (or `tool_params.namespace`) to target specific knowledge stores.

## Product Hunt Agent

```bash
uvicorn product_hunt_agent.main:app --host 0.0.0.0 --port 8001 --reload
```

Key endpoints:

- `GET /api/top` – Top posts by all-time votes.
- `GET /api/top-week` – Rolling window posts (default last 7 days).
- `GET /api/top-range` – Natural language timeframe filters (today, last-week, YYYY-MM-DD, etc.).
- `GET /api/search` – Algolia-backed keyword search.
- `POST /api/chat` – Non-streaming chat using the tool-enabled agent.
- `POST /stream` – Streams AG-UI/CometChat compatible events (`text_delta`, `tool_*`, `done`).

Streaming example (newline-delimited JSON events):

```bash
curl -N http://localhost:8001/stream \
  -H "Content-Type: application/json" \
  -d '{
        "thread_id": "launch-room",
        "run_id": "run-457",
        "messages": [
          { "role": "user", "content": "What were the top launches last week?" }
        ]
      }'
```
Each streamed JSON line contains `thread_id`, `run_id`, and a `type` value such as `text_delta`, `tool_call_start`, `tool_result`, `text_done`, or `done`.

If `PRODUCTHUNT_API_TOKEN` is not supplied, the agent gracefully falls back to empty datasets while still allowing reasoning and the confetti tool.

## Development Notes

- The knowledge agent persists markdown artefacts to `knowledge_agent/data/knowledge/<namespace>` and vector embeddings to `knowledge_agent/data/chroma/<namespace>`.
- Both services reuse the shared `OPENAI_API_KEY`. Override individual model choices with `KNOWLEDGE_OPENAI_MODEL` or `PRODUCT_OPENAI_MODEL`.
- Streaming responses are newline-delimited JSON events using `text_delta`, `tool_call_*`, `tool_result`, `text_done`, and `done`, matching the CometChat Agentic Interface expectations.
- To run both services simultaneously, start them on different ports (e.g. 8000 and 8001) within the same virtual environment.
