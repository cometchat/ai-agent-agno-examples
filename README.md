# Agno Agent Examples

Replicas of the Vercel knowledge-base and Product Hunt agents, implemented with [Agno](https://docs.agno.com/) and FastAPI.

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

## Knowledge Agent

```bash
uvicorn knowledge_agent.main:app --host 0.0.0.0 --port 8000 --reload
```

Key endpoints:

- `POST /api/tools/ingest` – Ingest text, URLs, or uploads (JSON or multipart).
- `POST /api/tools/searchDocs` – Retrieve relevant documents from the namespace.
- `POST /api/agents/knowledge/generate` – Non-streaming response grounded in retrieved docs.
- `POST /agent` – Server-sent-event stream compatible with CometChat adapters.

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

Streaming example:

```bash
curl -N http://localhost:8000/agent \
  -H "Content-Type: application/json" \
  -d '{
        "threadId": "thread_1",
        "messages": [
          { "role": "user", "content": "Summarise the agent lifecycle." }
        ]
      }'
```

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
- `POST /agent` – SSE stream exposing tool calls, outputs, and final content.

Streaming example:

```bash
curl -N http://localhost:8001/agent \
  -H "Content-Type: application/json" \
  -d '{
        "threadId": "launch-room",
        "messages": [
          { "role": "user", "content": "What were the top launches last week?" }
        ]
      }'
```

If `PRODUCTHUNT_API_TOKEN` is not supplied, the agent gracefully falls back to empty datasets while still allowing reasoning and the confetti tool.

## Development Notes

- The knowledge agent persists markdown artefacts to `knowledge_agent/data/knowledge/<namespace>` and vector embeddings to `knowledge_agent/data/chroma/<namespace>`.
- Both services reuse the shared `OPENAI_API_KEY`. Override individual model choices with `KNOWLEDGE_OPENAI_MODEL` or `PRODUCT_OPENAI_MODEL`.
- SSE responses follow the same JSON structure as the Vercel examples, making the CometChat adapter drop-in compatible.
- To run both services simultaneously, start them on different ports (e.g. 8000 and 8001) within the same virtual environment.
