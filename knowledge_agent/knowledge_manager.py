from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from agno.agent import Agent
from agno.knowledge.embedder.openai import OpenAIEmbedder
from agno.knowledge.knowledge import Knowledge
from agno.models.openai import OpenAIChat
from agno.vectordb.chroma import ChromaDb
from fastapi import UploadFile

from .config import KnowledgeAgentSettings, get_settings
from .ingestion import (
    IngestedDocument,
    collect_documents,
    hash_content,
    normalize_namespace,
)


@dataclass
class NamespaceContext:
    """Holds per-namespace state for knowledge retrieval and persistence."""

    name: str
    knowledge: Knowledge
    directory: Path
    chroma_path: Path
    document_hashes: set[str]
    lock: asyncio.Lock


class KnowledgeManager:
    """Facade that owns namespace-backed knowledge bases and orchestrates ingestion/search."""

    def __init__(self, settings: Optional[KnowledgeAgentSettings] = None) -> None:
        self.settings = settings or get_settings()
        self._namespaces: Dict[str, NamespaceContext] = {}
        self._namespaces_lock = asyncio.Lock()

    async def ingest(
        self,
        *,
        namespace: Optional[str],
        raw_sources: Optional[Sequence[Union[str, Dict[str, Any]]]],
        uploads: Optional[Sequence[UploadFile]],
    ) -> Dict[str, Any]:
        """Parse, normalise, and persist sources into the knowledge namespace."""

        normalised = normalize_namespace(namespace)
        ctx = await self._get_namespace(normalised)

        documents, parse_errors = await collect_documents(raw_sources, uploads, self.settings, normalised)
        saved: List[Dict[str, Any]] = []
        skipped: List[Dict[str, Any]] = []
        errors: List[Dict[str, Any]] = list(parse_errors)

        async with ctx.lock:
            for document in documents:
                document.metadata.setdefault("namespace", normalised)
                document.metadata.setdefault("hash", document.hash)

                if document.hash in ctx.document_hashes:
                    skipped.append(
                        {
                            "title": document.title,
                            "reason": "duplicate-content",
                            "hash": document.hash,
                        }
                    )
                    continue

                persisted, reason = self._write_document(ctx.directory, document)
                if not persisted:
                    skipped.append(
                        {
                            "title": document.title,
                            "reason": reason or "duplicate-file",
                            "hash": document.hash,
                        }
                    )
                    continue

                try:
                    await ctx.knowledge.add_content_async(
                        name=document.title,
                        path=str(persisted),
                        metadata=document.metadata,
                        skip_if_exists=True,
                    )
                    ctx.document_hashes.add(document.hash)
                    saved.append(
                        {
                            "title": document.title,
                            "hash": document.hash,
                            "path": str(persisted),
                            "source": document.source,
                        }
                    )
                except Exception as exc:  # pragma: no cover - defensive logging
                    errors.append(
                        {
                            "title": document.title,
                            "error": f"Failed to index document: {exc}",
                            "hash": document.hash,
                        }
                    )
                    try:
                        persisted.unlink()
                    except OSError:
                        pass

        return {
            "namespace": normalised,
            "saved": saved,
            "skipped": skipped,
            "errors": errors,
        }

    async def search(
        self,
        *,
        namespace: Optional[str],
        query: str,
        max_results: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Search the namespace knowledge base and return serialisable documents."""

        normalised = normalize_namespace(namespace)
        ctx = await self._get_namespace(normalised)

        query_text = query.strip()
        if not query_text:
            return {
                "namespace": normalised,
                "query": query,
                "results": [],
                "error": "Provide a non-empty query.",
            }

        try:
            documents = await ctx.knowledge.async_search(
                query=query_text, max_results=max_results or self.settings.max_tool_results
            )
        except Exception as exc:  # pragma: no cover
            return {
                "namespace": normalised,
                "query": query_text,
                "results": [],
                "error": f"Search failed: {exc}",
            }

        results: List[Dict[str, Any]] = []
        for doc in documents:
            metadata = dict(doc.meta_data or {})
            hash_value = metadata.get("hash") or hash_content(doc.content)
            distance = metadata.get("distances")
            results.append(
                {
                    "title": doc.name or metadata.get("filename") or "Untitled",
                    "content": doc.content,
                    "hash": hash_value,
                    "metadata": metadata,
                    "score": self._distance_to_score(distance),
                }
            )

        return {
            "namespace": normalised,
            "query": query_text,
            "results": results,
        }

    async def create_agent(self, *, namespace: Optional[str]) -> Agent:
        """Initialise an Agno agent bound to the namespace knowledge base."""

        normalised = normalize_namespace(namespace)
        ctx = await self._get_namespace(normalised)

        model = OpenAIChat(
            id=self.settings.openai_model,
            api_key=self.settings.openai_api_key,
            base_url=str(self.settings.base_url) if self.settings.base_url else None,
            temperature=self.settings.temperature,
        )

        agent = Agent(
            name=f"KnowledgeAgent::{normalised}",
            model=model,
            knowledge=ctx.knowledge,
            search_knowledge=True,
            add_knowledge_to_context=True,
            system_prompt=self._build_system_prompt(normalised),
        )
        return agent

    async def _get_namespace(self, namespace: str) -> NamespaceContext:
        async with self._namespaces_lock:
            if namespace in self._namespaces:
                return self._namespaces[namespace]

            directory = self.settings.knowledge_root / namespace
            directory.mkdir(parents=True, exist_ok=True)

            chroma_path = self.settings.chroma_path / namespace
            chroma_path.mkdir(parents=True, exist_ok=True)

            embedder = OpenAIEmbedder(
                id=self.settings.embedding_model,
                api_key=self.settings.openai_api_key,
                base_url=str(self.settings.base_url) if self.settings.base_url else None,
            )

            vector_db = ChromaDb(
                collection=f"{namespace}-documents",
                path=str(chroma_path),
                persistent_client=True,
                embedder=embedder,
            )

            knowledge = Knowledge(
                name=f"{namespace}-knowledge",
                vector_db=vector_db,
                max_results=self.settings.max_tool_results,
            )

            context = NamespaceContext(
                name=namespace,
                knowledge=knowledge,
                directory=directory,
                chroma_path=chroma_path,
                document_hashes=self._load_hashes(directory),
                lock=asyncio.Lock(),
            )

            self._namespaces[namespace] = context
            return context

    @staticmethod
    def _distance_to_score(distance: Optional[Union[float, int]]) -> Optional[float]:
        if distance is None:
            return None
        try:
            distance_value = float(distance)
        except (TypeError, ValueError):
            return None
        return round(1.0 / (1.0 + distance_value), 4)

    def _write_document(self, directory: Path, document: IngestedDocument) -> Tuple[Optional[Path], Optional[str]]:
        filename = f"{document.slug}-{document.hash[:12]}.md"
        path = directory / filename
        if path.exists():
            return None, "already-ingested"
        try:
            path.write_text(document.to_markdown(), encoding="utf-8")
            return path, None
        except OSError as exc:  # pragma: no cover
            return None, f"filesystem-error: {exc}"

    def _load_hashes(self, directory: Path) -> set[str]:
        hashes: set[str] = set()
        if not directory.exists():
            return hashes
        for file_path in directory.glob("*.md"):
            try:
                content = file_path.read_text(encoding="utf-8", errors="ignore")
                hashes.add(hash_content(content))
            except OSError:
                continue
        return hashes

    def _build_system_prompt(self, namespace: str) -> str:
        return (
            "You are Knowledge Agent, a precise documentation assistant.\n"
            f"You operate exclusively on the \"{namespace}\" knowledge namespace.\n"
            "Always call the `search_knowledge_base` tool before answering a user question to gather relevant context.\n"
            "Ground every answer in the retrieved snippets and cite sources at the end using the format "
            "\"Sources: <filename1>, <filename2>\". If no documents are returned, be transparent and suggest "
            "which content should be added to the knowledge base. Do not fabricate information."
        )


__all__ = ["KnowledgeManager"]

