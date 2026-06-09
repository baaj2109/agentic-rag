from __future__ import annotations

import uuid
from pathlib import Path

import chromadb

from agentic_rag.config import settings
from agentic_rag.models.schemas import Chunk, Query


class VectorStore:
    def __init__(self, collection_name: str = "documents"):
        if settings.vector_store_type == "http":
            self.client = chromadb.HttpClient(
                host=settings.chroma_host,
                port=settings.chroma_port,
            )
        else:
            persist = str(Path(settings.chroma_persist_dir).absolute())
            self.client = chromadb.PersistentClient(path=persist)

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    MAX_BATCH_SIZE = 4161

    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]] | None = None):
        ids = [c.id or str(uuid.uuid4()) for c in chunks]
        documents = [c.content for c in chunks]
        metadatas = [c.metadata or None for c in chunks]

        for i in range(0, len(ids), self.MAX_BATCH_SIZE):
            end = i + self.MAX_BATCH_SIZE
            self.collection.add(
                ids=ids[i:end],
                documents=documents[i:end],
                metadatas=metadatas[i:end],
                embeddings=embeddings[i:end] if embeddings else None,
            )

    def search(self, query: Query, embeddings: list[list[float]] | None = None) -> list[Chunk]:
        kwargs = {
            "n_results": query.top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if embeddings:
            kwargs["query_embeddings"] = embeddings
        else:
            kwargs["query_texts"] = [query.text]

        if query.filters:
            kwargs["where"] = query.filters

        result = self.collection.query(**kwargs)

        chunks: list[Chunk] = []
        if result["ids"]:
            for i, doc_id in enumerate(result["ids"][0]):
                chunks.append(
                    Chunk(
                        id=doc_id,
                        content=result["documents"][0][i],
                        metadata=result["metadatas"][0][i] or {} if result["metadatas"] else {},
                    )
                )
        return chunks

    def delete_collection(self):
        try:
            self.client.delete_collection(self.collection.name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection.name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return self.collection.count()
