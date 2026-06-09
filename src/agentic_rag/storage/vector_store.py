from __future__ import annotations

import uuid
from pathlib import Path

import chromadb

from agentic_rag.config import settings
from agentic_rag.models.schemas import Chunk, Query


class VectorStore:
    """ChromaDB-based vector store for document chunk storage and semantic search.

    Supports both local ``PersistentClient`` (single-machine) and
    ``HttpClient`` (centralised ChromaDB server for multi-machine setups).
    """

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
        """Insert chunks into the vector store in batches.

        Args:
            chunks: Chunks to insert.
            embeddings: Pre-computed embeddings. If None, Chroma will compute them.
        """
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
        """Search the vector store for chunks similar to the query.

        Args:
            query: Search parameters including text, top_k, and optional filters.
            embeddings: Pre-computed query embedding. If None, Chroma embeds the query text.

        Returns:
            list of Chunk objects ordered by relevance.
        """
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
        """Drop the current collection and re-create it empty."""
        try:
            self.client.delete_collection(self.collection.name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection.name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        """Return the total number of chunks in the collection.

        Returns:
            int: Chunk count.
        """
        return self.collection.count()
