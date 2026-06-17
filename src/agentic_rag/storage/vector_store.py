from __future__ import annotations

import threading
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

    _client_cache: dict[str, chromadb.ClientAPI] = {}
    _lock = threading.Lock()

    def __init__(self, collection_name: str = "documents"):
        """Initialize the VectorStore client and collection.

        Args:
            collection_name: Name of the collection to use. Defaults to "documents".
        """
        # 根據設定選擇 ChromaDB 連線模式，並使用快取避免重複建立 Client
        cache_key = f"{settings.vector_store_type}:{settings.chroma_host}:{settings.chroma_port}:{settings.chroma_persist_dir}"
        
        with VectorStore._lock:
            if cache_key in VectorStore._client_cache:
                self.client = VectorStore._client_cache[cache_key]
            else:
                if settings.vector_store_type == "http":
                    self.client = chromadb.HttpClient(
                        host=settings.chroma_host,
                        port=settings.chroma_port,
                    )
                else:
                    # 本地持久化儲存
                    persist = str(Path(settings.chroma_persist_dir).absolute())
                    self.client = chromadb.PersistentClient(path=persist)
                VectorStore._client_cache[cache_key] = self.client

        # 取得或建立 collection，使用餘弦相似度作為距離度量
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    MAX_BATCH_SIZE = 4161  # ChromaDB 批次寫入上限
    DISTANCE_THRESHOLD = 0.5  # 相似度門檻（餘弦距離，越小越相關）

    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]] | None = None):
        """Insert chunks into the vector store in batches.

        Args:
            chunks: Chunks to insert.
            embeddings: Pre-computed embeddings. If None, Chroma will compute them.
        """
        ids = [c.id or str(uuid.uuid4()) for c in chunks]
        documents = [c.content for c in chunks]
        metadatas = [c.metadata or None for c in chunks]

        # 分批寫入以避免超過 ChromaDB 的單次請求限制（例如 ID 數量限制）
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
        # 優先使用預先計算好的向量嵌入
        if embeddings:
            kwargs["query_embeddings"] = embeddings
        else:
            kwargs["query_texts"] = [query.text]

        if query.filters:
            kwargs["where"] = query.filters

        result = self.collection.query(**kwargs)

        # 將 ChromaDB 回傳的結果轉換為 Chunk 物件
        chunks: list[Chunk] = []
        if result["ids"] and result["ids"][0]:
            for i, doc_id in enumerate(result["ids"][0]):
                distance = result["distances"][0][i] if result["distances"] else 0
                # 過濾掉相關性過低的片段
                if distance > self.DISTANCE_THRESHOLD:
                    continue

                chunks.append(
                    Chunk(
                        id=doc_id,
                        content=result["documents"][0][i],
                        metadata=result["metadatas"][0][i] or {} if result["metadatas"] else {},
                    )
                )
        return chunks

    def reset(self):
        """Reset the vector store by deleting and re-creating the collection."""
        self.delete_collection()

    def delete_collection(self):
        """Drop the current collection and re-create it empty."""
        try:
            self.client.delete_collection(self.collection.name)
        except Exception:
            pass
        # 刪除後重新建立空 collection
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
