from __future__ import annotations

from agentic_rag.models.schemas import Query
from agentic_rag.storage.vector_store import VectorStore


async def retrieve(self: object, query: str) -> str:
    """Search the vector knowledge base by semantic similarity.

    Embeds the query, retrieves the top-5 matching chunks, and falls back
    to a dense-only search when the embedding-augmented query yields no
    results.

    Args:
        query: Natural-language search query.

    Returns:
        Formatted chunk results with source metadata, or a "no results" message.
    """
    embed = await self.embeddings.embed([query])
    chunks = self.store.search(Query(text=query, top_k=5), embeddings=embed)
    if not chunks:
        # 向量搜尋無結果時，降級為純文字的稠密搜尋
        chunks = self.store.search(Query(text=query, top_k=3))
    if not chunks:
        return "[KNOWLEDGE BASE] No relevant documents found."
    result = []
    for i, c in enumerate(chunks):
        src = c.metadata.get("source", "unknown")
        result.append(f"[{i + 1}] (source: {src})\n{c.content[:1500]}")
    return f"[KNOWLEDGE BASE] Retrieved {len(chunks)} relevant chunks from the knowledge base:\n\n" + "\n\n---\n\n".join(result)
