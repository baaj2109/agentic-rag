from __future__ import annotations

from agentic_rag.models.schemas import Query
from agentic_rag.storage.vector_store import VectorStore


async def retrieve(self, query: str) -> str:
    embed = await self.embeddings.embed([query])
    chunks = self.store.search(Query(text=query, top_k=5), embeddings=embed)
    if not chunks:
        chunks = self.store.search(Query(text=query, top_k=3))
    if not chunks:
        return "[KNOWLEDGE BASE] No relevant documents found."
    result = []
    for i, c in enumerate(chunks):
        src = c.metadata.get("source", "unknown")
        result.append(f"[{i + 1}] (source: {src})\n{c.content[:1500]}")
    return f"[KNOWLEDGE BASE] Retrieved {len(chunks)} relevant chunks from the knowledge base:\n\n" + "\n\n---\n\n".join(result)
