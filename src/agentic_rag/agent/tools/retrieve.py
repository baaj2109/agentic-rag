from __future__ import annotations

from agentic_rag.models.schemas import Query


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
    # 將查詢文字轉為向量表示
    embed = await self.embeddings.embed([query])
    # 以語意向量檢索前 5 個相關片段
    chunks = self.store.search(Query(text=query, top_k=5), embeddings=embed)
    if not chunks:
        # 向量搜尋無結果時，降級為純文字的稠密搜尋
        chunks = self.store.search(Query(text=query, top_k=3))
    if not chunks:
        # 無任何結果時回傳提示訊息
        return "[KNOWLEDGE BASE] No relevant documents found."
    # 組裝檢索結果清單
    result = []
    for i, c in enumerate(chunks):
        # 取得片段來源 metadata
        src = c.metadata.get("source", "unknown")
        # 截取前 1500 字並格式化輸出
        result.append(f"[{i + 1}] (source: {src})\n{c.content[:1500]}")
    # 回傳格式化後的知識庫檢索結果
    return (
        f"[KNOWLEDGE BASE] Retrieved {len(chunks)} relevant chunks from the knowledge base:\n\n"
        + "\n\n---\n\n".join(result)
    )
