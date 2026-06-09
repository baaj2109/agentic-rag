from __future__ import annotations

import uuid
from typing import Any

from agentic_rag.models.schemas import Chunk, Document


class TextChunker:
    """Splits documents into fixed-size overlapping chunks for embedding and retrieval."""

    def __init__(self, chunk_size: int = 512, overlap: int = 64):
        self.chunk_size = chunk_size  # 每個 chunk 的字元數
        self.overlap = overlap        # 前後 chunk 之間的重疊字元數

    def chunk_document(self, doc: Document) -> list[Chunk]:
        """Split a single document into overlapping chunks.

        Args:
            doc: The document to split.

        Returns:
            list[Chunk]: Chunks of up to ``chunk_size`` characters each.
        """
        chunks: list[Chunk] = []
        text = doc.content
        start = 0
        # 用滑動視窗方式切割文字
        while start < len(text):
            end = start + self.chunk_size
            chunk_text = text[start:end]
            # 跳過空白區塊
            if not chunk_text.strip():
                start = end
                continue
            chunk_id = str(uuid.uuid4())
            chunks.append(
                Chunk(
                    id=chunk_id,
                    content=chunk_text,
                    metadata={
                        **doc.metadata,
                        "chunk_start": start,  # 記錄此 chunk 在原文件中的起始位置
                        "source": doc.source,
                    },
                    document_id=doc.id or chunk_id,
                )
            )
            # 下一次起點 = 目前起點 + chunk_size - overlap（形成重疊）
            start += self.chunk_size - self.overlap
        return chunks

    def chunk_documents(self, docs: list[Document]) -> list[Chunk]:
        """Split multiple documents into chunks.

        Args:
            docs: Documents to split.

        Returns:
            list[Chunk]: All chunks across all documents.
        """
        chunks: list[Chunk] = []
        for doc in docs:
            chunks.extend(self.chunk_document(doc))
        return chunks
