from __future__ import annotations

import hashlib
import uuid
from typing import Any

from agentic_rag.models.schemas import Chunk, Document


class TextChunker:
    """Splits documents into fixed-size overlapping chunks for embedding and retrieval.
    
    Uses recursive splitting to prefer breaking at logical boundaries (paragraphs, 
    sentences, spaces) before resorting to character-count cuts.
    """

    def __init__(self, chunk_size: int = 512, overlap: int = 64):
        self.chunk_size = chunk_size  # 每個 chunk 的字元數
        self.overlap = overlap        # 前後 chunk 之間的重疊字元數
        self.separators = ["\n\n", "\n", ". ", " ", ""]

    def chunk_document(self, doc: Document) -> list[Chunk]:
        """Split a single document into overlapping chunks.

        Args:
            doc: The document to split.

        Returns:
            list[Chunk]: Chunks of up to ``chunk_size`` characters each.
        """
        raw_chunks = self._split_text(doc.content, self.separators)
        
        # 合併小區塊並處理重疊
        final_chunks: list[Chunk] = []
        current_text = ""
        current_start = 0
        
        for i, chunk_text in enumerate(raw_chunks):
            if not chunk_text.strip():
                continue
                
            if len(current_text) + len(chunk_text) > self.chunk_size and current_text:
                # 儲存當前累積的文字為一個 Chunk
                # 使用內容的 Hash 作為 ID 實作等冪性，防止重複索引
                content_hash = hashlib.sha256((doc.source + current_text).encode("utf-8")).hexdigest()
                chunk_id = f"chunk_{content_hash[:32]}"

                final_chunks.append(
                    Chunk(
                        id=chunk_id,
                        content=current_text,
                        metadata={
                            **doc.metadata,
                            "chunk_start": current_start,
                            "source": doc.source,
                        },
                        document_id=doc.id or chunk_id,
                    )
                )
                
                # 處理重疊：保留末尾一部分文字
                overlap_text = current_text[-self.overlap:] if self.overlap > 0 else ""
                # 如果重疊文字本身就超過 chunk_size，則取一部分
                if len(overlap_text) >= self.chunk_size:
                    overlap_text = overlap_text[-self.chunk_size // 2:]
                
                current_start += len(current_text) - len(overlap_text)
                current_text = overlap_text + chunk_text
            else:
                if not current_text:
                    current_start = sum(len(c) for c in raw_chunks[:i])
                current_text += chunk_text

        # 處理最後剩餘的文字
        if current_text.strip():
            content_hash = hashlib.sha256((doc.source + current_text).encode("utf-8")).hexdigest()
            chunk_id = f"chunk_{content_hash[:32]}"
            final_chunks.append(
                Chunk(
                    id=chunk_id,
                    content=current_text,
                    metadata={
                        **doc.metadata,
                        "chunk_start": current_start,
                        "source": doc.source,
                    },
                    document_id=doc.id or chunk_id,
                )
            )
            
        return final_chunks

    def _split_text(self, text: str, separators: list[str]) -> list[str]:
        """Recursively split text using a list of separators."""
        final_chunks = []
        # 找到第一個能用的分隔符
        separator = separators[-1]
        new_separators = []
        for i, s in enumerate(separators):
            if s == "":
                separator = s
                break
            if s in text:
                separator = s
                new_separators = separators[i + 1:]
                break
        
        # 進行切割
        if separator:
            splits = text.split(separator)
        else:
            splits = list(text)
            
        # 遞迴檢查每一段是否超過大小
        for i, s in enumerate(splits):
            if len(s) <= self.chunk_size:
                # 只有當不是最後一個元素時才加上分隔符
                val = s + separator if separator and i < len(splits) - 1 else s
                if val:
                    final_chunks.append(val)
            else:
                if not new_separators:
                    # 沒招了，強行按長度切
                    for i in range(0, len(s), self.chunk_size):
                        final_chunks.append(s[i:i + self.chunk_size])
                else:
                    final_chunks.extend(self._split_text(s, new_separators))
                    
        return final_chunks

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
