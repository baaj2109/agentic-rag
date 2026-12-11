from __future__ import annotations

import hashlib

from agentic_rag.models.schemas import Chunk, Document


class TextChunker:
    """Splits documents into fixed-size overlapping chunks for embedding and retrieval.

    Uses recursive splitting to prefer breaking at logical boundaries (paragraphs,
    sentences, spaces) before resorting to character-count cuts.
    """

    def __init__(self, chunk_size: int = 512, overlap: int = 64):
        self.chunk_size = chunk_size  # 每個 chunk 的字元數
        self.overlap = overlap  # 前後 chunk 之間的重疊字元數
        self.separators = ["\n\n", "\n", ". ", " ", ""]  # 遞迴切割使用的分隔符優先順序

    def chunk_document(self, doc: Document) -> list[Chunk]:
        """Split a single document into overlapping chunks.

        Args:
            doc: The document to split.

        Returns:
            list[Chunk]: Chunks of up to ``chunk_size`` characters each.
        """
        raw_chunks = self._split_text(doc.content, self.separators)  # 先以分隔符遞迴切割文字

        # 合併小區塊並處理重疊
        final_chunks: list[Chunk] = []  # 最終輸出的 Chunk 清單
        current_text = ""  # 目前累積的文字
        current_start = 0  # 目前累積文字的起始位置

        for i, chunk_text in enumerate(raw_chunks):
            if not chunk_text.strip():  # 跳過空白片段
                continue

            if len(current_text) + len(chunk_text) > self.chunk_size and current_text:  # 超過大小則儲存當前區塊
                # 儲存當前累積的文字為一個 Chunk
                # 使用內容的 Hash 作為 ID 實作等冪性，防止重複索引
                content_hash = hashlib.sha256((doc.source + current_text).encode("utf-8")).hexdigest()
                chunk_id = f"chunk_{content_hash[:32]}"

                final_chunks.append(
                    Chunk(
                        id=chunk_id,
                        content=current_text,
                        metadata={**doc.metadata, "chunk_start": current_start, "source": doc.source},
                        document_id=doc.id or chunk_id,
                    )
                )

                # 處理重疊：保留末尾一部分文字
                overlap_text = current_text[-self.overlap :] if self.overlap > 0 else ""  # 取末尾 overlap 字元
                # 如果重疊文字本身就超過 chunk_size，則取一部分
                if len(overlap_text) >= self.chunk_size:
                    overlap_text = overlap_text[-self.chunk_size // 2 :]  # 避免重疊過長

                current_start += len(current_text) - len(overlap_text)  # 推進起始位置
                current_text = overlap_text + chunk_text  # 以重疊文字接續新片段
            else:
                if not current_text:
                    current_start = sum(len(c) for c in raw_chunks[:i])  # 計算當前起始位置
                current_text += chunk_text  # 累積文字

        # 處理最後剩餘的文字
        if current_text.strip():
            content_hash = hashlib.sha256((doc.source + current_text).encode("utf-8")).hexdigest()  # 內容 Hash 作為 ID
            chunk_id = f"chunk_{content_hash[:32]}"  # 取前 32 字元組成 ID
            final_chunks.append(
                Chunk(
                    id=chunk_id,
                    content=current_text,
                    metadata={**doc.metadata, "chunk_start": current_start, "source": doc.source},
                    document_id=doc.id or chunk_id,
                )
            )

        return final_chunks  # 回傳所有 Chunk

    def _split_text(self, text: str, separators: list[str]) -> list[str]:
        """Recursively split text using a list of separators."""
        final_chunks = []  # 儲存切割結果
        # 找到第一個能用的分隔符
        separator = separators[-1]  # 預設使用最後一個分隔符
        new_separators = []  # 剩餘分隔符
        for i, s in enumerate(separators):
            if s == "":
                separator = s
                break
            if s in text:
                separator = s  # 找到可用分隔符
                new_separators = separators[i + 1 :]  # 後續更細的分隔符
                break

        # 進行切割
        if separator:
            splits = text.split(separator)  # 依分隔符切割
        else:
            splits = list(text)  # 無分隔符則逐字切割

        # 遞迴檢查每一段是否超過大小
        for i, s in enumerate(splits):
            if len(s) <= self.chunk_size:
                # 只有當不是最後一個元素時才加上分隔符
                val = s + separator if separator and i < len(splits) - 1 else s  # 還原分隔符
                if val:
                    final_chunks.append(val)
            else:
                if not new_separators:
                    # 沒招了，強行按長度切
                    for i in range(0, len(s), self.chunk_size):
                        final_chunks.append(s[i : i + self.chunk_size])  # 強制固定長度切割
                else:
                    final_chunks.extend(self._split_text(s, new_separators))  # 遞迴使用下一層分隔符

        return final_chunks  # 回傳切割結果

    def chunk_documents(self, docs: list[Document]) -> list[Chunk]:
        """Split multiple documents into chunks.

        Args:
            docs: Documents to split.

        Returns:
            list[Chunk]: All chunks across all documents.
        """
        chunks: list[Chunk] = []  # 累積所有文件的 Chunk
        for doc in docs:
            chunks.extend(self.chunk_document(doc))  # 逐文件切割
        return chunks  # 回傳所有 Chunk
