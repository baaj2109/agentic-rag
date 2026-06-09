from __future__ import annotations

from pathlib import Path

import httpx
from bs4 import BeautifulSoup
from pypdf import PdfReader

from agentic_rag.models.schemas import Document

_BINARY_EXTS = frozenset({
    ".pyc", ".pyo", ".so", ".dll", ".dylib",
    ".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico",
    ".woff", ".woff2", ".ttf", ".otf", ".eot",
    ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".rar",
    ".mp3", ".mp4", ".avi", ".mov", ".wav", ".flac",
    ".bin", ".exe", ".o", ".obj", ".class", ".wasm",
    ".pdf",
})


class DocumentLoader:
    """Load documents from text files, Markdown, PDFs, web pages, or entire directories."""

    @staticmethod
    async def load_text(path: str | Path) -> list[Document]:
        """Load a plain-text file as a single document.

        Args:
            path: Path to the text file.

        Returns:
            list[Document]: A single Document with the file contents.
        """
        path = Path(path)
        content = path.read_text(encoding="utf-8")
        return [Document(content=content, source=str(path), metadata={"type": "text"})]

    @staticmethod
    async def load_markdown(path: str | Path) -> list[Document]:
        """Load a Markdown file as a single document.

        Args:
            path: Path to the markdown file.

        Returns:
            list[Document]: A single Document with the file contents.
        """
        path = Path(path)
        content = path.read_text(encoding="utf-8")
        return [Document(content=content, source=str(path), metadata={"type": "markdown"})]

    @staticmethod
    async def load_pdf(path: str | Path) -> list[Document]:
        """Load a PDF file, extracting each page as a separate document.

        Args:
            path: Path to the PDF file.

        Returns:
            list[Document]: One Document per non-empty page.
        """
        path = Path(path)
        reader = PdfReader(str(path))
        pages = []
        # 逐頁提取文字，跳過空白頁
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text.strip():
                pages.append(
                    Document(
                        content=text,
                        source=f"{path}#page={i + 1}",
                        metadata={"type": "pdf", "page": i + 1, "file": str(path)},
                    )
                )
        return pages

    @staticmethod
    async def load_web(url: str) -> list[Document]:
        """Fetch a web page and extract its readable text content.

        Strips script, style, nav, footer, and header elements.

        Args:
            url: The URL to fetch.

        Returns:
            list[Document]: A single Document with the extracted text.
        """
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            # 移除網頁中不相關的元素
            for tag in soup(["script", "style", "nav", "footer", "header"]):
                tag.decompose()
            text = soup.get_text(separator="\n", strip=True)
            return [Document(content=text, source=url, metadata={"type": "web", "url": url})]

    @staticmethod
    async def load_directory(path: str | Path) -> list[Document]:
        """Recursively load all non-binary files from a directory.

        Skips hidden files (names starting with ``.``) and binary extensions.

        Args:
            path: Root directory to walk.

        Returns:
            list[Document]: All loadable documents found.
        """
        path = Path(path)
        docs: list[Document] = []
        # 遞迴遍歷目錄中所有檔案
        for file in path.rglob("*"):
            if file.is_file() and not any(p.startswith(".") for p in file.relative_to(path).parts):
                ext = file.suffix.lower()
                # 跳過二進位檔案（圖片、壓縮檔等）
                if ext in _BINARY_EXTS:
                    continue
                try:
                    if ext in (".md", ".mdx"):
                        docs.extend(await DocumentLoader.load_markdown(file))
                    else:
                        docs.extend(await DocumentLoader.load_text(file))
                except Exception as e:
                    print(f"Skip {file}: {e}")
        return docs

    @staticmethod
    async def load(path_or_url: str) -> list[Document]:
        """Auto-detect source type and load it.

        Supports URLs, directories, PDFs, Markdown, and plain text files.

        Args:
            path_or_url: File path, directory path, or URL.

        Returns:
            list[Document]: The loaded documents.
        """
        # 根據路徑前綴或副檔名自動選擇載入方式
        if path_or_url.startswith(("http://", "https://")):
            return await DocumentLoader.load_web(path_or_url)
        p = Path(path_or_url)
        if p.is_dir():
            return await DocumentLoader.load_directory(p)
        ext = p.suffix.lower()
        if ext == ".pdf":
            return await DocumentLoader.load_pdf(p)
        if ext in (".md", ".mdx"):
            return await DocumentLoader.load_markdown(p)
        # 預設當作純文字處理
        return await DocumentLoader.load_text(p)
