from __future__ import annotations

from pathlib import Path

import httpx
from bs4 import BeautifulSoup
from pypdf import PdfReader

from agentic_rag.models.schemas import Document
from agentic_rag.utils import retry

_BINARY_EXTS = frozenset(
    {
        ".pyc",
        ".pyo",
        ".so",
        ".dll",
        ".dylib",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".svg",
        ".ico",
        ".woff",
        ".woff2",
        ".ttf",
        ".otf",
        ".eot",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
        ".7z",
        ".rar",
        ".mp3",
        ".mp4",
        ".avi",
        ".mov",
        ".wav",
        ".flac",
        ".bin",
        ".exe",
        ".o",
        ".obj",
        ".class",
        ".wasm",
    }
)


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
                # 啟發式品質檢查：檢查可列印字元比例
                printable = sum(1 for c in text if c.isprintable() or c.isspace())
                quality_ratio = printable / len(text) if text else 0

                pages.append(
                    Document(
                        content=text,
                        source=f"{path}#page={i + 1}",
                        metadata={
                            "type": "pdf",
                            "page": i + 1,
                            "file": str(path),
                            "extraction_quality": round(quality_ratio, 2),
                            "low_quality_warning": quality_ratio < 0.8,
                        },
                    )
                )
        return pages

    @staticmethod
    async def load_excel(path: str | Path) -> list[Document]:
        """Load an Excel file as a single document.

        Args:
            path: Path to the Excel file.

        Returns:
            list[Document]: A single Document with the file contents.
        """
        path = Path(path)
        from markitdown import MarkItDown  # type:ignore

        md = MarkItDown(enable_plugins=False)
        result = md.convert(str(path))
        return [Document(content=result.text_content, source=str(path), metadata={"type": "excel"})]

    @staticmethod
    async def load_docx(path: str | Path) -> list[Document]:
        """Load a Docx file as a single document.

        Args:
            path: Path to the Docx file.

        Returns:
            list[Document]: A single Document with the file contents.
        """
        path = Path(path)
        from markitdown import MarkItDown  # type:ignore

        md = MarkItDown(enable_plugins=False)
        result = md.convert(str(path))
        return [Document(content=result.text_content, source=str(path), metadata={"type": "docx"})]

    @staticmethod
    @retry(attempts=3, delay=2.0)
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
    async def load_directory(path: str | Path, max_depth: int = 10) -> list[Document]:
        """Recursively load all non-binary files from a directory.

        Skips hidden files (names starting with ``.``) and binary extensions.
        Enforces a maximum recursion depth.

        Args:
            path: Root directory to walk.
            max_depth: Maximum directory depth to traverse (default 10).

        Returns:
            list[Document]: All loadable documents found.
        """
        path = Path(path)
        docs: list[Document] = []
        # 遞迴遍歷目錄中所有檔案
        for file in path.rglob("*"):
            # 檢查深度
            try:
                depth = len(file.relative_to(path).parts)
            except ValueError:
                depth = 0

            if depth > max_depth:
                continue

            if file.is_file() and not any(p.startswith(".") for p in file.relative_to(path).parts):
                ext = file.suffix.lower()
                # 跳過二進位檔案（圖片、壓縮檔等）
                if ext in _BINARY_EXTS:
                    continue
                try:
                    if ext in (".md", ".mdx"):
                        docs.extend(await DocumentLoader.load_markdown(file))
                    elif ext == ".pdf":
                        docs.extend(await DocumentLoader.load_pdf(file))
                    elif ext == ".docx":
                        docs.extend(await DocumentLoader.load_docx(file))
                    elif ext == ".xlsx":
                        docs.extend(await DocumentLoader.load_excel(file))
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
        if ext == ".docx":
            return await DocumentLoader.load_docx(p)
        if ext == ".xlsx":
            return await DocumentLoader.load_excel(p)
        # 預設當作純文字處理
        return await DocumentLoader.load_text(p)
