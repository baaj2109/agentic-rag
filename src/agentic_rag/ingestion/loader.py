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
    @staticmethod
    async def load_text(path: str | Path) -> list[Document]:
        path = Path(path)
        content = path.read_text(encoding="utf-8")
        return [Document(content=content, source=str(path), metadata={"type": "text"})]

    @staticmethod
    async def load_markdown(path: str | Path) -> list[Document]:
        path = Path(path)
        content = path.read_text(encoding="utf-8")
        return [Document(content=content, source=str(path), metadata={"type": "markdown"})]

    @staticmethod
    async def load_pdf(path: str | Path) -> list[Document]:
        path = Path(path)
        reader = PdfReader(str(path))
        pages = []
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
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "header"]):
                tag.decompose()
            text = soup.get_text(separator="\n", strip=True)
            return [Document(content=text, source=url, metadata={"type": "web", "url": url})]

    @staticmethod
    async def load_directory(path: str | Path) -> list[Document]:
        path = Path(path)
        docs: list[Document] = []
        for file in path.rglob("*"):
            if file.is_file() and not any(p.startswith(".") for p in file.relative_to(path).parts):
                ext = file.suffix.lower()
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
        return await DocumentLoader.load_text(p)
