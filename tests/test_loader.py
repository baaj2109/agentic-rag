from __future__ import annotations

from pathlib import Path

import pytest

from agentic_rag.ingestion.chunker import TextChunker
from agentic_rag.ingestion.loader import DocumentLoader
from agentic_rag.models.schemas import Document


@pytest.mark.asyncio
async def test_load_text(tmp_path: Path):
    f = tmp_path / "test.txt"
    f.write_text("Hello from text file")
    docs = await DocumentLoader.load_text(str(f))
    assert len(docs) == 1
    assert docs[0].content == "Hello from text file"
    assert docs[0].metadata["type"] == "text"
    assert docs[0].source == str(f)


@pytest.mark.asyncio
async def test_load_markdown(tmp_path: Path):
    f = tmp_path / "readme.md"
    f.write_text("# Title\n\nContent")
    docs = await DocumentLoader.load_markdown(str(f))
    assert len(docs) == 1
    assert "# Title" in docs[0].content
    assert docs[0].metadata["type"] == "markdown"


@pytest.mark.asyncio
async def test_load_dispatch_text(tmp_path: Path):
    f = tmp_path / "notes.txt"
    f.write_text("some notes")
    docs = await DocumentLoader.load(str(f))
    assert len(docs) == 1
    assert docs[0].metadata["type"] == "text"


@pytest.mark.asyncio
async def test_load_dispatch_markdown(tmp_path: Path):
    f = tmp_path / "doc.md"
    f.write_text("# Doc")
    docs = await DocumentLoader.load(str(f))
    assert len(docs) == 1
    assert docs[0].metadata["type"] == "markdown"


@pytest.mark.asyncio
async def test_load_dispatch_unknown_as_text(tmp_path: Path):
    f = tmp_path / "script.py"
    f.write_text("print('hello')")
    docs = await DocumentLoader.load(str(f))
    assert len(docs) == 1
    assert docs[0].metadata["type"] == "text"


@pytest.mark.asyncio
async def test_load_directory(tmp_path: Path):
    (tmp_path / "a.txt").write_text("file a")
    (tmp_path / "b.txt").write_text("file b")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "c.txt").write_text("file c")
    docs = await DocumentLoader.load_directory(str(tmp_path))
    assert len(docs) == 3


@pytest.mark.asyncio
async def test_load_directory_skips_hidden(tmp_path: Path):
    (tmp_path / "visible.txt").write_text("visible")
    hidden = tmp_path / ".hidden"
    hidden.mkdir()
    (hidden / "secret.txt").write_text("secret")
    docs = await DocumentLoader.load_directory(str(tmp_path))
    assert len(docs) == 1
    assert "visible" in docs[0].content


@pytest.mark.asyncio
async def test_load_directory_skips_binary(tmp_path: Path):
    (tmp_path / "readme.txt").write_text("hello")
    (tmp_path / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    docs = await DocumentLoader.load_directory(str(tmp_path))
    assert len(docs) == 1
    assert docs[0].metadata["type"] == "text"


@pytest.mark.asyncio
async def test_load_nonexistent(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        await DocumentLoader.load_text(str(tmp_path / "nope.txt"))


def test_chunker_from_documents(tmp_path: Path):
    (tmp_path / "long.txt").write_text("A" * 5000)
    docs = [Document(content="A" * 5000, source=str(tmp_path / "long.txt"))]
    chunker = TextChunker(chunk_size=512, overlap=64)
    chunks = chunker.chunk_documents(docs)
    assert len(chunks) >= 10
    assert all(isinstance(c.content, str) for c in chunks)
    assert all(c.document_id for c in chunks)
