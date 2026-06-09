from __future__ import annotations

from agentic_rag.ingestion.chunker import TextChunker
from agentic_rag.models.schemas import Document


def test_chunk_single_small():
    doc = Document(content="Hello world", source="test.txt")
    chunker = TextChunker(chunk_size=512, overlap=64)
    chunks = chunker.chunk_documents([doc])
    assert len(chunks) == 1
    assert chunks[0].content == "Hello world"
    assert chunks[0].metadata["source"] == "test.txt"


def test_chunk_splits_long_text():
    text = "A" * 2000
    doc = Document(content=text, source="long.txt")
    chunker = TextChunker(chunk_size=512, overlap=64)
    chunks = chunker.chunk_documents([doc])
    assert len(chunks) >= 4
    assert len(chunks[0].content) == 512
    assert chunks[0].metadata["chunk_start"] == 0


def test_chunk_overlap():
    text = "X" * 1000
    doc = Document(content=text)
    chunker = TextChunker(chunk_size=300, overlap=50)
    chunks = chunker.chunk_documents([doc])
    expected_first = 300
    expected_second = 300 - 50
    assert chunks[1].metadata["chunk_start"] == expected_second


def test_chunk_empty_content():
    doc = Document(content="")
    chunker = TextChunker()
    chunks = chunker.chunk_documents([doc])
    assert len(chunks) == 0


def test_chunk_whitespace_only():
    doc = Document(content="   \n\n   ")
    chunker = TextChunker()
    chunks = chunker.chunk_documents([doc])
    assert len(chunks) == 0


def test_chunk_multiple_documents():
    docs = [
        Document(content="Short doc", source="a.txt"),
        Document(content="Another short", source="b.txt"),
    ]
    chunker = TextChunker(chunk_size=512, overlap=64)
    chunks = chunker.chunk_documents(docs)
    assert len(chunks) == 2
    assert chunks[0].metadata["source"] == "a.txt"
    assert chunks[1].metadata["source"] == "b.txt"


def test_chunk_custom_id():
    doc = Document(id="my_doc", content="Custom id content")
    chunker = TextChunker()
    chunks = chunker.chunk_documents([doc])
    assert len(chunks) == 1
    assert chunks[0].document_id == "my_doc"


def test_chunk_exact_boundary():
    text = "A" * 512
    doc = Document(content=text)
    chunker = TextChunker(chunk_size=512, overlap=0)
    chunks = chunker.chunk_documents([doc])
    assert len(chunks) == 1
    assert len(chunks[0].content) == 512
