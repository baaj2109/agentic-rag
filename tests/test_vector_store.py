from __future__ import annotations

import os
import tempfile

import pytest

from agentic_rag.models.schemas import Chunk, Query
from agentic_rag.storage.vector_store import VectorStore


@pytest.fixture
def store():
    old = os.environ.get("CHROMA_PERSIST_DIR")
    tmp = tempfile.mkdtemp()
    os.environ["CHROMA_PERSIST_DIR"] = tmp
    os.environ["VECTOR_STORE_TYPE"] = "local"
    vs = VectorStore("test_collection")
    yield vs
    vs.delete_collection()
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    if old:
        os.environ["CHROMA_PERSIST_DIR"] = old
    else:
        del os.environ["CHROMA_PERSIST_DIR"]


@pytest.mark.asyncio
async def test_add_and_count(store: VectorStore):
    assert store.count() == 0
    chunks = [Chunk(content="hello", id="c1"), Chunk(content="world", id="c2")]
    store.add_chunks(chunks)
    assert store.count() == 2


@pytest.mark.asyncio
async def test_search_empty(store: VectorStore):
    results = store.search(Query(text="anything"))
    assert results == []


@pytest.mark.asyncio
async def test_search_with_text(store: VectorStore):
    chunks = [
        Chunk(content="The quick brown fox", id="c1"),
        Chunk(content="lazy dog sleeping", id="c2"),
    ]
    store.add_chunks(chunks)
    results = store.search(Query(text="fox", top_k=5))
    assert len(results) >= 1
    assert any("fox" in c.content for c in results)


@pytest.mark.asyncio
async def test_add_batch_exceeds_limit(store: VectorStore):
    original = VectorStore.MAX_BATCH_SIZE
    VectorStore.MAX_BATCH_SIZE = 2
    chunks = [Chunk(content=f"chunk {i}", id=f"c{i}") for i in range(5)]
    store.add_chunks(chunks)
    assert store.count() == 5
    VectorStore.MAX_BATCH_SIZE = original


@pytest.mark.asyncio
async def test_delete_and_recreate(store: VectorStore):
    chunks = [Chunk(content="data", id="d1")]
    store.add_chunks(chunks)
    assert store.count() == 1
    store.delete_collection()
    assert store.count() == 0
    store.add_chunks([Chunk(content="new data", id="d2")])
    assert store.count() == 1


@pytest.mark.asyncio
async def test_add_chunks_auto_id(store: VectorStore):
    chunks = [Chunk(content="no id"), Chunk(content="also no id")]
    store.add_chunks(chunks)
    assert store.count() == 2


@pytest.mark.asyncio
async def test_search_with_embeddings(store: VectorStore):
    chunks = [
        Chunk(content="cat sat on mat", id="e1"),
        Chunk(content="dog ran in park", id="e2"),
    ]
    store.add_chunks(chunks)
    results = store.search(Query(text="cat", top_k=5))
    assert len(results) > 0


@pytest.mark.asyncio
async def test_search_with_filters(store: VectorStore):
    chunks = [
        Chunk(content="pdf content", id="p1", metadata={"type": "pdf"}),
        Chunk(content="text content", id="t1", metadata={"type": "text"}),
    ]
    store.add_chunks(chunks)
    results = store.search(Query(text="content", top_k=5, filters={"type": "pdf"}))
    assert len(results) >= 1
    assert all(c.metadata.get("type") == "pdf" for c in results)
