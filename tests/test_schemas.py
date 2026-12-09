from __future__ import annotations

from agentic_rag.models.schemas import AgentState, Chunk, Document, Query


def test_document_defaults():
    doc = Document(content="hello")
    assert doc.content == "hello"
    assert doc.id == ""
    assert doc.source == ""
    assert doc.metadata == {}


def test_document_with_fields():
    doc = Document(id="d1", content="world", source="test.txt", metadata={"type": "text"})
    assert doc.id == "d1"
    assert doc.source == "test.txt"
    assert doc.metadata == {"type": "text"}


def test_chunk_defaults():
    c = Chunk(content="chunk content", id="c1")
    assert c.content == "chunk content"
    assert c.id == "c1"
    assert c.embedding is None
    assert c.document_id == ""


def test_chunk_with_embedding():
    c = Chunk(content="emb", embedding=[0.1, 0.2, 0.3])
    assert c.embedding == [0.1, 0.2, 0.3]


def test_query_defaults():
    q = Query(text="test query")
    assert q.text == "test query"
    assert q.top_k == 5
    assert q.filters is None


def test_query_custom():
    q = Query(text="search", top_k=10, filters={"type": "pdf"})
    assert q.top_k == 10
    assert q.filters == {"type": "pdf"}


def test_agent_state_defaults():
    s = AgentState(question="what?")
    assert s.question == "what?"
    assert s.messages == []
    assert s.retrieved_chunks == []
    assert s.answer == ""
    assert s.finished is False
    assert s.remaining_steps == 30


def test_agent_state_custom():
    s = AgentState(
        question="why?",
        answer="because",
        finished=True,
        remaining_steps=5,
        messages=[{"role": "user", "content": "hi"}],
    )
    assert s.answer == "because"
    assert s.finished is True
    assert s.remaining_steps == 5
    assert len(s.messages) == 1
