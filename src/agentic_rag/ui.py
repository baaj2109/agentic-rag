from __future__ import annotations

import asyncio
from pathlib import Path

import streamlit as st

from agentic_rag.agent.graph import AgentGraph
from agentic_rag.config import settings
from agentic_rag.ingestion.chunker import TextChunker
from agentic_rag.ingestion.loader import DocumentLoader
from agentic_rag.llm.client import EmbeddingClient
from agentic_rag.storage.vector_store import VectorStore

st.set_page_config(page_title="Agentic RAG", layout="wide")
st.title("Agentic RAG")


def run_async(coro):
    """Run an async coroutine synchronously (helper for Streamlit's sync execution model)."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    return loop.run_until_complete(coro)


# 初始化 session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "graph" not in st.session_state:
    st.session_state.graph = AgentGraph()
if "store" not in st.session_state:
    st.session_state.store = VectorStore()
if "embeddings" not in st.session_state:
    st.session_state.embeddings = EmbeddingClient()


with st.sidebar:
    st.header("Settings")
    st.text(f"LLM: {settings.llm_provider}/{settings.llm_model}")
    st.text(f"Embedding: {settings.embedding_provider}/{settings.embedding_model}")
    chunks_count = st.session_state.store.count()
    st.text(f"Chunks: {chunks_count}")

    st.header("Index Documents")
    source = st.text_input("File path / URL")
    col1, col2 = st.columns(2)
    chunk_size = col1.number_input("Chunk size", 128, 2048, 512)
    overlap = col2.number_input("Overlap", 0, 512, 64)

    if st.button("Index", use_container_width=True) and source:
        with st.spinner("Indexing..."):
            docs = run_async(DocumentLoader.load(source))
            chunker = TextChunker(chunk_size=chunk_size, overlap=overlap)
            chunks = chunker.chunk_documents(docs)
            texts = [c.content for c in chunks]
            embeds = run_async(st.session_state.embeddings.embed(texts))
            st.session_state.store.add_chunks(chunks, embeddings=embeds)
        st.success(f"Indexed {len(chunks)} chunks")
        st.rerun()

    uploaded = st.file_uploader("Upload file", accept_multiple_files=True, key="file_uploader")
    if uploaded:
        import uuid

        for f in uploaded:
            temp = Path(f"/tmp/{uuid.uuid4()}_{f.name}")
            temp.write_bytes(f.read())
            with st.spinner(f"Indexing {f.name}..."):
                docs = run_async(DocumentLoader.load(str(temp)))
                chunker = TextChunker(chunk_size=chunk_size, overlap=overlap)
                chunks = chunker.chunk_documents(docs)
                texts = [c.content for c in chunks]
                embeds = run_async(st.session_state.embeddings.embed(texts))
                st.session_state.store.add_chunks(chunks, embeddings=embeds)
            temp.unlink()
        st.success(f"Indexed {len(uploaded)} file(s)")
        st.session_state.file_uploader = []
        st.rerun()

    if st.button("Reset Store", use_container_width=True):
        st.session_state.store.delete_collection()
        st.session_state.messages = []
        st.rerun()


# 顯示歷史訊息
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg:
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.text(s)
        if "steps" in msg:
            with st.expander("ReAct trace"):
                for s in msg["steps"]:
                    role = s.get("role", "")
                    tool = s.get("tool")
                    label = f"[{role}] → {tool}" if tool else f"[{role}] {s.get('content', '')[:100]}"
                    st.text(label)

# 處理使用者輸入
if question := st.chat_input("Ask a question..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = run_async(
                st.session_state.graph.query(question)
            )
        st.markdown(result.answer)
        # 從 state 中提取來源和追蹤步驟
        sources = [c.metadata.get("source", "") for c in result.retrieved_chunks]
        steps = [
            {
                "role": m.get("role"),
                "content": m.get("content", "")[:200],
                "tool": m["function"]["name"] if m.get("tool_calls") else None,
            }
            for m in result.messages
            if m.get("role") in ("assistant", "tool")
        ]
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": result.answer,
                "sources": sources,
                "steps": steps,
            }
        )

        if sources:
            with st.expander("Sources"):
                for s in sources:
                    st.text(s)
        if steps:
            with st.expander("ReAct steps"):
                for s in steps:
                    role = s["role"]
                    tool = s.get("tool")
                    label = f"[{role}] → {tool}" if tool else f"[{role}] {s['content'][:100]}"
                    st.text(label)


