from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from agentic_rag.agent.graph import AgentGraph
from agentic_rag.config import settings
from agentic_rag.ingestion.chunker import TextChunker
from agentic_rag.ingestion.loader import DocumentLoader
from agentic_rag.llm.client import EmbeddingClient
from agentic_rag.models.schemas import Document
from agentic_rag.storage.vector_store import VectorStore


class QueryRequest(BaseModel):
    question: str
    thread_id: str | None = None


class QueryResponse(BaseModel):
    answer: str
    steps: list[dict]
    sources: list[str]
    finished: bool


class IndexRequest(BaseModel):
    source: str
    chunk_size: int = 512
    chunk_overlap: int = 64


class IndexResponse(BaseModel):
    chunks_count: int
    source: str


class StatsResponse(BaseModel):
    total_chunks: int
    provider: str
    model: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.graph = AgentGraph()
    app.state.store = VectorStore()
    app.state.embeddings = EmbeddingClient()
    yield


app = FastAPI(title="Agentic RAG API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/stats", response_model=StatsResponse)
async def stats():
    store: VectorStore = app.state.store
    total = store.count()
    return StatsResponse(
        total_chunks=total,
        provider=settings.llm_provider,
        model=settings.llm_model,
    )


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    graph: AgentGraph = app.state.graph
    thread = req.thread_id or str(uuid.uuid4())
    try:
        result = await graph.query(req.question, thread_id=thread)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    steps = [
        {"role": m.get("role"), "content": m.get("content", "")[:200]}
        for m in result.messages
        if m.get("role") in ("assistant", "tool")
    ]
    return QueryResponse(
        answer=result.answer,
        steps=steps,
        sources=[c.metadata.get("source", "") for c in result.retrieved_chunks],
        finished=result.finished,
    )


@app.post("/index", response_model=IndexResponse)
async def index(req: IndexRequest):
    store: VectorStore = app.state.store
    embeddings: EmbeddingClient = app.state.embeddings

    path = Path(req.source)
    if not path.exists() and not req.source.startswith(("http://", "https://")):
        raise HTTPException(status_code=404, detail=f"Path not found: {req.source}")

    docs = await DocumentLoader.load(req.source)
    chunker = TextChunker(chunk_size=req.chunk_size, overlap=req.chunk_overlap)
    chunks = chunker.chunk_documents(docs)

    texts = [c.content for c in chunks]
    embeds = await embeddings.embed(texts)
    store.add_chunks(chunks, embeddings=embeds)

    return IndexResponse(chunks_count=len(chunks), source=req.source)


@app.post("/index/file", response_model=IndexResponse)
async def index_file(file: UploadFile, chunk_size: int = 512, chunk_overlap: int = 64):
    store: VectorStore = app.state.store
    embeddings: EmbeddingClient = app.state.embeddings

    filename = file.filename or f"upload_{uuid.uuid4().hex[:8]}"
    content = await file.read()
    temp = Path(f"/tmp/{uuid.uuid4()}_{filename}")
    temp.write_bytes(content)

    docs = await DocumentLoader.load(str(temp))
    temp.unlink()

    chunker = TextChunker(chunk_size=chunk_size, overlap=chunk_overlap)
    chunks = chunker.chunk_documents(docs)

    texts = [c.content for c in chunks]
    embeds = await embeddings.embed(texts)
    store.add_chunks(chunks, embeddings=embeds)

    return IndexResponse(chunks_count=len(chunks), source=filename)


@app.delete("/reset")
async def reset():
    store: VectorStore = app.state.store
    store.delete_collection()
    return {"status": "reset"}


def run():
    uvicorn.run(
        "agentic_rag.api:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
    )
