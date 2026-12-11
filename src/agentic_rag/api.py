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
from agentic_rag.storage.vector_store import VectorStore


class QueryRequest(BaseModel):
    """POST /query request body."""

    question: str
    thread_id: str | None = None
    file_search_path: str | None = None


class QueryResponse(BaseModel):
    """POST /query response body."""

    answer: str
    steps: list[dict]
    sources: list[str]
    finished: bool


class IndexRequest(BaseModel):
    """POST /index request body."""

    source: str
    chunk_size: int = 512
    chunk_overlap: int = 64


class IndexResponse(BaseModel):
    """POST /index response body."""

    chunks_count: int
    source: str


class StatsResponse(BaseModel):
    """GET /stats response body."""

    total_chunks: int
    provider: str
    model: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: initialise shared graph, store, and embeddings.

    Args:
        app: The FastAPI application instance.
    """
    # 在應用啟動時初始化共享實例（graph、store、embeddings）
    app.state.graph = AgentGraph()  # Agent 圖實例
    app.state.store = VectorStore()  # 向量儲存實例
    app.state.embeddings = EmbeddingClient()  # 嵌入客戶端實例
    yield
    # shutdown: flush Langfuse
    await app.state.graph._tracer.ashutdown()  # 關閉追蹤器並 flush


app = FastAPI(title="Agentic RAG API", version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
async def health():
    """Health-check endpoint.

    Returns:
        dict: ``{"status": "ok"}``.
    """
    return {"status": "ok"}


@app.get("/stats", response_model=StatsResponse)
async def stats():
    """Return vector-store statistics and active model info.

    Returns:
        StatsResponse: Chunk count, LLM provider, and model name.
    """
    store: VectorStore = app.state.store
    total = store.count()  # 取得向量庫總區塊數
    return StatsResponse(total_chunks=total, provider=settings.llm_provider, model=settings.llm_model)  # 回傳統計資訊


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    """Run an agentic RAG query and return the answer with trace data.

    Args:
        req: Query request containing the question and optional thread ID.

    Returns:
        QueryResponse: Answer, trace steps, sources, and completion status.
    """
    graph: AgentGraph = app.state.graph
    thread = req.thread_id or str(uuid.uuid4())  # 產生或使用執行緒 ID
    try:
        result = await graph.query(
            req.question, thread_id=thread, file_search_path=req.file_search_path
        )  # 執行 RAG 查詢
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))  # 查詢失敗回傳 500

    # 從 state 中提取 trace steps 和 sources
    steps = [
        {"role": m.get("role"), "content": m.get("content", "")[:200]}
        for m in result.messages
        if m.get("role") in ("assistant", "tool")
    ]  # 提取 trace 步驟
    return QueryResponse(
        answer=result.answer,  # 回答內容
        steps=steps,  # 追蹤步驟
        sources=[c.metadata.get("source", "") for c in result.retrieved_chunks],  # 來源清單
        finished=result.finished,  # 是否完成
    )


@app.post("/index", response_model=IndexResponse)
async def index(req: IndexRequest):
    """Load, chunk, embed, and index a document source.

    Args:
        req: Index request with source path, chunk_size, and overlap.

    Returns:
        IndexResponse: Number of chunks indexed and the source identifier.
    """
    store: VectorStore = app.state.store
    embeddings: EmbeddingClient = app.state.embeddings

    path = Path(req.source)
    if not path.exists() and not req.source.startswith(("http://", "https://")):
        raise HTTPException(status_code=404, detail=f"Path not found: {req.source}")  # 來源不存在

    # 載入 → 分割 → 嵌入 → 儲存
    docs = await DocumentLoader.load(req.source)  # 載入文件
    chunker = TextChunker(chunk_size=req.chunk_size, overlap=req.chunk_overlap)  # 建立分塊器
    chunks = chunker.chunk_documents(docs)  # 將文件切分成區塊

    texts = [c.content for c in chunks]  # 取出區塊文字
    embeds = await embeddings.embed(texts)  # 計算嵌入向量
    store.add_chunks(chunks, embeddings=embeds)  # 儲存至向量庫

    return IndexResponse(chunks_count=len(chunks), source=req.source)  # 回傳索引結果


@app.post("/index/file", response_model=IndexResponse)
async def index_file(file: UploadFile, chunk_size: int = 512, chunk_overlap: int = 64):
    """Upload and index a single file.

    Args:
        file: The uploaded file.
        chunk_size: Target chunk size in characters.
        chunk_overlap: Overlap between consecutive chunks.

    Returns:
        IndexResponse: Number of chunks indexed and the original filename.
    """
    store: VectorStore = app.state.store
    embeddings: EmbeddingClient = app.state.embeddings

    filename = file.filename or f"upload_{uuid.uuid4().hex[:8]}"  # 取得檔案名稱
    content = await file.read()  # 讀取上傳內容

    import tempfile

    # 使用 NamedTemporaryFile 作為 context manager 確保自動刪除
    with tempfile.NamedTemporaryFile(suffix=f"_{filename}", delete=True) as temp:
        temp.write(content)  # 寫入暫存檔
        temp.flush()

        docs = await DocumentLoader.load(temp.name)  # 載入文件

        chunker = TextChunker(chunk_size=chunk_size, overlap=chunk_overlap)  # 建立分塊器
        chunks = chunker.chunk_documents(docs)  # 將文件切分成區塊

        texts = [c.content for c in chunks]  # 取出區塊文字
        embeds = await embeddings.embed(texts)  # 計算嵌入向量
        store.add_chunks(chunks, embeddings=embeds)  # 儲存至向量庫

    return IndexResponse(chunks_count=len(chunks), source=filename)  # 回傳索引結果


@app.delete("/reset")
async def reset():
    """Delete all indexed documents and reset the collection.

    Returns:
        dict: ``{"status": "reset"}``.
    """
    store: VectorStore = app.state.store
    store.delete_collection()  # 清空向量集合
    return {"status": "reset"}  # 回傳重設狀態


def run():
    """Launch the uvicorn dev server."""
    uvicorn.run(
        "agentic_rag.api:app", host=settings.api_host, port=settings.api_port, reload=True
    )  # 啟動 uvicorn 伺服器
