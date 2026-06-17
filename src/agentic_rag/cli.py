from __future__ import annotations

import asyncio
from pathlib import Path

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt

from agentic_rag.agent.graph import AgentGraph
from agentic_rag.config import settings
from agentic_rag.ingestion.chunker import TextChunker
from agentic_rag.ingestion.loader import DocumentLoader
from agentic_rag.llm.client import EmbeddingClient
from agentic_rag.storage.vector_store import VectorStore

app = typer.Typer(help="Agentic RAG - Multi-provider agentic RAG service")
console = Console()


@app.command()
def query(question: str, thread_id: str = "default", no_web_search: bool = typer.Option(False, "--no-web-search"), verbose: bool = typer.Option(False, "--verbose")):
    """Ask a question to the agent."""
    async def _run():
        graph = AgentGraph()
        with console.status("[bold green]Thinking..."):
            result = await graph.query(question, thread_id=thread_id, allow_web_search=not no_web_search)
        console.print(Panel(Markdown(result.answer), title="Answer"))
        # 顯示 ReAct 追蹤：列出 assistant 的 tool call 和 tool 回傳結果
        if result.messages and verbose:
            console.print("\n[dim]ReAct trace:[/dim]")
            for m in result.messages:
                role = m.get("role", "")
                if role in ("assistant", "tool"):
                    content = m.get("content", "")
                    if m.get("tool_calls"):
                        for tc in m["tool_calls"]:
                            console.print(f"  • [{role}] → {tc['function']['name']}")
                    elif role == "tool":
                        console.print(f"  • [tool] {content}")
                    else:
                        console.print(f"  • [assistant] {content}")

    asyncio.run(_run())


@app.command()
def index(
    source: str = typer.Argument(..., help="File, directory, or URL to index"),
    chunk_size: int = 512,
    chunk_overlap: int = 64,
):
    """Index documents into the vector store."""
    async def _run():
        embeddings = EmbeddingClient()
        store = VectorStore()

        console.print(f"[bold]Indexing:[/bold] {source}")
        docs = await DocumentLoader.load(source)
        console.print(f"  Loaded {len(docs)} document(s)")

        # 將文件分割成 chunks
        chunker = TextChunker(chunk_size=chunk_size, overlap=chunk_overlap)
        chunks = chunker.chunk_documents(docs)
        console.print(f"  Created {len(chunks)} chunk(s)")

        # 產生向量嵌入並存入資料庫
        with console.status("[bold green]Generating embeddings..."):
            texts = [c.content for c in chunks]
            embeds = await embeddings.embed(texts)

        store.add_chunks(chunks, embeddings=embeds)
        console.print(f"[green]✓[/green] Indexed {len(chunks)} chunks into vector store")

    asyncio.run(_run())


@app.command()
def stats():
    """Show vector store statistics."""
    store = VectorStore()
    console.print(f"[bold]Vector Store Stats[/bold]")
    console.print(f"  Total chunks: {store.count()}")
    console.print(f"  LLM provider: {settings.llm_provider}")
    console.print(f"  LLM model:    {settings.llm_model}")
    console.print(f"  Embedding:    {settings.embedding_provider}/{settings.embedding_model}")


@app.command()
def reset():
    """Clear all indexed documents."""
    store = VectorStore()
    store.delete_collection()
    console.print("[yellow]Vector store cleared[/yellow]")


@app.command()
def chat():
    """Interactive chat session with the agent."""
    console.print("[bold]Agentic RAG Chat[/bold] (type 'exit' to quit)")
    store = VectorStore()
    console.print(f"  Documents in store: {store.count()}")

    graph = AgentGraph()
    thread_id = "chat_session"

    try:
        while True:
            question = Prompt.ask("\n[bold cyan]You[/bold cyan]")
            if question.lower() in ("exit", "quit"):
                break
            if not question.strip():
                console.print("[red]Please enter a question[/red]")
                continue

            try:
                with console.status("[bold green]Thinking..."):
                    result = asyncio.run(graph.query(question, thread_id=thread_id))
                console.print(Panel(Markdown(result.answer), title="[bold green]Assistant[/bold green]"))
            except Exception as e:
                console.print(f"[bold red]Error during thinking:[/bold red] {e}")
                if settings.debug:
                    import traceback
                    traceback.print_exc()
    except KeyboardInterrupt:
        console.print("\n[yellow]Session interrupted.[/yellow]")
    finally:
        # 確保追蹤日誌在退出前上傳
        with console.status("[gray]Flushing telemetry...[/gray]"):
            asyncio.run(graph._tracer.ashutdown())
        console.print("[gray]Goodbye![/gray]")


@app.command()
def serve():
    """Start the FastAPI server."""
    from agentic_rag.api import run
    run()


if __name__ == "__main__":
    app()
