from __future__ import annotations

import asyncio

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from agentic_rag.agent.graph import AgentGraph
from agentic_rag.agent.graph_spec import resolve_spec
from agentic_rag.agent.tools import ToolRegistry
from agentic_rag.config import settings
from agentic_rag.ingestion.chunker import TextChunker
from agentic_rag.ingestion.loader import DocumentLoader
from agentic_rag.llm.client import EmbeddingClient
from agentic_rag.storage.vector_store import VectorStore

app = typer.Typer(help="Agentic RAG - Multi-provider agentic RAG service")
console = Console()


@app.command()
def query(
    question: str,
    thread_id: str = "default",
    no_web_search: bool = typer.Option(False, "--no-web-search"),
    verbose: bool = typer.Option(False, "--verbose"),
    path: str | None = typer.Option(None, "--path", help="Directory path to search"),
):
    """Ask a question to the agent."""

    async def _run():
        graph = AgentGraph()
        # with console.status("[bold green]Thinking..."):
        #     result = await graph.query(question, thread_id=thread_id, allow_web_search=not no_web_search, file_search_path=path)
        status = console.status("[bold green]Thinking...")
        with status:

            async def _on_status(msg):
                status.update(f"[bold green]{msg}")

            async def _on_rewrite(msg):
                status.update(f"[bold cyan]Rewritten: {msg}")

            graph.on_status = _on_status
            graph.on_rewrite = _on_rewrite
            result = await graph.query(
                question, thread_id=thread_id, allow_web_search=not no_web_search, file_search_path=path
            )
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
                            args = tc.get("function", {}).get("arguments", "")
                            if isinstance(args, dict):
                                args = ", ".join(f"{k}={v}" for k, v in args.items())
                            console.print(f"  • [{role}] → {tc['function']['name']}({args})")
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
    console.print("[bold]Vector Store Stats[/bold]")
    console.print(f"  Total chunks: {store.count()}")
    console.print("\n[bold]Settings[/bold]")
    setting_dict = settings.__dict__
    for k, v in setting_dict.items():
        console.print(f"  {k:<20}: {v}")


@app.command()
def reset():
    """Clear all indexed documents."""
    store = VectorStore()
    store.delete_collection()
    console.print("[yellow]Vector store cleared[/yellow]")


@app.command()
def chat(path: str | None = typer.Option(None, "--path", help="Directory path to search")):
    """Interactive chat session with the agent."""

    async def _run():
        console.print("[bold]Agentic RAG Chat[/bold] (type 'exit' to quit)")
        if path:
            console.print(f"  Search path: {path}")
        # store = VectorStore()
        # console.print(f"  Documents in store: {store.count()}")

        graph = AgentGraph()
        thread_id = "chat_session"

        # 記錄當前佇列狀態，用於在下一輪顯示
        current_queue = []

        def display_queue(queue: list[str]):
            if queue:
                queue_content = "\n".join([f"{i}. {task}" for i, task in enumerate(queue, 1)])
                console.print(
                    Panel(
                        queue_content,
                        title="[bold magenta]待處理任務佇列[/bold magenta]",
                        expand=False,
                        border_style="magenta",
                    )
                )

        try:
            while True:
                # 顯示任務佇列狀態 (如果有任務)
                display_queue(current_queue)

                # 在輸入前添加明確的分隔線，確保舊狀態不殘留
                console.print("\n" + "─" * 40)
                question = Prompt.ask("[bold cyan]You[/bold cyan]")
                if question.lower() in ("exit", "quit"):
                    break
                if not question.strip():
                    continue

                try:
                    # 使用 console.status 並確保在互動前正確暫停
                    with console.status("[bold green]Agent is thinking...[/bold green]") as status:

                        async def handle_ask_user(
                            question: str, options: list[str] | None = None, allow_other: bool = True
                        ) -> str:
                            """Callback to handle user interaction during agent thinking."""
                            status.stop()
                            console.print(f"\n[bold yellow]Agent asks:[/bold yellow] {question}")

                            choices = options.copy() if options else None
                            if choices and allow_other:
                                choices.append("Other")

                            response = Prompt.ask("[bold cyan]Your response[/bold cyan]", choices=choices)

                            if response == "Other" and options:
                                response = Prompt.ask("[bold cyan]Please enter your custom response[/bold cyan]")

                            status.start()
                            return response

                        graph.on_ask_user = handle_ask_user

                        async def handle_status(msg: str):
                            # 中間過程一律落地印出（工具呼叫、工具結果、反思、planner），
                            # 不再只留在會被清除的 spinner 上。
                            status.stop()
                            if msg.startswith("Plan:\n"):
                                console.print(f"\n[bold magenta]{msg}[/bold magenta]")
                            elif "[" in msg and ("[/" in msg or "]" in msg):
                                console.print(f"  {msg}")
                            else:
                                console.print(f"  [dim]{escape(msg)}[/dim]")
                            status.start()

                        graph.on_status = handle_status
                        result = await graph.query(question, thread_id=thread_id, file_search_path=path)

                    # 更新佇列狀態供下一輪顯示
                    current_queue = result.input_queue

                    # 思考結束後，明確顯示 Assistant 回應
                    console.print(
                        Panel(Markdown(result.answer), title="[bold green]Assistant[/bold green]", expand=False)
                    )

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
                await graph._tracer.ashutdown()
            console.print("[gray]Goodbye![/gray]")

    asyncio.run(_run())


@app.command()
def chat_beta(path: str | None = typer.Option(None, "--path", help="Directory path to search")):
    """Interactive chat session with the agent (Textual TUI)."""

    from agentic_rag.textual_chat import TUI

    app = TUI(path=path)
    app.run()


@app.command()
def serve():
    """Start the FastAPI server."""
    from agentic_rag.api import run

    run()


@app.command()
def tools():
    """List available tools."""
    registry = ToolRegistry()
    definitions = registry.get_definitions()
    table = Table(title="Registered Tools")
    table.add_column("Name", style="cyan")
    table.add_column("Description", style="dim")

    for definition in definitions:
        func = definition["function"]
        table.add_row(func["name"], func["description"])

    console.print(table)


@app.command()
def cache_prune():
    """Prune the cache.

    This will remove all cached markdown file which save in ``settings.temp_folder/markitdown/``.
    """
    import shutil

    shutil.rmtree(settings.temp_folder, ignore_errors=True)
    console.print(f"[yellow]Cache folder pruned: {settings.temp_folder}[/yellow]")


@app.command()
def graph(
    profile: str = typer.Option("", "--profile", "-p", help="Profile name to load (profiles/<name>.yaml)"),
    disable_node: list[str] = typer.Option([], "--disable-node", help="Skip a graph node (repeatable)"),
    disable_tool: list[str] = typer.Option([], "--disable-tool", help="Hide a tool from the agent (repeatable)"),
    validate: bool = typer.Option(False, "--validate", help="Print the effective config and exit without rendering"),
):
    """Regenerate agent flow diagram for a given configuration."""

    try:
        spec = resolve_spec()
        if profile:
            spec = spec.with_profile(profile)
        if disable_node or disable_tool:
            spec = spec.merged(disabled_nodes=list(disable_node), disabled_tools=list(disable_tool))
    except (ValueError, FileNotFoundError) as e:
        # Unwrap pydantic's "1 validation error for GraphSpec …" preamble.
        msg = str(e)
        if "Value error, " in msg:
            msg = msg.split("Value error, ", 1)[1].split("\n", 1)[0]
        console.print(f"[red]Invalid graph configuration:[/red] {msg}")
        raise typer.Exit(code=2)

    console.print(escape(spec.describe()))
    if spec.skipped_nodes():
        console.print(
            f"[yellow]skipped nodes:[/yellow] {', '.join(spec.skipped_nodes())} (bypassed, still drawn in the diagram)"
        )
    if validate:
        return

    graph = AgentGraph(spec=spec)
    app = graph._build_graph()
    g = app.get_graph()

    # 1. PNG — 直接產生
    png_data = g.draw_mermaid_png()
    with open("docs/agent_flow.png", "wb") as f:
        f.write(png_data)
    console.print("[green]✓[/green] docs/agent_flow.png")

    # # 2. SVG — 先寫 mermaid source，再用 mmdc 轉
    # mermaid_src = g.draw_mermaid()
    # with tempfile.NamedTemporaryFile(suffix=".mmd", delete=False, mode="w") as f:
    #     f.write(mermaid_src)
    #     mmd_path = f.name
    # subprocess.run(
    #     ["npx", "@mermaid-js/mermaid-cli", "-i", mmd_path, "-o", "docs/agent_flow.svg"],
    #     check=True,
    # )
    # os.unlink(mmd_path)
    # console.print("[green]✓[/green] docs/agent_flow.svg")


@app.command()
def eval(
    dataset: str = typer.Argument(..., help="Path to benchmark JSONL file"),
    limit: int = typer.Option(0, "--limit", "-n", help="Limit number of queries to run"),
    path: str | None = typer.Option(None, "--path", help="Directory path to search"),
    output: str | None = typer.Option(None, "--output", "-o", help="Output JSON report path"),
    category: str | None = typer.Option(
        None, "--category", "-c", help="Filter by category (code_exploration, semantic_search, math, mixed, edge_cases)"
    ),
    difficulty: str | None = typer.Option(
        None, "--difficulty", "-d", help="Filter by difficulty (basic, intermediate, advanced)"
    ),
):
    """Run agent evaluation against a benchmark dataset."""

    async def _run():
        from agentic_rag.eval.runner import load_benchmark, run_benchmark
        from agentic_rag.eval.judge import judge_answer
        from agentic_rag.eval.reporter import print_report, export_report

        items = load_benchmark(dataset)

        if category:
            items = [i for i in items if i.category == category]
        if difficulty:
            items = [i for i in items if i.difficulty == difficulty]
        if limit > 0:
            items = items[:limit]

        if not items:
            console.print("[yellow]No matching items found.[/yellow]")
            return

        console.print(f"[bold]Running eval on {len(items)} queries from {dataset}[/bold]")
        if category:
            console.print(f"  Category: {category}")
        if difficulty:
            console.print(f"  Difficulty: {difficulty}")
        console.print()

        results = await run_benchmark(items, file_search_path=path, verbose=True)

        console.print()
        console.print("[bold]Judging answers...[/bold]")
        for r in results:
            r.correctness_score, r.groundedness_score = await judge_answer(
                r.question, r.answer, r.expected_answer_contains
            )

        print_report(results)

        if output:
            export_report(results, output)
            console.print(f"\n[green]Report saved to {output}[/green]")

    asyncio.run(_run())


@app.command()
def eval_generate(
    directory: str = typer.Argument(..., help="Target project directory to generate benchmarks for"),
    output: str = typer.Option("benchmarks/generated.jsonl", "--output", "-o", help="Output JSONL path"),
    per_category: int = typer.Option(
        10, "--per-category", "-p", help="Minimum QA pairs per category (5 categories total)"
    ),
):
    """Generate benchmark QA pairs by scanning a project directory."""

    async def _run():
        from agentic_rag.eval.generator import generate_benchmark

        total = per_category * 5
        console.print(f"[bold]Scanning {directory}...[/bold]  (target: {total} QA pairs, {per_category} per category)")
        items = await generate_benchmark(directory, output, per_category=per_category)
        console.print(f"[green]Generated {len(items)} QA pairs → {output}[/green]")

    asyncio.run(_run())


@app.command()
def eval_frames(
    limit: int = typer.Option(50, "--limit", "-n", help="Number of queries to run (max 824)"),
    max_steps: int = typer.Option(30, "--max-steps", help="Max agent iterations per query"),
    output: str | None = typer.Option(None, "--output", "-o", help="Output JSON report path"),
):
    """Evaluate agent on the FRAMES benchmark (multi-hop QA from Wikipedia)."""

    async def _run():
        from agentic_rag.eval.frames_adapter import run_frames_eval

        await run_frames_eval(limit=limit, max_steps=max_steps, output=output, verbose=True)

    asyncio.run(_run())


@app.command()
def eval_tsv(
    file: str = typer.Argument(..., help="Path to TSV file (Prompt/Answer/wiki_links)"),
    limit: int = typer.Option(0, "--limit", "-n", help="Limit number of queries to run"),
    max_steps: int = typer.Option(30, "--max-steps", help="Max agent iterations per query"),
    output: str | None = typer.Option(None, "--output", "-o", help="Output JSON report path"),
):
    """Run agent evaluation on a TSV question list."""

    ## disable langfuse
    import os

    os.environ["LANGFUSE_ENABLED"] = "false"
    from agentic_rag.config import settings

    settings.langfuse_enabled = False

    async def _run():
        from agentic_rag.eval.tsv_adapter import run_tsv_eval

        await run_tsv_eval(file, limit=limit, max_steps=max_steps, output=output, verbose=True)

    asyncio.run(_run())


if __name__ == "__main__":
    app()
