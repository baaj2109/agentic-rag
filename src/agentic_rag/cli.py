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
        graph = AgentGraph()  # 建立代理圖實例
        # with console.status("[bold green]Thinking..."):
        #     result = await graph.query(question, thread_id=thread_id, allow_web_search=not no_web_search, file_search_path=path)
        status = console.status("[bold green]Thinking...")  # 顯示思考中的狀態指示器
        with status:  # 在狀態指示器範圍內執行查詢

            async def _on_status(msg):  # 狀態更新回呼：更新 spinner 訊息
                status.update(f"[bold green]{msg}")

            async def _on_rewrite(msg):  # 查詢改寫回呼：顯示改寫後的問題
                status.update(f"[bold cyan]Rewritten: {msg}")

            graph.on_status = _on_status
            graph.on_rewrite = _on_rewrite
            result = await graph.query(
                question, thread_id=thread_id, allow_web_search=not no_web_search, file_search_path=path
            )
        console.print(Panel(Markdown(result.answer), title="Answer"))  # 以面板形式輸出最終答案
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
        embeddings = EmbeddingClient()  # 建立嵌入模型客戶端
        store = VectorStore()  # 建立向量儲存庫

        console.print(f"[bold]Indexing:[/bold] {source}")
        docs = await DocumentLoader.load(source)  # 載入來源文件
        console.print(f"  Loaded {len(docs)} document(s)")

        # 將文件分割成 chunks
        chunker = TextChunker(chunk_size=chunk_size, overlap=chunk_overlap)  # 建立文字分塊器
        chunks = chunker.chunk_documents(docs)  # 將文件切成多個 chunk
        console.print(f"  Created {len(chunks)} chunk(s)")

        # 產生向量嵌入並存入資料庫
        with console.status("[bold green]Generating embeddings..."):
            texts = [c.content for c in chunks]  # 取出所有 chunk 的文字內容
            embeds = await embeddings.embed(texts)  # 批次產生向量嵌入

        store.add_chunks(chunks, embeddings=embeds)  # 將 chunks 與嵌入寫入向量庫
        console.print(f"[green]✓[/green] Indexed {len(chunks)} chunks into vector store")

    asyncio.run(_run())


@app.command()
def stats():
    """Show vector store statistics."""
    store = VectorStore()  # 建立向量儲存庫
    console.print("[bold]Vector Store Stats[/bold]")
    console.print(f"  Total chunks: {store.count()}")  # 顯示向量庫中的 chunk 總數
    console.print("\n[bold]Settings[/bold]")
    setting_dict = settings.__dict__
    for k, v in setting_dict.items():
        console.print(f"  {k:<20}: {v}")


@app.command()
def reset():
    """Clear all indexed documents."""
    store = VectorStore()  # 建立向量儲存庫
    store.delete_collection()  # 刪除整個 collection，清空所有索引文件
    console.print("[yellow]Vector store cleared[/yellow]")


@app.command()
def chat(path: str | None = typer.Option(None, "--path", help="Directory path to search")):
    """Interactive chat session with the agent."""

    async def _run():
        console.print("[bold]Agentic RAG Chat[/bold] (type 'exit' to quit)")
        if path:  # 若有指定搜尋路徑則顯示
            console.print(f"  Search path: {path}")
        # store = VectorStore()
        # console.print(f"  Documents in store: {store.count()}")

        graph = AgentGraph()  # 建立代理圖實例
        thread_id = "chat_session"  # 聊天執行緒識別碼

        # 記錄當前佇列狀態，用於在下一輪顯示
        current_queue = []

        def display_queue(queue: list[str]):  # 顯示待處理任務佇列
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
                question = Prompt.ask("[bold cyan]You[/bold cyan]")  # 讀取使用者輸入
                if question.lower() in ("exit", "quit"):  # 輸入 exit/quit 結束聊天
                    break
                if not question.strip():  # 跳過空白輸入
                    continue

                try:
                    # 使用 console.status 並確保在互動前正確暫停
                    with console.status("[bold green]Agent is thinking...[/bold green]") as status:  # 顯示代理思考狀態

                        async def handle_ask_user(
                            question: str, options: list[str] | None = None, allow_other: bool = True
                        ) -> str:  # 代理思考中向使用者提問的回呼
                            """Callback to handle user interaction during agent thinking."""
                            status.stop()  # 暫停 spinner 以接收輸入
                            console.print(f"\n[bold yellow]Agent asks:[/bold yellow] {question}")

                            choices = options.copy() if options else None  # 複製選項列表
                            if choices and allow_other:  # 允許其他選項時加入 "Other"
                                choices.append("Other")

                            response = Prompt.ask(
                                "[bold cyan]Your response[/bold cyan]", choices=choices
                            )  # 取得使用者回應

                            if response == "Other" and options:  # 使用者選擇 Other 時要求自訂輸入
                                response = Prompt.ask("[bold cyan]Please enter your custom response[/bold cyan]")

                            status.start()  # 恢復 spinner
                            return response

                        graph.on_ask_user = handle_ask_user  # 註冊使用者提問回呼

                        async def handle_status(msg: str):  # 狀態訊息落地顯示回呼
                            # 中間過程一律落地印出（工具呼叫、工具結果、反思、planner），
                            # 不再只留在會被清除的 spinner 上。
                            status.stop()  # 暫停 spinner 以印出訊息
                            if msg.startswith("Plan:\n"):
                                console.print(f"\n[bold magenta]{msg}[/bold magenta]")
                            elif "[" in msg and ("[/" in msg or "]" in msg):
                                console.print(f"  {msg}")
                            else:
                                console.print(f"  [dim]{escape(msg)}[/dim]")
                            status.start()

                        graph.on_status = handle_status  # 註冊狀態顯示回呼
                        result = await graph.query(question, thread_id=thread_id, file_search_path=path)  # 執行代理查詢

                    # 更新佇列狀態供下一輪顯示
                    current_queue = result.input_queue

                    # 思考結束後，明確顯示 Assistant 回應
                    console.print(  # 顯示助理回應
                        Panel(Markdown(result.answer), title="[bold green]Assistant[/bold green]", expand=False)
                    )

                except Exception as e:  # 捕捉思考過程中的例外
                    console.print(f"[bold red]Error during thinking:[/bold red] {e}")
                    if settings.debug:  # 除錯模式下印出堆疊追蹤
                        import traceback

                        traceback.print_exc()
        except KeyboardInterrupt:  # 使用者中斷 session
            console.print("\n[yellow]Session interrupted.[/yellow]")
        finally:
            # 確保追蹤日誌在退出前上傳
            with console.status("[gray]Flushing telemetry...[/gray]"):  # 關閉前上傳遙測
                await graph._tracer.ashutdown()
            console.print("[gray]Goodbye![/gray]")

    asyncio.run(_run())


@app.command()
def chat_beta(path: str | None = typer.Option(None, "--path", help="Directory path to search")):
    """Interactive chat session with the agent (Textual TUI)."""

    from agentic_rag.textual_chat import TUI  # 匯入 Textual TUI

    app = TUI(path=path)  # 建立 TUI 實例
    app.run()  # 啟動 TUI


@app.command()
def serve():
    """Start the FastAPI server."""
    from agentic_rag.api import run  # 匯入 API 啟動函式

    run()  # 啟動 FastAPI 伺服器


@app.command()
def tools():
    """List available tools."""
    registry = ToolRegistry()  # 建立工具註冊表
    definitions = registry.get_definitions()  # 取得所有工具定義
    table = Table(title="Registered Tools")  # 建立工具列表表格
    table.add_column("Name", style="cyan")  # 工具名稱欄
    table.add_column("Description", style="dim")  # 工具描述欄

    for definition in definitions:  # 逐一加入工具列
        func = definition["function"]
        table.add_row(func["name"], func["description"])  # 加入工具名稱與描述

    console.print(table)


@app.command()
def cache_prune():
    """Prune the cache.

    This will remove all cached markdown file which save in ``settings.temp_folder/markitdown/``.
    """
    import shutil  # 匯入檔案操作模組

    shutil.rmtree(settings.temp_folder, ignore_errors=True)  # 刪除快取資料夾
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
        spec = resolve_spec()  # 解析圖規格設定
        if profile:
            spec = spec.with_profile(profile)  # 套用指定 profile
        if disable_node or disable_tool:
            spec = spec.merged(
                disabled_nodes=list(disable_node), disabled_tools=list(disable_tool)
            )  # 合併停用節點/工具
    except (ValueError, FileNotFoundError) as e:
        # Unwrap pydantic's "1 validation error for GraphSpec …" preamble.
        msg = str(e)  # 取得錯誤訊息
        if "Value error, " in msg:  # 擷取 pydantic 驗證錯誤
            msg = msg.split("Value error, ", 1)[1].split("\n", 1)[0]  # 取出實際錯誤內容
        console.print(f"[red]Invalid graph configuration:[/red] {msg}")
        raise typer.Exit(code=2)

    console.print(escape(spec.describe()))  # 輸出有效設定描述
    if spec.skipped_nodes():  # 若有被跳過的節點則顯示
        console.print(
            f"[yellow]skipped nodes:[/yellow] {', '.join(spec.skipped_nodes())} (bypassed, still drawn in the diagram)"
        )
    if validate:  # 僅驗證設定，不渲染圖
        return

    graph = AgentGraph(spec=spec)  # 依規格建立代理圖
    app = graph._build_graph()  # 建立 LangGraph 應用
    g = app.get_graph()  # 取得圖物件

    # 1. PNG — 直接產生
    png_data = g.draw_mermaid_png()  # 渲染 Mermaid PNG
    with open("docs/agent_flow.png", "wb") as f:
        f.write(png_data)  # 寫入 PNG 檔案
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

        items = load_benchmark(dataset)  # 載入評測資料集

        if category:
            items = [i for i in items if i.category == category]  # 依類別過濾
        if difficulty:
            items = [i for i in items if i.difficulty == difficulty]  # 依難度過濾
        if limit > 0:
            items = items[:limit]  # 限制執行數量

        if not items:
            console.print("[yellow]No matching items found.[/yellow]")  # 無符合項目
            return

        console.print(f"[bold]Running eval on {len(items)} queries from {dataset}[/bold]")
        if category:
            console.print(f"  Category: {category}")
        if difficulty:
            console.print(f"  Difficulty: {difficulty}")
        console.print()

        results = await run_benchmark(items, file_search_path=path, verbose=True)  # 執行評測

        console.print()
        console.print("[bold]Judging answers...[/bold]")
        for r in results:
            r.correctness_score, r.groundedness_score = await judge_answer(  # 評分答案
                r.question, r.answer, r.expected_answer_contains
            )

        print_report(results)

        if output:
            export_report(results, output)  # 匯出報告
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

        total = per_category * 5  # 5 個類別的目標總數
        console.print(f"[bold]Scanning {directory}...[/bold]  (target: {total} QA pairs, {per_category} per category)")
        items = await generate_benchmark(directory, output, per_category=per_category)  # 產生基準測試題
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

        await run_frames_eval(limit=limit, max_steps=max_steps, output=output, verbose=True)  # 執行 FRAMES 評測

    asyncio.run(_run())


@app.command()
def eval_tsv(
    file: str = typer.Argument(..., help="Path to TSV file (Prompt/Answer/wiki_links)"),
    limit: int = typer.Option(0, "--limit", "-n", help="Limit number of queries to run"),
    max_steps: int = typer.Option(30, "--max-steps", help="Max agent iterations per query"),
    output: str | None = typer.Option(None, "--output", "-o", help="Output JSON report path"),
    workers: int = typer.Option(4, "--workers", "-w", help="Concurrent eval workers (each runs its own agent graph)"),
    disable_node: str = typer.Option(
        "", "--disable-node", help="Comma-separated graph nodes to bypass (e.g. auto_decompose,reflect)"
    ),
    disable_tool: str = typer.Option(
        "", "--disable-tool", help="Comma-separated tools to disable (e.g. decompose,read_table)"
    ),
):
    """Run agent evaluation on a TSV question list."""

    ## disable langfuse
    import os

    os.environ["LANGFUSE_ENABLED"] = "false"  # 停用 Langfuse 追蹤
    from agentic_rag.config import settings

    settings.langfuse_enabled = False  # 同步設定物件

    async def _run():
        from agentic_rag.eval.tsv_adapter import run_tsv_eval

        await run_tsv_eval(
            file,
            limit=limit,
            max_steps=max_steps,
            output=output,
            verbose=True,
            workers=workers,
            disable_nodes=disable_node,
            disable_tools=disable_tool,
        )  # 執行 TSV 評測

    asyncio.run(_run())


if __name__ == "__main__":
    app()
