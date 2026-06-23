from __future__ import annotations

import asyncio
import io
import traceback
from contextlib import redirect_stdout
from typing import Any

from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text
from textual.app import App, ComposeResult
from textual.widgets import Header, Input, RichLog

from agentic_rag.agent.graph import AgentGraph
from agentic_rag.config import settings
from agentic_rag.storage.vector_store import VectorStore


class DebugStream(io.StringIO):
    """Captures print() output and forwards it to a RichLog widget."""

    def __init__(self, log: RichLog) -> None:
        super().__init__()
        self._log = log
        self._buf = ""

    def write(self, s: str) -> None:
        """緩衝直到收到換行，再整行寫入 debug log。

        Args:
            s: 寫入的字串片段。
        """
        self._buf += s
        if "\n" in self._buf:
            lines = self._buf.rstrip("\n").split("\n")
            for line in lines:
                if line.rstrip():
                    self._log.write(Text(line, style="dim cyan"))
            self._buf = ""
        super().write(s)


class ChatApp(App):
    """Textual TUI for Agentic RAG Chat.

    Input is always enabled and fixed at the bottom.
    Conversation scrolls above.
    Typing while the agent is thinking adds the question to a pending queue;
    it is automatically processed once the current turn finishes.
    """

    CSS = """
    Screen {
        layout: vertical;
        background: $surface;
    }
    #queue-log {
        height: auto;
        max-height: 6;
        border: round $secondary;
        margin: 0 1;
        display: none;
        overflow-x: auto;
    }
    #chat-log {
        height: 1fr;
        border: round $primary;
        margin: 0 1;
    }
    #debug-log {
        height: 8;
        border: round $error;
        margin: 0 1;
        display: none;
        overflow-y: auto;
    }
    Input {
        dock: bottom;
        height: 3;
        margin: 0 1 1 1;
        border: round $primary;
    }
    """

    # 旋轉動畫用字元（Braille spinner）
    _SPINNER_CHARS = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def __init__(self, path: str | None = None) -> None:
        """Initialise the chat TUI.

        Args:
            path: 文件搜尋目錄，None 則不限制。
        """
        super().__init__()
        self._path = path
        self._graph: AgentGraph | None = None          # agent graph, 在 on_mount 初始化
        self._thread_id = "chat_session"                # LangGraph thread id
        self._ask_user_future: asyncio.Future[str] | None = None  # 等待使用者回覆 agent 提問
        self._current_queue: list[str] = []             # agent 內部任務佇列 (add_to_queue)
        self._agent_task: asyncio.Task | None = None    # 當前 agent 的 asyncio task
        self._pending_questions: list[str] = []         # 等待處理的使用者問題
        self._chat_messages: list[Any] = []             # chat-log 內容緩衝區
        self._spinner_running: bool = False             # spinner 是否正在運轉
        self._spinner_idx: int = 0                      # 目前 spinner 幀索引
        self._spinner_timer: Any = None                  # set_interval 回傳的 timer

    def compose(self) -> ComposeResult:
        """Build the widget tree: header, queue panel, chat log, debug pane, input."""
        yield Header(show_clock=True)
        yield RichLog(id="queue-log", highlight=True, markup=True)
        yield RichLog(id="chat-log", highlight=True, markup=True)
        yield RichLog(id="debug-log", highlight=True, markup=True)
        yield Input(id="chat-input", placeholder="Type your message and press Enter...")

    # ── 訊息渲染 helper ──────────────────────────────────────────

    @staticmethod
    def _render_user_msg(text: str) -> Panel:
        return Panel(
            Text(text),
            title="[bold cyan]You[/bold cyan]",
            title_align="left",
            border_style="cyan",
        )

    @staticmethod
    def _render_agent_msg(md: str) -> Panel:
        return Panel(
            Markdown(md),
            title="[bold green]Assistant[/bold green]",
            title_align="left",
            border_style="green",
        )

    @staticmethod
    def _render_ask_msg(q: str, hint: str) -> Panel:
        return Panel(
            Text(f"{q}{hint}"),
            title="[bold yellow]Agent asks[/bold yellow]",
            title_align="left",
            border_style="yellow",
        )

    @staticmethod
    def _render_error_msg(e: str) -> Panel:
        return Panel(
            Text(e, style="red"),
            title="[bold red]Error[/bold red]",
            title_align="left",
            border_style="red",
        )

    @staticmethod
    def _render_separator() -> Text:
        return Text("─" * 50, style="dim")

    # ── 訊息緩衝區（RichLog 是 append-only，改為 buffer + 全量重繪）───

    def _add_chat_message(self, msg: Any, *, add_sep: bool = True) -> None:
        """Append a renderable to the chat buffer and redraw.

        Args:
            msg: Renderable 物件。
            add_sep: 是否在 msg 前插入 separator。
        """
        if add_sep and self._chat_messages:
            self._chat_messages.append(self._render_separator())
        self._chat_messages.append(msg)
        self._redraw_chat()

    def _redraw_chat(self) -> None:
        """Clear the chat log and re-write all buffered messages + spinner."""
        chat = self.query_one("#chat-log", RichLog)
        chat.clear()
        for msg in self._chat_messages:
            chat.write(msg)
        if self._spinner_running:
            char = self._SPINNER_CHARS[self._spinner_idx % len(self._SPINNER_CHARS)]
            chat.write(Text(f"\n  {char}  Agent is thinking...", style="bold italic green"))

    # ── Spinner 動畫 ──────────────────────────────────────────────

    def _start_spinner(self) -> None:
        """Show the spinner line in the chat log and begin rotation."""
        self._spinner_running = True
        self._spinner_idx = 0
        self._redraw_chat()
        self._spinner_timer = self.set_interval(0.12, self._tick_spinner)

    def _tick_spinner(self) -> None:
        """Advance one frame and redraw the chat log."""
        self._spinner_idx += 1
        self._redraw_chat()

    def _stop_spinner(self) -> None:
        """Remove the spinner line and stop the animation timer."""
        self._spinner_running = False
        if self._spinner_timer is not None:
            self._spinner_timer.stop()
            self._spinner_timer = None
        self._redraw_chat()

    # ── 初始設定 ──────────────────────────────────────────────────

    def on_mount(self) -> None:
        # 顯示歡迎訊息與 vector store 狀態
        welcome = "[bold]Agentic RAG Chat[/bold]\nType 'exit' to quit"
        if self._path:
            welcome += f"\nSearch path: {self._path}"
        store = VectorStore()
        welcome += f"\nDocuments in store: {store.count()}"
        self._add_chat_message(Panel(welcome, title="Welcome", border_style="magenta"), add_sep=False)

        # DEBUG 模式時顯示 debug pane
        if settings.debug:
            self.query_one("#debug-log", RichLog).styles.display = "block"

        self._graph = AgentGraph()
        self.query_one("#chat-input", Input).focus()

    # ── Queue 顯示 ────────────────────────────────────────────────

    def _refresh_queue_display(self) -> None:
        """Update the queue-log widget with pending questions & agent task queue."""
        qlog = self.query_one("#queue-log", RichLog)
        qlog.clear()
        parts = []
        # 顯示等待中的使用者問題
        if self._pending_questions:
            lines = "\n".join(
                f"[bold yellow]▶[/bold yellow] {q}" for q in self._pending_questions
            )
            parts.append(f"[bold yellow]Pending Questions[/bold yellow]\n{lines}")
        # 顯示 agent 內部的任務佇列（add_to_queue 累積的）
        if self._current_queue:
            lines = "\n".join(
                f"[bold magenta]◉[/bold magenta] {task}" for task in self._current_queue
            )
            parts.append(f"[bold magenta]Task Queue[/bold magenta]\n{lines}")
        if parts:
            qlog.write(Panel("\n\n".join(parts), border_style="magenta"))
            qlog.styles.display = "block"
        else:
            qlog.styles.display = "none"

    # ── 輸入控制 ──────────────────────────────────────────────────

    def _focus_input(self) -> None:
        """Ensure the input widget has keyboard focus."""
        self.query_one("#chat-input", Input).focus()

    def _start_agent(self, question: str) -> None:
        """Create an asyncio task to run the agent.

        Args:
            question: 使用者輸入的問題。
        """
        self._agent_task = asyncio.create_task(self._run_agent(question))

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Handle user input: route to ask_user, queue, or start agent.

        Args:
            event: Input.Submitted，包含使用者輸入的文字。
        """
        question = event.value.strip()
        if not question:
            return

        input_widget = self.query_one("#chat-input", Input)
        input_widget.clear()

        # exit / quit 時清理並結束
        if question.lower() in ("exit", "quit"):
            self.run_work(self._cleanup())
            return

        # 如果 agent 正在等待使用者回覆 (handle_ask_user)，直接送過去
        if self._ask_user_future is not None and not self._ask_user_future.done():
            self._ask_user_future.set_result(question)
            return

        # Agent 忙碌中 → 先把問題放進待處理佇列
        if self._agent_task is not None and not self._agent_task.done():
            self._pending_questions.append(question)
            self._refresh_queue_display()
        else:
            # Agent 空閒 → 直接啟動
            self._start_agent(question)

    # ── Agent 主要流程 ────────────────────────────────────────────

    async def _run_agent(self, question: str) -> None:
        """Execute one agent query turn and display the result.

        Args:
            question: 使用者輸入的問題。
        """
        assert self._graph is not None
        try:
            # 從 queue pop 出來後才顯示在對話匡
            self._add_chat_message(self._render_user_msg(question))
            # 顯示動態 spinner
            self._start_spinner()

            # 註冊 on_ask_user callback：agent 需要使用者回覆時暫停並等輸入
            async def handle_ask_user(
                q: str,
                options: list[str] | None = None,
                allow_other: bool = True,
            ) -> str:
                """Handle agent asking the user a question.

                Args:
                    q: Agent 提出的問題。
                    options: 選項列表（可選）。
                    allow_other: 是否允許自訂回答。
                """
                self._stop_spinner()
                hint = ""
                if options:
                    hint = f"\nOptions: {', '.join(options)}"
                    if allow_other:
                        hint += " (or type your own)"
                self._add_chat_message(self._render_ask_msg(q, hint))
                self._focus_input()
                # 建立 future，等待 on_input_submitted 填入使用者的回應
                loop = asyncio.get_running_loop()
                self._ask_user_future = loop.create_future()
                response = await self._ask_user_future
                self._ask_user_future = None
                self._start_spinner()  # 使用者回應後繼續旋轉
                self._add_chat_message(self._render_user_msg(response))
                return response

            self._graph.on_ask_user = handle_ask_user

            # DEBUG=True 時將 stdout 的 print() 導到 debug pane
            if settings.debug:
                debug_log = self.query_one("#debug-log", RichLog)
                debug_log.clear()
                ctx = redirect_stdout(DebugStream(debug_log))
            else:
                ctx = self._nullcontext()

            with ctx:
                # 執行 LangGraph agent 主流程
                result = await self._graph.query(
                    question, thread_id=self._thread_id, file_search_path=self._path
                )

                # 更新 agent 內部任務佇列顯示
                self._current_queue = result.input_queue
                self._refresh_queue_display()

                # 顯示最終回答（Markdown 渲染）
                self._add_chat_message(self._render_agent_msg(result.answer))
        except asyncio.CancelledError:
            raise  # 讓上層知道 task 被 cancel 了
        except Exception as e:
            self._add_chat_message(self._render_error_msg(str(e)))
            if settings.debug:
                traceback.print_exc()
        finally:
            # 停止旋轉動畫
            self._stop_spinner()
            # 無論正常結束或發生錯誤，都確保 focus 回到 input
            self._focus_input()
            self._ask_user_future = None
            # 如果有 pending 問題，pop 第一個出來繼續處理
            if self._pending_questions:
                next_q = self._pending_questions.pop(0)
                self._refresh_queue_display()
                self._start_agent(next_q)

    @staticmethod
    def _nullcontext():
        """A no-op context manager for the non-DEBUG path."""
        class _NullContext:
            def __enter__(self):
                return None
            def __exit__(self, *args):
                pass
        return _NullContext()

    async def _cleanup(self) -> None:
        """Clean up resources and exit the app."""
        self._stop_spinner()
        if self._agent_task is not None and not self._agent_task.done():
            self._agent_task.cancel()
        self._pending_questions.clear()
        self._ask_user_future = None
        if self._graph is not None:
            await self._graph._tracer.ashutdown()
        self.exit()
