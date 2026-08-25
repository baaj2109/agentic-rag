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
from textual.events import Click
from textual.message import Message
from textual.screen import Screen
from textual.timer import Timer
from textual.widgets import Button, Header, Input, RichLog, Static, TextArea

from agentic_rag.agent.graph import AgentGraph
from agentic_rag.config import settings
from agentic_rag.storage.vector_store import VectorStore


class DebugStream(io.StringIO):
    """Captures print() output and forwards it to a RichLog widget."""

    def __init__(self, log: RichLog) -> None:
        super().__init__()
        self._log = log
        self._buf = ""
        self._lines: list[str] = []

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
                    self._lines.append(line)
                    self._log.write(Text(line, style="dim cyan"))
            self._buf = ""
        super().write(s)


class HistoryInput(Input):
    """Input widget with up/down arrow history recall."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._history: list[str] = []
        self._history_index: int = 0

    def add_to_history(self, text: str) -> None:
        """Append a non-empty, non-duplicate entry to the history."""
        if not text:
            return
        if self._history and self._history[-1] == text:
            self._history_index = len(self._history)
            return
        self._history.append(text)
        self._history_index = len(self._history)

    def key_up(self) -> None:
        """Recall previous history entry."""
        if not self._history:
            return
        if self._history_index > 0:
            self._history_index -= 1
            self.value = self._history[self._history_index]
            self.cursor_position = len(self.value)

    def key_down(self) -> None:
        """Recall next history entry (blank when at the end)."""
        if self._history_index >= len(self._history):
            return
        self._history_index += 1
        if self._history_index < len(self._history):
            self.value = self._history[self._history_index]
        else:
            self.value = ""
        self.cursor_position = len(self.value)


class Spinner:
    """A Braille spinner animation that updates a ``Static`` widget."""

    _CHARS = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def __init__(self, widget: Static) -> None:
        self._widget = widget
        self._timer: Timer | None = None
        self._idx = 0
        self.running = False

    def start(self, app: App) -> None:
        """Start the spinner animation.

        Args:
            app: Textual App instance (needed for ``set_interval``).
        """
        if self.running:
            return
        self.running = True
        self._idx = 0
        self._widget.display = True
        self._update()
        self._timer = app.set_interval(0.12, self._tick)

    def stop(self) -> None:
        """Stop the spinner animation and hide the widget."""
        self.running = False
        if self._timer is not None:
            self._timer.stop()
            self._timer = None
        self._widget.display = False

    def _tick(self) -> None:
        self._idx += 1
        self._update()

    def _update(self) -> None:
        char = self._CHARS[self._idx % len(self._CHARS)]
        self._widget.update(
            f"[bold italic green]  {char}  Agent processing...[/bold italic green]"
        )


class ChatLog(RichLog):
    """RichLog that emits ``DoubleClicked`` on double-click."""

    class DoubleClicked(Message):
        """Double-click detected on the chat log."""

    async def _on_click(self, event: Click) -> None:
        if event.chain >= 2:
            self.post_message(self.DoubleClicked())
            event.stop()
        else:
            await super()._on_click(event)


class DebugLog(RichLog):
    """RichLog that emits ``DoubleClicked`` on double-click for debug pane."""

    class DoubleClicked(Message):
        """Double-click detected on the debug log."""

    async def _on_click(self, event: Click) -> None:
        if event.chain >= 2:
            self.post_message(self.DoubleClicked())
            event.stop()
        else:
            await super()._on_click(event)


class MessagePopup(Screen):
    """Modal screen showing conversation text in a selectable ``TextArea``."""

    CSS = """
    #popup-text {
        height: 1fr;
        border: round $primary;
        margin: 0 1;
    }
    #popup-close {
        dock: bottom;
        margin: 0 1 1 1;
    }
    """

    def __init__(self, text: str, title: str = "History") -> None:
        super().__init__()
        self._text = text
        self.title = title

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield TextArea(self._text, id="popup-text", read_only=True)
        yield Button("Close", id="popup-close", variant="primary")

    def key_escape(self) -> None:
        self.dismiss()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss()


class TUI(App):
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
    #spinner {
        height: 1;
        margin: 0 1 0 2;
        display: none;
    }
    #cancel-confirm {
        height: 1;
        margin: 0 1;
        display: none;
        background: $boost;
        text-align: center;
    }
    #debug-log {
        height: 16;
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
        self._debug_stream: DebugStream | None = None   # debug stream for popup
        self._spinner: Spinner | None = None            # spinner 動畫實例
        self._confirm_timer: Timer | None = None        # 5 秒 auto-dismiss timer

    def compose(self) -> ComposeResult:
        """Build the widget tree: header, queue panel, chat log, debug pane, input."""
        yield Header(show_clock=True)
        yield RichLog(id="queue-log", highlight=True, markup=True)
        yield ChatLog(id="chat-log", highlight=True, markup=True)
        yield Static(id="spinner")
        yield Static(id="cancel-confirm")
        yield DebugLog(id="debug-log", highlight=True, markup=True)
        yield HistoryInput(id="chat-input", placeholder="Type your message and press Enter...")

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
    def _render_rewrite_msg(text: str) -> Panel:
        return Panel(
            Text(text, style="bright_white"),
            title="[bold blue]Rewritten question[/bold blue]",
            title_align="left",
            border_style="blue",
            subtitle="(query after rewrite / expansion)",
            subtitle_align="left",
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

    # ── 訊息緩衝區 ────────────────────────────────────────────────

    def _add_chat_message(self, msg: Any, *, add_sep: bool = True) -> None:
        """Append a renderable to the chat buffer and directly to the chat log.

        Never calls ``clear()``, so the scroll position is never disturbed.

        Args:
            msg: Renderable 物件。
            add_sep: 是否在 msg 前插入 separator。
        """
        chat = self.query_one("#chat-log", ChatLog)
        if add_sep and self._chat_messages:
            sep = self._render_separator()
            self._chat_messages.append(sep)
            chat.write(sep)
        self._chat_messages.append(msg)
        chat.write(msg)

    # ── Spinner 動畫 ──────────────────────────────────────────────

    def _start_spinner(self) -> None:
        """Show the spinner widget and begin rotation."""
        self._spinner.start(self)

    def _stop_spinner(self) -> None:
        """Hide the spinner widget and stop the animation timer."""
        self._spinner.stop()

    # ── 初始設定 ──────────────────────────────────────────────────

    def on_mount(self) -> None:
        self.title = "Ragout"
        # self.sub_title="Vurbo.AI"
        # 顯示歡迎訊息與 vector store 狀態
        welcome = "[bold]Agentic RAG Chat[/bold]\nType 'exit' to quit"
        if self._path:
            welcome += f"\nSearch path: {self._path}"
        store = VectorStore()
        welcome += f"\nDocuments in store: {store.count()}"
        self._add_chat_message(Panel(welcome, title="Welcome", border_style="magenta"), add_sep=False)

        # DEBUG 模式時顯示 debug pane
        if settings.debug:
            self.query_one("#debug-log", DebugLog).styles.display = "block"

        self._graph = AgentGraph()
        self._spinner = Spinner(self.query_one("#spinner", Static))
        self.query_one("#chat-input", HistoryInput).focus()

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
        self.query_one("#chat-input", HistoryInput).focus()

    def _build_conversation_text(self) -> str:
        """Extract plain text from all chat messages for copying or popup."""
        parts: list[str] = []
        for msg in self._chat_messages:
            if isinstance(msg, Text):
                parts.append(msg.plain)
            elif isinstance(msg, Panel):
                content = msg.renderable
                if isinstance(content, Text):
                    parts.append(content.plain)
                elif isinstance(content, Markdown):
                    # parts.append(str(content))
                    from rich.console import Console
                    console = Console()
                    with console.capture() as capture:
                        console.print(content)
                    parts.append(capture.get())
                else:
                    parts.append(str(content))
            else:
                parts.append(str(msg))
        return "\n".join(parts)

    def on_chat_log_double_clicked(self, event: ChatLog.DoubleClicked) -> None:
        """Open a popup with selectable conversation text on double-click."""
        text = self._build_conversation_text()
        self.push_screen(MessagePopup(text))

    def on_debug_log_double_clicked(self, event: DebugLog.DoubleClicked) -> None:
        """Open a popup with selectable debug text on double-click."""
        if self._debug_stream and self._debug_stream._lines:
            text = "\n".join(self._debug_stream._lines)
        else:
            text = "(no debug output)"
        self.push_screen(MessagePopup(text, title="Debug Log"))

    def key_escape(self) -> None:
        """Cancel the current agent task with double-ESC confirmation."""
        if self._agent_task is not None and not self._agent_task.done():
            confirm = self.query_one("#cancel-confirm", Static)
            if confirm.display:
                self._execute_cancel()
            else:
                confirm.display = True
                confirm.update("[bold yellow] Press ESC again to cancel (auto-dismiss in 5s) [/bold yellow]")
                if self._confirm_timer is not None:
                    self._confirm_timer.reset(5)
                else:
                    self._confirm_timer = self.set_timer(5, self._dismiss_cancel_confirm)

    def _execute_cancel(self) -> None:
        """Actually cancel the agent task."""
        self._dismiss_cancel_confirm()
        if self._agent_task is not None and not self._agent_task.done():
            self._agent_task.cancel()
            self._pending_questions.clear()
            self._refresh_queue_display()
        if self._spinner is not None and self._spinner.running:
            self._stop_spinner()
        self._ask_user_future = None
        self._focus_input()
        self._add_chat_message(
            Text("Cancelled", style="yellow")
        )

    def _dismiss_cancel_confirm(self) -> None:
        """Hide the cancel-confirm bar."""
        if self._confirm_timer is not None:
            self._confirm_timer.stop()
            self._confirm_timer = None
        confirm = self.query_one("#cancel-confirm", Static)
        confirm.display = False
        confirm.update("")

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

        self._dismiss_cancel_confirm()

        input_widget = self.query_one("#chat-input", HistoryInput)
        input_widget.add_to_history(question)
        input_widget.clear()

        # exit / quit 時清理並結束
        if question.lower() in ("exit", "quit"):
            self.run_worker(self._cleanup())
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

            async def handle_rewrite(text: str) -> None:
                """Show the rewritten (expanded) question as its own chat bubble."""
                self._add_chat_message(self._render_rewrite_msg(text))

            self._graph.on_rewrite = handle_rewrite

            if settings.debug:
                self._add_chat_message(
                    Text(f"  [DEBUG] file_search_path: {self._path}", style="bold yellow"),
                    add_sep=False,
                )
                async def handle_status(msg: str):
                    if msg.startswith("Switching to") or msg.startswith("Plan:"):
                        self._add_chat_message(
                            Text(f"  [DEBUG] {msg}", style="bold yellow"),
                            add_sep=False,
                        )
                    else:
                        self._add_chat_message(
                            Text(f"  {msg}", style="dim italic"),
                            add_sep=False,
                        )
                self._graph.on_status = handle_status
                debug_log = self.query_one("#debug-log", DebugLog)
                debug_log.clear()
                self._debug_stream = DebugStream(debug_log)
                ctx = redirect_stdout(self._debug_stream)
            else:
                async def handle_status(msg: str):
                    if "[" in msg and ("[/" in msg or "]" in msg):
                        self._add_chat_message(
                            Text.from_markup(f"  {msg}"),
                            add_sep=False,
                        )
                    else:
                        self._add_chat_message(
                            Text(f"  {msg}", style="dim italic"),
                            add_sep=False,
                        )
                self._graph.on_status = handle_status
                ctx = self._nullcontext()

            with ctx:
                # 執行 LangGraph agent 主流程
                result = await self._graph.query(
                    question, thread_id=self._thread_id, file_search_path=self._path,
                    allow_web_search=False
                )

                # 更新 agent 內部任務佇列顯示
                self._current_queue = result.input_queue
                self._refresh_queue_display()

                # 同步 agent 內部變更的路徑回 TUI
                if result.file_search_path:
                    self._path = result.file_search_path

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
            self._dismiss_cancel_confirm()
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
