from __future__ import annotations

import asyncio
import traceback
from contextlib import redirect_stdout
from typing import Any

from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text
from agentic_rag.textual_components import DebugStream, HistoryInput, MessagePopup, Spinner
from textual.app import App, ComposeResult
from textual.events import Click
from textual.message import Message
from textual.timer import Timer
from textual.widgets import Header, Input, RichLog, Static

from agentic_rag.agent.graph import AgentGraph
from agentic_rag.config import settings
from agentic_rag.storage.vector_store import VectorStore


class ChatLog(RichLog):
    """RichLog that emits ``DoubleClicked`` on double-click."""

    class DoubleClicked(Message):
        """Double-click detected on the chat log."""

    async def _on_click(self, event: Click) -> None:
        if event.chain >= 2:  # 雙擊
            self.post_message(self.DoubleClicked())  # 發送雙擊訊息
            event.stop()  # 停止事件傳播
        else:
            await super()._on_click(event)  # 交由父類處理


class DebugLog(RichLog):
    """RichLog that emits ``DoubleClicked`` on double-click for debug pane."""

    class DoubleClicked(Message):
        """Double-click detected on the debug log."""

    async def _on_click(self, event: Click) -> None:
        if event.chain >= 2:  # 雙擊
            self.post_message(self.DoubleClicked())  # 發送雙擊訊息
            event.stop()  # 停止事件傳播
        else:
            await super()._on_click(event)  # 交由父類處理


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
        self._graph: AgentGraph | None = None  # agent graph, 在 on_mount 初始化
        self._thread_id = "chat_session"  # LangGraph thread id
        self._ask_user_future: asyncio.Future[str] | None = None  # 等待使用者回覆 agent 提問
        self._current_queue: list[str] = []  # agent 內部任務佇列 (add_to_queue)
        self._agent_task: asyncio.Task | None = None  # 當前 agent 的 asyncio task
        self._pending_questions: list[str] = []  # 等待處理的使用者問題
        self._chat_messages: list[Any] = []  # chat-log 內容緩衝區
        self._debug_stream: DebugStream | None = None  # debug stream for popup
        self._spinner: Spinner | None = None  # spinner 動畫實例
        self._confirm_timer: Timer | None = None  # 5 秒 auto-dismiss timer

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
        return Panel(Text(text), title="[bold cyan]You[/bold cyan]", title_align="left", border_style="cyan")

    @staticmethod
    def _render_agent_msg(md: str) -> Panel:
        return Panel(Markdown(md), title="[bold green]Assistant[/bold green]", title_align="left", border_style="green")

    @staticmethod
    def _render_ask_msg(q: str, hint: str) -> Panel:
        return Panel(
            Text(f"{q}{hint}"), title="[bold yellow]Agent asks[/bold yellow]", title_align="left", border_style="yellow"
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
        return Panel(Text(e, style="red"), title="[bold red]Error[/bold red]", title_align="left", border_style="red")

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
        chat = self.query_one("#chat-log", ChatLog)  # 取得 chat log widget
        if add_sep and self._chat_messages:  # 若需要分隔線且已有訊息
            sep = self._render_separator()  # 產生分隔線
            self._chat_messages.append(sep)  # 緩衝區加入分隔線
            chat.write(sep)  # 寫入 chat log
        self._chat_messages.append(msg)  # 緩衝區加入訊息
        chat.write(msg)  # 寫入 chat log

    # ── Spinner 動畫 ──────────────────────────────────────────────

    def _start_spinner(self) -> None:
        """Show the spinner widget and begin rotation."""
        self._spinner.start(self)  # 啟動 spinner 動畫

    def _stop_spinner(self) -> None:
        """Hide the spinner widget and stop the animation timer."""
        self._spinner.stop()  # 停止 spinner 動畫

    # ── 初始設定 ──────────────────────────────────────────────────

    def on_mount(self) -> None:
        """
        Called when the app is mounted.
        """
        self.title = "Ragout"  # 設定視窗標題
        # self.sub_title="Vurbo.AI"
        # 顯示歡迎訊息與 vector store 狀態
        welcome = "[bold]Agentic RAG Chat[/bold]\nType 'exit' to quit"  # 歡迎訊息
        if self._path:  # 若指定搜尋路徑則顯示
            welcome += f"\nSearch path: {self._path}"
        store = VectorStore()  # 建立向量儲存
        welcome += f"\nDocuments in store: {store.count()}"  # 顯示文件數量
        self._add_chat_message(Panel(welcome, title="Welcome", border_style="magenta"), add_sep=False)  # 顯示歡迎面板

        # DEBUG 模式時顯示 debug pane
        if settings.debug:
            self.query_one("#debug-log", DebugLog).styles.display = "block"  # 顯示 debug 面板

        self._graph = AgentGraph()  # 建立 agent graph
        self._spinner = Spinner(self.query_one("#spinner", Static))  # 建立 spinner
        self.query_one("#chat-input", HistoryInput).focus()  # 聚焦輸入框

    # ── Queue 顯示 ────────────────────────────────────────────────

    def _refresh_queue_display(self) -> None:
        """Update the queue-log widget with pending questions & agent task queue."""
        qlog = self.query_one("#queue-log", RichLog)  # 取得 queue log widget
        qlog.clear()  # 清空顯示
        parts = []  # 組裝顯示內容
        # 顯示等待中的使用者問題
        if self._pending_questions:
            lines = "\n".join(f"[bold yellow]▶[/bold yellow] {q}" for q in self._pending_questions)  # 格式化待處理問題
            parts.append(f"[bold yellow]Pending Questions[/bold yellow]\n{lines}")  # 加入待處理問題區塊
        # 顯示 agent 內部的任務佇列（add_to_queue 累積的）
        if self._current_queue:
            lines = "\n".join(
                f"[bold magenta]◉[/bold magenta] {task}" for task in self._current_queue
            )  # 格式化任務佇列
            parts.append(f"[bold magenta]Task Queue[/bold magenta]\n{lines}")  # 加入任務佇列區塊
        if parts:  # 若有內容則顯示
            qlog.write(Panel("\n\n".join(parts), border_style="magenta"))  # 寫入 queue 面板
            qlog.styles.display = "block"  # 顯示 widget
        else:
            qlog.styles.display = "none"  # 隱藏 widget

    # ── 輸入控制 ──────────────────────────────────────────────────

    def _focus_input(self) -> None:
        """Ensure the input widget has keyboard focus."""
        self.query_one("#chat-input", HistoryInput).focus()  # 聚焦輸入框

    def _build_conversation_text(self) -> str:
        """Extract plain text from all chat messages for copying or popup."""
        parts: list[str] = []  # 收集純文字片段
        for msg in self._chat_messages:  # 遍歷所有 chat 訊息
            if isinstance(msg, Text):  # Text 直接取純文字
                parts.append(msg.plain)
            elif isinstance(msg, Panel):  # Panel 取其 renderable
                content = msg.renderable
                if isinstance(content, Text):  # Text 內容
                    parts.append(content.plain)
                elif isinstance(content, Markdown):  # Markdown 渲染成文字
                    # parts.append(str(content))
                    from rich.console import Console

                    console = Console()  # 建立 console
                    with console.capture() as capture:  # 擷取輸出
                        console.print(content)
                    parts.append(capture.get())  # 加入擷取結果
                else:
                    parts.append(str(content))  # 其他型別轉字串
            else:
                parts.append(str(msg))  # 非 Text/Panel 轉字串
        return "\n".join(parts)  # 合併所有片段

    def on_chat_log_double_clicked(self, event: ChatLog.DoubleClicked) -> None:
        """Open a popup with selectable conversation text on double-click."""
        text = self._build_conversation_text()  # 建立對話文字
        self.push_screen(MessagePopup(text))  # 開啟 popup

    def on_debug_log_double_clicked(self, event: DebugLog.DoubleClicked) -> None:
        """Open a popup with selectable debug text on double-click."""
        if self._debug_stream and self._debug_stream._lines:  # 若有 debug 輸出
            text = "\n".join(self._debug_stream._lines)  # 合併 debug 行
        else:
            text = "(no debug output)"  # 無輸出
        self.push_screen(MessagePopup(text, title="Debug Log"))  # 開啟 debug popup

    def key_escape(self) -> None:
        """Cancel the current agent task with double-ESC confirmation."""
        if self._agent_task is not None and not self._agent_task.done():  # agent 正在執行
            confirm = self.query_one("#cancel-confirm", Static)  # 取得取消確認 widget
            if confirm.display:  # 已顯示確認 → 執行取消
                self._execute_cancel()
            else:  # 首次 ESC → 顯示確認
                confirm.display = True
                confirm.update(
                    "[bold yellow] Press ESC again to cancel (auto-dismiss in 5s) [/bold yellow]"
                )  # 提示再按 ESC
                if self._confirm_timer is not None:  # 重設計時器
                    self._confirm_timer.reset(5)
                else:
                    self._confirm_timer = self.set_timer(5, self._dismiss_cancel_confirm)  # 5 秒自動消失

    def _execute_cancel(self) -> None:
        """Actually cancel the agent task."""
        self._dismiss_cancel_confirm()  # 隱藏取消確認列
        if self._agent_task is not None and not self._agent_task.done():  # 取消進行中的 task
            self._agent_task.cancel()
            self._pending_questions.clear()  # 清空待處理問題
            self._refresh_queue_display()  # 更新 queue 顯示
        if self._spinner is not None and self._spinner.running:  # 停止 spinner
            self._stop_spinner()
        self._ask_user_future = None  # 清除 ask_user future
        self._focus_input()  # 聚焦輸入框
        self._add_chat_message(Text("Cancelled", style="yellow"))  # 顯示取消訊息

    def _dismiss_cancel_confirm(self) -> None:
        """Hide the cancel-confirm bar."""
        if self._confirm_timer is not None:  # 停止計時器
            self._confirm_timer.stop()
            self._confirm_timer = None
        confirm = self.query_one("#cancel-confirm", Static)  # 取得 widget
        confirm.display = False  # 隱藏
        confirm.update("")  # 清空內容

    def _start_agent(self, question: str) -> None:
        """Create an asyncio task to run the agent.

        Args:
            question: 使用者輸入的問題。
        """
        self._agent_task = asyncio.create_task(self._run_agent(question))  # 建立 agent 任務

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Handle user input: route to ask_user, queue, or start agent.

        Args:
            event: Input.Submitted，包含使用者輸入的文字。
        """
        question = event.value.strip()  # 取得輸入文字
        if not question:  # 空輸入忽略
            return

        self._dismiss_cancel_confirm()  # 隱藏取消確認列

        input_widget = self.query_one("#chat-input", HistoryInput)  # 取得輸入 widget
        input_widget.add_to_history(question)  # 加入歷史
        input_widget.clear()  # 清空輸入

        # exit / quit 時清理並結束
        if question.lower() in ("exit", "quit"):
            self.run_worker(self._cleanup())  # 啟動清理 worker
            return

        # 如果 agent 正在等待使用者回覆 (handle_ask_user)，直接送過去
        if self._ask_user_future is not None and not self._ask_user_future.done():
            self._ask_user_future.set_result(question)  # 設定 future 結果
            return

        # Agent 忙碌中 → 先把問題放進待處理佇列
        if self._agent_task is not None and not self._agent_task.done():
            self._pending_questions.append(question)  # 加入待處理問題
            self._refresh_queue_display()  # 更新 queue 顯示
        else:
            # Agent 空閒 → 直接啟動
            self._start_agent(question)  # 啟動 agent

    # ── Agent 主要流程 ────────────────────────────────────────────

    async def _run_agent(self, question: str) -> None:
        """Execute one agent query turn and display the result.

        Args:
            question: 使用者輸入的問題。
        """
        assert self._graph is not None  # 確保 graph 已初始化
        try:
            # 從 queue pop 出來後才顯示在對話匡
            self._add_chat_message(self._render_user_msg(question))  # 顯示使用者訊息
            # 顯示動態 spinner
            self._start_spinner()  # 啟動 spinner

            # 註冊 on_ask_user callback：agent 需要使用者回覆時暫停並等輸入
            async def handle_ask_user(q: str, options: list[str] | None = None, allow_other: bool = True) -> str:
                """Handle agent asking the user a question.

                Args:
                    q: Agent 提出的問題。
                    options: 選項列表（可選）。
                    allow_other: 是否允許自訂回答。
                """
                self._stop_spinner()  # 停止 spinner
                hint = ""
                if options:  # 若有選項則組成提示
                    hint = f"\nOptions: {', '.join(options)}"
                    if allow_other:
                        hint += " (or type your own)"
                self._add_chat_message(self._render_ask_msg(q, hint))  # 顯示 agent 提問
                self._focus_input()  # 聚焦輸入框
                # 建立 future，等待 on_input_submitted 填入使用者的回應
                loop = asyncio.get_running_loop()  # 取得事件迴圈
                self._ask_user_future = loop.create_future()  # 建立 future
                response = await self._ask_user_future  # 等待使用者回覆
                self._ask_user_future = None  # 清除 future
                self._start_spinner()  # 使用者回應後繼續旋轉
                self._add_chat_message(self._render_user_msg(response))  # 顯示使用者回覆
                return response  # 回傳使用者回覆

            self._graph.on_ask_user = handle_ask_user  # 註冊 ask_user callback

            async def handle_rewrite(text: str) -> None:  # 顯示改寫後問題的 callback
                """Show the rewritten (expanded) question as its own chat bubble."""
                self._add_chat_message(self._render_rewrite_msg(text))  # 顯示改寫後的問題

            self._graph.on_rewrite = handle_rewrite  # 註冊 rewrite callback

            if settings.debug:
                self._add_chat_message(
                    Text(f"  [DEBUG] file_search_path: {self._path}", style="bold yellow"), add_sep=False
                )

                async def handle_status(msg: str):
                    if msg.startswith("Switching to") or msg.startswith("Plan:"):
                        self._add_chat_message(Text(f"  [DEBUG] {msg}", style="bold yellow"), add_sep=False)
                    else:
                        self._add_chat_message(Text(f"  {msg}", style="dim italic"), add_sep=False)

                self._graph.on_status = handle_status  # 註冊 status callback
                debug_log = self.query_one("#debug-log", DebugLog)  # 取得 debug log
                debug_log.clear()  # 清空 debug log
                self._debug_stream = DebugStream(debug_log)  # 建立 debug stream
                ctx = redirect_stdout(self._debug_stream)  # 重新導向 stdout
            else:

                async def handle_status(msg: str):  # 非 debug 模式的 status 處理
                    if "[" in msg and ("[/" in msg or "]" in msg):
                        self._add_chat_message(Text.from_markup(f"  {msg}"), add_sep=False)
                    else:
                        self._add_chat_message(Text(f"  {msg}", style="dim italic"), add_sep=False)

                self._graph.on_status = handle_status  # 註冊 status callback
                ctx = self._nullcontext()  # 無操作 context

            with ctx:  # 進入 context（debug 重新導向或空操作）
                # 執行 LangGraph agent 主流程
                result = await self._graph.query(
                    question, thread_id=self._thread_id, file_search_path=self._path, allow_web_search=False
                )  # 執行 agent 查詢

                # 更新 agent 內部任務佇列顯示
                self._current_queue = result.input_queue  # 同步任務佇列
                self._refresh_queue_display()  # 更新 queue 顯示

                # 同步 agent 內部變更的路徑回 TUI
                if result.file_search_path:  # 若 agent 變更了搜尋路徑
                    self._path = result.file_search_path  # 同步路徑

                # 顯示最終回答（Markdown 渲染）
                self._add_chat_message(self._render_agent_msg(result.answer))  # 顯示最終回答
        except asyncio.CancelledError:
            raise  # 讓上層知道 task 被 cancel 了
        except Exception as e:  # 捕捉其他例外
            self._add_chat_message(self._render_error_msg(str(e)))  # 顯示錯誤訊息
            if settings.debug:
                traceback.print_exc()  # 印出堆疊
        finally:
            # 停止旋轉動畫
            self._stop_spinner()  # 停止 spinner
            self._dismiss_cancel_confirm()  # 隱藏取消確認
            # 無論正常結束或發生錯誤，都確保 focus 回到 input
            self._focus_input()  # 聚焦輸入框
            self._ask_user_future = None  # 清除 future
            # 如果有 pending 問題，pop 第一個出來繼續處理
            if self._pending_questions:  # 處理待處理問題
                next_q = self._pending_questions.pop(0)  # 取出第一個
                self._refresh_queue_display()  # 更新 queue 顯示
                self._start_agent(next_q)  # 啟動下一個 agent

    @staticmethod
    def _nullcontext():
        """A no-op context manager for the non-DEBUG path."""

        class _NullContext:  # 無操作 context manager
            def __enter__(self):
                return None

            def __exit__(self, *args):
                pass

        return _NullContext()

    async def _cleanup(self) -> None:
        """Clean up resources and exit the app."""
        self._stop_spinner()  # 停止 spinner
        if self._agent_task is not None and not self._agent_task.done():  # 取消 agent 任務
            self._agent_task.cancel()
        self._pending_questions.clear()  # 清空待處理問題
        self._ask_user_future = None  # 清除 future
        if self._graph is not None:  # 關閉 tracer
            await self._graph._tracer.ashutdown()
        self.exit()  # 結束 app
