from __future__ import annotations

import io
from textual.app import App, ComposeResult
from textual.screen import Screen
from textual.timer import Timer
from textual.widgets import Static
from rich.text import Text
from textual.widgets import Button, Header, Input, RichLog, TextArea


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
        self._buf += s  # 累積輸入片段
        if "\n" in self._buf:  # 收到換行時整行輸出
            lines = self._buf.rstrip("\n").split("\n")
            for line in lines:
                if line.rstrip():
                    self._lines.append(line)  # 記錄行內容
                    self._log.write(Text(line, style="dim cyan"))  # 寫入 debug log
            self._buf = ""  # 清空緩衝
        super().write(s)  # 保留 StringIO 原始寫入行為


class HistoryInput(Input):
    """Input widget with up/down arrow history recall."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._history: list[str] = []  # 命令歷史列表
        self._history_index: int = 0  # 目前歷史索引

    def add_to_history(self, text: str) -> None:
        """Append a non-empty, non-duplicate entry to the history."""
        if not text:  # 忽略空白輸入
            return
        if self._history and self._history[-1] == text:  # 避免重複
            self._history_index = len(self._history)
            return
        self._history.append(text)  # 新增歷史項目
        self._history_index = len(self._history)  # 更新索引

    def key_up(self) -> None:
        """Recall previous history entry."""
        if not self._history:  # 無歷史則不動作
            return
        if self._history_index > 0:  # 往前一筆
            self._history_index -= 1
            self.value = self._history[self._history_index]  # 填入歷史文字
            self.cursor_position = len(self.value)  # 遊標移至末尾

    def key_down(self) -> None:
        """Recall next history entry (blank when at the end)."""
        if self._history_index >= len(self._history):  # 已在末尾
            return
        self._history_index += 1  # 往後一筆
        if self._history_index < len(self._history):
            self.value = self._history[self._history_index]
        else:
            self.value = ""  # 清空輸入
        self.cursor_position = len(self.value)


class Spinner:
    """A Braille spinner animation that updates a ``Static`` widget."""

    _CHARS = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def __init__(self, widget: Static) -> None:
        self._widget = widget  # 綁定的 Static 元件
        self._timer: Timer | None = None  # 動畫計時器
        self._idx = 0  # 動畫幀索引
        self.running = False  # 執行狀態旗標

    def start(self, app: App) -> None:
        """Start the spinner animation.

        Args:
            app: Textual App instance (needed for ``set_interval``).
        """
        if self.running:  # 已在執行則不重複啟動
            return
        self.running = True
        self._idx = 0
        self._widget.display = True  # 顯示 spinner
        self._update()
        self._timer = app.set_interval(0.12, self._tick)  # 設定動畫間隔

    def stop(self) -> None:
        """Stop the spinner animation and hide the widget."""
        self.running = False
        if self._timer is not None:
            self._timer.stop()  # 停止計時器
            self._timer = None
        self._widget.display = False  # 隱藏 spinner

    def _tick(self) -> None:
        self._idx += 1  # 前進一幀
        self._update()

    def _update(self) -> None:
        char = self._CHARS[self._idx % len(self._CHARS)]  # 取得目前 spinner 字元
        self._widget.update(f"[bold italic green]  {char}  Agent processing...[/bold italic green]")  # 更新顯示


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
        self._text = text  # 顯示內容
        self.title = title  # 視窗標題

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)  # 標題列
        yield TextArea(self._text, id="popup-text", read_only=True)  # 可選取文字區
        yield Button("Close", id="popup-close", variant="primary")  # 關閉按鈕

    def key_escape(self) -> None:
        self.dismiss()  # ESC 關閉視窗

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss()  # 按鈕關閉視窗
