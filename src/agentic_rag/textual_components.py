from __future__ import annotations

import io
from textual.app import App, ComposeResult
from textual.screen import Screen
from textual.timer import Timer
from textual.widget import Static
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
        self._widget.update(f"[bold italic green]  {char}  Agent processing...[/bold italic green]")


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
