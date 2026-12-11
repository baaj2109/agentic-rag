from __future__ import annotations
import asyncio
from rich.prompt import Prompt


async def ask_user(question: str, options: list[str] | None = None, allow_other: bool = True) -> str:
    """Ask the user a question with optional choices and wait for their response.

    Use this tool to get permission for sensitive operations,
    clarify ambiguous requests, or ask for missing information.

    Args:
        question: The question or permission request to show to the user.
        options: Optional list of choices for the user.
        allow_other: If options are provided, allow the user to input a custom value.

    Returns:
        The user's response text.
    """

    def _ask():
        prompt_text = f"\n[bold yellow]Agent is asking:[/bold yellow] {question}"  # 組合提示訊息

        choices = options.copy() if options else None  # 複製選項避免修改原始清單
        if choices and allow_other:
            choices.append("Other")  # 允許自訂輸入時加入 Other 選項

        response = Prompt.ask(prompt_text, choices=choices)  # 顯示提示並等待使用者輸入

        if response == "Other" and options:
            return Prompt.ask(
                "[bold cyan]Please enter your custom response[/bold cyan]"
            )  # 使用者選擇 Other 時再次詢問自訂內容
        return response  # 回傳使用者的回應

    # 使用 to_thread 避免阻塞異步 Event Loop，確保 CLI 互動正常
    response = await asyncio.to_thread(_ask)
    return response
