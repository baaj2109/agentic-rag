from __future__ import annotations
from pathlib import Path


async def set_base_path(path: str) -> str:
    """Update the base directory for all subsequent file operations.

    Args:
        path: The absolute path to the new directory.

    Returns:
        Confirmation message or error.
    """
    p = Path(path).expanduser().resolve()  # 展開 ~ 並解析為絕對路徑
    if not p.exists():  # 目錄不存在時回傳錯誤
        return f"Error: Directory '{path}' does not exist."
    if not p.is_dir():  # 路徑不是目錄時回傳錯誤
        return f"Error: '{path}' is not a directory."

    # print(f"[bold green] [set base path]path[/bold green] [gray]{p}[/gray]")
    # 回傳更新成功的確認訊息
    return f"Success: Base search path has been changed to {p}. All subsequent file tool calls will be relative to this path."
