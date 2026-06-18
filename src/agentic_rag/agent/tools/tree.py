from __future__ import annotations

from pathlib import Path
from rich import print
from agentic_rag.config import settings

def _get_directory_tree(base_path: Path, max_depth: int = 3) -> str:
    """一次產生限定深度的樹狀結構"""
    def _render(path: Path, current_depth: int) -> list[str]:
        if current_depth > max_depth:
            return ["  " * current_depth + "... (過深已隱藏)"]
        
        lines = []
        try:
            # We must use sorted() as in the original snippet, or keep it deterministic
            for item in sorted(path.iterdir()):
                # 跳過隱藏檔案或常見忽略資料夾
                if item.name.startswith('.') or item.name in ['__pycache__', 'node_modules', 'venv']:
                    continue
                
                indent = "  " * current_depth
                if item.is_dir():
                    lines.append(f"{indent}📁 {item.name}/")
                    lines.extend(_render(item, current_depth + 1))
                else:
                    lines.append(f"{indent}📄 {item.name}")
        except PermissionError:
            pass
        return lines

    return "\n".join(_render(base_path, 0))

async def tree(directory: str = "", base_path: str | None = None) -> str:
    """Generate a visual tree representation of the directory structure.

    Args:
        directory: Subdirectory path relative to project root.
        base_path: Optional base path override.

    Returns:
        String representation of the directory tree.
    """
    root = Path(base_path or settings.file_search_path).resolve()
    path = (root / directory if directory else root).resolve()
    
    if not str(path).startswith(str(root) + "/") and path != root:
        return f"Error: Directory is outside the current base search path ({root}). If you want to access this directory, please call `set_base_path(path='{path}')` first."
    if not path.exists() or not path.is_dir():
        return f"Error: Directory '{path}' does not exist."
    
    tree = f"{path.name}/\n" + _get_directory_tree(path)
    if settings.debug:
        print(f"\n\n [bold green]tree tool result[/bold green]:\n {tree}\n\n")
    return tree
