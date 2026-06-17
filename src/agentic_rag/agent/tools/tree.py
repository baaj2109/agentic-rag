from __future__ import annotations

from pathlib import Path
from agentic_rag.config import settings

def _tree_format(path: Path, prefix: str = "", level: int = 0, max_level: int = 2) -> str:
    """Generate a visual tree representation of the directory."""
    if level > max_level:
        return ""
        
    tree_str = ""
    # 忽略無關的目錄
    ignore = {"__pycache__", ".venv", ".git", ".pytest_cache", ".ruff_cache"}
    
    try:
        items = sorted(
            [f for f in path.iterdir() if f.name not in ignore],
            key=lambda x: (not x.is_dir(), x.name)
        )
    except PermissionError:
        return ""

    for i, item in enumerate(items):
        is_last = (i == len(items) - 1)
        connector = "└── " if is_last else "├── "
        
        tree_str += f"{prefix}{connector}{item.name}{'/' if item.is_dir() else ''}\n"
        
        if item.is_dir():
            extension = "    " if is_last else "│   "
            tree_str += _tree_format(item, prefix + extension, level + 1, max_level)
            
    return tree_str

async def tree(directory: str = "") -> str:
    """Generate a visual tree representation of the directory structure.

    Args:
        directory: Subdirectory path relative to project root.

    Returns:
        String representation of the directory tree.
    """
    root = Path(settings.file_search_path).resolve()
    path = (root / directory if directory else root).resolve()
    
    if not str(path).startswith(str(root) + "/") and path != root:
        return "Error: Directory is outside the allowed search path."
    if not path.exists() or not path.is_dir():
        return f"Error: Directory '{path}' does not exist."

    return f"{path.name}/\n" + _tree_format(path)
