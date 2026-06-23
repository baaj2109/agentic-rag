from __future__ import annotations

from pathlib import Path

from markitdown import MarkItDown

from agentic_rag.config import settings


async def markitdown(path: str, base_path: str | None = None) -> str:
    """Convert a file to Markdown using MarkItDown and save to temp folder.

    Args:
        path: Absolute or project-relative path to the file.
        base_path: Optional base path override.

    Returns:
        Path to the converted markdown file followed by a content preview,
        or an error message.
    """
    root = Path(base_path or settings.file_search_path).resolve()
    file_path = Path(path)
    if not file_path.is_absolute():
        file_path = (root / path).resolve()
    else:
        file_path = file_path.resolve()

    if not str(file_path).startswith(str(root) + "/") and file_path != root:
        return (
            f"Error: File '{path}' is outside the current base search path ({root}). "
            "If you want to access this file, please call "
            f"`set_base_path(path='{file_path.parent}')` first."
        )

    if not file_path.exists():
        return f"Error: File '{path}' does not exist."
    if not file_path.is_file():
        return f"Error: '{path}' is not a file."

    try:
        converter = MarkItDown()
        result = converter.convert(str(file_path))
        md_content = result.text_content

        temp_dir = settings.temp_folder / "markitdown"
        temp_dir.mkdir(parents=True, exist_ok=True)
        out_path = temp_dir / f"{file_path.stem}.md"
        out_path.write_text(md_content, encoding="utf-8")

        preview = md_content[:500]
        if len(md_content) > 500:
            preview += "..."
        return f"Converted to Markdown: {out_path}\n\n{preview}"
    except Exception as e:
        return f"Error converting '{path}' to Markdown: {e}"
