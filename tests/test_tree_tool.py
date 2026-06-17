import pytest
from pathlib import Path
import tempfile
import shutil
from agentic_rag.agent.tools.tree import tree

@pytest.mark.asyncio
async def test_tree_tool_format():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        (root / "dir1").mkdir()
        (root / "dir1" / "file1.txt").write_text("hello")
        (root / ".hidden_dir").mkdir()
        (root / "__pycache__").mkdir()
        (root / "file2.md").write_text("world")

        # Set up settings for the test
        from agentic_rag.config import settings
        original_path = settings.file_search_path
        settings.file_search_path = str(root)

        try:
            # We need to adapt the tool to use our expected format
            result = await tree("")
            
            # This is what we expect based on user's snippet
            assert "📁 dir1/" in result
            assert "📄 file1.txt" in result
            assert "📄 file2.md" in result
            assert ".hidden_dir" not in result
            assert "__pycache__" not in result
        finally:
            settings.file_search_path = original_path
