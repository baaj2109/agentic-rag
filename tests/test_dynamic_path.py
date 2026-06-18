import pytest
from pathlib import Path
import tempfile
import asyncio
from agentic_rag.agent.graph import AgentGraph

@pytest.mark.asyncio
async def test_dynamic_search_path():
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        (root / "secret.txt").write_text("this is a dynamic secret")
        
        graph = AgentGraph()
        # Query with the dynamic path
        state = await graph.query("What is in secret.txt?", file_search_path=str(root))
        
        # Check if the agent managed to read it
        assert "dynamic secret" in state.answer.lower()

@pytest.mark.asyncio
async def test_dynamic_search_path_isolation():
    with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
        (Path(tmp1) / "file.txt").write_text("path one content")
        (Path(tmp2) / "file.txt").write_text("path two content")
        
        graph = AgentGraph()
        
        # Query path 1
        state1 = await graph.query("What is in file.txt?", file_search_path=str(tmp1), thread_id="t1")
        assert "path one" in state1.answer.lower()
        
        # Query path 2
        state2 = await graph.query("What is in file.txt?", file_search_path=str(tmp2), thread_id="t2")
        assert "path two" in state2.answer.lower()
