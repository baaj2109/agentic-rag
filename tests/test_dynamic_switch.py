import tempfile
from pathlib import Path

import pytest
from agentic_rag.agent.graph import AgentGraph

pytestmark = pytest.mark.integration


@pytest.mark.asyncio
async def test_agent_switches_directory_dynamically():
    with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
        (Path(tmp1) / "loc1.txt").write_text("you are in location one")
        (Path(tmp2) / "loc2.txt").write_text("you are in location two")

        graph = AgentGraph()
        thread_id = "switch_test"

        # 1. Start in location 1
        state1 = await graph.query("What is in loc1.txt?", file_search_path=str(tmp1), thread_id=thread_id)
        assert "location one" in state1.answer.lower()

        # 2. Ask agent to switch to location 2 and read loc2.txt
        # The agent should call set_base_path(path=tmp2) and then read_file(path="loc2.txt")
        state2 = await graph.query(
            f"Now switch to directory {tmp2} and tell me what is in loc2.txt", thread_id=thread_id
        )

        assert "location two" in state2.answer.lower()
        # Verify the state's path was updated
        assert Path(state2.file_search_path).resolve() == Path(tmp2).resolve()
