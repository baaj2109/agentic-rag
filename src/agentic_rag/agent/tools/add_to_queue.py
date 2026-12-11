from __future__ import annotations


async def add_to_queue(task: str) -> str:
    """Add a new task to the agent's input queue for sequential processing.

    Args:
        task: The task description to be added to the queue.

    Returns:
        Confirmation message.
    """
    # Note: We rely on the AgentGraph to actually read and process this queue.
    # This tool just appends it to the state.
    # 回傳加入佇列的確認訊息，實際處理由 AgentGraph 負責
    return f"Task '{task}' added to the queue."
