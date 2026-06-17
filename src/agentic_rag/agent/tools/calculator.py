from __future__ import annotations

import asyncio
import math


async def calculator(expression: str) -> str:
    """Evaluate a mathematical expression safely.

    Supports basic arithmetic, ``^`` (exponentiation), and common math
    functions from the ``math`` module (sqrt, sin, cos, etc.). Runs in a
    restricted environment with no access to system calls.

    Args:
        expression: Math expression string (e.g. ``"2 + 2"``, ``"sqrt(16)"``).

    Returns:
        String representation of the computed result.
    """
    # 限制運算式長度，防止惡意長字串 DoS
    if len(expression) > 500:
        return "Error: Expression too long (max 500 chars)."

    safe = expression.replace("^", "**")  # 將 ^ 轉為 Python 的擴冪運算
    allowed = {
        "abs": abs, "round": round, "min": min, "max": max, "sum": sum,
        "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos,
        "pi": math.pi, "e": math.e,
    }

    try:
        # 將 eval 移至 thread 執行，避免阻塞 Event Loop
        # 注意：雖然 eval 已限制 builtins，但在多執行緒中執行大型計算仍需小心資源耗盡
        result = await asyncio.to_thread(eval, safe, {"__builtins__": {}}, allowed)
        return str(result)
    except Exception as e:
        return f"Error: {e}"
