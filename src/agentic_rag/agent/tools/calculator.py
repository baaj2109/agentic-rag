from __future__ import annotations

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
    safe = expression.replace("^", "**")  # 將 ^ 轉為 Python 的冪運算
    allowed = {
        "abs": abs, "round": round, "min": min, "max": max, "sum": sum,
        "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos,
        "pi": math.pi, "e": math.e,
    }
    result = eval(safe, {"__builtins__": {}}, allowed)  # 限制 builtins 防止任意程式碼執行
    return str(result)
