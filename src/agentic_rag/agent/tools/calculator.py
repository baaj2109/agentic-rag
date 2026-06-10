from __future__ import annotations

import math


async def calculator(expression: str) -> str:
    safe = expression.replace("^", "**")
    allowed = {
        "abs": abs, "round": round, "min": min, "max": max, "sum": sum,
        "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos,
        "pi": math.pi, "e": math.e,
    }
    result = eval(safe, {"__builtins__": {}}, allowed)
    return str(result)
