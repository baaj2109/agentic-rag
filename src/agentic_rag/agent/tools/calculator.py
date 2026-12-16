from __future__ import annotations

import asyncio
import math
import ast


def _verify_expression(node: ast.AST, allowed_funcs: dict, allowed_names: dict):
    """Recursively verify that the AST node is safe to evaluate.

    Args:
        node (ast.AST): The AST node to verify.
        allowed_funcs (dict): The allowed functions.
        allowed_names (dict): The allowed names.
    """
    if isinstance(node, ast.Expression):
        _verify_expression(node.body, allowed_funcs, allowed_names)
    elif isinstance(node, ast.BinOp):
        _verify_expression(node.left, allowed_funcs, allowed_names)
        _verify_expression(node.right, allowed_funcs, allowed_names)
        # 限制指數運算，防止 CPU 耗盡
        if isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                if node.right.value > 1000:
                    raise ValueError("Exponent too large (max 1000).")
    elif isinstance(node, ast.UnaryOp):
        _verify_expression(node.operand, allowed_funcs, allowed_names)
    elif isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in allowed_funcs:
            raise ValueError(f"Function '{getattr(node.func, 'id', 'unknown')}' is not allowed.")
        for arg in node.args:
            _verify_expression(arg, allowed_funcs, allowed_names)
    elif isinstance(node, ast.Name):
        if node.id not in allowed_names and node.id not in allowed_funcs:
            raise ValueError(f"Variable or constant '{node.id}' is not allowed.")
    elif isinstance(node, ast.Constant):
        # Python 3.8+ uses ast.Constant for all literals
        if not isinstance(node.value, (int, float, complex)):
            raise ValueError("Only numeric constants are allowed.")
    elif isinstance(node, (ast.Constant, ast.UnaryOp, ast.BinOp)):
        # Legacy support for older Python versions
        pass
    else:
        raise ValueError(f"Operation '{type(node).__name__}' is not allowed.")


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

    safe_expr = expression.replace("^", "**")  # 將常見的 ^ 運算子轉為 Python 的 ** 指數運算子

    allowed_funcs = {  # 允許使用的函數白名單
        "abs": abs,
        "round": round,
        "min": min,
        "max": max,
        "sum": sum,
        "sqrt": math.sqrt,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "log": math.log,
        "log10": math.log10,
        "exp": math.exp,
    }
    allowed_names = {"pi": math.pi, "e": math.e}  # 允許使用的數學常數

    try:
        # 1. 解析為 AST
        tree = ast.parse(safe_expr, mode="eval")

        # 2. 驗證 AST 安全性
        _verify_expression(tree, allowed_funcs, allowed_names)

        # 3. 執行運算
        # 即使通過了 AST 驗證，我們依然在 restricted globals 中執行
        allowed = {**allowed_funcs, **allowed_names}
        result = await asyncio.to_thread(eval, safe_expr, {"__builtins__": {}}, allowed)
        return str(result)
    except Exception as e:
        return f"Error: {e}"
