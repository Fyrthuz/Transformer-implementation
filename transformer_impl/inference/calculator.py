"""Safe AST-based symbolic arithmetic calculator for Tool-Integrated Reasoning (TIR).

Evaluates basic arithmetic expressions (`+`, `-`, `*`, `/`, `//`, `%`, `**`) inside
`<<expr=...>>` markers or intermediate reasoning steps WITHOUT ever calling `eval()`.
"""
import ast
import operator
import re

_ALLOWED_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_ALLOWED_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_MAX_ABS_VALUE = 1e12
_MAX_EXPONENT = 20
_MAX_EXPR_LEN = 120


def _eval_node(node: ast.AST) -> float | int:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("Only numeric constants allowed")
        val = node.value
        if abs(val) > _MAX_ABS_VALUE:
            raise ValueError("Constant exceeds magnitude limit")
        return val
    if isinstance(node, ast.UnaryOp):
        op_fn = _ALLOWED_UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError("Unsupported unary operator")
        val = op_fn(_eval_node(node.operand))
        if abs(val) > _MAX_ABS_VALUE:
            raise ValueError("Value exceeds magnitude limit")
        return val
    if isinstance(node, ast.BinOp):
        op_fn = _ALLOWED_BIN_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError("Unsupported binary operator")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > _MAX_EXPONENT:
                raise ValueError("Exponent too large")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ZeroDivisionError("Division by zero")
        val = op_fn(left, right)
        if isinstance(val, complex) or abs(val) > _MAX_ABS_VALUE:
            raise ValueError("Result exceeds magnitude limit")
        return val
    raise ValueError(f"Disallowed AST node: {type(node).__name__}")


def _format_number(val: float | int) -> str:
    if isinstance(val, int):
        return str(val)
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{round(float(val), 6):.6f}".rstrip("0").rstrip(".")


def safe_eval_math_expr(expr: str) -> str | None:
    """Safely evaluate an arithmetic expression string. Returns None on invalid/unsafe input."""
    if not expr or len(expr) > _MAX_EXPR_LEN:
        return None
    cleaned = expr.strip().replace(",", "").replace("×", "*").replace("÷", "/")
    cleaned = cleaned.replace("−", "-").replace("^", "**")
    if not cleaned or not re.fullmatch(r"[0-9\s+\-*/().%]+", cleaned):
        return None
    try:
        tree = ast.parse(cleaned, mode="eval")
        val = _eval_node(tree.body)
        return _format_number(val)
    except Exception:
        return None
