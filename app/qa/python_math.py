"""AST-sandboxed Python arithmetic and ML formula evaluator (never uses eval/exec)."""

import ast
import math
import operator
from typing import Any


class UnsafeMathExpressionError(ValueError):
    """Raised when a math expression contains disallowed AST constructs or symbols."""


class MathEvaluationError(ValueError):
    """Raised when a valid math expression fails during arithmetic evaluation."""


def _sigmoid(z: float) -> float:
    """Numerically stable logistic sigmoid function."""
    val = float(z)
    if val >= 0:
        return 1.0 / (1.0 + math.exp(-val))
    ez = math.exp(val)
    return ez / (1.0 + ez)


def _softmax(values: list[float] | tuple[float, ...]) -> list[float]:
    """Numerically stable softmax over a sequence of numeric scores."""
    if not isinstance(values, (list, tuple)) or not values:
        raise MathEvaluationError("softmax requires a non-empty list or tuple of numbers.")
    nums = [float(v) for v in values]
    m = max(nums)
    exps = [math.exp(v - m) for v in nums]
    total = sum(exps)
    return [v / total for v in exps]


def _safe_pow(base: float, exponent: float) -> float:
    if abs(float(exponent)) > 1000:
        raise MathEvaluationError("Exponent magnitude exceeds safe limit (1000).")
    return float(base) ** float(exponent)


SAFE_CONSTANTS: dict[str, float] = {
    "e": math.e,
    "pi": math.pi,
}

SAFE_FUNCTIONS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "len": len,
    "pow": _safe_pow,
    "exp": math.exp,
    "log": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "sqrt": math.sqrt,
    "fabs": math.fabs,
    "floor": math.floor,
    "ceil": math.ceil,
    "sigmoid": _sigmoid,
    "softmax": _softmax,
}

BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: _safe_pow,
}

UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
}

COMPARE_OPS: dict[type[ast.cmpop], Any] = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}


def _eval_node(node: ast.AST, env: dict[str, Any]) -> Any:
    """Recursively evaluate a whitelisted AST node."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise UnsafeMathExpressionError(
                f"Only numeric constants are allowed, got {type(node.value).__name__}."
            )
        return node.value

    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        if node.id in SAFE_CONSTANTS:
            return SAFE_CONSTANTS[node.id]
        raise UnsafeMathExpressionError(f"Unknown or disallowed variable: {node.id}")

    if isinstance(node, ast.List):
        return [_eval_node(elt, env) for elt in node.elts]

    if isinstance(node, ast.Tuple):
        return tuple(_eval_node(elt, env) for elt in node.elts)

    if isinstance(node, ast.UnaryOp):
        op_fn = UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise UnsafeMathExpressionError(f"Disallowed unary operator: {type(node.op).__name__}")
        return op_fn(_eval_node(node.operand, env))

    if isinstance(node, ast.BinOp):
        op_fn = BIN_OPS.get(type(node.op))
        if op_fn is None:
            raise UnsafeMathExpressionError(f"Disallowed binary operator: {type(node.op).__name__}")
        left = _eval_node(node.left, env)
        right = _eval_node(node.right, env)
        try:
            return op_fn(left, right)
        except ZeroDivisionError as exc:
            raise MathEvaluationError("Division by zero.") from exc
        except OverflowError as exc:
            raise MathEvaluationError("Arithmetic overflow.") from exc

    if isinstance(node, ast.Compare):
        left = _eval_node(node.left, env)
        for cmp_op, comparator in zip(node.ops, node.comparators):
            op_fn = COMPARE_OPS.get(type(cmp_op))
            if op_fn is None:
                raise UnsafeMathExpressionError(
                    f"Disallowed comparison operator: {type(cmp_op).__name__}"
                )
            right = _eval_node(comparator, env)
            if not op_fn(left, right):
                return False
            left = right
        return True

    if isinstance(node, ast.IfExp):
        cond = _eval_node(node.test, env)
        return _eval_node(node.body, env) if cond else _eval_node(node.orelse, env)

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise UnsafeMathExpressionError("Only direct whitelisted function calls are allowed.")
        if node.keywords:
            raise UnsafeMathExpressionError("Keyword arguments are not supported in math tool.")
        fn_name = node.func.id
        fn = SAFE_FUNCTIONS.get(fn_name)
        if fn is None:
            raise UnsafeMathExpressionError(f"Disallowed function call: {fn_name}")
        args = [_eval_node(arg, env) for arg in node.args]
        try:
            return fn(*args)
        except Exception as exc:
            raise MathEvaluationError(f"Error calling {fn_name}: {exc}") from exc

    raise UnsafeMathExpressionError(f"Disallowed AST construct: {type(node).__name__}")


def _to_json_safe(value: Any) -> Any:
    if isinstance(value, (int, float, bool)):
        return value
    if isinstance(value, tuple):
        return [_to_json_safe(v) for v in value]
    if isinstance(value, list):
        return [_to_json_safe(v) for v in value]
    return float(value)


def evaluate_math(expression_or_script: str) -> dict[str, Any]:
    """Safely evaluate arithmetic or multi-step variable assignments via AST walking.

    Example:
        evaluate_math("price = 40 + 2.1 * 70 - 1.5 * 5\\ndollars = price * 1000")
    """
    if not isinstance(expression_or_script, str) or not expression_or_script.strip():
        raise MathEvaluationError("Math expression must be a non-empty string.")
    if len(expression_or_script) > 2000:
        raise UnsafeMathExpressionError("Math script exceeds maximum length (2000 chars).")

    cleaned = (
        expression_or_script.replace("−", "-")
        .replace("×", "*")
        .replace("÷", "/")
        .strip()
    )
    try:
        tree = ast.parse(cleaned, mode="exec")
    except SyntaxError as exc:
        raise MathEvaluationError(f"Invalid syntax in math expression: {exc}") from exc

    if len(tree.body) > 30:
        raise UnsafeMathExpressionError("Too many statements in math script (max 30).")

    env: dict[str, Any] = {}
    steps: list[str] = []
    last_value: Any = None

    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                raise UnsafeMathExpressionError("Only single variable assignments are allowed.")
            var_name = stmt.targets[0].id
            if var_name in SAFE_FUNCTIONS or var_name in SAFE_CONSTANTS or var_name.startswith("__"):
                raise UnsafeMathExpressionError(f"Reserved or unsafe variable name: {var_name}")
            val = _eval_node(stmt.value, env)
            env[var_name] = val
            last_value = val
            steps.append(f"{var_name} = {_to_json_safe(val)}")
        elif isinstance(stmt, ast.Expr):
            val = _eval_node(stmt.value, env)
            last_value = val
            steps.append(f"= {_to_json_safe(val)}")
        else:
            raise UnsafeMathExpressionError(
                f"Disallowed statement type: {type(stmt).__name__}"
            )

    return {
        "result": _to_json_safe(last_value),
        "variables": {k: _to_json_safe(v) for k, v in env.items()},
        "steps": steps,
    }
