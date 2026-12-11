"""Unit tests for the AST-sandboxed Python math evaluator and security boundaries."""

import pytest

from app.qa.python_math import (
    MathEvaluationError,
    UnsafeMathExpressionError,
    evaluate_math,
)


def test_textbook_calculations_match_ground_truth() -> None:
    # 1. House price worked example (PDF p. 16): 70 m^2, 5 years old -> $179,500
    house = evaluate_math("price_k = 40 + 2.1 * 70 - 1.5 * 5\nprice_usd = price_k * 1000")
    assert house["variables"]["price_k"] == pytest.approx(179.5)
    assert house["result"] == pytest.approx(179500.0)

    # 2. Bayes medical test Exercise 2.1 (10% prevalence, 95% sensitivity, 5% false positive)
    bayes = evaluate_math(
        "p_ill = 0.10\n"
        "tp = 0.95 * p_ill\n"
        "fp = 0.05 * (1 - p_ill)\n"
        "posterior = tp / (tp + fp)"
    )
    assert bayes["result"] == pytest.approx(0.095 / (0.095 + 0.045), rel=1e-6)

    # 3. Exercise 5.1 Fraud detection (100 frauds total, 300 flagged, 95 true frauds)
    fraud = evaluate_math(
        "precision = 95 / 300\n"
        "recall = 95 / 100\n"
        "f1 = 2 * precision * recall / (precision + recall)"
    )
    assert fraud["variables"]["precision"] == pytest.approx(95 / 300)
    assert fraud["variables"]["recall"] == pytest.approx(0.95)
    assert fraud["result"] == pytest.approx(0.475)

    # 4. Sigmoid & Softmax (PDF pp. 20, 22)
    sig = evaluate_math("sigmoid(0)")
    assert sig["result"] == pytest.approx(0.5)

    smax = evaluate_math("probs = softmax([2.0, 1.0, 0.1])")
    assert sum(smax["result"]) == pytest.approx(1.0)
    assert smax["result"][0] == pytest.approx(0.659, abs=0.01)

    # 5. Figure 8.1.1 MLP parameter count (3-4-4-2)
    mlp = evaluate_math("params = (3 * 4 + 4) + (4 * 4 + 4) + (4 * 2 + 2)")
    assert mlp["result"] == 46


@pytest.mark.parametrize(
    "malicious_expr",
    [
        "__import__('os').system('echo pwned')",
        "open('secret.txt', 'r').read()",
        "(1).__class__.__bases__",
        "x = [i for i in range(10)]",
        "import math\nmath.sqrt(4)",
        "__dunder = 1",
    ],
)
def test_unsafe_expressions_are_blocked(malicious_expr: str) -> None:
    with pytest.raises((UnsafeMathExpressionError, MathEvaluationError)):
        evaluate_math(malicious_expr)


def test_math_edge_cases_raise_clean_errors() -> None:
    with pytest.raises(MathEvaluationError, match="Division by zero"):
        evaluate_math("1 / 0")
    with pytest.raises(MathEvaluationError, match="Exponent magnitude"):
        evaluate_math("2 ** 10000")
    with pytest.raises(MathEvaluationError, match="non-empty"):
        evaluate_math("   ")
