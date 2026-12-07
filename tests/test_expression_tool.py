from fractions import Fraction

import pytest

from hm4.expression_tool import (
    ExpressionError,
    evaluate_expression,
    render_value,
    resolve_tool_answer,
)


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2,5 × 4", Fraction(10)),
        ("(1250 − 375) : 7", Fraction(125)),
        ("3/4 + 1/6", Fraction(11, 12)),
        ("0.1 + 0.2 = 0.30000000000000004", Fraction(3, 10)),
        ("2^10 - 24", Fraction(1000)),
        ("gcd(84, 126) + lcm(4, 6)", Fraction(54)),
        ("\\frac{3}{8} \\cdot 4", Fraction(3, 2)),
        ("17 // 5 + 17 % 5", Fraction(5)),
    ],
)
def test_evaluate_expression_is_exact(expression: str, expected: Fraction) -> None:
    """Evaluate school notation exactly, ignoring any value claimed after `=`."""
    assert evaluate_expression(expression) == expected


@pytest.mark.parametrize(
    ("expression", "reason"),
    [
        ("__import__('os')", "disallowed"),
        ("(1).real", "disallowed"),
        ("abs(-3)", "disallowed"),
        ("x + 1", "disallowed"),
        ("'a' * 3", "disallowed"),
        ("gcd(2.5, 5)", "disallowed"),
        ("2 ** 100", "disallowed"),
        ("99999 ** 60", "too_large"),
        ("0e-61", "too_large"),
        ("1+" * 200 + "1", "too_large"),
        ("1 / (2 - 2)", "division_by_zero"),
        ("1 +", "syntax"),
    ],
)
def test_evaluate_expression_rejects_unsafe_input(expression: str, reason: str) -> None:
    """Reject anything outside bounded rational arithmetic with a recorded reason."""
    with pytest.raises(ExpressionError) as error:
        evaluate_expression(expression)
    assert error.value.reason == reason


@pytest.mark.parametrize(
    ("value", "answer_format", "expected"),
    [
        (Fraction(7, 4), "decimal", "1.75"),
        (Fraction(-1, 20), "decimal", "-0.05"),
        (Fraction(7, 4), "fraction", "7/4"),
        (Fraction(8), "fraction", "8"),
        (Fraction(1, 3), "decimal", None),
        (Fraction(1, 2), "integer", None),
    ],
)
def test_render_value_keeps_requested_representation(
    value: Fraction, answer_format: str, expected: str | None
) -> None:
    """Write exact values only in a representation that can hold them."""
    assert render_value(value, answer_format) == expected


@pytest.mark.parametrize(
    ("generation", "answer", "status"),
    [
        ("1250 − 375 = 885\nВираз: 1250 - 375\nВідповідь: 885", "875", "overrides"),
        ("Вираз: 3 : 4\nВідповідь: 0,75", "0.75", "agrees"),
        ("Вираз: 6 : 8\nВідповідь: 3/4", "3/4", "agrees"),
        ("Вираз: 1 : 3\nВідповідь: 0.33", "0.33", "unrepresentable"),
        ("Вираз: x + 1\nВідповідь: 4", "4", "invalid_disallowed"),
        ("Відповідь: 12", "12", "no_expression"),
        ("Вираз: 6 × 7", "42", "overrides"),
    ],
)
def test_resolve_tool_answer_records_provenance(generation: str, answer: str, status: str) -> None:
    """Prefer the exact value of the model's expression and keep the model answer otherwise."""
    resolution = resolve_tool_answer(generation)
    assert (resolution.answer, resolution.status) == (answer, status)
