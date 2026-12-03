import pytest

from hm4.answers import (
    canonicalize_answer,
    classify_answer_format,
    extract_marked_answer,
    parse_canonical_value,
)


@pytest.mark.parametrize(
    ("answer", "expected_format"),
    [
        ("1220", "integer"),
        ("17.7", "decimal"),
        ("9/10", "fraction"),
        ("0.50", "invalid"),
        ("2/4", "invalid"),
        ("4/1", "invalid"),
        ("007", "invalid"),
        ("1 220", "invalid"),
        ("3,5", "invalid"),
    ],
)
def test_classify_answer_format_is_exact(answer: str, expected_format: str) -> None:
    """Accept only canonical strings without normalizing them first."""
    assert classify_answer_format(answer) == expected_format


@pytest.mark.parametrize(
    ("raw_answer", "expected"),
    [
        ("1 220", "1220"),
        ("12 500", "12500"),
        ("3,50", "3.5"),
        ("6.0", "6"),
        ("0.500", "0.5"),
        ("6/8", "3/4"),
        ("8/4", "2"),
        ("−4", "-4"),
        ("1/2", "1/2"),
        ("0.5", "0.5"),
        ("5/0", None),
        ("п'ять", None),
    ],
)
def test_canonicalize_answer_preserves_representation(
    raw_answer: str, expected: str | None
) -> None:
    """Normalize notation without converting decimals into fractions or back."""
    assert canonicalize_answer(raw_answer) == expected


@pytest.mark.parametrize(
    ("generation", "expected"),
    [
        ("Спочатку 2 + 3 = 5.\nВідповідь: 5", "5"),
        ("Відповідь: 7. Перевірка: 7 + 1 = 8.\n**Відповідь:** 12 500 грн", "12 500"),
        ("Відповідь: $\\frac{3}{4}$", "3/4"),
        ("ВІДПОВІДЬ: \\boxed{2,25} кг", "2,25"),
        ("Відповідь:\n- 25 яблук", "25"),
        ("Отже, маємо 42.", None),
        ("Відповідь: невідомо", None),
    ],
)
def test_extract_marked_answer_uses_last_marker(generation: str, expected: str | None) -> None:
    """Take the first number after the last marker and never guess without it."""
    assert extract_marked_answer(generation) == expected


def test_numeric_equivalence_is_separate_from_exact_match() -> None:
    """Keep equal values with different representations distinct under exact match."""
    assert parse_canonical_value("0.5") == parse_canonical_value("1/2")
    assert canonicalize_answer("0.5") != "1/2"
    assert parse_canonical_value("0.50") is None
