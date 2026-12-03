import polars as pl
import pytest

from hm4.data import TYPICAL_ERROR_DTYPE
from hm4.metrics import (
    attribute_errors,
    compare_paired,
    has_all_step_values,
    score_predictions,
    summarize_accuracy,
)


@pytest.fixture
def scored() -> pl.DataFrame:
    """Return one correct, one format-only, one wrong and one failed prediction."""
    references = pl.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "skill": ["N-ROUND", "D-ADD", "F-REDUCE", "AVG"],
            "answer": ["120", "3.5", "1/2", "7"],
        }
    )
    predictions = pl.DataFrame(
        {
            "id": ["d", "c", "b", "a"],
            "prediction": [None, "0.5", "3.5", "121"],
            "is_truncated": [True, False, False, False],
        },
        schema_overrides={"prediction": pl.String},
    )
    return score_predictions(predictions, references)


def test_score_predictions_separates_failure_types(scored: pl.DataFrame) -> None:
    """Count exact, numeric-only, extraction and truncation outcomes separately."""
    summary = summarize_accuracy(scored).row(0, named=True)
    assert (summary["support"], summary["correct"], summary["accuracy"]) == (4, 1, 0.25)
    assert summary["numeric_accuracy"] == 0.5
    assert summary["format_only_rate"] == 0.25
    assert summary["extraction_failure_rate"] == 0.25
    assert summary["truncation_rate"] == 0.25
    assert summary["accuracy_low"] < 0.25 < summary["accuracy_high"]
    by_category = summarize_accuracy(scored, ["category"])
    assert by_category.height == 4
    assert by_category["support"].sum() == 4


def test_score_predictions_requires_identical_ids() -> None:
    """Refuse to score predictions that do not cover the reference IDs."""
    references = pl.DataFrame({"id": ["a", "b"], "skill": ["AVG", "AVG"], "answer": ["1", "2"]})
    predictions = pl.DataFrame({"id": ["a"], "prediction": ["1"], "is_truncated": [False]})
    with pytest.raises(ValueError, match="different IDs"):
        score_predictions(predictions, references)


def test_compare_paired_uses_discordant_rows() -> None:
    """Compute the exact McNemar test from rows where only one run is correct."""
    ids = [str(index) for index in range(10)]
    baseline = pl.DataFrame({"id": ids, "is_correct": [True] * 4 + [False] * 6})
    candidate = pl.DataFrame({"id": ids[::-1], "is_correct": [True] * 10})
    comparison = compare_paired(baseline, candidate)
    assert comparison["baseline_only_correct"] == 0
    assert comparison["candidate_only_correct"] == 6
    assert comparison["difference"] == pytest.approx(0.6)
    assert comparison["mcnemar_p_value"] == pytest.approx(2 * 0.5**6)
    assert 0 < comparison["difference_low"] <= 0.6 <= comparison["difference_high"]


def test_attribute_errors_matches_annotated_misconceptions(scored: pl.DataFrame) -> None:
    """Label a wrong prediction that equals an annotated typical wrong value."""
    annotations = pl.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "typical_error_records": [
                [{"id": "round_down", "value": "121", "explanation": None}],
                [],
                [],
                [],
            ],
        },
        schema_overrides={"typical_error_records": TYPICAL_ERROR_DTYPE},
    )
    labeled = attribute_errors(scored, annotations).sort("id")
    assert labeled["error_category"].to_list() == [
        "misconception_match",
        "correct",
        "format_only",
        "extraction_failure",
    ]
    assert labeled["misconception_code"].to_list() == ["round_down", None, None, None]


def test_has_all_step_values_canonicalizes_numbers() -> None:
    """Find intermediate values written with spaces, decimal commas or unreduced fractions."""
    generation = "Маємо 1 220 грн, потім 3,50 кг і 6/8 частини."
    assert has_all_step_values(generation, ["1220", "3.5", "3/4"])
    assert not has_all_step_values(generation, ["7"])
    assert has_all_step_values(generation, [])
