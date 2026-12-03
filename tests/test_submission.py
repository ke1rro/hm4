from pathlib import Path

import polars as pl
import pytest

from hm4.data import SUBMISSION_COLUMNS, compute_file_sha256, read_competition_csv
from hm4.submission import build_submission, validate_submission, write_submission


@pytest.fixture
def sample_submission() -> pl.DataFrame:
    """Return a sample submission whose ID order differs from sorted order."""
    return pl.DataFrame({"id": ["c", "a", "b", "d"], "answer": ["0", "0", "0", "0"]})


def test_build_submission_aligns_to_sample_and_applies_fallback(
    sample_submission: pl.DataFrame,
) -> None:
    """Fill missing, failed and non-canonical predictions with the fallback in sample order."""
    predictions = pl.DataFrame(
        {"id": ["a", "b", "c"], "prediction": ["3.5", None, "3.50"]},
        schema_overrides={"prediction": pl.String},
    )
    submission = build_submission(predictions, sample_submission)
    assert submission.columns == SUBMISSION_COLUMNS
    assert submission.rows() == [("c", "0"), ("a", "3.5"), ("b", "0"), ("d", "0")]


def test_build_submission_rejects_unknown_ids(sample_submission: pl.DataFrame) -> None:
    """Refuse predictions for IDs outside the competition test set."""
    predictions = pl.DataFrame({"id": ["z"], "prediction": ["1"]})
    with pytest.raises(ValueError, match="not in the sample submission"):
        build_submission(predictions, sample_submission)


def test_validate_submission_lists_every_violation(sample_submission: pl.DataFrame) -> None:
    """Report wrong order and non-canonical answers together."""
    submission = pl.DataFrame({"id": ["a", "c", "b", "d"], "answer": ["1", "2/4", "3", "1,5"]})
    with pytest.raises(ValueError, match="another order.*2 answers are not canonical"):
        validate_submission(submission, sample_submission)


def test_write_submission_round_trips_exact_strings(
    sample_submission: pl.DataFrame, tmp_path: Path
) -> None:
    """Write a validated CSV atomically and return the hash of the written file."""
    submission = pl.DataFrame(
        {"id": ["c", "a", "b", "d"], "answer": ["1220", "17.7", "9/10", "-3"]}
    )
    path = tmp_path / "submissions" / "candidate.csv"
    file_hash = write_submission(submission, sample_submission, path)
    assert file_hash == compute_file_sha256(path)
    assert read_competition_csv(path, SUBMISSION_COLUMNS).equals(submission)
    assert [entry.name for entry in path.parent.iterdir()] == ["candidate.csv"]
