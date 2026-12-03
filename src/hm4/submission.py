import logging
from pathlib import Path

import polars as pl

from hm4.answers import classify_answer_format
from hm4.data import SUBMISSION_COLUMNS, compute_file_sha256, read_competition_csv

FALLBACK_ANSWER = "0"

logger = logging.getLogger(__name__)


def build_submission(predictions: pl.DataFrame, sample_submission: pl.DataFrame) -> pl.DataFrame:
    """Align one prediction per test problem to the sample order and apply the fallback.

    Missing, null and non-canonical predictions become `0` and are counted in the log. A
    `ValueError` is raised for duplicate or unknown IDs.

    Args:
        predictions: Columns `id` and `prediction`.
        sample_submission: Official sample submission defining IDs and order.

    Returns:
        The submission with columns `id` and `answer`.
    """
    if predictions["id"].n_unique() != predictions.height:
        raise ValueError("predictions contain duplicate IDs")
    unknown_ids = set(predictions["id"]) - set(sample_submission["id"])
    if unknown_ids:
        raise ValueError(f"{len(unknown_ids)} prediction IDs are not in the sample submission")
    is_canonical = (
        pl.col("prediction").map_elements(classify_answer_format, return_dtype=pl.String)
        != "invalid"
    )
    submission = (
        sample_submission.select("id")
        .with_row_index("position")
        .join(predictions.select("id", "prediction"), on="id", how="left")
        .sort("position")
        .with_columns(
            answer=pl.when(is_canonical)
            .then(pl.col("prediction"))
            .otherwise(pl.lit(FALLBACK_ANSWER))
        )
    )
    fallback_count = submission.filter(~is_canonical.fill_null(False)).height
    logger.info("Applied the fallback answer to %d of %d rows", fallback_count, submission.height)
    return submission.select("id", "answer")


def validate_submission(submission: pl.DataFrame, sample_submission: pl.DataFrame) -> None:
    """Check every competition requirement and raise a `ValueError` listing all violations.

    Args:
        submission: Candidate submission table.
        sample_submission: Official sample submission defining IDs and order.
    """
    if submission.columns != SUBMISSION_COLUMNS:
        raise ValueError(f"Submission columns {submission.columns} != {SUBMISSION_COLUMNS}")
    violations = []
    if submission.height != sample_submission.height:
        violations.append(f"{submission.height} rows instead of {sample_submission.height}")
    elif submission["id"].to_list() != sample_submission["id"].to_list():
        violations.append("IDs differ from the sample submission or are in another order")
    if submission.null_count().sum_horizontal().item():
        violations.append("missing values")
    non_canonical = submission.filter(
        pl.col("answer").map_elements(classify_answer_format, return_dtype=pl.String) == "invalid"
    ).height
    if non_canonical:
        violations.append(f"{non_canonical} answers are not canonical")
    if violations:
        raise ValueError("Invalid submission: " + "; ".join(violations))


def write_submission(submission: pl.DataFrame, sample_submission: pl.DataFrame, path: Path) -> str:
    """Validate and atomically write a submission CSV, then verify the written file.

    The file is written next to the target, read back as strings, validated again and only
    then moved into place.

    Args:
        submission: Submission with `id` and `answer`.
        sample_submission: Official sample submission defining IDs and order.
        path: Target CSV path.

    Returns:
        The SHA256 of the written file.
    """
    validate_submission(submission, sample_submission)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    submission.write_csv(temporary_path)
    validate_submission(read_competition_csv(temporary_path, SUBMISSION_COLUMNS), sample_submission)
    temporary_path.replace(path)
    return compute_file_sha256(path)
