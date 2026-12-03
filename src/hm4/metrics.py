import numpy as np
import polars as pl
from scipy.stats import binomtest, norm

from hm4.answers import NUMBER_TOKEN_PATTERN, canonicalize_answer, parse_canonical_value
from hm4.data import SKILL_TO_CATEGORY

WILSON_Z = float(norm.ppf(0.975))


def score_predictions(predictions: pl.DataFrame, references: pl.DataFrame) -> pl.DataFrame:
    """Score one canonical prediction per problem by exact string match with the reference.

    A `ValueError` is raised unless both tables contain the same unique IDs.

    Args:
        predictions: Columns `id`, `prediction` with `None` after a failed extraction, and
            `is_truncated`.
        references: Columns `id`, `skill` and `answer`.

    Returns:
        One row per problem with `id`, `skill`, `category`, `answer`, `prediction`,
        `is_truncated`, `is_correct`, `is_numeric_match`, `is_extraction_failure` and
        `is_format_only`.
    """
    for name, frame in (("predictions", predictions), ("references", references)):
        if frame["id"].n_unique() != frame.height:
            raise ValueError(f"{name} contain duplicate IDs")
    if set(predictions["id"]) != set(references["id"]):
        raise ValueError("predictions and references cover different IDs")
    scored = references.select("id", "skill", "answer").join(
        predictions.select("id", "prediction", "is_truncated"), on="id", how="left"
    )
    is_numeric_match = [
        prediction is not None
        and parse_canonical_value(prediction) == parse_canonical_value(answer)
        for prediction, answer in zip(scored["prediction"], scored["answer"])
    ]
    return scored.with_columns(
        category=pl.col("skill").replace_strict(SKILL_TO_CATEGORY),
        is_correct=(pl.col("prediction") == pl.col("answer")).fill_null(False),
        is_numeric_match=pl.Series(is_numeric_match, dtype=pl.Boolean),
        is_extraction_failure=pl.col("prediction").is_null(),
    ).with_columns(is_format_only=pl.col("is_numeric_match") & ~pl.col("is_correct"))


def summarize_accuracy(scored: pl.DataFrame, group_by: list[str] | None = None) -> pl.DataFrame:
    """Aggregate exact accuracy with a Wilson 95% interval and failure rates.

    Args:
        scored: Output of `score_predictions`.
        group_by: Grouping columns such as `["skill"]` or `["category"]`, or `None` for the
            overall summary.

    Returns:
        One row per group with `support`, `correct`, `accuracy`, `accuracy_low`,
        `accuracy_high`, `numeric_accuracy`, `format_only_rate`, `extraction_failure_rate` and
        `truncation_rate`.
    """
    aggregations = [
        pl.len().alias("support"),
        pl.col("is_correct").sum().alias("correct"),
        pl.col("is_correct").mean().alias("accuracy"),
        pl.col("is_numeric_match").mean().alias("numeric_accuracy"),
        pl.col("is_format_only").mean().alias("format_only_rate"),
        pl.col("is_extraction_failure").mean().alias("extraction_failure_rate"),
        pl.col("is_truncated").mean().alias("truncation_rate"),
    ]
    summary = (
        scored.group_by(group_by).agg(aggregations).sort(group_by)
        if group_by
        else scored.select(aggregations)
    )
    support, accuracy = pl.col("support"), pl.col("accuracy")
    denominator = 1 + WILSON_Z**2 / support
    center = (accuracy + WILSON_Z**2 / (2 * support)) / denominator
    half_width = (
        WILSON_Z
        * (accuracy * (1 - accuracy) / support + WILSON_Z**2 / (4 * support**2)).sqrt()
        / denominator
    )
    return summary.with_columns(
        accuracy_low=center - half_width, accuracy_high=center + half_width
    ).select(
        *(group_by or []),
        "support",
        "correct",
        "accuracy",
        "accuracy_low",
        "accuracy_high",
        "numeric_accuracy",
        "format_only_rate",
        "extraction_failure_rate",
        "truncation_rate",
    )


def compare_paired(
    baseline: pl.DataFrame, candidate: pl.DataFrame, resamples: int = 10_000, seed: int = 2026
) -> dict[str, float | int]:
    """Compare two scored runs on identical IDs with an exact McNemar test and a bootstrap.

    The McNemar test is the two-sided exact binomial test on discordant rows. The interval is
    the percentile interval of the accuracy difference over paired bootstrap resamples. A
    `ValueError` is raised unless both runs cover the same IDs.

    Args:
        baseline: Scored control run from `score_predictions`.
        candidate: Scored candidate run from `score_predictions`.
        resamples: Number of bootstrap resamples.
        seed: Seed of the bootstrap generator.

    Returns:
        Mapping with `rows`, `baseline_accuracy`, `candidate_accuracy`, `difference`,
        `baseline_only_correct`, `candidate_only_correct`, `mcnemar_p_value`,
        `difference_low` and `difference_high`.
    """
    if baseline.height != candidate.height or set(baseline["id"]) != set(candidate["id"]):
        raise ValueError("baseline and candidate cover different IDs")
    paired = baseline.select("id", baseline_correct="is_correct").join(
        candidate.select("id", candidate_correct="is_correct"), on="id"
    )
    baseline_correct = paired["baseline_correct"].to_numpy().astype(np.int8)
    candidate_correct = paired["candidate_correct"].to_numpy().astype(np.int8)
    difference = candidate_correct - baseline_correct
    baseline_only = int((difference == -1).sum())
    candidate_only = int((difference == 1).sum())
    discordant = baseline_only + candidate_only
    p_value = binomtest(candidate_only, discordant, 0.5).pvalue if discordant else 1.0
    generator = np.random.default_rng(seed)
    resampled = difference[generator.integers(0, len(difference), (resamples, len(difference)))]
    difference_low, difference_high = np.quantile(resampled.mean(axis=1), [0.025, 0.975])
    return {
        "rows": len(difference),
        "baseline_accuracy": float(baseline_correct.mean()),
        "candidate_accuracy": float(candidate_correct.mean()),
        "difference": float(difference.mean()),
        "baseline_only_correct": baseline_only,
        "candidate_only_correct": candidate_only,
        "mcnemar_p_value": float(p_value),
        "difference_low": float(difference_low),
        "difference_high": float(difference_high),
    }


def attribute_errors(scored: pl.DataFrame, annotations: pl.DataFrame) -> pl.DataFrame:
    """Label every scored row with an error category after prediction.

    Categories are `correct`, `extraction_failure`, `format_only`, `misconception_match` when
    the prediction equals an annotated typical wrong value, and `other_value`. Annotations are
    read only here, after prediction, and never reach the solver.

    Args:
        scored: Output of `score_predictions` for training-file rows.
        annotations: Decoded training rows with `id` and `typical_error_records`.

    Returns:
        The scored rows with `error_category` and `misconception_code`.
    """
    typical_errors = (
        annotations.select("id", "typical_error_records")
        .explode("typical_error_records")
        .select(
            "id",
            prediction=pl.col("typical_error_records").struct.field("value"),
            misconception_code=pl.col("typical_error_records").struct.field("id"),
        )
        .unique(["id", "prediction"], keep="first")
    )
    labeled = scored.join(typical_errors, on=["id", "prediction"], how="left")
    error_category = (
        pl.when(pl.col("is_correct"))
        .then(pl.lit("correct"))
        .when(pl.col("is_extraction_failure"))
        .then(pl.lit("extraction_failure"))
        .when(pl.col("is_format_only"))
        .then(pl.lit("format_only"))
        .when(pl.col("misconception_code").is_not_null())
        .then(pl.lit("misconception_match"))
        .otherwise(pl.lit("other_value"))
    )
    return labeled.with_columns(error_category=error_category).with_columns(
        misconception_code=pl.when(pl.col("error_category") == "misconception_match").then(
            pl.col("misconception_code")
        )
    )


def has_all_step_values(generation: str, step_values: list[str]) -> bool:
    """Check whether every annotated intermediate value appears as a number in a text.

    Numbers in the text are canonicalized and their signs ignored, so `1 220`, `3,50` and
    `6/8` match the step values `1220`, `3.5` and `3/4`.

    Args:
        generation: Model or teacher output.
        step_values: Canonical intermediate values of the problem.

    Returns:
        Whether all step values occur, which is `True` for an empty list.
    """
    numbers = {
        canonicalize_answer(match.group().lstrip("-−–"))
        for match in NUMBER_TOKEN_PATTERN.finditer(generation)
    }
    return all(value in numbers for value in step_values)


def score_step_hits(generations: pl.DataFrame, annotations: pl.DataFrame) -> pl.DataFrame:
    """Check annotated intermediate values in the reasoning of every completion that has them.

    Args:
        generations: Columns `id` and `generation`, one or more rows per problem.
        annotations: Decoded training rows with `id` and `step_values`.

    Returns:
        Rows of problems with steps, with `id`, `skill`, `generation` and `has_step_values`.
    """
    with_steps = annotations.filter(pl.col("step_values").list.len() > 0).select(
        "id", "skill", "step_values"
    )
    joined = generations.select("id", "generation").join(with_steps, on="id", how="inner")
    return joined.with_columns(
        has_step_values=pl.Series(
            [
                has_all_step_values(generation, step_values)
                for generation, step_values in zip(joined["generation"], joined["step_values"])
            ],
            dtype=pl.Boolean,
        )
    ).drop("step_values")
