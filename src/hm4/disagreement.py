import polars as pl


def join_vote_candidates(primary: pl.DataFrame, direct: pl.DataFrame) -> pl.DataFrame:
    """Align two greedy passes and flag every disagreement in canonical answers.

    Args:
        primary: P04r completions with ID, canonical prediction and truncation flag.
        direct: P01 completions for the same IDs.

    Returns:
        Candidate answers and truncation flags in primary order, with `needs_check`.
    """
    primary_ids = set(primary["id"])
    direct_ids = set(direct["id"])
    if (
        primary_ids != direct_ids
        or len(primary_ids) != primary.height
        or len(direct_ids) != direct.height
    ):
        raise ValueError("Expected identical, unique candidate IDs in both passes")
    return (
        primary.select(
            "id",
            primary=pl.col("prediction"),
            is_primary_truncated=pl.col("is_truncated"),
        )
        .join(
            direct.select(
                "id",
                direct=pl.col("prediction"),
                is_direct_truncated=pl.col("is_truncated"),
            ),
            on="id",
            maintain_order="left",
        )
        .with_columns(needs_check=pl.col("primary").ne_missing(pl.col("direct")))
    )


def apply_disagreement_vote(candidates: pl.DataFrame, check: pl.DataFrame) -> pl.DataFrame:
    """Switch to the direct answer only when a valid check agrees exactly.

    Args:
        candidates: Joined P04r and P01 completions with disagreement flags.
        check: P02 completions for exactly the flagged IDs.

    Returns:
        The joined answers, chosen prediction and its truncation flag, and `is_switched`.
    """
    expected_ids = set(candidates.filter(pl.col("needs_check"))["id"])
    if set(check["id"]) != expected_ids or check.height != len(expected_ids):
        raise ValueError("Expected exactly one check completion for each disagreement ID")
    return (
        candidates.join(
            check.select("id", check=pl.col("prediction")),
            on="id",
            how="left",
            maintain_order="left",
        )
        .with_columns(is_switched=(pl.col("direct") == pl.col("check")).fill_null(False))
        .with_columns(
            prediction=pl.when("is_switched").then("direct").otherwise("primary"),
            is_truncated=pl.when("is_switched")
            .then("is_direct_truncated")
            .otherwise("is_primary_truncated"),
        )
    )
