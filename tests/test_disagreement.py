import polars as pl
import pytest

from hm4.disagreement import apply_disagreement_vote, join_vote_candidates


def _predictions(rows: list[tuple[str, str | None, bool]]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={"id": pl.String, "prediction": pl.String, "is_truncated": pl.Boolean},
        orient="row",
    )


def test_vote_uses_only_exactly_confirmed_valid_alternatives() -> None:
    primary = _predictions(
        [("c", "5", True), ("b", "6", False), ("a", "2", False), ("d", None, True)]
    )
    direct = _predictions(
        [("d", None, False), ("a", "4", False), ("b", "6", False), ("c", "1/2", True)]
    )
    check = _predictions([("a", "4", False), ("c", "0.5", False)])

    candidates = join_vote_candidates(primary, direct)
    assert candidates.filter(pl.col("needs_check"))["id"].to_list() == ["c", "a"]
    vote = apply_disagreement_vote(candidates, check)

    assert vote.select("id", "prediction", "is_truncated", "is_switched").rows() == [
        ("c", "5", True, False),
        ("b", "6", False, False),
        ("a", "4", False, True),
        ("d", None, True, False),
    ]


def test_vote_can_recover_a_missing_primary_but_cannot_choose_a_missing_direct() -> None:
    primary = _predictions([("a", None, True), ("b", "5", False)])
    direct = _predictions([("a", "0", False), ("b", None, True)])
    check = _predictions([("a", "0", True), ("b", None, False)])

    vote = apply_disagreement_vote(join_vote_candidates(primary, direct), check)

    assert vote.select("prediction", "is_truncated", "is_switched").rows() == [
        ("0", False, True),
        ("5", False, False),
    ]


def test_vote_requires_a_check_for_each_disagreement_and_no_other_rows() -> None:
    primary = _predictions([("a", "3", False), ("b", "4", False)])
    direct = _predictions([("a", "5", False), ("b", "4", False)])
    candidates = join_vote_candidates(primary, direct)

    for invalid_check in (_predictions([]), _predictions([("b", "4", False)])):
        with pytest.raises(ValueError, match="disagreement ID"):
            apply_disagreement_vote(candidates, invalid_check)


def test_vote_allows_an_empty_check_when_first_passes_agree() -> None:
    primary = _predictions([("a", "3", False)])

    vote = apply_disagreement_vote(join_vote_candidates(primary, primary), _predictions([]))

    assert vote.select("prediction", "is_switched").rows() == [("3", False)]


def test_vote_rejects_missing_or_duplicate_candidate_ids() -> None:
    primary = _predictions([("a", "3", False), ("b", "5", False)])
    for invalid_direct in (
        _predictions([("a", "3", False)]),
        _predictions([("a", "3", False), ("a", "3", False), ("b", "5", False)]),
    ):
        with pytest.raises(ValueError, match="candidate IDs"):
            join_vote_candidates(primary, invalid_direct)
