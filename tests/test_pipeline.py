from pathlib import Path

import polars as pl
import pytest

from hm4.pipeline import aggregate_samples, load_run, write_run


def test_aggregate_samples_votes_and_breaks_ties() -> None:
    """Ignore failed samples, take the majority and resolve ties with the preferred run."""
    predictions = pl.DataFrame(
        {
            "id": ["a", "a", "a", "b", "b", "b", "b", "c"],
            "sample_index": [2, 0, 1, 0, 1, 2, 3, 0],
            "prediction": ["5", "4", "5", "7", "8", "8", "7", None],
            "is_truncated": [False, False, False, False, False, False, True, True],
        },
        schema_overrides={"prediction": pl.String},
    )
    first_seen = aggregate_samples(predictions).sort("id")
    assert first_seen.rows() == [
        ("a", "5", 2, 3, 3, False),
        ("b", "7", 2, 4, 4, False),
        ("c", None, 0, 0, 1, True),
    ]
    tie_break = pl.DataFrame({"id": ["a", "b"], "prediction": ["4", "8"]})
    preferred = aggregate_samples(predictions, tie_break).sort("id")
    assert preferred["prediction"].to_list() == ["5", "8", None]


def test_run_round_trip_refuses_overwrite(tmp_path: Path) -> None:
    """Persist a run with a verified hash and never overwrite a completed run."""
    predictions = pl.DataFrame({"id": ["a"], "prediction": ["1"], "is_truncated": [False]})
    run_dir = tmp_path / "validation" / "gemma_cot_greedy"
    write_run(run_dir, predictions, {"run_id": "gemma_cot_greedy"})
    loaded, manifest = load_run(run_dir)
    assert loaded.equals(predictions)
    assert manifest["run_id"] == "gemma_cot_greedy"
    with pytest.raises(FileExistsError):
        write_run(run_dir, predictions, {"run_id": "gemma_cot_greedy"})
    (run_dir / "predictions.parquet").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="does not match"):
        load_run(run_dir)
