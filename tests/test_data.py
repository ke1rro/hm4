import json
from pathlib import Path

import polars as pl
import pytest

from hm4.data import (
    compute_ids_sha256,
    decode_training_annotations,
    load_split_ids,
    read_competition_csv,
)


def test_read_competition_csv_keeps_exact_strings(tmp_path: Path) -> None:
    """Preserve answer representations that numeric inference would change."""
    path = tmp_path / "toy.csv"
    path.write_text("id,answer\n00a1,007\n00a2,3.50\n00a3,1/2\n", encoding="utf-8")
    frame = read_competition_csv(path, ["id", "answer"])
    assert frame["id"].to_list() == ["00a1", "00a2", "00a3"]
    assert frame["answer"].to_list() == ["007", "3.50", "1/2"]
    with pytest.raises(ValueError):
        read_competition_csv(path, ["id", "prediction"])


def test_decode_training_annotations_keeps_values_as_strings(tmp_path: Path) -> None:
    """Decode JSON annotations without converting their numeric strings."""
    path = tmp_path / "toy_train.csv"
    pl.DataFrame(
        {
            "steps": [json.dumps(["3/6"])],
            "hints": [json.dumps(["a", "b", "c"])],
            "typical_errors": [
                json.dumps([{"id": "toy_code", "value": "0.50", "explanation": "toy"}])
            ],
        }
    ).write_csv(path)
    frame = read_competition_csv(path, ["steps", "hints", "typical_errors"])
    decoded = decode_training_annotations(frame).row(0, named=True)
    assert decoded["step_values"] == ["3/6"]
    assert decoded["hint_texts"] == ["a", "b", "c"]
    assert decoded["typical_error_records"] == [
        {"id": "toy_code", "value": "0.50", "explanation": "toy"}
    ]


def test_load_split_ids_rejects_modified_manifest(tmp_path: Path) -> None:
    """Detect a split manifest whose IDs no longer match the recorded fingerprint."""
    path = tmp_path / "split.json"
    manifest = {
        "train_ids": ["b", "a"],
        "validation_ids": ["c"],
        "train_ids_sha256": compute_ids_sha256(["a", "b"]),
        "validation_ids_sha256": compute_ids_sha256(["c"]),
    }
    path.write_text(json.dumps(manifest))
    assert load_split_ids(path) == {"train": ["a", "b"], "validation": ["c"]}
    path.write_text(json.dumps(manifest | {"validation_ids": ["d"]}))
    with pytest.raises(ValueError):
        load_split_ids(path)
