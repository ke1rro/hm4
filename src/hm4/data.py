import hashlib
import json
from pathlib import Path

import polars as pl

COMPETITION_SLUG = "ukrainian-school-math-slm-hw4-ucu-ai-2026"
RAW_DATA_DIR = Path("data/raw")
METADATA_DIR = Path("data/metadata")
SPLIT_MANIFEST_PATH = METADATA_DIR / "validation_split.json"
TRAIN_COLUMNS = [
    "id",
    "skill",
    "skill_title",
    "statement",
    "answer",
    "steps",
    "hints",
    "typical_errors",
]
TEST_COLUMNS = ["id", "skill", "skill_title", "statement"]
SUBMISSION_COLUMNS = ["id", "answer"]
TYPICAL_ERROR_DTYPE = pl.List(
    pl.Struct({"id": pl.String, "value": pl.String, "explanation": pl.String})
)
SKILL_CATEGORIES = {
    "Natural number arithmetic": [
        "N-ADD-MULTI",
        "N-SUB-MULTI",
        "N-MUL-MULTI",
        "N-DIV-MULTI",
        "N-DIVREM",
        "N-ORDER",
        "N-POWER",
    ],
    "Divisibility, GCD and LCM": ["N-DIVTEST", "N-GCD", "N-LCM"],
    "Rounding": ["N-ROUND"],
    "Decimals": ["D-ADD", "D-SUB", "D-MUL10"],
    "Fractions": ["F-MIXED", "F-REDUCE"],
    "Equations": ["EQ-ADD-SUB", "EQ-MUL"],
    "Units of measurement": ["U-LEN", "U-MASS", "U-TIME"],
    "Geometry": ["G-AREA", "G-PERIM", "G-VOL"],
    "Percentages and averages": ["P-PCT", "AVG"],
    "Word problems": ["WORD-1", "WORD-2", "MOTION"],
}
SKILL_TO_CATEGORY = {
    skill: category for category, skills in SKILL_CATEGORIES.items() for skill in skills
}


def read_competition_csv(path: Path, expected_columns: list[str]) -> pl.DataFrame:
    """Read an official competition CSV with every column kept as an exact string.

    A `ValueError` is raised when the header differs from the expected columns.

    Args:
        path: Path to the CSV file.
        expected_columns: Exact column names in their expected order.

    Returns:
        The table with all values as strings.
    """
    frame = pl.read_csv(path, infer_schema=False)
    if frame.columns != expected_columns:
        raise ValueError(f"{path} has columns {frame.columns}, expected {expected_columns}")
    return frame


def decode_training_annotations(train: pl.DataFrame) -> pl.DataFrame:
    """Decode the JSON-serialized training annotations into typed list columns.

    The raw columns are kept. Values inside the annotations stay exact strings.

    Args:
        train: Training table with raw `steps`, `hints` and `typical_errors` columns.

    Returns:
        The table with added `step_values` and `hint_texts` string lists and a
        `typical_error_records` list of structs with `id`, `value` and `explanation`.
    """
    return train.with_columns(
        step_values=pl.col("steps").str.json_decode(pl.List(pl.String)),
        hint_texts=pl.col("hints").str.json_decode(pl.List(pl.String)),
        typical_error_records=pl.col("typical_errors").str.json_decode(TYPICAL_ERROR_DTYPE),
    )


def compute_file_sha256(path: Path) -> str:
    """Compute the SHA256 hex digest of a file.

    Args:
        path: File to hash.

    Returns:
        The hexadecimal digest.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_ids_sha256(ids: list[str]) -> str:
    """Compute an order-independent SHA256 fingerprint of a set of row IDs.

    Args:
        ids: Row identifiers.

    Returns:
        The hexadecimal digest of the sorted, newline-joined IDs.
    """
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def load_partition(
    partition: str,
    data_dir: Path = RAW_DATA_DIR,
    split_path: Path = SPLIT_MANIFEST_PATH,
) -> pl.DataFrame:
    """Load the rows of one partition: `train` or `validation` of the frozen split, or `test`.

    Rows keep the file order. Train and validation rows include answers and raw annotations,
    test rows contain only the four public columns.

    Args:
        partition: Partition name, one of `train`, `validation` or `test`.
        data_dir: Directory with the official CSV files.
        split_path: JSON split manifest used for the `train` and `validation` partitions.

    Returns:
        The partition rows with all values as strings.
    """
    if partition == "test":
        return read_competition_csv(data_dir / "test.csv", TEST_COLUMNS)
    if partition not in ("train", "validation"):
        raise ValueError(f"Unknown partition {partition!r}")
    partition_ids = load_split_ids(split_path)[partition]
    train = read_competition_csv(data_dir / "train.csv", TRAIN_COLUMNS)
    return train.filter(pl.col("id").is_in(partition_ids))


def load_split_ids(manifest_path: Path = SPLIT_MANIFEST_PATH) -> dict[str, list[str]]:
    """Load the frozen train and validation IDs and verify their recorded fingerprints.

    A `ValueError` is raised when a partition does not match its recorded hash or
    when the partitions overlap.

    Args:
        manifest_path: JSON split manifest written by the EDA notebook.

    Returns:
        A mapping from `train` and `validation` to their sorted row IDs.
    """
    manifest = json.loads(manifest_path.read_text())
    partitions = {name: sorted(manifest[f"{name}_ids"]) for name in ("train", "validation")}
    for name, ids in partitions.items():
        if compute_ids_sha256(ids) != manifest[f"{name}_ids_sha256"]:
            raise ValueError(f"{name} IDs in {manifest_path} do not match the recorded hash")
    if set(partitions["train"]) & set(partitions["validation"]):
        raise ValueError(f"Train and validation IDs overlap in {manifest_path}")
    return partitions
