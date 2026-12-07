import json
from pathlib import Path

import polars as pl
import pytest

from hm4 import teacher
from hm4.data import TRAIN_COLUMNS, compute_ids_sha256
from hm4.inference import Completion


def test_teacher_loads_only_frozen_train_and_pilot_covers_each_skill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train_ids = ["a", "b", "c"]
    validation_ids = ["holdout"]
    train_hash = compute_ids_sha256(train_ids)
    validation_hash = compute_ids_sha256(validation_ids)
    monkeypatch.setattr(teacher, "TRAIN_IDS_SHA256", train_hash)
    monkeypatch.setattr(teacher, "VALIDATION_IDS_SHA256", validation_hash)
    monkeypatch.setattr(teacher, "SKILL_TO_CATEGORY", {"A": "one", "B": "two"})
    manifest_path = tmp_path / "split.json"
    manifest_path.write_text(
        json.dumps(
            {
                "train_ids": train_ids,
                "train_ids_sha256": train_hash,
                "validation_ids": validation_ids,
                "validation_ids_sha256": validation_hash,
            }
        )
    )
    rows = [
        ("holdout", "A", "Skill A", "Held out", "0", "invalid", "invalid", "invalid"),
        ("c", "B", "Skill B", "Third", "1", "[]", '["Hint C"]', "[]"),
        ("b", "A", "Skill A", "Second", "1", "[]", '["Hint B"]', "[]"),
        ("a", "A", "Skill A", "First", "1", "[]", '["Hint A"]', "[]"),
    ]
    pl.DataFrame(rows, schema=TRAIN_COLUMNS, orient="row").write_csv(tmp_path / "train.csv")

    full = teacher.load_teacher_rows(tmp_path, manifest_path, None, 2026)
    pilot = teacher.load_teacher_rows(tmp_path, manifest_path, 2, 2026)

    assert full["id"].to_list() == train_ids
    assert full["hint_texts"][0].to_list() == ["Hint A"]
    assert pilot["skill"].to_list() == ["A", "B"]
    assert pilot.equals(teacher.load_teacher_rows(tmp_path, manifest_path, 2, 2026))

    monkeypatch.setattr(teacher, "TRAIN_IDS_SHA256", "unexpected")
    with pytest.raises(ValueError, match="frozen split"):
        teacher.load_teacher_rows(tmp_path, manifest_path, None, 2026)


def test_teacher_prompt_exposes_only_statement_and_requested_hints() -> None:
    statement_only = teacher.build_teacher_messages("Довільна умова")
    hint_conditioned = teacher.build_teacher_messages("Довільна умова", ["Довільна підказка"])

    assert [message["role"] for message in statement_only] == ["user"]
    assert "Довільна умова" in statement_only[0]["content"]
    assert "Довільна підказка" not in statement_only[0]["content"]
    assert "Довільна підказка" in hint_conditioned[0]["content"]


def test_teacher_keeps_canonical_targets_and_independently_verified_expression() -> None:
    rows = pl.DataFrame(
        {"id": ["a", "b"], "skill": ["A", "B"], "answer": ["1/2", "0"], "step_values": [["2"], []]}
    )
    correct_reasoning = "Обчислюємо 2, тоді ділимо.\nВираз: 1/3\nВідповідь: 2/4"
    outputs = {
        "statement_only": [
            [
                Completion("Відповідь: 0.5", 5, 5, False),
                Completion(correct_reasoning, 5, 12, False),
            ],
            [
                Completion("Вираз: abs(-0)\nВідповідь: 0", 5, 8, False),
                Completion("Відповідь: 2 + 0", 5, 8, False),
            ],
        ],
        "hint_conditioned": [
            [
                Completion(correct_reasoning.replace(" 2,", "  2,"), 10, 13, False),
                Completion("Вираз: 4 / 8\nВідповідь: 1/2", 10, 10, False),
            ],
            [
                Completion("Вираз: 2 - 2\nВідповідь: 0", 10, 12, True),
                Completion("Вираз: 0\nВідповідь: 0", 10, 8, False),
            ],
        ],
    }

    targets, candidates = teacher.filter_teacher_candidates(rows, outputs)

    assert targets.to_dicts() == [
        {
            "id": "a",
            "target_answer": "Відповідь: 1/2",
            "target_reasoning": "Обчислюємо 2, тоді ділимо.\nВідповідь: 1/2",
            "target_expression": "Вираз: 4 / 8\nВідповідь: 1/2",
        },
        {
            "id": "b",
            "target_answer": "Відповідь: 0",
            "target_reasoning": None,
            "target_expression": None,
        },
    ]
    assert candidates["answer_status"].to_list() == [
        "format_mismatch",
        "verified",
        "verified",
        "verified",
        "verified",
        "invalid_answer",
        "truncated",
        "verified",
    ]
    assert candidates["expression_status"].to_list() == [
        "unchecked_answer",
        "value_mismatch",
        "value_mismatch",
        "verified",
        "invalid_disallowed",
        "unchecked_answer",
        "unchecked_answer",
        "answer_literal",
    ]
    assert candidates["is_duplicate"].sum() == 1
    assert candidates["step_mentions"].sum() == 2

    coverage = teacher.summarize_teacher_coverage(rows, targets)
    assert coverage.to_dicts() == [
        {
            "skill": "A",
            "selected_rows": 1,
            "answer_rows": 1,
            "reasoning_rows": 1,
            "expression_rows": 1,
            "all_target_rows": 1,
        },
        {
            "skill": "B",
            "selected_rows": 1,
            "answer_rows": 1,
            "reasoning_rows": 0,
            "expression_rows": 0,
            "all_target_rows": 0,
        },
    ]


def test_teacher_keeps_multiplication_and_rejects_an_expression_in_answer_line() -> None:
    rows = pl.DataFrame({"id": ["a"], "skill": ["A"], "answer": ["20"], "step_values": [[]]})
    outputs = {
        "statement_only": [
            [
                Completion("Вираз: 4 * 5\nВідповідь: 2**0", 5, 8, False),
                Completion("**Вираз:** 4 * 5\n**Відповідь:** $20$", 5, 8, False),
                Completion("Вираз: 2e1\nВідповідь: 20", 5, 8, False),
            ]
        ]
    }

    targets, candidates = teacher.filter_teacher_candidates(rows, outputs)

    assert targets["target_expression"].to_list() == ["Вираз: 4 * 5\nВідповідь: 20"]
    assert candidates["answer_status"].to_list() == ["invalid_answer", "verified", "verified"]
    assert candidates["expression_status"].to_list() == [
        "unchecked_answer",
        "verified",
        "invalid_disallowed",
    ]
