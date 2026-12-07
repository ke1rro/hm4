import logging
import re
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

import polars as pl
import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from hm4.answers import (
    ANSWER_MARKER_PATTERN,
    LATEX_FRACTION_PATTERN,
    NUMBER_TOKEN_PATTERN,
    canonicalize_answer,
    classify_answer_format,
    parse_canonical_value,
)
from hm4.config import GenerationConfig
from hm4.data import SKILL_TO_CATEGORY, compute_ids_sha256, load_partition, load_split_ids
from hm4.expression_tool import (
    ExpressionError,
    evaluate_expression,
    normalize_expression,
    render_value,
)
from hm4.inference import (
    Completion,
    build_generation_settings,
    generate_completions,
    has_finite_logits,
)

TRAIN_IDS_SHA256 = "053b00fac82831294c0e8408d6364c550f612769580eae54f5b6ed99cbd538c3"
VALIDATION_IDS_SHA256 = "c3038998c34bf934e42273c48d034c2817fe73addca47ddc12a64822229d539f"
PROMPT_MODES = ("statement_only", "hint_conditioned")
TARGET_SCHEMA = {
    "id": pl.String,
    "target_answer": pl.String,
    "target_reasoning": pl.String,
    "target_expression": pl.String,
}
TEACHER_INSTRUCTIONS = """Розв'яжи задачу українською мовою. Стисло поясни обчислення і
наведи проміжні результати. Якщо можна, перед відповіддю запиши один арифметичний вираз,
який обчислює відповідь із чисел задачі. У виразі можна використовувати числа, дужки,
+ - * / // % **, gcd(a, b) і lcm(a, b). Пиши вираз без рівності та результату.

Передостанній рядок за наявності виразу: Вираз: <вираз>
Останній рядок: Відповідь: <число>
Запиши відповідь без одиниць і пробілів. Для десяткового дробу використовуй крапку.
Звичайний дріб записуй як нескоротний a/b."""
EXPRESSION_LINE = re.compile(r"Вираз\s*:\s*(.*)", re.IGNORECASE)
EXPRESSION_CHARACTERS = re.compile(r"(?:gcd|lcm|[0-9+*/%.,()\s-])+")
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Assessment:
    answer_status: str
    expression_status: str
    answer: str | None = None
    reasoning: str | None = None
    expression: str | None = None
    step_mentions: int = 0


def _load_frozen_train_ids(split_path: Path) -> list[str]:
    partitions = load_split_ids(split_path)
    manifest = {partition: compute_ids_sha256(ids) for partition, ids in partitions.items()}
    if manifest != {"train": TRAIN_IDS_SHA256, "validation": VALIDATION_IDS_SHA256}:
        raise ValueError("Teacher generation requires the frozen split")
    return partitions["train"]


def _sample_rows(rows: pl.DataFrame, row_limit: int, seed: int) -> pl.DataFrame:
    groups = {skill: ids for skill, ids in rows.group_by("skill").agg(pl.col("id")).iter_rows()}
    skill_count = len(groups)
    if not skill_count <= row_limit <= rows.height:
        raise ValueError("Teacher row limit must fit the train split and cover every skill")
    if row_limit == rows.height:
        return rows

    remaining = row_limit - skill_count
    capacity = rows.height - skill_count
    allocations = {
        skill: divmod(remaining * (len(ids) - 1), capacity) for skill, ids in groups.items()
    }
    unallocated = remaining - sum(count for count, _ in allocations.values())
    extra_skills = set(
        sorted(groups, key=lambda skill: (-allocations[skill][1], skill))[:unallocated]
    )
    selected_ids = [
        row_id
        for skill, ids in groups.items()
        for row_id in sorted(ids, key=lambda row_id: sha256(f"{seed}:{row_id}".encode()).digest())[
            : 1 + allocations[skill][0] + (skill in extra_skills)
        ]
    ]
    return rows.filter(pl.col("id").is_in(selected_ids))


def load_teacher_rows(
    data_dir: Path, split_path: Path, row_limit: int | None, seed: int
) -> pl.DataFrame:
    """Load the exact frozen training partition and optionally select a stratified pilot.

    Validate every expected training ID before decoding annotations. Allocate at least one
    pilot row per skill, distribute remaining places proportionally, and hash-rank IDs within
    each skill. Rows are ordered by ID for both full and pilot runs.

    Args:
        data_dir: Directory containing the official `train.csv`.
        split_path: Path to the frozen split manifest.
        row_limit: Number of training rows to select, or `None` for the full partition.
        seed: Seed for the deterministic pilot selection.

    Returns:
        Selected training rows with string-list `step_values` and `hint_texts` columns.
    """
    train_ids = _load_frozen_train_ids(split_path)
    rows = load_partition("train", data_dir, split_path).sort("id")
    if rows["id"].to_list() != train_ids:
        raise ValueError("Teacher input is missing frozen training IDs or contains duplicate IDs")
    if set(rows["skill"]) != set(SKILL_TO_CATEGORY):
        raise ValueError("Teacher input does not contain the expected training skills")

    if row_limit is not None:
        rows = _sample_rows(rows, row_limit, seed)
    return rows.select(
        "id",
        "skill",
        "statement",
        "answer",
        step_values=pl.col("steps").str.json_decode(pl.List(pl.String)),
        hint_texts=pl.col("hints").str.json_decode(pl.List(pl.String)),
    )


def build_teacher_messages(statement: str, hints: list[str] | None = None) -> list[dict[str, str]]:
    """Render the teacher prompt from a training statement and optional training hints.

    Args:
        statement: Training problem statement.
        hints: Optional graded hints for the same problem in their original order.

    Returns:
        A conversation with one Ukrainian user message.
    """
    text = f"{TEACHER_INSTRUCTIONS}\n\nЗадача: {statement}"
    if hints:
        text += "\n\nПідказки:\n" + "\n".join(f"- {hint}" for hint in hints)
    return [{"role": "user", "content": text}]


def generate_teacher_candidates(
    rows: pl.DataFrame,
    split_path: Path,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    generation_config: GenerationConfig,
    modes: list[str],
    batch_size: int,
    seed: int,
) -> dict[str, list[list[Completion]]]:
    """Sample teacher outputs in training ID order for the chosen prompt modes.

    Args:
        rows: Training-only frame returned by `load_teacher_rows`.
        split_path: Path to the frozen split manifest checked before generation.
        model: Loaded Qwen teacher model in evaluation mode.
        tokenizer: Left-padded tokenizer from the same teacher revision.
        generation_config: Sampling settings and candidate count per prompt.
        modes: Prompt modes chosen from `PROMPT_MODES`.
        batch_size: Prompts per generation batch.
        seed: Torch sampling seed. Runtime kernels can introduce nondeterminism.

    Returns:
        Mapping from each prompt mode to its candidate lists aligned with `rows`.
    """
    train_ids = set(_load_frozen_train_ids(split_path))
    row_ids = set(rows["id"])
    if not row_ids or not row_ids <= train_ids or len(row_ids) != rows.height:
        raise ValueError("Teacher generation requires unique rows from the frozen train split")
    if not modes or len(modes) != len(set(modes)) or not set(modes) <= set(PROMPT_MODES):
        raise ValueError("Use distinct supported teacher prompt modes")

    torch.manual_seed(seed)
    settings = build_generation_settings(model, tokenizer, generation_config)
    if not settings.eos_token_id:
        raise ValueError("Teacher generation requires configured stop tokens")
    generations = {}
    for mode in modes:
        logger.info("Generating teacher candidates in %s mode for %d rows", mode, rows.height)
        prompts = [
            str(
                tokenizer.apply_chat_template(
                    build_teacher_messages(
                        statement, hints if mode == "hint_conditioned" else None
                    ),
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
            for statement, hints in rows.select("statement", "hint_texts").iter_rows()
        ]
        if not has_finite_logits(model, tokenizer, prompts[:1]):
            raise RuntimeError(f"The teacher produced nonfinite logits for {mode}")
        generations[mode] = generate_completions(model, tokenizer, prompts, settings, batch_size)
        logger.info("Finished %s teacher generation", mode)
    return generations


def _unwrap_marker_line(line: str) -> str:
    text = line.strip()
    if text.startswith("**"):
        return text[2:].replace(":**", ":", 1).removesuffix("**")
    return text


def _parse_marked_number(raw_number: str) -> str | None:
    text = raw_number.strip()
    for delimiter in ("**", "$", "`"):
        if text.startswith(delimiter) and text.endswith(delimiter):
            text = text[len(delimiter) : -len(delimiter)].strip()
    box = re.fullmatch(r"\\boxed\s*\{(.*)\}", text)
    if box is not None:
        text = box[1].strip()
    text = LATEX_FRACTION_PATTERN.sub(r"\1/\2", text)
    return canonicalize_answer(text) if NUMBER_TOKEN_PATTERN.fullmatch(text) else None


def _assess_completion(completion: Completion, reference: str, steps: list[str]) -> _Assessment:
    if completion.is_truncated:
        return _Assessment("truncated", "unchecked_answer")
    lines = completion.text.strip().splitlines()
    if not lines:
        return _Assessment("missing_answer", "unchecked_answer")
    answer_line = _unwrap_marker_line(lines[-1])
    marker = ANSWER_MARKER_PATTERN.match(answer_line)
    if marker is None:
        return _Assessment("missing_answer", "unchecked_answer")
    answer = _parse_marked_number(answer_line[marker.end() :])
    if answer is None:
        return _Assessment("invalid_answer", "unchecked_answer")
    if answer != reference:
        is_equivalent = parse_canonical_value(answer) == parse_canonical_value(reference)
        status = "format_mismatch" if is_equivalent else "answer_mismatch"
        return _Assessment(status, "unchecked_answer", answer=answer)

    reasoning_lines = lines[:-1]
    expression = None
    expression_status = "missing_expression"
    while reasoning_lines and not reasoning_lines[-1].strip():
        reasoning_lines.pop()
    if reasoning_lines:
        match = EXPRESSION_LINE.fullmatch(_unwrap_marker_line(reasoning_lines[-1]))
        if match is not None:
            reasoning_lines.pop()
            expression, expression_status = _verify_expression(match[1], answer)

    reasoning = "\n".join(reasoning_lines).strip()
    if ANSWER_MARKER_PATTERN.search(reasoning) or EXPRESSION_LINE.search(reasoning):
        reasoning = ""
    normalized_reasoning = LATEX_FRACTION_PATTERN.sub(r"\1/\2", reasoning)
    mentioned_values = {
        value
        for token in NUMBER_TOKEN_PATTERN.finditer(normalized_reasoning)
        if (value := canonicalize_answer(token[0])) is not None
    }
    step_mentions = sum(canonicalize_answer(step) in mentioned_values for step in steps)
    return _Assessment(
        "verified", expression_status, answer, reasoning or None, expression, step_mentions
    )


def _verify_expression(raw_expression: str, answer: str) -> tuple[str | None, str]:
    expression = normalize_expression(raw_expression)
    if "=" in raw_expression or (expression and not EXPRESSION_CHARACTERS.fullmatch(expression)):
        return None, "invalid_disallowed"
    if canonicalize_answer(expression) == answer and "/" not in expression:
        return None, "answer_literal"
    try:
        value = evaluate_expression(raw_expression)
    except ExpressionError as error:
        return None, f"invalid_{error.reason}"
    if render_value(value, classify_answer_format(answer)) != answer:
        return None, "value_mismatch"
    return expression, "verified"


def filter_teacher_candidates(
    rows: pl.DataFrame, generations: dict[str, list[list[Completion]]]
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Select deterministic answer, reasoning and expression targets for training rows.

    Assess candidates against canonical labels. Pick the first distinct candidate per target
    in statement-only then hint-conditioned sample order. Expressions must compute the exact
    answer in the teacher's chosen representation. Step mentions are a diagnostic because
    agreement on a number can occur with incorrect reasoning.

    Args:
        rows: Selected training rows with canonical answers and decoded step values.
        generations: Candidate batches by prompt mode, aligned to `rows`.

    Returns:
        The four-column target table and private candidate diagnostics with raw generations.
    """
    if not generations or not set(generations) <= set(PROMPT_MODES):
        raise ValueError("Use at least one supported teacher prompt mode")
    for batches in generations.values():
        if len(batches) != rows.height or not all(batches):
            raise ValueError("Every teacher prompt must have an aligned, nonempty candidate batch")

    targets = []
    candidates = []
    for index, (row_id, skill, reference, steps) in enumerate(
        rows.select("id", "skill", "answer", "step_values").iter_rows()
    ):
        if classify_answer_format(reference) == "invalid":
            raise ValueError(f"Noncanonical training answer for {row_id}")
        target = dict.fromkeys(TARGET_SCHEMA)
        target["id"] = row_id
        seen = set()
        for mode in PROMPT_MODES:
            if mode not in generations:
                continue
            for sample, completion in enumerate(generations[mode][index], start=1):
                result = _assess_completion(completion, reference, steps)
                signature = (
                    result.answer_status,
                    result.expression_status,
                    tuple(" ".join(line.split()) for line in completion.text.strip().splitlines()),
                )
                is_duplicate = signature in seen
                seen.add(signature)
                answer_line = f"Відповідь: {result.answer}"
                selected_targets = {}
                for column, value in (
                    ("target_answer", answer_line if result.answer_status == "verified" else None),
                    (
                        "target_reasoning",
                        f"{result.reasoning}\n{answer_line}" if result.reasoning else None,
                    ),
                    (
                        "target_expression",
                        f"Вираз: {result.expression}\n{answer_line}" if result.expression else None,
                    ),
                ):
                    is_selected = not is_duplicate and value is not None and target[column] is None
                    if is_selected:
                        target[column] = value
                    selected_targets[f"selected_{column}"] = is_selected
                candidates.append(
                    {
                        "id": row_id,
                        "skill": skill,
                        "mode": mode,
                        "sample": sample,
                        **asdict(completion),
                        **asdict(result),
                        "expected_step_count": len(steps),
                        "is_duplicate": is_duplicate,
                        **selected_targets,
                    }
                )
        targets.append(target)
    return pl.DataFrame(targets, schema=TARGET_SCHEMA), pl.DataFrame(
        candidates, infer_schema_length=None
    )


def summarize_teacher_coverage(rows: pl.DataFrame, targets: pl.DataFrame) -> pl.DataFrame:
    """Count selected rows and available targets per training skill.

    Args:
        rows: Selected training rows with skill assignments.
        targets: Teacher targets for the same IDs, including rows without a verified target.

    Returns:
        Skill support and counts for each target and their intersection.
    """
    return (
        rows.select("id", "skill")
        .join(targets, on="id", how="left", validate="1:1")
        .group_by("skill")
        .agg(
            selected_rows=pl.len(),
            answer_rows=pl.col("target_answer").count(),
            reasoning_rows=pl.col("target_reasoning").count(),
            expression_rows=pl.col("target_expression").count(),
            all_target_rows=pl.all_horizontal(
                pl.col("target_answer", "target_reasoning", "target_expression").is_not_null()
            ).sum(),
        )
        .sort("skill")
    )
