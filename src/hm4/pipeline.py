import argparse
import hashlib
import json
import logging
import platform
import re
import shutil
import sys
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import polars as pl
import torch
from decouple import config
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from hm4.answers import canonicalize_answer, extract_marked_answer
from hm4.config import (
    CONFIG_DIR,
    GenerationConfig,
    ModelConfig,
    PromptConfig,
    RuntimeConfig,
    load_config,
)
from hm4.data import (
    RAW_DATA_DIR,
    SPLIT_MANIFEST_PATH,
    SUBMISSION_COLUMNS,
    compute_file_sha256,
    compute_ids_sha256,
    load_partition,
    read_competition_csv,
)
from hm4.expression_tool import resolve_tool_answer
from hm4.inference import (
    build_generation_settings,
    generate_completion_batches,
    has_finite_logits,
    load_language_model,
    render_chat_prompts,
)
from hm4.prompts import PROBLEM_COLUMNS, build_messages, select_examples
from hm4.submission import build_submission, write_submission

ALLOWED_SOLVER_MODEL_IDS = (
    "google/gemma-3-4b-it",
    "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
)
PREDICTIONS_FILENAME = "predictions.parquet"
MANIFEST_FILENAME = "run_manifest.json"
FINITE_CHECK_PROMPTS = 4
REPORTED_PACKAGES = ("torch", "transformers", "peft", "polars", "accelerate")

logger = logging.getLogger(__name__)


def build_run_id(
    model_config: ModelConfig, prompt_config: PromptConfig, generation_config: GenerationConfig
) -> str:
    """Name a run from its model, prompt and generation configurations.

    Args:
        model_config: Model configuration.
        prompt_config: Prompt configuration.
        generation_config: Generation configuration.

    Returns:
        A run ID such as `mamay_cot_greedy`.
    """
    return f"{model_config.name}_{prompt_config.name}_{generation_config.name}"


def extract_prediction(generation: str, prompt_config: PromptConfig) -> dict[str, str | None]:
    """Extract the canonical answer of one completion with the prompt's extraction rule.

    Args:
        generation: Decoded completion text.
        prompt_config: Prompt strategy that defines the output format.

    Returns:
        Mapping with `raw_answer`, `prediction`, `tool_expression` and `tool_status`.
    """
    raw_answer = extract_marked_answer(generation)
    if prompt_config.answer_extraction == "expression_tool":
        resolution = resolve_tool_answer(generation)
        return {
            "raw_answer": raw_answer,
            "prediction": resolution.answer,
            "tool_expression": resolution.expression,
            "tool_status": resolution.status,
        }
    return {
        "raw_answer": raw_answer,
        "prediction": None if raw_answer is None else canonicalize_answer(raw_answer),
        "tool_expression": None,
        "tool_status": None,
    }


def predict_problems(
    problems: pl.DataFrame,
    example_pool: pl.DataFrame,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    model_config: ModelConfig,
    prompt_config: PromptConfig,
    generation_config: GenerationConfig,
    batch_size: int,
    seed: int,
    *,
    max_batch_tokens: int | None = None,
    oom_max_splits: int = 0,
    checkpoint_dir: Path | None = None,
) -> tuple[pl.DataFrame, dict]:
    """Solve problems with an allowed model and return every completion with run statistics.

    Only `id`, `skill`, `skill_title` and `statement` reach the prompt. Few-shot examples come
    from `example_pool`, and a problem is never its own example. A `ValueError` is raised for a
    model outside the competition allowlist and a `RuntimeError` for non-finite logits.

    Render once, check next-token logits, then decode or restore each length-sorted batch.
    Reassemble samples by original prompt position before extraction and scoring.

    Args:
        problems: Problems to solve.
        example_pool: Labeled rows allowed as few-shot examples, the training partition.
        model: Loaded causal language model.
        tokenizer: Tokenizer with left padding and a chat template.
        model_config: Identity of the loaded model.
        prompt_config: Prompt strategy.
        generation_config: Decoding settings.
        batch_size: Prompts per generation batch.
        seed: Seed for example selection and sampling.
        max_batch_tokens: Limit padded prompt and output positions across samples.
        oom_max_splits: Maximum number of batch halvings on CUDA OOM.
        checkpoint_dir: Directory verified against the exact run identity for batch resume.

    Returns:
        A table with one row per completion and a statistics mapping for the run manifest.
    """
    if model_config.model_id not in ALLOWED_SOLVER_MODEL_IDS:
        raise ValueError(f"{model_config.model_id} is not an allowed solver model")
    problem_rows = problems.select(PROBLEM_COLUMNS).to_dicts()
    examples = select_examples(problems, example_pool, prompt_config, seed)
    prompts = render_chat_prompts(
        tokenizer,
        [build_messages(row, examples[row["id"]], prompt_config) for row in problem_rows],
    )
    devices = range(torch.cuda.device_count())
    for device in devices:
        torch.cuda.reset_peak_memory_stats(device)
    if not has_finite_logits(model, tokenizer, prompts[:FINITE_CHECK_PROMPTS]):
        raise RuntimeError("The model produced non-finite logits on the first prompts")
    probe_peak_gib = [
        round(torch.cuda.max_memory_allocated(device) / 2**30, 2) for device in devices
    ]
    torch.manual_seed(seed)
    settings = build_generation_settings(model, tokenizer, generation_config)
    for device in devices:
        torch.cuda.reset_peak_memory_stats(device)
    batches = list(
        generate_completion_batches(
            model,
            tokenizer,
            prompts,
            settings,
            batch_size,
            max_batch_tokens=max_batch_tokens,
            oom_max_splits=oom_max_splits,
            seed=seed if checkpoint_dir is not None or oom_max_splits else None,
            checkpoint_dir=checkpoint_dir,
        )
    )
    completions = {
        index: samples
        for batch in batches
        for index, samples in zip(batch.indices, batch.completions, strict=True)
    }
    elapsed_seconds = sum(batch.elapsed_seconds for batch in batches)
    predictions = pl.DataFrame(
        [
            {
                "id": row["id"],
                "sample_index": sample_index,
                "prompt": prompt,
                "generation": completion.text,
                **extract_prediction(completion.text, prompt_config),
                "prompt_tokens": completion.prompt_tokens,
                "generated_tokens": completion.generated_tokens,
                "is_truncated": completion.is_truncated,
            }
            for index, (row, prompt) in enumerate(zip(problem_rows, prompts, strict=True))
            for sample_index, completion in enumerate(completions[index])
        ],
        schema_overrides={
            "raw_answer": pl.String,
            "prediction": pl.String,
            "tool_expression": pl.String,
            "tool_status": pl.String,
        },
    )
    statistics = {
        "problems": len(problem_rows),
        "completions": predictions.height,
        "elapsed_seconds": round(elapsed_seconds, 1),
        "generated_tokens": int(predictions["generated_tokens"].sum()),
        "generated_tokens_per_second": round(
            int(predictions["generated_tokens"].sum()) / elapsed_seconds, 1
        ),
        "truncated_completions": int(predictions["is_truncated"].sum()),
        "extraction_failures": predictions["prediction"].null_count(),
        "finite_logits": True,
        "finite_probe_peak_gpu_memory_gib": probe_peak_gib,
        "batches": len(batches),
        "resumed_batches": sum(batch.is_resumed for batch in batches),
        "oom_splits": sum(batch.oom_splits for batch in batches),
        "peak_gpu_memory_gib": [
            max(batch.peak_gpu_memory_gib[device] for batch in batches) for device in devices
        ],
        "effective_generation_settings": settings.to_diff_dict(),
    }
    return predictions, statistics


def aggregate_samples(
    predictions: pl.DataFrame, tie_break: pl.DataFrame | None = None
) -> pl.DataFrame:
    """Reduce completions to one prediction per problem by majority vote over canonical answers.

    Completions without a valid answer do not vote. A tie goes to the answer in `tie_break`, for
    example a greedy run, when it is among the tied answers, and otherwise to the tied answer
    seen first in sample order. With one completion per problem the prediction is unchanged.

    Args:
        predictions: Completions with `id`, `sample_index`, `prediction` and `is_truncated`.
        tie_break: Optional table with `id` and `prediction` used to break ties.

    Returns:
        One row per problem with `id`, `prediction`, `votes`, `valid_completions`,
        `completions` and `is_truncated`, which is true when every completion was truncated.
    """
    preferred = {} if tie_break is None else dict(tie_break.select("id", "prediction").iter_rows())
    rows = []
    for (problem_id,), group in predictions.sort("sample_index").group_by(
        "id", maintain_order=True
    ):
        answers = [answer for answer in group["prediction"] if answer is not None]
        counts = Counter(answers)
        top_count = max(counts.values(), default=0)
        tied = [answer for answer in dict.fromkeys(answers) if counts[answer] == top_count]
        winner = preferred.get(problem_id) if preferred.get(problem_id) in tied else None
        rows.append(
            {
                "id": problem_id,
                "prediction": winner or (tied[0] if tied else None),
                "votes": top_count,
                "valid_completions": len(answers),
                "completions": group.height,
                "is_truncated": bool(group["is_truncated"].all()),
            }
        )
    return pl.DataFrame(rows, schema_overrides={"prediction": pl.String})


def compute_source_sha256() -> str:
    """Fingerprint the installed `hm4` package source for run manifests.

    Returns:
        The SHA256 of all package modules in sorted order.
    """
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def describe_environment() -> dict[str, object]:
    """Record interpreter, package and accelerator versions for run manifests.

    Returns:
        Mapping with Python, platform, package versions and the CUDA device, if any.
    """
    has_cuda = torch.cuda.is_available()
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {package: version(package) for package in REPORTED_PACKAGES},
        "cuda_device": torch.cuda.get_device_name(0) if has_cuda else None,
        "cuda_version": torch.version.cuda,
        "cuda_device_count": torch.cuda.device_count(),
        "cuda_memory_gib": (
            round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1) if has_cuda else None
        ),
        "hm4_source_sha256": compute_source_sha256(),
    }


def _prepare_batch_checkpoint(run_dir: Path, identity: dict) -> Path:
    directory = run_dir / ".batches"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "run_identity.json"
    serialized = json.dumps(identity, sort_keys=True, ensure_ascii=False)
    if path.exists():
        if path.read_text(encoding="utf-8") != serialized:
            raise ValueError(f"Batch checkpoint identity differs for {run_dir}")
    else:
        temporary = path.with_suffix(".tmp")
        temporary.write_text(serialized, encoding="utf-8")
        temporary.replace(path)
    return directory


def _fingerprint_adapter(model: ModelConfig) -> dict[str, str] | None:
    if model.adapter_id is None:
        return None
    adapter = Path(model.adapter_id)
    if adapter.is_dir():
        names = ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin")
        return {
            name: compute_file_sha256(adapter / name)
            for name in names
            if (adapter / name).is_file()
        }
    if model.adapter_revision is None or not re.fullmatch(r"[0-9a-f]{40}", model.adapter_revision):
        raise ValueError("Checkpointing a Hub adapter requires its immutable commit SHA")
    return None


def write_run(run_dir: Path, predictions: pl.DataFrame, manifest: dict) -> None:
    """Persist completions and the run manifest without overwriting a completed run.

    The manifest is written last with the SHA256 of the predictions file, so a directory with a
    manifest always holds a complete run. A `FileExistsError` is raised for a completed run.

    Args:
        run_dir: Run output directory.
        predictions: Completion table from `predict_problems`.
        manifest: Run metadata without file hashes.
    """
    manifest_path = run_dir / MANIFEST_FILENAME
    if manifest_path.exists():
        raise FileExistsError(f"{run_dir} already contains a completed run")
    run_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = run_dir / PREDICTIONS_FILENAME
    temporary_predictions = run_dir / f".{PREDICTIONS_FILENAME}.tmp"
    predictions.write_parquet(temporary_predictions)
    temporary_predictions.replace(predictions_path)
    complete_manifest = manifest | {
        "files": {PREDICTIONS_FILENAME: compute_file_sha256(predictions_path)}
    }
    temporary_manifest = run_dir / f".{MANIFEST_FILENAME}.tmp"
    temporary_manifest.write_text(
        json.dumps(complete_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary_manifest.replace(manifest_path)


def load_run(run_dir: Path) -> tuple[pl.DataFrame, dict]:
    """Load a completed run and verify the predictions hash recorded in its manifest.

    A `ValueError` is raised when the predictions file differs from the manifest.

    Args:
        run_dir: Run output directory written by `write_run`.

    Returns:
        The completion table and the manifest.
    """
    manifest = json.loads((run_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    predictions_path = run_dir / PREDICTIONS_FILENAME
    if compute_file_sha256(predictions_path) != manifest["files"][PREDICTIONS_FILENAME]:
        raise ValueError(f"{predictions_path} does not match its run manifest")
    return pl.read_parquet(predictions_path), manifest


def select_problem_sample(problems: pl.DataFrame, sample_size: int, seed: int) -> pl.DataFrame:
    """Select a fixed subset of problems that depends only on their IDs and the seed.

    Args:
        problems: Problems with an `id` column.
        sample_size: Number of problems to keep, capped by the number of problems.
        seed: Experiment seed.

    Returns:
        The selected problems in their original order.
    """
    ranked_ids = sorted(
        problems["id"],
        key=lambda problem_id: hashlib.sha256(f"{seed}:{problem_id}".encode()).hexdigest(),
    )
    return problems.filter(pl.col("id").is_in(ranked_ids[:sample_size]))


def solve_partition(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    model_config: ModelConfig,
    prompt_config: PromptConfig,
    generation_config: GenerationConfig,
    runtime_config: RuntimeConfig,
    partition: str,
    output_dir: Path,
    data_dir: Path = RAW_DATA_DIR,
    split_path: Path = SPLIT_MANIFEST_PATH,
    seed: int = 2026,
    sample_size: int | None = None,
    model_load_seconds: float | None = None,
) -> Path:
    """Solve one partition with an already loaded model and persist the run.

    The example pool is always the training partition of the frozen split, so validation rows
    never become examples. Runs are written to `<output_dir>/<partition>/<run_id>`, and a
    `FileExistsError` is raised before any generation if that run is already complete.

    Args:
        model: Loaded allowed model.
        tokenizer: Tokenizer of the model with left padding.
        model_config: Identity of the loaded model.
        prompt_config: Prompt strategy.
        generation_config: Decoding settings.
        runtime_config: Runtime used to load the model.
        partition: `train`, `validation` or `test`.
        output_dir: Root directory of the experiment group.
        data_dir: Directory with the official CSV files.
        split_path: Frozen split manifest.
        seed: Experiment seed.
        sample_size: Number of problems of a fixed ID-based subset, or `None` for all.
        model_load_seconds: Time spent loading the model, recorded in the manifest.

    Returns:
        The run directory.
    """
    run_id = build_run_id(model_config, prompt_config, generation_config)
    run_dir = output_dir / partition / run_id
    if (run_dir / MANIFEST_FILENAME).exists():
        raise FileExistsError(f"{run_dir} already contains a completed run")
    problems = load_partition(partition, data_dir, split_path)
    if sample_size is not None:
        problems = select_problem_sample(problems, sample_size, seed)
    example_pool = load_partition("train", data_dir, split_path)
    environment = describe_environment()
    if runtime_config.quantization is not None:
        environment["bitsandbytes"] = version("bitsandbytes")
    identity = {
        "run_id": run_id,
        "partition": partition,
        "sample_size": sample_size,
        "seed": seed,
        "problem_ids_sha256": compute_ids_sha256(problems["id"].to_list()),
        "example_pool_ids_sha256": compute_ids_sha256(example_pool["id"].to_list()),
        "split_manifest_sha256": compute_file_sha256(split_path),
        "input_csv_sha256": compute_file_sha256(
            data_dir / ("test.csv" if partition == "test" else "train.csv")
        ),
        "model": asdict(model_config),
        "prompt": asdict(prompt_config),
        "generation": asdict(generation_config),
        "runtime": asdict(runtime_config),
        "chat_template_sha256": hashlib.sha256(str(tokenizer.chat_template).encode()).hexdigest(),
        "environment": environment,
        "device_map_module_counts": dict(
            Counter(
                str(device) for device in (getattr(model, "hf_device_map", None) or {}).values()
            )
        ),
    }
    checkpoint = None
    if runtime_config.checkpoint_batches:
        identity["adapter_files"] = _fingerprint_adapter(model_config)
        checkpoint = _prepare_batch_checkpoint(run_dir, identity)
    logger.info("Solving %d %s problems as %s", problems.height, partition, run_id)
    predictions, statistics = predict_problems(
        problems,
        example_pool,
        model,
        tokenizer,
        model_config,
        prompt_config,
        generation_config,
        runtime_config.batch_size,
        seed,
        max_batch_tokens=runtime_config.max_batch_tokens,
        oom_max_splits=runtime_config.oom_max_splits,
        checkpoint_dir=checkpoint,
    )
    manifest = identity | {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_load_seconds": model_load_seconds,
        "statistics": statistics,
    }
    write_run(run_dir, predictions, manifest)
    if checkpoint is not None:
        shutil.rmtree(checkpoint)
    logger.info("Wrote %s with %d completions", run_dir, predictions.height)
    return run_dir


def run_prediction(
    model_name: str,
    prompt_name: str,
    generation_name: str,
    runtime_name: str,
    partition: str,
    output_dir: Path,
    data_dir: Path = RAW_DATA_DIR,
    split_path: Path = SPLIT_MANIFEST_PATH,
    config_dir: Path = CONFIG_DIR,
    seed: int = 2026,
    token: str | None = None,
) -> Path:
    """Load configured components and a model, then solve and persist one partition.

    Args:
        model_name: Name of a file in `config/models`.
        prompt_name: Name of a file in `config/prompts`.
        generation_name: Name of a file in `config/generation`.
        runtime_name: Name of a file in `config/runtime`.
        partition: `train`, `validation` or `test`.
        output_dir: Root directory of the experiment group.
        data_dir: Directory with the official CSV files.
        split_path: Frozen split manifest.
        config_dir: Root configuration directory.
        seed: Experiment seed.
        token: Hugging Face token for gated models.

    Returns:
        The run directory.
    """
    model_config = load_config(ModelConfig, model_name, config_dir)
    prompt_config = load_config(PromptConfig, prompt_name, config_dir)
    generation_config = load_config(GenerationConfig, generation_name, config_dir)
    runtime_config = load_config(RuntimeConfig, runtime_name, config_dir)
    run_dir = output_dir / partition / build_run_id(model_config, prompt_config, generation_config)
    if (run_dir / MANIFEST_FILENAME).exists():
        raise FileExistsError(f"{run_dir} already contains a completed run")
    load_started = time.perf_counter()
    model, tokenizer = load_language_model(model_config, runtime_config, token)
    load_seconds = round(time.perf_counter() - load_started, 1)
    return solve_partition(
        model,
        tokenizer,
        model_config,
        prompt_config,
        generation_config,
        runtime_config,
        partition,
        output_dir,
        data_dir,
        split_path,
        seed,
        model_load_seconds=load_seconds,
    )


def main() -> None:
    """Run allowed-model inference for one partition and optionally write a test submission."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    parser = argparse.ArgumentParser(description="Solve one partition with an allowed model.")
    parser.add_argument("--model", required=True, help="File stem in config/models")
    parser.add_argument("--prompt", required=True, help="File stem in config/prompts")
    parser.add_argument("--generation", required=True, help="File stem in config/generation")
    parser.add_argument("--runtime", required=True, help="File stem in config/runtime")
    parser.add_argument("--partition", required=True, choices=["train", "validation", "test"])
    parser.add_argument("--output-dir", type=Path, default=Path("runs/prompting"))
    parser.add_argument("--data-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--split-path", type=Path, default=SPLIT_MANIFEST_PATH)
    parser.add_argument("--config-dir", type=Path, default=CONFIG_DIR)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--submission-path", type=Path, help="Write a test submission CSV here")
    arguments = parser.parse_args()
    if arguments.submission_path is not None and arguments.partition != "test":
        parser.error("--submission-path requires --partition test")
    run_dir = run_prediction(
        arguments.model,
        arguments.prompt,
        arguments.generation,
        arguments.runtime,
        arguments.partition,
        arguments.output_dir,
        arguments.data_dir,
        arguments.split_path,
        arguments.config_dir,
        arguments.seed,
        config("HF_TOKEN", default=None),
    )
    if arguments.submission_path is not None:
        predictions, _ = load_run(run_dir)
        sample_submission = read_competition_csv(
            arguments.data_dir / "sample_submission.csv", SUBMISSION_COLUMNS
        )
        submission = build_submission(aggregate_samples(predictions), sample_submission)
        file_hash = write_submission(submission, sample_submission, arguments.submission_path)
        logger.info("Wrote %s with SHA256 %s", arguments.submission_path, file_hash)


if __name__ == "__main__":
    main()
