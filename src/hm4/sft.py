import hashlib
import json
import logging
import math
import random
import shutil
import time
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from peft.utils.save_and_load import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from hm4.answers import extract_marked_answer
from hm4.config import CONFIG_DIR, ModelConfig, PromptConfig
from hm4.data import compute_file_sha256
from hm4.expression_tool import resolve_tool_answer
from hm4.inference import render_chat_prompts
from hm4.pipeline import ALLOWED_SOLVER_MODEL_IDS, select_problem_sample
from hm4.prompts import build_messages

logger = logging.getLogger(__name__)
TRAINING_VARIANTS = ("answer", "reasoning", "expression")
TEACHER_SCHEMA = {
    column: pl.String for column in ("id", *(f"target_{v}" for v in TRAINING_VARIANTS))
}
END_OF_TURN = "<end_of_turn>"
IGNORE_INDEX = -100
CHECKPOINT_MANIFEST = "checkpoint_manifest.json"
TRAINING_STATE = "training_state.pt"
TRAINING_METRICS = "training_metrics.json"
VALIDATION_PREDICTIONS = "predictions.parquet"


@dataclass(frozen=True)
class TrainingConfig:
    """One PEFT training recipe backed by PyTorch.

    Attributes:
        epochs: Passes over the matched training cohort.
        max_length: Maximum sequence length including the user turn and assistant turn end.
        max_rows: Optional seeded training row cap used for the smoke profile.
        micro_batch_size: Rows per forward pass.
        gradient_accumulation_steps: Forward passes per optimizer update.
        learning_rate: Initial AdamW learning rate for cosine decay.
        max_grad_norm: Gradient clipping threshold.
        rank: LoRA matrix rank.
        alpha: LoRA scaling value.
        dropout: Dropout probability for LoRA projection inputs.
        target_modules: Attention and MLP projections adapted by PEFT.
        validation_batch_size: Prompts per fixed-split evaluation batch.
    """

    epochs: int = 2
    max_length: int = 768
    max_rows: int | None = None
    micro_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 0.0001
    max_grad_norm: float = 1.0
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    validation_batch_size: int = 8

    def __post_init__(self) -> None:
        for setting in (
            "epochs",
            "max_length",
            "micro_batch_size",
            "gradient_accumulation_steps",
            "learning_rate",
            "max_grad_norm",
            "rank",
            "alpha",
            "validation_batch_size",
        ):
            if getattr(self, setting) <= 0:
                raise ValueError(f"{setting} must be positive")
        if self.max_rows is not None and self.max_rows <= 0:
            raise ValueError("max_rows must be positive when set")
        if not 0 <= self.dropout < 1 or not self.target_modules:
            raise ValueError("LoRA requires dropout in [0, 1) and at least one target module")


@dataclass(frozen=True)
class TrainingExample:
    """Tokenized Gemma turn with assistant-only supervision.

    Attributes:
        input_ids: User and assistant tokens through the assistant end-of-turn token.
        labels: Input token IDs with the user turn and assistant header masked.
    """

    input_ids: list[int]
    labels: list[int]


@dataclass(frozen=True)
class TrainingCohort:
    """Matched training rows shared by all selected supervision variants.

    Attributes:
        ids: Eligible IDs ordered as in the training CSV.
        examples: Supervision variant to tokenized examples in the same row order.
        matched_rows: Rows available across all selected formats before caps and length filtering.
        overlength_rows: Sampled rows outside the sequence budget for at least one format.
    """

    ids: list[str]
    examples: dict[str, list[TrainingExample]]
    matched_rows: int
    overlength_rows: int


def load_training_config(name: str, config_dir: Path = CONFIG_DIR) -> TrainingConfig:
    """Load a recipe from `config/training/<name>.toml`.

    Args:
        name: File stem of the training recipe.
        config_dir: Root configuration directory.

    Returns:
        The validated recipe with defaults for omitted fields.
    """
    settings = tomllib.loads((config_dir / "training" / f"{name}.toml").read_text(encoding="utf-8"))
    if "target_modules" in settings:
        settings["target_modules"] = tuple(settings["target_modules"])
    return TrainingConfig(**settings)


def _encode_assistant_turn(
    tokenizer: PreTrainedTokenizerBase, messages: list[dict[str, str]], target: str
) -> TrainingExample:
    prompt = render_chat_prompts(tokenizer, [messages])[0]
    conversation = messages + [{"role": "assistant", "content": target}]
    rendered = str(tokenizer.apply_chat_template(conversation, tokenize=False))
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    full_ids = tokenizer.encode(rendered, add_special_tokens=False)
    prompt_length = len(prompt_ids)
    if full_ids[:prompt_length] != prompt_ids or not prompt_ids:
        raise ValueError("The training chat and generation prompt do not share a token prefix")
    end_of_turn = tokenizer.convert_tokens_to_ids(END_OF_TURN)
    if end_of_turn == tokenizer.unk_token_id or end_of_turn not in full_ids[prompt_length:]:
        raise ValueError("The Gemma template must end the assistant turn with <end_of_turn>")
    stop = full_ids.index(end_of_turn, prompt_length)
    if stop == prompt_length or END_OF_TURN in target:
        raise ValueError("The assistant target must be a single nonempty turn")
    input_ids = full_ids[: stop + 1]
    return TrainingExample(input_ids, [IGNORE_INDEX] * prompt_length + input_ids[prompt_length:])


def prepare_training_cohort(
    tokenizer: PreTrainedTokenizerBase,
    train: pl.DataFrame,
    targets: pl.DataFrame | None,
    variants: list[str],
    prompt: PromptConfig,
    max_length: int,
    max_rows: int | None = None,
    seed: int = 2026,
) -> TrainingCohort:
    """Build equally sized training arms with the same examples and user messages.

    Join verified targets only against the frozen training partition. Construct official answer
    targets directly for an answer-only smoke run without teacher artifacts. Tokenize all arms
    before dropping a row, so every arm keeps the same IDs and changes only its assistant target.

    Args:
        tokenizer: Tokenizer with the model's Gemma chat template.
        train: Rows of the frozen training partition with prompt fields and canonical answers.
        targets: Private teacher artifact with string IDs and nullable target columns, if used.
        variants: Supervision formats to match, from `answer`, `reasoning` and `expression`.
        prompt: Shared prompt, typically P02 Ukrainian chain of thought without examples.
        max_length: Token budget for the full turn pair, including the turn end.
        max_rows: Optional ID-sampled cap for smoke runs.
        seed: Seed for the optional sample.

    Returns:
        The matched cohort with tokenized data and aggregate exclusion counts.
    """
    if (
        not variants
        or not set(variants) <= set(TRAINING_VARIANTS)
        or len(set(variants)) != len(variants)
        or prompt.example_count
    ):
        raise ValueError("Select distinct training variants and a prompt without few-shot examples")
    if targets is None:
        if variants != ["answer"]:
            raise ValueError("Teacher targets are required for reasoning and expression training")
        matched = train.with_columns(target_answer=pl.lit("Відповідь: ") + pl.col("answer"))
    else:
        if targets.schema != TEACHER_SCHEMA:
            raise ValueError("Teacher artifact must contain the four expected string columns")
        if targets["id"].null_count() or targets["id"].n_unique() != targets.height:
            raise ValueError("Teacher artifact must contain unique, non-null IDs")
        if set(targets["id"]) - set(train["id"]):
            raise ValueError("Teacher artifact contains IDs outside the training partition")
        matched = train.join(targets, on="id", how="inner", maintain_order="left")
        matched = matched.drop_nulls([f"target_{variant}" for variant in variants])
    rows = matched if max_rows is None else select_problem_sample(matched, max_rows, seed)
    examples: dict[str, list[TrainingExample]] = {variant: [] for variant in variants}
    ids = []
    for row in rows.iter_rows(named=True):
        messages = build_messages(row, [], prompt)
        encoded = {}
        for variant in variants:
            target = row[f"target_{variant}"]
            if extract_marked_answer(target) != row["answer"]:
                raise ValueError(f"A {variant} target disagrees with its canonical training answer")
            if variant == "expression" and resolve_tool_answer(target).tool_answer != row["answer"]:
                raise ValueError("An expression target computes an incorrect training answer")
            encoded[variant] = _encode_assistant_turn(tokenizer, messages, target)
        if max(len(example.input_ids) for example in encoded.values()) <= max_length:
            ids.append(row["id"])
            for variant in variants:
                examples[variant].append(encoded[variant])
    if not ids:
        raise ValueError("The selected formats and token budget yield no matched training rows")
    return TrainingCohort(ids, examples, matched.height, rows.height - len(ids))


def check_quantization_runtime() -> dict[str, object]:
    """Verify a CUDA NF4 layer can run forward and backward in FP32 before model loading.

    Returns:
        GPU and package details with the outcome of the finite CUDA probe.
    """
    if not torch.cuda.is_available() or torch.version.cuda is None:
        raise RuntimeError("QLoRA requires a CUDA GPU and a CUDA-enabled PyTorch build")
    if torch.cuda.get_device_capability(0) < (7, 5):
        raise RuntimeError("This QLoRA profile requires Turing (SM75) or newer")
    bitsandbytes = import_module("bitsandbytes")
    layer = bitsandbytes.nn.Linear4bit(
        64, 64, bias=False, quant_type="nf4", compress_statistics=True, compute_dtype=torch.float32
    ).to("cuda:0")
    inputs = torch.ones((2, 64), device="cuda:0", requires_grad=True)
    outputs = layer(inputs)
    gradients = torch.autograd.grad(outputs.square().mean(), inputs)[0]
    if not bool(torch.isfinite(outputs).all() and torch.isfinite(gradients).all()):
        raise RuntimeError("The NF4 runtime probe produced non-finite outputs or gradients")
    return {
        "device": torch.cuda.get_device_name(0),
        "capability": torch.cuda.get_device_capability(0),
        "torch_cuda_version": torch.version.cuda,
        "bitsandbytes_version": bitsandbytes.__version__,
        "quant_type": "nf4",
        "compute_dtype": "float32",
        "double_quantization": True,
        "has_finite_forward_and_backward": True,
    }


def attach_lora(model: PreTrainedModel, config: TrainingConfig) -> PeftModel:
    """Attach trainable LoRA projections to a frozen language model.

    Args:
        model: Transformers Gemma language model, already prepared when quantized.
        config: Adapter hyperparameters and target projection names.

    Returns:
        The PEFT language model with trainable adapter weights.
    """
    targets = [
        name
        for name, _ in model.named_modules()
        if name.startswith(("model.layers.", "model.language_model.layers."))
        and name.rsplit(".", 1)[-1] in config.target_modules
    ]
    return get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=config.rank,
            lora_alpha=config.alpha,
            lora_dropout=config.dropout,
            target_modules=targets,
            bias="none",
        ),
    )


def load_qlora_model(
    model_config: ModelConfig, config: TrainingConfig, token: str | None
) -> PeftModel:
    """Load a pinned allowed base in NF4 with FP32 compute on one CUDA device.

    Args:
        model_config: Pinned identity of the allowed starting checkpoint.
        config: LoRA hyperparameters.
        token: Hugging Face token for a gated checkpoint.

    Returns:
        Fresh LoRA model prepared for activation checkpointing.
    """
    if model_config.model_id not in ALLOWED_SOLVER_MODEL_IDS or model_config.adapter_id is not None:
        raise ValueError("QLoRA must start from one of the two pinned competition base models")
    check_quantization_runtime()
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float32,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_config.model_id,
        revision=model_config.revision,
        token=token,
        quantization_config=quantization,
        dtype=torch.float32,
        device_map={"": 0},
    )
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        activation_checkpointing_kwargs={"use_reentrant": False},
    )
    adapter = attach_lora(model, config)
    adapter.peft_config["default"].revision = model_config.revision
    return adapter


def load_training_tokenizer(
    model_config: ModelConfig, token: str | None
) -> PreTrainedTokenizerBase:
    """Load the pinned model tokenizer with left padding for validation generation.

    Args:
        model_config: Pinned base checkpoint identity.
        token: Hugging Face token for a gated checkpoint.

    Returns:
        The original tokenizer with a chat template and pad token.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_config.model_id, revision=model_config.revision, token=token
    )
    if not isinstance(tokenizer, PreTrainedTokenizerBase) or tokenizer.pad_token_id is None:
        raise TypeError("QLoRA requires a Transformers tokenizer with a pad token")
    tokenizer.padding_side = "left"
    return tokenizer


def _assistant_loss(
    model: PeftModel, samples: list[TrainingExample], pad_token_id: int
) -> torch.Tensor:
    width = max(len(sample.input_ids) for sample in samples)
    input_rows = [
        sample.input_ids + [pad_token_id] * (width - len(sample.input_ids)) for sample in samples
    ]
    label_rows = [
        sample.labels + [IGNORE_INDEX] * (width - len(sample.labels)) for sample in samples
    ]
    mask_rows = [
        [1] * len(sample.input_ids) + [0] * (width - len(sample.input_ids)) for sample in samples
    ]
    labels = torch.tensor(label_rows, device=model.device)
    target_positions = torch.where(labels[:, 1:].ne(IGNORE_INDEX).any(dim=0))[0]
    logits = model(
        input_ids=torch.tensor(input_rows, device=model.device),
        attention_mask=torch.tensor(mask_rows, device=model.device),
        logits_to_keep=target_positions,
        use_cache=False,
    ).logits
    targets = labels[:, 1:].index_select(1, target_positions)
    return torch.nn.functional.cross_entropy(
        logits.float().flatten(0, 1), targets.flatten(), ignore_index=IGNORE_INDEX, reduction="sum"
    )


def write_training_record(path: Path, record: Mapping[str, object]) -> None:
    """Write an aggregate JSON record atomically within its parent directory.

    Args:
        path: Destination JSON path, replaced atomically if it exists.
        record: Summary values such as counts, runtime properties or metrics.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        staged.write_text(
            json.dumps(dict(record), indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        staged.replace(path)


def _record_sha256(record: object) -> str:
    payload = json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _read_record(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _file_hashes(root: Path, files: list[Path]) -> dict[str, str]:
    return {path.relative_to(root).as_posix(): compute_file_sha256(path) for path in sorted(files)}


def _checkpoint_files(path: Path) -> list[Path]:
    return [
        path / TRAINING_STATE,
        path / TRAINING_METRICS,
        *[item for item in (path / "adapter").iterdir() if item.is_file()],
    ]


def _read_verified_metrics(path: Path, identity_hash: str, epoch: int) -> dict:
    manifest = _read_record(path / CHECKPOINT_MANIFEST)
    if manifest["identity_sha256"] != identity_hash or manifest["epoch"] != epoch:
        raise ValueError(f"Checkpoint identity mismatch for epoch {epoch}")
    if manifest["files"] != _file_hashes(path, _checkpoint_files(path)):
        raise ValueError(f"Training checkpoint checksum mismatch for epoch {epoch}")
    return _read_record(path / TRAINING_METRICS)


def _save_epoch_checkpoint(
    path: Path,
    model: PeftModel,
    optimizer: torch.optim.AdamW,
    scheduler: torch.optim.lr_scheduler.CosineAnnealingLR,
    rng: random.Random,
    metrics: dict,
    identity_hash: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary)
        model.save_pretrained(
            str(staged / "adapter"), safe_serialization=True, save_embedding_layers=False
        )
        torch.save(
            {
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "shuffle_rng": rng.getstate(),
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if model.device.type == "cuda" else [],
            },
            staged / TRAINING_STATE,
        )
        write_training_record(staged / TRAINING_METRICS, metrics)
        write_training_record(
            staged / CHECKPOINT_MANIFEST,
            {
                "identity_sha256": identity_hash,
                "epoch": metrics["epoch"],
                "files": _file_hashes(staged, _checkpoint_files(staged)),
            },
        )
        _read_verified_metrics(staged, identity_hash, metrics["epoch"])
        staged.rename(path)


def _restore_epoch_state(
    path: Path,
    model: PeftModel,
    optimizer: torch.optim.AdamW,
    scheduler: torch.optim.lr_scheduler.CosineAnnealingLR,
    rng: random.Random,
) -> None:
    weights = load_file(path / "adapter" / "adapter_model.safetensors")
    if weights.keys() != get_peft_model_state_dict(model).keys():
        raise ValueError("The restored adapter has different trainable tensor names")
    set_peft_model_state_dict(model, weights)
    state = torch.load(path / TRAINING_STATE, map_location="cpu", weights_only=True)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    rng.setstate(state["shuffle_rng"])
    torch.set_rng_state(state["cpu_rng"])
    if model.device.type == "cuda":
        torch.cuda.set_rng_state_all(state["cuda_rng"])


def _validate_epoch(
    checkpoint: Path,
    model: PeftModel,
    evaluate: Callable[[PeftModel], dict | tuple[dict, pl.DataFrame]],
) -> dict:
    path = checkpoint / "validation"
    checkpoint_hash = compute_file_sha256(checkpoint / CHECKPOINT_MANIFEST)
    if not path.exists():
        model.eval()
        cuda_devices = list(range(torch.cuda.device_count())) if model.device.type == "cuda" else []
        with torch.random.fork_rng(devices=cuda_devices):
            result = evaluate(model)
        metrics, predictions = result if isinstance(result, tuple) else (result, None)
        with TemporaryDirectory(dir=checkpoint) as temporary:
            staged = Path(temporary)
            write_training_record(staged / "metrics.json", metrics)
            if predictions is not None:
                predictions.select("id", "prediction", "is_truncated").write_parquet(
                    staged / VALIDATION_PREDICTIONS
                )
            write_training_record(
                staged / "manifest.json",
                {
                    "checkpoint_sha256": checkpoint_hash,
                    "files": _file_hashes(staged, list(staged.iterdir())),
                },
            )
            staged.rename(path)
    manifest = _read_record(path / "manifest.json")
    files = [item for item in path.iterdir() if item.name != "manifest.json"]
    if manifest["checkpoint_sha256"] != checkpoint_hash or manifest["files"] != _file_hashes(
        path, files
    ):
        raise ValueError(f"Validation checksum mismatch in {checkpoint.name}")
    return _read_record(path / "metrics.json")


def _train_epoch(
    model: PeftModel,
    batches: list[list[TrainingExample]],
    pad_token_id: int,
    config: TrainingConfig,
    optimizer: torch.optim.AdamW,
    scheduler: torch.optim.lr_scheduler.CosineAnnealingLR,
    trainable: list[torch.nn.Parameter],
    checks_path: Path,
    completed_steps: int,
) -> dict:
    model.train()
    epoch_loss, epoch_tokens = 0.0, 0
    first_learning_rate = optimizer.param_groups[0]["lr"]
    accumulation_steps = config.gradient_accumulation_steps
    for start in range(0, len(batches), accumulation_steps):
        update_batches = batches[start : start + accumulation_steps]
        tokens = sum(
            label != IGNORE_INDEX
            for batch in update_batches
            for row in batch
            for label in row.labels
        )
        optimizer.zero_grad(set_to_none=True)
        for batch in update_batches:
            loss = _assistant_loss(model, batch, pad_token_id)
            if not bool(torch.isfinite(loss)):
                write_training_record(
                    checks_path, {"status": "nonfinite_loss", "optimizer_steps": completed_steps}
                )
                raise RuntimeError("QLoRA produced a non-finite assistant loss")
            epoch_loss += loss.item()
            (loss / tokens).backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, config.max_grad_norm)
        if not bool(torch.isfinite(grad_norm)) or not any(
            parameter.grad is not None for parameter in trainable
        ):
            write_training_record(
                checks_path, {"status": "invalid_gradients", "optimizer_steps": completed_steps}
            )
            raise RuntimeError("QLoRA did not produce finite adapter gradients")
        optimizer.step()
        scheduler.step()
        completed_steps += 1
        epoch_tokens += tokens
        if completed_steps == 1:
            write_training_record(checks_path, {"status": "finite", "optimizer_steps": 1})
    optimizer.zero_grad(set_to_none=True)
    write_training_record(checks_path, {"status": "finite", "optimizer_steps": completed_steps})
    return {
        "train_loss": epoch_loss / epoch_tokens,
        "assistant_tokens": epoch_tokens,
        "optimizer_steps": completed_steps,
        "first_learning_rate": first_learning_rate,
        "next_learning_rate": optimizer.param_groups[0]["lr"],
    }


def train_adapter(
    model: PeftModel,
    examples: list[TrainingExample],
    pad_token_id: int,
    config: TrainingConfig,
    run_dir: Path,
    seed: int = 2026,
    evaluate_epoch: Callable[[PeftModel], dict | tuple[dict, pl.DataFrame]] | None = None,
    *,
    identity: Mapping[str, object] | None = None,
    resume: bool = False,
) -> dict:
    """Train a LoRA adapter and keep the epoch with the highest validation accuracy.

    Shuffle training examples deterministically each epoch, accumulate a token-weighted loss, and
    check that losses and gradients remain finite before applying each update. Save the adapter,
    optimizer, scheduler and RNG states before validation. A matching resume restores the latest
    verified epoch and completes its pending validation before the next update. Export the best
    epoch's PEFT adapter, with the earlier epoch winning ties. Without an evaluator export the last
    completed epoch.

    Args:
        model: Fresh PEFT model with only adapter parameters trainable.
        examples: Encoded examples for one format of the matched cohort.
        pad_token_id: ID used for right padding training microbatches.
        config: Optimizer and epoch settings.
        run_dir: Private directory for checks, checkpoints and the final adapter.
        seed: Seed for example order and model dropout.
        evaluate_epoch: Optional evaluator yielding metrics with `accuracy` and optionally private
            canonical prediction rows without problem statements or reference answers.
        identity: Provenance bound to the run, including split, tokenizer and teacher fingerprints.
        resume: Whether to require a matching existing run and restore its saved state.

    Returns:
        A summary with per-epoch metrics and the selected epoch.
    """
    if not examples:
        raise ValueError("Adapter training requires at least one training example")
    checks_path = run_dir / "training_checks.json"
    identity_path = run_dir / "training_identity.json"
    torch.manual_seed(seed)
    rng = random.Random(seed)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config.learning_rate)
    batch_size = config.micro_batch_size
    batches_per_epoch = math.ceil(len(examples) / batch_size)
    steps_per_epoch = math.ceil(batches_per_epoch / config.gradient_accumulation_steps)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps_per_epoch * config.epochs
    )
    adapter_config = model.peft_config["default"]
    if not isinstance(adapter_config, LoraConfig):
        raise TypeError("Checkpoint recovery requires the default LoRA adapter")
    run_identity = {
        "format_version": 1,
        "inputs": None if identity is None else dict(identity),
        "seed": seed,
        "training": asdict(config),
        "base_model": adapter_config.base_model_name_or_path,
        "base_revision": adapter_config.revision,
        "adapter": {
            key: sorted(value) if isinstance(value, set) else value
            for key, value in adapter_config.to_dict().items()
        },
        "base_config_sha256": hashlib.sha256(model.config.to_json_string().encode()).hexdigest(),
        "pad_token_id": pad_token_id,
        "encoded_examples_sha256": _record_sha256([asdict(example) for example in examples]),
        "optimizer": type(optimizer).__name__,
        "scheduler": type(scheduler).__name__,
        "planned_optimizer_steps": steps_per_epoch * config.epochs,
        "trainable_parameters": [
            [name, list(parameter.shape), str(parameter.dtype)]
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ],
        "torch_version": str(torch.__version__),
        "device": str(model.device),
        "cuda_device_count": torch.cuda.device_count() if model.device.type == "cuda" else 0,
        "has_validation": evaluate_epoch is not None,
    }
    identity_hash = _record_sha256(run_identity)
    checkpoint_root = run_dir / "checkpoints"
    epochs = []
    completed_epoch, completed_steps = 0, 0
    if resume:
        if _record_sha256(_read_record(identity_path)) != identity_hash:
            raise ValueError("Training run identity does not match the requested resume")
        checkpoints = list(checkpoint_root.glob("epoch-*"))
        completed_epoch = len(checkpoints) - 1
        expected = [checkpoint_root / f"epoch-{epoch}" for epoch in range(completed_epoch + 1)]
        if (
            completed_epoch < 0
            or completed_epoch > config.epochs
            or set(checkpoints) != set(expected)
        ):
            raise ValueError("Training checkpoint history is missing or has an unexpected epoch")
        history = [
            _read_verified_metrics(path, identity_hash, epoch)
            for epoch, path in enumerate(expected)
        ]
        _restore_epoch_state(expected[-1], model, optimizer, scheduler, rng)
        completed_steps = history[-1]["optimizer_steps"]
        logger.info(
            "Restored epoch %d after %d optimizer updates", completed_epoch, completed_steps
        )
        write_training_record(
            checks_path,
            {"status": "restored", "epoch": completed_epoch, "optimizer_steps": completed_steps},
        )
        for path, metrics in zip(expected[1:], history[1:]):
            if evaluate_epoch is not None:
                if path != expected[-1] and not (path / "validation").is_dir():
                    raise ValueError(f"Earlier checkpoint {path.name} lacks its validation record")
                metrics["evaluation"] = _validate_epoch(path, model, evaluate_epoch)
            epochs.append(metrics)
    else:
        run_dir.mkdir(parents=True)
        write_training_record(identity_path, run_identity)
        _save_epoch_checkpoint(
            checkpoint_root / "epoch-0",
            model,
            optimizer,
            scheduler,
            rng,
            {"epoch": 0, "optimizer_steps": 0},
            identity_hash,
        )
        write_training_record(checks_path, {"status": "started", "optimizer_steps": 0})
    for epoch in range(completed_epoch + 1, config.epochs + 1):
        indices = rng.sample(range(len(examples)), len(examples))
        batches = [
            [examples[i] for i in indices[start : start + batch_size]]
            for start in range(0, len(indices), batch_size)
        ]
        started = time.perf_counter()
        if model.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(model.device)
        metrics = _train_epoch(
            model,
            batches,
            pad_token_id,
            config,
            optimizer,
            scheduler,
            trainable,
            checks_path,
            completed_steps,
        )
        completed_steps = metrics["optimizer_steps"]
        metrics.update(epoch=epoch, elapsed_seconds=round(time.perf_counter() - started, 3))
        if model.device.type == "cuda":
            metrics["peak_training_memory_gib"] = round(
                torch.cuda.max_memory_allocated(model.device) / 2**30, 2
            )
        checkpoint = checkpoint_root / f"epoch-{epoch}"
        _save_epoch_checkpoint(checkpoint, model, optimizer, scheduler, rng, metrics, identity_hash)
        logger.info("Saved epoch %d after %d optimizer updates", epoch, completed_steps)
        if evaluate_epoch is not None:
            metrics["evaluation"] = _validate_epoch(checkpoint, model, evaluate_epoch)
        epochs.append(metrics)
    best_epoch = (
        max(epochs, key=lambda metrics: metrics["evaluation"]["accuracy"])["epoch"]
        if evaluate_epoch is not None
        else config.epochs
    )
    adapter = run_dir / "adapter"
    selected = checkpoint_root / f"epoch-{best_epoch}" / "adapter"
    if not adapter.exists():
        with TemporaryDirectory(dir=run_dir) as temporary:
            staged = Path(temporary) / "adapter"
            shutil.copytree(selected, staged)
            staged.rename(adapter)
    if _file_hashes(adapter, list(adapter.iterdir())) != _file_hashes(
        selected, list(selected.iterdir())
    ):
        raise ValueError("Exported adapter checksum does not match the selected epoch")
    summary = {"best_epoch": best_epoch, "epochs": epochs}
    write_training_record(run_dir / "training_summary.json", summary)
    write_training_record(checks_path, {"status": "complete", "optimizer_steps": completed_steps})
    return summary
