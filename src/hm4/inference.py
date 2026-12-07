import copy
import hashlib
import json
import logging
import time
from collections.abc import Callable, Generator, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)
from transformers.generation import GenerationConfig as TransformersGenerationConfig
from transformers.generation import GenerationMixin

from hm4.config import GenerationConfig, ModelConfig, RuntimeConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Completion:
    """One generated continuation of a prompt.

    Attributes:
        text: Decoded text before the first stop token, without special tokens.
        prompt_tokens: Prompt length in tokens, including the chat template.
        generated_tokens: Generated tokens up to and including the first stop token.
        is_truncated: Whether generation hit the token budget without a stop token.
    """

    text: str
    prompt_tokens: int
    generated_tokens: int
    is_truncated: bool


@dataclass(frozen=True)
class CompletionBatch:
    """One scheduled batch, with results and resource counters.

    Attributes:
        indices: Positions of the input prompts in this batch.
        completions: Samples for each input position in batch order.
        elapsed_seconds: Generation time, including any OOM retries.
        oom_splits: Number of failed batches split for recovery.
        peak_gpu_memory_gib: Per-device peak allocation through this batch.
        is_resumed: Whether the batch was restored from a checkpoint.
    """

    indices: list[int]
    completions: list[list[Completion]]
    elapsed_seconds: float
    oom_splits: int
    peak_gpu_memory_gib: list[float]
    is_resumed: bool = False


def load_language_model(
    model_config: ModelConfig, runtime_config: RuntimeConfig, token: str | None = None
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load a pinned checkpoint, its tokenizer and an optional LoRA adapter for inference.

    An adapter is merged into the base weights, so every model is served by the same code path.

    Args:
        model_config: Checkpoint and adapter identity.
        runtime_config: Precision and device placement.
        token: Hugging Face token for gated repositories.

    Returns:
        The model in evaluation mode and its tokenizer with left padding.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_config.model_id, revision=model_config.revision, token=token
    )
    if not isinstance(tokenizer, PreTrainedTokenizerBase):
        raise TypeError(f"No tokenizer could be loaded for {model_config.model_id}")
    tokenizer.padding_side = "left"
    model_options = {}
    if runtime_config.quantization == "nf4":
        if not torch.cuda.is_available():
            raise RuntimeError("The NF4 experiment requires a compatible CUDA runtime")
        model_options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float32,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(
        model_config.model_id,
        revision=model_config.revision,
        dtype=getattr(torch, runtime_config.dtype),
        device_map=runtime_config.device_map,
        token=token,
        **model_options,
    )
    if model_config.adapter_id is not None:
        model = PeftModel.from_pretrained(
            model, model_config.adapter_id, revision=model_config.adapter_revision, token=token
        ).merge_and_unload()
    if not isinstance(model, PreTrainedModel):
        raise TypeError(f"{model_config.model_id} did not load as a Transformers model")
    model.eval()
    return model, tokenizer


def render_chat_prompts(
    tokenizer: PreTrainedTokenizerBase, conversations: list[list[dict[str, str]]]
) -> list[str]:
    """Apply the chat template with a generation prompt to every conversation.

    Args:
        tokenizer: Tokenizer with a chat template.
        conversations: Chat messages per prompt.

    Returns:
        Prompt strings that already contain the beginning-of-sequence token.
    """
    return [
        str(tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True))
        for conversation in conversations
    ]


def build_generation_settings(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    generation_config: GenerationConfig,
) -> TransformersGenerationConfig:
    """Override every decoding default of the checkpoint with the experiment settings.

    Stop tokens are kept from the checkpoint. Sampling flags always come from the experiment,
    because checkpoints ship different defaults, and they are cleared for greedy decoding. The
    cache is dynamic and automatic compilation is disabled, because the static cache requested by
    Gemma 3 checkpoints recompiles for every new batch shape.

    Args:
        model: Loaded causal language model.
        tokenizer: Tokenizer of the model.
        generation_config: Experiment decoding settings.

    Returns:
        The effective Transformers generation configuration.
    """
    is_sampling = generation_config.do_sample
    settings = copy.deepcopy(model.generation_config)
    settings.update(
        max_new_tokens=generation_config.max_new_tokens,
        do_sample=is_sampling,
        temperature=generation_config.temperature if is_sampling else None,
        top_p=generation_config.top_p if is_sampling else None,
        top_k=generation_config.top_k if is_sampling else None,
        num_return_sequences=generation_config.num_samples,
        pad_token_id=tokenizer.pad_token_id,
        cache_implementation="dynamic",
        disable_compile=True,
    )
    return settings


def collect_stop_token_ids(settings: TransformersGenerationConfig) -> set[int]:
    """Return the token IDs that end a completion.

    Args:
        settings: Effective generation configuration.

    Returns:
        The set of end-of-sequence and end-of-turn token IDs.
    """
    stop_ids = settings.eos_token_id
    return set(stop_ids) if isinstance(stop_ids, list) else {stop_ids}


def generate_completions(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: list[str],
    settings: TransformersGenerationConfig,
    batch_size: int,
) -> list[list[Completion]]:
    """Generate completions for rendered prompts in batches sorted by prompt length.

    Prompts are sorted longest first, so memory problems appear in the first batch, and the
    results are restored to the input order. Every completion is cut at its first stop token.
    A `TypeError` is raised for a model without a generation head.

    Args:
        model: Loaded causal language model.
        tokenizer: Tokenizer with left padding.
        prompts: Rendered prompt strings.
        settings: Effective generation configuration from `build_generation_settings`.
        batch_size: Prompts per batch.

    Returns:
        One list per prompt with `num_return_sequences` completions in sample order.
    """
    completions: list[list[Completion]] = [[] for _ in prompts]
    for batch in generate_completion_batches(model, tokenizer, prompts, settings, batch_size):
        for index, samples in zip(batch.indices, batch.completions, strict=True):
            completions[index] = samples
    return completions


def _plan_batches(
    prompt_lengths: list[int],
    batch_size: int,
    max_batch_tokens: int | None,
    max_new_tokens: int,
    sample_count: int,
) -> Iterator[list[int]]:
    order = sorted(range(len(prompt_lengths)), key=lambda index: -prompt_lengths[index])
    start = 0
    while start < len(order):
        capacity = batch_size
        if max_batch_tokens is not None:
            positions = (prompt_lengths[order[start]] + max_new_tokens) * sample_count
            capacity = min(capacity, max_batch_tokens // positions)
            if capacity < 1:
                raise ValueError(f"A single prompt and its samples need {positions} positions")
        yield order[start : start + capacity]
        start += capacity


def _generate_batch(
    generate: Callable[..., torch.Tensor],
    device: torch.device,
    tokenizer: PreTrainedTokenizerBase,
    prompts: list[str],
    lengths: list[int],
    indices: list[int],
    settings: TransformersGenerationConfig,
    sample_count: int,
    seed: int | None,
) -> list[list[Completion]]:
    encoded = tokenizer(
        [prompts[index] for index in indices],
        return_tensors="pt",
        padding=True,
        add_special_tokens=False,
    ).to(device)
    if seed is not None:
        torch.manual_seed(seed + indices[0])
    with torch.inference_mode():
        output_ids = generate(**encoded, generation_config=settings)
    continuations = output_ids[:, encoded["input_ids"].shape[1] :].tolist()
    stop_ids = collect_stop_token_ids(settings)
    stop_positions = [
        next((position for position, token_id in enumerate(ids) if token_id in stop_ids), None)
        for ids in continuations
    ]
    texts = tokenizer.batch_decode(
        [ids if stop is None else ids[:stop] for ids, stop in zip(continuations, stop_positions)],
        skip_special_tokens=True,
    )
    if len(texts) != len(indices) * sample_count:
        raise RuntimeError("Generation returned an unexpected number of samples")
    completions: list[list[Completion]] = [[] for _ in indices]
    for row, (ids, stop, text) in enumerate(zip(continuations, stop_positions, texts)):
        group = row // sample_count
        completions[group].append(
            Completion(
                text, lengths[indices[group]], len(ids) if stop is None else stop + 1, stop is None
            )
        )
    return completions


def _generate_with_oom_recovery(
    run_batch: Callable[[list[int]], list[list[Completion]]], indices: list[int], splits: int
) -> tuple[list[list[Completion]], int]:
    try:
        return run_batch(indices), 0
    except torch.cuda.OutOfMemoryError:
        if splits == 0 or len(indices) == 1:
            raise
    torch.cuda.empty_cache()
    middle = len(indices) // 2
    logger.warning("CUDA OOM for %d prompts, retrying with smaller batches", len(indices))
    left, left_splits = _generate_with_oom_recovery(run_batch, indices[:middle], splits - 1)
    right, right_splits = _generate_with_oom_recovery(run_batch, indices[middle:], splits - 1)
    return left + right, left_splits + right_splits + 1


def _batch_sha256(payload: dict[str, object]) -> str:
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(serialized.encode()).hexdigest()


def generate_completion_batches(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: list[str],
    settings: TransformersGenerationConfig,
    batch_size: int,
    *,
    max_batch_tokens: int | None = None,
    oom_max_splits: int = 0,
    seed: int | None = None,
    checkpoint_dir: Path | None = None,
) -> Generator[CompletionBatch, None, None]:
    """Generate in length order and persist complete logical batches when configured.

    Args:
        model: Loaded generation model.
        tokenizer: Tokenizer with left padding.
        prompts: Rendered prompt strings in original order.
        settings: Effective generation configuration.
        batch_size: Maximum prompts per batch.
        max_batch_tokens: Limit padded prompt and output positions across samples.
        oom_max_splits: Maximum number of halvings when a batch raises CUDA OOM.
        seed: Seed for each generated batch, derived from its first prompt position.
        checkpoint_dir: Existing checkpoint directory for this exact run identity.

    Yields:
        Completed or restored batches with input indices and elapsed time.
    """
    if not isinstance(model, GenerationMixin):
        raise TypeError(f"{type(model).__name__} cannot generate text")
    input_ids = tokenizer(prompts, add_special_tokens=False).input_ids
    lengths = [len(ids) for ids in input_ids]
    plan_sha256 = (
        None
        if checkpoint_dir is None
        else _batch_sha256(
            {
                "prompts": prompts,
                "input_ids": input_ids,
                "generation": settings.to_dict(),
                "batch_size": batch_size,
                "max_batch_tokens": max_batch_tokens,
                "oom_max_splits": oom_max_splits,
                "seed": seed,
            }
        )
    )
    sample_count = settings.num_return_sequences or 1
    batches = _plan_batches(
        lengths, batch_size, max_batch_tokens, settings.max_new_tokens, sample_count
    )

    def run_batch(indices: list[int]) -> list[list[Completion]]:
        return _generate_batch(
            model.generate,
            model.device,
            tokenizer,
            prompts,
            lengths,
            indices,
            settings,
            sample_count,
            seed,
        )

    completed = 0
    for number, indices in enumerate(batches):
        path = None if checkpoint_dir is None else checkpoint_dir / f"batch_{number:05d}.json"
        if path is not None and path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved.pop("sha256") != _batch_sha256(saved):
                raise ValueError(f"Checkpoint checksum differs: {path.name}")
            if saved["plan_sha256"] != plan_sha256:
                raise ValueError(f"Checkpoint generation inputs differ: {path.name}")
            results = [
                [Completion(**sample) for sample in samples] for samples in saved["completions"]
            ]
            if (
                saved["indices"] != indices
                or len(results) != len(indices)
                or any(len(samples) != sample_count for samples in results)
            ):
                raise ValueError(f"Checkpoint batch plan differs: {path.name}")
            batch = CompletionBatch(
                indices,
                results,
                saved["elapsed_seconds"],
                saved["oom_splits"],
                saved["peak_gpu_memory_gib"],
                is_resumed=True,
            )
        else:
            started = time.perf_counter()
            results, retries = _generate_with_oom_recovery(run_batch, indices, oom_max_splits)
            batch = CompletionBatch(
                indices,
                results,
                time.perf_counter() - started,
                retries,
                [
                    round(torch.cuda.max_memory_allocated(device) / 2**30, 2)
                    for device in range(torch.cuda.device_count())
                ],
            )
            if path is not None:
                temporary = path.with_suffix(".tmp")
                payload = asdict(batch) | {"plan_sha256": plan_sha256}
                temporary.write_text(
                    json.dumps(payload | {"sha256": _batch_sha256(payload)}, ensure_ascii=False),
                    encoding="utf-8",
                )
                temporary.replace(path)
        completed += len(indices)
        logger.info("Completed %d of %d prompts", completed, len(prompts))
        yield batch


def has_finite_logits(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, prompts: list[str]
) -> bool:
    """Check that next-token logits are finite in one cache-free forward pass.

    Args:
        model: Loaded causal language model.
        tokenizer: Tokenizer with left padding.
        prompts: Rendered prompt strings, typically the first batch of a run.

    Returns:
        Whether every final-position logit is finite.
    """
    encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(
        model.device
    )
    with torch.inference_mode():
        logits = model(**encoded, logits_to_keep=1, use_cache=False).logits
    return bool(torch.isfinite(logits).all())
