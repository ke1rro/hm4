import copy
import logging
from dataclasses import dataclass

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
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
    model = AutoModelForCausalLM.from_pretrained(
        model_config.model_id,
        revision=model_config.revision,
        dtype=getattr(torch, runtime_config.dtype),
        device_map=runtime_config.device_map,
        token=token,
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
    if not isinstance(model, GenerationMixin):
        raise TypeError(f"{type(model).__name__} cannot generate text")
    prompt_lengths = [len(ids) for ids in tokenizer(prompts, add_special_tokens=False).input_ids]
    order = sorted(range(len(prompts)), key=lambda index: -prompt_lengths[index])
    stop_ids = collect_stop_token_ids(settings)
    sample_count = settings.num_return_sequences or 1
    completions: list[list[Completion]] = [[] for _ in prompts]
    for batch_start in range(0, len(order), batch_size):
        batch_indices = order[batch_start : batch_start + batch_size]
        encoded = tokenizer(
            [prompts[index] for index in batch_indices],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(model.device)
        with torch.inference_mode():
            output_ids = model.generate(**encoded, generation_config=settings)
        generated_ids = output_ids[:, encoded["input_ids"].shape[1] :].tolist()
        stop_positions = [
            next((position for position, token_id in enumerate(ids) if token_id in stop_ids), None)
            for ids in generated_ids
        ]
        texts = tokenizer.batch_decode(
            [
                ids if position is None else ids[:position]
                for ids, position in zip(generated_ids, stop_positions)
            ],
            skip_special_tokens=True,
        )
        for row, (token_ids, stop_position, text) in enumerate(
            zip(generated_ids, stop_positions, texts)
        ):
            prompt_index = batch_indices[row // sample_count]
            completions[prompt_index].append(
                Completion(
                    text=text,
                    prompt_tokens=prompt_lengths[prompt_index],
                    generated_tokens=len(token_ids) if stop_position is None else stop_position + 1,
                    is_truncated=stop_position is None,
                )
            )
        logger.info("Generated %d of %d prompts", batch_start + len(batch_indices), len(prompts))
    return completions


def has_finite_logits(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, prompts: list[str]
) -> bool:
    """Check that one forward pass over the given prompts produces only finite logits.

    Args:
        model: Loaded causal language model.
        tokenizer: Tokenizer with left padding.
        prompts: Rendered prompt strings, typically the first batch of a run.

    Returns:
        Whether every logit is finite.
    """
    encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(
        model.device
    )
    with torch.inference_mode():
        logits = model(**encoded).logits
    return bool(torch.isfinite(logits).all())
