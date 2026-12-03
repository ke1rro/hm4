import polars as pl
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    Gemma3ForCausalLM,
    Gemma3TextConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    PreTrainedTokenizerFast,
)

from hm4.config import GenerationConfig, ModelConfig, PromptConfig
from hm4.inference import (
    build_generation_settings,
    collect_stop_token_ids,
    generate_completions,
    has_finite_logits,
    render_chat_prompts,
)
from hm4.pipeline import predict_problems

SPECIAL_TOKENS = ["<pad>", "<eos>", "<bos>", "<unk>", "<start_of_turn>", "<end_of_turn>"]
WORDS = ["user", "model", "Задача", "Відповідь", ":", "+", "=", "1", "2", "3", "4", "5"]
CHAT_TEMPLATE = (
    "{{ bos_token }}{% for message in messages %}<start_of_turn>{{ message['role'] }}\n"
    "{{ message['content'] }}<end_of_turn>\n{% endfor %}"
    "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}"
)


@pytest.fixture(scope="module")
def tiny_model() -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Build a random tiny Gemma 3 model and word-level tokenizer without downloads."""
    vocabulary = {token: index for index, token in enumerate(SPECIAL_TOKENS + WORDS)}
    backend = Tokenizer(WordLevel(vocabulary, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<pad>",
        unk_token="<unk>",
        additional_special_tokens=["<start_of_turn>", "<end_of_turn>"],
        padding_side="left",
    )
    tokenizer.chat_template = CHAT_TEMPLATE
    torch.manual_seed(2026)
    configuration = Gemma3TextConfig(
        vocab_size=len(vocabulary),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        max_position_embeddings=256,
        sliding_window=16,
        pad_token_id=vocabulary["<pad>"],
        bos_token_id=vocabulary["<bos>"],
        eos_token_id=[vocabulary["<eos>"], vocabulary["<end_of_turn>"]],
    )
    return Gemma3ForCausalLM(configuration).eval(), tokenizer


def render_prompts(tokenizer: PreTrainedTokenizerBase, statements: list[str]) -> list[str]:
    """Render single-turn prompts for toy statements."""
    return render_chat_prompts(
        tokenizer, [[{"role": "user", "content": statement}] for statement in statements]
    )


def test_generate_completions_keeps_input_order_and_sample_count(
    tiny_model: tuple[PreTrainedModel, PreTrainedTokenizerBase],
) -> None:
    """Restore input order after length sorting and return every sample of every prompt."""
    model, tokenizer = tiny_model
    prompts = render_prompts(tokenizer, ["1 + 1", "Задача : 2 + 3 + 4 + 5 = ?", "4", "1 + 2 + 3"])
    generation = GenerationConfig(
        name="sampling", max_new_tokens=6, do_sample=True, temperature=0.7, num_samples=3
    )
    settings = build_generation_settings(model, tokenizer, generation)
    assert collect_stop_token_ids(settings) == {1, 5}
    completions = generate_completions(model, tokenizer, prompts, settings, batch_size=3)
    prompt_lengths = [len(ids) for ids in tokenizer(prompts, add_special_tokens=False).input_ids]
    assert [len(samples) for samples in completions] == [3, 3, 3, 3]
    for samples, prompt_length in zip(completions, prompt_lengths):
        for completion in samples:
            assert completion.prompt_tokens == prompt_length
            assert 1 <= completion.generated_tokens <= 6
            assert not completion.is_truncated or completion.generated_tokens == 6


def test_generate_completions_cuts_at_the_first_stop_token(
    tiny_model: tuple[PreTrainedModel, PreTrainedTokenizerBase],
) -> None:
    """Count a stop token as generated and mark completions without one as truncated."""
    model, tokenizer = tiny_model
    prompts = render_prompts(tokenizer, ["1 + 1", "2 + 3 + 4"])
    settings = build_generation_settings(
        model, tokenizer, GenerationConfig(name="greedy", max_new_tokens=5)
    )
    settings.eos_token_id = list(range(len(tokenizer)))
    stopped = generate_completions(model, tokenizer, prompts, settings, batch_size=2)
    assert [
        (sample.text, sample.generated_tokens, sample.is_truncated) for [sample] in stopped
    ] == [
        ("", 1, False),
        ("", 1, False),
    ]
    settings.eos_token_id = [1]
    settings.suppress_tokens = [1]
    truncated = generate_completions(model, tokenizer, prompts, settings, batch_size=2)
    assert all(sample.is_truncated and sample.generated_tokens == 5 for [sample] in truncated)


def test_has_finite_logits_on_padded_batch(
    tiny_model: tuple[PreTrainedModel, PreTrainedTokenizerBase],
) -> None:
    """Run the finite-logit probe on prompts of different lengths."""
    model, tokenizer = tiny_model
    assert has_finite_logits(model, tokenizer, render_prompts(tokenizer, ["1", "1 + 2 + 3 + 4"]))


def test_predict_problems_returns_one_row_per_completion(
    tiny_model: tuple[PreTrainedModel, PreTrainedTokenizerBase],
) -> None:
    """Produce the completion table and refuse models outside the competition allowlist."""
    model, tokenizer = tiny_model
    problems = pl.DataFrame(
        {
            "id": ["v1", "v2"],
            "skill": ["A", "B"],
            "skill_title": ["Перша", "Друга"],
            "statement": ["1 + 2", "3 + 4"],
            "answer": ["3", "7"],
        }
    )
    pool = pl.DataFrame(
        {
            "id": ["t1", "t2"],
            "skill": ["A", "B"],
            "statement": ["1 + 1", "2 + 2"],
            "answer": ["2", "4"],
        }
    )
    model_config = ModelConfig(name="gemma", model_id="google/gemma-3-4b-it", revision="toy")
    prompt = PromptConfig(name="few", template="{examples}\nЗадача : {statement}", example_count=1)
    generation = GenerationConfig(name="greedy", max_new_tokens=4)
    predictions, statistics = predict_problems(
        problems, pool, model, tokenizer, model_config, prompt, generation, 2, 2026
    )
    assert predictions["id"].to_list() == ["v1", "v2"]
    assert predictions.columns == [
        "id",
        "sample_index",
        "prompt",
        "generation",
        "raw_answer",
        "prediction",
        "tool_expression",
        "tool_status",
        "prompt_tokens",
        "generated_tokens",
        "is_truncated",
    ]
    assert "1 + 1" in predictions["prompt"][0] and "7" not in predictions["prompt"][1]
    assert statistics["completions"] == 2
    assert statistics["effective_generation_settings"]["max_new_tokens"] == 4
    other_model = ModelConfig(name="qwen", model_id="Qwen/Qwen3-4B", revision="toy")
    with pytest.raises(ValueError, match="not an allowed solver model"):
        predict_problems(problems, pool, model, tokenizer, other_model, prompt, generation, 2, 2026)
