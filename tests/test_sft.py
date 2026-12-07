from dataclasses import replace
from pathlib import Path

import polars as pl
import pytest
import torch
from peft import PeftModel
from safetensors.torch import load_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    Gemma3Config,
    Gemma3ForCausalLM,
    Gemma3ForConditionalGeneration,
    Gemma3TextConfig,
    PreTrainedTokenizerFast,
    SiglipVisionConfig,
)

from hm4.config import PromptConfig, load_config
from hm4.sft import (
    TrainingConfig,
    TrainingExample,
    attach_lora,
    check_quantization_runtime,
    prepare_training_cohort,
    train_adapter,
)


@pytest.fixture
def tokenizer() -> PreTrainedTokenizerFast:
    """Build a toy tokenizer with the Gemma user and assistant turn structure."""
    tokens = ["<pad>", "<unk>", "<bos>", "<start_of_turn>", "<end_of_turn>"]
    words = [
        "user",
        "model",
        "Відповідь",
        "Додаємо",
        "Вираз",
        "Скільки",
        "буде",
        "+",
        ":",
        "2",
        "4",
    ]
    backend = Tokenizer(WordLevel(dict(zip(tokens + words, range(16))), unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<bos>",
        eos_token="<end_of_turn>",
        pad_token="<pad>",
        unk_token="<unk>",
        extra_special_tokens=["<start_of_turn>"],
    )
    tokenizer.chat_template = (
        "{{ bos_token }}{% for message in messages %}<start_of_turn>"
        "{{ 'model' if message.role == 'assistant' else message.role }}\n"
        "{{ message.content }}<end_of_turn>\n{% endfor %}"
        "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}"
    )
    return tokenizer


@pytest.fixture
def training_rows() -> pl.DataFrame:
    """Provide independent toy rows in official prompt schema."""
    return pl.DataFrame(
        {
            "id": ["toy-a", "toy-b", "toy-c"],
            "skill": ["N-ADD-MULTI"] * 3,
            "skill_title": ["Додавання"] * 3,
            "statement": ["2 + 2", "Скільки буде 2 + 2", "2 + 2"],
            "answer": ["4"] * 3,
        }
    )


@pytest.fixture
def teacher_targets() -> pl.DataFrame:
    """Provide a matched subset and a row with answer-only supervision."""
    return pl.DataFrame(
        {
            "id": ["toy-a", "toy-b", "toy-c"],
            "target_answer": ["Відповідь: 4"] * 3,
            "target_reasoning": ["Додаємо 2 + 2\nВідповідь: 4"] * 2 + [None],
            "target_expression": ["Вираз: 2 + 2\nВідповідь: 4"] * 2 + [None],
        }
    )


def test_training_cohort_shares_p02_prefix_and_masks_only_assistant(
    tokenizer: PreTrainedTokenizerFast,
    training_rows: pl.DataFrame,
    teacher_targets: pl.DataFrame,
) -> None:
    """Keep identical matched P02 user turns and train on assistant content plus turn end."""
    prompt = load_config(PromptConfig, "cot")
    cohort = prepare_training_cohort(
        tokenizer,
        training_rows,
        teacher_targets,
        ["answer", "reasoning", "expression"],
        prompt,
        100,
    )

    assert cohort.ids == ["toy-a", "toy-b"]
    expected_supervised = {
        "answer": [7, 13, 15, 4],
        "reasoning": [8, 14, 12, 14, 7, 13, 15, 4],
        "expression": [9, 13, 14, 12, 14, 7, 13, 15, 4],
    }
    prefixes = []
    for variant, samples in cohort.examples.items():
        example = samples[0]
        start = example.labels.index(expected_supervised[variant][0])
        assert example.labels[:start] == [-100] * start
        assert example.labels[start:] == expected_supervised[variant]
        assert example.input_ids[start:] == expected_supervised[variant]
        prefixes.append(example.input_ids[:start])
    assert prefixes[0] == prefixes[1] == prefixes[2]
    assert prefixes[0][-2:] == [3, 6]


def test_training_cohort_excludes_oversize_rows_for_every_arm(
    tokenizer: PreTrainedTokenizerFast,
    training_rows: pl.DataFrame,
    teacher_targets: pl.DataFrame,
) -> None:
    """Exclude a matched row for every arm when its longest format exceeds the budget."""
    prompt = PromptConfig(name="toy", template="{statement}")
    cohort = prepare_training_cohort(
        tokenizer, training_rows, teacher_targets, ["answer", "reasoning", "expression"], prompt, 18
    )
    assert cohort.ids == ["toy-a"]
    assert cohort.overlength_rows == 1


def test_training_cohort_rejects_teacher_ids_outside_train(
    tokenizer: PreTrainedTokenizerFast,
    training_rows: pl.DataFrame,
    teacher_targets: pl.DataFrame,
) -> None:
    """Stop before tokenization if an input target belongs outside the training partition."""
    unsafe_targets = teacher_targets.with_columns(
        pl.col("id").replace("toy-b", "validation-example")
    )
    with pytest.raises(ValueError, match="outside the training partition"):
        prepare_training_cohort(
            tokenizer,
            training_rows,
            unsafe_targets,
            ["answer"],
            PromptConfig("toy", "{statement}"),
            80,
        )


def test_training_cohort_rejects_incorrect_teacher_expression(
    tokenizer: PreTrainedTokenizerFast,
    training_rows: pl.DataFrame,
    teacher_targets: pl.DataFrame,
) -> None:
    """Refuse a target expression whose computed answer disagrees with the reference."""
    incorrect_targets = teacher_targets.with_columns(
        pl.col("target_expression").str.replace("2 + 2", "4 + 2", literal=True)
    )
    with pytest.raises(ValueError, match="expression target"):
        prepare_training_cohort(
            tokenizer,
            training_rows,
            incorrect_targets,
            ["expression"],
            PromptConfig("toy", "{statement}"),
            80,
        )


def test_quantization_gate_stops_before_importing_cuda_backend_without_gpu() -> None:
    """Give a direct hardware error on a CPU-only runtime."""
    if torch.cuda.is_available():
        pytest.skip("CPU-only assertion")
    with pytest.raises(RuntimeError, match="CUDA"):
        check_quantization_runtime()


def test_train_adapter_accumulates_and_exports_a_reloadable_checkpoint(
    tokenizer: PreTrainedTokenizerFast, training_rows: pl.DataFrame, tmp_path: Path
) -> None:
    """Train only LoRA weights and preserve the adapter from the best evaluated epoch."""
    torch.manual_seed(2026)
    base_config = Gemma3TextConfig(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=128,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=4,
    )
    base_model = Gemma3ForCausalLM(base_config)
    base_path = tmp_path / "base"
    base_model.save_pretrained(base_path)
    config = TrainingConfig(
        epochs=2,
        micro_batch_size=1,
        gradient_accumulation_steps=2,
        learning_rate=0.001,
        rank=2,
        alpha=4,
        target_modules=("q_proj", "v_proj"),
    )
    cohort = prepare_training_cohort(
        tokenizer, training_rows, None, ["answer"], PromptConfig("toy", "{statement}"), 24
    )
    model = attach_lora(Gemma3ForCausalLM.from_pretrained(base_path), config)
    exemplar = torch.tensor([cohort.examples["answer"][0].input_ids])
    base_model.eval()
    with torch.inference_mode():
        base_logits = base_model(input_ids=exemplar).logits
    snapshots = []

    def evaluate_epoch(candidate: PeftModel) -> dict:
        with torch.inference_mode():
            snapshots.append(candidate(input_ids=exemplar).logits)
        return {"accuracy": 1.0 if len(snapshots) == 1 else 0.0}

    run_dir = tmp_path / "training"
    result = train_adapter(
        model,
        cohort.examples["answer"],
        tokenizer.pad_token_id,
        config,
        run_dir,
        2026,
        evaluate_epoch,
    )

    assert result["best_epoch"] == 1
    assert [epoch["optimizer_steps"] for epoch in result["epochs"]] == [2, 4]
    assert [epoch["assistant_tokens"] for epoch in result["epochs"]] == [12, 12]
    assert (run_dir / "checkpoints" / "epoch-2" / "adapter" / "adapter_model.safetensors").is_file()
    assert (run_dir / "training_checks.json").is_file()
    assert (run_dir / "training_summary.json").is_file()
    assert not torch.allclose(snapshots[0], base_logits)
    with model.disable_adapter(), torch.inference_mode():
        torch.testing.assert_close(model(input_ids=exemplar).logits, base_logits)
    restored = PeftModel.from_pretrained(
        Gemma3ForCausalLM.from_pretrained(base_path), run_dir / "adapter"
    ).eval()
    with torch.inference_mode():
        torch.testing.assert_close(
            restored.get_base_model()(input_ids=exemplar).logits, snapshots[0]
        )
        merged = restored.merge_and_unload().eval()
        torch.testing.assert_close(merged(input_ids=exemplar).logits, snapshots[0])


def test_training_config_disallows_zero_gradient_accumulation() -> None:
    """Fail before entering the training loop for an invalid optimizer update budget."""
    with pytest.raises(ValueError, match="gradient_accumulation_steps"):
        replace(TrainingConfig(), gradient_accumulation_steps=0)


def test_lora_keeps_vision_frozen_on_a_multimodal_gemma_checkpoint() -> None:
    """Attach adapters to text projections only when the checkpoint also has a vision tower."""
    text_config = Gemma3TextConfig(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
    )
    vision_config = SiglipVisionConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        image_size=8,
        patch_size=2,
    )
    config = Gemma3Config(
        text_config=text_config, vision_config=vision_config, mm_tokens_per_image=4
    )
    model = attach_lora(
        Gemma3ForConditionalGeneration(config), TrainingConfig(rank=2, target_modules=("q_proj",))
    )
    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    assert trainable
    assert all(".language_model." in name and ".q_proj.lora_" in name for name in trainable)


def test_train_adapter_recovers_pending_validation_and_exact_cpu_updates(tmp_path: Path) -> None:
    """Resume from verified adapter, optimizer, schedule, dropout and shuffle state."""
    torch.manual_seed(2026)
    base = Gemma3ForCausalLM(
        Gemma3TextConfig(
            vocab_size=16,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            max_position_embeddings=32,
        )
    )
    base_path = tmp_path / "base"
    base.save_pretrained(base_path)
    config = TrainingConfig(
        epochs=2,
        gradient_accumulation_steps=2,
        rank=2,
        alpha=4,
        dropout=0.25,
        target_modules=("q_proj", "v_proj"),
    )
    examples = [
        TrainingExample([1, 2, 3, 4], [-100, -100, 3, 4]),
        TrainingExample([1, 2, 7, 8, 9], [-100, -100, 7, 8, 9]),
        TrainingExample([1, 6, 5, 4], [-100, -100, 5, 4]),
        TrainingExample([1, 2, 7, 6], [-100, -100, 7, 6]),
        TrainingExample([1, 2, 5, 9, 4], [-100, -100, 5, 9, 4]),
    ]
    identity = {"run_id": "toy", "split_sha256": "fixed-train-validation"}
    predictions = pl.DataFrame({"id": ["toy"], "prediction": ["4"], "is_truncated": [False]})

    def new_adapter() -> PeftModel:
        torch.manual_seed(43)
        return attach_lora(Gemma3ForCausalLM.from_pretrained(base_path), config)

    def interrupt(_candidate: PeftModel) -> dict:
        raise RuntimeError("interrupt before validation")

    expected_evaluations = []

    def evaluate_expected(_candidate: PeftModel) -> tuple[dict, pl.DataFrame]:
        expected_evaluations.append(1)
        return {"accuracy": len(expected_evaluations) / 2}, predictions

    continuous_dir = tmp_path / "continuous"
    continuous = train_adapter(
        new_adapter(),
        examples,
        0,
        config,
        continuous_dir,
        evaluate_epoch=evaluate_expected,
        identity=identity,
    )
    run_dir = tmp_path / "paused"
    with pytest.raises(RuntimeError, match="interrupt before validation"):
        train_adapter(
            new_adapter(),
            examples,
            0,
            config,
            run_dir,
            evaluate_epoch=interrupt,
            identity=identity,
        )
    assert (run_dir / "checkpoints" / "epoch-1" / "training_state.pt").is_file()
    assert not (run_dir / "checkpoints" / "epoch-1" / "validation").exists()
    with pytest.raises(ValueError, match="identity"):
        train_adapter(
            new_adapter(),
            examples,
            0,
            config,
            run_dir,
            evaluate_epoch=interrupt,
            identity={"run_id": "toy", "split_sha256": "changed"},
            resume=True,
        )

    resumed_evaluations = []

    def evaluate_resumed(_candidate: PeftModel) -> tuple[dict, pl.DataFrame]:
        resumed_evaluations.append(1)
        return {"accuracy": len(resumed_evaluations) / 2}, predictions

    resumed = train_adapter(
        new_adapter(),
        examples,
        0,
        config,
        run_dir,
        evaluate_epoch=evaluate_resumed,
        identity=identity,
        resume=True,
    )
    assert len(resumed_evaluations) == 2
    assert resumed["best_epoch"] == continuous["best_epoch"] == 2
    assert [row["optimizer_steps"] for row in resumed["epochs"]] == [3, 6]
    assert [row["train_loss"] for row in resumed["epochs"]] == [
        row["train_loss"] for row in continuous["epochs"]
    ]
    expected_weights = load_file(continuous_dir / "adapter" / "adapter_model.safetensors")
    actual_weights = load_file(run_dir / "adapter" / "adapter_model.safetensors")
    assert actual_weights.keys() == expected_weights.keys()
    for name, weights in actual_weights.items():
        torch.testing.assert_close(weights, expected_weights[name], atol=0, rtol=0)
    assert not (run_dir / "adapter" / "training_state.pt").exists()
    assert not (run_dir / "adapter" / "validation").exists()
    saved_predictions = run_dir / "checkpoints" / "epoch-1" / "validation" / "predictions.parquet"
    assert pl.read_parquet(saved_predictions).equals(predictions)

    repeated = train_adapter(
        new_adapter(),
        examples,
        0,
        config,
        run_dir,
        evaluate_epoch=interrupt,
        identity=identity,
        resume=True,
    )
    assert repeated == resumed
    state_path = run_dir / "checkpoints" / "epoch-2" / "training_state.pt"
    state_path.write_bytes(b"incomplete checkpoint")
    with pytest.raises(ValueError, match="checksum"):
        train_adapter(
            new_adapter(),
            examples,
            0,
            config,
            run_dir,
            evaluate_epoch=interrupt,
            identity=identity,
            resume=True,
        )
