import importlib

import polars as pl
import pytest
import torch
from peft import LoraConfig, get_peft_model
from sklearn.model_selection import train_test_split
from transformers import Gemma3ForCausalLM, Gemma3TextConfig


@pytest.mark.parametrize(
    "module",
    [
        "accelerate",
        "datasets",
        "decouple",
        "huggingface_hub",
        "ipywidgets",
        "jinja2",
        "jupyterlab",
        "kaleido",
        "mdformat",
        "nbconvert",
        "nbformat",
        "numpy",
        "plotly.express",
        "safetensors",
        "scipy",
        "sentencepiece",
        "tokenizers",
        "tqdm.notebook",
        "trl",
    ],
)
def test_required_dependencies_import(module: str) -> None:
    """Check imports that dependency resolution alone cannot verify."""
    importlib.import_module(module)


def test_polars_and_stratified_split() -> None:
    """Check the data stack using independent numeric toy inputs."""
    records = pl.DataFrame({"id": [str(index) for index in range(16)], "skill": [0, 1] * 8})
    train_ids, validation_ids = train_test_split(
        records["id"].to_list(),
        test_size=0.25,
        random_state=2026,
        stratify=records["skill"].to_list(),
    )
    validation = records.filter(pl.col("id").is_in(validation_ids))
    assert len(train_ids) == 12
    assert validation.height == 4
    assert validation["skill"].value_counts()["count"].to_list() == [2, 2]
    assert set(train_ids).isdisjoint(validation_ids)


def test_tiny_gemma_lora_has_finite_gradients() -> None:
    """Check CPU training compatibility without downloading any model weights."""
    torch.manual_seed(2026)
    configuration = Gemma3TextConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        sliding_window=16,
    )
    model = get_peft_model(
        Gemma3ForCausalLM(configuration),
        LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"),
    )
    inputs = torch.tensor([[1, 4, 5, 2]])
    outputs = model(input_ids=inputs, labels=inputs)
    assert torch.isfinite(outputs.loss)
    outputs.loss.backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
    assert gradients
    assert all(gradient is not None and torch.isfinite(gradient).all() for gradient in gradients)
