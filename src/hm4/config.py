import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

CONFIG_DIR = Path("config")
EXAMPLE_SELECTIONS = ("same_skill", "random", "tfidf", "masked_tfidf")
ANSWER_EXTRACTIONS = ("marker", "expression_tool")
BACKENDS = ("transformers",)
DTYPES = ("float16", "bfloat16", "float32")


@dataclass(frozen=True)
class ModelConfig:
    """Pinned checkpoint identity with an optional LoRA adapter on top of it.

    Attributes:
        name: Configuration name used in run IDs, such as `mamay`.
        model_id: Hugging Face repository of the base checkpoint.
        revision: Commit hash of the base checkpoint.
        adapter_id: Hugging Face repository or local path of a LoRA adapter, if any.
        adapter_revision: Commit hash of the adapter repository, if any.
    """

    name: str
    model_id: str
    revision: str
    adapter_id: str | None = None
    adapter_revision: str | None = None


@dataclass(frozen=True)
class PromptConfig:
    """Prompt strategy rendered into a single user message.

    The template is formatted with `statement`, `skill_title` and `examples`, so literal braces
    must be doubled. Examples are rendered with `example_template` from `statement` and `answer`.

    Attributes:
        name: Configuration name used in run IDs, such as `cot`.
        template: User message template.
        example_count: Number of few-shot examples per problem.
        example_selection: Random or TF-IDF selection from the training example pool.
        example_template: Template for one example.
        answer_extraction: `marker` for the `Відповідь:` line, or `expression_tool` to also
            evaluate the `Вираз:` line exactly.
    """

    name: str
    template: str
    example_count: int = 0
    example_selection: str = "same_skill"
    example_template: str = "Задача: {statement}\nВідповідь: {answer}"
    answer_extraction: str = "marker"

    def __post_init__(self) -> None:
        if "{statement}" not in self.template:
            raise ValueError(f"Prompt {self.name!r} template lacks {{statement}}")
        if (self.example_count > 0) != ("{examples}" in self.template):
            raise ValueError(f"Prompt {self.name!r} must use {{examples}} iff example_count > 0")
        if self.example_selection not in EXAMPLE_SELECTIONS:
            raise ValueError(f"Prompt {self.name!r} has unknown {self.example_selection=}")
        if self.answer_extraction not in ANSWER_EXTRACTIONS:
            raise ValueError(f"Prompt {self.name!r} has unknown {self.answer_extraction=}")


@dataclass(frozen=True)
class GenerationConfig:
    """Decoding settings that override every sampling default of the checkpoint.

    Attributes:
        name: Configuration name used in run IDs, such as `greedy`.
        max_new_tokens: Generation budget per completion.
        do_sample: Whether to sample instead of greedy decoding.
        temperature: Sampling temperature, ignored for greedy decoding.
        top_p: Nucleus sampling threshold, ignored for greedy decoding.
        top_k: Top-k sampling threshold, where `0` disables it, ignored for greedy decoding.
        num_samples: Completions per problem.
    """

    name: str
    max_new_tokens: int
    do_sample: bool = False
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    num_samples: int = 1

    def __post_init__(self) -> None:
        if self.num_samples > 1 and not self.do_sample:
            raise ValueError(f"Generation {self.name!r} needs do_sample for several samples")


@dataclass(frozen=True)
class RuntimeConfig:
    """Hardware-dependent execution settings that do not change model identity.

    Attributes:
        name: Configuration name, such as `kaggle_t4x2_fp32`.
        backend: Inference implementation. Only `transformers` is implemented.
        dtype: Torch dtype for model weights.
        batch_size: Prompts per generation batch.
        device_map: Accelerate device map passed to `from_pretrained`.
        max_batch_tokens: Limit padded prompt and output positions across all samples.
        oom_max_splits: Maximum number of batch halvings after a CUDA allocation failure.
        checkpoint_batches: Whether to persist and restore completed generation batches.
        quantization: Optional NF4 weight quantization with FP32 computation.
    """

    name: str
    backend: str
    dtype: str
    batch_size: int
    device_map: str = "auto"
    max_batch_tokens: int | None = None
    oom_max_splits: int = 0
    checkpoint_batches: bool = False
    quantization: str | None = None

    def __post_init__(self) -> None:
        if self.backend not in BACKENDS:
            raise ValueError(f"Runtime {self.name!r} has unsupported {self.backend=}")
        if self.dtype not in DTYPES:
            raise ValueError(f"Runtime {self.name!r} has unsupported {self.dtype=}")
        if self.batch_size < 1 or (self.max_batch_tokens is not None and self.max_batch_tokens < 1):
            raise ValueError("Batch size and configured token budget must be positive")
        if self.oom_max_splits < 0:
            raise ValueError("OOM split depth cannot be negative")
        if self.quantization is not None and (
            self.quantization != "nf4" or self.dtype != "float32"
        ):
            raise ValueError("The supported quantized runtime is NF4 with float32 compute")


ConfigT = TypeVar("ConfigT", ModelConfig, PromptConfig, GenerationConfig, RuntimeConfig)
CONFIG_SUBDIRECTORIES: dict[type, str] = {
    ModelConfig: "models",
    PromptConfig: "prompts",
    GenerationConfig: "generation",
    RuntimeConfig: "runtime",
}


def load_config(config_type: type[ConfigT], name: str, config_dir: Path = CONFIG_DIR) -> ConfigT:
    """Load one component configuration from `config/<kind>/<name>.toml`.

    Unknown or missing keys raise a `TypeError` and invalid values a `ValueError`.

    Args:
        config_type: Configuration class to build.
        name: File stem of the configuration.
        config_dir: Root configuration directory.

    Returns:
        The validated configuration.
    """
    path = config_dir / CONFIG_SUBDIRECTORIES[config_type] / f"{name}.toml"
    return config_type(name=name, **tomllib.loads(path.read_text(encoding="utf-8")))
