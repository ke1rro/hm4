from dataclasses import replace
from pathlib import Path

import polars as pl
import pytest

from hm4.config import (
    CONFIG_SUBDIRECTORIES,
    ConfigT,
    GenerationConfig,
    ModelConfig,
    PromptConfig,
    RuntimeConfig,
    load_config,
)
from hm4.prompts import build_messages, select_examples

CONFIG_DIR = Path(__file__).parents[1] / "config"


@pytest.mark.parametrize(
    "config_type", [ModelConfig, PromptConfig, GenerationConfig, RuntimeConfig]
)
def test_shipped_configs_load(config_type: type[ConfigT]) -> None:
    """Check that every shipped TOML file builds a validated configuration."""
    paths = sorted((CONFIG_DIR / CONFIG_SUBDIRECTORIES[config_type]).glob("*.toml"))
    assert paths
    for path in paths:
        assert load_config(config_type, path.stem, CONFIG_DIR).name == path.stem


def test_few_shot_prompts_differ_only_in_example_selection() -> None:
    """Keep the same-skill and random few-shot ablation controlled."""
    same_skill = load_config(PromptConfig, "few_shot_skill", CONFIG_DIR)
    random_pool = load_config(PromptConfig, "few_shot_random", CONFIG_DIR)
    assert same_skill.example_selection == "same_skill"
    assert replace(random_pool, name=same_skill.name, example_selection="same_skill") == same_skill


def test_prompt_config_rejects_unused_examples() -> None:
    """Reject a few-shot prompt whose template cannot show its examples."""
    with pytest.raises(ValueError, match="examples"):
        PromptConfig(name="broken", template="Задача: {statement}", example_count=2)


def test_select_examples_is_deterministic_and_excludes_the_problem() -> None:
    """Select examples by ID and skill only, never returning the problem itself."""
    pool = pl.DataFrame(
        {
            "id": [f"t{index}" for index in range(6)],
            "skill": ["A", "A", "A", "B", "B", "B"],
            "statement": [f"задача {index}" for index in range(6)],
            "answer": [str(index) for index in range(6)],
        }
    )
    problems = pl.DataFrame({"id": ["t0", "v1"], "skill": ["A", "B"]})
    prompt = PromptConfig(name="few", template="{examples}\n{statement}", example_count=3)
    selected = select_examples(problems, pool, prompt, seed=2026)
    assert selected == select_examples(problems.reverse(), pool.reverse(), prompt, seed=2026)
    assert sorted(example["answer"] for example in selected["t0"]) == ["1", "2"]
    assert sorted(example["answer"] for example in selected["v1"]) == ["3", "4", "5"]
    random_prompt = replace(prompt, example_selection="random")
    assert len(select_examples(problems, pool, random_prompt, seed=2026)["t0"]) == 3


def test_build_messages_renders_examples_and_statement() -> None:
    """Render examples with the example template before the statement."""
    prompt = PromptConfig(name="few", template="{examples}\n\nЗадача: {statement}", example_count=2)
    messages = build_messages(
        {"statement": "2 + 3", "skill_title": "Додавання"},
        [{"statement": "1 + 1", "answer": "2"}, {"statement": "2 + 2", "answer": "4"}],
        prompt,
    )
    assert messages == [
        {
            "role": "user",
            "content": (
                "Задача: 1 + 1\nВідповідь: 2\n\nЗадача: 2 + 2\nВідповідь: 4\n\nЗадача: 2 + 3"
            ),
        }
    ]


def test_masked_retrieval_prefers_structure_within_training_skill() -> None:
    """Rank matching structures despite new numbers and exclude the query and other skills."""
    pool = pl.DataFrame(
        {
            "id": ["a", "b", "c", "query"],
            "skill": ["A", "A", "B", "A"],
            "statement": [
                "Оля купила 91 книжку",
                "Оля продала 24 книжки",
                "Оля купила 24 книжки",
                "Оля купила 24 книжки",
            ],
            "answer": ["91", "24", "2", "3"],
        }
    )
    problems = pool.filter(pl.col("id") == "query").drop("answer")
    prompt = PromptConfig(
        name="masked",
        template="{examples}\n{statement}",
        example_count=1,
        example_selection="masked_tfidf",
    )
    selected = select_examples(problems, pool, prompt, seed=2026)
    assert selected == {"query": [{"statement": "Оля купила 91 книжку", "answer": "91"}]}
    assert selected == select_examples(problems, pool.reverse(), prompt, seed=2026)
