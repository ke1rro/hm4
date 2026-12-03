import random

import polars as pl

from hm4.config import PromptConfig

PROBLEM_COLUMNS = ["id", "skill", "skill_title", "statement"]
EXAMPLE_POOL_COLUMNS = ["id", "skill", "statement", "answer"]


def select_examples(
    problems: pl.DataFrame, example_pool: pl.DataFrame, prompt_config: PromptConfig, seed: int
) -> dict[str, list[dict[str, str]]]:
    """Select few-shot examples for every problem from a labeled pool.

    The choice for a problem depends only on its ID, its skill and the seed, so row order and
    batching never change a prompt. A problem never receives itself as an example. Only the
    `id`, `skill`, `statement` and `answer` columns of the pool are used.

    Args:
        problems: Problems to prompt, with `id` and `skill` columns.
        example_pool: Labeled rows allowed as examples, normally the training partition.
        prompt_config: Prompt strategy with the example count and selection rule.
        seed: Experiment seed.

    Returns:
        A mapping from problem ID to its examples, each with `statement` and `answer`.
    """
    if prompt_config.example_count == 0:
        return {problem_id: [] for problem_id in problems["id"]}
    pool_records = example_pool.select(EXAMPLE_POOL_COLUMNS).sort("id").to_dicts()
    examples = {}
    for problem in problems.select("id", "skill").iter_rows(named=True):
        candidates = [
            record
            for record in pool_records
            if record["id"] != problem["id"]
            and (prompt_config.example_selection == "random" or record["skill"] == problem["skill"])
        ]
        chosen = random.Random(f"{seed}:{problem['id']}").sample(
            candidates, min(prompt_config.example_count, len(candidates))
        )
        examples[problem["id"]] = [
            {"statement": record["statement"], "answer": record["answer"]} for record in chosen
        ]
    return examples


def build_messages(
    problem: dict[str, str], examples: list[dict[str, str]], prompt_config: PromptConfig
) -> list[dict[str, str]]:
    """Render one problem and its examples into a single-turn chat conversation.

    Args:
        problem: Problem fields `statement` and `skill_title`.
        examples: Few-shot examples with `statement` and `answer`.
        prompt_config: Prompt strategy with the templates.

    Returns:
        A conversation with one user message.
    """
    rendered_examples = "\n\n".join(
        prompt_config.example_template.format(**example) for example in examples
    )
    content = prompt_config.template.format(
        statement=problem["statement"],
        skill_title=problem["skill_title"],
        examples=rendered_examples,
    )
    return [{"role": "user", "content": content}]
