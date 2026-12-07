import random
import re

import polars as pl

from hm4.config import PromptConfig

PROBLEM_COLUMNS = ["id", "skill", "skill_title", "statement"]
EXAMPLE_POOL_COLUMNS = ["id", "skill", "statement", "answer"]
RETRIEVAL_NUMBER_PATTERN = re.compile(r"\d+(?:[.,]\d+)?(?:/\d+)?")


def mask_retrieval_numbers(statement: str) -> str:
    """Normalize number spans and whitespace for structural retrieval diagnostics.

    Args:
        statement: Text to normalize for similarity matching only.

    Returns:
        Case-folded text with number spans replaced by a shared placeholder.
    """
    return " ".join(RETRIEVAL_NUMBER_PATTERN.sub("<num>", statement).casefold().split())


def _retrieve_examples(
    problems: pl.DataFrame, pool: list[dict[str, str]], prompt_config: PromptConfig
) -> dict[str, list[dict[str, str]]]:
    from sklearn.feature_extraction.text import TfidfVectorizer

    queries = problems.select("id", "skill", "statement").to_dicts()
    if not pool:
        return {query["id"]: [] for query in queries}
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(1, 5))
    pool_text = [record["statement"] for record in pool]
    query_text = [query["statement"] for query in queries]
    if prompt_config.example_selection == "masked_tfidf":
        pool_text = [mask_retrieval_numbers(text) for text in pool_text]
        query_text = [mask_retrieval_numbers(text) for text in query_text]
    train_vectors = vectorizer.fit_transform(pool_text)
    similarities = (vectorizer.transform(query_text) @ train_vectors.T).toarray()
    examples = {}
    for query, scores in zip(queries, similarities, strict=True):
        indices = (
            index
            for index, record in enumerate(pool)
            if record["skill"] == query["skill"] and record["id"] != query["id"]
        )
        chosen = sorted(indices, key=lambda index: -scores[index])[: prompt_config.example_count]
        examples[query["id"]] = [
            {"statement": pool[index]["statement"], "answer": pool[index]["answer"]}
            for index in chosen
        ]
    return examples


def select_examples(
    problems: pl.DataFrame, example_pool: pl.DataFrame, prompt_config: PromptConfig, seed: int
) -> dict[str, list[dict[str, str]]]:
    """Select few-shot examples for every problem from a labeled pool.

    The choice for a problem depends only on its ID, its skill and the seed, so row order and
    batching never change a prompt. A problem never receives itself as an example. Only the
    `id`, `skill`, `statement` and `answer` columns of the pool are used.

    Args:
        problems: Problems to prompt, with `id`, `skill` and `statement` for retrieval.
        example_pool: Labeled rows allowed as examples, normally the training partition.
        prompt_config: Prompt strategy with the example count and selection rule.
        seed: Experiment seed.

    Returns:
        A mapping from problem ID to its examples, each with `statement` and `answer`.
    """
    if prompt_config.example_count == 0:
        return {problem_id: [] for problem_id in problems["id"]}
    pool_records = example_pool.select(EXAMPLE_POOL_COLUMNS).sort("id").to_dicts()
    if prompt_config.example_selection in {"tfidf", "masked_tfidf"}:
        return _retrieve_examples(problems, pool_records, prompt_config)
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
