# AGENTS.md

## Project Context

This repository is for UCU AI 2026 Homework 4, Ukrainian School Math with Small LLMs.
Solve grade-5 Ukrainian math word problems with Gemma-3-4B or MamayLM-4B. The
main deliverable is a reproducible, notebook-first comparison of prompting,
tool-assisted inference, and fine-tuning, supported by controlled experiments
and a justified final prediction pipeline. Aim for the highest defensible private
leaderboard accuracy, not public leaderboard optimization.

Reserve `notebooks/` for research notebooks and results intended for the report. Store
execution-only Colab and Kaggle notebooks in `experiments/`. Keep reusable
code in `src/` when it improves clarity, reduces duplication, or makes testing easier.
Do not introduce unnecessary infrastructure or hide all experiments behind library calls.

### Assignment specification

- Competition: https://www.kaggle.com/competitions/ukrainian-school-math-slm-hw4-ucu-ai-2026/overview
- Repository template: https://github.com/ucu-ai-course/ucu-ai-hw-template
- Allowed submission models: `google/gemma-3-4b-it` and
  `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0`, either base or fine-tuned by the student.
- Reference results: Gemma 81.1%, MamayLM 84.3%, both using Ukrainian chain-of-thought
  and greedy decoding ending with `Відповідь: <число>`. Qwen3-4B without thinking
  achieves 97.5% on a 203-problem sample only. This is not a comparable full-test
  result. Qwen is allowed as a training teacher, never as a test solver.
- Known weaknesses: multi-digit addition and subtraction, decimals, rounding,
  and fraction reduction. Treat these as hypotheses to verify on local validation.
- Problems cover natural numbers, decimals, fractions, divisibility, GCD, LCM,
  rounding, equations, units, geometry, percentages, averages, and one- and
  two-step word problems.

### Dataset and evaluation

The text-only Kmit Math 5 subset excludes problems requiring illustrations.
The dataset is licensed CC BY 4.0. The supplied split is random and stratified
by skill. Both partitions contain the same 29 skills.

| File                    |  Rows | Columns                                                                                 |
| ----------------------- | ----: | --------------------------------------------------------------------------------------- |
| `train.csv`             | 1,526 | `id`, `skill`, `skill_title`, `statement`, `answer`, `steps`, `hints`, `typical_errors` |
| `test.csv`              | 3,561 | `id`, `skill`, `skill_title`, `statement`                                               |
| `sample_submission.csv` | 3,561 | `id`, `answer`                                                                          |

`steps` contains intermediate values for multi-step solutions, not full solutions.
It is empty for one-step problems. `hints` contains three graded hints without the
answer. `typical_errors` contains wrong answers and their misconceptions. These
fields are training-only and must not be available to the validation or test solver
for the problem being predicted. Inspect their actual serialization before parsing.

The primary metric is exact canonical string accuracy. Preserve integers, decimals
and fractions as different representations. Integers have no separators. Decimals
use a dot and no trailing zeros. Fractions use `a/b` in lowest terms. For example,
`1220`, `17.7`, `3.5`, and `9/10` are valid. `0.5` does not match `1/2` when the
reference is a fraction. Do not normalize both into the same rational value for
primary scoring. Public leaderboard: 1,068 rows (30%). Private: 2,493 rows (70%).
Predict all 3,561 IDs, exactly once, in sample order, with only `id,answer` and no
index. If generation fails, still emit a value such as `0` and record the failure.

### Competition rules

1. Only the two permitted model families above may produce leaderboard answers.
   Other open models may generate training supervision but must never solve,
   judge, rerank, or correct validation/test predictions in the submission pipeline.
1. The model solves the problem. It may generate an expression or Python code
   that a generic execution tool evaluates. No hand-written problem solvers,
   regex-based arithmetic from statements, or skill-specific solution templates.
1. No proprietary LLMs through chat or API for labeling, generating, or solving
   competition or synthetic training data. AI coding assistance is allowed.
   Do not send problem statements, solutions, hints or error examples to a closed
   model for reasoning. Use local deterministic analysis and permitted open models.
1. Do not obtain the original public dataset, its generators, external copies of
   the problems, or test answers. Independently implemented synthetic training
   data with verified answers and open-model teacher solutions are permitted.
1. Prevent leakage. Never tune prompts, checkpoints, or inference settings on test
   rows or leaderboard feedback. Keep validation rows out of training and retrieval.
1. Work independently. Do not share participant code. Cite external code and ideas.
1. The student must write the final report independently. AI must not draft,
   rewrite, or merge report prose. Produce code, factual tables, figures, logs,
   reproducibility commands, and experiment records instead.

### Compute and deliverables

Kaggle provides T4 GPUs (16 GB each), up to 30 GPU hours per week per assignment
description. Colab free tier also offers T4 subject to availability. T4 has no
native BF16 support. Gemma 3 may overflow in FP16. Verify finite losses and usable
outputs with the selected runtime and quantization. LoRA with 4-bit quantization
through Unsloth or PEFT is an appropriate candidate. Batch generation and benchmark
compatible inference backends, including vLLM where supported.

| Component               | Points | Requirements                                                                                                                                          |
| ----------------------- | -----: | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| Private leaderboard     |      2 | Normalized to 1.0-2.0 by final private standing                                                                                                       |
| Inference and prompting |      2 | Both models on the same fixed validation split, at least three prompting strategies, accuracy per skill and typical errors                            |
| Fine-tuning             |      3 | At least one fine-tuned model compared to the best prompting baseline on the same split, public Hugging Face adapter or weights and model card        |
| Report and defense      |      3 | Student-authored 1-2 pages of text, methodology, failed and successful runs, final model and run instructions, reproducible code and oral explanation |
| Bonus                   |     +3 | Distillation, GRPO with verifiable rewards, independent synthetic data with measured effect, or other ideas agreed with instructors                   |

Submit up to five times per day and select at most two final Kaggle submissions.
Publish the report through GitHub Pages using the course template. Tables and
figures may go in an appendix. A notebook with outputs does not replace the report.
Publish fine-tuned adapters or merged weights on Hugging Face with base model,
training data provenance, synthetic generation details, training setup and
validation accuracy. Include the model link and selected submission filenames in
the student report. Submit the public GitHub repository link to LMS. The repository
must remain public and accessible for grading. The defense may reduce any component
if the work cannot be explained or reproduced. Runtime errors, unstructured code
and long unfiltered output may reduce points.

| Deadline                          | Kyiv time        |
| --------------------------------- | ---------------- |
| Competition start                 | 2026-11-24       |
| Entry and final Kaggle submission | 2026-12-12 23:59 |
| Report and code (LMS)             | 2026-12-13 23:59 |

All deadlines use Europe/Kyiv (UTC+2 on these dates). Verify changes with the
organizers. Late LMS submission or commits pushed after the applicable deadline
receive a 50% reduction for delays up to one week according to the stated policy.
Never backdate or manipulate commit history. Defense scheduling is separate.

Citation: Marta Sumyk and Oleksandr Kosovan. Ukrainian School Math with Small LLMs |
HW4 | UCU AI 2026. Kaggle, 2026. Competition URL above.

## Development Workflow

1. Inspect relevant code and configuration before making changes. Follow existing project conventions.
1. Make the smallest coherent change that solves the task. Avoid unrelated refactoring and unnecessary abstractions.
1. Use `uv` exclusively for Python environments and dependency management. Run project commands through `uv run`.
1. Update `pyproject.toml` and `uv.lock` together when changing dependencies.
1. Run relevant tests and quality checks after modifications. Never claim a check passed unless it was executed.
1. Report changes, verification results, and remaining issues concisely.
1. Never stage, commit, push, or create branches unless explicitly requested.
1. Keep Python, PyTorch, CUDA, tokenizers, Transformers, and LLM-library versions compatible with the actual runtime. Do not carry over unrelated project dependency pins. Document any necessary Python-version or GPU-specific exceptions.

## Python Style

1. Target Python 3.14 when supported by the required LLM and GPU stack. Use a documented compatible Python version when a required dependency or hosted GPU runtime does not support 3.14. Write clean, idiomatic, readable Python.
1. Add parameter and return type annotations to every function and method. Prefer built-in types such as `list`, `dict`, `tuple`, and `str`, and modern unions such as `str | None`.
1. Do not use `from __future__ import annotations`. Avoid importing `typing` when built-in syntax is sufficient.
1. Prefer comprehensions and standard Python constructs when they improve readability.
1. Avoid code comments in reusable modules. Prefer expressive naming and straightforward implementations. In notebooks, use Markdown cells to explain decisions and brief code comments only where needed to clarify non-obvious steps.
1. Avoid leading underscores for public variables and functions. Use one leading underscore for private names, Python protocols, or external APIs where appropriate.
1. Use `pathlib` for filesystem operations.
1. Keep functions focused and avoid unnecessary classes, wrappers, and helper functions.
1. For imports do not use `import *`. You should import `polars` as `pl`, `polars.selectors` as `cs`, `plotly.express` as `px`, `plotly.graph_objects` as `go`, `plotly.subplots` as `sp`, `numpy` as `np`, `streamlit` as `st`. For all other libraries, use the default import name or use `from <module> import <class/function>` for specific classes or functions. Avoid aliasing unless necessary to avoid name conflicts or improve clarity.
1. Limit the length of lines to 100 characters, as required by Flake8 configuration. For long strings, use implicit concatenation with parentheses instead of backslashes. Avoid using `# noqa` to bypass style checks.
1. Read environment variables and `.env` configuration using `decouple` via `from decouple import config`. Do not use `os.environ` or `os.getenv` to read settings or secrets.
1. For all Python scripts and modules, use `logging` to log messages. Use `info` level for normal operation messages, where processing takes a long time. Avoid using `print()` for logging or debugging. For each standalone script, configure logging to output to stdout with a timestamp, log level, and logger name as follows:

```python
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
    stream=sys.stdout,
    force=True,
)
```

## Naming Conventions

1. Use snake_case for variables, functions, and methods. Use PascalCase for classes. Use UPPER_SNAKE_CASE for constants. Prefix internal/private attributes and methods with a single underscore (e.g., \_internal_state).
1. For boolean variables, use names that clearly indicate their meaning. Always use prefixes such as `is_`, `has_`, `can_`, or `should_`. For example, use `is_valid`, `has_permission`, `can_execute`, or `should_retry`.
1. Use strong verbs that describe the exact action being performed. Avoid ambiguous names like `process_data()`, `handle_event()`, or `do_work()`. Instead, use `parse_market_data()`, `route_incoming_event()`, or `calculate_volatility()`.
1. Specific Class Nouns: Use descriptive nouns that define the entity's exact role. Avoid vague suffix crutches like `Manager`, `Handler`, or `Processor`. Instead of `DataProcessor`, use `DataNormalizer` or `MetricsAggregator`.
1. Avoid arbitrary abbreviations, but accept domain-standard acronyms (e.g., `http`, `uuid`). While descriptive loop variables (e.g., for record in records) are strongly preferred, standard mathematical or index variables (`i`, `j`, `x`, `y`) are acceptable for simple iterations or coordinate math. Always use _ for throwaway variables in unpacks or loops. Do not use `df` acronyms for DataFrames. Use descriptive names like `user_data`, `transaction_records`, or `sensor_readings` instead.

## Configuration Conventions

1. Store human-edited project runtime configurations as TOML in `config/`. Keep framework-required formats, such as pretrained tokenizer/model configuration files, when applicable. Use JSON for metadata and generated result records. Keep tooling files in their required formats, such as `pyproject.toml`.
1. Use `snake_case` keys. A configuration for one component stores its options at the root. A configuration composing multiple components groups their options in named tables, such as `[dataset]`, `[training]`, and `[evaluation]` for LLM experiments.
1. Use `backend` to select an implementation when configurable, `model` for the language model architecture, and `model_id` for a pretrained checkpoint identifier or path. Keep backend options in the same table, using the names accepted by the implementation. Avoid wrapper tables or unused fields added only to enforce a uniform shape.
1. Omit optional settings to use documented defaults. TOML has no `null` value. Use native TOML values for booleans, numbers, strings, and arrays.
1. Keep secrets in environment variables or `.env`, read through `decouple`. Configuration may name a secret variable, such as `api_key_env = "WANDB_API_KEY"`, but must not contain its value.
1. Document required tables, supported backends, and defaults in the component's README. Keep configuration filenames, loader behavior, CLI defaults, and examples consistent.
1. Keep reusable dataset, tokenization, training, evaluation, and inference logic in focused `src/` modules when needed. Keep model selection, experiment design, comparisons, and conclusions visible in notebooks. Do not add a framework abstraction unless it eliminates real duplication.

## Docstrings

1. Add docstrings to all public functions, methods, and classes.
1. Do not add docstrings to private functions, private methods, private classes, special methods, any code in Jupyter notebooks, or in the header of a file.
1. Use imperative mood for function and method docstrings. Use descriptive mood for class docstrings.
1. For parameters, attributes, and return values, provide 1-sentence description, unless the type is nested or complex, in which case provide a brief description of the structure and contents (e.g. key and value descriptions for a dictionary).
1. For large functions that have more than 60 lines of code, include a brief description of the algorithm between the summary and the `Args` section. Use blank lines to separate the summary, algorithm description, and `Args` section.
1. Use modified Google-style docstrings with a 1-to-3 sentence summary. Do not include types in the docstring, as they are already specified in the function signature.
1. Do not use `Raises` section in docstrings. For important exceptions, include them in the summary or algorithm description instead. But do not include every possible exception, only the ones that are relevant, very important and require the caller to handle them explicitly.

Example of docstrings:

```python
def function(param1: int, param2: str) -> bool:
    """{1-3 sentence summary of the function}

    {brief description of the algorithm if the function is large}

    Args:
        param1: {description of `param1`}.
        param2: {description of `param2`}.

    Returns:
        {description of the return value}.
    """

def generator(param1: int) -> Generator[int, None, None]:
    """{1-3 sentence summary of the generator function}

    {brief description of the algorithm if the function is large}

    Args:
        param1: {description of `param1`}.

    Yields:
        {description of the yielded values}.
    """

class Class:
    """{1-3 sentence summary of the class}

    Attributes:
        attr1: {description of `attr1`}.
        attr2: {description of `attr2`}.

    Args:
        param1: {description of `param1`}.
        param2: {description of `param2`}.
        param3: {description of `param3`}.
    """
    attr1: str
    attr2: int

    def __init__(self, param1: str, param2: int = 0, param3: list[str] | None = None) -> None:
        self.attr1 = param1
        self.attr2 = param2
        self.attr3 = [] if param3 is None else param3

    def method(self, param1: int) -> bool:
        """{1-3 sentence summary of the method}

        {brief description of the algorithm if the method is large}

        Args:
            param1: {description of `param1`}.

        Returns:
            {description of the return value}.
        """

    @property
    def readwrite_property(self) -> list[str]:
        """{description of `readwrite_property`}"""

    @readwrite_property.setter
    def readwrite_property(self, value: list[str]) -> None:
        ...
```

## Simplicity and Error Handling

1. Reason through requirements, assumptions, and likely failure modes before writing code. Prefer simple code over defensive programming. Add guards only for concrete requirements or observed failures, not hypothetical cases.
1. Assume internal inputs satisfy documented contracts. Do not repeatedly validate values already guaranteed by the calling code.
1. Avoid speculative `if` checks, redundant `raise` statements, and excessive `try/except` blocks.
1. Validate inputs at meaningful system boundaries, especially when reading external data, configuration, or API responses.
1. Catch exceptions only when recovery or useful additional context is possible. Never silently swallow errors.
1. Do not use catch-all and reraise patterns for cleaning. Instead, use context manager where possible and if not, then `try/finally` pattern.
1. Do not use `assert` for production input validation. Use normal pytest assertions in tests.
1. Do not introduce fallback behavior unless it is explicitly required.
1. Never throw errors for operations where the semantic intent can be gracefully satisfied, for example:
   - Enforce mathematical identities where they exist: `sum([])` should return `0`. Do not invent values for undefined statistics such as `mean([])`.
   - Make deletions idempotent: `delete(missing_record)` or `rm(missing_file)` must return success. The intent ("ensure it's gone") is already met.
   - Forgive boundaries: array slicing outside existing bounds should yield an empty array, not an `IndexOutOfBounds` exception.

## Tooling and Verification

| Purpose                                | Tool                                                                 |
| -------------------------------------- | -------------------------------------------------------------------- |
| Dependencies and environment           | uv                                                                   |
| Configuration and secrets              | decouple                                                             |
| Formatting                             | Black                                                                |
| Import sorting                         | isort                                                                |
| Linting                                | flake8                                                               |
| Static type checking                   | ty                                                                   |
| Tests                                  | pytest                                                               |
| Git hooks                              | pre-commit                                                           |
| Interactive notebooks                  | JupyterLab                                                           |
| Tabular data                           | polars                                                               |
| Plotting                               | plotly, plotly-express                                               |
| Splits and statistical analysis        | scikit-learn, scipy, numpy                                           |
| Deep learning                          | torch                                                                |
| LLM inference and tokenization         | transformers, tokenizers, vLLM when compatible                       |
| Fine-tuning                            | PEFT, TRL, datasets, bitsandbytes, Unsloth when compatible           |
| Exact arithmetic and normalization     | decimal, fractions, math                                             |
| Restricted model-generated expressions | ast with an explicit allowlist                                       |
| Hosted experiments                     | Official Kaggle CLI/API                                              |
| Model and adapter publication          | huggingface_hub                                                      |
| Experiment tracking                    | Notebook tables and saved artifacts, external trackers if configured |

Use the existing configuration instead of introducing alternative tooling.
Install optional backends only when needed. Verify actual GPU and package compatibility.

After relevant Python changes, run:

```bash
uv run isort --check-only .
uv run black --check .
uv run flake8 src/ scripts/ tests/
uv run ty check
uv run pytest
```

Use `uv run pre-commit run --all-files` for complete repository validation.
Run directory-specific checks only for paths that exist, following repository configuration.
Report failures rather than weakening checks to make them pass.

## Data and Experiments

1. Prefer Polars for tabular data processing. Use native expressions and `with_columns`. Avoid Python loops for operations that can be expressed directly in Polars.
1. Use lazy evaluation only for multi-step pipelines that benefit from query optimization or streaming processing. Avoid lazy evaluation for single-step operations.
1. Preserve existing experiment seeds and splits unless explicitly changing the experiment. Use seed 2026 for new experiments. Document unavoidable GPU nondeterminism.
1. Keep training, validation and testing boundaries clear. Fit retrieval indexes, few-shot pools, synthetic generation inputs and learned preprocessing on the training partition only. Keep validation answers inaccessible to generation code.
1. Record configurations, seeds, metrics and relevant outputs in experiment notebooks and project output directories. Store dataset metadata in `data/metadata/`. Keep a concise comparison table of models, changed settings, validation protocol and results.
1. Compare experiments against a consistent baseline and fixed validation split. Do not report unmeasured improvements or invent results.
1. Inspect exact duplicates and near-duplicate problem families using train data only before freezing the split. Default to a 75/25 stratified train/validation split (seed 2026). Use group-aware stratification if reliable families exist. Verify representation of all 29 skills, save IDs and hashes, and document deviations. Never tune on test texts or leaderboard feedback.
1. EDA must cover skill counts, missing values, answer representations, statement and tokenizer lengths, intermediate steps, hint availability, typical error categories and potential duplicate families. Derive all modeling decisions from training data and fixed validation metrics.
1. Preserve Ukrainian text, punctuation, mathematical symbols and decimal notation. Test preprocessing changes instead of silently removing content.
1. Read `id` and `answer` as strings. Separate output extraction, canonical normalization and exact-match scoring. Preserve the model-selected representation. Never inspect the reference to choose a prediction format. Use numeric-equivalence accuracy only as a secondary diagnostic.
1. Report overall exact accuracy, per-skill accuracy and support, invalid-answer rate, truncation, format-only errors, runtime and token counts. Use paired comparisons on identical validation IDs and report uncertainty with paired bootstrap intervals or exact McNemar tests where useful. Small skill subsets are noisy.
1. Test chat template, padding, token slicing, EOS handling, output budgets, finite outputs and answer extraction. Track failures separately from correct zero predictions. Apply a fixed fallback before scoring and export.
1. Validate submissions against `sample_submission.csv`: exactly 3,561 rows, `id,answer`, complete unique test IDs in sample order, canonical strings, no index or missing predictions.
1. Use descriptive names such as `mamay_cot_greedy`, `gemma_few_shot`, `mamay_tool_expression`, and `mamay_qlora_teacher_sft`. Keep historical checkpoint IDs stable. Use readable names in plots and tables.
1. Store metrics, training logs, predictions and submission metadata durably when configured. Version code, research notebook outputs and restoration instructions. Never upload competition data or credentials to a public repository.

### Experimental sequence

1. Build data ingestion, fixed split, canonical parser, exact metric and valid export first. Use toy inputs written independently for unit tests. Run an allowed-model smoke test before spending GPU quota.
1. Compare both base models under at least three identical prompting strategies: direct answer, Ukrainian chain-of-thought and few-shot using training-only examples. Reproduce the organizer-style greedy baseline. Record the exact prompts, decoding and model revisions.
1. Evaluate tool-assisted inference early. The allowed model chooses the expression or code and desired answer representation. The tool evaluates only model-provided computation. Compare against plain reasoning and examine format versus reasoning errors.
1. Evaluate self-consistency or model self-verification with fixed sample counts, temperatures and tie rules. Report added compute and actual marginal accuracy. Use a single permitted model family per final submission unless organizers explicitly approve cross-model aggregation.
1. Generate teacher solutions with an open model on the training partition only. Verify against provided answers, retain provenance and rejection counts, and distinguish answer agreement from reasoning correctness. Do not feed teacher solutions to the validation or test solver. Evaluate a small LoRA SFT run against the best prompt baseline. Compare answer-only and verified reasoning supervision if budget allows.
1. Consider independently generated synthetic problems targeted to weak skills. Implement generators from general mathematical principles, not the source dataset. Verify exact answers, deduplicate against train and validation, and compare SFT with and without synthetic data under controlled budgets. Never use a closed LLM to write example problems or solutions.
1. Consider DPO from verified chosen responses and genuinely incorrect rejected responses, or GRPO using exact verifiable training rewards, only after the required baseline and SFT are complete. Do not use validation answers as rewards. Check reward hacking and format collapse.
1. Select the final recipe on local evidence, freeze it, run full test inference, validate CSV and submit. Prefer the validated checkpoint directly. If refitting on all train rows, freeze the recipe and training duration first, record the distinct checkpoint and do not claim its validation accuracy was measured.

### Safe tool execution

Prefer a restricted arithmetic AST interpreter supporting only necessary operations
and allowlisted pure numeric functions. Bound expression size, integer magnitude,
exponents, execution time and output size. Reject imports, attributes, arbitrary
calls, filesystem and network access. Never execute unrestricted `eval`, `exec` or
model-generated shell commands. If arbitrary Python is genuinely necessary, use
an isolated execution environment without credentials, network or project data,
with strict resource limits. Tool code must never read problem statements or
reference answers to construct a solution. Retry only with the allowed model and
within a fixed budget. Record invalid expressions, timeouts and fallback rates.

## Notebooks

1. Use Jupyter for notebooks. Store report and research notebooks as `.ipynb` files in `notebooks/`. Keep execution-only notebooks in `experiments/`. Use the project's Python 3.14 environment when compatible, or a documented GPU-compatible kernel locally or remotely. Launch a local JupyterLab session from the repository root with `uv run jupyter lab notebooks/` when appropriate.
1. Use dedicated Markdown cells for static explanatory text. Avoid generating narrative paragraphs through `print()` or other output wrappers.
1. If narrative text has to be generated programmatically (e.g., for reporting variables), use `IPython.display.Markdown` with `display()`. Use `IPython.display.Image` for images and `ipywidgets` for interactive controls.
1. Do not use `print()` for output in notebooks. Use cell return values or `IPython.display.display()` for multiple outputs.
1. For slow iterative computations, use `tqdm.notebook.tqdm(iterator)` to display progress bars. Avoid verbose console output.
1. Let notebook cells display their results directly when possible. Avoid verbose console output.
1. Use consistent mathematical notation across code, plots, and explanations.
1. Treat notebooks as the primary presentation and experiment interface. Show data decisions, model configuration, the relevant training/evaluation calls, plots, comparisons, and conclusions there. Move repeated or testable implementation details into `src/` instead of duplicating them across notebooks.
1. Inspect notebook code and metadata for hardware, data, dependency, side effect, and runtime requirements before execution. Prefer an existing configured remote kernel with the required environment when available. Use a local kernel only for verified lightweight CPU notebooks.
1. Run GPU notebooks only under an active authorized experiment campaign and suitable compute. Do not rerun completed expensive experiments merely to refresh outputs or check formatting.
1. When execution is appropriate, restart the selected kernel and run all cells in order. If suitable compute is unavailable, requirements are unclear, or a run is not authorized, validate notebook schema and code syntax without executing cells. Preserve saved outputs when skipping execution and report that execution was not run, why it was skipped, and which outputs may be stale. Follow `notebooks/README.md` for naming and output conventions, if present.
1. Prefer numbered notebooks such as `00_data.ipynb`, `01_eda.ipynb`, base-model prompting, tool-use experiments, fine-tuning, and final inference/submission. Adapt names to the repository instead of enforcing a rigid notebook count. Keep numbered files in logical dependency and presentation order, with consecutive prefixes within each directory. Number `notebooks/` and `experiments/` independently. After adding, moving or deleting a numbered file, check the complete sequence and update affected filenames, links and references together. Do not leave gaps from removed notebooks or rename historical experiment IDs and checkpoint directories to match notebook numbering.
1. Keep notebook outputs concise and useful for review. Avoid huge logs, embedded texts or datasets, and unnecessary checkpoint outputs. Make major results understandable without executing expensive training.
1. Write the notebook as a student research narrative in first-person singular when a personal statement is useful: use **I**, never **We**. Prefer concise neutral phrasing where repeated first-person statements would be distracting. Follow the concise structure of `00_data.ipynb` and `01_eda.ipynb`: question, assumptions, visible configuration, execution, measured results, and limitations. Keep the experiment matrix and scientific choices visible even when implementation is imported from `src/`.
1. Keep AI working notes, agent handoffs, internal task prompts, permission history, and development-status reports out of notebooks. Do not mention AI artifacts or `.artifacts/` in notebook prose, code, metadata, or outputs. Put platform operation instructions here, and keep only concise reproducibility notes in research notebooks. Do not invent student conclusions or replace the student-authored final report.
1. Use `$...$` for inline Markdown math and `$$...$$` for display math, with display delimiters on their own lines. Do not use `\(...\)` or `\[...\]` in Markdown. This rule does not apply to `.tex` sources.

## Hosted Experiment Execution

Use existing hosted notebooks and shared modules as examples only when they belong
to this repository. Do not reuse task-specific code, paths, credentials, experiment
identities or checkpoint formats from unrelated homework. Keep research notebooks
in `notebooks/` and execution-only hosted entry points in `experiments/`.

Hosted runs must use the same fixed validation IDs, answer contract and metric as
local comparisons. Record actual environment and model identity.

### Autonomous experiment campaign

When the user authorizes an autonomous HW4 campaign, the agent may design, implement,
launch, monitor, resume and evaluate experiments on Kaggle, retrieve artifacts and
make eligible Kaggle submissions without asking for approval for every run. This
permission covers the agreed compute and submission budgets only. It does not
authorize Git commits, pushes, public uploads, paid resources or LMS submission.
Do not claim autonomy is available if credentials, network access or required
execution tools are missing. Never bypass platform quotas or access controls.

Maintain a persistent machine-readable campaign ledger under `runs/` and a concise
agent handoff in `.artifacts/`. Before launching, inspect existing runs and results,
remaining GPU quota, deadline, credentials and submission history. Set a conservative
budget with a reserve for final inference and recovery. Use one active GPU run by
default unless quota and storage isolation justify concurrency.

For each iteration:

1. Select the next hypothesis from measured training/validation evidence and the grading requirements.
1. Record the baseline, intended change, expected failure mode, config, estimated GPU budget and acceptance criterion before running.
1. Implement the smallest coherent change, run focused CPU tests and verify the hosted bundle.
1. Push a private Kaggle notebook version, record its identity and poll actual status. Do not assume a successful upload means execution succeeded.
1. Retrieve completed outputs, verify manifests and hashes, then compute or inspect validation metrics. Record failed runs and their actual errors.
1. Compare paired validation predictions. Promote, reject or investigate based on local evidence. Keep the best verified checkpoint and complete required experiments before optional sweeps.
1. Export and submit only a locally selected frozen candidate that passes all submission gates. Record public score for provenance only, not as a feedback signal for model development.
1. Continue while a meaningful hypothesis, compute budget and deadline permit. Stop on exhausted quota, unresolved integrity issues, authorization failure, or no useful experiment. Preserve state and report exact blockers.

### Shared Python modules

- Keep CSV loading, schema checks, split manifests and dataset fingerprints in focused `src/` modules.
- Keep prompt construction, allowed-model inference, canonical answer extraction, restricted tool execution, training, metrics and submission validation separate when reused.
- Reuse existing storage and checkpoint utilities if available. Do not build an experiment-management framework unless real duplication warrants it.
- Keep a small bootstrap cell for dependencies and imports in hosted notebooks. Show actual configuration and calls in research notebooks.

### Input bundle and paths

1. Keep raw CSVs unchanged. Store split manifests and derived metadata under `data/metadata/`. Use repository-relative or configurable paths. Discover actual Kaggle input mounts rather than assuming them.
1. Package only needed code and configuration. Exclude `.env`, credentials, `.artifacts/`, caches, competition data, downloaded weights and large outputs. Verify archive integrity and imports.
1. Use `runs/<experiment_group>/<run_id>/` for local output and matching durable paths when configured. Use descriptive names, immutable run manifests and unique run identities.
1. Attach official competition input and permitted model weights. Prefer an authorized private code bundle or supported notebook source attachment. Do not obtain external copies of competition problems.
1. Create parent directories before writes. Check disk, GPU memory, dependency versions and actual schema. Do not overwrite a running source tree or live checkpoint.

### Colab launch

1. Use Colab only if appropriate and authorized. Select a compatible runtime and inspect setup. Use native Drive mounting only when the user has authorized it.
1. Retain compatible CUDA/PyTorch versions and install missing packages using `uv` when supported. Do not impose Python 3.14 on incompatible hosted runtimes.
1. Inspect effective configuration, fixed split, model revision, chat template, output paths and budget before training. Keep training an explicit stage under campaign authorization.
1. Browser disconnection does not guarantee runtime persistence. Inspect active execution and verified progress before restarting. Do not use anti-idle workarounds.

### Kaggle launch and automated submission

Use the official Kaggle CLI or API with authenticated access and the current installed
version. Verify exact command syntax with `--help` before use. The following are
standard command patterns, not evidence of successful execution:

```bash
uv run kaggle competitions files -c ukrainian-school-math-slm-hw4-ucu-ai-2026
uv run kaggle competitions download -c ukrainian-school-math-slm-hw4-ucu-ai-2026 -p data/raw
uv run kaggle kernels push -p experiments/<kernel_directory>
uv run kaggle kernels status <owner>/<kernel-slug>
uv run kaggle kernels output <owner>/<kernel-slug> -p runs/<run_id>
uv run kaggle competitions submissions -c ukrainian-school-math-slm-hw4-ucu-ai-2026
uv run kaggle competitions submit -c ukrainian-school-math-slm-hw4-ucu-ai-2026 -f submissions/<file>.csv -m "<run_id>"
```

1. Check credentials and competition acceptance before launching. Never print tokens. Use supported Kaggle Secrets for hosted access and decouple for local project configuration. Do not invent secret names or reuse unrelated credentials.
1. Use a private notebook with correct `kernel-metadata.json`, attached competition and code/model sources, appropriate GPU setting and Internet only if required and permitted. Keep teacher runs separate from test inference.
1. Confirm actual GPU, VRAM, CUDA, package compatibility, writable paths and quota. Check finite generation and training losses on T4. Do not force BF16 on T4. Benchmark quantization and backend changes on the same validation IDs.
1. Save a run manifest with notebook slug/version, source hash, configuration, model revision and split hash. Use bounded polling and backoff, and distinguish queued, running, completed, failed and unknown states. Do not relaunch an unknown or active run blindly.
1. Retrieve outputs only after verified completion or from verified durable snapshots. Validate checksums, metrics, row counts and checkpoint metadata. `/kaggle/working` is temporary until outputs are saved or copied durably.
1. Keep optional Drive synchronization only if configured and authorized. Verify actual remote write/read behavior and permissions before depending on it. Never use public datasets for private checkpoints or credentials.
1. Before submitting, require active campaign permission, an eligible model, frozen configuration, completed fixed-split evaluation, complete test export, matching hashes and successful CSV validation. Query remote submission history and enforce five submissions per platform day. Reserve slots for final candidates. If history or quota is ambiguous, stop rather than guess.
1. Use a ledger keyed by competition and CSV SHA256 to avoid duplicate submissions. Record submission ID, UTC timestamp, run ID, validation score and file hash. After an ambiguous network failure, reconcile remote history before retrying. Do not resubmit merely to obtain a better public score.
1. Retrieve submission status and score when available. Record it separately from local metrics. Final selection of up to two submissions must be based on frozen local criteria. Use supported platform operations only. If final selection is unavailable via API, identify the two files for the user to select manually.

### Test inference and submission export

1. Implement complete test inference and submission CSV generation in the first modeling pipeline. Keep test execution disabled until the recipe is frozen. Provide an inference-only entry point that does not repeat training or validation.
1. Restore the exact selected model, adapter, tokenizer, chat template, prompt and decoding/tool configuration. Use the same pipeline as validation. Predict every test row and align by `id` after batching.
1. Save raw model outputs privately, extracted answers, canonical answers, tool status, retry count and failure flags. Keep checkpoint, input, config and CSV hashes and model identity alongside the export.
1. Export `id,answer` in sample order, exactly 3,561 distinct IDs. Preserve canonical answer representation. Do not use float conversion for CSV answers. Reduce fractions using exact arithmetic and strip decimal trailing zeros without changing fractions into decimals. Invalid output gets the predefined fallback `0` and is logged.
1. Write descriptive filenames under `submissions/`. Validate complete CSV atomically before submission. Reuse exports only if hashes match. Keep generated CSVs gitignored unless explicitly requested and permitted.
1. Maintain `submissions/README.md` or structured manifest with filename, experiment, model/checkpoint, validation accuracy, split hash, inference settings, artifact location, checksum, Kaggle submission ID/status and public score if available. Keep unknown scores explicitly unknown. Provide regeneration commands. Use the prior homework submission archive as a provenance style example, not as data or code.

### Required pipeline for every future experiment

1. Reuse ingestion, split manifests, metrics, artifact export and verified checkpoints across prompting, tool use and fine-tuning.
1. Preserve all raw fields. Use only authorized inputs, allowed submission models and permitted training-only teacher or independently generated synthetic data.
1. Verify code bundles and update hosted consumers together. Updating a ZIP does not update uploaded notebook cells.
1. Make setup work in an empty runtime. Verify hardware, packages, credentials, schema, fixed IDs, skill counts, disk and write access.
1. Show effective config, seed, split, model and tokenizer revision, output limits, quantization, output paths and run identity before execution.
1. Start training only under explicit user authorization or an active authorized campaign. Keep GPU probes out of the normal training path.
1. Persist training state and verified durable copies when configured. Resume only when exact run metadata match. Stop on required persistence failure.
1. Test setup, dataset loading, split restoration, parser, restricted executor, checkpoint loading and export with focused CPU or mocked tests. Distinguish simulated, real API and GPU verification.
1. Save per-run config, split hashes, environment, training history, exact accuracy, per-skill metrics, error counts, predictions, timing and logs. Persist selected submission CSVs and metadata.
1. Confirm completion from finished validation and verified final artifacts, not epoch count alone. Distinguish measured results from supplied logs. Never restart completed training just to inspect status.

### Automatic checkpoints and recovery

Training entry points must work in fresh hosted runtimes. Keep training disabled in
research notebooks unless authorized. Use one run directory per experiment, skip
completed runs and stop the queue when a run pauses or fails integrity checks.

1. Save model or adapter, optimizer, scheduler, scaler where applicable, exact config, completed epoch, optimizer step, training history and RNG states. Record dataset/split hashes, tokenizer revision, chat template, quantization, LoRA targets and sampling order.
1. Use atomic local writes and verified durable snapshots. Save periodically, at validation and on completion. Define best checkpoint selection before inspecting results, usually by exact validation accuracy.
1. Verify remote checksums, publish manifests after files and update the current verified generation only after verification. Retain a preceding known-good generation when practical.
1. Stop on required persistence failure. Never rely solely on temporary Kaggle or Colab paths. Save validation predictions, skill reports, logs and timing with the checkpoint.
1. Before resuming, verify run ID, base model revision, adapter architecture, tokenizer, chat template, split hashes, teacher/synthetic dataset hashes, training budget, optimizer, scheduler and trainable parameter policy. Never silently restart from pretrained weights.
1. Report rollback and runtime changes. Work since the last durable save may repeat. Do not claim bit-for-bit GPU determinism.
1. Verify checkpoint changes with focused CPU save/restore tests and notebook schema/syntax checks. Do not launch full training merely to test formatting or bootstrap.

### Hugging Face publication and handoff

After explicit publication authorization, publish the selected adapter or merged
weights to a user-owned repository with the correct license and base-model
attribution. Do not upload private data, prompts containing competition rows,
credentials or optimizer state. Verify adapter restoration from the published
revision and record its URL and commit hash. Provide factual model-card metadata
and measured results for the student to review. Leave the final technical report
and LMS submission to the student.

## Plotting

1. Use Plotly Express for quick visualizations where possible. Only if Plotly Express does not support the required functionality, use Plotly's `graph_objects` API.
1. Use Plotly for charts. Do not add another plotting library or custom style without a concrete need. Use per-skill accuracy, paired improvement plots, answer-format errors, token-length histograms and training curves as appropriate. Framework-native evaluation plots are acceptable when relevant.
1. Always label axes, legends, and titles. Use clear and descriptive labels. Avoid generic labels such as "x", "y", or "value". Axes, legends and titles should be capitalized and use sentence case. Avoid all caps, camel case, or snake case.

## Writing

1. Write concise, technical explanations without unnecessary repetition.
1. Avoid dash punctuation in prose, including em dashes. Do not use semicolons in prose. Use short direct sentences.
1. Keep mathematical symbols and terminology consistent.
1. Prefer clear descriptions of assumptions, decisions, and results over generic commentary. Follow the assignment reporting rules: the student authors the final report. AI assistance is for code and factual experiment artifacts, not drafting or rewriting the final report. Follow the previous report style for technical notebooks: specific measured values, explicit assumptions, compact comparisons and links to evidence.

## Git Conventions

Use Conventional Commits with these prefixes:

`feat:`, `fix:`, `docs:`, `exp:`, `refactor:`, `test:`, `chore:`.

Commit subjects should describe the change. Commit bodies should explain **why the change was made**, including important reasoning and tradeoffs, rather than repeating the diff.

For `exp:` commits, include the measured result, evaluation setup, and location of detailed experiment records. Never invent metrics.

Do not combine unrelated changes into one commit. Do not create commits unless explicitly instructed.

## Artifacts and Research Notes

1. Reserve `.artifacts/` exclusively for AI working notes, temporary investigation outputs, and agent-generated reports. It is not a project data or runtime output directory.
1. Store useful intermediate findings when they help explain decisions, reproduce experiments, or continue work in a later session.
1. Do not reference or depend on `.artifacts/` in project code, notebooks, or runtime configuration. Do not store datasets, prepared data, metadata caches, or problem previews there. Store project data and derived metadata under `data/`, such as `data/metadata/` and `data/previews/`, and keep competition CSVs, generated metadata under `data/metadata/`, token caches, and problem previews excluded from Git.
1. Organize artifacts by task or experiment. Use descriptive filenames and avoid unnecessary files.
1. Prefer updating an existing artifact over creating multiple overlapping reports.
1. Do not create documentation or artifacts for trivial changes.
1. Record relevant commands, configurations, seeds, metrics, and conclusions when reporting experimental results.
1. Clearly distinguish measured results, hypotheses, assumptions, and unverified observations.
1. Keep `.artifacts/` excluded from Git. Do not stage or commit its contents.
1. Do not store credentials, tokens, private information, or unnecessary copies of large datasets in artifacts.
1. Important validated findings intended for the project history should be promoted to tracked documentation when explicitly requested.
1. Summarize significant findings and reference relevant artifact paths in the final response.

## Code Changes and Cleanup

1. All substantial code changes must pass the relevant test suite, formatting, linting, and static type checks.
1. Preserve existing functionality unless the task explicitly requires changing it.
1. When replacing an implementation, remove obsolete functions, classes, imports, configuration, and references that are no longer used.
1. Do not leave commented-out implementations, redundant wrappers, or compatibility code that serves no purpose.
1. Do not write large numbers of tests. Keep the test suite small and focused on critical behavior and important regressions. Update affected tests when behavior or interfaces change. Exhaustive coverage of every function, branch, or component is not required. Do not add tests solely to increase coverage or mirror implementation details. Reason about correctness before deciding what needs testing.
1. Prefer modifying existing code over introducing parallel implementations of the same behavior.
1. Keep changes minimal, readable, idiomatic, and consistent with project conventions.
1. Do not perform unrelated cleanup outside the task scope.
1. Before removing code, verify that it is no longer referenced by relevant callers, tests, or supported interfaces.
1. Do not suppress type errors, disable tests, or weaken quality checks to make changes pass.
1. If verification fails, investigate and fix issues introduced by the change. Report pre-existing failures separately.
1. Do not describe a task as complete when required checks are failing or have not been executed. State the remaining blockers explicitly.
1. For substantial changes, optionally record implementation decisions, removed legacy code, verification results, and unresolved issues in `.artifacts/`.
