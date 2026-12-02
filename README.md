# Ukrainian school math with small LLMs

UCU AI 2026 Homework 4. See [AGENTS.md](AGENTS.md) for competition rules,
experimental requirements, and development conventions.

## Setup

Use `uv` for all Python environment and dependency operations. The local lockfile
targets Python 3.14 and includes CPU-compatible research, inference, and fine-tuning
libraries. The Python version is selected by `.python-version`.

```bash
uv sync --locked
uv pip check
uv run pytest
uv run pre-commit install
```

The tests use independent numeric toy inputs and a tiny randomly initialized Gemma 3
model. They do not download weights, solve competition problems, or start GPU runs.

On Apple Silicon, CUDA is unavailable. CUDA inference, quantized fine-tuning,
bitsandbytes, Unsloth, and vLLM require separate verification in a suitable hosted
GPU runtime. Install optional backends only when needed. If that runtime requires
an older Python version, document its compatible dependency versions separately.
T4 runs must verify finite outputs and losses and must not force BF16.

## Kaggle access

Run from the repository root. Keep a token in `.env` as `KAGGLE_API_TOKEN`, or use
existing Kaggle authentication. See [.env.example](.env.example) for supported
settings. Never commit `.env` or credentials.

`hm4-kaggle` loads settings through `decouple` and forwards arguments to the
installed official Kaggle CLI. The plain `kaggle` command does not load `.env`.

```bash
uv run hm4-kaggle --version
uv run hm4-kaggle competitions files ukrainian-school-math-slm-hw4-ucu-ai-2026
uv run hm4-kaggle competitions submissions ukrainian-school-math-slm-hw4-ucu-ai-2026
```

File listing and submission history are read-only checks. Download instructions
are in [data/README.md](data/README.md). Hosted experiments and submissions require
the authorization and validation gates described in `AGENTS.md`.

## Project layout

| Path             | Purpose                                                         |
| ---------------- | --------------------------------------------------------------- |
| `notebooks/`     | Research notebooks, measured comparisons, concise saved outputs |
| `experiments/`   | Execution-only Kaggle and Colab notebooks                       |
| `src/hm4/`       | Reusable Python code                                            |
| `tests/`         | Lightweight CPU and dependency checks                           |
| `config/`        | Human-edited TOML runtime configurations                        |
| `data/raw/`      | Unmodified official CSVs, excluded from Git                     |
| `data/metadata/` | Split manifests and generated metadata, excluded from Git       |
| `runs/`          | Local experiment outputs, excluded from Git                     |
| `submissions/`   | Validated CSVs and provenance records                           |

Start the local notebook interface with `uv run jupyter lab notebooks/`.
No prompting, validation, fine-tuning, or submission experiments have been run yet.
The student must author the final report independently.

## Quality checks

```bash
uv run isort --check-only .
uv run black --check .
uv run flake8 src/ tests/
uv run ty check
uv run pytest
uv run pre-commit run --all-files
```

Pre-commit uses tracked files. In a new repository with untracked files, it can skip
file-based checks. Run the explicit checks above before the first commit. To check
new files without staging, use `uv run pre-commit run --files <paths>`.
The hook configuration is `.pre-commit-config.yaml`. Hooks are not installed
automatically.

Plotly HTML output works without a browser installation. Static image export with
Kaleido also requires a supported Chrome or Chromium browser.
