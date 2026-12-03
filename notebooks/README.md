# Research notebooks

Keep research notebooks and concise saved results here. Number notebooks consecutively
from `00` as they are added. Keep experiment design and measured comparisons visible.

Start JupyterLab from the repository root:

```bash
uv run jupyter lab notebooks/
```

| Notebook             | Question                                                                     | Hardware |
| -------------------- | ---------------------------------------------------------------------------- | -------- |
| `00_data.ipynb`      | Do the official files load without changing answers and agree structurally   | CPU      |
| `01_eda.ipynb`       | Which data properties shape validation and modeling, and which split to use  | CPU      |
| `02_prompting.ipynb` | Which runtime and prompt work best for each model, and which errors dominate | CPU      |

Run `00_data.ipynb` before `01_eda.ipynb`. The EDA notebook needs `HF_TOKEN` in `.env` for the
gated Gemma tokenizer and downloads only tokenizer files. Both notebooks display aggregates and
masked structure only, never individual problem texts.

`02_prompting.ipynb` reads hosted run outputs from `runs/kaggle/00_prompting_baselines/v4`.
Restore them with
`uv run hm4-kaggle kernels output ke1rro/hm4-prompting-baselines/4 -p runs/kaggle/00_prompting_baselines/v4 --page-size 200`.

Use `experiments/` for execution-only hosted notebooks. GPU experiments require
explicit authorization and a compatible runtime. The student writes the final report.
