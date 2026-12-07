# Research notebooks

Keep research notebooks and concise saved results here. Number notebooks consecutively
from `00` as they are added. Keep experiment design and measured comparisons visible.

Start JupyterLab from the repository root:

```bash
uv run jupyter lab notebooks/
```

| Notebook                            | Question                                                                                 | Hardware |
| ----------------------------------- | ---------------------------------------------------------------------------------------- | -------- |
| `00_data.ipynb`                     | Do the official files load without changing answers and agree structurally               | CPU      |
| `01_eda.ipynb`                      | Which data properties shape validation and modeling, and which split to use              | CPU      |
| `02_prompting.ipynb`                | Which baseline works best, which errors dominate, and how did the frozen export run?     | CPU      |
| `03_baseline_complementarity.ipynb` | Where do P01, P02 and P03 differ, and how do category routes trade off accuracy and cost | CPU      |
| `04_retrieval_diagnostics.ipynb`    | How do few-shot selectors change coverage, prompt length and validation accuracy?        | CPU      |
| `05_tool_assisted_validation.ipynb` | What does expression evaluation change in Gemma's answers and accuracy?                  | CPU      |
| `06_teacher_pilot.ipynb`            | How many training targets pass the teacher filters, and how do hints affect coverage?    | CPU      |
| `07_qlora.ipynb`                    | How does Gemma QLoRA compare with frozen baselines and export the selected checkpoint?   | CPU      |
| `08_disagreement_vote.ipynb`        | How does the selective third pass change accuracy and measured inference cost?           | CPU      |
| `09_grpo.ipynb`                     | What changes after a full GRPO epoch with exact-answer rewards?                          | CPU      |

Run `00_data.ipynb` before `01_eda.ipynb`. The EDA notebook needs `HF_TOKEN` in `.env` for the
gated Gemma tokenizer and downloads only tokenizer files. Both notebooks display aggregates and
masked structure only, never individual problem texts.

`02_prompting.ipynb` and `03_baseline_complementarity.ipynb` read hosted validation outputs
from `runs/kaggle/00_prompting_baselines/v4`. Notebook 03 also uses the frozen split manifest
and `data/raw/train.csv`. It runs without a GPU or tokenizer download.
Restore them with
`uv run hm4-kaggle kernels output ke1rro/hm4-prompting-baselines/4 -p runs/kaggle/00_prompting_baselines/v4 --page-size 200`.
Restore the frozen test export used by `02_prompting.ipynb` with
`uv run hm4-kaggle kernels output ke1rro/hm4-test-inference/2 -p runs/kaggle/01_test_inference/v2 --page-size 200`.

`04_retrieval_diagnostics.ipynb` uses the same split and saved failure metadata. It loads
only the pinned Gemma tokenizer through `HF_TOKEN` to reconstruct prompt lengths and
compares structural coverage across selectors. The validation section uses the verified
Gemma few-shot v2 and MamayLM P04 v3 outputs with the corresponding P02 and P03 controls
and the post-hoc Gemma T01 comparison. It also verifies the v4 adaptive FP32 smoke runs.
Restore the retrieval and smoke outputs with the following commands. Its saved outputs contain
aggregates.

```bash
uv run hm4-kaggle kernels output ke1rro/hm4-few-shot-retrieval/2 -p runs/kaggle/03_few_shot_retrieval/v2 --page-size 200
uv run hm4-kaggle kernels output ke1rro/hm4-few-shot-retrieval/3 -p runs/kaggle/03_few_shot_retrieval/v3 --page-size 200
uv run hm4-kaggle kernels output ke1rro/hm4-runtime-and-tools/4 -p runs/kaggle/02_runtime_and_tools/v4 --page-size 200
```

`05_tool_assisted_validation.ipynb` uses the v4 baselines and the v6 T01 outputs. It
recomputes paired results and calculator repairs and regressions from verified artifacts.
Restore the additional T01 outputs with
`uv run hm4-kaggle kernels output ke1rro/hm4-runtime-and-tools/6 -p runs/kaggle/02_runtime_and_tools/v6 --page-size 200`.

`06_teacher_pilot.ipynb` compares the 64-row teacher pilot and the full teacher run on all
1,144 fixed training rows. It reads manifest-verified Kaggle artifacts and displays only
aggregates. Restore the private archives with the following commands.

```bash
uv run hm4-kaggle kernels output ke1rro/hm4-teacher/2 -p runs/kaggle/04_teacher/v2 --page-size 200
uv run hm4-kaggle kernels output ke1rro/hm4-teacher/3 -p runs/kaggle/04_teacher/v3 --page-size 200
```

`07_qlora.ipynb` verifies the Gemma F01 smoke, both epochs of the full v9 reasoning
run and the v4 test export. It checks the Qwen3 teacher lineage and recomputes paired
comparisons on the fixed split. Restore the private archives with the following commands.

```bash
uv run hm4-kaggle kernels output ke1rro/hm4-qlora/4 -p runs/kaggle/05_qlora/v4 --page-size 200
uv run hm4-kaggle kernels output ke1rro/hm4-qlora/9 -p runs/kaggle/05_qlora/v9 --page-size 200 --file-pattern '\.(json|parquet)$'
uv run hm4-kaggle kernels output ke1rro/hm4-test-inference/4 -p runs/kaggle/01_test_inference/v4 --page-size 200
```

The selected F01 adapter and validation results are published at
[Hugging Face revision 4408116](https://huggingface.co/ke1rro/hm4-gemma-qwen3-lora/tree/440811651d36ccab61b56386921519876139c64e).

`08_disagreement_vote.ipynb` replays prompting baseline v4 and few-shot retrieval
v2 outputs. The hosted section verifies the v3 validation and test reports and
reports measured cost. The fixed-split table also uses the T01 and F01 validation
archives above.

```bash
uv run hm4-kaggle kernels output ke1rro/hm4-disagreement-vote/3 -p runs/kaggle/06_disagreement_vote/v3 --page-size 200
```

`09_grpo.ipynb` checks the full RL01 v6 archive, compares the new adapter with F01
on identical validation IDs, and verifies the separate v3 test export.

```bash
uv run hm4-kaggle kernels output ke1rro/hm4-grpo/6 -p runs/kaggle/07_grpo/v6 --page-size 200
uv run hm4-kaggle kernels output ke1rro/hm4-grpo-test-inference/3 -p runs/kaggle/01_test_inference/grpo/v3 --page-size 200
```

Hosted notebooks in `experiments/` include archived result tables with versioned run
references. Their execution cells require a compatible hosted runtime. The student
writes the final report.
