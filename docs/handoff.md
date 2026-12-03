# Handoff

State on 2026-12-03. Read `AGENTS.md` first. Its rules override this file.

## Done

| Area                  | Location                                                                | State                                                                 |
| --------------------- | ----------------------------------------------------------------------- | --------------------------------------------------------------------- |
| Data and frozen split | `src/hm4/data.py`, `notebooks/00_data.ipynb`, `notebooks/01_eda.ipynb`  | `train_validation_v1`: 1,144 train and 382 validation rows, seed 2026 |
| Answers and metrics   | `src/hm4/answers.py`, `src/hm4/metrics.py`                              | Exact canonical accuracy, Wilson intervals, McNemar, bootstrap, E02   |
| Prompts and configs   | `config/`, `src/hm4/config.py`, `src/hm4/prompts.py`                    | P01 to P04, P04r, T01 as TOML, documented in `config/README.md`       |
| Inference             | `src/hm4/inference.py`, `src/hm4/pipeline.py`                           | One entry point `hm4-predict` for validation and test                 |
| Tool                  | `src/hm4/expression_tool.py`                                            | Restricted AST evaluator for T01, exact `Fraction` arithmetic         |
| Submission            | `src/hm4/submission.py`                                                 | Writes and validates `id,answer` against `sample_submission.csv`      |
| Hosted run            | `experiments/00_prompting_baselines/`, `scripts/build_kaggle_bundle.py` | Kernel version 4 completed, outputs verified                          |
| Analysis              | `notebooks/02_prompting.ipynb`                                          | E01 and P01 to P03 for both models, executed with outputs             |

Frozen Gemma P02 test inference completed in `ke1rro/hm4-test-inference` version 2.
The first Kaggle submission was made manually and is recorded in
[`submissions/README.md`](../submissions/README.md).

## Restore local state

`data/` and `runs/` are gitignored.

```bash
uv sync
uv run hm4-kaggle competitions download -c ukrainian-school-math-slm-hw4-ucu-ai-2026 -p data/raw
# unzip into data/raw, then run notebooks/00_data.ipynb and notebooks/01_eda.ipynb
# 01_eda.ipynb writes data/metadata/validation_split.json
uv run hm4-kaggle kernels output ke1rro/hm4-prompting-baselines/4 \
    -p runs/kaggle/00_prompting_baselines/v4 --page-size 200
uv run hm4-kaggle kernels output ke1rro/hm4-test-inference/2 \
    -p runs/kaggle/01_test_inference/v2 --page-size 200
uv run pytest
```

The split manifest is also inside the private Kaggle dataset `ke1rro/hm4-code`. Check the
validation ID hash after restoring it:
`c3038998c34bf934e42273c48d034c2817fe73addca47ddc12a64822229d539f`.

## Measured results, validation, 382 rows

Kernel `ke1rro/hm4-prompting-baselines` version 4, bundle
`f5527d8eca3c7912e300811ee3b4c8b93876ea2d97620de484f982e4ff507368`, FP32 over two T4 GPUs,
greedy decoding, 512 new tokens.

| Model   | P01 direct |   P02 CoT | P03 CoT with format rules |
| ------- | ---------: | --------: | ------------------------: |
| MamayLM |      0.717 |     0.825 |                     0.859 |
| Gemma   |      0.725 | **0.885** |                     0.848 |

- E01: FP16 produced non-finite logits for both models. FP32 is the runtime.
- P02 beats P01 for both models ($p < 0.001$). P03 against P02 is not significant for either.
- Reasoning runs lose on multi-digit addition and subtraction, decimals and rounding, where P01
  is often exact. Errors are mostly wrong values. Format-only errors come only from fractions.
- Cost: about 18 minutes per P02 or P03 run per model, 48 to 71 tokens per second. A full test
  pass with P02 is projected at about 175 minutes.
- Model revisions: Gemma `093f9f388b31de276ce2de164bdc2081324b9767`, MamayLM
  `d412311be458242624cf1206c0679fa2fd0defdb`.

## Open problems

1. P04, P04r and T01 failed with CUDA out of memory on GPU 0 within four seconds of start.
   `device_map="auto"` puts about 11.3 GiB of FP32 weights on GPU 0 and 5.8 GiB on GPU 1.
   `has_finite_logits` in `src/hm4/inference.py` computes full-vocabulary logits for every
   prompt position, and the failed allocation size matches that tensor for the longer prompts.
   Candidate fix: `logits_to_keep=1` in the finite check, balanced `max_memory` per GPU, and a
   smaller batch for long prompts. Verify on CPU tests, then rebuild the bundle.
1. API-pushed kernel versions do not receive Kaggle Secrets. Gemma needs `HF_TOKEN`, so Gemma
   runs are launched by the user from the Kaggle editor with Save and Run All. MamayLM is not
   gated and can run from an API push.
1. FP32 generation is slow. Batched generation waits for the longest completion in each batch.

## Next steps

1. Fix the OOM, rebuild and version `ke1rro/hm4-code`, update the bundle hash in the hosted
   notebook, and complete P04, P04r and T01 for both models. Few-shot is a required strategy.
1. Add the T01 section and the new run root to `notebooks/02_prompting.ipynb`.
1. Evaluate later candidates against the frozen validation baseline before selecting a new
   test recipe. The first test pass and submission already have verified provenance.
1. Then D01 teacher data on train rows only and F01 QLoRA SFT, as in `experiments/README.md`.

## Constraints that caused mistakes before

- Never print or commit tokens. `.env` holds `KAGGLE_API_TOKEN` and `HF_TOKEN`.
- Never display problem statements, prompts, generations, hints or typical-error texts in
  notebooks or logs. Use aggregates only.
- `kaggle kernels output` returns 20 files per page by default. Pass `--page-size 200`.
- The student writes the final report. Notebooks hold facts, tables and figures only.
