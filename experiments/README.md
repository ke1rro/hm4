# Experiments

This directory holds execution-only Kaggle and Colab notebooks and the experimental roadmap.
Number hosted notebooks consecutively from `00` independently of `notebooks/`.

| Notebook                                                                        | Kaggle kernel             | Experiments                | Accelerator |
| ------------------------------------------------------------------------------- | ------------------------- | -------------------------- | ----------- |
| [`00_prompting_baselines`](00_prompting_baselines/00_prompting_baselines.ipynb) | `hm4-prompting-baselines` | E01, P01 to P04, P04r, T01 | T4 x2       |

### Run log

| Kernel version | Launch                   | Completed                            | Failed                                       | Analysis                                                |
| -------------: | ------------------------ | ------------------------------------ | -------------------------------------------- | ------------------------------------------------------- |
|         1 to 3 | API push                 | none                                 | all, `HF_TOKEN` secret unavailable           |                                                         |
|              4 | Editor, Save and Run All | E01 FP32, P01 to P03 for both models | E01 FP16 non-finite, P04, P04r, T01 CUDA OOM | [`02_prompting.ipynb`](../notebooks/02_prompting.ipynb) |

Versions pushed through the API did not receive Kaggle Secrets, so `get_secret` failed with
HTTP 400. Runs that need the gated Gemma checkpoint are launched from the Kaggle editor with Save
and Run All. MamayLM is not gated and runs from an API push.

## Hosted execution

Before launching, record the authorized compute budget, actual GPU and package versions, model
revision, fixed validation IDs, seed `2026`, and output paths. Use the same answer contract and
validation split as the research notebooks.

Install GPU-only backends only in a compatible hosted runtime. The local macOS environment does
not verify CUDA, bitsandbytes, Unsloth, or vLLM compatibility.

Hosted notebooks call the same code as local runs. The project targets Python 3.14, while
Kaggle images ship an older interpreter, so a hosted notebook does not install the project. It
keeps the preinstalled CUDA and PyTorch, installs the `uv.lock` versions of Transformers,
Accelerate, PEFT, Polars and their Hugging Face dependencies, and attaches the code bundle as a
private dataset. `scripts/build_kaggle_bundle.py` builds the bundle from `src/hm4`, `config/` and
`data/metadata/validation_split.json` with a hash manifest. Each notebook version pins the bundle
hash and stops on a mismatch. The bundle never contains competition data or credentials.

```bash
uv run python scripts/build_kaggle_bundle.py --dataset-id <owner>/hm4-code
uv run hm4-kaggle datasets version -p build/kaggle/hm4-code -m "<bundle hash>" --dir-mode zip
uv run hm4-kaggle kernels push -p experiments/00_prompting_baselines -t 21600
```

The same entry point also runs as a module:

```bash
PYTHONPATH=src python -m hm4.pipeline --model mamay --prompt cot --generation greedy \
    --runtime kaggle_t4x2_fp32 --partition validation --data-dir <competition input> \
    --output-dir /kaggle/working/runs/prompting
```

`src/hm4` therefore avoids syntax newer than Python 3.11. The components and their TOML keys
are documented in [`config/README.md`](../config/README.md).

## Experimental roadmap

The roadmap is derived from the measured findings in
[`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb). It is adaptive. Each phase selects its
next experiment from the validation results of the previous one. Numbers marked as planning
assumptions are not measurements and must be replaced by E01 measurements.

### Evidence base

| ID  | Measured finding                                                                                                                                                                                                                  |
| --- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| O1  | 1,526 problems reduce to 218 number-masked templates. 95.3% share their template with another problem. Nine skills have one template.                                                                                             |
| O2  | 45.5% of answers equal one binary operation on two statement numbers. The share is 100% in 10 skills. Ten skills are bare expressions.                                                                                            |
| O3  | Gemma 3 and MamayLM have byte-identical tokenizers and chat templates. Every digit is one token. Statements have at most 65 tokens.                                                                                               |
| O4  | 89.5% integer, 8.9% decimal and 1.6% fraction answers. Non-integer answers follow operand notation. D-MUL10 returns `a/b` when an integer is divided. F-REDUCE and F-MIXED ask for a component such as a numerator or whole part. |
| O5  | Steps exist for 728 rows in 14 skills. In N-ORDER, WORD-2 and MOTION the first step is the first action.                                                                                                                          |
| O6  | Hints are skill-level templates and never contain answers or step values.                                                                                                                                                         |
| O7  | Typical errors are numeric values with 68 code-level explanations. 287 are power-of-ten shifts, mainly in D-MUL10, units and percentages.                                                                                         |
| O8  | G-AREA, G-PERIM and F-MIXED have 15 to 34 rows and about 4 to 8 validation rows.                                                                                                                                                  |
| O9  | At 382 validation rows the 95% interval is about ±4 points at 80% accuracy. The paired MDE is about 4.5 points at 10% discordance.                                                                                                |

### Fixed evaluation protocol

- **Split.** `train_validation_v1` in `data/metadata/validation_split.json`. 1,144 train and 382
  validation rows, stratified by skill and answer format, seed 2026. Validation IDs SHA256:
  `c3038998c34bf934e42273c48d034c2817fe73addca47ddc12a64822229d539f`. Restore it only through
  `hm4.data.load_split_ids`, which verifies the hashes.
- **Isolation.** Validation rows never enter fine-tuning data, few-shot pools, retrieval indexes,
  teacher prompts, synthetic generation inputs or preference pairs. `hints`, `steps` and
  `typical_errors` never enter a solver prompt.
- **Primary metric.** Exact canonical string accuracy with `hm4.answers`: last `Відповідь:`
  marker, `canonicalize_answer`, string equality. Missing marker or invalid number counts as wrong
  and is exported as `0`.
- **Secondary metrics.** Accuracy per skill and per category, numeric-equivalence accuracy,
  format-only error rate (numeric match without exact match), extraction failure rate,
  truncation rate (generation hit `max_new_tokens`), generated tokens, wall time, peak GPU memory.
- **Error attribution (E02).** After prediction, each validation error is labeled as extraction
  failure, format-only, misconception match (equal to an annotated typical error value), or other
  value. Step-hit rate counts reasoning traces that contain the annotated step values. These
  annotations are read only after prediction.
- **Statistics.** Paired comparisons on identical IDs. Exact McNemar test on discordant pairs and
  a paired bootstrap 95% interval for the accuracy difference (10,000 resamples, seed 2026).
  Per-skill results are descriptive. Categories are the smallest unit for G-AREA, G-PERIM and
  F-MIXED.
- **Robustness.** Report accuracy on the template-novel validation subset (about 25 rows) for
  shortlisted configurations. Configurations that fit nothing on training rows may also be scored
  on all 1,526 rows after selection.
- **Selection discipline.** Choose among few predefined variants. Never tune on test rows or
  leaderboard scores. Public scores are recorded for provenance only.

### Phases and dependencies

```text
Phase 1  E00 data contract and split (done) ── E01 runtime smoke test
                                                  │
Phase 2  P01 direct ─ P02 CoT ─ P03 CoT+format ─ P04 few-shot   (both models, one run per model)
                                                  │  best model and prompt
Phase 3  T01 tool expression        S01 self-consistency         (independent of each other)
                                                  │
Phase 4  D01 teacher solutions (needs only E01) ─ F01 QLoRA SFT ─ F02 self-distillation SFT
                                                  │
Phase 5  SY01 synthetic data        PO01 DPO        RL01 GRPO     (only if justified)
                                                  │
Phase 6  X01 final selection, frozen test inference, CSV validation, submission
```

E02 error attribution is a CPU step after every validation run. D01 can run in parallel with
Phases 2 and 3 because it uses only the training partition and a teacher model.

### Priority

| Rank | ID   | Kind               | Reason                                                       |
| ---: | ---- | ------------------ | ------------------------------------------------------------ |
|    1 | E01  | required           | Every GPU result depends on a verified finite runtime on T4  |
|    2 | P02  | required           | Reproduces the organizer baseline for both models            |
|    3 | P03  | evidence-backed    | O4, cheap, targets measurable format errors                  |
|    4 | P01  | required           | Third prompting strategy, cheap lower bound                  |
|    5 | P04  | evidence-backed    | O1, same-skill examples show the exact template              |
|    6 | T01  | evidence-backed    | O2 and O3, targets computation errors in 10 skills           |
|    7 | D01  | required for F01   | Verified teacher trajectories                                |
|    8 | F01  | required           | Fine-tuning component of the grade                           |
|    9 | S01  | evidence-backed    | Discrete answers allow voting, cost must be justified        |
|   10 | F02  | exploratory        | Teacher-free alternative to F01                              |
|   11 | SY01 | exploratory, bonus | Only for categories that stay weak after F01                 |
|   12 | PO01 | exploratory, bonus | Needs observed rejected responses from F01                   |
|   13 | RL01 | exploratory, bonus | Highest cost on T4, lowest expected information per GPU hour |

### Compute plan

Kaggle provides up to 30 T4 GPU hours per week. The final submission deadline is 2026-12-12
23:59 Kyiv time. Remaining quota is not available through the CLI and must be read in the Kaggle
UI before E01. One GPU run is active at a time.

Planning assumptions, to be replaced by E01 measurements: 300 generated tokens per second for
batched greedy decoding with Transformers on one T4, 250 generated tokens per CoT answer, 10
minutes of model loading per run.

| ID                      | Generated tokens (assumed)     | Planning GPU hours |
| ----------------------- | ------------------------------ | -----------------: |
| E01                     | 2 models x 32 rows             |                1.0 |
| P01 to P04, both models | 2 x (382 x 16 + 4 x 382 x 250) |                2.5 |
| T01                     | 382 x 300                      |                0.5 |
| S01, k = 8              | 382 x 8 x 250                  |                1.0 |
| D01                     | 1,144 x 4 x 300 with a teacher |                3.0 |
| F01 with validation     | about 1.5M training tokens     |                2.5 |
| F02                     | sampling plus training         |                2.5 |
| SY01, PO01              | each                           |                3.0 |
| X01, two candidates     | 2 x 3,561 x 250                |                2.0 |
| Reserve                 | reruns and failures            |                6.0 |

The required path (E01, P01 to P04, T01, D01, F01, X01) is about 12 GPU hours. With S01, F02 and
the reserve it is about 21 hours. SY01 and PO01 run only if quota remains after F01. Self-
consistency at test time multiplies X01 by `k` and is adopted only if S01 shows a gain above the
MDE.

### Experiment cards

Each card follows Observation → Hypothesis → Intervention → Evaluation → Decision. Controlled
variables, unless stated otherwise: split `train_validation_v1`, answer contract, greedy decoding,
`max_new_tokens = 512`, pinned model revisions, seed 2026, the E01 runtime configuration.

#### E01 `allowed_model_smoke`

- **Observation.** T4 has no native BF16 and Gemma 3 can overflow in FP16. Throughput is unknown.
- **Question.** Which backend and precision give finite logits, correct chat formatting and the
  highest throughput for both models on T4?
- **Intervention.** Load both models with Transformers in FP32 split over the two GPUs of
  Kaggle T4 x2, the most precise configuration that fits, and in FP16 on one GPU. Generate with
  the P02 prompt for 64 fixed training-partition rows. A 4-bit fallback and vLLM are deferred,
  because FP32 fits and quantization would change the model numerics.
- **Evaluation.** Non-finite logits, marker rate, extraction rate, agreement of greedy outputs
  across precisions, tokens per second, peak memory, load time.
- **Data and model.** 64 training-partition rows selected by a hash of seed and ID, both
  allowed models. 64 rows resolve the 95% agreement threshold to at most three disagreements.
- **Cost.** About 1 GPU hour.
- **Failure modes.** NaN or repeated tokens in FP16, missing EOS handling, padding side errors.
- **Compliance.** No validation or test rows.
- **Decision.** Select FP16 only if, for both models, it has finite logits, at least 95% answer
  agreement with FP32 and higher throughput. Otherwise select FP32. Record it as the runtime for
  all later runs. Integrity gate: FP32 must reach at least 40% exact accuracy with at most 25%
  extraction failures, otherwise later stages do not start.

#### P01 to P04 prompt baselines, both models

- **Observation.** O3, O4, O1 and the reference results (Gemma 81.1%, MamayLM 84.3% with
  Ukrainian CoT and greedy decoding).
- **Question.** How do answer-only, CoT, format-aware CoT and same-skill few-shot prompts compare
  for both models under identical conditions?
- **Hypotheses.**
  - P01 `{model}_direct_greedy` is below P02 overall, with the largest gap outside the 10
    single-operation skills.
  - P02 `{model}_cot_greedy` reproduces the organizer setting within the validation interval.
  - P03 `{model}_cot_format` adds a generic representation rule derived from training rows:
    give a non-integer answer as a decimal with a dot when the problem contains a decimal,
    otherwise as a fraction `a/b` in lowest terms, and give exactly the quantity asked. It
    reduces format-only errors in D-ADD, D-MUL10, F-MIXED and F-REDUCE without loss elsewhere.
  - P04 `{model}_few_shot_skill` adds three same-skill examples (statement and canonical answer)
    from the training partition to P03 and improves the fraction, D-MUL10 and N-DIVTEST skills.
    Control P04r `{model}_few_shot_random` uses three random training examples.
- **Independent variable.** Prompt strategy and model.
- **Data and model.** Validation rows, training-partition example pool, both models.
- **Evaluation.** Exact accuracy, per-category accuracy, format-only and extraction failure rates,
  tokens, E02 error attribution. Paired tests P02 vs P01, P03 vs P02, P04 vs P03, P04 vs P04r, and
  MamayLM vs Gemma per prompt.
- **Cost.** About 2.5 GPU hours for both models.
- **Failure modes.** Models ignoring the marker, few-shot answers copied from examples, prompt
  rules that help one representation and hurt another.
- **Compliance.** Prompts are generic. No skill-specific solution instructions. Few-shot examples
  come only from the training partition and use no hints, steps or typical errors.
- **Decision.** Carry forward the best model and prompt by exact accuracy. A prompt change is
  adopted only if its paired difference is significant or its format-only errors drop without a
  significant overall loss. Ties within the MDE go to the cheaper prompt. Later phases use one
  model family.

#### T01 `{model}_tool_expression`

- **Observation.** O2, O3 and the known weakness on multi-digit arithmetic and decimals.
- **Question.** Does exact evaluation of a model-written expression reduce computation errors?
- **Hypothesis.** Relative to the best Phase 2 prompt, exact accuracy rises in natural number
  arithmetic, decimals and equations, with no significant loss in other categories.
- **Intervention.** The model reasons, writes `Вираз: <expression>` and `Відповідь: <answer>`.
  A restricted AST evaluator computes the expression with `Fraction`. It accepts numbers with dot
  or comma, `+ - × · * : /`, brackets, unary minus, and allowlisted `gcd`, `lcm`. It rejects names,
  attributes, calls outside the allowlist and oversized numbers. The representation comes from the
  model's own answer: integer, decimal or fraction. When the value cannot be written in that
  representation, the model's answer is kept and the case is logged.
- **Variants.** T01a uses the tool on every problem. T01b uses it only when the model emits an
  expression (exploratory).
- **Evaluation.** Exact accuracy, tool use rate, invalid expression rate, rate of tool and model
  disagreement and accuracy on disagreements, rate of literal-answer expressions.
- **Cost.** About 0.5 GPU hours per variant.
- **Failure modes.** Wrong expressions that the tool cannot fix, a constant expression equal to
  the guessed answer, Unicode operators not parsed.
- **Compliance.** The evaluator never reads the statement or the reference. No skill-specific code.
- **Decision.** Adopt if the paired gain is significant overall or in the targeted categories
  without a significant loss elsewhere. Reject if invalid expressions exceed the gain.

#### S01 `{model}_self_consistency`

- **Observation.** Answers are discrete canonical strings and diverse (769 distinct values), so
  accidental agreement is unlikely.
- **Hypothesis.** Majority voting over 8 samples improves exact accuracy over greedy decoding for
  the best configuration, mostly in multi-step categories.
- **Intervention.** Temperature 0.7, top-p 0.95, `k = 8`, vote on canonical answers, exclude
  invalid samples, break ties with the greedy answer. Report `k = 1, 2, 4, 8` by subsampling.
- **Evaluation.** Accuracy against generated tokens and GPU time. Agreement ratio as a confidence
  signal for an adaptive budget (exploratory).
- **Cost.** About 1 GPU hour on validation, about 8 times the greedy test cost if adopted.
- **Decision.** Adopt only if the gain exceeds the MDE and the test inference fits the budget.

#### D01 `qwen3_teacher_solutions`

- **Observation.** O5 and O6. Training rows have verified answers, step checkpoints and hints.
- **Question.** Can an open teacher produce verified Ukrainian solutions for most training rows?
- **Intervention.** Qwen3 (size chosen in a 64-row pilot on training rows) writes Ukrainian
  solutions ending with `Відповідь:` for the 1,144 training-partition rows, 4 samples per row. The
  primary prompt contains the statement only. A hint-conditioned variant is a fallback for rows
  without a verified sample. The reference answer is used only for verification.
- **Evaluation.** Verified yield per skill, rejection reasons, step-hit rate for skills with steps,
  length distribution, duplicate rate.
- **Acceptance.** A sample is kept if its canonical answer equals the reference and, for skills
  with steps, its text contains every step value.
- **Cost.** About 3 GPU hours.
- **Compliance.** Training partition only. The teacher never sees validation or test rows and never
  takes part in inference. Provenance and rejection counts are saved with the data.
- **Decision.** Proceed to F01 if verified yield covers every skill. Otherwise use the hint
  variant for the uncovered skills and record it.

#### F01 `{model}_qlora_teacher_sft`

- **Observation.** O1. Test problems share templates with training problems, so supervised
  examples of the same templates are directly relevant.
- **Hypothesis.** QLoRA SFT on D01 solutions improves exact accuracy over the best prompting
  configuration on the same validation rows.
- **Control.** Best Phase 2 or Phase 3 configuration of the same base model.
- **Intervention.** 4-bit NF4 base, LoRA rank 16, alpha 32, dropout 0.05 on attention and MLP
  projections, learning rate 1e-4, cosine schedule, 2 epochs, maximum length 768, loss on assistant
  tokens only, at most 2 verified solutions per row. If T01 is adopted, the solutions include the
  expression line.
- **Evaluation.** Validation exact accuracy after each epoch with the predefined rule of keeping
  the best epoch, category accuracy, format and extraction failures, finite loss checks.
- **Cost.** About 2.5 GPU hours.
- **Failure modes.** Non-finite FP16 losses, overfitting to templates, loss of the answer marker.
- **Compliance.** Training partition only. The adapter is published on Hugging Face only after
  explicit authorization.
- **Decision.** Adopt if the paired gain is significant or exceeds the MDE without a category loss
  above 10 points.

#### F02 `{model}_qlora_self_distill_sft` (exploratory)

- **Hypothesis.** SFT on the student's own verified CoT solutions for training rows gives a gain
  comparable to F01 without a teacher.
- **Intervention.** Sample 4 solutions per training row with the best prompt, keep verified ones,
  train as in F01.
- **Decision.** Report against F01 and the prompt baseline. Keep the better recipe.

#### SY01 `{model}_qlora_synthetic_sft` (exploratory, bonus)

- **Trigger.** Categories that remain the weakest after F01 with reasoning or computation errors.
- **Intervention.** Independently designed generators from general grade-5 mathematics with own
  Ukrainian wording, exact answers by construction, deduplicated against training and validation
  templates. Teacher solutions verified as in D01. Compare F01 with F01 plus synthetic data at the
  same number of optimizer steps.
- **Compliance.** No reconstruction of the source generators and no copying of training templates.
- **Decision.** Keep if the targeted categories improve without an overall loss.

#### PO01 `{model}_dpo_onpolicy` (exploratory, bonus)

- **Observation.** O7. Typical errors are numbers, not rejected responses.
- **Intervention.** Chosen responses are verified solutions. Rejected responses are the F01
  model's own sampled solutions with a wrong final answer on training rows. Pairs whose wrong
  value matches an annotated typical error are reported separately.
- **Decision.** Keep only if it improves over F01 without format collapse or longer outputs.

#### RL01 `{model}_grpo_exact_reward` (exploratory, bonus)

- **Intervention.** GRPO on training rows with an exact canonical-answer reward and a marker
  format reward.
- **Risks.** Cost on T4, reward hacking through format, length growth.
- **Decision.** Run only if F01 is complete and at least 8 GPU hours remain.

#### X01 final selection and submission

- Freeze the configuration with the highest validation exact accuracy among compliant candidates.
  The second final submission is the best configuration from a different method family when it
  is within the MDE.
- Run inference once per candidate on all 3,561 test rows with the identical pipeline. Validate
  the CSV against `sample_submission.csv` before submitting. Record hashes, run IDs and the
  validation score in `submissions/README.md`.
- If refitting on all 1,526 training rows, freeze the recipe and duration first and do not claim
  a validation score for the refit checkpoint.
