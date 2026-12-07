# Runtime configuration

Every experiment component is one TOML file at `config/<kind>/<name>.toml`. The file
stem is the component name. Run IDs join the model, prompt and generation names, for
example `mamay_cot_greedy`. `hm4.config.load_config` builds and validates one component.
Unknown keys fail. Keep secrets in `.env` or Kaggle Secrets, never here.

## Models: `config/models/`

| Key                | Required | Default | Meaning                                        |
| ------------------ | -------- | ------- | ---------------------------------------------- |
| `model_id`         | yes      |         | Hugging Face repository of the base checkpoint |
| `revision`         | yes      |         | Pinned commit hash of the base checkpoint      |
| `adapter_id`       | no       | none    | LoRA adapter repository or local path          |
| `adapter_revision` | no       | none    | Pinned commit hash of the adapter repository   |

Only `google/gemma-3-4b-it` and `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0` may
solve validation or test rows. A fine-tuned model is a new file with the same base
`model_id` and an adapter, for example `mamay_qlora_teacher_sft.toml`.

| File         | Checkpoint                                                  |
| ------------ | ----------------------------------------------------------- |
| `gemma.toml` | `google/gemma-3-4b-it` at `093f9f38`                        |
| `mamay.toml` | `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0` at `d412311b` |

## Prompts: `config/prompts/`

| Key                 | Required | Default                                    | Meaning                                           |
| ------------------- | -------- | ------------------------------------------ | ------------------------------------------------- |
| `template`          | yes      |                                            | User message with `{statement}`                   |
| `example_count`     | no       | `0`                                        | Few-shot examples per problem                     |
| `example_selection` | no       | `same_skill`                               | `same_skill`, `random`, `tfidf` or `masked_tfidf` |
| `example_template`  | no       | `Задача: {statement}\nВідповідь: {answer}` | Rendering of one example                          |
| `answer_extraction` | no       | `marker`                                   | `marker` or `expression_tool`                     |

Templates may also use `{skill_title}`. A template uses `{examples}` exactly when
`example_count` is positive. Double literal braces. Examples always come from the
training partition of the frozen split, and a problem is never its own example.

| File                            | Experiment   | Strategy                                                   |
| ------------------------------- | ------------ | ---------------------------------------------------------- |
| `direct.toml`                   | P01          | Answer only                                                |
| `cot.toml`                      | P02          | Organizer-style Ukrainian chain of thought                 |
| `cot_format.toml`               | P03          | Chain of thought with explicit answer representation rules |
| `few_shot_skill.toml`           | P04          | P03 with three same-skill training examples                |
| `few_shot_random.toml`          | P04r         | P03 with three random training examples                    |
| `tool_expression.toml`          | T01          | P03 plus a `Вираз:` line evaluated exactly                 |
| `tool_expression_first.toml`    | T01 first    | Expression first with minimal reasoning                    |
| `tool_expression_optional.toml` | T01 optional | Model chooses whether to emit an expression                |
| `few_shot_tfidf.toml`           | Retrieval    | Same-skill character TF-IDF                                |
| `few_shot_masked_tfidf.toml`    | Retrieval    | Same-skill character TF-IDF after masking number spans     |

Both TF-IDF selectors fit character n-grams of lengths 1 through 5 on the training pool.
They break similarity ties by training ID and render the original examples. The two
retrieval configurations retain the P04 prompt and three-example count.

## Generation: `config/generation/`

| Key              | Required | Default | Meaning                                               |
| ---------------- | -------- | ------- | ----------------------------------------------------- |
| `max_new_tokens` | yes      |         | Token budget per completion                           |
| `do_sample`      | no       | `false` | Sampling instead of greedy decoding                   |
| `temperature`    | no       | `1.0`   | Sampling temperature                                  |
| `top_p`          | no       | `1.0`   | Nucleus threshold                                     |
| `top_k`          | no       | `0`     | Top-k threshold, where `0` disables it                |
| `num_samples`    | no       | `1`     | Completions per problem, more than one needs sampling |

Every sampling flag of the checkpoint is overridden. Greedy decoding clears them,
because Gemma ships `do_sample = true` with `top_k = 64` and `top_p = 0.95`.

## Runtime: `config/runtime/`

| Key                  | Required | Default   | Meaning                                                                   |
| -------------------- | -------- | --------- | ------------------------------------------------------------------------- |
| `backend`            | yes      |           | Inference implementation, only `transformers`                             |
| `dtype`              | yes      |           | `float16`, `bfloat16` or `float32`                                        |
| `batch_size`         | yes      |           | Prompts per generation batch                                              |
| `device_map`         | no       | `auto`    | Accelerate device map                                                     |
| `max_batch_tokens`   | no       | unbounded | Maximum padded prompt plus reserved output positions across all samples   |
| `oom_max_splits`     | no       | `0`       | Maximum batch-halving depth on CUDA OOM                                   |
| `checkpoint_batches` | no       | `false`   | Persist and restore complete generation batches for the same run identity |
| `quantization`       | no       | none      | `nf4` uses bitsandbytes and FP32 compute                                  |

Runtime settings must not change model identity. Generation always uses a dynamic
cache without automatic compilation.

| File                             | Hardware     | Precision         |    Batch | Device map                   |
| -------------------------------- | ------------ | ----------------- | -------: | ---------------------------- |
| `kaggle_t4x2_fp32.toml`          | Kaggle T4 x2 | FP32              |       16 | `auto`, split over both GPUs |
| `kaggle_t4_fp16.toml`            | Kaggle T4 x2 | FP16              |       16 | `cuda:0`, one GPU            |
| `cpu.toml`                       | Local CPU    | FP32              |        2 | `cpu`, debugging only        |
| `kaggle_t4x2_fp32_adaptive.toml` | Kaggle T4 x2 | FP32              | up to 16 | `auto`                       |
| `kaggle_t4x2_nf4.toml`           | Kaggle T4 x2 | NF4, FP32 compute | up to 16 | `auto`                       |

Adaptive FP32 and NF4 cap each batch at 10,240 positions and allow at most four halvings.
The token budget includes the padded prompt and the full generation reserve for every
sample. It does not truncate prompts or reduce `max_new_tokens`. A run restores the
batch checkpoints only when the input, model, code, environment and settings match.

T4 has no native BF16 and Gemma 3 activations can overflow in FP16. FP32 is the
reference precision. The E01 decision in `experiments/README.md` selects FP16 only if
it matches FP32 on training rows.

## Teacher and training profiles

`teacher/qwen3_4b.toml` pins the open teacher revision with `[model]`, `[runtime]` and
`[generation]` tables, and sets the seed and prompt modes at the root.
`experiments/04_teacher` defaults to a 64-row pilot spanning all 29 skills. The full run
uses the same frozen train partition, with two candidates per mode at the shipped settings.

`training/qlora.toml` uses two epochs, sequence length 768, LoRA rank 16, alpha 32,
dropout 0.05, FP32 NF4 compute, micro-batch size 1 and gradient accumulation of 8.
`training/qlora_smoke.toml` limits the run to eight training rows and one epoch. During a
matched target comparison, solver inputs use P02 and training varies only the assistant
target type. See [the post-baseline queue](../experiments/README.md#post-baseline-queue).

## Command

```bash
uv run hm4-predict --model mamay --prompt cot --generation greedy \
    --runtime kaggle_t4x2_fp32 --partition validation
```

Runs are written once to `runs/prompting/<partition>/<run_id>/` with
`predictions.parquet` and `run_manifest.json`. Add `--partition test --submission-path submissions/<file>.csv` only for a frozen recipe.
