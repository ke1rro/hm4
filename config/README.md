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

| Key                 | Required | Default                                    | Meaning                         |
| ------------------- | -------- | ------------------------------------------ | ------------------------------- |
| `template`          | yes      |                                            | User message with `{statement}` |
| `example_count`     | no       | `0`                                        | Few-shot examples per problem   |
| `example_selection` | no       | `same_skill`                               | `same_skill` or `random`        |
| `example_template`  | no       | `Задача: {statement}\nВідповідь: {answer}` | Rendering of one example        |
| `answer_extraction` | no       | `marker`                                   | `marker` or `expression_tool`   |

Templates may also use `{skill_title}`. A template uses `{examples}` exactly when
`example_count` is positive. Double literal braces. Examples always come from the
training partition of the frozen split, and a problem is never its own example.

| File                   | Experiment | Strategy                                                   |
| ---------------------- | ---------- | ---------------------------------------------------------- |
| `direct.toml`          | P01        | Answer only                                                |
| `cot.toml`             | P02        | Organizer-style Ukrainian chain of thought                 |
| `cot_format.toml`      | P03        | Chain of thought with explicit answer representation rules |
| `few_shot_skill.toml`  | P04        | P03 with three same-skill training examples                |
| `few_shot_random.toml` | P04r       | P03 with three random training examples                    |
| `tool_expression.toml` | T01        | P03 plus a `Вираз:` line evaluated exactly                 |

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

| Key          | Required | Default | Meaning                                       |
| ------------ | -------- | ------- | --------------------------------------------- |
| `backend`    | yes      |         | Inference implementation, only `transformers` |
| `dtype`      | yes      |         | `float16`, `bfloat16` or `float32`            |
| `batch_size` | yes      |         | Prompts per generation batch                  |
| `device_map` | no       | `auto`  | Accelerate device map                         |

Runtime settings must not change model identity. Generation always uses a dynamic
cache without automatic compilation.

| File                    | Hardware     | Precision | Batch | Device map                   |
| ----------------------- | ------------ | --------- | ----: | ---------------------------- |
| `kaggle_t4x2_fp32.toml` | Kaggle T4 x2 | FP32      |    16 | `auto`, split over both GPUs |
| `kaggle_t4_fp16.toml`   | Kaggle T4 x2 | FP16      |    16 | `cuda:0`, one GPU            |
| `cpu.toml`              | Local CPU    | FP32      |     2 | `cpu`, debugging only        |

T4 has no native BF16 and Gemma 3 activations can overflow in FP16. FP32 is the
reference precision. The E01 decision in `experiments/README.md` selects FP16 only if
it matches FP32 on training rows.

## Command

```bash
uv run hm4-predict --model mamay --prompt cot --generation greedy \
    --runtime kaggle_t4x2_fp32 --partition validation
```

Runs are written once to `runs/prompting/<partition>/<run_id>/` with
`predictions.parquet` and `run_manifest.json`. Add `--partition test --submission-path submissions/<file>.csv` only for a frozen recipe.
