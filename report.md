---
title: Homework 4 · Ukrainian School Math with Small LLMs
author: Lenyk Nikita
course: Artificial Intelligence · UCU
date: 2026-12-07
---

## Summary

I used Gemma and MamayLM to solve Ukrainian grade-five math problems and evaluated their final answers by exact match. Gemma with Ukrainian chain of thought solved 338 of 382 validation problems. A vote across three prompts raised that to 362. I also fine-tuned Gemma on Qwen3 solutions checked against the training answers, reaching 344. Continuing this adapter with exact-answer GRPO gave the best validation result, 370 of 382. The same checkpoint produced a Kaggle submission with a public score of 0.96535.

## 1. Data and EDA

The competition provides 1,526 labeled problems and 3,561 test problems from the text-only Kmit Math 5 subset. The 29 skills cover tasks such as arithmetic, rounding, fractions, units and multi-step word problems. Each labeled problem has three hints, and 728 have annotated intermediate values. These values gave me another check for teacher solutions where steps were available, but they only cover parts of the solution. [EDA and annotation checks](notebooks/01_eda.ipynb#6.-Additional-training-annotations)

After replacing numbers with placeholders, I found 218 statement templates. In the labeled file, 1,455 problems shared a template with at least one other row. The training partition covered 357 of the 382 validation rows by masked template. This made few-shot retrieval worth testing, since an example could show the same structure with different numbers. [Template overlap](notebooks/03_baseline_complementarity.ipynb#5.-Template-overlap)

The median statement was 16 tokens, while each digit was a separate token. About 45.5% of the labeled answers equaled one arithmetic operation on two numbers in the statement. This suggested testing a calculator for numeric errors and a separate prompt for answer formatting. [Tokenizer and complexity analysis](notebooks/01_eda.ipynb#3.-Mathematical-and-linguistic-complexity)

## 2. Validation protocol

I froze a 75/25 split stratified by skill and answer format with seed 2026. It kept all 29 skills in the 1,144 training and 382 validation rows. Few-shot examples, teacher generation and rewards used training rows only. I used the same 382 IDs for the full validation runs and kept test rows for frozen inference. [Split design](notebooks/01_eda.ipynb#8.-Validation-design)

I extracted the final answer and compared its canonical string with the label. Decimal 0.5 and fraction 1/2 count as different answers. Failed extraction counts as a validation error. I used paired comparisons on identical IDs. Many skills have only 4 to 15 validation rows, and most rows share a template with training. The split mainly measures performance on new instances of familiar structures. [Scoring and limits](notebooks/02_prompting.ipynb#10.-Limitations)

## 3. Baseline

I compared three prompts with both 4B models: direct answer (P01), Ukrainian chain of thought (P02) and chain of thought with format rules (P03). All six runs used greedy decoding and a 512-token generation limit. FP16 produced non-finite logits for both models, so I used FP32 on two T4 GPUs. [Runtime check](notebooks/02_prompting.ipynb#2.-E01-runtime-selection)

| Model | Direct | Chain of thought | Chain of thought with format rules |
| --- | ---: | ---: | ---: |
| Gemma | 277/382 | **338/382** | 324/382 |
| MamayLM | 274/382 | 315/382 | **328/382** |

Gemma P02 solved all 45 word problems, up from 33 with P01. On the decimal category it dropped from 42/44 to 32/44. Direct answers also solved all 30 multi-digit addition and subtraction rows for both models. Of Gemma P02's 44 errors, 41 were wrong values, two were format-only errors and one was an extraction failure. [Accuracy by skill and error type](notebooks/02_prompting.ipynb#5.-Accuracy-by-category-and-skill)

## 4. Experiments

### Few-shot prompting and calculator

Longer few-shot and tool prompts initially ran out of GPU memory during the finite-logit check. I kept only the last token's logits for that check and batched by prompt length. On 64 validation rows, the adaptive and original runtimes returned identical P02 answers. This let me run the longer prompts on the full split. [Runtime and retrieval](notebooks/04_retrieval_diagnostics.ipynb#OOM-evidence)

With three examples per problem, Gemma scored 344/382 with random same-skill examples and 348/382 with global random examples. Raw and number-masked TF-IDF found a matching structure on 353 and 357 rows, respectively, yet scored 339 and 335. The paired intervals for all selector changes against same-skill sampling included zero. MamayLM reached 339/382 with same-skill examples. [Few-shot comparisons](notebooks/04_retrieval_diagnostics.ipynb#Full-Gemma-validation)

The calculator evaluated only arithmetic expressions written by Gemma. Requiring an expression reached 314/382 with chain of thought and 326/382 with an expression-first prompt. Optional tool use reached 344/382. On those same optional-tool outputs, the model's marked answer alone scored 356/382. Executing the expressions fixed one answer and changed 13 correct answers to wrong ones. This was a retrospective check on the saved outputs. [Tool error analysis](notebooks/05_tool_assisted_validation.ipynb#What-the-calculator-changed)

### Combining prompts

Direct answers and chain of thought solved different problems. A cross-fitted category router reached 345/382 with one completion per row. I also tested a vote: I started with global random few-shot (P04r), ran P01 on each row and ran P02 on disagreements. I replaced the P04r answer only when P01 and P02 agreed on a valid answer. The vote reproduced 362/382 in a hosted run, 14 more correct than P04r, and needed P02 on 114 rows. I designed it after looking at validation predictions, so the gain on this split may be optimistic. [Category routing](notebooks/03_baseline_complementarity.ipynb#8.-Routing-results-and-uncertainty) · [Vote and hosted check](notebooks/08_disagreement_vote.ipynb#Hosted-validation-and-test-inference)

### Distillation and reinforcement learning

Qwen3-4B generated 4,576 candidates for the 1,144 training problems using statement-only and hint-conditioned prompts. I checked final answers against the labels and executed candidate expressions with the restricted calculator. There were 897 rows across 25 skills with all three target types available. I trained one full reasoning arm, using rank-16 QLoRA, NF4 weights with FP32 compute and loss only on assistant tokens. Gemma scored 341/382 after epoch one and 344/382 after epoch two. That was six more correct than base P02 and four fewer than P04r. The interval for the gain over P02 included zero, and the base run used FP32 weights. [Teacher yield](notebooks/06_teacher_pilot.ipynb#Full-D01-training-pool) · [F01 training and validation](notebooks/07_qlora.ipynb#F01-full-reasoning-results)

For the bonus experiment, I continued from the epoch-two adapter with GRPO. I sampled four completions per training problem and gave a reward of one for an exact canonical answer with the required marker, and zero otherwise. One pass covered all 1,144 training IDs. Only 118 groups had mixed rewards, so most groups gave no relative reward signal. The run still improved validation by 26 answers over F01 under the same P02 and NF4 settings. [GRPO training and paired comparison](notebooks/09_grpo.ipynb#Paired-validation)

## 5. Results and error analysis

| Gemma method | Correct / 382 | Exact accuracy | Kaggle public |
| --- | ---: | ---: | ---: |
| P02 baseline | 338 | 88.48% | 0.87546 |
| P04r few-shot | 348 | 91.10% | |
| F01 Qwen3 distillation | 344 | 90.05% | 0.89325 |
| Three-prompt vote | 362 | 94.76% | 0.93258 |
| RL01 GRPO | 370 | 96.86% | 0.96535 |

GRPO repaired 29 of the SFT adapter's misses and introduced three errors. The gain was 6.81 percentage points, with a paired 95% bootstrap interval of 4.19 to 9.69 points. Across its 12 remaining errors, nine were wrong values, two were format-only and one was an extraction failure. Four errors came from the two-step word-problem skill. Rounding improved from 6/15 with base P02 to 14/15, and natural-number arithmetic reached 98/98. These counts describe the fixed validation split. [GRPO evaluation](notebooks/09_grpo.ipynb#Paired-validation) · [Baseline skill results](notebooks/02_prompting.ipynb#5.-Accuracy-by-category-and-skill)

The public scores followed the same order as local validation for the four submitted methods. They cover 1,068 test problems, so direct differences between public and validation accuracy also reflect the different samples. Private scores were pending, and I used local validation to choose the recipe. [Kaggle submission records](submissions/README.md)

## 6. Final model and reproduction

I selected RL01 because it had the highest exact accuracy on the fixed split. It uses one greedy P02 completion per row, with NF4 weights, FP32 compute, batch size 8 and a 512-token limit. Generation took 165.3 minutes, compared with 310.5 minutes for the vote on its own runtime. The CSV contains 3,561 canonical answers in sample order, with one fallback to zero. The submission is `gemma_f01_e2_grpo_exact_full_cot_greedy.csv` (Kaggle #59482159). The earlier F01 export is `gemma_f01_reasoning_e2_cot_greedy.csv` (#59437076). [Verified exports](submissions/README.md) · [Published F01 adapter and model card](https://huggingface.co/ke1rro/hm4-gemma-qwen3-lora/tree/440811651d36ccab61b56386921519876139c64e)

Run `uv sync` and restore the pinned artifacts using the notebook instructions. To regenerate the GRPO export, use the Kaggle test notebook with the `gemma_f01_e2_grpo_exact_full` profile and the verified adapter from `ke1rro/hm4-grpo/6`. [Restore instructions](notebooks/README.md) · [Test inference notebook](experiments/01_test_inference/01_test_inference.ipynb)
