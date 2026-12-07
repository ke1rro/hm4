---
title: Homework 4 · Ukrainian School Math with Small LLMs
author: Lenyk Nikita
course: Artificial Intelligence · UCU
date: 2026-12-07
---

## Summary

I used Gemma and MamayLM to solve Ukrainian grade-five math problems and evaluated their final answers by exact match. Gemma with Ukrainian chain of thought solved 338 of 382 validation problems. A vote across three prompts raised that to 362. I also fine-tuned Gemma on Qwen3 solutions checked against the training answers, reaching 344. Continuing this adapter with exact-answer GRPO gave the best validation result, 370 of 382. The same checkpoint produced a Kaggle submission with a public score of 0.96535.

## 1. Data and EDA

The text-only Kmit Math 5 subset has 1,526 labeled problems and 3,561 test problems across 29 skills. Each labeled problem has three hints, and 728 have intermediate values. Those values give partial checks on teacher solutions. [EDA and annotation checks](https://nbviewer.org/github/ke1rro/hm4/blob/27f8c543cf0d1f512fa019c2ed66ced7d23c130d/notebooks/01_eda.ipynb#6.-Additional-training-annotations)

Masking numbers and names gave 218 statement templates. In the labeled file, 1,455 problems shared a template with another row. The training split covered 357 of 382 validation problems, so I tested whether retrieved examples with different numbers would help. [Template overlap](https://nbviewer.org/github/ke1rro/hm4/blob/27f8c543cf0d1f512fa019c2ed66ced7d23c130d/notebooks/03_baseline_complementarity.ipynb#5.-Template-overlap)

![Template overlap in validation and answer formats in the labeled data](images/eda_template_coverage_and_formats.png)

*Figure 1. Bars show percentages of 382 validation problems (left) and 1,526 labeled answers (right).*

The median statement had 16 tokens, and each digit was a separate token. On 45.5% of labeled rows, one operation on two statement numbers gave the answer. These observations motivated a calculator, while the mix of decimals and fractions motivated a format prompt. [Complexity and tokenization](https://nbviewer.org/github/ke1rro/hm4/blob/27f8c543cf0d1f512fa019c2ed66ced7d23c130d/notebooks/01_eda.ipynb#3.-Mathematical-and-linguistic-complexity)

## 2. Validation protocol

I froze the 75/25 split by skill and answer format with seed 2026. All 29 skills remained in both partitions. Few-shot examples, teacher generation and rewards used only the 1,144 training rows. I used the same 382 IDs for full validation and reserved test rows for frozen inference. [Split design](https://nbviewer.org/github/ke1rro/hm4/blob/27f8c543cf0d1f512fa019c2ed66ced7d23c130d/notebooks/01_eda.ipynb#8.-Validation-design)

I extracted final answers and used canonical string match. Decimal 0.5 and fraction 1/2 count as different answers. Failed extractions count as errors. Paired comparisons use identical IDs. Most validation templates occur in training, and each skill has only 4 to 15 validation rows. [Scoring and limits](https://nbviewer.org/github/ke1rro/hm4/blob/27f8c543cf0d1f512fa019c2ed66ced7d23c130d/notebooks/02_prompting.ipynb#10.-Limitations)

## 3. Baseline

I compared direct answers (P01), Ukrainian chain of thought (P02) and chain of thought with format rules (P03). The two 4B models used greedy decoding and a 512-token limit. FP16 produced non-finite logits, so I used FP32 on two T4 GPUs. P02 was Gemma's best initial prompt, and P03 was MamayLM's. [Runtime check](https://nbviewer.org/github/ke1rro/hm4/blob/27f8c543cf0d1f512fa019c2ed66ced7d23c130d/notebooks/02_prompting.ipynb#2.-E01-runtime-selection)

On Gemma, P02 raised word-problem accuracy from 33/45 to 45/45 and dropped decimal accuracy from 42/44 to 32/44. P01 solved all 30 multi-digit addition and subtraction rows on both models. Of Gemma P02's 44 errors, 41 were wrong values. [Accuracy by skill](https://nbviewer.org/github/ke1rro/hm4/blob/27f8c543cf0d1f512fa019c2ed66ced7d23c130d/notebooks/02_prompting.ipynb#5.-Accuracy-by-category-and-skill)

## 4. Experiments

### Few-shot prompting and calculator

Longer prompts ran out of GPU memory during the finite-logit check. I kept only the final token's logits for that check and batched by prompt length. The adaptive and original runtimes returned identical P02 answers on 64 validation rows. [OOM analysis](https://nbviewer.org/github/ke1rro/hm4/blob/27f8c543cf0d1f512fa019c2ed66ced7d23c130d/notebooks/04_retrieval_diagnostics.ipynb#OOM-evidence)

With three examples per problem, global random sampling gave Gemma's best few-shot point estimate, 348/382. Raw and number-masked TF-IDF found matching structures on 353 and 357 rows, respectively, but scored lower. The paired intervals against random same-skill sampling included zero. [Few-shot comparisons](https://nbviewer.org/github/ke1rro/hm4/blob/27f8c543cf0d1f512fa019c2ed66ced7d23c130d/notebooks/04_retrieval_diagnostics.ipynb#Full-Gemma-validation)

The calculator evaluated expressions written by Gemma. Optional tool use was best among the execution variants at 344/382. A replay that read the model's marked answers scored 356/382 on the same outputs. Execution fixed one answer and spoiled 13. [Tool error analysis](https://nbviewer.org/github/ke1rro/hm4/blob/27f8c543cf0d1f512fa019c2ed66ced7d23c130d/notebooks/05_tool_assisted_validation.ipynb#What-the-calculator-changed)

### Combining prompts

Direct answers and chain of thought solved different problems. I tested a vote starting from global random few-shot (P04r). I ran P01 on every row and P02 on disagreements, replacing the P04r answer only if P01 and P02 agreed on a valid answer. The hosted vote reached 362/382, 14 above P04r, with P02 on 114 rows. I designed the vote after inspecting validation predictions, so the gain may be optimistic. [Vote and hosted check](https://nbviewer.org/github/ke1rro/hm4/blob/27f8c543cf0d1f512fa019c2ed66ced7d23c130d/notebooks/08_disagreement_vote.ipynb#Hosted-validation-and-test-inference)

### Distillation and reinforcement learning

Qwen3-4B generated 4,576 candidates from training statements with and without hints. I checked final answers and executed candidate expressions with the restricted calculator. All three target types were available on 897 rows across 25 skills. I trained one full reasoning arm with rank-16 QLoRA, NF4 weights, FP32 compute and assistant-token-only loss. Epoch two scored 344/382, six above base P02 and four below P04r. The interval against P02 included zero, and the base run used FP32 weights. [Teacher yield](https://nbviewer.org/github/ke1rro/hm4/blob/27f8c543cf0d1f512fa019c2ed66ced7d23c130d/notebooks/06_teacher_pilot.ipynb#Full-D01-training-pool) · [F01 validation](https://nbviewer.org/github/ke1rro/hm4/blob/27f8c543cf0d1f512fa019c2ed66ced7d23c130d/notebooks/07_qlora.ipynb#F01-full-reasoning-results)

I continued from epoch two with GRPO, sampling four completions per problem. A marked exact answer earned one, and every other completion earned zero. One pass covered all 1,144 training IDs, with mixed rewards in 118 groups. GRPO gained 26 validation answers over F01 under the same P02 and NF4 settings. [GRPO training and comparison](https://nbviewer.org/github/ke1rro/hm4/blob/27f8c543cf0d1f512fa019c2ed66ced7d23c130d/notebooks/09_grpo.ipynb#Paired-validation)

## 5. Results and error analysis

| Gemma method | Correct / 382 | Exact accuracy | Kaggle public |
| --- | ---: | ---: | ---: |
| P02 baseline | 338 | 88.48% | 0.87546 |
| P04r few-shot | 348 | 91.10% | |
| F01 Qwen3 distillation | 344 | 90.05% | 0.89325 |
| Three-prompt vote | 362 | 94.76% | 0.93258 |
| RL01 GRPO | 370 | 96.86% | 0.96535 |

GRPO repaired 29 SFT misses and introduced three errors, a gain of 6.81 percentage points (paired 95% bootstrap interval 4.19 to 9.69). Of the 12 remaining errors, nine were wrong values, two were format-only and one was an extraction failure. Four came from the two-step word-problem skill. Rounding rose from 6/15 to 14/15, and natural-number arithmetic reached 98/98. [GRPO evaluation](https://nbviewer.org/github/ke1rro/hm4/blob/27f8c543cf0d1f512fa019c2ed66ced7d23c130d/notebooks/09_grpo.ipynb#Paired-validation)

The four submissions ranked in the same order on validation and on the 1,068-row public leaderboard. I chose the recipe on local validation. Private scores were pending. [Kaggle submission records](submissions/README.md)

## 6. Final model and reproduction

I selected RL01 for its validation accuracy. It uses one greedy P02 completion per row, NF4 weights, FP32 compute, batch size 8 and a 512-token limit. Generation took 165.3 minutes and exported 3,561 answers in sample order with one fallback. The submission is `gemma_f01_e2_grpo_exact_full_cot_greedy.csv` (#59482159). F01 used `gemma_f01_reasoning_e2_cot_greedy.csv` (#59437076). [Verified exports](submissions/README.md) · [F01 model card](https://huggingface.co/ke1rro/hm4-gemma-qwen3-lora/tree/440811651d36ccab61b56386921519876139c64e)

Run `uv sync` and restore the pinned artifacts. Regenerate the export with the `gemma_f01_e2_grpo_exact_full` profile and `ke1rro/hm4-grpo/6` adapter. [Restore instructions](notebooks/README.md) · [Test inference notebook](https://nbviewer.org/github/ke1rro/hm4/blob/27f8c543cf0d1f512fa019c2ed66ced7d23c130d/experiments/01_test_inference/01_test_inference.ipynb)

## Appendix. Experiment results

### Full validation

Counts are exact matches out of 382. [Baselines](https://nbviewer.org/github/ke1rro/hm4/blob/27f8c543cf0d1f512fa019c2ed66ced7d23c130d/notebooks/02_prompting.ipynb#3.-Overall-validation-accuracy) · [Few-shot](https://nbviewer.org/github/ke1rro/hm4/blob/27f8c543cf0d1f512fa019c2ed66ced7d23c130d/notebooks/04_retrieval_diagnostics.ipynb#Full-Gemma-validation) · [Routing](https://nbviewer.org/github/ke1rro/hm4/blob/27f8c543cf0d1f512fa019c2ed66ced7d23c130d/notebooks/03_baseline_complementarity.ipynb#8.-Routing-results-and-uncertainty)

| Prompt | Gemma | MamayLM |
| --- | ---: | ---: |
| P01 direct | 277 | 274 |
| P02 chain of thought | 338 | 315 |
| P03 format rules | 324 | 328 |
| P04 random same-skill | 344 | 339 |
| Cross-fitted category routing | 345 | 340 |

| Additional Gemma runs | Correct | Evaluation |
| --- | ---: | --- |
| P04r global random | 348 | Hosted |
| Raw TF-IDF | 339 | Hosted |
| Number-masked TF-IDF | 335 | Hosted |
| T01 CoT and expression | 314 | Hosted |
| T01 expression first | 326 | Hosted |
| T01 optional expression | 344 | Hosted |
| T01 marked answer only | 356 | Retrospective replay |
| P04r/P01/P02 vote | 362 | Hosted |
| F01 reasoning, epoch 1 | 341 | Hosted |
| F01 reasoning, epoch 2 | 344 | Hosted |
| RL01 GRPO | 370 | Hosted |

### Runtime checks and teacher yield

| Check | Scope | Measured result |
| --- | --- | --- |
| E01 FP16 | Training probe | Non-finite logits in both models |
| Original P04/P04r/T01 | Validation | GPU OOM in both models |
| Adaptive FP32 | 64 validation rows | P02 59/64 on both runtimes, P04 58/64 |
| D01 pilot | 64 training rows | 50 rows with all three targets |
| D01 full | 1,144 training rows | 1,086 answer, 948 reasoning, 1,001 expression, 897 matched |
| F01 NF4 smoke | 8 held-out training rows | 7/8 after four updates |

[Runtime smoke](https://nbviewer.org/github/ke1rro/hm4/blob/27f8c543cf0d1f512fa019c2ed66ced7d23c130d/notebooks/04_retrieval_diagnostics.ipynb#Adaptive-FP32-runtime-smoke) · [Teacher targets](https://nbviewer.org/github/ke1rro/hm4/blob/27f8c543cf0d1f512fa019c2ed66ced7d23c130d/notebooks/06_teacher_pilot.ipynb#Full-D01-training-pool) · [QLoRA smoke](https://nbviewer.org/github/ke1rro/hm4/blob/27f8c543cf0d1f512fa019c2ed66ced7d23c130d/notebooks/07_qlora.ipynb#Held-out-training-smoke-evaluation) · [Notebook files](https://github.com/ke1rro/hm4/tree/27f8c543cf0d1f512fa019c2ed66ced7d23c130d/notebooks)
