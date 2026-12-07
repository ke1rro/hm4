# Submission provenance

## Gemma P02 baseline

| Field                 | Value                                                                                                  |
| --------------------- | ------------------------------------------------------------------------------------------------------ |
| File                  | `gemma_cot_greedy.csv`                                                                                 |
| Run                   | `gemma_cot_greedy` in `ke1rro/hm4-test-inference` version 2                                            |
| Model                 | `google/gemma-3-4b-it` at `093f9f388b31de276ce2de164bdc2081324b9767`                                   |
| Settings              | P02 `cot`, greedy, 512 new tokens maximum, one completion, seed 2026                                   |
| Runtime               | `kaggle_t4x2_fp32`, batch size 16, FP32, Accelerate `auto` on T4 x2                                    |
| Validation            | 338/382 = 0.885, `ke1rro/hm4-prompting-baselines` version 4                                            |
| Validation IDs SHA256 | `c3038998c34bf934e42273c48d034c2817fe73addca47ddc12a64822229d539f`                                     |
| Code bundle SHA256    | `f5527d8eca3c7912e300811ee3b4c8b93876ea2d97620de484f982e4ff507368`                                     |
| CSV SHA256            | `eb721f7b65c511c96574c6b2093faf46f7d905dee89346fd2fa352f0cab13633`                                     |
| Test artifacts        | `runs/kaggle/01_test_inference/v2`                                                                     |
| Test diagnostics      | 3,561 distinct IDs in sample order, 24 fallback rows, 24 extraction failures, 22 truncated completions |
| Duration              | 10,700.9 s generation, 10,797.6 s notebook                                                             |
| Kaggle submission     | `59315194`, manual upload, complete, 2026-12-03 19:07:53 UTC                                           |
| Public score          | `0.87546`, provenance only                                                                             |
| Private score         | Pending                                                                                                |

Restore the immutable hosted outputs and verify the manifest before using the CSV.

```bash
uv run hm4-kaggle kernels output ke1rro/hm4-test-inference/2 \
    -p runs/kaggle/01_test_inference/v2 --page-size 200
```

To regenerate the run, use `experiments/01_test_inference` in the Kaggle editor
with the matching private code dataset version, `HF_TOKEN`, GPU T4 x2 and Internet.

## Gemma F01 reasoning, epoch 2

| Field                   | Value                                                                                                                                                                                        |
| ----------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| File                    | `gemma_f01_reasoning_e2_cot_greedy.csv`                                                                                                                                                      |
| Run                     | `gemma_f01_reasoning_e2_cot_greedy` in `ke1rro/hm4-test-inference/4`                                                                                                                         |
| Base model              | `google/gemma-3-4b-it` at `093f9f388b31de276ce2de164bdc2081324b9767`                                                                                                                         |
| Adapter                 | Unmerged LoRA, epoch 2 of `ke1rro/hm4-qlora/9`                                                                                                                                               |
| Published adapter       | [Hugging Face revision 4408116](https://huggingface.co/ke1rro/hm4-gemma-qwen3-lora/tree/440811651d36ccab61b56386921519876139c64e), verified against the weight hash in the test run manifest |
| Adapter weights SHA256  | `77339f7ffa5794842b07991cb53a17f3f6a26eeb265dca88a585df1b7a264a24`                                                                                                                           |
| Settings                | P02 `cot`, greedy, 512 new tokens maximum, one completion, seed 2026                                                                                                                         |
| Runtime                 | `kaggle_t4_nf4_f01`, NF4 with FP32 compute, batch size 8, `cuda:0` on the T4 x2 host, batch checkpoints enabled                                                                              |
| Validation              | 344/382 = 90.05%, [F01 evaluation](../notebooks/07_qlora.ipynb)                                                                                                                              |
| Validation IDs SHA256   | `c3038998c34bf934e42273c48d034c2817fe73addca47ddc12a64822229d539f`                                                                                                                           |
| Code bundle SHA256      | `8a447c1bd976ea5cc67f9644e19cecab66bfa97bd8f7e96cc38ee5ac2bf7957d`                                                                                                                           |
| CSV SHA256              | `a5997c77465112612a0fe6b5bb3025a111dd316225a4f28a19a4cda2f466bc30`                                                                                                                           |
| Outputs manifest SHA256 | `2ec94948644fbfe8852ac19b0693630cd5a24c0018f7ac790a9cb3fb1971c8e3`                                                                                                                           |
| Test artifacts          | `runs/kaggle/01_test_inference/v4`                                                                                                                                                           |
| Test diagnostics        | 3,561 unique IDs in sample order, 0 fallback rows, 0 extraction failures, 0 truncated completions                                                                                            |
| Duration                | 8,107.4 s generation, 8,221.7 s notebook                                                                                                                                                     |
| Kaggle submission       | `59437076`, manual notebook submission, complete, 2026-12-06 10:47:48 UTC                                                                                                                    |
| Public score            | `0.89325`, provenance only                                                                                                                                                                   |
| Private score           | Pending                                                                                                                                                                                      |

The verified CSV is stored locally. Restore v4 from Kaggle and check the hashes in
`outputs_manifest.json` before using it.

```bash
uv run hm4-kaggle kernels output ke1rro/hm4-test-inference/4 \
    -p runs/kaggle/01_test_inference/v4 --page-size 200
```

## Gemma disagreement vote

| Field                   | Value                                                                                                                                    |
| ----------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| File                    | `gemma_p04r_p01_p02_disagreement_vote.csv`                                                                                               |
| Run                     | `gemma_p04r_p01_p02_disagreement_vote` in `ke1rro/hm4-disagreement-vote/3`                                                               |
| Model                   | `google/gemma-3-4b-it` at `093f9f388b31de276ce2de164bdc2081324b9767`                                                                     |
| Settings                | P04r primary and P01 direct, P02 on disagreements, switch only on exact P01 and P02 agreement. Greedy, 512 new tokens maximum, seed 2026 |
| Runtime                 | `kaggle_t4x2_fp32_adaptive`, FP32, batch size up to 16, two T4 GPUs                                                                      |
| Validation              | 362/382 = 94.76%, matched P04r 348/382, [validation and timing](../notebooks/08_disagreement_vote.ipynb)                                 |
| Validation IDs SHA256   | `c3038998c34bf934e42273c48d034c2817fe73addca47ddc12a64822229d539f`                                                                       |
| Code bundle SHA256      | `68775b6cae10322c5d7d10f32439469f493dbfea6722bf4d3c09051c3782691a`                                                                       |
| CSV SHA256              | `e762a1b617159e33ad17cac2db36d4443ab1054f32a8849d358ca11518d09589`                                                                       |
| Outputs manifest SHA256 | `59d7218e91eff1b1db5ebed83cc8de4f2005f16f69737a2b720e2ad41847613f`                                                                       |
| Test artifacts          | `runs/kaggle/06_disagreement_vote/v3`                                                                                                    |
| Test diagnostics        | 3,561 unique IDs in sample order, 1,216 checks, 125 switches, 1 fallback row, 1 selected truncated completion                            |
| Duration                | 18,631.6 s test generation, 20,471.4 s combined notebook                                                                                 |
| Kaggle submission       | `59453490`, notebook CSV via CLI, complete, 2026-12-06 18:11:14 UTC                                                                      |
| Public score            | `0.93258`, provenance only                                                                                                               |
| Private score           | Pending                                                                                                                                  |

```bash
uv run hm4-kaggle kernels output ke1rro/hm4-disagreement-vote/3 \
    -p runs/kaggle/06_disagreement_vote/v3 --page-size 200
```

## Gemma RL01 GRPO

| Field                   | Value                                                                                            |
| ----------------------- | ------------------------------------------------------------------------------------------------ |
| File                    | `gemma_f01_e2_grpo_exact_full_cot_greedy.csv`                                                    |
| Run                     | `ke1rro/hm4-grpo-test-inference/3`                                                               |
| Base model              | `google/gemma-3-4b-it` at `093f9f388b31de276ce2de164bdc2081324b9767`                             |
| Adapter                 | RL01 after one GRPO epoch on all 1,144 training IDs, `ke1rro/hm4-grpo/6`                         |
| Adapter weights SHA256  | `a4242cb381b8be7031ce17984d9a42304052d4691d9a7be182f6838ee662a54d`                               |
| Settings                | P02, greedy, batch 8, 512 new tokens maximum, seed 2026, NF4 with FP32 compute                   |
| Validation              | 370/382 = 96.86%, 344/382 for F01 on the same IDs, [RL01 evaluation](../notebooks/09_grpo.ipynb) |
| Validation IDs SHA256   | `c3038998c34bf934e42273c48d034c2817fe73addca47ddc12a64822229d539f`                               |
| Code bundle SHA256      | `68775b6cae10322c5d7d10f32439469f493dbfea6722bf4d3c09051c3782691a`                               |
| CSV SHA256              | `b13021b333dc99d2cfc9b06d9f05446f85278e3ad308ae0d29cb4e86278f7d19`                               |
| Outputs manifest SHA256 | `92778a0b9c4da3f0fb6496a384274e06c8f365523d84ad21efd1161eac375473`                               |
| Test artifacts          | `runs/kaggle/01_test_inference/grpo/v3`                                                          |
| Test diagnostics        | 3,561 unique IDs in sample order, 1 fallback, 1 extraction failure, 1 truncation                 |
| Duration                | 9,918.5 s generation, 10,030.6 s notebook                                                        |
| Kaggle submission       | `59482159`, complete, 2026-12-07 07:45:39 UTC                                                    |
| Public score            | `0.96535`, provenance only                                                                       |
| Private score           | Pending                                                                                          |

```bash
uv run hm4-kaggle kernels output ke1rro/hm4-grpo-test-inference/3 \
    -p runs/kaggle/01_test_inference/grpo/v3 --page-size 200
```
