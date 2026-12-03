# Submission provenance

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
