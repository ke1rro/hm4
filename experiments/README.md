# Hosted execution

Keep execution-only Kaggle and Colab notebooks here. Number notebooks consecutively
from `00` independently of `notebooks/`. No hosted experiment is configured yet.

Before launching, record the authorized compute budget, actual GPU and package
versions, model revision, fixed validation IDs, seed `2026`, and output paths.
Use the same answer contract and validation split as the research notebooks.

Install GPU-only backends only in a compatible hosted runtime. The local macOS
environment does not verify CUDA, bitsandbytes, Unsloth, or vLLM compatibility.
