# Local competition data

Download only the official competition files into `data/raw/`. Preserve the CSVs
unchanged. Store split manifests and generated metadata in `data/metadata/`.
Both directories are excluded from Git.

Run from the repository root:

```bash
uv run hm4-kaggle competitions download ukrainian-school-math-slm-hw4-ucu-ai-2026 -p data/raw --unzip
```

The command extracts the archive locally. Never publish competition data,
problem previews, credentials, or reference answers.
