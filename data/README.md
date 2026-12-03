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

Generated metadata in `data/metadata/`:

| File                      | Written by      | Contents                                                     |
| ------------------------- | --------------- | ------------------------------------------------------------ |
| `dataset_manifest.json`   | `00_data.ipynb` | File hashes, row counts, ID fingerprints, answer formats     |
| `validation_split.json`   | `01_eda.ipynb`  | Frozen `train_validation_v1` IDs, seed, hashes, skill counts |
| `train_row_features.json` | `01_eda.ipynb`  | Text-free per-row features, template IDs and partition       |
| `eda_summary.json`        | `01_eda.ipynb`  | Summary statistics and the skill profile                     |

Load the split only through `hm4.data.load_split_ids`, which verifies the recorded hashes.
