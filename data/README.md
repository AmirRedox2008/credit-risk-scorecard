# Data folder

This folder is intentionally empty in the repository.

The project uses the **Home Credit Default Risk** dataset from Kaggle
(~307k loan records, 122 columns, binary `TARGET`).

## How to download

1. Install the Kaggle CLI and place your `kaggle.json` API token in `~/.kaggle/`.
2. Run:

```bash
python scripts/download_data.py
```

The script downloads the competition files and unzips them into `data/raw/`.
Only `application_train.csv` is strictly required; the script also fetches
`application_test.csv` so you can produce Kaggle submissions later.

The data folder is git-ignored: never commit the raw CSVs (size + license).
